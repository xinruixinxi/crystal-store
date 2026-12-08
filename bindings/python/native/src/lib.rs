// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-Dependency Pure-Rust C-ABI Bridge for CrystalStore (`v0.5.0`).
//!
//! Powers `pip install crystal-store` (Python `ctypes` binding with zero external Rust crates
//! and zero Python runtime dependencies) as well as C / C++ / Go / C# / Swift FFI consumers.
//!
//! Safety invariants:
//! - Every exported `extern "C"` function catches Rust panics via `catch_unwind`.
//! - Every string returned as `*mut c_char` must be freed via [`crystal_string_free`].
//! - Float32 embedding buffers are passed as contiguous raw pointers for zero-copy speed.

#![allow(clippy::missing_safety_doc)]

use crystal_ann::{
    AnnBuildConfig, CpuRabitqScorer, CrystalAnnIndex, DiskRerankSource, EnvelopeCrypto,
    MultiVecIndex, PureRustXChaCha20, QuantMode, verify_crysvec2_file,
};
use crystal_db::{CrystalDb, CrystalDbConfig, HitChannel, UnifiedQuery};
use crystal_lsm::LsmDocInput;
use crystal_vault::{CrystalVault, NewRecord, SecretKey, sha256, split_local_path};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::fs;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::ptr;
use std::slice;

const VERSION_CSTR: &[u8] = b"0.5.0\0";

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: impl Into<String>) {
    let clean: String = msg
        .into()
        .chars()
        .map(|c| if c == '\0' { ' ' } else { c })
        .collect();
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::new(clean).unwrap_or_else(|_| CString::new("error").unwrap());
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::new("").unwrap();
    });
}

fn to_owned_cstr(s: String) -> *mut c_char {
    let clean: String = s.chars().map(|c| if c == '\0' { ' ' } else { c }).collect();
    match CString::new(clean) {
        Ok(cs) => cs.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

unsafe fn opt_cstr<'a>(p: *const c_char) -> Result<Option<&'a str>, String> {
    if p.is_null() {
        return Ok(None);
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map(Some)
        .map_err(|e| format!("invalid UTF-8 string: {e}"))
}

unsafe fn req_cstr<'a>(p: *const c_char, name: &str) -> Result<&'a str, String> {
    unsafe { opt_cstr(p)? }.ok_or_else(|| format!("null pointer for required argument '{name}'"))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn load_or_create_key(
    key_path: &Path,
    namespace: &str,
    create_if_missing: bool,
) -> io::Result<EnvelopeCrypto> {
    let key = if key_path.exists() {
        let bytes = fs::read(key_path)?;
        if bytes.len() != 32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("key file {} must be exactly 32 bytes", key_path.display()),
            ));
        }
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&bytes);
        SecretKey::from_bytes(arr)
    } else if create_if_missing {
        if let Some(parent) = key_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let k = SecretKey::generate()?;
        fs::write(key_path, k.as_bytes())?;
        k
    } else {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("key file not found: {}", key_path.display()),
        ));
    };

    let salt_seed = format!("crystal_cli_salt_v04::{namespace}");
    let salt_hash = sha256(salt_seed.as_bytes());
    Ok(EnvelopeCrypto::from_master(
        &key,
        namespace,
        &salt_hash[..16],
    ))
}

// ============================================================================
// Common FFI Lifecycle & Error Helpers
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn crystal_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

#[unsafe(no_mangle)]
pub extern "C" fn crystal_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

// ============================================================================
// 1. Unified CrystalDb Handle (`Vault` + `LSM` + `HDC` + `Disk-Backed ANN`)
// ============================================================================

pub struct CrystalDbHandle {
    db: CrystalDb,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_db_open(
    root_dir: *const c_char,
    namespace: *const c_char,
    key_file: *const c_char,
    ram_only_ann: u8,
) -> *mut CrystalDbHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<CrystalDbHandle, String> {
        let dir = unsafe { req_cstr(root_dir, "root_dir")? };
        let ns = unsafe { opt_cstr(namespace)? }.unwrap_or("default");
        let mut cfg = CrystalDbConfig::new(ns).with_ram_only_ann(ram_only_ann != 0);
        if let Some(kf) = unsafe { opt_cstr(key_file)? } {
            if !kf.is_empty() {
                let enc = load_or_create_key(Path::new(kf), ns, true).map_err(|e| e.to_string())?;
                cfg = cfg.with_encryption(enc);
            }
        }
        let db = CrystalDb::open(dir, cfg).map_err(|e| e.to_string())?;
        Ok(CrystalDbHandle { db })
    }));
    match res {
        Ok(Ok(h)) => Box::into_raw(Box::new(h)),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_db_open");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_db_close(handle: *mut CrystalDbHandle) {
    if !handle.is_null() {
        unsafe {
            let _ = Box::from_raw(handle);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_db_ingest_docs(
    handle: *mut CrystalDbHandle,
    source_tag: *const c_char,
    flush_size: usize,
    categories: *const *const c_char,
    titles: *const *const c_char,
    bodies: *const *const c_char,
    tags: *const *const c_char,
    count: usize,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null CrystalDbHandle".to_string());
        }
        let h = unsafe { &mut *handle };
        let stag = unsafe { opt_cstr(source_tag)? }.unwrap_or("docs");
        let mut docs = Vec::with_capacity(count);
        for i in 0..count {
            let cat = unsafe { opt_cstr(*categories.add(i))? }.unwrap_or("uncategorized");
            let title = unsafe { opt_cstr(*titles.add(i))? }.unwrap_or("");
            let body = unsafe { opt_cstr(*bodies.add(i))? }.unwrap_or("");
            let tag = if tags.is_null() {
                ""
            } else {
                unsafe { opt_cstr(*tags.add(i))? }.unwrap_or("")
            };
            docs.push(LsmDocInput::new(cat, title, body).with_tag(tag));
        }
        let rep =
            h.db.ingest_lsm_docs(stag, &docs, flush_size.max(16))
                .map_err(|e| e.to_string())?;
        Ok(format!(
            "{{\"docs_ingested\":{},\"duplicates_skipped\":{},\"shards_flushed\":{},\"router_unique_terms\":{}}}",
            rep.docs_ingested, rep.duplicates_skipped, rep.shards_flushed, rep.router_unique_terms
        ))
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_db_ingest_docs");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_db_upsert_private(
    handle: *mut CrystalDbHandle,
    category: *const c_char,
    title: *const c_char,
    body: *const c_char,
    tags_csv: *const c_char,
    override_key: *const c_char,
) -> i64 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<u64, String> {
        if handle.is_null() {
            return Err("null CrystalDbHandle".to_string());
        }
        let h = unsafe { &mut *handle };
        let cat = unsafe { opt_cstr(category)? }.unwrap_or("private/notes");
        let t = unsafe { opt_cstr(title)? }.unwrap_or("");
        let b = unsafe { opt_cstr(body)? }.unwrap_or("");
        let mut rec = NewRecord::new(cat, t, b);
        if let Some(csv) = unsafe { opt_cstr(tags_csv)? } {
            let tags: Vec<String> = csv
                .split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(str::to_string)
                .collect();
            rec = rec.with_tags(tags);
        }
        if let Some(ov) = unsafe { opt_cstr(override_key)? } {
            if !ov.is_empty() {
                rec = rec.with_override(ov);
            }
        }
        h.db.upsert_private(rec).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(id)) => id as i64,
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("panic inside crystal_db_upsert_private");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_db_rebuild_hdc(handle: *mut CrystalDbHandle) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null CrystalDbHandle".to_string());
        }
        let h = unsafe { &mut *handle };
        let rep = h.db.rebuild_hdc().map_err(|e| e.to_string())?;
        Ok(format!(
            "{{\"vectors_indexed\":{},\"disk_bytes\":{},\"encrypted\":{},\"elapsed_secs\":{:.6},\"docs_per_sec\":{:.2}}}",
            rep.vectors_indexed, rep.disk_bytes, rep.encrypted, rep.elapsed_secs, rep.docs_per_sec
        ))
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_db_rebuild_hdc");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_db_attach_embeddings(
    handle: *mut CrystalDbHandle,
    doc_ids: *const u64,
    data: *const f32,
    count: usize,
    dims: usize,
    bits: u8,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() || doc_ids.is_null() || data.is_null() || count == 0 || dims == 0 {
            return Err("invalid arguments to crystal_db_attach_embeddings".to_string());
        }
        let h = unsafe { &mut *handle };
        let ids = unsafe { slice::from_raw_parts(doc_ids, count) };
        let flat = unsafe { slice::from_raw_parts(data, count * dims) };
        let mut vecs = Vec::with_capacity(count);
        for (i, &id) in ids.iter().enumerate() {
            vecs.push((id, flat[i * dims..(i + 1) * dims].to_vec()));
        }
        let mode = if bits == 1 {
            QuantMode::Rabitq1
        } else {
            QuantMode::Rabitq4
        };
        let rep =
            h.db.attach_embeddings(&vecs, mode)
                .map_err(|e| e.to_string())?;
        Ok(format!(
            "{{\"vector_count\":{},\"dims\":{},\"bits\":{},\"disk_bytes\":{},\"quant_ram_bytes\":{},\"encrypted\":{},\"ram_only_fp16\":{}}}",
            rep.vector_count,
            rep.dims,
            if mode == QuantMode::Rabitq1 { 1 } else { 4 },
            rep.disk_bytes,
            rep.quant_ram_bytes,
            rep.encrypted,
            rep.ram_only_fp16
        ))
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_db_attach_embeddings");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_db_attach_embeddings_file(
    handle: *mut CrystalDbHandle,
    file_path: *const c_char,
    bits: u8,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null CrystalDbHandle".to_string());
        }
        let h = unsafe { &mut *handle };
        let path = unsafe { req_cstr(file_path, "file_path")? };
        let mode = if bits == 1 {
            QuantMode::Rabitq1
        } else {
            QuantMode::Rabitq4
        };
        let rep =
            h.db.attach_embeddings_from_file(path, mode)
                .map_err(|e| e.to_string())?;
        Ok(format!(
            "{{\"vector_count\":{},\"dims\":{},\"bits\":{},\"disk_bytes\":{},\"quant_ram_bytes\":{},\"encrypted\":{},\"ram_only_fp16\":{}}}",
            rep.vector_count,
            rep.dims,
            if mode == QuantMode::Rabitq1 { 1 } else { 4 },
            rep.disk_bytes,
            rep.quant_ram_bytes,
            rep.encrypted,
            rep.ram_only_fp16
        ))
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_db_attach_embeddings_file");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn crystal_db_query(
    handle: *mut CrystalDbHandle,
    text: *const c_char,
    embedding: *const f32,
    embedding_len: usize,
    category_prefix: *const c_char,
    top_k: usize,
    ef_search: usize,
    oversample: usize,
    rrf_k: f32,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null CrystalDbHandle".to_string());
        }
        let h = unsafe { &*handle };
        let text_opt = unsafe { opt_cstr(text)? }
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let emb_opt = if !embedding.is_null() && embedding_len > 0 {
            Some(unsafe { slice::from_raw_parts(embedding, embedding_len) }.to_vec())
        } else {
            None
        };
        let cat_opt = unsafe { opt_cstr(category_prefix)? }
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let req = UnifiedQuery {
            text: text_opt,
            embedding: emb_opt,
            category_prefix: cat_opt,
            top_k,
            ef_search: ef_search.max(16),
            oversample: oversample.max(1),
            rrf_k: if rrf_k > 0.0 { rrf_k } else { 60.0 },
        };
        let rep = h.db.query(&req).map_err(|e| e.to_string())?;

        let mut json = format!(
            "{{\"query_ms\":{:.4},\"private_hits\":{},\"bm25_hits\":{},\"hdc_hits\":{},\"ann_hits\":{},\"suppressed_by_tombstone\":{},\"ann_disk_fp16_chunks_decrypted\":{},\"hits\":[",
            rep.query_ms,
            rep.private_hits,
            rep.bm25_hits,
            rep.hdc_hits,
            rep.ann_hits,
            rep.suppressed_by_tombstone,
            rep.ann_disk_fp16_chunks_decrypted
        );
        for (i, hit) in rep.hits.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let chs: Vec<&str> = hit
                .channels
                .iter()
                .map(|c| match c {
                    HitChannel::PrivateVault => "\"VAULT\"",
                    HitChannel::LsmBm25 => "\"BM25\"",
                    HitChannel::HdcSemantic => "\"HDC\"",
                    HitChannel::DenseAnn => "\"ANN\"",
                })
                .collect();
            let cos_str = match hit.ann_cosine {
                Some(c) => format!("{c:.6}"),
                None => "null".to_string(),
            };
            json.push_str(&format!(
                "{{\"is_private\":{},\"doc_id\":{},\"rrf_score\":{:.6},\"channels\":[{}],\"category\":{},\"title\":{},\"snippet\":{},\"ann_cosine\":{}}}",
                hit.is_private,
                hit.doc_id,
                hit.rrf_score,
                chs.join(","),
                json_escape(&hit.category),
                json_escape(&hit.title),
                json_escape(&hit.snippet),
                cos_str
            ));
        }
        json.push_str("]}");
        Ok(json)
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_db_query");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_db_stats(handle: *mut CrystalDbHandle) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null CrystalDbHandle".to_string());
        }
        let st = unsafe { &*handle }.db.stats();
        Ok(format!(
            "{{\"namespace\":{},\"encrypted_envelope\":{},\"vault_active_docs\":{},\"vault_tombstones\":{},\"vault_disk_bytes\":{},\"lsm_shards\":{},\"lsm_docs\":{},\"lsm_cold_bytes\":{},\"lsm_compression_ratio\":{:.4},\"hdc_vectors\":{},\"ann_vectors\":{},\"ann_dims\":{},\"ann_quant_ram_bytes\":{},\"ann_fp16_in_ram\":{}}}",
            json_escape(&st.namespace),
            st.encrypted_envelope,
            st.vault.active_docs,
            st.vault.tombstones,
            st.vault.encrypted_file_bytes,
            st.lsm.total_shards,
            st.lsm.total_docs,
            st.lsm.cold_bytes,
            st.lsm.cold_compression_ratio,
            st.hdc_vectors,
            st.ann_vectors,
            st.ann_dims,
            st.ann_quant_ram_bytes,
            st.ann_fp16_in_ram
        ))
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_db_stats");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_db_verify_all(handle: *mut CrystalDbHandle) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null CrystalDbHandle".to_string());
        }
        let rep = unsafe { &*handle }
            .db
            .verify_all()
            .map_err(|e| e.to_string())?;
        Ok(format!(
            "{{\"vault_chunks_verified\":{},\"lsm_shards_verified\":{},\"hdc_vectors_verified\":{},\"ann_vectors_verified\":{}}}",
            rep.vault_chunks_verified,
            rep.lsm_shards_verified,
            rep.hdc_vectors_verified,
            rep.ann_vectors_verified
        ))
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_db_verify_all");
            ptr::null_mut()
        }
    }
}

// ============================================================================
// 2. Standalone CrystalAnn Handle (In-RAM & Zero-FP16-RAM Disk Encrypted Rerank)
// ============================================================================

pub struct CrystalAnnHandle {
    index: CrystalAnnIndex,
    disk_path: Option<PathBuf>,
    encryption: Option<EnvelopeCrypto>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_ann_build(
    doc_ids: *const u64,
    data: *const f32,
    count: usize,
    dims: usize,
    bits: u8,
) -> *mut CrystalAnnHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<CrystalAnnHandle, String> {
        if doc_ids.is_null() || data.is_null() || count == 0 || dims == 0 {
            return Err("invalid arguments to crystal_ann_build".to_string());
        }
        let ids = unsafe { slice::from_raw_parts(doc_ids, count) };
        let flat = unsafe { slice::from_raw_parts(data, count * dims) };
        let mut vecs = Vec::with_capacity(count);
        for (i, &id) in ids.iter().enumerate() {
            vecs.push((id, flat[i * dims..(i + 1) * dims].to_vec()));
        }
        let cfg = if bits == 1 {
            AnnBuildConfig::rabitq1(dims)
        } else {
            AnnBuildConfig::rabitq4(dims)
        };
        let index = CrystalAnnIndex::build(&cfg, &vecs);
        Ok(CrystalAnnHandle {
            index,
            disk_path: None,
            encryption: None,
        })
    }));
    match res {
        Ok(Ok(h)) => Box::into_raw(Box::new(h)),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_ann_build");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_ann_save(
    handle: *mut CrystalAnnHandle,
    out_path: *const c_char,
    key_file: *const c_char,
    namespace: *const c_char,
) -> i64 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<u64, String> {
        if handle.is_null() {
            return Err("null CrystalAnnHandle".to_string());
        }
        let h = unsafe { &mut *handle };
        let path_str = unsafe { req_cstr(out_path, "out_path")? };
        let ns = unsafe { opt_cstr(namespace)? }.unwrap_or("ann_default");
        let enc = match unsafe { opt_cstr(key_file)? } {
            Some(kf) if !kf.is_empty() => {
                Some(load_or_create_key(Path::new(kf), ns, true).map_err(|e| e.to_string())?)
            }
            _ => None,
        };
        let bytes = h
            .index
            .save_to_path(path_str, enc.as_ref())
            .map_err(|e| e.to_string())?;
        h.disk_path = Some(PathBuf::from(path_str));
        h.encryption = enc;
        Ok(bytes)
    }));
    match res {
        Ok(Ok(b)) => b as i64,
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("panic inside crystal_ann_save");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_ann_open(
    path: *const c_char,
    key_file: *const c_char,
    namespace: *const c_char,
    ram_only: u8,
) -> *mut CrystalAnnHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<CrystalAnnHandle, String> {
        let p = unsafe { req_cstr(path, "path")? };
        let ns = unsafe { opt_cstr(namespace)? }.unwrap_or("ann_default");
        let enc = match unsafe { opt_cstr(key_file)? } {
            Some(kf) if !kf.is_empty() => {
                Some(load_or_create_key(Path::new(kf), ns, false).map_err(|e| e.to_string())?)
            }
            _ => None,
        };
        let index = if ram_only != 0 {
            CrystalAnnIndex::load_ram_only_from_path(p, enc.as_ref()).map_err(|e| e.to_string())?
        } else {
            CrystalAnnIndex::load_from_path(p, enc.as_ref()).map_err(|e| e.to_string())?
        };
        Ok(CrystalAnnHandle {
            index,
            disk_path: Some(PathBuf::from(p)),
            encryption: enc,
        })
    }));
    match res {
        Ok(Ok(h)) => Box::into_raw(Box::new(h)),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_ann_open");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_ann_close(handle: *mut CrystalAnnHandle) {
    if !handle.is_null() {
        unsafe {
            let _ = Box::from_raw(handle);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_ann_search(
    handle: *mut CrystalAnnHandle,
    query: *const f32,
    dims: usize,
    top_k: usize,
    ef_search: usize,
    oversample: usize,
    use_disk_rerank: u8,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() || query.is_null() || dims == 0 {
            return Err("invalid arguments to crystal_ann_search".to_string());
        }
        let h = unsafe { &*handle };
        let q = unsafe { slice::from_raw_parts(query, dims) };
        let rep = if use_disk_rerank != 0 || !h.index.has_in_ram_fp16() {
            if let Some(ref p) = h.disk_path {
                let (storage, key) = split_local_path(p).map_err(|e| e.to_string())?;
                let src = DiskRerankSource {
                    storage: &storage,
                    cipher: &PureRustXChaCha20,
                    key: &key,
                    encryption: h.encryption.as_ref(),
                };
                h.index
                    .search_disk_rerank(q, top_k, ef_search, oversample, &src, &CpuRabitqScorer)
                    .map_err(|e| e.to_string())?
            } else {
                h.index
                    .search_with_scorer(q, top_k, ef_search, oversample, true, &CpuRabitqScorer)
            }
        } else {
            h.index
                .search_with_scorer(q, top_k, ef_search, oversample, true, &CpuRabitqScorer)
        };

        let mut json = format!(
            "{{\"strategy\":{},\"visited_nodes\":{},\"reranked_fp16\":{},\"disk_fp16_chunks_decrypted\":{},\"latency_ms\":{:.4},\"hits\":[",
            json_escape(&format!("{:?}", rep.strategy)),
            rep.visited_nodes,
            rep.reranked_fp16,
            rep.disk_fp16_chunks_decrypted,
            rep.latency_ms
        );
        for (i, hit) in rep.hits.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push_str(&format!(
                "{{\"doc_id\":{},\"score\":{:.6},\"coarse_score\":{:.6},\"index\":{}}}",
                hit.doc_id, hit.score, hit.coarse_score, hit.index
            ));
        }
        json.push_str("]}");
        Ok(json)
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_ann_search");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_ann_info(handle: *mut CrystalAnnHandle) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null CrystalAnnHandle".to_string());
        }
        let h = unsafe { &*handle };
        let bits = match h.index.codes.mode() {
            QuantMode::Rabitq1 => 1,
            QuantMode::Rabitq4 => 4,
        };
        Ok(format!(
            "{{\"count\":{},\"dims\":{},\"bits\":{},\"quant_ram_bytes\":{},\"raw_fp32_bytes\":{},\"has_in_ram_fp16\":{}}}",
            h.index.len(),
            h.index.rotator.orig_dims,
            bits,
            h.index.quant_memory_bytes(),
            h.index.raw_fp32_equivalent_bytes(),
            h.index.has_in_ram_fp16()
        ))
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_ann_info");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_ann_verify_file(
    path: *const c_char,
    key_file: *const c_char,
    namespace: *const c_char,
) -> i64 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<usize, String> {
        let p = unsafe { req_cstr(path, "path")? };
        let ns = unsafe { opt_cstr(namespace)? }.unwrap_or("ann_default");
        let enc = match unsafe { opt_cstr(key_file)? } {
            Some(kf) if !kf.is_empty() => {
                Some(load_or_create_key(Path::new(kf), ns, false).map_err(|e| e.to_string())?)
            }
            _ => None,
        };
        verify_crysvec2_file(p, enc.as_ref()).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(n)) => n as i64,
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("panic inside crystal_ann_verify_file");
            -1
        }
    }
}

// ============================================================================
// 3. Multimodal ColPali / ColQwen2 MultiVecIndex (`MaxSim`)
// ============================================================================

pub struct MultiVecHandle {
    index: MultiVecIndex,
}

#[unsafe(no_mangle)]
pub extern "C" fn crystal_multivec_new(dims: usize, seed: u64) -> *mut MultiVecHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let s = if seed == 0 { 0xC01F_A110 } else { seed };
        MultiVecHandle {
            index: MultiVecIndex::new(dims, s),
        }
    }));
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(_) => {
            set_last_error("panic inside crystal_multivec_new");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_multivec_free(handle: *mut MultiVecHandle) {
    if !handle.is_null() {
        unsafe {
            let _ = Box::from_raw(handle);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_multivec_push_doc(
    handle: *mut MultiVecHandle,
    doc_id: u64,
    data: *const f32,
    num_patches: usize,
    dims: usize,
) -> i32 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        if handle.is_null() || data.is_null() || num_patches == 0 || dims == 0 {
            return Err("invalid arguments to crystal_multivec_push_doc".to_string());
        }
        let h = unsafe { &mut *handle };
        let flat = unsafe { slice::from_raw_parts(data, num_patches * dims) };
        let patches: Vec<Vec<f32>> = (0..num_patches)
            .map(|p| flat[p * dims..(p + 1) * dims].to_vec())
            .collect();
        h.index.push_document(doc_id, &patches);
        Ok(())
    }));
    match res {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("panic inside crystal_multivec_push_doc");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_multivec_search(
    handle: *mut MultiVecHandle,
    query_data: *const f32,
    num_tokens: usize,
    dims: usize,
    top_k: usize,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() || query_data.is_null() || num_tokens == 0 || dims == 0 {
            return Err("invalid arguments to crystal_multivec_search".to_string());
        }
        let h = unsafe { &*handle };
        let flat = unsafe { slice::from_raw_parts(query_data, num_tokens * dims) };
        let q_tokens: Vec<Vec<f32>> = (0..num_tokens)
            .map(|t| flat[t * dims..(t + 1) * dims].to_vec())
            .collect();
        let rep = h.index.search_maxsim(&q_tokens, top_k);
        let mut json = format!(
            "{{\"latency_ms\":{:.4},\"patches_scanned\":{},\"hits\":[",
            rep.latency_ms, rep.patches_scanned
        );
        for (i, hit) in rep.hits.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push_str(&format!(
                "{{\"doc_id\":{},\"score\":{:.6},\"patch_count\":{}}}",
                hit.doc_id, hit.maxsim_score, hit.patch_count
            ));
        }
        json.push_str("]}");
        Ok(json)
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_multivec_search");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_multivec_stats(handle: *mut MultiVecHandle) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null MultiVecHandle".to_string());
        }
        let h = unsafe { &*handle };
        let raw = h.index.raw_fp32_bytes();
        let comp = h.index.compressed_bytes();
        let ratio = if comp > 0 {
            raw as f64 / comp as f64
        } else {
            0.0
        };
        Ok(format!(
            "{{\"docs\":{},\"raw_fp32_bytes\":{},\"compressed_bytes\":{},\"compression_ratio\":{:.2}}}",
            h.index.doc_ids.len(),
            raw,
            comp,
            ratio
        ))
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_multivec_stats");
            ptr::null_mut()
        }
    }
}

// ============================================================================
// 4. Standalone CrystalVault Handle (Encrypted CRUD + Taxonomy + 1s Crypto-Shred)
// ============================================================================

pub struct CrystalVaultHandle {
    vault: Option<CrystalVault>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_vault_open(
    root_dir: *const c_char,
    namespace: *const c_char,
) -> *mut CrystalVaultHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(
        || -> Result<CrystalVaultHandle, String> {
            let dir = unsafe { req_cstr(root_dir, "root_dir")? };
            let ns = unsafe { opt_cstr(namespace)? }.unwrap_or("default");
            let vault = CrystalVault::open(dir, ns).map_err(|e| e.to_string())?;
            Ok(CrystalVaultHandle { vault: Some(vault) })
        },
    ));
    match res {
        Ok(Ok(h)) => Box::into_raw(Box::new(h)),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_vault_open");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_vault_close(handle: *mut CrystalVaultHandle) {
    if !handle.is_null() {
        unsafe {
            let _ = Box::from_raw(handle);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_vault_insert(
    handle: *mut CrystalVaultHandle,
    category: *const c_char,
    title: *const c_char,
    body: *const c_char,
    tags_csv: *const c_char,
    override_key: *const c_char,
) -> i64 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<u64, String> {
        if handle.is_null() {
            return Err("null CrystalVaultHandle".to_string());
        }
        let v = unsafe { &mut *handle }
            .vault
            .as_mut()
            .ok_or_else(|| "vault already shredded".to_string())?;
        let cat = unsafe { opt_cstr(category)? }.unwrap_or("uncategorized");
        let t = unsafe { opt_cstr(title)? }.unwrap_or("");
        let b = unsafe { opt_cstr(body)? }.unwrap_or("");
        let mut rec = NewRecord::new(cat, t, b);
        if let Some(csv) = unsafe { opt_cstr(tags_csv)? } {
            let tags: Vec<String> = csv
                .split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(str::to_string)
                .collect();
            rec = rec.with_tags(tags);
        }
        if let Some(ov) = unsafe { opt_cstr(override_key)? } {
            if !ov.is_empty() {
                rec = rec.with_override(ov);
            }
        }
        let saved = v.insert(rec).map_err(|e| e.to_string())?;
        Ok(saved.doc_id)
    }));
    match res {
        Ok(Ok(id)) => id as i64,
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("panic inside crystal_vault_insert");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_vault_get(
    handle: *mut CrystalVaultHandle,
    doc_id: u64,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null CrystalVaultHandle".to_string());
        }
        let v = unsafe { &*handle }
            .vault
            .as_ref()
            .ok_or_else(|| "vault already shredded".to_string())?;
        let Some(r) = v.get(doc_id) else {
            return Ok("null".to_string());
        };
        let tags_json: Vec<String> = r.tags.iter().map(|t| json_escape(t)).collect();
        Ok(format!(
            "{{\"doc_id\":{},\"version\":{},\"category\":{},\"title\":{},\"body\":{},\"tags\":[{}]}}",
            r.doc_id,
            r.version,
            json_escape(&r.category),
            json_escape(&r.title),
            json_escape(&r.body),
            tags_json.join(",")
        ))
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_vault_get");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_vault_search(
    handle: *mut CrystalVaultHandle,
    query: *const c_char,
    category_prefix: *const c_char,
    top_k: usize,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null CrystalVaultHandle".to_string());
        }
        let v = unsafe { &*handle }
            .vault
            .as_ref()
            .ok_or_else(|| "vault already shredded".to_string())?;
        let q = unsafe { opt_cstr(query)? }.unwrap_or("");
        let cat = unsafe { opt_cstr(category_prefix)? }.filter(|s| !s.is_empty());
        let hits = v.search(q, cat, top_k);
        let mut json = String::from("[");
        for (i, h) in hits.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push_str(&format!(
                "{{\"doc_id\":{},\"score\":{:.4},\"category\":{},\"title\":{},\"snippet\":{}}}",
                h.doc_id,
                h.score,
                json_escape(&h.category),
                json_escape(&h.title),
                json_escape(&h.snippet)
            ));
        }
        json.push(']');
        Ok(json)
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_vault_search");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_vault_delete(
    handle: *mut CrystalVaultHandle,
    doc_id: u64,
    hard: u8,
) -> i32 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<bool, String> {
        if handle.is_null() {
            return Err("null CrystalVaultHandle".to_string());
        }
        let v = unsafe { &mut *handle }
            .vault
            .as_mut()
            .ok_or_else(|| "vault already shredded".to_string())?;
        if hard != 0 {
            v.hard_delete(doc_id).map_err(|e| e.to_string())
        } else {
            v.soft_delete(doc_id).map_err(|e| e.to_string())
        }
    }));
    match res {
        Ok(Ok(deleted)) => i32::from(deleted),
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("panic inside crystal_vault_delete");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_vault_verify(handle: *mut CrystalVaultHandle) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null CrystalVaultHandle".to_string());
        }
        let v = unsafe { &*handle }
            .vault
            .as_ref()
            .ok_or_else(|| "vault already shredded".to_string())?;
        let hdr = v.verify_integrity().map_err(|e| e.to_string())?;
        let st = v.stats();
        Ok(format!(
            "{{\"namespace\":{},\"chunk_count\":{},\"plaintext_bytes\":{},\"disk_bytes\":{},\"active_docs\":{}}}",
            json_escape(&st.namespace),
            hdr.chunk_count,
            hdr.total_plaintext_len,
            st.encrypted_file_bytes,
            st.active_docs
        ))
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_vault_verify");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn crystal_vault_crypto_shred(
    handle: *mut CrystalVaultHandle,
) -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle.is_null() {
            return Err("null CrystalVaultHandle".to_string());
        }
        let v = unsafe { &mut *handle }
            .vault
            .take()
            .ok_or_else(|| "vault already shredded".to_string())?;
        let rcpt = v.crypto_shred().map_err(|e| e.to_string())?;
        Ok(format!(
            "{{\"namespace\":{},\"purged_records\":{},\"shredded_at\":{},\"receipt_sha256\":{}}}",
            json_escape(&rcpt.namespace),
            rcpt.purged_records,
            rcpt.shredded_at,
            json_escape(&rcpt.receipt_sha256)
        ))
    }));
    match res {
        Ok(Ok(s)) => to_owned_cstr(s),
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside crystal_vault_crypto_shred");
            ptr::null_mut()
        }
    }
}

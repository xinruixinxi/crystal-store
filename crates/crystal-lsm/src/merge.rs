// SPDX-License-Identifier: MIT OR Apache-2.0
//! Lossless multi-machine shard merging (`merge_batch` — 0-byte modification on existing master
//! shards, in-place 4-byte `shard_id` patch + CRC32C update + SHA-256 idempotency history)
//! and tiered small-shard compaction (`compact_small_shards`).

use crate::router::{build_global_bloom, build_global_term_router, patch_hot_shard_id_and_crc};
use crate::shard::{
    LsmDocInput, LsmShardWriter, ShardEncryption, ShardMeta, append_dedup_fingerprints,
    append_shard_manifest, load_dedup_index, load_shard_manifest, read_all_cold_docs,
    rewrite_shard_manifest_atomic, sanitize_tag, verify_shard_integrity,
};
use crystal_vault::sha256_hex;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug)]
pub struct MergeOptions {
    pub move_shards: bool,
    pub dry_run: bool,
    pub rebuild_indexes: bool,
    pub force_duplicate: bool,
}

impl Default for MergeOptions {
    fn default() -> Self {
        Self {
            move_shards: false,
            dry_run: false,
            rebuild_indexes: true,
            force_duplicate: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MergeReport {
    pub batch_sha256: String,
    pub skipped_already_merged: bool,
    pub shards_merged: usize,
    pub docs_merged: u64,
    pub new_fps_added: usize,
    pub first_new_shard_id: Option<u32>,
    pub last_new_shard_id: Option<u32>,
    pub elapsed_secs: f64,
}

/// Losslessly merge an external immutable shard batch into `master_dir`.
/// Existing shards in `master_dir` are never modified (0 bytes touched).
pub fn merge_batch(
    master_dir: &Path,
    source_dir: &Path,
    opts: &MergeOptions,
    encryption: Option<&ShardEncryption>,
) -> io::Result<MergeReport> {
    let t0 = Instant::now();
    let src_shards = load_shard_manifest(source_dir)?;
    if src_shards.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "source directory contains no shards in SHARD_MANIFEST.cman",
        ));
    }

    // Deduplicate manifest entries defensively by shard name
    let mut seen_names = HashSet::new();
    let mut unique_src = Vec::with_capacity(src_shards.len());
    for s in src_shards {
        if seen_names.insert(s.name.clone()) {
            unique_src.push(s);
        }
    }

    let mut fp_mat = String::new();
    for s in &unique_src {
        fp_mat.push_str(&format!(
            "{}:{}:{}:{}:{}\n",
            s.shard_id, s.name, s.doc_count, s.warm_post_bytes, s.cold_n0_bytes
        ));
    }
    let batch_sha256 = sha256_hex(fp_mat.as_bytes());

    let history = load_merge_history(master_dir);
    if !opts.force_duplicate && history.contains(&batch_sha256) {
        return Ok(MergeReport {
            batch_sha256,
            skipped_already_merged: true,
            shards_merged: 0,
            docs_merged: 0,
            new_fps_added: 0,
            first_new_shard_id: None,
            last_new_shard_id: None,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        });
    }

    // Pre-validate every incoming shard (magic + CRC32C / SCRYP002) BEFORE touching master_dir!
    for s in &unique_src {
        let seg_dir = source_dir.join("segments").join(&s.name);
        verify_shard_integrity(&seg_dir, encryption)?;
    }

    let master_shards = load_shard_manifest(master_dir).unwrap_or_default();
    let first_id = master_shards.iter().map(|m| m.shard_id).max().unwrap_or(0) + 1;
    let docs_merged: u64 = unique_src.iter().map(|s| s.doc_count as u64).sum();

    let master_fps = load_dedup_index(master_dir).unwrap_or_default();
    let src_fps = load_dedup_index(source_dir).unwrap_or_default();
    let new_fps: Vec<u128> = src_fps
        .into_iter()
        .filter(|fp| !master_fps.contains(fp))
        .collect();

    if opts.dry_run {
        return Ok(MergeReport {
            batch_sha256,
            skipped_already_merged: false,
            shards_merged: unique_src.len(),
            docs_merged,
            new_fps_added: new_fps.len(),
            first_new_shard_id: Some(first_id),
            last_new_shard_id: Some(first_id + unique_src.len() as u32 - 1),
            elapsed_secs: t0.elapsed().as_secs_f64(),
        });
    }

    fs::create_dir_all(master_dir.join("segments"))?;
    let mut last_id = first_id;
    for (offset, orig) in unique_src.iter().enumerate() {
        let new_id = first_id + offset as u32;
        last_id = new_id;
        let new_name = format!("seg_{:06}_{}", new_id, sanitize_tag(&orig.source_tag));
        let src_seg = source_dir.join("segments").join(&orig.name);
        let dst_seg = master_dir.join("segments").join(&new_name);
        if dst_seg.exists() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!(
                    "refusing to overwrite existing shard: {}",
                    dst_seg.display()
                ),
            ));
        }
        transfer_seg_dir(&src_seg, &dst_seg, opts.move_shards)?;
        patch_hot_shard_id_and_crc(&dst_seg.join("hot.cidx"), new_id)?;

        let mut updated = orig.clone();
        updated.shard_id = new_id;
        updated.name = new_name;
        append_shard_manifest(master_dir, &updated)?;
    }

    append_dedup_fingerprints(master_dir, &new_fps)?;
    append_merge_history(master_dir, &batch_sha256, unique_src.len(), docs_merged)?;

    if opts.rebuild_indexes {
        let _ = build_global_bloom(master_dir)?;
        let _ = build_global_term_router(master_dir)?;
    }

    Ok(MergeReport {
        batch_sha256,
        skipped_already_merged: false,
        shards_merged: unique_src.len(),
        docs_merged,
        new_fps_added: new_fps.len(),
        first_new_shard_id: Some(first_id),
        last_new_shard_id: Some(last_id),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[derive(Clone, Debug)]
pub struct CompactLsmReport {
    pub shards_before: usize,
    pub shards_after: usize,
    pub small_shards_merged: usize,
    pub new_dense_shards: usize,
    pub docs_compacted: u64,
    pub elapsed_secs: f64,
}

/// Tiered compaction: consolidates small fragmented shards (`doc_count <= max_small_docs`)
/// grouped by `source_tag` into dense shards of up to `target_shard_docs`, shrinking dictionary
/// duplication and `GLOBAL_TERM_ROUTER.cidx` size.
pub fn compact_small_shards(
    data_dir: &Path,
    max_small_docs: u32,
    target_shard_docs: usize,
    encryption: Option<ShardEncryption>,
) -> io::Result<CompactLsmReport> {
    let t0 = Instant::now();
    let shards = load_shard_manifest(data_dir)?;
    let shards_before = shards.len();

    let mut kept = Vec::new();
    let mut small_by_src: BTreeMap<String, Vec<ShardMeta>> = BTreeMap::new();
    for s in shards {
        if s.doc_count <= max_small_docs {
            small_by_src
                .entry(s.source_tag.clone())
                .or_default()
                .push(s);
        } else {
            kept.push(s);
        }
    }

    let mut to_compact: Vec<(String, Vec<ShardMeta>)> = Vec::new();
    for (src, group) in small_by_src {
        if group.len() >= 2 {
            to_compact.push((src, group));
        } else {
            kept.extend(group);
        }
    }

    if to_compact.is_empty() {
        return Ok(CompactLsmReport {
            shards_before,
            shards_after: shards_before,
            small_shards_merged: 0,
            new_dense_shards: 0,
            docs_compacted: 0,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        });
    }

    // Write newly compacted dense shards into a temporary staging store so we don't collide with dedup
    let stage_dir = data_dir.join(".compact_stage");
    let _ = fs::remove_dir_all(&stage_dir);
    fs::create_dir_all(stage_dir.join("segments"))?;

    let mut old_dirs_to_remove = Vec::new();
    let mut small_shards_merged = 0usize;
    let mut docs_compacted = 0u64;
    let mut new_metas = Vec::new();
    let mut next_id = load_shard_manifest(data_dir)?
        .iter()
        .map(|m| m.shard_id)
        .max()
        .unwrap_or(0)
        + 1;

    for (src, group) in to_compact {
        let mut writer = LsmShardWriter::open_with_options(
            &stage_dir,
            &src,
            target_shard_docs,
            encryption.clone(),
        )?;
        for old in &group {
            small_shards_merged += 1;
            let seg_dir = data_dir.join("segments").join(&old.name);
            let docs = read_all_cold_docs(&seg_dir, encryption.as_ref())?;
            for d in docs {
                docs_compacted += 1;
                writer.push_doc(LsmDocInput {
                    category: d.category,
                    title: d.title,
                    body: d.body,
                    tag: d.tag,
                })?;
            }
            old_dirs_to_remove.push(seg_dir);
        }
        writer.finish()?;

        for mut m in writer.flushed_shards {
            let new_id = next_id;
            next_id += 1;
            let new_name = format!("seg_{:06}_{}", new_id, sanitize_tag(&m.source_tag));
            let src_seg = stage_dir.join("segments").join(&m.name);
            let dst_seg = data_dir.join("segments").join(&new_name);
            transfer_seg_dir(&src_seg, &dst_seg, true)?;
            patch_hot_shard_id_and_crc(&dst_seg.join("hot.cidx"), new_id)?;
            m.shard_id = new_id;
            m.name = new_name;
            new_metas.push(m);
        }
    }

    let new_dense_shards = new_metas.len();
    kept.extend(new_metas);
    kept.sort_by_key(|m| m.shard_id);
    rewrite_shard_manifest_atomic(data_dir, &kept)?;

    for old_dir in old_dirs_to_remove {
        let _ = fs::remove_dir_all(&old_dir);
    }
    let _ = fs::remove_dir_all(&stage_dir);

    let _ = build_global_bloom(data_dir)?;
    let _ = build_global_term_router(data_dir)?;

    Ok(CompactLsmReport {
        shards_before,
        shards_after: kept.len(),
        small_shards_merged,
        new_dense_shards,
        docs_compacted,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

fn transfer_seg_dir(src_seg: &Path, dst_seg: &Path, move_shards: bool) -> io::Result<()> {
    if move_shards && fs::rename(src_seg, dst_seg).is_ok() {
        return Ok(());
    }
    fs::create_dir_all(dst_seg)?;
    for entry in fs::read_dir(src_seg)? {
        let ent = entry?;
        if ent.file_type()?.is_file() {
            let dst = dst_seg.join(ent.file_name());
            fs::copy(ent.path(), &dst)?;
        }
    }
    if move_shards {
        let _ = fs::remove_dir_all(src_seg);
    }
    Ok(())
}

fn load_merge_history(master_dir: &Path) -> HashSet<String> {
    let mut set = HashSet::new();
    let Ok(txt) = fs::read_to_string(master_dir.join("MERGE_HISTORY.log")) else {
        return set;
    };
    for line in txt.lines() {
        if let Some(hash) = line.split('\t').next() {
            let h = hash.trim();
            if h.len() == 64 {
                set.insert(h.to_string());
            }
        }
    }
    set
}

fn append_merge_history(
    master_dir: &Path,
    batch_sha256: &str,
    shards: usize,
    docs: u64,
) -> io::Result<()> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(master_dir.join("MERGE_HISTORY.log"))?;
    writeln!(f, "{}\t{}\t{}\t{}", batch_sha256, shards, docs, ts)?;
    f.sync_data()?;
    Ok(())
}

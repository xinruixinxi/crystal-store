// SPDX-License-Identifier: MIT OR Apache-2.0
//! Modular CLI command handlers and shared argument / key / filesystem helpers.

pub mod ann;
pub mod bench;
pub mod db;
pub mod hdc;
pub mod lsm;
pub mod vault;

use crystal_lsm::LsmDocInput;
use crystal_vault::{EnvelopeCrypto, SecretKey};
use std::fs;
use std::io;
use std::path::Path;

pub fn arg_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

pub fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

pub fn parse_tags(raw: Option<&str>) -> Vec<String> {
    raw.map(|s| {
        s.split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_string)
            .collect()
    })
    .unwrap_or_default()
}

/// Load a 32-byte master key from `path` (or auto-create one if `create_if_missing == true`),
/// and derive a domain-separated `EnvelopeCrypto` for `namespace`.
pub fn load_or_create_envelope_crypto(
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
    let salt_hash = crystal_vault::sha256(salt_seed.as_bytes());
    Ok(EnvelopeCrypto::from_master(
        &key,
        namespace,
        &salt_hash[..16],
    ))
}

/// Recursively collect readable source/markdown/text files under `root` as [`LsmDocInput`].
pub fn walk_collect_docs(root: &Path, cur: &Path, out: &mut Vec<LsmDocInput>) {
    let Ok(rd) = fs::read_dir(cur) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().to_string();
        if p.is_dir() {
            if matches!(
                name.as_str(),
                ".git" | "target" | "node_modules" | "dist" | "build" | "bin" | "obj"
            ) {
                continue;
            }
            walk_collect_docs(root, &p, out);
        } else if p.is_file() {
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !matches!(
                ext.as_str(),
                "rs" | "md"
                    | "txt"
                    | "toml"
                    | "json"
                    | "py"
                    | "go"
                    | "cs"
                    | "kt"
                    | "swift"
                    | "ts"
                    | "js"
                    | "html"
                    | "css"
                    | "c"
                    | "cpp"
                    | "h"
                    | "java"
            ) {
                continue;
            }
            if let Ok(meta) = ent.metadata() {
                if meta.len() == 0 || meta.len() > 256 * 1024 {
                    continue;
                }
            }
            if let Ok(text) = fs::read_to_string(&p) {
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                let cat = format!("code/{}", if ext.is_empty() { "text" } else { &ext });
                out.push(LsmDocInput::new(cat, rel, text));
            }
        }
    }
}

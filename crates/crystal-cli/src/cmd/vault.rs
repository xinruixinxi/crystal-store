// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 1 — Encrypted Vault CRUD & Taxonomy (`crystal vault ...`).

use crate::cmd::{arg_val, has_flag, parse_tags};
use crystal_vault::{CrystalVault, NewRecord, QueryFilter, RecordPatch, SortOrder};
use std::process;

pub fn run(args: &[String], usage: fn()) {
    if args.is_empty() {
        usage();
        return;
    }
    let sub = args[0].as_str();
    let rest = &args[1..];
    let dir = arg_val(rest, "--dir").unwrap_or("./vault_data");
    let ns = arg_val(rest, "--ns").unwrap_or("default");

    let mut vault = match CrystalVault::open(dir, ns) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[ERROR] open vault failed: {}", e);
            process::exit(1);
        }
    };

    match sub {
        "add" => {
            let mut rec = NewRecord::new(
                arg_val(rest, "--cat").unwrap_or("uncategorized"),
                arg_val(rest, "--title").unwrap_or(""),
                arg_val(rest, "--body").unwrap_or(""),
            )
            .with_tags(parse_tags(arg_val(rest, "--tags")));
            if let Some(ov) = arg_val(rest, "--override") {
                rec = rec.with_override(ov);
            }
            match vault.insert(rec) {
                Ok(r) => println!(
                    "[OK] doc_id={} v{} category={} tags=[{}]",
                    r.doc_id,
                    r.version,
                    r.category,
                    r.tags.join(",")
                ),
                Err(e) => {
                    eprintln!("[ERROR] {}", e);
                    process::exit(1);
                }
            }
        }
        "get" => {
            let id: u64 = arg_val(rest, "--id")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            match vault.get(id) {
                Some(r) => println!(
                    "doc_id={} v{} [{}] {}\ntags: [{}]\n\n{}",
                    r.doc_id,
                    r.version,
                    r.category,
                    r.title,
                    r.tags.join(", "),
                    r.body
                ),
                None => {
                    eprintln!("[NOT_FOUND] doc_id={}", id);
                    process::exit(1);
                }
            }
        }
        "list" => {
            let page = vault.query(&QueryFilter {
                category_prefix: arg_val(rest, "--cat").map(str::to_string),
                tags_all: parse_tags(arg_val(rest, "--tag")),
                keyword: arg_val(rest, "--kw").map(str::to_string),
                include_deleted: has_flag(rest, "--include-deleted"),
                sort: SortOrder::DocIdAsc,
                limit: arg_val(rest, "--limit").and_then(|s| s.parse().ok()),
                ..Default::default()
            });
            println!("Matched {} record(s):", page.total_matched);
            for r in page.items {
                println!(
                    "  #{:<4} v{:<2} [{}] {} (tags: {})",
                    r.doc_id,
                    r.version,
                    r.category,
                    r.title,
                    r.tags.join(",")
                );
            }
        }
        "search" => {
            let q = arg_val(rest, "--q").unwrap_or("");
            let top = arg_val(rest, "--top")
                .and_then(|s| s.parse().ok())
                .unwrap_or(10);
            for (i, h) in vault
                .search(q, arg_val(rest, "--cat"), top)
                .iter()
                .enumerate()
            {
                println!(
                    "  #{} [doc={} score={:.2}] [{}] {} — {}",
                    i + 1,
                    h.doc_id,
                    h.score,
                    h.category,
                    h.title,
                    h.snippet
                );
            }
        }
        "update" => {
            let id: u64 = arg_val(rest, "--id")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let patch = RecordPatch {
                category: arg_val(rest, "--cat").map(str::to_string),
                title: arg_val(rest, "--title").map(str::to_string),
                body: arg_val(rest, "--body").map(str::to_string),
                tags: arg_val(rest, "--tags").map(|s| parse_tags(Some(s))),
                ..Default::default()
            };
            match vault.update(id, patch) {
                Ok(r) => println!(
                    "[OK] updated doc_id={} -> v{} [{}] {}",
                    r.doc_id, r.version, r.category, r.title
                ),
                Err(e) => {
                    eprintln!("[ERROR] {}", e);
                    process::exit(1);
                }
            }
        }
        "mv-cat" => {
            let n = vault
                .rename_category_prefix(
                    arg_val(rest, "--from").unwrap_or(""),
                    arg_val(rest, "--to").unwrap_or(""),
                )
                .unwrap();
            println!("[OK] moved {} record(s)", n);
        }
        "categories" => {
            for c in vault.list_categories() {
                let indent = "  ".repeat(c.depth.saturating_sub(1));
                println!(
                    "{}{} (direct={}, subtree={}, {}B)",
                    indent, c.path, c.direct_docs, c.subtree_docs, c.subtree_bytes
                );
            }
        }
        "tags" => {
            for (t, cnt) in vault.list_tags() {
                println!("  #{:<24} {}", t, cnt);
            }
        }
        "delete" => {
            let id: u64 = arg_val(rest, "--id")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let ok = if has_flag(rest, "--hard") {
                vault.hard_delete(id).unwrap()
            } else {
                vault.soft_delete(id).unwrap()
            };
            println!("[{}] doc_id={}", if ok { "OK" } else { "NOOP" }, id);
        }
        "restore" => {
            let id: u64 = arg_val(rest, "--id")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            println!(
                "[{}]",
                if vault.restore(id).unwrap() {
                    "RESTORED"
                } else {
                    "NOOP"
                }
            );
        }
        "compact" => {
            let rep = vault.compact().unwrap();
            println!(
                "[OK] purged={} tombstones | active={} | bytes {} -> {}",
                rep.purged_tombstones, rep.active_docs, rep.bytes_before, rep.bytes_after
            );
        }
        "verify" => {
            let hdr = vault.verify_integrity().unwrap();
            let st = vault.stats();
            println!(
                "[OK] SCRYP002 VERIFIED: ns={} chunks={} plaintext={}B disk={}B active={}",
                st.namespace,
                hdr.chunk_count,
                hdr.total_plaintext_len,
                st.encrypted_file_bytes,
                st.active_docs
            );
        }
        "export" => {
            if arg_val(rest, "--format") == Some("jsonl") {
                print!("{}", vault.export_jsonl(arg_val(rest, "--cat")));
            } else {
                print!("{}", vault.export_markdown(arg_val(rest, "--cat")));
            }
        }
        "shred" => {
            if !has_flag(rest, "--yes") {
                eprintln!("[REFUSED] pass --yes to confirm irreversible crypto-shred.");
                process::exit(1);
            }
            let r = vault.crypto_shred().unwrap();
            println!(
                "[SHREDDED] ns={} purged={} receipt_sha256={}",
                r.namespace, r.purged_records, r.receipt_sha256
            );
        }
        other => {
            eprintln!("[ERROR] unknown vault subcommand: {}", other);
            process::exit(1);
        }
    }
}

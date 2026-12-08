// SPDX-License-Identifier: MIT OR Apache-2.0
//! `crystal` — Unified zero-dependency single-binary CLI for CrystalStore (`v0.4.0`):
//! `crystal db` (Unified 4-Way Engine) + `vault` + `lsm` + `hybrid` + `hdc` + `ann` + `bench`.

mod cmd;

use std::env;
use std::process;

#[cfg(windows)]
unsafe extern "system" {
    fn SetConsoleOutputCP(wCodePageID: u32) -> i32;
    fn SetConsoleCP(wCodePageID: u32) -> i32;
}

fn init_utf8() {
    #[cfg(windows)]
    unsafe {
        SetConsoleOutputCP(65001);
        SetConsoleCP(65001);
    }
}

fn usage() {
    println!("========================================================================");
    println!("  CrystalStore v0.4.0 (`crystal`) — Zero-Dep Pure-Rust AI Knowledge DB");
    println!("========================================================================");
    println!("Top-level modes:");
    println!("  1) Unified Database (`crystal db` — Vault + LSM + HDC + Disk-Backed ANN):");
    println!("     crystal db init        --dir <DB> [--ns default] [--key-file <KEY>]");
    println!(
        "     crystal db ingest      --dir <DB> --src <FOLDER> [--tag docs] [--flush 2000] [--no-hdc] [--key-file <KEY>]"
    );
    println!(
        "     crystal db add         --dir <DB> --cat <a/b> --title <T> --body <B> [--tags t1,t2] [--override doc:ID]"
    );
    println!(
        "     crystal db attach-vecs --dir <DB> --in <vecs.jsonl|vecs.fvecs> [--bits 4|1] [--key-file <KEY>]"
    );
    println!(
        "     crystal db search      --dir <DB> [--q <TEXT>] [--vec <[0.1,...]>] [--cat <PRE>] [--top 10] [--key-file <KEY>]"
    );
    println!("     crystal db stats       --dir <DB> [--ns default] [--key-file <KEY>]");
    println!("     crystal db verify      --dir <DB> [--ns default] [--key-file <KEY>]");
    println!();
    println!(
        "  2) Dense & Multimodal ANN (`crystal ann` — RaBitQ 1b/4b + Vamana + Disk FP16 Rerank):"
    );
    println!(
        "     crystal ann build      --in <vecs.jsonl|vecs.fvecs> --out <index.cvec[.scryp]> [--bits 4|1] [--key-file <KEY>]"
    );
    println!(
        "     crystal ann search     --index <index.cvec[.scryp]> --vec <[0.1,...]|q.jsonl> [--top 10] [--ef 64] [--oversample 4] [--key-file <KEY>]"
    );
    println!("     crystal ann verify     --index <index.cvec[.scryp]> [--key-file <KEY>]");
    println!(
        "     crystal ann bench      [--vecs 10000] [--dims 1024] [--queries 40] [--encrypted]"
    );
    println!();
    println!("  3) Instant 5-second reproducible benchmark (Vault + LSM + SCRYP002 + HDC):");
    println!("     crystal bench          [--docs 20000] [--hdc-vecs 2000] [--encrypted]");
    println!();
    println!("  4) Low-Level Standalone Engine Subcommands:");
    println!(
        "     crystal vault  <add|get|list|search|update|mv-cat|categories|tags|delete|restore|compact|verify|export|shred>"
    );
    println!("     crystal lsm    <ingest-dir|search|zoom|merge|compact|stats|verify>");
    println!(
        "     crystal hybrid search  --lsm <LSM_DIR> --vault <V_DIR> --ns <NS> --q <QUERY> [--cat <PRE>] [--top 10]"
    );
    println!("     crystal hdc    <index|search|hybrid|verify>");
    println!("========================================================================");
}

fn main() {
    init_utf8();
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        return;
    }

    match args[1].as_str() {
        "db" => cmd::db::run(&args[2..], usage),
        "ann" => cmd::ann::run(&args[2..], usage),
        "bench" => cmd::bench::run(&args[2..]),
        "vault" => cmd::vault::run(&args[2..], usage),
        "lsm" => cmd::lsm::run_lsm(&args[2..], usage),
        "hybrid" => cmd::lsm::run_hybrid(&args[2..], usage),
        "hdc" => cmd::hdc::run(&args[2..], usage),
        "-h" | "--help" | "help" => usage(),
        other => {
            eprintln!("Unknown command: {}", other);
            usage();
            process::exit(1);
        }
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Hierarchical category taxonomy (`a/b/c`) and normalized tag helpers.

use std::collections::{BTreeMap, BTreeSet};

pub const DEFAULT_CATEGORY: &str = "uncategorized";

/// Normalize a hierarchical category path (e.g. `" Code \\ Rust / Async "` -> `"code/rust/async"`).
pub fn normalize_category(raw: &str) -> String {
    let segs: Vec<String> = raw
        .replace('\\', "/")
        .split('/')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty() && s != "." && s != "..")
        .collect();
    if segs.is_empty() {
        DEFAULT_CATEGORY.to_string()
    } else {
        segs.join("/")
    }
}

/// Returns `true` if `category` equals `prefix` or is a descendant under `prefix/`.
/// Example: `"code/rust/async"` matches `"code"` and `"code/rust"`, but NOT `"code2"`.
pub fn category_matches_prefix(category: &str, prefix: &str) -> bool {
    let cat = normalize_category(category);
    let pre = normalize_category(prefix);
    if cat == pre {
        return true;
    }
    cat.len() > pre.len() && cat.starts_with(&pre) && cat.as_bytes()[pre.len()] == b'/'
}

/// Return all ancestor paths from top-level to leaf (inclusive).
/// Example: `"code/rust/async"` -> `["code", "code/rust", "code/rust/async"]`.
pub fn category_ancestors(category: &str) -> Vec<String> {
    let norm = normalize_category(category);
    let parts: Vec<&str> = norm.split('/').collect();
    let mut out = Vec::with_capacity(parts.len());
    let mut acc = String::new();
    for (idx, p) in parts.iter().enumerate() {
        if idx > 0 {
            acc.push('/');
        }
        acc.push_str(p);
        out.push(acc.clone());
    }
    out
}

/// Replace `old_prefix` with `new_prefix` if `category` belongs to the `old_prefix` subtree.
pub fn rewrite_category_prefix(
    category: &str,
    old_prefix: &str,
    new_prefix: &str,
) -> Option<String> {
    let cat = normalize_category(category);
    let old_p = normalize_category(old_prefix);
    let new_p = normalize_category(new_prefix);
    if cat == old_p {
        return Some(new_p);
    }
    if cat.len() > old_p.len() && cat.starts_with(&old_p) && cat.as_bytes()[old_p.len()] == b'/' {
        let rest = &cat[old_p.len()..]; // includes leading '/'
        return Some(format!("{}{}", new_p, rest));
    }
    None
}

/// Normalize, deduplicate, and sort a list of tags.
pub fn normalize_tags<I, S>(tags: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut set = BTreeSet::new();
    for t in tags {
        let clean = t.as_ref().trim().to_lowercase();
        if !clean.is_empty() {
            set.insert(clean);
        }
    }
    set.into_iter().collect()
}

/// Aggregated statistics for a category node in the taxonomy tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CategoryStat {
    pub path: String,
    pub depth: usize,
    pub direct_docs: usize,
    pub subtree_docs: usize,
    pub subtree_bytes: usize,
}

/// Compute hierarchical statistics across `(category, byte_size)` pairs.
pub fn build_category_stats<'a, I>(items: I) -> Vec<CategoryStat>
where
    I: IntoIterator<Item = (&'a str, usize)>,
{
    let mut direct: BTreeMap<String, usize> = BTreeMap::new();
    let mut subtree_docs: BTreeMap<String, usize> = BTreeMap::new();
    let mut subtree_bytes: BTreeMap<String, usize> = BTreeMap::new();

    for (cat, bytes) in items {
        let norm = normalize_category(cat);
        *direct.entry(norm.clone()).or_insert(0) += 1;
        for anc in category_ancestors(&norm) {
            *subtree_docs.entry(anc.clone()).or_insert(0) += 1;
            *subtree_bytes.entry(anc).or_insert(0) += bytes;
        }
    }

    subtree_docs
        .into_iter()
        .map(|(path, sub_d)| {
            let depth = path.split('/').count();
            CategoryStat {
                direct_docs: *direct.get(&path).unwrap_or(&0),
                subtree_docs: sub_d,
                subtree_bytes: *subtree_bytes.get(&path).unwrap_or(&0),
                path,
                depth,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taxonomy_normalization_prefix_and_stats() {
        assert_eq!(
            normalize_category("  Code\\Rust / Async/ "),
            "code/rust/async"
        );
        assert_eq!(normalize_category("   "), "uncategorized");
        assert!(category_matches_prefix("code/rust/async", "code"));
        assert!(category_matches_prefix("code/rust/async", "code/rust"));
        assert!(!category_matches_prefix("code2/rust", "code"));
        assert_eq!(
            rewrite_category_prefix("code/rust/async", "code/rust", "lang/rust"),
            Some("lang/rust/async".to_string())
        );

        let stats = build_category_stats([
            ("code/rust/async", 100),
            ("code/rust/crypto", 200),
            ("code/go", 50),
        ]);
        let root = stats.iter().find(|s| s.path == "code").unwrap();
        assert_eq!(root.direct_docs, 0);
        assert_eq!(root.subtree_docs, 3);
        assert_eq!(root.subtree_bytes, 350);
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-VRAM Multi-Scale Bilingual & Subword HDC Encoder.
//!
//! Combines three complementary algebraic channels into a single 512-byte 4096-bit `HyperVector`:
//! 1. **Whole-token basis vectors** (field-weighted: title > category > body)
//! 2. **Ordered bigram phrase binding** (`v[i] XOR permute(v[i+1], 1)`) for word-order sensitivity
//! 3. **Character 3-gram & 4-gram subword superposition** (ASCII/Latin + CJK bigrams) for
//!    morphological, typo-tolerant, compound-identifier, and fuzzy semantic recall — with
//!    **zero neural weights and zero external vocabulary files**.

use crate::vector::{BundleAccumulator, HyperVector};
use crystal_lsm::tokenize_bilingual;
use std::collections::HashSet;

const DOMAIN_WORD: u8 = 0x11;
const DOMAIN_SUBWORD_3: u8 = 0x23;
const DOMAIN_SUBWORD_4: u8 = 0x24;
const DOMAIN_CATEGORY: u8 = 0x31;

/// Configurable multi-scale hyperdimensional encoder.
#[derive(Debug, Clone)]
pub struct HdcEncoder {
    pub title_weight: i32,
    pub category_weight: i32,
    pub body_weight: i32,
    pub phrase_weight: i32,
    pub subword_weight: i32,
    pub max_body_tokens: usize,
    pub max_subwords: usize,
}

impl Default for HdcEncoder {
    fn default() -> Self {
        Self {
            title_weight: 4,
            category_weight: 2,
            body_weight: 2,
            phrase_weight: 2,
            subword_weight: 2,
            max_body_tokens: 192,
            max_subwords: 256,
        }
    }
}

impl HdcEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Encode a structured document (`category`, `title`, `body`) into a 512-byte `HyperVector`.
    pub fn encode_document(&self, category: &str, title: &str, body: &str) -> HyperVector {
        let mut acc = BundleAccumulator::new();

        // 1. Hierarchical category path segments
        for seg in category.split('/').filter(|s| s.len() >= 2) {
            let low = seg.to_ascii_lowercase();
            let hv = HyperVector::from_symbol(DOMAIN_CATEGORY, low.as_bytes());
            acc.add_weighted(&hv, self.category_weight);
        }

        // 2. Title: whole tokens + ordered phrase bigrams + subword n-grams (highest weight)
        let title_toks = tokenize_bilingual(title);
        self.bundle_token_stream(&mut acc, &title_toks, self.title_weight, self.phrase_weight);
        self.bundle_subwords(
            &mut acc,
            title,
            self.subword_weight + 1,
            self.max_subwords / 2,
        );

        // 3. Body: deduplicated/capped whole tokens + ordered phrase bigrams + subword n-grams
        let mut body_toks = tokenize_bilingual(body);
        if body_toks.len() > self.max_body_tokens {
            body_toks.truncate(self.max_body_tokens);
        }
        self.bundle_token_stream(&mut acc, &body_toks, self.body_weight, 1);
        let body_prefix: String = body.chars().take(1024).collect();
        self.bundle_subwords(
            &mut acc,
            &body_prefix,
            self.subword_weight,
            self.max_subwords,
        );

        acc.finalize()
    }

    /// Encode a free-form search query into a 512-byte `HyperVector`.
    pub fn encode_query(&self, query: &str) -> HyperVector {
        let mut acc = BundleAccumulator::new();
        let toks = tokenize_bilingual(query);
        self.bundle_token_stream(&mut acc, &toks, self.title_weight, self.phrase_weight);
        self.bundle_subwords(&mut acc, query, self.subword_weight + 1, self.max_subwords);
        acc.finalize()
    }

    fn bundle_token_stream(
        &self,
        acc: &mut BundleAccumulator,
        tokens: &[String],
        word_weight: i32,
        phrase_weight: i32,
    ) {
        if tokens.is_empty() {
            return;
        }
        let mut seen_words: HashSet<&str> = HashSet::with_capacity(tokens.len());
        let mut prev_hv: Option<HyperVector> = None;

        for tok in tokens {
            let hv = HyperVector::from_symbol(DOMAIN_WORD, tok.as_bytes());
            if seen_words.insert(tok.as_str()) {
                acc.add_weighted(&hv, word_weight);
            }
            if phrase_weight > 0 {
                if let Some(prev) = prev_hv {
                    // Positional phrase binding: v[i-1] XOR permute(v[i], 1)
                    let phrase_hv = prev.bind(&hv.permute(1));
                    acc.add_weighted(&phrase_hv, phrase_weight);
                }
            }
            prev_hv = Some(hv);
        }
    }

    fn bundle_subwords(&self, acc: &mut BundleAccumulator, text: &str, weight: i32, limit: usize) {
        if weight <= 0 || limit == 0 {
            return;
        }
        let mut added = 0usize;
        let mut seen: HashSet<String> = HashSet::with_capacity(limit.min(128));

        // Split into contiguous alphanumeric runs for ASCII/Latin 3-grams & 4-grams
        let mut run = String::new();
        let mut flush_run = |r: &mut String, added: &mut usize| {
            let chars: Vec<char> = r.chars().collect();
            if chars.len() >= 3 {
                // Character 3-grams (e.g. "enc", "ncr", "cry", "ryp", "ypt")
                for w in chars.windows(3) {
                    if *added >= limit {
                        break;
                    }
                    let g: String = w.iter().collect();
                    if seen.insert(g.clone()) {
                        let hv = HyperVector::from_symbol(DOMAIN_SUBWORD_3, g.as_bytes());
                        acc.add_weighted(&hv, weight);
                        *added += 1;
                    }
                }
            }
            if chars.len() >= 4 {
                // Character 4-grams sharpen specificity while bridging morphology
                for w in chars.windows(4) {
                    if *added >= limit {
                        break;
                    }
                    let g: String = w.iter().collect();
                    if seen.insert(g.clone()) {
                        let hv = HyperVector::from_symbol(DOMAIN_SUBWORD_4, g.as_bytes());
                        acc.add_weighted(&hv, weight);
                        *added += 1;
                    }
                }
            }
            r.clear();
        };

        let mut cjk_chars: Vec<char> = Vec::new();
        for ch in text.chars() {
            if ch.is_ascii_alphanumeric() {
                run.push(ch.to_ascii_lowercase());
            } else {
                if !run.is_empty() {
                    flush_run(&mut run, &mut added);
                }
                if is_cjk(ch) {
                    cjk_chars.push(ch);
                }
            }
        }
        if !run.is_empty() {
            flush_run(&mut run, &mut added);
        }

        // CJK character unigrams & overlapping bigrams (handles Chinese/Japanese/Korean phrasing)
        for &c in &cjk_chars {
            if added >= limit {
                break;
            }
            let s = c.to_string();
            if seen.insert(s.clone()) {
                let hv = HyperVector::from_symbol(DOMAIN_SUBWORD_3, s.as_bytes());
                acc.add_weighted(&hv, weight);
                added += 1;
            }
        }
        for w in cjk_chars.windows(2) {
            if added >= limit {
                break;
            }
            let mut s = String::with_capacity(8);
            s.push(w[0]);
            s.push(w[1]);
            if seen.insert(s.clone()) {
                let hv = HyperVector::from_symbol(DOMAIN_SUBWORD_4, s.as_bytes());
                acc.add_weighted(&hv, weight + 1);
                added += 1;
            }
        }
    }
}

#[inline]
fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x3040..=0x30FF
            | 0xAC00..=0xD7AF
    )
}

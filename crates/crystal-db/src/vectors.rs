// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-dependency real-world vector I/O codecs for `crystal-db` & `crystal-cli`:
//!
//! 1. **`.fvecs`**: Standard little-endian binary format (`[dim: u32][f32 * dim]` repeated)
//!    used across SIFT1M / GIST1M / ANN-Benchmarks / Faiss / DiskANN datasets.
//! 2. **`.jsonl`**: Line-delimited JSON embeddings (`{"id": 42, "vector": [0.1, -0.2, ...]}`
//!    or `"embedding"` key) compatible with OpenAI, Ollama, BGE-M3, Qwen3-Embedding, and ColPali pipelines.

use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

/// `(dims, Vec<(doc_id, f32_vector)>)` returned by `.fvecs` / `.jsonl` loaders.
pub type VectorBatch = (usize, Vec<(u64, Vec<f32>)>);

/// Read vectors from a standard `.fvecs` binary file (`doc_id = 0..N`).
pub fn read_fvecs(path: impl AsRef<Path>) -> io::Result<VectorBatch> {
    let mut reader = BufReader::new(File::open(path.as_ref())?);
    let mut dims: Option<usize> = None;
    let mut out = Vec::new();
    let mut dim_buf = [0u8; 4];

    loop {
        match reader.read_exact(&mut dim_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let d = u32::from_le_bytes(dim_buf) as usize;
        if d == 0 || d > 65_536 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid fvecs dimension: {d}"),
            ));
        }
        if let Some(prev) = dims {
            if prev != d {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("inconsistent fvecs dimensions: expected {prev}, got {d}"),
                ));
            }
        } else {
            dims = Some(d);
        }

        let mut raw = vec![0u8; d * 4];
        reader.read_exact(&mut raw)?;
        let mut vec_f32 = Vec::with_capacity(d);
        for chunk in raw.chunks_exact(4) {
            vec_f32.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let id = out.len() as u64;
        out.push((id, vec_f32));
    }

    let d = dims.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty fvecs file"))?;
    Ok((d, out))
}

/// Write vectors in standard little-endian `.fvecs` binary format.
pub fn write_fvecs(path: impl AsRef<Path>, vectors: &[(u64, Vec<f32>)]) -> io::Result<usize> {
    let mut bw = BufWriter::new(File::create(path.as_ref())?);
    for (_, v) in vectors {
        bw.write_all(&(v.len() as u32).to_le_bytes())?;
        for &x in v {
            bw.write_all(&x.to_le_bytes())?;
        }
    }
    bw.flush()?;
    Ok(vectors.len())
}

/// Read `(doc_id, Vec<f32>)` records from a zero-dep JSONL file.
///
/// Accepts lines such as:
/// - `{"id": 101, "vector": [0.12, -0.34, ...]}`
/// - `{"id": 101, "embedding": [0.12, -0.34, ...]}`
/// - `[0.12, -0.34, ...]` (auto-assigned sequential `doc_id`)
pub fn read_jsonl_embeddings(path: impl AsRef<Path>) -> io::Result<VectorBatch> {
    let reader = BufReader::new(File::open(path.as_ref())?);
    let mut out = Vec::new();
    let mut dims: Option<usize> = None;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let (id, vec) = parse_jsonl_embedding_line(trimmed, line_idx as u64)?;
        if vec.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("empty vector at line {}", line_idx + 1),
            ));
        }
        if let Some(prev) = dims {
            if prev != vec.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "inconsistent vector dimensions at line {}: expected {prev}, got {}",
                        line_idx + 1,
                        vec.len()
                    ),
                ));
            }
        } else {
            dims = Some(vec.len());
        }
        out.push((id, vec));
    }

    let d = dims.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty jsonl file"))?;
    Ok((d, out))
}

/// Write `(doc_id, Vec<f32>)` records as portable JSONL (`{"id": N, "vector": [...]}`).
pub fn write_jsonl_embeddings(
    path: impl AsRef<Path>,
    vectors: &[(u64, Vec<f32>)],
) -> io::Result<usize> {
    let mut bw = BufWriter::new(File::create(path.as_ref())?);
    for (id, v) in vectors {
        write!(bw, "{{\"id\":{id},\"vector\":[")?;
        for (i, &x) in v.iter().enumerate() {
            if i > 0 {
                bw.write_all(b",")?;
            }
            write!(bw, "{x:.6}")?;
        }
        writeln!(bw, "]}}")?;
    }
    bw.flush()?;
    Ok(vectors.len())
}

/// Parse a single query vector from CSV (`0.1,-0.2,0.3`), JSON array (`[0.1, -0.2]`),
/// or JSON object (`{"vector": [...]}`).
pub fn parse_query_vector(input: &str) -> io::Result<Vec<f32>> {
    let trimmed = input.trim();
    if trimmed.starts_with('{') {
        let (_, v) = parse_jsonl_embedding_line(trimmed, 0)?;
        return Ok(v);
    }
    let body = trimmed
        .strip_prefix('[')
        .unwrap_or(trimmed)
        .strip_suffix(']')
        .unwrap_or(trimmed);
    parse_float_list(body)
}

/// Auto-detect `.fvecs` vs `.jsonl` by file extension and load `(dims, vectors)`.
pub fn load_vectors_auto(path: impl AsRef<Path>) -> io::Result<VectorBatch> {
    let p = path.as_ref();
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "fvecs" {
        read_fvecs(p)
    } else {
        read_jsonl_embeddings(p)
    }
}

fn parse_jsonl_embedding_line(line: &str, fallback_id: u64) -> io::Result<(u64, Vec<f32>)> {
    if line.starts_with('[') && line.ends_with(']') {
        return Ok((fallback_id, parse_float_list(&line[1..line.len() - 1])?));
    }

    let id = extract_u64_field(line, "\"id\"").unwrap_or(fallback_id);
    let vec_slice = extract_array_after_key(line, "\"vector\"")
        .or_else(|| extract_array_after_key(line, "\"embedding\""))
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "JSONL line missing \"vector\" or \"embedding\" float array",
            )
        })?;
    let vec = parse_float_list(vec_slice)?;
    Ok((id, vec))
}

fn extract_u64_field(line: &str, key: &str) -> Option<u64> {
    let pos = line.find(key)? + key.len();
    let rest = line[pos..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let digits: String = rest
        .chars()
        .skip_while(|c| *c == '"')
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<u64>().ok()
}

fn extract_array_after_key<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let pos = line.find(key)? + key.len();
    let rest = &line[pos..];
    let start = rest.find('[')? + 1;
    let after = &rest[start..];
    let end = after.find(']')?;
    Some(&after[..end])
}

fn parse_float_list(slice: &str) -> io::Result<Vec<f32>> {
    let mut out = Vec::new();
    for tok in slice.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let val = t.parse::<f32>().map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid float '{t}': {e}"),
            )
        })?;
        out.push(val);
    }
    Ok(out)
}

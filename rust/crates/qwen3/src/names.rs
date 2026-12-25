//! A Qwen3 dense checkpoint's names and host reads: its config, the reranker's
//! `model.` scope, head rows as fp32.
//!
//! Port of `zig/src/families/qwen3/names.zig` (116 lines).

use std::collections::BTreeMap;
use std::path::Path;

use tensorfold_safetensors::dtype::DType;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    Io,
    BadSafetensors,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::Io => "Io",
            Error::BadSafetensors => "BadSafetensors",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

struct Loaded {
    bytes: Vec<u8>,
    data_start: usize,
    entries: BTreeMap<String, tensorfold_safetensors::safetensors::Entry>,
}

fn open(dir: &Path) -> Result<Loaded, Error> {
    let path = dir.join("model.safetensors");
    let bytes = std::fs::read(&path).map_err(|_| Error::Io)?;
    if bytes.len() < 8 {
        return Err(Error::BadSafetensors);
    }
    let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let body = usize::try_from(hlen).map_err(|_| Error::BadSafetensors)?;
    if body > bytes.len() - 8 {
        return Err(Error::BadSafetensors);
    }
    let header = std::str::from_utf8(&bytes[8..8 + body]).map_err(|_| Error::BadSafetensors)?;
    let parsed = tensorfold_safetensors::safetensors::parse_header(header, bytes.len() - 8 - body)
        .map_err(|_| Error::BadSafetensors)?;
    let entries = parsed.into_iter().collect();
    Ok(Loaded {
        bytes,
        data_start: 8 + body,
        entries,
    })
}

/// The reranker's save keeps the base model under `model.` (beside `lm_head`);
/// the embedding's has no prefix.
///
/// Upstream: `names.zig  pub fn scopeOf`.
#[must_use]
pub fn scope_of(entries: &BTreeMap<String, tensorfold_safetensors::safetensors::Entry>) -> &'static str {
    if entries.contains_key("model.embed_tokens.weight") {
        "model."
    } else {
        ""
    }
}

/// The head rows' stored name: `lm_head.weight`, or the embedding's (prefixed
/// as the checkpoint stores it) when tied.
///
/// Upstream: `names.zig  pub fn headKey`.
#[must_use]
pub fn head_key(tied: bool, scope: &str) -> String {
    if !tied {
        return "lm_head.weight".to_string();
    }
    if scope.is_empty() {
        "embed_tokens.weight".to_string()
    } else {
        format!("{scope}embed_tokens.weight")
    }
}

/// Upstream: `names.zig  pub fn readSpec`.
pub fn read_spec(dir: &Path) -> Result<crate::config::Spec, crate::config::Error> {
    let bytes = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|_| crate::config::Error::InvalidConfig)?;
    crate::config::parse(&bytes)
}

fn to_f32(bytes: &[u8], dtype: DType) -> Result<Vec<f32>, Error> {
    match dtype {
        DType::BF16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()),
        DType::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        _ => Err(Error::UnexpectedTensor),
    }
}

/// The 1-D tensor `key` as fp32 host values.
///
/// Upstream: `names.zig  pub fn readVector`.
pub fn read_vector(dir: &Path, key: &str) -> Result<Vec<f32>, Error> {
    let l = open(dir)?;
    let e = l.entries.get(key).ok_or(Error::UnexpectedTensor)?;
    if e.shape.len() != 1 {
        return Err(Error::UnexpectedTensor);
    }
    let bytes = &l.bytes[l.data_start + e.start..l.data_start + e.end];
    to_f32(bytes, e.dtype)
}

/// Rows `rows` of the 2-D tensor `key` as fp32 host values, row after row.
///
/// Upstream: `names.zig  pub fn readRows`.
pub fn read_rows(dir: &Path, key: &str, rows: &[u32]) -> Result<Vec<f32>, Error> {
    let l = open(dir)?;
    let e = l.entries.get(key).ok_or(Error::UnexpectedTensor)?;
    if e.shape.len() != 2 {
        return Err(Error::UnexpectedTensor);
    }
    let width = e.shape[1];
    let size = e.dtype.size();
    let mut out = Vec::with_capacity(rows.len() * width);
    for &r in rows {
        let r = r as usize;
        if r >= e.shape[0] {
            return Err(Error::UnexpectedTensor);
        }
        let start = e.start + r * width * size;
        let end = start + width * size;
        let bytes = &l.bytes[l.data_start + start..l.data_start + end];
        out.extend(to_f32(bytes, e.dtype)?);
    }
    Ok(out)
}

/// Port helper: entries of the model file for scope checks in tests.
pub fn entries_of(dir: &Path) -> Result<BTreeMap<String, tensorfold_safetensors::safetensors::Entry>, Error> {
    Ok(open(dir)?.entries)
}

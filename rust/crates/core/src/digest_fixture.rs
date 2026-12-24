//! Local deterministic checkpoint fixtures and order-independent cache
//! record comparisons for CPU checks.
//!
//! Port of `zig/src/core/digest_fixture.zig` (57 lines). Test-only: upstream
//! imports it from the checkpoint parallel walks.

use std::fmt;
use std::io::Read;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::digest_cache;
use crate::digest_key::Key;

/// Why a fixture or record comparison failed.
///
/// Upstream's error set (`BadFixtureSize`, the comparison refusals and the
/// wrapped I/O and cache causes).
#[derive(Debug)]
pub enum FixtureError {
    BadFixtureSize,
    DifferentRecordCount,
    DifferentDigest,
    MissingRecord,
    Io(std::io::Error),
    Cache(digest_cache::Error),
}

impl fmt::Display for FixtureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FixtureError::BadFixtureSize => f.write_str("BadFixtureSize"),
            FixtureError::DifferentRecordCount => f.write_str("DifferentRecordCount"),
            FixtureError::DifferentDigest => f.write_str("DifferentDigest"),
            FixtureError::MissingRecord => f.write_str("MissingRecord"),
            FixtureError::Io(e) => write!(f, "{e}"),
            FixtureError::Cache(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for FixtureError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            FixtureError::Io(e) => Some(e),
            FixtureError::Cache(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for FixtureError {
    fn from(e: std::io::Error) -> FixtureError {
        FixtureError::Io(e)
    }
}

impl From<digest_cache::Error> for FixtureError {
    fn from(e: digest_cache::Error) -> FixtureError {
        FixtureError::Cache(e)
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Write `files` numbered shards with a dense and an expert tensor, an index
/// naming each, a config and an export manifest.
///
/// Upstream: `digest_fixture.zig:5  pub fn write`.
///
/// # Errors
/// [`FixtureError::BadFixtureSize`] for a payload under two bytes or odd, or
/// an I/O failure writing the fixture.
pub fn write(dir: &Path, files: usize, payload: usize) -> Result<(), FixtureError> {
    if payload < 2 || payload % 2 != 0 {
        return Err(FixtureError::BadFixtureSize);
    }
    let half = payload / 2;
    let header = format!(
        "{{\"dense\":{{\"dtype\":\"U8\",\"shape\":[{half}],\"data_offsets\":[0,{half}]}},\
\"m.layers.1.mixer.experts.0.up_proj.weight\":{{\"dtype\":\"U8\",\"shape\":[{half}],\
\"data_offsets\":[{half},{payload}]}}}}"
    );
    let mut bytes = vec![0u8; 8 + header.len() + payload];
    bytes[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
    bytes[8..8 + header.len()].copy_from_slice(header.as_bytes());
    let body_start = 8 + header.len();
    let mut index = String::from("{\"weight_map\":{");
    let mut manifest = String::from("{\"files\":{");
    for i in 0..files {
        let name = format!("model-{i}.safetensors");
        for (at, b) in bytes[body_start..].iter_mut().enumerate() {
            *b = (at.wrapping_mul(17).wrapping_add(i)) as u8;
        }
        std::fs::write(dir.join(&name), &bytes)?;
        let hash: [u8; 32] = Sha256::digest(&bytes).into();
        let comma = if i == 0 { "" } else { "," };
        index.push_str(&format!("{comma}\"tensor-{i}\":\"{name}\""));
        manifest.push_str(&format!(
            "{comma}\"{name}\":{{\"sha256\":\"{}\"}}",
            hex_lower(&hash)
        ));
    }
    index.push_str("}}");
    manifest.push_str("}}");
    std::fs::write(dir.join("config.json"), "{}")?;
    std::fs::write(dir.join("model.safetensors.index.json"), index)?;
    std::fs::write(dir.join("tensorfold-export-manifest.json"), manifest)?;
    Ok(())
}

fn read_bounded(path: &Path, max: usize) -> Result<Vec<u8>, FixtureError> {
    let file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(max as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > max {
        return Err(FixtureError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "StreamTooLong",
        )));
    }
    Ok(bytes)
}

/// The persisted records of two cache roots, order-independent and equal.
///
/// Upstream: `digest_fixture.zig:37  pub fn equalRecords`.
///
/// # Errors
/// A differing record count, digest, missing key, unreadable index or corrupt
/// cache index.
pub fn equal_records(first: &Path, second: &Path, count: usize) -> Result<(), FixtureError> {
    let mut sets: Vec<Vec<digest_cache::Record>> = Vec::with_capacity(2);
    for root in [first, second] {
        let bytes = read_bounded(&root.join("index.bin"), digest_cache::MAX_BYTES)?;
        sets.push(digest_cache::decode(&bytes)?);
    }
    if sets[0].len() != count || sets[1].len() != count {
        return Err(FixtureError::DifferentRecordCount);
    }
    for one in &sets[0] {
        let mut found = false;
        for two in &sets[1] {
            if Key::equal(one.key, two.key) {
                if one.value != two.value {
                    return Err(FixtureError::DifferentDigest);
                }
                found = true;
            }
        }
        if !found {
            return Err(FixtureError::MissingRecord);
        }
    }
    Ok(())
}

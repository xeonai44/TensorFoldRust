//! What a looped run adds to a Qwen's memory: the adapter's device weights
//! and the workspace the extra passes keep.
//!
//! Port of `zig/src/families/qwen3_5/looped_memory.zig` (111 lines).

use crate::looped_adapter;
use crate::looped_config::{self, Adapter};
use crate::looped_dims::{self, Dims};
use serde_json::Value;

/// The looped-memory refusals (upstream's error names plus file reading).
#[derive(Debug)]
pub enum Error {
    BadBaseConfig,
    BadLoopCount,
    BadAdapterPath,
    BadAdapterConfig,
    UnsupportedAdapterLayout,
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadBaseConfig => f.write_str("BadBaseConfig"),
            Error::BadLoopCount => f.write_str("BadLoopCount"),
            Error::BadAdapterPath => f.write_str("BadAdapterPath"),
            Error::BadAdapterConfig => f.write_str("BadAdapterConfig"),
            Error::UnsupportedAdapterLayout => f.write_str("UnsupportedAdapterLayout"),
            Error::Io(e) => e.fmt(f),
            Error::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

impl From<looped_config::Error> for Error {
    fn from(e: looped_config::Error) -> Self {
        match e {
            looped_config::Error::BadLoopCount => Error::BadLoopCount,
            looped_config::Error::BadAdapterConfig => Error::BadAdapterConfig,
            looped_config::Error::UnsupportedAdapterMode => Error::UnsupportedAdapterLayout,
            looped_config::Error::UnsupportedAdapterLayout => Error::UnsupportedAdapterLayout,
        }
    }
}

impl From<looped_dims::Error> for Error {
    fn from(e: looped_dims::Error) -> Self {
        match e {
            looped_dims::Error::BadBaseConfig => Error::BadBaseConfig,
            looped_dims::Error::UnsupportedAdapterLayout => Error::UnsupportedAdapterLayout,
        }
    }
}

fn too_big() -> Error {
    looped_config::say("the adapter's device bytes overflow for this base config.json");
    Error::BadBaseConfig
}

/// A running byte total whose every product and sum is checked.
struct Total {
    n: usize,
}

impl Total {
    fn add(&mut self, bytes: usize) -> Result<(), Error> {
        self.n = self.n.checked_add(bytes).ok_or_else(too_big)?;
        Ok(())
    }

    fn times(&mut self, count: usize, bytes: usize) -> Result<(), Error> {
        self.add(count.checked_mul(bytes).ok_or_else(too_big)?)
    }
}

/// One device tensor: its element count times its element size, padded to
/// the arena's 256-byte grain.
fn tensor(factors: &[usize]) -> Result<usize, Error> {
    let mut n: usize = 1;
    for &f in factors {
        n = n.checked_mul(f).ok_or_else(too_big)?;
    }
    n = n.checked_add(255).ok_or_else(too_big)?;
    Ok(n & !255)
}

/// Arena bytes of the adapter's device weights at `passes` loops: shared
/// tensors once, gates and LoRA b once a pass.
///
/// Upstream: `looped_memory.zig:29  pub fn weightBytes`.
pub fn weight_bytes(a: Adapter, d: Dims, passes: usize) -> Result<usize, Error> {
    if passes < 1 {
        return Err(Error::BadLoopCount);
    }
    let extra = passes - 1;
    let h = d.hidden;
    let mut t = Total { n: 0 };
    t.add(tensor(&[a.entry_rank, 2, h, 4])?)?;
    t.add(tensor(&[h, a.entry_rank, 4])?)?;
    t.times(2 + 2 * extra, tensor(&[h, 4])?)?;
    for i in 0..a.core_len() {
        t.times(2, tensor(&[a.mixer_rank, h, 4])?)?;
        t.times(1 + 2 * extra, tensor(&[h, 4])?)?;
        let linear = (a.core_start + i) % 4 != 3;
        for p in looped_adapter::projections(d, linear) {
            t.add(tensor(&[p.input, a.lora_rank, 2])?)?;
            t.times(extra, tensor(&[a.lora_rank, p.out, 2])?)?;
        }
    }
    for j in 0..a.coda_lora_layers {
        let linear = (a.core_end + j) % 4 != 3;
        for p in looped_adapter::projections(d, linear) {
            t.add(tensor(&[p.input, a.coda_lora_rank, 2])?)?;
            t.add(tensor(&[a.coda_lora_rank, p.out, 2])?)?;
        }
    }
    Ok(t.n)
}

/// Scratch bytes for `rows` rows: the anchor, the last pass's output, the
/// entry and mixer bottleneck and a LoRA's.
///
/// Upstream: `looped_memory.zig:59  pub fn workspaceBytes`.
pub fn workspace_bytes(a: Adapter, d: Dims, rows: usize) -> Result<usize, Error> {
    let mut t = Total { n: 0 };
    t.times(2, tensor(&[rows, d.hidden, 2])?)?;
    t.add(tensor(&[rows, a.mixer_rank, 4])?)?;
    t.add(tensor(&[rows, a.lora_rank, 2])?)?;
    Ok(t.n)
}

/// The adapter's settings from the JSON beside `path`
/// (`ckpt_200.safetensors` is read with `ckpt_200.json`).
///
/// Upstream: `looped_memory.zig:66  pub fn readAdapter`.
pub fn read_adapter(path: &str) -> Result<Adapter, Error> {
    let suffix = ".safetensors";
    let Some(stem) = path.strip_suffix(suffix) else {
        return Err(Error::BadAdapterPath);
    };
    let json_path = format!("{stem}.json");
    let text = std::fs::read_to_string(&json_path)?;
    if text.len() > 1 << 20 {
        return Err(Error::BadAdapterConfig);
    }
    let doc: Value = serde_json::from_str(&text)?;
    Ok(looped_config::parse_adapter(&doc)?)
}

/// The base layer widths from `dir`'s config.json.
///
/// Upstream: `looped_memory.zig:79  pub fn readDims`.
pub fn read_dims(dir: &str) -> Result<Dims, Error> {
    let path = std::path::Path::new(dir).join("config.json");
    let text = std::fs::read_to_string(path)?;
    let doc: Value = serde_json::from_str(&text)?;
    Ok(looped_dims::from_config(&doc)?)
}

/// What `--loop-adapter` adds to the preflight's weight bytes: nothing
/// unless it runs with `--loops` 2 or more.
///
/// Upstream: `looped_memory.zig:89  pub fn extraBytes`.
pub fn extra_bytes(
    dir: &str,
    loops: Option<u32>,
    path: Option<&str>,
    rows: usize,
) -> Result<u64, Error> {
    let Some(p) = path else { return Ok(0) };
    let Some(n) = loops else { return Ok(0) };
    if n < 2 {
        return Ok(0);
    }
    let a = read_adapter(p)?;
    let d = read_dims(dir)?;
    let n = looped_config::passes(a, n as usize)?;
    let mut t = Total { n: 0 };
    t.add(weight_bytes(a, d, n)?)?;
    t.add(workspace_bytes(a, d, rows)?)?;
    Ok(t.n as u64)
}

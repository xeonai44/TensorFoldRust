//! Inkling 2 Small's text geometry and mixed-width EXL3 pack contract.
//!
//! Port of `zig/src/families/inkling2/exl3_config.zig` (160 lines).

use crate::config;
use crate::plan::{self, Precision};

pub const HIDDEN: usize = 4608;
pub const INTERMEDIATE: usize = 2304;
pub const LAYERS: usize = 48;
pub const EXPERTS: usize = 384;
pub const TOPK: usize = 8;
pub const VOCAB: usize = 201024;
pub const VOCABULARY: usize = 200058;
pub const BLOCK_SIZE: usize = 6;
pub const LOCAL_WINDOW: usize = 1024;
pub const MAXIMUM_CONTEXT: usize = 1_048_576;
pub const TARGET_CONTEXT: usize = 524_288;
pub const FORMAT: &str = "kortexa-inkling2-exl3-v1";

/// A sliding layer (the every-sixth-global rule).
pub fn local(layer: usize) -> bool {
    layer % BLOCK_SIZE != BLOCK_SIZE - 1
}

/// The finished blocks before `layer`.
pub fn blocks_before(layer: usize) -> usize {
    if layer == 0 {
        0
    } else {
        layer.div_ceil(BLOCK_SIZE)
    }
}

/// The EXL3 pack's refusals (upstream's set plus the shared config's and the JSON).
#[derive(Debug)]
pub enum Error {
    InklingRanks,
    InklingContext,
    InklingCheckpoint,
    InklingIncomplete,
    InklingGeometry,
    InklingSourceMismatch,
    Config(config::Error),
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InklingRanks => f.write_str("InklingRanks"),
            Error::InklingContext => f.write_str("InklingContext"),
            Error::InklingCheckpoint => f.write_str("InklingCheckpoint"),
            Error::InklingIncomplete => f.write_str("InklingIncomplete"),
            Error::InklingGeometry => f.write_str("InklingGeometry"),
            Error::InklingSourceMismatch => f.write_str("InklingSourceMismatch"),
            Error::Config(e) => e.fmt(f),
            Error::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        Error::Config(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

/// One rank's share of the experts and heads (exl3_config.zig:27 Share).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    pub rank: usize,
    pub world: usize,
}

impl Share {
    /// Rank `rank` of `world` (1 or 2).
    ///
    /// # Errors
    /// [`Error::InklingRanks`] for another world or a rank outside it.
    pub fn init(rank: usize, world: usize) -> Result<Share, Error> {
        if (world != 1 && world != 2) || rank >= world {
            return Err(Error::InklingRanks);
        }
        Ok(Share { rank, world })
    }

    pub fn expert_start(self) -> usize {
        self.rank * self.expert_count()
    }

    pub fn expert_count(self) -> usize {
        EXPERTS / self.world
    }

    pub fn query_heads(self) -> usize {
        48 / self.world
    }

    pub fn key_heads(self) -> usize {
        8 / self.world
    }
}

impl Share {
    /// BF16 key and value bytes at `context`
    /// (exl3_config.zig:52 kvBytes).
    ///
    /// # Errors
    /// [`Error::InklingContext`] for a zero or oversized context.
    pub fn kv_bytes(self, context: usize) -> Result<usize, Error> {
        if context == 0 || context > MAXIMUM_CONTEXT {
            return Err(Error::InklingContext);
        }
        // local rings also hold a prompt pass before its attention finishes
        Ok(
            (8 * context + 40 * context.min(LOCAL_WINDOW + context.min(256)))
                * self.key_heads()
                * 128
                * 2
                * 2,
        )
    }
}

/// The pack retains native activation formats and the exact original text
/// geometry (exl3_config.zig:60 admit).
///
/// # Errors
/// [`Error::InklingCheckpoint`] for a foreign pack,
/// [`Error::InklingIncomplete`] for an unfinished one, or
/// [`Error::InklingGeometry`] for another geometry.
pub fn admit(bytes: &[u8]) -> Result<(), Error> {
    let doc: serde_json::Value = serde_json::from_slice(bytes)?;
    let o = doc.as_object().ok_or(Error::InklingCheckpoint)?;
    if o.get("format").and_then(|v| v.as_str()) != Some(FORMAT) {
        return Err(Error::InklingCheckpoint);
    }
    match o.get("status").and_then(|v| v.as_str()) {
        Some("complete") => {}
        Some(_) => return Err(Error::InklingIncomplete),
        None => return Err(Error::InklingCheckpoint),
    }
    let c = o.get("text_config").ok_or(Error::InklingCheckpoint)?;
    let c = c.as_object().ok_or(Error::InklingGeometry)?;
    for (key, want) in [
        ("hidden_size", HIDDEN),
        ("num_hidden_layers", LAYERS),
        ("n_routed_experts", EXPERTS),
        ("intermediate_size", INTERMEDIATE),
        ("num_attention_heads", 48),
        ("num_key_value_heads", 8),
        ("head_dim", 128),
        ("d_rel", 16),
        ("rel_extent", 1024),
        ("num_experts_per_tok", TOPK),
        ("n_layers_per_attn_res_block", BLOCK_SIZE),
        ("vocab_size", VOCAB),
    ] {
        let v = c.get(key).ok_or(Error::InklingGeometry)?;
        if v.as_u64() != Some(want as u64) {
            return Err(Error::InklingGeometry);
        }
    }
    Ok(())
}

/// The pack carries the original config unchanged; the shared parser owns
/// the semantics (exl3_config.zig:82 source).
pub fn source(bytes: &[u8]) -> Result<config::Config, config::Error> {
    let mut why = config::Why::default();
    config::parse(bytes, &mut why)
}

fn number_int(n: &serde_json::Number) -> Option<i64> {
    n.as_i64().or_else(|| n.as_u64().map(|u| u as i64))
}

/// Deep JSON equality, an int equal to the same float
/// (exl3_config.zig:90 same).
fn same(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    use serde_json::Value;
    if let (Value::Number(x), Value::Number(y)) = (a, b) {
        if y.is_f64() {
            if let (Some(i), Some(f)) = (number_int(x), y.as_f64()) {
                return i as f64 == f;
            }
        }
        if x.is_f64() {
            if let (Some(f), Some(i)) = (x.as_f64(), number_int(y)) {
                return f == i as f64;
            }
        }
    }
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(u, v)| same(u, v))
        }
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => x == y,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Null, Value::Null) => true,
        _ => false,
    }
}

/// Every text field, arithmetic settings included, must match the original
/// (exl3_config.zig:116 admitSource).
///
/// # Errors
/// The original's, the manifest's, or [`Error::InklingGeometry`]/
/// [`Error::InklingSourceMismatch`].
pub fn admit_source(manifest: &[u8], original: &[u8]) -> Result<config::Config, Error> {
    let c = source(original)?;
    let supported = source(include_bytes!("../tests/fixtures/config.json"))?;
    if c.text != supported.text {
        return Err(Error::InklingGeometry);
    }
    admit(manifest)?;
    let pack: serde_json::Value = serde_json::from_slice(manifest)?;
    let raw: serde_json::Value = serde_json::from_slice(original)?;
    let packed = pack.get("text_config").ok_or(Error::InklingCheckpoint)?;
    let source_text = raw.get("text_config").ok_or(Error::InklingCheckpoint)?;
    if !same(packed, source_text) {
        return Err(Error::InklingSourceMismatch);
    }
    Ok(c)
}

/// The layer plan at EXL3 precision for every layer
/// (exl3_config.zig:129 layerPlan).
///
/// # Errors
/// The plan's precision-count refusal.
pub fn layer_plan(c: &config::Config) -> Result<plan::Plan, plan::PrecisionCount> {
    plan::build(&c.text, &vec![Precision::Exl3; c.text.layers as usize])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (exl3_config.zig:134): single-rank and TP2
    /// shares own whole experts and head groups, with exact BF16 KV
    /// accounting.
    #[test]
    fn the_share_owns_whole_experts_and_heads() {
        let solo = Share::init(0, 1).unwrap();
        assert_eq!(solo.expert_start(), 0);
        assert_eq!(solo.expert_count(), EXPERTS);
        assert_eq!(solo.query_heads(), 48);
        assert_eq!(solo.key_heads(), 8);
        let s = Share::init(1, 2).unwrap();
        assert_eq!(s.expert_start(), 192);
        assert_eq!(s.expert_count(), 192);
        assert_eq!(s.query_heads(), 24);
        assert_eq!(s.key_heads(), 4);
        assert_eq!(
            s.kv_bytes(TARGET_CONTEXT).unwrap(),
            8 * (1 << 30) + 40 * 1280 * 4 * 128 * 4
        );
        assert_eq!(
            s.kv_bytes(TARGET_CONTEXT).unwrap() * 2,
            solo.kv_bytes(TARGET_CONTEXT).unwrap()
        );
        assert!(matches!(Share::init(0, 3), Err(Error::InklingRanks)));
        assert!(matches!(Share::init(2, 2), Err(Error::InklingRanks)));
        assert!(matches!(
            s.kv_bytes(MAXIMUM_CONTEXT + 1),
            Err(Error::InklingContext)
        ));
    }

    /// Upstream's second walk (exl3_config.zig:152): depth blocks begin
    /// after each boundary layer, with eight global layers.
    #[test]
    fn the_depth_blocks_follow_the_boundaries() {
        let global = (0..LAYERS).filter(|i| !local(*i)).count();
        assert_eq!(global, 8);
        assert_eq!(blocks_before(0), 0);
        assert_eq!(blocks_before(6), 1);
        assert_eq!(blocks_before(7), 2);
        assert_eq!(blocks_before(47), 8);
    }
}

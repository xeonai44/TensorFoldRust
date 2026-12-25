//! RadixArk's DFlash2 drafter for Muse Spark: its config and a rank's matrix
//! cuts (z-lab/dflash semantics).
//!
//! Port of the host config/cut half of `zig/src/families/muse_spark/dflash2_config.zig`
//! (DConfig, Mat, layerCut, fcCut, passBytes). The weight loader needs a device
//! and is not part of this slice.

use serde_json::{Map, Value};

use crate::config::{Axis, Cut};

#[derive(Clone, Debug, PartialEq)]
pub struct DConfig {
    pub hidden: usize,
    pub inter: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f64,
    pub theta: f64,
    pub window: usize,
    pub block: usize,
    pub mask_id: usize,
    pub taps: [usize; 8],
    pub ntaps: usize,
    pub conv_k: usize,
    pub conv_g: usize,
    pub sel_rank: usize,
    pub sel_k: usize,
    pub out_mult: f64,
    pub softcap: f64,
    pub vocab: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DConfigError {
    NotDFlash2,
    MissingField,
    UnsupportedRope,
    Unsupported,
    UnsupportedActivation,
    CausalDrafter,
    LayerPattern,
    TooManyTaps,
    TapsOutOfOrder,
    HeadDim,
    GroupWiderThan8,
    SelectorTopK,
    BlockSize,
    ConvKernel,
    ConvGroups,
    SelectorRank,
    MuseSparkRequiresTwoRanks,
    HeadsSplit,
    WidthSplit,
}

impl std::fmt::Display for DConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DConfigError {}

impl DConfig {
    /// Upstream: `dflash2_config.zig:34  pub fn tapList`.
    #[must_use]
    pub fn tap_list(&self) -> &[usize] {
        &self.taps[..self.ntaps]
    }

    /// config.json of the drafter (the bf16 release or exllamav3's EXL3 export
    /// of it); refuses what is not wired.
    ///
    /// Upstream: `dflash2_config.zig:39  DConfig.parse`.
    ///
    /// # Errors
    /// [`DConfigError`] naming the refusal.
    pub fn parse(text: &str) -> Result<DConfig, DConfigError> {
        let parsed: Value = serde_json::from_str(text).map_err(|_| DConfigError::NotDFlash2)?;
        let top = parsed.as_object().ok_or(DConfigError::NotDFlash2)?;
        let arch = top
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .unwrap_or("");
        if arch != "DFlash2DraftModel" {
            return Err(DConfigError::NotDFlash2);
        }
        let df: Option<&Map<String, Value>> = top.get("dflash_config").and_then(Value::as_object);
        let head_dim = int_map(top, "head_dim").ok_or(DConfigError::MissingField)?;
        let eps = top
            .get("rms_norm_eps")
            .map(num)
            .ok_or(DConfigError::MissingField)?;
        let mut c = DConfig {
            hidden: need_map(top, "hidden_size")?,
            inter: need_map(top, "intermediate_size")?,
            layers: need_map(top, "num_hidden_layers")?,
            heads: need_map(top, "num_attention_heads")?,
            kv_heads: need_map(top, "num_key_value_heads")?,
            head_dim,
            eps,
            theta: 0.0,
            window: int_map(top, "sliding_window").unwrap_or(2048),
            block: pick(df, top, "block_size")?,
            mask_id: pick(df, top, "mask_token_id")?,
            taps: [0; 8],
            ntaps: 0,
            conv_k: pick_or(df, top, "conv_kernel_size", 2),
            conv_g: pick_or(df, top, "conv_group_size", 16),
            sel_rank: pick(df, top, "selector_rank")?,
            sel_k: pick(df, top, "selector_top_k")?,
            out_mult: pick_num(df, top, "output_multiplier", 1.0),
            softcap: pick_num(df, top, "final_logit_softcapping", 0.0),
            vocab: need_map(top, "vocab_size")?,
        };
        c.theta = top.get("rope_theta").map(num).unwrap_or(0.0);
        if let Some(Value::Object(rp)) = top.get("rope_parameters") {
            if let Some(v) = rp.get("rope_theta") {
                c.theta = num(v);
            }
            if rp.get("rope_type").and_then(Value::as_str).unwrap_or("default") != "default" {
                return Err(DConfigError::UnsupportedRope);
            }
        }
        if c.theta == 0.0 {
            c.theta = 10_000.0;
        }
        if top.get("attention_bias").and_then(Value::as_bool) == Some(true) {
            return Err(DConfigError::Unsupported);
        }
        if top.get("hidden_act").and_then(Value::as_str).unwrap_or("silu") != "silu" {
            return Err(DConfigError::UnsupportedActivation);
        }
        // the reference reads is_causal (default: causal on sliding layers); this checkpoint ships false
        let causal = top
            .get("is_causal")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if causal {
            return Err(DConfigError::CausalDrafter);
        }
        let lt = top
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or(DConfigError::LayerPattern)?;
        if lt.len() != c.layers {
            return Err(DConfigError::LayerPattern);
        }
        for t in lt {
            if t.as_str() != Some("sliding_attention") {
                return Err(DConfigError::LayerPattern);
            }
        }
        if pick_num(df, top, "input_embedding_scale", 1.0) != 1.0 {
            return Err(DConfigError::Unsupported);
        }
        if pick_or(df, top, "tap_shift", 0) != 0 {
            return Err(DConfigError::Unsupported);
        }
        let ids = df
            .and_then(|d| d.get("target_layer_ids"))
            .or_else(|| top.get("target_layer_ids"))
            .and_then(Value::as_array)
            .ok_or(DConfigError::MissingField)?;
        for v in ids {
            if c.ntaps == c.taps.len() {
                return Err(DConfigError::TooManyTaps);
            }
            let v = v.as_u64().ok_or(DConfigError::MissingField)? as usize;
            c.taps[c.ntaps] = v;
            if c.ntaps > 0 && c.taps[c.ntaps] <= c.taps[c.ntaps - 1] {
                return Err(DConfigError::TapsOutOfOrder);
            }
            c.ntaps += 1;
        }
        if c.head_dim != 128 {
            return Err(DConfigError::HeadDim);
        }
        if c.heads % c.kv_heads != 0 || c.heads / c.kv_heads > 8 {
            return Err(DConfigError::GroupWiderThan8);
        }
        if c.sel_k != 16 {
            return Err(DConfigError::SelectorTopK);
        }
        if c.block < 2 || c.block > 16 {
            return Err(DConfigError::BlockSize);
        }
        if c.conv_k == 0 || c.conv_k > c.block || c.conv_k > 4 {
            return Err(DConfigError::ConvKernel);
        }
        if c.hidden % c.conv_g != 0 {
            return Err(DConfigError::ConvGroups);
        }
        if c.sel_rank % 32 != 0 || c.sel_rank > 1024 {
            return Err(DConfigError::SelectorRank);
        }
        Ok(c)
    }

    /// A rank's view at two ranks: query / KV heads and the MLP width split
    /// (the context projection fc by outputs).
    ///
    /// Upstream: `dflash2_config.zig:109  pub fn rankView`.
    ///
    /// # Errors
    /// [`DConfigError`] when the shape does not split evenly.
    pub fn rank_view(&self, world: usize) -> Result<DConfig, DConfigError> {
        if world != 2 {
            return Err(DConfigError::MuseSparkRequiresTwoRanks);
        }
        if self.heads % world != 0 || self.kv_heads % world != 0 {
            return Err(DConfigError::HeadsSplit);
        }
        if (self.kv_heads / world) * self.head_dim % 128 != 0 {
            return Err(DConfigError::HeadsSplit);
        }
        if self.inter % (128 * world) != 0 || self.hidden % (128 * world) != 0 {
            return Err(DConfigError::WidthSplit);
        }
        let mut r = self.clone();
        r.heads = self.heads / world;
        r.kv_heads = self.kv_heads / world;
        r.inter = self.inter / world;
        Ok(r)
    }
}

/// The drafter's matrices: fc, then per layer q, k, v, o, gate, up, down, the
/// two convolutions' kernel projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mat {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
    Aconv,
    Mconv,
}

pub const MAT_NAMES: [&str; 9] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "attention_conv.kernel_projection",
    "mlp_conv.kernel_projection",
];

pub const ALL_MATS: [Mat; 9] = [
    Mat::Q,
    Mat::K,
    Mat::V,
    Mat::O,
    Mat::Gate,
    Mat::Up,
    Mat::Down,
    Mat::Aconv,
    Mat::Mconv,
];

/// A layer matrix's cut for `rank`: q / o by heads, k / v by KV heads, the MLP
/// by width; kernel projections whole.
///
/// Upstream: `dflash2_config.zig:128  pub fn layerCut`.
#[must_use]
pub fn layer_cut(c: &DConfig, mat: Mat, prefix: &str, rank: usize, world: usize) -> Cut {
    if world == 1 {
        return Cut {
            prefix: prefix.to_string(),
            axis: Axis::Whole,
            lo: 0,
            hi: 0,
        };
    }
    let hq = c.heads / world * c.head_dim;
    let hk = c.kv_heads / world * c.head_dim;
    let wi = c.inter / world;
    let r = rank;
    let cut = |axis: Axis, lo: usize, hi: usize| Cut {
        prefix: prefix.to_string(),
        axis,
        lo,
        hi,
    };
    match mat {
        Mat::Q => cut(Axis::N, r * hq, (r + 1) * hq),
        Mat::K | Mat::V => cut(Axis::N, r * hk, (r + 1) * hk),
        Mat::O => cut(Axis::K, r * hq, (r + 1) * hq),
        Mat::Gate | Mat::Up => cut(Axis::N, r * wi, (r + 1) * wi),
        Mat::Down => cut(Axis::K, r * wi, (r + 1) * wi),
        Mat::Aconv | Mat::Mconv => Cut {
            prefix: prefix.to_string(),
            axis: Axis::Whole,
            lo: 0,
            hi: 0,
        },
    }
}

/// fc (taps -> hidden) by outputs: each rank projects its half of the context
/// row; the halves are gathered (fp16).
///
/// Upstream: `dflash2_config.zig:143  pub fn fcCut`.
#[must_use]
pub fn fc_cut(c: &DConfig, rank: usize, world: usize) -> Cut {
    if world == 1 {
        return Cut {
            prefix: "fc".to_string(),
            axis: Axis::Whole,
            lo: 0,
            hi: 0,
        };
    }
    let w = c.hidden / world;
    Cut {
        prefix: "fc".to_string(),
        axis: Axis::N,
        lo: rank * w,
        hi: (rank + 1) * w,
    }
}

/// Weight bytes a draft pass reads on one rank (bpw for the EXL3 matrices; the
/// head and the context update excluded).
///
/// Upstream: `dflash2_config.zig:151  pub fn passBytes`.
#[must_use]
pub fn pass_bytes(c: &DConfig, world: usize, bpw: f64) -> f64 {
    let h = c.hidden as f64;
    let q = h * (c.heads * c.head_dim) as f64;
    let kv = 2.0 * h * (c.kv_heads * c.head_dim) as f64;
    let mlp = 3.0 * h * c.inter as f64;
    let conv = 2.0 * h * (2 * c.conv_k * (c.hidden / c.conv_g)) as f64;
    let w = world as f64;
    c.layers as f64 * ((2.0 * q + kv + mlp) / w + conv) * bpw / 8.0
}

fn int_map(o: &Map<String, Value>, k: &str) -> Option<usize> {
    o.get(k).and_then(Value::as_u64).map(|v| v as usize)
}

fn need_map(o: &Map<String, Value>, k: &str) -> Result<usize, DConfigError> {
    int_map(o, k).ok_or(DConfigError::MissingField)
}

fn num(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap_or(0.0),
        _ => 0.0,
    }
}

fn pick_or(df: Option<&Map<String, Value>>, top: &Map<String, Value>, k: &str, default: usize) -> usize {
    if let Some(d) = df {
        if let Some(v) = int_map(d, k) {
            return v;
        }
    }
    int_map(top, k).unwrap_or(default)
}

fn pick(df: Option<&Map<String, Value>>, top: &Map<String, Value>, k: &str) -> Result<usize, DConfigError> {
    if let Some(d) = df {
        if let Some(v) = int_map(d, k) {
            return Ok(v);
        }
    }
    int_map(top, k).ok_or(DConfigError::MissingField)
}

fn pick_num(df: Option<&Map<String, Value>>, top: &Map<String, Value>, k: &str, default: f64) -> f64 {
    if let Some(d) = df {
        if let Some(v) = d.get(k) {
            return num(v);
        }
    }
    top.get(k).map(num).unwrap_or(default)
}

// RadixArk/Muse-Spark-Open-DFlash2 @ 46c90f41's config.json (the fields parse reads).
pub const FIXTURE: &str = r#"{"architectures": ["DFlash2DraftModel"], "attention_bias": false, "dflash_config": {"attention_mode": "gqa",
 "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "final_logit_softcapping": 20, "mask_token_id": 200002,
 "output_multiplier": 0.1767766952966369, "selector_rank": 256, "selector_top_k": 16,
 "target_layer_ids": [1, 16, 30, 44, 59]}, "head_dim": 128, "hidden_act": "silu", "hidden_size": 8192,
 "intermediate_size": 28672, "is_causal": false, "layer_types": ["sliding_attention", "sliding_attention",
 "sliding_attention", "sliding_attention", "sliding_attention"], "num_attention_heads": 64, "num_hidden_layers": 5,
 "num_key_value_heads": 8, "rms_norm_eps": 1e-05, "rope_parameters": {"rope_theta": 500000, "rope_type": "default"},
 "rope_theta": 500000, "sliding_window": 2048, "vocab_size": 202048}"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `dflash2_config.zig:196  test "DConfig.parse reads RadixArk's Muse Spark DFlash2"`.
    #[test]
    fn dconfig_parse_reads_radixarks_muse_spark_dflash2() {
        let c = DConfig::parse(FIXTURE).unwrap();
        assert_eq!(c.layers, 5);
        assert_eq!(c.block, 8);
        assert_eq!(c.mask_id, 200002);
        assert_eq!(c.tap_list(), &[1, 16, 30, 44, 59]);
        assert_eq!(c.theta, 500_000.0);
        assert_eq!(c.window, 2048);
        assert_eq!(c.conv_k, 2);
        assert_eq!(c.softcap, 20.0);
        let rel = ((c.out_mult - 0.17677669529663687) / 0.17677669529663687).abs();
        assert!(rel < 1e-12);
        assert_eq!(c.rank_view(1), Err(DConfigError::MuseSparkRequiresTwoRanks));
        let r = c.rank_view(2).unwrap();
        assert_eq!(r.heads, 32);
        assert_eq!(r.kv_heads, 4);
        assert_eq!(r.inter, 14336);
    }

    /// Upstream: `dflash2_config.zig:214  test "DConfig.parse refuses what the drafter does not wire"`.
    #[test]
    fn dconfig_parse_refuses_what_the_drafter_does_not_wire() {
        let bad = [
            ("\"is_causal\": false", "\"is_causal\": true"),
            ("\"selector_top_k\": 16", "\"selector_top_k\": 8"),
            ("\"head_dim\": 128", "\"head_dim\": 64"),
            ("\"DFlash2DraftModel\"", "\"DFlashDraftModel\""),
            ("[1, 16, 30, 44, 59]", "[16, 1, 30, 44, 59]"),
            (
                "\"sliding_attention\", \"sliding_attention\"]",
                "\"sliding_attention\", \"full_attention\"]",
            ),
        ];
        for (from, to) in bad {
            assert!(FIXTURE.contains(from));
            let t = FIXTURE.replace(from, to);
            assert!(DConfig::parse(&t).is_err());
        }
    }

    /// Upstream: `dflash2_config.zig:231  test "drafter cuts at TP=2 sit on 128-column blocks"`.
    #[test]
    fn drafter_cuts_at_tp2_sit_on_128_column_blocks() {
        let c = DConfig::parse(FIXTURE).unwrap();
        let q1 = layer_cut(&c, Mat::Q, "layers.0.self_attn.q_proj", 1, 2);
        assert_eq!(q1.lo, 4096);
        assert_eq!(q1.hi, 8192);
        let k1 = layer_cut(&c, Mat::K, "x", 1, 2);
        assert_eq!(k1.lo, 512);
        assert_eq!(layer_cut(&c, Mat::O, "x", 0, 2).axis, Axis::K);
        let d1 = layer_cut(&c, Mat::Down, "x", 1, 2);
        assert_eq!(d1.lo, 14336);
        assert_eq!(d1.axis, Axis::K);
        assert_eq!(layer_cut(&c, Mat::Aconv, "x", 1, 2).axis, Axis::Whole);
        assert_eq!(fc_cut(&c, 1, 2).lo, 4096);
        for m in ALL_MATS {
            let cc = layer_cut(&c, m, "x", 1, 2);
            assert!(cc.lo % 128 == 0 && cc.hi % 128 == 0);
        }
        assert_eq!(layer_cut(&c, Mat::Q, "x", 0, 1).axis, Axis::Whole);
        let split = pass_bytes(&c, 2, 4.0) / 1e9;
        let repl = pass_bytes(&c, 1, 4.0) / 1e9;
        assert!(split > 1.0 && split < 1.3);
        assert!(repl > 2.0 && repl < 2.4);
    }
}

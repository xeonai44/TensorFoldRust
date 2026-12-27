//! DFlash2's config.json for the HIP engine, validated against the target
//! and the HIP tap ring.
//!
//! Port of `zig/src/families/qwen3_5/backend/hip/draft/config.zig` (159
//! lines) and its `config_test.zig` (126 lines, 10 tests).

use std::path::Path;

use serde_json::{Map, Value};

use crate::spec::Spec;

/// Rows behind a stream's newest chunk the target's tap ring keeps: the
/// drafter's window fits in them.
///
/// Upstream: `engine/engine.zig:113  pub const tap_window`.
pub const TAP_WINDOW: usize = 2048;
/// The selector's candidates a row keeps at most: its top-k must fit.
///
/// Upstream: `draft/config.zig:10  pub const max_top`.
pub const MAX_TOP: usize = 20;
/// Most drafter layers and taps the engine runs.
///
/// Upstream: `draft/config.zig:12  pub const max_layers`.
pub const MAX_LAYERS: usize = 8;

/// Why a drafter config was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftConfigError {
    BadDraftConfig,
    UnsupportedDraftConfig,
}

impl std::fmt::Display for DraftConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DraftConfigError::BadDraftConfig => "BadDraftConfig",
            DraftConfigError::UnsupportedDraftConfig => "UnsupportedDraftConfig",
        })
    }
}

impl std::error::Error for DraftConfigError {}

/// What the drafter is checked against: the target's residual width, layers
/// and vocabulary.
///
/// Upstream: `draft/config.zig:15  pub const Target`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub hidden: usize,
    pub layers: usize,
    pub vocab: usize,
}

impl Target {
    /// Upstream: `draft/config.zig:20  pub fn of`.
    #[must_use]
    pub fn of(s: &Spec) -> Target {
        Target {
            hidden: s.hidden,
            layers: s.n_layers,
            vocab: s.vocab,
        }
    }
}

/// Upstream: `draft/config.zig:25  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub block: usize,
    pub mask: u32,
    pub window: usize,
    pub group: usize,
    pub rank: usize,
    pub topk: usize,
    pub eps: f32,
    pub theta: f32,
    pub taps: [u32; MAX_LAYERS],
    pub n_taps: usize,
}

impl Config {
    /// Upstream: `draft/config.zig:44  pub fn qWidth`.
    #[must_use]
    pub fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Upstream: `draft/config.zig:47  pub fn kvWidth`.
    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Upstream: `draft/config.zig:50  pub fn dynamic`.
    #[must_use]
    pub fn dynamic(&self) -> usize {
        4 * (self.hidden / self.group)
    }

    /// The target layers the drafter reads, in its fc's order.
    ///
    /// Upstream: `draft/config.zig:54  pub fn tapLayers`.
    #[must_use]
    pub fn tap_layers(&self) -> &[u32] {
        &self.taps[..self.n_taps]
    }

    /// The drafter's own key/value ring rows: the window and a padded block
    /// more.
    ///
    /// Upstream: `draft/config.zig:58  pub fn ringRows`.
    #[must_use]
    pub fn ring_rows(&self) -> usize {
        self.window + 16
    }

    /// Upstream: `draft/config.zig:61  pub fn ringBytes`.
    #[must_use]
    pub fn ring_bytes(&self) -> usize {
        self.layers * 2 * self.ring_rows() * self.kv_width() * 2
    }

    /// Upstream: `draft/config.zig:65  pub fn read`.
    pub fn read(dir: &Path, target: Target) -> Result<Config, ReadError> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(path).map_err(ReadError::Io)?;
        if bytes.len() > (1 << 20) {
            return Err(ReadError::Config(DraftConfigError::BadDraftConfig));
        }
        Config::parse(&bytes, target).map_err(ReadError::Config)
    }

    /// Upstream: `draft/config.zig:73  pub fn parse`.
    pub fn parse(bytes: &[u8], target: Target) -> Result<Config, DraftConfigError> {
        let doc: Value = serde_json::from_slice(bytes)
            .map_err(|_| DraftConfigError::BadDraftConfig)?;
        let o = doc.as_object().ok_or(DraftConfigError::BadDraftConfig)?;
        let d = o
            .get("dflash_config")
            .ok_or(DraftConfigError::BadDraftConfig)?;
        let d = d.as_object().ok_or(DraftConfigError::BadDraftConfig)?;
        let rope = o
            .get("rope_parameters")
            .ok_or(DraftConfigError::BadDraftConfig)?;
        let rope = rope.as_object().ok_or(DraftConfigError::BadDraftConfig)?;
        let mut c = Config {
            hidden: int(o, "hidden_size")?,
            intermediate: int(o, "intermediate_size")?,
            layers: int(o, "num_hidden_layers")?,
            vocab: int(o, "vocab_size")?,
            heads: int(o, "num_attention_heads")?,
            kv_heads: int(o, "num_key_value_heads")?,
            head_dim: int(o, "head_dim")?,
            block: int(d, "block_size")?,
            mask: u32::try_from(whole(d, "mask_token_id")?)
                .map_err(|_| DraftConfigError::BadDraftConfig)?,
            window: int(o, "sliding_window")?,
            group: int(d, "conv_group_size")?,
            rank: int(d, "selector_rank")?,
            topk: int(d, "selector_top_k")?,
            eps: positive(o, "rms_norm_eps")?,
            theta: positive(rope, "rope_theta")?,
            taps: [0; MAX_LAYERS],
            n_taps: 0,
        };
        let taps = d
            .get("target_layer_ids")
            .ok_or(DraftConfigError::BadDraftConfig)?;
        let taps = taps.as_array().ok_or(DraftConfigError::BadDraftConfig)?;
        if taps.is_empty() || taps.len() > c.taps.len() {
            return Err(DraftConfigError::BadDraftConfig);
        }
        for (i, t) in taps.iter().enumerate() {
            let v = t
                .as_i64()
                .filter(|&v| v >= 0)
                .ok_or(DraftConfigError::BadDraftConfig)?;
            let v = usize::try_from(v).map_err(|_| DraftConfigError::BadDraftConfig)?;
            if v >= target.layers {
                return Err(DraftConfigError::BadDraftConfig);
            }
            c.taps[i] = v as u32;
            // one layer twice would tap one residual into two ring slots
            if c.taps[..i].contains(&c.taps[i]) {
                return Err(DraftConfigError::BadDraftConfig);
            }
        }
        c.n_taps = taps.len();
        // what the kernels fix: the head width, two-tap convolutions, a block of 8, the selector's top-k within a row
        let kernel = int(d, "conv_kernel_size")?;
        if c.head_dim != 128
            || kernel != 2
            || c.block != 8
            || c.topk > MAX_TOP
            || c.mask as usize >= c.vocab
        {
            return Err(DraftConfigError::UnsupportedDraftConfig);
        }
        if c.hidden != target.hidden
            || c.vocab != target.vocab
            || c.hidden % 256 != 0
            || c.hidden % c.group != 0
        {
            return Err(DraftConfigError::UnsupportedDraftConfig);
        }
        if c.heads % c.kv_heads != 0 || c.layers > MAX_LAYERS {
            return Err(DraftConfigError::UnsupportedDraftConfig);
        }
        // every projection's inputs are whole affine groups of 64
        if c.intermediate % 64 != 0 {
            return Err(DraftConfigError::UnsupportedDraftConfig);
        }
        c.heads
            .checked_mul(c.head_dim)
            .ok_or(DraftConfigError::UnsupportedDraftConfig)?;
        c.kv_heads
            .checked_mul(c.head_dim)
            .ok_or(DraftConfigError::UnsupportedDraftConfig)?;
        if !(16..=TAP_WINDOW).contains(&c.window) {
            return Err(DraftConfigError::UnsupportedDraftConfig);
        }
        Ok(c)
    }
}

/// Why reading a drafter config failed.
#[derive(Debug)]
pub enum ReadError {
    Io(std::io::Error),
    Config(DraftConfigError),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::Io(e) => write!(f, "{e}"),
            ReadError::Config(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ReadError {}

fn whole(o: &Map<String, Value>, key: &str) -> Result<usize, DraftConfigError> {
    let v = o.get(key).ok_or(DraftConfigError::BadDraftConfig)?;
    let n = v.as_u64().ok_or(DraftConfigError::BadDraftConfig)?;
    usize::try_from(n).map_err(|_| DraftConfigError::BadDraftConfig)
}

fn int(o: &Map<String, Value>, key: &str) -> Result<usize, DraftConfigError> {
    let v = whole(o, key)?;
    if v == 0 {
        return Err(DraftConfigError::BadDraftConfig);
    }
    Ok(v)
}

fn num(o: &Map<String, Value>, key: &str) -> Result<f64, DraftConfigError> {
    match o.get(key).ok_or(DraftConfigError::BadDraftConfig)? {
        Value::Number(n) => n.as_f64().ok_or(DraftConfigError::BadDraftConfig),
        _ => Err(DraftConfigError::BadDraftConfig),
    }
}

fn positive(o: &Map<String, Value>, key: &str) -> Result<f32, DraftConfigError> {
    let v = num(o, key)?;
    if !(v > 0.0 && v <= f64::from(f32::MAX)) {
        return Err(DraftConfigError::BadDraftConfig);
    }
    let f = v as f32;
    if f == 0.0 {
        return Err(DraftConfigError::BadDraftConfig);
    }
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen3.8-27B's geometry: what the stock drafter is validated against.
    const Q27: Target = Target {
        hidden: 5120,
        layers: 64,
        vocab: 248320,
    };

    /// The stock Qwen3.8-27B-DFlash2 config.json, its fields the parser reads.
    const STOCK: &str = r#"{"dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248070,
  "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [5, 19, 33, 47, 61]},
 "head_dim": 128, "hidden_size": 5120, "intermediate_size": 17408, "num_attention_heads": 32,
 "num_hidden_layers": 5, "num_key_value_heads": 8, "rms_norm_eps": 1e-06,
 "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"}, "sliding_window": 2048,
 "vocab_size": 248320}"#;

    fn edited(from: &str, to: &str) -> String {
        let at = STOCK.find(from).expect("test fixture substring");
        format!("{}{}{}", &STOCK[..at], to, &STOCK[at + from.len()..])
    }

    fn refused(want: DraftConfigError, from: &str, to: &str) {
        let bytes = edited(from, to);
        assert_eq!(Config::parse(bytes.as_bytes(), Q27), Err(want));
    }

    /// Mirrors `draft/config_test.zig:29  test "the stock DFlash2 config parses against the 27B target with the HIP tap window"`.
    #[test]
    fn stock_dflash2_config_parses() {
        let c = Config::parse(STOCK.as_bytes(), Q27).unwrap();
        assert_eq!(c.hidden, 5120);
        assert_eq!(c.intermediate, 17408);
        assert_eq!(c.layers, 5);
        assert_eq!(c.vocab, 248320);
        assert_eq!(c.heads, 32);
        assert_eq!(c.kv_heads, 8);
        assert_eq!(c.block, 8);
        assert_eq!(c.mask, 248070);
        assert_eq!(c.window, 2048);
        assert_eq!(c.group, 16);
        assert_eq!(c.rank, 256);
        assert_eq!(c.topk, 16);
        assert_eq!(c.eps, 1e-6);
        assert_eq!(c.theta, 1e7);
        assert_eq!(c.tap_layers(), &[5, 19, 33, 47, 61]);
        assert_eq!(c.q_width(), 4096);
        assert_eq!(c.kv_width(), 1024);
        assert_eq!(c.dynamic(), 1280);
        assert_eq!(TAP_WINDOW, c.window);
    }

    /// Mirrors `draft/config_test.zig:56  test "a drafter for another target's width or vocabulary is refused"`.
    #[test]
    fn drafter_for_another_target_refused() {
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"hidden_size\": 5120",
            "\"hidden_size\": 4096",
        );
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"vocab_size\": 248320",
            "\"vocab_size\": 151936",
        );
    }

    /// Mirrors `draft/config_test.zig:62  test "a tap past the target's layers is refused, and so is no tap or a negative one"`.
    #[test]
    fn tap_limits_refused() {
        refused(DraftConfigError::BadDraftConfig, "47, 61]", "47, 64]");
        refused(DraftConfigError::BadDraftConfig, "[5, 19, 33, 47, 61]", "[]");
        refused(DraftConfigError::BadDraftConfig, "[5, 19", "[-1, 19");
        refused(
            DraftConfigError::BadDraftConfig,
            "[5, 19, 33, 47, 61]",
            "[1, 2, 3, 4, 5, 6, 7, 8, 9]",
        );
        let last = edited("47, 61]", "47, 63]");
        assert!(Config::parse(last.as_bytes(), Q27).is_ok());
    }

    /// Mirrors `draft/config_test.zig:73  test "a tap layer named twice is refused, as the ring would hold one residual in two taps"`.
    #[test]
    fn duplicate_tap_refused() {
        refused(
            DraftConfigError::BadDraftConfig,
            "[5, 19, 33, 47, 61]",
            "[5, 19, 33, 19, 61]",
        );
        refused(DraftConfigError::BadDraftConfig, "[5, 19, 33, 47, 61]", "[5, 5]");
        let one = edited("[5, 19, 33, 47, 61]", "[61]");
        assert_eq!(
            Config::parse(one.as_bytes(), Q27).unwrap().tap_layers(),
            &[61]
        );
    }

    /// Mirrors `draft/config_test.zig:82  test "a window past the HIP tap ring is refused, the ring's own width accepted"`.
    #[test]
    fn window_bounds_refused() {
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"sliding_window\": 2048",
            "\"sliding_window\": 2049",
        );
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"sliding_window\": 2048",
            "\"sliding_window\": 15",
        );
    }

    /// Mirrors `draft/config_test.zig:89  test "the ring holds the window and a whole block more"`.
    #[test]
    fn ring_holds_window_and_block() {
        let c = Config::parse(STOCK.as_bytes(), Q27).unwrap();
        assert!(c.ring_rows() >= c.window + c.block);
    }

    /// Mirrors `draft/config_test.zig:95  test "shapes the kernels do not run are refused"`.
    #[test]
    fn unsupported_shapes_refused() {
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"head_dim\": 128",
            "\"head_dim\": 64",
        );
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"conv_kernel_size\": 2",
            "\"conv_kernel_size\": 3",
        );
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"block_size\": 8",
            "\"block_size\": 16",
        );
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"selector_top_k\": 16",
            "\"selector_top_k\": 21",
        );
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"mask_token_id\": 248070",
            "\"mask_token_id\": 248320",
        );
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"conv_group_size\": 16",
            "\"conv_group_size\": 3",
        );
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"num_key_value_heads\": 8",
            "\"num_key_value_heads\": 5",
        );
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"num_hidden_layers\": 5",
            "\"num_hidden_layers\": 9",
        );
        refused(
            DraftConfigError::UnsupportedDraftConfig,
            "\"intermediate_size\": 17408",
            "\"intermediate_size\": 17400",
        );
    }

    /// Mirrors `draft/config_test.zig:112  test "malformed JSON, a missing field and a zero size are refused as a bad config"`.
    #[test]
    fn malformed_and_zero_configs_refused() {
        refused(
            DraftConfigError::BadDraftConfig,
            "\"vocab_size\": 248320}",
            "\"vocab_size\": 248320",
        );
        refused(
            DraftConfigError::BadDraftConfig,
            "\"rms_norm_eps\": 1e-06,",
            "",
        );
        refused(
            DraftConfigError::BadDraftConfig,
            "\"num_attention_heads\": 32",
            "\"num_attention_heads\": 0",
        );
        refused(
            DraftConfigError::BadDraftConfig,
            "\"hidden_size\": 5120",
            "\"hidden_size\": \"5120\"",
        );
        assert_eq!(
            Config::parse(b"[1, 2]", Q27),
            Err(DraftConfigError::BadDraftConfig)
        );
        assert_eq!(
            Config::parse(b"{}", Q27),
            Err(DraftConfigError::BadDraftConfig)
        );
    }

    /// Mirrors `draft/config_test.zig:124  test "a norm epsilon or RoPE base that is zero, negative or past f32 is refused"`.
    #[test]
    fn epsilon_and_theta_bounds_refused() {
        refused(
            DraftConfigError::BadDraftConfig,
            "\"rms_norm_eps\": 1e-06",
            "\"rms_norm_eps\": 0",
        );
        refused(
            DraftConfigError::BadDraftConfig,
            "\"rms_norm_eps\": 1e-06",
            "\"rms_norm_eps\": -1e-06",
        );
        refused(
            DraftConfigError::BadDraftConfig,
            "\"rms_norm_eps\": 1e-06",
            "\"rms_norm_eps\": 1e-50",
        );
        refused(
            DraftConfigError::BadDraftConfig,
            "\"rope_theta\": 10000000",
            "\"rope_theta\": 0",
        );
        refused(
            DraftConfigError::BadDraftConfig,
            "\"rope_theta\": 10000000",
            "\"rope_theta\": -10000000",
        );
        refused(
            DraftConfigError::BadDraftConfig,
            "\"rope_theta\": 10000000",
            "\"rope_theta\": 1e300",
        );
    }

    /// Mirrors `draft/config_test.zig:137  test "the target geometry comes from the HIP model spec"`.
    #[test]
    fn target_geometry_from_spec() {
        let mut s = Spec::sample();
        s.hidden = 5120;
        s.n_layers = 64;
        s.vocab = 248320;
        assert_eq!(Target::of(&s), Q27);
    }
}

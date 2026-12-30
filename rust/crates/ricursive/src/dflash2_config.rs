//! ricursiveAI's DFlash2 drafter for Ripple (Ripple-65B-Preview-DFlash2): its
//! config as published.
//!
//! Port of `zig/src/families/ricursive/dflash2_config.zig` host config and
//! wrapper-admission half (`Config`, `parse`, `streams`, `qualified`, `span`,
//! `ring`, `dyn`, `wrap`). The drafter's Metal weights and the server's live
//! device loops need a device and are not part of this slice.

use serde_json::{Map, Value};
use tensorfold_lanes::backend::Backend;
use tensorfold_lanes::drafter::Drafter;
use tensorfold_lanes::drafted::Drafted;

use crate::config as target;

/// The release's 16,384-token draft window: the global layer's training rows
/// (`inference/server/README.md`).
pub const GLOBAL_WINDOW: u32 = 16384;
/// Streams a drafted server serves at most: each stream drafts in its own pass,
/// so more tie plain, then trail it.
pub const MAX_STREAMS: u32 = 2;
/// Layers the drafter has (the release's).
pub const MAX_LAYERS: usize = 5;
/// Tapped target layers (the release's).
pub const MAX_TAPS: usize = 5;

/// Streams a drafted server opens: a named --parallel up to `max_streams`, else
/// `max_streams`; None refuses more.
///
/// Upstream: `dflash2_config.zig:22  pub fn streams`.
#[must_use]
pub fn streams(lanes: u32, named: bool) -> Option<u32> {
    if !named {
        return Some(MAX_STREAMS);
    }
    if lanes > MAX_STREAMS {
        None
    } else {
        Some(lanes.max(1))
    }
}

/// The --drafter server's backend: it advertises logprobs, so the wrapper must
/// offer Ripple's first-token row.
///
/// Upstream: `dflash2_config.zig:14  pub fn wrap`. Labelled adaptation: the
/// separate allocator parameter is dropped (the wrapper owns its Rust state);
/// target and drafter are boxed trait objects instead of upstream's
/// pointer-plus-vtable handles.
///
/// # Errors
/// The wrapper's feature-preparation refusal from the target.
pub fn wrap<'a>(
    target: Box<dyn Backend + 'a>,
    drafter: Box<dyn Drafter + 'a>,
) -> Result<Drafted<'a>, tensorfold_lanes::Error> {
    let mut w = Drafted::init(target, drafter)?;
    w.first_rows = true;
    Ok(w)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DConfigError {
    NotRippleDFlash2,
    UnqualifiedRippleDFlash2,
}

impl std::fmt::Display for DConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DConfigError {}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub hidden: u32,
    pub ffn: u32,
    pub vocab: u32,
    /// The sliding layers' window.
    pub window: u32,
    pub block: u32,
    pub mask: u32,
    pub rank: u32,
    pub top: u32,
    pub group: u32,
    /// The block convolution's taps.
    pub conv: u32,
    pub taps: [u32; MAX_TAPS],
    /// Full attention over the draft window.
    pub global: [bool; MAX_LAYERS],
    /// False on the NoPE layer.
    pub rope: [bool; MAX_LAYERS],
    pub theta: f32,
    pub eps: f32,
}

impl Config {
    /// Keys a layer sees before a row: the sliding window, or the draft window on
    /// the global layer.
    ///
    /// Upstream: `dflash2_config.zig:69  pub fn span`.
    #[must_use]
    pub fn span(&self, l: usize) -> u32 {
        if self.global[l] {
            GLOBAL_WINDOW
        } else {
            self.window
        }
    }

    /// A layer's ring of keys: its span and a block past it, whole 128-key blocks.
    ///
    /// Upstream: `dflash2_config.zig:74  pub fn ring`.
    #[must_use]
    pub fn ring(&self, l: usize) -> u32 {
        (self.span(l) + self.block).div_ceil(128) * 128
    }

    /// The coefficients a row's kernel projection writes: `[side][tap][group]`.
    ///
    /// Upstream: `dflash2_config.zig:79  pub fn dyn`.
    #[must_use]
    pub fn dyn_len(&self) -> u32 {
        2 * self.conv * (self.hidden / self.group)
    }
}

/// The drafter's config.json; `target` its Ripple: the published drafter's
/// geometry exactly, or a refusal.
///
/// Upstream: `dflash2_config.zig:84  pub fn parse`.
///
/// # Errors
/// [`DConfigError`] naming the refusal.
pub fn parse(bytes: &str, target_cfg: &target::Config) -> Result<Config, DConfigError> {
    let doc: Value = serde_json::from_str(bytes).map_err(|_| DConfigError::NotRippleDFlash2)?;
    let o = doc.as_object().ok_or(DConfigError::NotRippleDFlash2)?;
    let arch = o
        .get("architectures")
        .and_then(Value::as_array)
        .ok_or(DConfigError::NotRippleDFlash2)?;
    if arch.len() != 1 || arch[0].as_str() != Some("DFlash2DraftModel") {
        return Err(DConfigError::NotRippleDFlash2);
    }
    let dc = o
        .get("dflash_config")
        .and_then(Value::as_object)
        .ok_or(DConfigError::NotRippleDFlash2)?;
    let mut c = Config {
        layers: int(o, "num_hidden_layers")?,
        heads: int(o, "num_attention_heads")?,
        kv_heads: int(o, "num_key_value_heads")?,
        hidden: int(o, "hidden_size")?,
        ffn: int(o, "intermediate_size")?,
        vocab: int(o, "vocab_size")?,
        window: int(o, "sliding_window")?,
        block: int(dc, "block_size")?,
        mask: int(dc, "mask_token_id")?,
        rank: int(dc, "selector_rank")?,
        top: int(dc, "selector_top_k")?,
        group: int(dc, "conv_group_size")?,
        conv: int(dc, "conv_kernel_size")?,
        taps: [0; MAX_TAPS],
        global: [false; MAX_LAYERS],
        rope: [true; MAX_LAYERS],
        theta: float(o, "rope_theta")?,
        eps: float(o, "rms_norm_eps")?,
    };
    let taps = dc
        .get("target_layer_ids")
        .and_then(Value::as_array)
        .ok_or(DConfigError::NotRippleDFlash2)?;
    if taps.len() != MAX_TAPS {
        return Err(DConfigError::UnqualifiedRippleDFlash2);
    }
    for (x, y) in taps.iter().zip(c.taps.iter_mut()) {
        let Some(v) = x.as_i64() else {
            return Err(DConfigError::UnqualifiedRippleDFlash2);
        };
        if v < 0 || v >= target_cfg.layers as i64 {
            return Err(DConfigError::UnqualifiedRippleDFlash2);
        }
        *y = v as u32;
    }
    if c.layers != MAX_LAYERS as u32 {
        return Err(DConfigError::UnqualifiedRippleDFlash2);
    }
    let types = o
        .get("layer_types")
        .and_then(Value::as_array)
        .ok_or(DConfigError::NotRippleDFlash2)?;
    if types.len() != c.layers as usize {
        return Err(DConfigError::UnqualifiedRippleDFlash2);
    }
    for (i, x) in types.iter().enumerate() {
        match x.as_str() {
            Some("full_attention") => c.global[i] = true,
            Some("sliding_attention") => {}
            _ => return Err(DConfigError::UnqualifiedRippleDFlash2),
        }
    }
    // the NoPE layer: `no_rope_layers` in the drafter's config.json
    if let Some(nr) = o.get("no_rope_layers") {
        let Some(arr) = nr.as_array() else {
            return Err(DConfigError::UnqualifiedRippleDFlash2);
        };
        for x in arr {
            let Some(v) = x.as_i64() else {
                return Err(DConfigError::UnqualifiedRippleDFlash2);
            };
            if v < 0 || v >= c.layers as i64 {
                return Err(DConfigError::UnqualifiedRippleDFlash2);
            }
            c.rope[v as usize] = false;
        }
    }
    if !qualified(o, &c, target_cfg)? {
        return Err(DConfigError::UnqualifiedRippleDFlash2);
    }
    Ok(c)
}

/// The published drafter's shape beside this target, the one the kernels and the
/// release's server were checked at.
fn qualified(
    o: &Map<String, Value>,
    c: &Config,
    target_cfg: &target::Config,
) -> Result<bool, DConfigError> {
    if int(o, "head_dim")? != target::HEAD_DIM as u32 {
        return Ok(false);
    }
    if let Some(b) = o.get("attention_bias") {
        if b.as_bool() != Some(false) {
            return Ok(false);
        }
    }
    if let Some(x) = o.get("ffn_clamp_threshold") {
        if !x.is_null() {
            return Ok(false);
        }
    }
    let expected = [false, false, false, false, true];
    let roped = [true, true, true, true, false];
    Ok(c.hidden == target_cfg.hidden as u32
        && c.vocab == target_cfg.vocab as u32
        && c.mask < c.vocab
        && c.heads == 80
        && c.kv_heads == 8
        && c.ffn == 40960
        && c.window == 4096
        && c.block == 16
        && c.rank == 256
        && c.top == 32
        && c.group == 16
        && c.conv == 4
        && c.hidden % c.group == 0
        && c.theta == 10000.0
        && c.global == expected
        && c.rope == roped)
}

fn int(o: &Map<String, Value>, k: &str) -> Result<u32, DConfigError> {
    let Some(v) = o.get(k) else {
        return Err(DConfigError::NotRippleDFlash2);
    };
    let Some(i) = v.as_i64() else {
        return Err(DConfigError::NotRippleDFlash2);
    };
    if i <= 0 || i > i64::from(u32::MAX) {
        return Err(DConfigError::NotRippleDFlash2);
    }
    Ok(i as u32)
}

fn float(o: &Map<String, Value>, k: &str) -> Result<f32, DConfigError> {
    let Some(v) = o.get(k) else {
        return Err(DConfigError::NotRippleDFlash2);
    };
    match v {
        Value::Number(n) => n.as_f64().map(|f| f as f32).ok_or(DConfigError::NotRippleDFlash2),
        _ => Err(DConfigError::NotRippleDFlash2),
    }
}

pub const FIXTURE: &str = include_str!("../fixtures/dflash2_config.json");

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `dflash2_config.zig:212  test "ricursive dflash2: the published drafter's config is qualified beside Ripple, another refused"`.
    #[test]
    fn ricursive_dflash2_the_published_drafters_config_is_qualified_beside_ripple_another_refused() {
        let target = target::parse(target::FIXTURE).unwrap();
        let c = parse(FIXTURE, &target).unwrap();
        assert_eq!(c.taps, [1, 20, 39, 58, 77]);
        assert_eq!(c.ring(0), 4224);
        assert_eq!(c.ring(4), 16512);
        assert_eq!(c.dyn_len(), 2560);
        assert!(!c.rope[4] && c.rope[3] && c.global[4] && !c.global[0]);
        let other = FIXTURE.replace("\"block_size\": 16", "\"block_size\": 8");
        assert_eq!(
            parse(&other, &target),
            Err(DConfigError::UnqualifiedRippleDFlash2)
        );
        let clamped = FIXTURE.replace(
            "\"no_rope_layers\"",
            "\"ffn_clamp_threshold\": 20, \"no_rope_layers\"",
        );
        assert_eq!(
            parse(&clamped, &target),
            Err(DConfigError::UnqualifiedRippleDFlash2)
        );
        let not = FIXTURE.replace("DFlash2DraftModel", "Qwen3ForCausalLM");
        assert_eq!(parse(&not, &target), Err(DConfigError::NotRippleDFlash2));
    }

    /// Upstream: `dflash2_config.zig:233  test "ricursive dflash2: a drafter beside another target, past its layers or with its layers moved is refused"`.
    #[test]
    fn ricursive_dflash2_a_drafter_beside_another_target_past_its_layers_or_with_its_layers_moved_is_refused()
    {
        let target = target::parse(target::FIXTURE).unwrap();
        let mut wider = target.clone();
        wider.hidden = 6144;
        assert_eq!(
            parse(FIXTURE, &wider),
            Err(DConfigError::UnqualifiedRippleDFlash2)
        );
        let mut other_vocab = target.clone();
        other_vocab.vocab = 131072;
        assert_eq!(
            parse(FIXTURE, &other_vocab),
            Err(DConfigError::UnqualifiedRippleDFlash2)
        );
        let cases = [
            ("      77\n    ]", "      80\n    ]"),
            ("\"no_rope_layers\": [\n    4\n  ]", "\"no_rope_layers\": [\n    3\n  ]"),
            (
                "\"sliding_attention\",\n    \"full_attention\"",
                "\"full_attention\",\n    \"sliding_attention\"",
            ),
        ];
        for (from, to) in cases {
            let changed = FIXTURE.replace(from, to);
            assert_ne!(changed, FIXTURE);
            assert_eq!(
                parse(&changed, &target),
                Err(DConfigError::UnqualifiedRippleDFlash2)
            );
        }
    }

    /// Upstream: `dflash2_config.zig:256  test "ricursive dflash2: two streams when --parallel is not named, a named count past two refused"`.
    #[test]
    fn ricursive_dflash2_two_streams_when_parallel_is_not_named_a_named_count_past_two_refused() {
        assert_eq!(streams(8, false), Some(MAX_STREAMS));
        assert_eq!(streams(1, false), Some(MAX_STREAMS));
        assert_eq!(streams(1, true), Some(1));
        assert_eq!(streams(2, true), Some(2));
        assert_eq!(streams(3, true), None);
        assert_eq!(streams(8, true), None);
    }
}

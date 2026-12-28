//! GLM-5.3-Flash's DFlash2 drafter config: incoai's five-tap contract read
//! into the shared draft Config.
//!
//! Port of `zig/src/families/glm/metal_dflash_config.zig` (249 lines,
//! including its six inline walks and fixture). The JSON reader keeps its
//! own schema and named refusals rather than routing through the shared
//! drafter parser, so a field that is not incoai's five-tap contract is
//! refused by the name of that field. A JSON syntax or type error is
//! [`Refusal::GlmDflash2Schema`].

use serde_json::{Map, Value};

pub use tensorfold_dflash::config::Config;
use tensorfold_dflash::config::{Variant, MAX_TAPS};

/// The drafter repository this contract reads.
pub const REPOSITORY: &str = "incoai/GLM-5.3-Flash-DFlash2";

/// The target layers whose taps the drafter reads.
pub const TAP_IDS: [u32; 5] = [5, 14, 24, 33, 42];

/// The five taps in the shared config's slots, the rest zero.
const TAP_SLOTS: [u32; MAX_TAPS] = [5, 14, 24, 33, 42, 0, 0, 0];

/// The stock incoai drafter: the shared draft contract's fields at
/// GLM-5.3-Flash's shape.
///
/// Upstream: `metal_dflash_config.zig:17  pub const stock`.
pub const STOCK: Config = Config {
    variant: Variant::Dflash2,
    causal: false,
    hidden: 4096,
    intermediate: 12288,
    layers: 5,
    vocab: 154880,
    heads: 32,
    kv_heads: 8,
    head_dim: 128,
    target_layers: 45,
    block: 8,
    mask: 154856,
    window: 2048,
    group: 16,
    conv: 2,
    rank: 256,
    topk: 16,
    eps: 1e-5,
    theta: 10000.0,
    taps: TAP_SLOTS,
    tap_count: 5,
    full: [false; 8],
    history: 0,
};

/// The GLM drafter's own refusals, each naming the field that is not
/// incoai's five-tap contract.
///
/// Upstream: `metal_dflash_config.zig:40  pub const Refusal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    GlmDflash2Schema,
    GlmDflash2Architecture,
    GlmDflash2ModelType,
    GlmDflash2Dtype,
    GlmDflash2Hidden,
    GlmDflash2Intermediate,
    GlmDflash2Layers,
    GlmDflash2Vocab,
    GlmDflash2Heads,
    GlmDflash2KvHeads,
    GlmDflash2HeadDim,
    GlmDflash2TargetLayers,
    GlmDflash2Block,
    GlmDflash2Mask,
    GlmDflash2Window,
    GlmDflash2Group,
    GlmDflash2Conv,
    GlmDflash2Rank,
    GlmDflash2Topk,
    GlmDflash2Eps,
    GlmDflash2Theta,
    GlmDflash2Taps,
    GlmDflash2Attention,
    GlmDflash2Rope,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Refusal::GlmDflash2Schema => "GlmDflash2Schema",
            Refusal::GlmDflash2Architecture => "GlmDflash2Architecture",
            Refusal::GlmDflash2ModelType => "GlmDflash2ModelType",
            Refusal::GlmDflash2Dtype => "GlmDflash2Dtype",
            Refusal::GlmDflash2Hidden => "GlmDflash2Hidden",
            Refusal::GlmDflash2Intermediate => "GlmDflash2Intermediate",
            Refusal::GlmDflash2Layers => "GlmDflash2Layers",
            Refusal::GlmDflash2Vocab => "GlmDflash2Vocab",
            Refusal::GlmDflash2Heads => "GlmDflash2Heads",
            Refusal::GlmDflash2KvHeads => "GlmDflash2KvHeads",
            Refusal::GlmDflash2HeadDim => "GlmDflash2HeadDim",
            Refusal::GlmDflash2TargetLayers => "GlmDflash2TargetLayers",
            Refusal::GlmDflash2Block => "GlmDflash2Block",
            Refusal::GlmDflash2Mask => "GlmDflash2Mask",
            Refusal::GlmDflash2Window => "GlmDflash2Window",
            Refusal::GlmDflash2Group => "GlmDflash2Group",
            Refusal::GlmDflash2Conv => "GlmDflash2Conv",
            Refusal::GlmDflash2Rank => "GlmDflash2Rank",
            Refusal::GlmDflash2Topk => "GlmDflash2Topk",
            Refusal::GlmDflash2Eps => "GlmDflash2Eps",
            Refusal::GlmDflash2Theta => "GlmDflash2Theta",
            Refusal::GlmDflash2Taps => "GlmDflash2Taps",
            Refusal::GlmDflash2Attention => "GlmDflash2Attention",
            Refusal::GlmDflash2Rope => "GlmDflash2Rope",
        })
    }
}

impl std::error::Error for Refusal {}

/// `c` is incoai's drafter for a 45-layer GLM-5.3-Flash target, or the field
/// that is not.
///
/// Upstream: `metal_dflash_config.zig:68  pub fn check`.
///
/// # Errors
/// The first field of the five-tap contract that differs, or
/// [`Refusal::GlmDflash2Schema`] when the shared draft config check refuses.
pub fn check(c: &Config) -> Result<(), Refusal> {
    if c.hidden != STOCK.hidden {
        return Err(Refusal::GlmDflash2Hidden);
    }
    if c.intermediate != STOCK.intermediate {
        return Err(Refusal::GlmDflash2Intermediate);
    }
    if c.layers != STOCK.layers {
        return Err(Refusal::GlmDflash2Layers);
    }
    if c.vocab != STOCK.vocab {
        return Err(Refusal::GlmDflash2Vocab);
    }
    if c.heads != STOCK.heads {
        return Err(Refusal::GlmDflash2Heads);
    }
    if c.kv_heads != STOCK.kv_heads {
        return Err(Refusal::GlmDflash2KvHeads);
    }
    if c.head_dim != STOCK.head_dim {
        return Err(Refusal::GlmDflash2HeadDim);
    }
    if c.target_layers != STOCK.target_layers {
        return Err(Refusal::GlmDflash2TargetLayers);
    }
    if c.block != STOCK.block {
        return Err(Refusal::GlmDflash2Block);
    }
    if c.mask != STOCK.mask {
        return Err(Refusal::GlmDflash2Mask);
    }
    if c.window != STOCK.window {
        return Err(Refusal::GlmDflash2Window);
    }
    if c.group != STOCK.group {
        return Err(Refusal::GlmDflash2Group);
    }
    if c.conv != STOCK.conv {
        return Err(Refusal::GlmDflash2Conv);
    }
    if c.rank != STOCK.rank {
        return Err(Refusal::GlmDflash2Rank);
    }
    if c.topk != STOCK.topk {
        return Err(Refusal::GlmDflash2Topk);
    }
    if c.eps != STOCK.eps {
        return Err(Refusal::GlmDflash2Eps);
    }
    if c.theta != STOCK.theta {
        return Err(Refusal::GlmDflash2Theta);
    }
    if c.tap_ids() != &TAP_IDS[..] {
        return Err(Refusal::GlmDflash2Taps);
    }
    c.check().map_err(|_| Refusal::GlmDflash2Schema)
}

/// The target's shape this drafter binds to: hidden, vocabulary and layer
/// count, as the engine reads them.
///
/// Upstream: `metal_dflash_config.zig:91  pub const Target`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub hidden: u32,
    pub vocab: u32,
    pub layers: u32,
}

/// `t` is the GLM-5.3-Flash target this drafter's taps and vocabulary belong
/// to.
///
/// Upstream: `metal_dflash_config.zig:94  pub fn bind`.
///
/// # Errors
/// The first field of the drafter or target that differs.
pub fn bind(c: &Config, t: Target) -> Result<(), Refusal> {
    check(c)?;
    if t.hidden != c.hidden {
        return Err(Refusal::GlmDflash2Hidden);
    }
    if t.vocab != c.vocab {
        return Err(Refusal::GlmDflash2Vocab);
    }
    if t.layers != c.target_layers {
        return Err(Refusal::GlmDflash2TargetLayers);
    }
    Ok(())
}

fn object(v: &Value) -> Result<&Map<String, Value>, Refusal> {
    v.as_object().ok_or(Refusal::GlmDflash2Schema)
}

fn integer(o: &Map<String, Value>, name: &str) -> Result<u32, Refusal> {
    let v = o.get(name).ok_or(Refusal::GlmDflash2Schema)?;
    let Value::Number(n) = v else {
        return Err(Refusal::GlmDflash2Schema);
    };
    n.as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(Refusal::GlmDflash2Schema)
}

fn number(o: &Map<String, Value>, name: &str) -> Result<f64, Refusal> {
    let v = o.get(name).ok_or(Refusal::GlmDflash2Schema)?;
    let value = match v {
        Value::Number(n) => n.as_f64().ok_or(Refusal::GlmDflash2Schema)?,
        _ => return Err(Refusal::GlmDflash2Schema),
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Refusal::GlmDflash2Schema)
    }
}

fn text(o: &Map<String, Value>, name: &str, wanted: &str) -> Result<(), Refusal> {
    match o.get(name) {
        Some(Value::String(s)) if s == wanted => Ok(()),
        _ => Err(Refusal::GlmDflash2Schema),
    }
}

fn flag(o: &Map<String, Value>, name: &str, wanted: bool) -> Result<(), Refusal> {
    match o.get(name) {
        Some(Value::Bool(b)) if *b == wanted => Ok(()),
        _ => Err(Refusal::GlmDflash2Schema),
    }
}

/// The drafter's `config.json` text as incoai's five-tap contract, or the
/// field that is not.
///
/// Upstream: `metal_dflash_config.zig:132  pub fn parse`.
///
/// # Errors
/// The first field of the five-tap contract that differs; malformed JSON or
/// a wrongly typed field is [`Refusal::GlmDflash2Schema`].
pub fn parse(raw: &[u8]) -> Result<Config, Refusal> {
    let parsed: Value = serde_json::from_slice(raw).map_err(|_| Refusal::GlmDflash2Schema)?;
    let o = object(&parsed)?;
    let d = object(o.get("dflash_config").ok_or(Refusal::GlmDflash2Schema)?)?;
    let architectures = o.get("architectures").ok_or(Refusal::GlmDflash2Schema)?;
    let arch = match architectures {
        Value::Array(items) if items.len() == 1 => match &items[0] {
            Value::String(s) => s,
            _ => return Err(Refusal::GlmDflash2Schema),
        },
        _ => return Err(Refusal::GlmDflash2Schema),
    };
    if arch != "DFlash2DraftModel" {
        return Err(Refusal::GlmDflash2Architecture);
    }
    text(o, "model_type", "qwen3")?;
    text(o, "dtype", "bfloat16")?;
    text(o, "hidden_act", "silu")?;
    flag(o, "is_causal", false)?;
    flag(o, "attention_bias", false)?;
    flag(o, "tie_word_embeddings", false)?;
    flag(o, "use_sliding_window", true)?;
    if number(o, "attention_dropout")? != 0.0 {
        return Err(Refusal::GlmDflash2Attention);
    }
    let rope = object(o.get("rope_parameters").ok_or(Refusal::GlmDflash2Schema)?)?;
    text(rope, "rope_type", "default")?;
    if let Some(v) = o.get("rope_scaling") {
        if !v.is_null() {
            return Err(Refusal::GlmDflash2Rope);
        }
    }
    let mut c = Config {
        causal: false,
        hidden: integer(o, "hidden_size")?,
        intermediate: integer(o, "intermediate_size")?,
        layers: integer(o, "num_hidden_layers")?,
        vocab: integer(o, "vocab_size")?,
        heads: integer(o, "num_attention_heads")?,
        kv_heads: integer(o, "num_key_value_heads")?,
        head_dim: integer(o, "head_dim")?,
        target_layers: integer(o, "num_target_layers")?,
        block: integer(d, "block_size")?,
        mask: integer(d, "mask_token_id")?,
        window: integer(o, "sliding_window")?,
        group: integer(d, "conv_group_size")?,
        conv: integer(d, "conv_kernel_size")?,
        rank: integer(d, "selector_rank")?,
        topk: integer(d, "selector_top_k")?,
        eps: number(o, "rms_norm_eps")? as f32,
        theta: number(rope, "rope_theta")?,
        ..Config::default()
    };
    let taps = d
        .get("target_layer_ids")
        .ok_or(Refusal::GlmDflash2Schema)?;
    let items = match taps {
        Value::Array(items) if items.len() == TAP_IDS.len() => items,
        _ => return Err(Refusal::GlmDflash2Taps),
    };
    c.taps = [0; MAX_TAPS];
    c.tap_count = TAP_IDS.len() as u32;
    for (i, v) in items.iter().enumerate() {
        let Value::Number(n) = v else {
            return Err(Refusal::GlmDflash2Schema);
        };
        c.taps[i] = n
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(Refusal::GlmDflash2Schema)?;
    }
    let types = o.get("layer_types").ok_or(Refusal::GlmDflash2Schema)?;
    let items = match types {
        Value::Array(items) if items.len() == c.layers as usize => items,
        _ => return Err(Refusal::GlmDflash2Schema),
    };
    for v in items {
        if v.as_str() != Some("sliding_attention") {
            return Err(Refusal::GlmDflash2Attention);
        }
    }
    check(&c)?;
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// incoai's cached drafter config fixture
    /// (`metal_dflash_config.zig:185`).
    const FIXTURE: &str = concat!(
        r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16","hidden_act":"silu","#,
        r#""hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":5,"vocab_size":154880,"#,
        r#""num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"num_target_layers":45,"#,
        r#""is_causal":false,"attention_bias":false,"tie_word_embeddings":false,"attention_dropout":0.0,"#,
        r#""use_sliding_window":true,"sliding_window":2048,"rms_norm_eps":0.00001,"#,
        r#""rope_parameters":{"rope_type":"default","rope_theta":10000.0},"#,
        r#""layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],"#,
        r#""dflash_config":{"block_size":8,"mask_token_id":154856,"conv_group_size":16,"conv_kernel_size":2,"#,
        r#""selector_rank":256,"selector_top_k":16,"target_layer_ids":[5,14,24,33,42]}}"#,
    );

    /// Upstream: `metal_dflash_config.zig:197`.
    #[test]
    fn incoais_cached_schema_resolves_the_stock_five_tap_glm_drafter() {
        let c = parse(FIXTURE.as_bytes()).unwrap();
        assert_eq!(STOCK, c);
        assert_eq!(81, c.tensor_count());
        assert_eq!(47, c.linear_count());
        assert_eq!(20480, c.tap_width());
    }

    /// Upstream: `metal_dflash_config.zig:205`.
    #[test]
    fn a_target_of_another_shape_is_refused_by_the_field_that_differs() {
        let t = |hidden, vocab, layers| Target {
            hidden,
            vocab,
            layers,
        };
        assert_eq!(
            bind(&STOCK, t(5120, 154880, 45)),
            Err(Refusal::GlmDflash2Hidden)
        );
        assert_eq!(
            bind(&STOCK, t(4096, 248320, 45)),
            Err(Refusal::GlmDflash2Vocab)
        );
        assert_eq!(
            bind(&STOCK, t(4096, 154880, 64)),
            Err(Refusal::GlmDflash2TargetLayers)
        );
        assert_eq!(bind(&STOCK, t(4096, 154880, 45)), Ok(()));
    }

    /// Upstream: `metal_dflash_config.zig:212`.
    #[test]
    fn qwen27s_stock_drafter_is_not_a_glm_drafter() {
        assert_eq!(
            check(&Config::default()),
            Err(Refusal::GlmDflash2Hidden)
        );
    }

    /// Upstream: `metal_dflash_config.zig:216`.
    #[test]
    fn a_nine_tap_or_shifted_tap_drafter_is_refused_before_any_weight_is_read() {
        let mut c = STOCK;
        c.taps = [5, 9, 14, 19, 24, 0, 0, 0];
        assert_eq!(check(&c), Err(Refusal::GlmDflash2Taps));
        c = STOCK;
        c.target_layers = 64;
        assert_eq!(check(&c), Err(Refusal::GlmDflash2TargetLayers));
    }

    /// Upstream: `metal_dflash_config.zig:225`.
    #[test]
    fn a_causal_reading_a_scaled_rope_or_a_full_attention_layer_cannot_become_the_default() {
        let causal = FIXTURE.replace("\"is_causal\":false", "\"is_causal\":true");
        assert_eq!(
            parse(causal.as_bytes()),
            Err(Refusal::GlmDflash2Schema)
        );
        let scaled = FIXTURE.replace(
            "\"layer_types\"",
            "\"rope_scaling\":{\"type\":\"yarn\",\"factor\":4.0},\"layer_types\"",
        );
        assert_eq!(parse(scaled.as_bytes()), Err(Refusal::GlmDflash2Rope));
        let full = FIXTURE.replace(
            "\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\"",
            "\"full_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\"",
        );
        assert_eq!(
            parse(full.as_bytes()),
            Err(Refusal::GlmDflash2Attention)
        );
    }

    /// Upstream: `metal_dflash_config.zig:238`.
    #[test]
    fn a_drafter_of_another_vocabulary_or_norm_epsilon_is_refused_by_name() {
        let vocab = FIXTURE.replace("\"vocab_size\":154880", "\"vocab_size\":248320");
        assert_eq!(parse(vocab.as_bytes()), Err(Refusal::GlmDflash2Vocab));
        let eps = FIXTURE.replace("\"rms_norm_eps\":0.00001", "\"rms_norm_eps\":0.000001");
        assert_eq!(parse(eps.as_bytes()), Err(Refusal::GlmDflash2Eps));
        let theta = FIXTURE.replace("\"rope_theta\":10000.0", "\"rope_theta\":10000000.0");
        assert_eq!(parse(theta.as_bytes()), Err(Refusal::GlmDflash2Theta));
    }
}

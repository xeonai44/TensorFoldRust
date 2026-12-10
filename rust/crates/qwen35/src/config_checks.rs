//! What a Qwen3.5 config must declare for the HIP engine: activation, gate,
//! state, layers, rope, end ids, sizes.
//!
//! Port of `zig/src/families/qwen3_5/config_checks.zig` (229 lines).

use serde_json::{Map, Value};
use tensorfold_core::qwen35_layers::{self, Error as LayersError};
use tensorfold_core::qwen35_rules::{self, Backend, Error as RulesError};
use tensorfold_core::rope_config;
use tensorfold_core::tokenizer::eos::{self, BufferError, Policy};

/// The config's refusals: its own and the rules' and layer pattern's
/// (config_checks.zig:9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadEos,
    TooManyEos,
    MissingEos,
    InvalidConfig,
    InvalidRotary,
    ZeroHeadCount,
    Rules(RulesError),
    Layers(LayersError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadEos => f.write_str("BadEos"),
            Error::TooManyEos => f.write_str("TooManyEos"),
            Error::MissingEos => f.write_str("MissingEos"),
            Error::InvalidConfig => f.write_str("InvalidConfig"),
            Error::InvalidRotary => f.write_str("InvalidRotary"),
            Error::ZeroHeadCount => f.write_str("ZeroHeadCount"),
            Error::Rules(e) => e.fmt(f),
            Error::Layers(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<RulesError> for Error {
    fn from(e: RulesError) -> Self {
        Error::Rules(e)
    }
}

impl From<LayersError> for Error {
    fn from(e: LayersError) -> Self {
        Error::Layers(e)
    }
}

/// The most end ids a checkpoint may declare across config.json and
/// generation_config.json (config_checks.zig:12).
pub const MAX_EOS: usize = 8;

/// The most decoder layers a config may declare
/// (config_checks.zig:18).
pub const MAX_LAYERS: usize = 128;

/// Each layer's kind (true: full attention), by the rule every backend
/// shares (config_checks.zig:21).
///
/// # Errors
/// [`Error::InvalidConfig`] for no layers or too many, or the pattern's
/// refusal.
pub fn layers(
    out: &mut [bool; MAX_LAYERS],
    tower: &Map<String, Value>,
    count: usize,
) -> Result<(), Error> {
    if count == 0 || count > MAX_LAYERS {
        return Err(Error::InvalidConfig);
    }
    out.fill(false);
    qwen35_layers::read(&mut out[..count], tower)?;
    Ok(())
}

/// The multimodal rope's three sections and their interleaving
/// (config_checks.zig:28).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mrope {
    pub section: [usize; 3],
    pub interleaved: bool,
}

impl Default for Mrope {
    fn default() -> Self {
        Mrope {
            section: [11, 11, 10],
            interleaved: true,
        }
    }
}

/// A JSON boolean, or the 0 / 1 some conversions write in its place
/// (config_checks.zig:119).
fn is_flag(v: &Value, want: bool) -> bool {
    match v {
        Value::Bool(b) => *b == want,
        Value::Number(n) => n.as_i64() == Some(i64::from(want)),
        _ => false,
    }
}

/// `rope_parameters`' mrope fields: three sections filling half the rotary
/// width, interleaved -- the kernels' layout (config_checks.zig:31).
///
/// # Errors
/// [`Error::InvalidRotary`] for a non-interleaved flag, a malformed section
/// list, a negative section, or one that does not fill half the width.
pub fn mrope(rope: &Map<String, Value>, rotary: usize) -> Result<Mrope, Error> {
    let mut m = Mrope::default();
    if let Some(v) = rope.get("mrope_interleaved")
        && !is_flag(v, true)
    {
        return Err(Error::InvalidRotary);
    }
    let Some(list) = rope.get("mrope_section") else {
        return Ok(m);
    };
    if list.is_null() {
        return Ok(m);
    }
    let Value::Array(items) = list else {
        return Err(Error::InvalidRotary);
    };
    if items.len() != 3 {
        return Err(Error::InvalidRotary);
    }
    let mut sum: usize = 0;
    for (item, x) in items.iter().zip(m.section.iter_mut()) {
        let Some(n) = item.as_u64() else {
            return Err(Error::InvalidRotary);
        };
        *x = usize::try_from(n).map_err(|_| Error::InvalidRotary)?;
        sum += *x;
    }
    if sum * 2 != rotary {
        return Err(Error::InvalidRotary);
    }
    Ok(m)
}

/// Unscaled rope only: a tower's `rope_scaling`, or a `rope_type`/`type` not
/// default, would be read as plain rope (config_checks.zig:48).
///
/// # Errors
/// [`Error::InvalidRotary`] for a scaled rope.
pub fn default_rope(tower: &Map<String, Value>, rope: &Map<String, Value>) -> Result<(), Error> {
    if rope_config::scaled(tower, Some(rope)).is_some() {
        return Err(Error::InvalidRotary);
    }
    Ok(())
}

/// `max_position_embeddings`: a positive token count, else the family's
/// 262,144 (config_checks.zig:53).
///
/// # Errors
/// [`Error::InvalidConfig`] for a non-integer, non-positive or too-wide count.
pub fn max_position(tower: &Map<String, Value>) -> Result<usize, Error> {
    let Some(v) = tower.get("max_position_embeddings") else {
        return Ok(262144);
    };
    let Some(n) = v.as_i64() else {
        return Err(Error::InvalidConfig);
    };
    if n <= 0 || n > i64::from(u32::MAX) {
        return Err(Error::InvalidConfig);
    }
    Ok(n as usize)
}

/// Refuses a tower whose activation, attention gate, attention bias or
/// recurrent state type the kernels do not compute
/// (config_checks.zig:60).
///
/// # Errors
/// The rule's own refusal word.
pub fn computes(tower: &Map<String, Value>) -> Result<(), Error> {
    Ok(qwen35_rules::check(tower, Backend::Hip)?)
}

/// The sizes the kernels index with 32-bit counts and the host multiplies
/// (config_checks.zig:65).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sizes {
    pub hidden: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv: usize,
    pub experts: usize,
    pub moe_width: usize,
    pub shared_width: usize,
}

/// Every head count the host divides by or groups with: 0 is refused by name
/// before any division (config_checks.zig:83).
///
/// # Errors
/// [`Error::ZeroHeadCount`] for a zero count.
pub fn heads(counts: &[usize]) -> Result<(), Error> {
    for n in counts {
        if *n == 0 {
            return Err(Error::ZeroHeadCount);
        }
    }
    Ok(())
}

fn mul(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::InvalidConfig)
}

fn add(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::InvalidConfig)
}

/// Every product the host multiplies and the kernels index must fit 32 bits
/// (config_checks.zig:87).
///
/// # Errors
/// [`Error::ZeroHeadCount`] for a zero head count,
/// [`Error::InvalidConfig`] for uneven groups or an overflowing product.
pub fn products(s: &Sizes) -> Result<(), Error> {
    heads(&[s.heads, s.kv_heads, s.key_heads, s.value_heads])?;
    if s.heads % s.kv_heads != 0 || s.value_heads % s.key_heads != 0 {
        return Err(Error::InvalidConfig);
    }
    let limit: usize = u32::MAX as usize;
    let q = mul(mul(s.heads, s.head_dim)?, 2)?;
    let kv = mul(s.kv_heads, s.head_dim)?;
    let k = mul(s.key_heads, s.key_dim)?;
    let v = mul(s.value_heads, s.value_dim)?;
    let conv = mul(add(mul(k, 2)?, v)?, s.conv)?;
    let state = mul(mul(v, s.key_dim)?, 4)?;
    let widths = [
        q,
        kv,
        conv,
        state,
        mul(s.hidden, s.intermediate)?,
        mul(s.hidden, s.vocab)?,
        mul(s.hidden, mul(s.experts, s.moe_width)?)?,
        mul(s.hidden, s.shared_width)?,
    ];
    for w in widths {
        if w > limit {
            return Err(Error::InvalidConfig);
        }
    }
    Ok(())
}

/// The HIP loader's end ids by core's Qwen 3.5 policy: the root's, the
/// tower's only when it gave none, then generation's
/// (config_checks.zig:102).
///
/// # Errors
/// The EOS reader's refusals, a bad value named `BadEos`.
pub fn eos<'a>(
    out: &'a mut [u32; MAX_EOS],
    root: &Map<String, Value>,
    tower: &Map<String, Value>,
    generation: Option<&Map<String, Value>>,
    vocab: usize,
) -> Result<&'a [u32], Error> {
    let policy: Policy = eos::QWEN35;
    let root = Value::Object(root.clone());
    let tower = Value::Object(tower.clone());
    let generation = match generation {
        Some(g) => Value::Object(g.clone()),
        None => Value::Null,
    };
    eos::collect(out, policy, &root, &tower, &generation, vocab).map_err(|e| match e {
        BufferError::BadEosValue => Error::BadEos,
        BufferError::BadEos => Error::BadEos,
        BufferError::TooManyEos => Error::TooManyEos,
        BufferError::MissingEos => Error::MissingEos,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(text: &str) -> Map<String, Value> {
        serde_json::from_str::<Value>(text)
            .expect("the walk passes JSON")
            .as_object()
            .expect("an object")
            .clone()
    }

    /// Upstream's walk (config_checks.zig:131): the computed parts pass, 0
    /// and 1 stand for false and true, and each wrong value refuses by name.
    #[test]
    fn the_computed_parts_pass_and_each_wrong_value_refuses() {
        computes(&parsed("{}")).unwrap();
        computes(&parsed(
            r#"{"hidden_act":"silu","output_gate_type":"swish","attn_output_gate":1,"attention_bias":0,"mamba_ssm_dtype":"float32"}"#,
        ))
        .unwrap();
        assert_eq!(
            computes(&parsed(r#"{"hidden_act":"gelu"}"#)),
            Err(Error::Rules(qwen35_rules::Error::UnsupportedActivation))
        );
        assert_eq!(
            computes(&parsed(r#"{"output_gate_type":"sigmoid"}"#)),
            Err(Error::Rules(qwen35_rules::Error::UnsupportedAttentionGate))
        );
        assert_eq!(
            computes(&parsed(r#"{"attn_output_gate":false}"#)),
            Err(Error::Rules(qwen35_rules::Error::UnsupportedAttentionGate))
        );
        assert_eq!(
            computes(&parsed(r#"{"attention_bias":true}"#)),
            Err(Error::Rules(qwen35_rules::Error::UnsupportedAttentionGate))
        );
        assert_eq!(
            computes(&parsed(r#"{"mamba_ssm_dtype":"bfloat16"}"#)),
            Err(Error::Rules(qwen35_rules::Error::UnsupportedStateType))
        );
        assert_eq!(
            computes(&parsed(r#"{"linear_attn_state_dtype":"float16"}"#)),
            Err(Error::Rules(qwen35_rules::Error::UnsupportedStateType))
        );
    }

    /// Upstream's walk (config_checks.zig:145): end ids once each, refused
    /// past the vocabulary or missing.
    #[test]
    fn the_end_ids_are_collected_once_and_refused_past_the_vocabulary() {
        let mut out = [0u32; MAX_EOS];
        let ids = eos(
            &mut out,
            &parsed("{}"),
            &parsed(r#"{"eos_token_id":248044}"#),
            Some(&parsed(r#"{"eos_token_id":[248046,248044]}"#)),
            248320,
        )
        .unwrap();
        assert_eq!(ids, [248044, 248046]);
        assert_eq!(
            eos(&mut out, &parsed("{}"), &parsed("{}"), None, 10),
            Err(Error::MissingEos)
        );
        assert_eq!(
            eos(
                &mut out,
                &parsed(r#"{"eos_token_id":10}"#),
                &parsed("{}"),
                None,
                10
            ),
            Err(Error::BadEos)
        );
        assert_eq!(
            eos(
                &mut out,
                &parsed(r#"{"eos_token_id":"2"}"#),
                &parsed("{}"),
                None,
                10
            ),
            Err(Error::BadEos)
        );
        assert_eq!(
            eos(
                &mut out,
                &parsed(r#"{"eos_token_id":[0,1,2,3,4,5,6,7,8]}"#),
                &parsed("{}"),
                None,
                10
            ),
            Err(Error::TooManyEos)
        );
    }

    /// Upstream's walk (config_checks.zig:159): past 32 bits, uneven groups
    /// and zero head counts refuse.
    #[test]
    fn the_size_products_refuse_overflows_and_zero_heads() {
        let ok = Sizes {
            hidden: 5120,
            intermediate: 17408,
            vocab: 248320,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            key_heads: 16,
            value_heads: 48,
            key_dim: 128,
            value_dim: 128,
            conv: 4,
            experts: 0,
            moe_width: 0,
            shared_width: 0,
        };
        products(&ok).unwrap();
        products(&Sizes {
            experts: 256,
            moe_width: 512,
            ..ok
        })
        .unwrap();
        assert_eq!(
            products(&Sizes {
                vocab: 1 << 20,
                ..ok
            }),
            Err(Error::InvalidConfig)
        );
        for name in ["heads", "kv_heads", "key_heads", "value_heads"] {
            let mut zero = ok;
            match name {
                "heads" => zero.heads = 0,
                "kv_heads" => zero.kv_heads = 0,
                "key_heads" => zero.key_heads = 0,
                _ => zero.value_heads = 0,
            }
            assert_eq!(products(&zero), Err(Error::ZeroHeadCount), "{name}");
        }
        assert_eq!(
            products(&Sizes { kv_heads: 5, ..ok }),
            Err(Error::InvalidConfig)
        );
        assert_eq!(
            products(&Sizes {
                hidden: usize::MAX / 2,
                ..ok
            }),
            Err(Error::InvalidConfig)
        );
    }

    /// Upstream's walk (config_checks.zig:182): layer kinds from the list or the interval.
    #[test]
    fn the_layer_kinds_come_from_the_list_or_the_interval() {
        let mut kinds = [false; MAX_LAYERS];
        layers(&mut kinds, &parsed("{}"), 8).unwrap();
        assert_eq!(
            kinds[..8],
            [false, false, false, true, false, false, false, true]
        );
        layers(
            &mut kinds,
            &parsed(r#"{"layer_types":["full_attention","linear_attention","full_attention"]}"#),
            3,
        )
        .unwrap();
        assert_eq!(kinds[..3], [true, false, true]);
        layers(&mut kinds, &parsed(r#"{"layer_types":["full_attention","linear_attention"],"full_attention_interval":0}"#), 2).unwrap();
        assert_eq!(kinds[..2], [true, false]);
        assert_eq!(
            layers(
                &mut kinds,
                &parsed(r#"{"layer_types":["full_attention"]}"#),
                3
            ),
            Err(Error::Layers(
                tensorfold_core::qwen35_layers::Error::BadLayerTypes
            ))
        );
        assert_eq!(
            layers(
                &mut kinds,
                &parsed(r#"{"layer_types":["sliding_attention"]}"#),
                1
            ),
            Err(Error::Layers(
                tensorfold_core::qwen35_layers::Error::UnsupportedLayerTypes
            ))
        );
        assert_eq!(
            layers(&mut kinds, &parsed("{}"), MAX_LAYERS + 1),
            Err(Error::InvalidConfig)
        );
    }

    /// Upstream's walk (config_checks.zig:198): mrope's sections fill half the
    /// rotary width; max_position is positive.
    #[test]
    fn the_mrope_sections_and_max_position_are_checked() {
        let m = mrope(
            &parsed(r#"{"mrope_section":[11,11,10],"mrope_interleaved":true}"#),
            64,
        )
        .unwrap();
        assert_eq!(m.section, [11, 11, 10]);
        assert_eq!(mrope(&parsed("{}"), 64).unwrap(), Mrope::default());
        assert_eq!(
            mrope(&parsed(r#"{"mrope_section":[11,11,11]}"#), 64),
            Err(Error::InvalidRotary)
        );
        assert_eq!(
            mrope(&parsed(r#"{"mrope_section":[32,32]}"#), 64),
            Err(Error::InvalidRotary)
        );
        assert_eq!(
            mrope(&parsed(r#"{"mrope_interleaved":false}"#), 64),
            Err(Error::InvalidRotary)
        );
        assert_eq!(max_position(&parsed("{}")), Ok(262144));
        assert_eq!(
            max_position(&parsed(r#"{"max_position_embeddings":32768}"#)),
            Ok(32768)
        );
        assert_eq!(
            max_position(&parsed(r#"{"max_position_embeddings":0}"#)),
            Err(Error::InvalidConfig)
        );
    }

    /// Upstream's walk (config_checks.zig:213): a scaled rope is refused,
    /// default and absent pass.
    #[test]
    fn a_scaled_rope_is_refused_and_a_default_one_passes() {
        let cases = [
            (
                r#"{"rope_parameters":{"rope_type":"yarn","factor":4.0}}"#,
                true,
            ),
            (r#"{"rope_parameters":{"type":"yarn"}}"#, true),
            (
                r#"{"rope_parameters":{"rope_type":"default"},"rope_scaling":{"type":"yarn"}}"#,
                true,
            ),
            (
                r#"{"rope_parameters":{"rope_type":"default"},"rope_scaling":null}"#,
                false,
            ),
            (r#"{"rope_parameters":{"rope_theta":10000000}}"#, false),
        ];
        for (text, refused) in cases {
            let t = parsed(text);
            let got = default_rope(&t, t["rope_parameters"].as_object().unwrap());
            if refused {
                assert_eq!(got, Err(Error::InvalidRotary), "{text}");
            } else {
                got.unwrap();
            }
        }
    }
}

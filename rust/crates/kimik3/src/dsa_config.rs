//! The supported K3.1 release geometry; unknown DSA semantics or shapes must
//! never fall back to dense K3.
//!
//! Port of `zig/src/families/kimi_k3/dsa_config.zig` (111 lines).

use serde_json::{Map, Value};

/// The most tokens one request evaluates, prefix and reply (dsa_config.zig:5).
pub const PREFIX_LIMIT: u32 = 2047;

/// The K3.1 indexer's geometry (dsa_config.zig:7 Indexer).
///
/// Upstream's field defaults are the supported release geometry
/// (`heads = 32`, `dim = 128`, `topk = 2048`), so the default value and the
/// admitted parse result are the same record; `parse` returns it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Indexer {
    pub heads: u32,
    pub dim: u32,
    pub topk: u32,
}

impl Default for Indexer {
    fn default() -> Self {
        Indexer::geometry()
    }
}

impl Indexer {
    pub fn geometry() -> Indexer {
        Indexer {
            heads: 32,
            dim: 128,
            topk: 2048,
        }
    }
}

/// The user-visible limit line (dsa_config.zig:8).
pub const LIMIT_MESSAGE: &str =
    "Kimi K3.1 supports at most 2047 total evaluated tokens, including the cached prefix and reply";

/// The config's refusals (dsa_config.zig's own set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadK31Config,
    UnsupportedK31Shape,
    BadK31Layers,
    MissingK31Dsa,
    UnsupportedK31Identity,
    UnsupportedK31Dsa,
    K31ContextLimit,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadK31Config => "BadK31Config",
            Error::UnsupportedK31Shape => "UnsupportedK31Shape",
            Error::BadK31Layers => "BadK31Layers",
            Error::MissingK31Dsa => "MissingK31Dsa",
            Error::UnsupportedK31Identity => "UnsupportedK31Identity",
            Error::UnsupportedK31Dsa => "UnsupportedK31Dsa",
            Error::K31ContextLimit => "K31ContextLimit",
        })
    }
}

impl std::error::Error for Error {}

fn object(v: &Value) -> Result<&Map<String, Value>, Error> {
    v.as_object().ok_or(Error::BadK31Config)
}

fn integer(o: &Map<String, Value>, key: &str, want: i64) -> Result<(), Error> {
    let v = o.get(key).ok_or(Error::BadK31Config)?;
    if v.as_i64() != Some(want) {
        return Err(Error::UnsupportedK31Shape);
    }
    Ok(())
}

fn number(o: &Map<String, Value>, key: &str, want: f64) -> Result<(), Error> {
    let v = o.get(key).ok_or(Error::BadK31Config)?;
    let got = match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadK31Config)?,
        _ => return Err(Error::BadK31Config),
    };
    if got != want {
        return Err(Error::UnsupportedK31Shape);
    }
    Ok(())
}

fn string(o: &Map<String, Value>, key: &str, want: &str) -> Result<(), Error> {
    let v = o.get(key).ok_or(Error::BadK31Config)?;
    if v.as_str() != Some(want) {
        return Err(Error::UnsupportedK31Shape);
    }
    Ok(())
}

fn boolean(o: &Map<String, Value>, key: &str, want: bool) -> Result<(), Error> {
    let v = o.get(key).ok_or(Error::BadK31Config)?;
    if v.as_bool() != Some(want) {
        return Err(Error::UnsupportedK31Shape);
    }
    Ok(())
}

/// A set of 1-based layer numbers in `1..=93`, each once
/// (dsa_config.zig:38 layerSet).
fn layer_set(o: &Map<String, Value>, key: &str) -> Result<[bool; 128], Error> {
    let v = o.get(key).ok_or(Error::BadK31Config)?;
    let Value::Array(items) = v else {
        return Err(Error::BadK31Config);
    };
    let mut set = [false; 128];
    for l in items {
        let Some(l) = l.as_i64() else {
            return Err(Error::BadK31Layers);
        };
        if !(1..=93).contains(&l) {
            return Err(Error::BadK31Layers);
        }
        let i = (l - 1) as usize;
        if set[i] {
            return Err(Error::BadK31Layers);
        }
        set[i] = true;
    }
    Ok(set)
}

/// The K3.1 indexer when the config declares the supported geometry, none
/// when it is not a K3.1 config (dsa_config.zig:52 parse).
///
/// # Errors
/// See [`Error`]: a missing DSA block on a K3.1 root, an identity mismatch,
/// a shape the release does not support, or a bad layer set.
pub fn parse(
    root: &Map<String, Value>,
    text: &Map<String, Value>,
) -> Result<Option<Indexer>, Error> {
    let kind = root.get("model_type");
    let k31 = kind.is_some_and(|v| v.as_str() == Some("kimi_k31"));
    let Some(dv) = text.get("dsa_config") else {
        return if k31 {
            Err(Error::MissingK31Dsa)
        } else {
            Ok(None)
        };
    };
    if !k31 && root.contains_key("text_config") {
        return Err(Error::UnsupportedK31Identity);
    }
    string(text, "model_type", "kimi_linear")?;
    let d = object(dv)?;
    let keys = [
        "dsa_layers",
        "index_topk",
        "index_head_dim",
        "index_num_heads",
        "index_rope_dim",
        "index_k_norm_type",
        "index_topk_freq",
        "index_skip_topk_offset",
    ];
    if d.len() != keys.len() {
        return Err(Error::UnsupportedK31Dsa);
    }
    integer(d, "index_topk", 2048)?;
    integer(d, "index_head_dim", 128)?;
    integer(d, "index_num_heads", 32)?;
    integer(d, "index_rope_dim", 0)?;
    string(d, "index_k_norm_type", "layernorm")?;
    integer(d, "index_topk_freq", 1)?;
    integer(d, "index_skip_topk_offset", 1)?;
    for (key, want) in [
        ("hidden_size", 7168),
        ("num_hidden_layers", 93),
        ("vocab_size", 163840),
        ("first_k_dense_replace", 1),
        ("intermediate_size", 33792),
        ("num_experts", 896),
        ("num_experts_per_token", 16),
        ("num_shared_experts", 2),
        ("moe_intermediate_size", 3072),
        ("routed_expert_hidden_size", 3584),
        ("num_attention_heads", 96),
        ("num_key_value_heads", 96),
        ("q_lora_rank", 1536),
        ("kv_lora_rank", 512),
        ("qk_nope_head_dim", 128),
        ("qk_rope_head_dim", 64),
        ("v_head_dim", 128),
        ("attn_res_block_size", 12),
        ("num_nextn_predict_layers", 0),
        ("num_expert_group", 1),
        ("topk_group", 1),
        ("moe_layer_freq", 1),
    ] {
        integer(text, key, want)?;
    }
    number(text, "rms_norm_eps", 1e-5)?;
    number(text, "activation_situ_beta", 4.0)?;
    number(text, "activation_situ_linear_beta", 25.0)?;
    number(text, "routed_scaling_factor", 1.0)?;
    string(text, "hidden_act", "situ")?;
    string(text, "moe_router_activation_func", "sigmoid")?;
    for key in [
        "latent_moe_use_norm",
        "mla_use_nope",
        "mla_use_output_gate",
        "moe_renormalize",
    ] {
        boolean(text, key, true)?;
    }
    let la = object(text.get("linear_attn_config").ok_or(Error::BadK31Config)?)?;
    integer(la, "num_heads", 96)?;
    integer(la, "head_dim", 128)?;
    integer(la, "short_conv_kernel_size", 4)?;
    number(la, "gate_lower_bound", -5.0)?;
    boolean(la, "use_full_rank_gate", true)?;
    let ds = layer_set(d, "dsa_layers")?;
    let full = layer_set(la, "full_attn_layers")?;
    let mut expected = [false; 128];
    let mut i: usize = 3;
    while i < 92 {
        expected[i] = true;
        i += 4;
    }
    expected[92] = true;
    if ds != full || ds != expected {
        return Err(Error::BadK31Layers);
    }
    let kd = layer_set(la, "kda_layers")?;
    for l in 0..93 {
        if kd[l] == ds[l] {
            return Err(Error::BadK31Layers);
        }
    }
    Ok(Some(Indexer::default()))
}

/// Stop one token below the GLM all-visible boundary, including the offset's
/// possible one-position shift (dsa_config.zig:109 checkEnd).
///
/// # Errors
/// [`Error::K31ContextLimit`] past the prefix limit.
pub fn check_end(pos: u32, rows: u32) -> Result<(), Error> {
    if u64::from(pos) + u64::from(rows) > u64::from(PREFIX_LIMIT) {
        return Err(Error::K31ContextLimit);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The supported K3.1 config: the DSA layer set every fourth layer from 4
    /// and the last, the complementary KDA set.
    fn good() -> (Map<String, Value>, Map<String, Value>) {
        let expected: Vec<i64> = (3..92).step_by(4).chain([92]).map(|i| i + 1).collect();
        let kda: Vec<i64> = (1..=93).filter(|l| !expected.contains(l)).collect();
        let dsa = json!({
            "dsa_layers": expected,
            "index_topk": 2048,
            "index_head_dim": 128,
            "index_num_heads": 32,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1
        });
        let la = json!({
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5,
            "use_full_rank_gate": true,
            "full_attn_layers": expected,
            "kda_layers": kda
        });
        let mut text = Map::new();
        text.insert("model_type".into(), json!("kimi_linear"));
        text.insert("dsa_config".into(), dsa);
        text.insert("linear_attn_config".into(), la);
        for (key, value) in [
            ("hidden_size", json!(7168)),
            ("num_hidden_layers", json!(93)),
            ("vocab_size", json!(163840)),
            ("first_k_dense_replace", json!(1)),
            ("intermediate_size", json!(33792)),
            ("num_experts", json!(896)),
            ("num_experts_per_token", json!(16)),
            ("num_shared_experts", json!(2)),
            ("moe_intermediate_size", json!(3072)),
            ("routed_expert_hidden_size", json!(3584)),
            ("num_attention_heads", json!(96)),
            ("num_key_value_heads", json!(96)),
            ("q_lora_rank", json!(1536)),
            ("kv_lora_rank", json!(512)),
            ("qk_nope_head_dim", json!(128)),
            ("qk_rope_head_dim", json!(64)),
            ("v_head_dim", json!(128)),
            ("attn_res_block_size", json!(12)),
            ("num_nextn_predict_layers", json!(0)),
            ("num_expert_group", json!(1)),
            ("topk_group", json!(1)),
            ("moe_layer_freq", json!(1)),
            ("rms_norm_eps", json!(1e-5)),
            ("activation_situ_beta", json!(4)),
            ("activation_situ_linear_beta", json!(25)),
            ("routed_scaling_factor", json!(1)),
            ("hidden_act", json!("situ")),
            ("moe_router_activation_func", json!("sigmoid")),
            ("latent_moe_use_norm", json!(true)),
            ("mla_use_nope", json!(true)),
            ("mla_use_output_gate", json!(true)),
            ("moe_renormalize", json!(true)),
        ] {
            text.insert(key.into(), value);
        }
        let root = json!({ "model_type": "kimi_k31" });
        (root.as_object().unwrap().clone(), text)
    }

    /// The supported geometry is admitted, and the identity and shape checks
    /// refuse with their own names (dsa_config.zig:52).
    #[test]
    fn the_k31_geometry_is_admitted_and_every_mismatch_refused() {
        let (root, text) = good();
        assert_eq!(parse(&root, &text), Ok(Some(Indexer::default())));
        // a non-K3.1 config is not this reader's
        let other = json!({ "model_type": "kimi_k3" })
            .as_object()
            .unwrap()
            .clone();
        let mut plain = text.clone();
        plain.remove("dsa_config");
        assert_eq!(parse(&other, &plain), Ok(None));
        // a K3.1 root must have the DSA block
        assert_eq!(parse(&root, &plain), Err(Error::MissingK31Dsa));
        // a text_config on a non-K3.1 root is another identity
        let mut nested = other.clone();
        nested.insert("text_config".into(), Value::Object(text.clone()));
        assert_eq!(parse(&nested, &text), Err(Error::UnsupportedK31Identity));
        // a wrong shape is named
        let mut wrong = text.clone();
        wrong.insert("hidden_size".into(), json!(7167));
        assert_eq!(parse(&root, &wrong), Err(Error::UnsupportedK31Shape));
        // a bad layer set is named
        let mut layers = text.clone();
        layers
            .get_mut("linear_attn_config")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("kda_layers".into(), json!([4]));
        assert_eq!(parse(&root, &layers), Err(Error::BadK31Layers));
    }

    /// The context limit is inclusive of the prefix and one below the boundary
    /// (dsa_config.zig:109).
    #[test]
    fn the_context_limit_counts_the_prefix_and_reply() {
        assert_eq!(check_end(0, 2047), Ok(()));
        assert_eq!(check_end(2047, 1), Err(Error::K31ContextLimit));
        assert_eq!(check_end(2000, 47), Ok(()));
        assert_eq!(check_end(2000, 48), Err(Error::K31ContextLimit));
    }
}

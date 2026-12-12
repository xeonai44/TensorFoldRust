//! The release config.json, edits to it and a small shape, std only: tests
//! in any module can import it by path.
//!
//! Port of `zig/src/families/ernie5_5/config_edit.zig` (37 lines).

use serde_json::Value;

/// The release config.json.
///
/// Upstream: `config_edit.zig:4  pub const release_json`.
pub const RELEASE_JSON: &str = include_str!("../fixtures/config.json");

/// A key set to JSON text, or removed when the text is none.
///
/// Upstream: `config_edit.zig:6  pub const Edit`.
pub type Edit = (&'static str, Option<&'static str>);

/// The release config with `edits` applied (upstream allocates into a
/// caller's allocator; the port returns the owned text).
///
/// Upstream: `config_edit.zig:9  pub fn edited`.
///
/// # Errors
/// When the release config or an edit's text is not JSON.
///
/// # Panics
/// When the release config is not a JSON object (upstream indexes its
/// `object` field directly).
pub fn edited(edits: &[Edit]) -> Result<String, serde_json::Error> {
    let mut doc: Value = serde_json::from_str(RELEASE_JSON)?;
    let object = doc
        .as_object_mut()
        .expect("the release config is a JSON object");
    for (key, value) in edits {
        match value {
            Some(v) => {
                object.insert((*key).to_string(), serde_json::from_str(v)?);
            }
            None => {
                object.remove(*key);
            }
        }
    }
    serde_json::to_string(&doc)
}

/// Four layers (HCA with the dense FFN, DSA, two HCA) at small widths, with
/// two draft taps: every kind the map holds.
///
/// Upstream: `config_edit.zig:20  pub const small`.
pub const SMALL: &[Edit] = &[
    ("hidden_size", Some("64")),
    ("num_hidden_layers", Some("4")),
    ("compress_ratios", Some("[4, -2, 4, 4]")),
    ("vocab_size", Some("300")),
    ("num_attention_heads", Some("4")),
    ("head_dim", Some("32")),
    ("qk_nope_head_dim", Some("24")),
    ("qk_rope_head_dim", Some("8")),
    ("v_head_dim", Some("32")),
    ("q_lora_rank", Some("16")),
    ("o_groups", Some("2")),
    ("o_lora_rank", Some("16")),
    ("sliding_window", Some("4")),
    ("hybrid_mla_num_attention_heads", Some("4")),
    ("hybrid_mla_num_key_value_heads", Some("4")),
    ("hybrid_mla_q_lora_rank", Some("16")),
    ("hybrid_mla_kv_lora_rank", Some("16")),
    ("hybrid_mla_qk_nope_head_dim", Some("8")),
    ("hybrid_mla_qk_rope_head_dim", Some("8")),
    ("hybrid_mla_v_head_dim", Some("8")),
    ("index_n_heads", Some("2")),
    ("index_head_dim", Some("8")),
    ("index_topk", Some("8")),
    ("n_routed_experts", Some("8")),
    ("num_experts_per_tok", Some("2")),
    ("moe_intermediate_size", Some("32")),
    ("moe_latent_size", Some("32")),
    ("intermediate_size", Some("96")),
    ("dspark_target_layer_ids", Some("[2, 3]")),
    ("dspark_noise_token_id", Some("10")),
    ("dspark_markov_rank", Some("8")),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the no-edit round trip, the key
    /// replacement and removal, and the small shape's edited values.
    #[test]
    fn edits_replace_or_remove_keys_of_the_release_config() {
        let release: Value = serde_json::from_str(RELEASE_JSON).expect("release json");
        let round_trip: Value =
            serde_json::from_str(&edited(&[]).expect("no edits")).expect("json");
        assert_eq!(release, round_trip);

        let one: Value = serde_json::from_str(
            &edited(&[("hidden_size", Some("64")), ("vocab_size", None)]).expect("edits"),
        )
        .expect("json");
        assert_eq!(one["hidden_size"], 64);
        assert!(one.get("vocab_size").is_none(), "{one}");

        assert_eq!(SMALL.len(), 31);
        let small: Value = serde_json::from_str(&edited(SMALL).expect("small")).expect("json");
        assert_eq!(small["hidden_size"], 64);
        assert_eq!(small["num_hidden_layers"], 4);
        assert_eq!(small["compress_ratios"], serde_json::json!([4, -2, 4, 4]));
        assert_eq!(small["vocab_size"], 300);
        assert_eq!(small["dspark_target_layer_ids"], serde_json::json!([2, 3]));

        assert!(edited(&[("hidden_size", Some("not json"))]).is_err());
    }
}

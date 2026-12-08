//! Qwen4 admission walks over the synthetic fixtures: explicit dimensions,
//! every unsupported semantic refused by name, the wrapped embedding ties,
//! the released schema, and the packed-expert router gates.
//!
//! Port of `zig/src/families/qwen4/config_test.zig` (221 lines). The
//! upstream walk that drives `graph.zig`'s layers/geometry is deferred with
//! that module (the graph tranche); its admission half is kept below.

use serde_json::{json, Value};
use tensorfold_qwen4::config::{self, ConfigError, Kind};
use tensorfold_qwen4::fields::Problem;
use tensorfold_qwen4::quant;

const TINY: &str = include_str!("fixtures/tiny-dense.json");
const RELEASED: &str = include_str!("fixtures/released-dense.json");

fn parse(bytes: &str) -> Result<config::Config, ConfigError> {
    let mut p = Problem::new();
    config::parse(bytes.as_bytes(), &mut p)
}

#[test]
fn explicit_dense_dimensions_and_both_mixers() {
    // upstream config_test.zig:7's test
    let c = parse(TINY).expect("the tiny dense config admits");
    assert_eq!(c.wide(), 64);
    assert_eq!(c.conv_width(), 16);
    assert_eq!(c.intermediate, 32);
    assert_eq!(c.kinds[1], Kind::IndexedAttention);
    assert_eq!(c.ple_count, 1);
    assert_eq!(c.quant.default.format, quant::Format::Bf16);
}

fn changed(field: &str, value: Value, wanted: &str) {
    let mut doc: Value = serde_json::from_str(TINY).expect("the fixture");
    doc[field] = value;
    let bytes = serde_json::to_string(&doc).unwrap();
    let mut p = Problem::new();
    let err = config::parse(bytes.as_bytes(), &mut p).expect_err("the config refuses");
    assert!(matches!(err, ConfigError::Unsupported));
    assert_eq!(p.name(), wanted, "field {field}");
}

#[test]
fn every_unsupported_semantic_is_refused_by_name() {
    // upstream config_test.zig:29's test
    changed("new_rotary_method", json!("unknown"), "new_rotary_method");
    changed("model_type", json!("qwen4_exp"), "model_type");
    changed("intermediate_size", json!(0), "intermediate_size");
    changed("hidden_act", json!("gelu"), "hidden_act");
    changed("attention_bias", json!(true), "attention_bias");
    changed("attn_output_gate", json!(false), "attn_output_gate");
    changed("num_experts", json!(512), "num_experts");
    changed("num_key_value_heads", json!(3), "num_key_value_heads");
    changed("indexer_kv_heads", json!(2), "indexer_kv_heads");
    changed("indexer_budget", json!(7), "indexer_budget");
    changed("hc_count", json!(1), "hc_count");
    changed("eos_token_id", json!(32), "eos_token_id");
    changed("linear_conv_kernel_dim", json!(1), "linear_conv_kernel_dim");
    changed("rms_norm_eps", json!(1e-100), "rms_norm_eps");
    changed("hidden_size", json!(i64::MAX), "dimensions");
}

#[test]
fn named_layer_roles_and_ple_placement_cannot_be_discarded() {
    // upstream config_test.zig:46's test
    changed(
        "layer_types",
        json!(["linear_attention", "sliding_attention"]),
        "layer_types",
    );
    changed("ple_layer_ids", json!([2]), "ple_layer_ids");
}

#[test]
fn conflicting_quant_aliases_refuse_and_matching_aliases_preserve_the_recipe() {
    // upstream config_test.zig:80's test
    let root: Value = serde_json::from_str(
        r#"{"quantization":{"bits":4,"model.layers.0.mlp.gate_proj":{"bits":4},"language_model.model.layers.0.mlp.gate_proj":{"bits":8}}}"#,
    )
    .unwrap();
    let mut p = Problem::new();
    let q = quant::parse(
        root.as_object().unwrap(),
        root.as_object().unwrap(),
        &mut p,
    )
    .expect("the block parses");
    assert_eq!(
        q.of("model.layers.0.mlp.gate_proj", &mut p),
        Err(tensorfold_qwen4::fields::UnsupportedQwen4)
    );
    assert_eq!(p.name(), "language_model.model.layers.0.mlp.gate_proj");
}

#[test]
fn wrapped_embedding_ties_are_inherited_and_conflicting_declarations_refuse() {
    // upstream config_test.zig:90's test
    let mut text: Value = serde_json::from_str(TINY).unwrap();
    text["model_type"] = json!("qwen4_text");
    text.as_object_mut().unwrap().remove("tie_word_embeddings");
    let root = json!({
        "model_type": "qwen4",
        "text_config": text,
        "tie_word_embeddings": true
    });
    let c = parse(&serde_json::to_string(&root).unwrap()).expect("the tied config admits");
    assert!(c.tie_embeddings);
    text["tie_word_embeddings"] = json!(false);
    let root = json!({
        "model_type": "qwen4",
        "text_config": text,
        "tie_word_embeddings": true
    });
    let mut p = Problem::new();
    let err = config::parse(serde_json::to_string(&root).unwrap().as_bytes(), &mut p)
        .expect_err("the conflict refuses");
    assert!(matches!(err, ConfigError::Unsupported));
    assert_eq!(p.name(), "tie_word_embeddings");
}

#[test]
fn unknown_rotary_semantics_and_nested_vision_refuse_by_name() {
    // upstream config_test.zig:111's test
    changed(
        "rope_parameters",
        json!({"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.5, "new_frequency_rule": true}),
        "new_frequency_rule",
    );
    let mut text: Value = serde_json::from_str(TINY).unwrap();
    text["model_type"] = json!("qwen4_text");
    text["vision_config"] = json!({"hidden_size": 32});
    let root = json!({"model_type": "qwen4", "text_config": text});
    let mut p = Problem::new();
    let err = config::parse(serde_json::to_string(&root).unwrap().as_bytes(), &mut p)
        .expect_err("the nested vision refuses");
    assert!(matches!(err, ConfigError::Unsupported));
    assert_eq!(p.name(), "vision_config");
}

#[test]
fn generation_stops_never_replace_the_text_models_lexical_eos() {
    // upstream config_test.zig:132's test
    let mut text: Value = serde_json::from_str(TINY).unwrap();
    text["model_type"] = json!("qwen4_text");
    let root = json!({
        "model_type": "qwen4",
        "eos_token_id": 9,
        "text_config": text
    });
    let c = parse(&serde_json::to_string(&root).unwrap()).expect("the wrapped config admits");
    assert_eq!(c.eos[0], 9);
    assert_eq!(c.ple_eos, 2);
    text.as_object_mut().unwrap().remove("eos_token_id");
    let root = json!({
        "model_type": "qwen4",
        "eos_token_id": 9,
        "text_config": text
    });
    let mut p = Problem::new();
    let err = config::parse(serde_json::to_string(&root).unwrap().as_bytes(), &mut p)
        .expect_err("the missing lexical eos refuses");
    assert!(matches!(err, ConfigError::Unsupported));
    assert_eq!(p.name(), "text_config.eos_token_id");
}

#[test]
fn the_released_schema_has_no_lexical_layers_and_keeps_vision_and_mtp_unread() {
    // upstream config_test.zig:153's test
    let c = parse(RELEASED).expect("the released config admits");
    assert_eq!(c.ple_count, 0);
    assert_eq!(c.ngram, 0);
    assert!(c.vision);
    assert_eq!(c.mtp_layers, 1);
    assert_eq!(c.rotary, 4);
    assert_eq!(c.eos[0], 2);
}

#[test]
fn malformed_sections_and_flat_vision_refuse_by_name() {
    // upstream config_test.zig:184's test
    let mut doc: Value = serde_json::from_str(RELEASED).unwrap();
    doc["text_config"]["rope_parameters"]["mrope_section"] = json!([1, 1]);
    let mut p = Problem::new();
    let err = config::parse(serde_json::to_string(&doc).unwrap().as_bytes(), &mut p)
        .expect_err("the two-width section refuses");
    assert!(matches!(err, ConfigError::Unsupported));
    assert_eq!(p.name(), "rope_parameters.mrope_section");
    let released: Value = serde_json::from_str(RELEASED).unwrap();
    let mut text: Value = released["text_config"].clone();
    text["vision_config"] = json!({});
    let mut p = Problem::new();
    let err = config::parse(serde_json::to_string(&text).unwrap().as_bytes(), &mut p)
        .expect_err("the flat vision refuses");
    assert!(matches!(err, ConfigError::Unsupported));
    assert_eq!(p.name(), "vision_config");
}

#[test]
fn packed_experts_select_the_routed_graph_and_refuse_different_router_semantics() {
    // upstream config_test.zig:193's test, its graph walk deferred with
    // graph.zig (the admission half kept)
    let mut object: Value = serde_json::from_str(TINY).unwrap();
    object["model_type"] = json!("qwen4_moe");
    object.as_object_mut().unwrap().remove("intermediate_size");
    for (key, value) in [
        ("num_experts", 256),
        ("num_experts_per_tok", 8),
        ("moe_intermediate_size", 512),
        ("shared_expert_intermediate_size", 512),
    ] {
        object[key] = json!(value);
    }
    let c = parse(&serde_json::to_string(&object).unwrap()).expect("the packed config admits");
    // the graph half (upstream's graph.layers/geometry): every packed
    // layer routes, and the geometry admits the layout
    let mut layout = [
        tensorfold_flashnext::forward_graph::Layer {
            kind: tensorfold_flashnext::forward_graph::Kind::LinearAttention,
            ple: false,
            feed_forward: tensorfold_flashnext::forward_graph::FeedForward::Dense,
        };
        2
    ];
    let ls = tensorfold_qwen4::graph::layers(&c, &mut layout).expect("the layout fits");
    for l in ls {
        assert_eq!(l.feed_forward, tensorfold_flashnext::forward_graph::FeedForward::Routed);
    }
    tensorfold_qwen4::graph::geometry(&c, ls).expect("the geometry admits the packed layout");
    assert_eq!(c.intermediate, 512);
    object["shared_expert_intermediate_size"] = json!(1024);
    let mut p = Problem::new();
    let err = config::parse(serde_json::to_string(&object).unwrap().as_bytes(), &mut p)
        .expect_err("the unequal shared width refuses");
    assert!(matches!(err, ConfigError::Unsupported));
    assert_eq!(p.name(), "shared_expert_intermediate_size");
    object["shared_expert_intermediate_size"] = json!(512);
    object["norm_topk_prob"] = json!(false);
    let mut p = Problem::new();
    let err = config::parse(serde_json::to_string(&object).unwrap().as_bytes(), &mut p)
        .expect_err("the un-normalized top-k refuses");
    assert!(matches!(err, ConfigError::Unsupported));
    assert_eq!(p.name(), "norm_topk_prob");
}

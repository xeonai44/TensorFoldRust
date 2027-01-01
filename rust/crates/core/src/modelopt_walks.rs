//! ModelOpt fixture-backed admission walks and per-module recipe refusals.
//!
//! Mirrors the unmirrored walks of `zig/src/core/modelopt.zig` (`:224`
//! GLM-5.3-Flash-NVFP4 config, `:259` FP4-Local recipes, `:293` single-format
//! NVFP4 no recipes, `:300` single-format FP8, `:310` single-format INT4
//! refusal, `:328` unreachable recipes refused by module, `:376` csf0_v1
//! pairings, `:406` NVFP4_NZ5 code maps, `:433` empty MIXED_PRECISION). The
//! fixtures are byte-identical copies of `zig/src/core/fixtures/*/config.json`.

use crate::modelopt::*;

const GLM53_FLASH_NVFP4: &str = include_str!("../fixtures/glm53_flash_nvfp4/config.json");
const GLM53_FLASH_FP4_LOCAL: &str = include_str!("../fixtures/glm53_flash_fp4_local/config.json");
const MODELOPT_FP8: &str = include_str!("../fixtures/modelopt_fp8/config.json");
const MODELOPT_INT4: &str = include_str!("../fixtures/modelopt_int4/config.json");

/// `admit_recipes()` must refuse a MIXED_PRECISION config of these `layers`
/// as unsupported, its reason naming `word` (modelopt.zig:320 expectRecipesRefused).
fn expect_recipes_refused(layers: &str, word: &str) {
    let json = format!(
        "{{\"quantization_config\": {{\"quant_method\": \"modelopt\", \"quant_algo\": \"MIXED_PRECISION\"{layers}}}}}"
    );
    let mut why = Why::default();
    assert_eq!(
        admit_recipes(&json, &mut why).err(),
        Some(Error::UnsupportedQuant),
        "{json}"
    );
    assert!(
        why.text().contains(word),
        "refusal \"{}\" does not name \"{word}\"",
        why.text()
    );
}

/// Mirrors modelopt.zig:224 "nvidia/GLM-5.3-Flash-NVFP4's config is admitted".
#[test]
fn glm53_flash_nvfp4_config_is_admitted() {
    let mut why = Why::default();
    admit(GLM53_FLASH_NVFP4, &mut why).expect("the released NVFP4 config is admitted");
}

/// Mirrors modelopt.zig:259 "nvidia/GLM-5.3-Flash-FP4-Local's recipes: a
/// module's, and its tensors' under it".
#[test]
fn glm53_flash_fp4_local_recipes_cover_modules_and_their_tensors() {
    let mut why = Why::default();
    let r = admit_recipes(GLM53_FLASH_FP4_LOCAL, &mut why).expect("FP4-Local recipes are admitted");
    let mut count = [0usize; 8];
    for recipe in r.modules.values() {
        let slot = match recipe {
            Recipe::Nvfp4 => 0,
            Recipe::Nvfp4Csf => 1,
            Recipe::Nvfp4Csf0 => 2,
            Recipe::Nvfp4Nz5 => 3,
            Recipe::W4a16Nvfp4 => 4,
            Recipe::Mxfp8 => 5,
            Recipe::Fp8PbWo => 6,
            Recipe::Fp8 => 7,
        };
        count[slot] += 1;
    }
    // the vision tower's MLPs too
    assert_eq!(count, [0, 42, 0, 0, 77, 205, 170, 0]);
    let at = "model.language_model.layers.";
    let cases: [(&str, Option<Recipe>); 9] = [
        // routed experts: one entry a layer
        ("3.mlp.experts.17.gate_proj.weight", Some(Recipe::Nvfp4Csf)),
        // MTP's
        (
            "45.mlp.experts.0.down_proj.weight_scale",
            Some(Recipe::W4a16Nvfp4),
        ),
        // KDA, weight_block_size [1, 32]
        ("0.self_attn.q_proj.weight", Some(Recipe::Mxfp8)),
        // MTP's, group_size 32
        ("45.self_attn.kv_b_proj.weight", Some(Recipe::Mxfp8)),
        // MLA
        ("3.self_attn.q_a_proj.weight_scale", Some(Recipe::Fp8PbWo)),
        (
            "43.mlp.shared_experts.down_proj.weight",
            Some(Recipe::Fp8PbWo),
        ),
        // bf16
        ("3.self_attn.kv_b_proj.weight", None),
        ("0.self_attn.f_a_proj.weight", None),
        // the router
        ("3.mlp.gate.weight", None),
    ];
    for (suffix, want) in cases {
        let name = format!("{at}{suffix}");
        assert_eq!(r.of(&name), want, "{name}");
    }
    assert_eq!(r.of("lm_head.weight"), Some(Recipe::Mxfp8));
}

/// Mirrors modelopt.zig:293 "a single-format NVFP4 config declares no recipes".
#[test]
fn single_format_nvfp4_declares_no_recipes() {
    let mut why = Why::default();
    let r = admit_recipes(GLM53_FLASH_NVFP4, &mut why).expect("single-format NVFP4 admitted");
    assert!(r.modules.is_empty());
    assert!(!r.mixed);
}

/// Mirrors modelopt.zig:300 "a single-format ModelOpt FP8 config is admitted:
/// plain FP8 is read as stored, no recipes".
#[test]
fn single_format_modelopt_fp8_is_admitted_without_recipes() {
    let mut why = Why::default();
    // both entry points read the one fixture, so neither drifts on what a single format is
    admit(MODELOPT_FP8, &mut why).expect("FP8 admitted by admit");
    let r = admit_recipes(MODELOPT_FP8, &mut why).expect("FP8 admitted by admit_recipes");
    assert!(!r.mixed);
    assert!(r.modules.is_empty());
}

/// Mirrors modelopt.zig:310 "a single-format config of an algorithm this
/// engine does not read is still refused by name".
#[test]
fn single_format_unread_algorithm_is_refused_by_name() {
    let mut why = Why::default();
    assert_eq!(
        admit_recipes(MODELOPT_INT4, &mut why).err(),
        Some(Error::UnsupportedQuant)
    );
    assert!(
        why.text().contains("INT4_AWQ"),
        "refusal does not name INT4_AWQ: {}",
        why.text()
    );
}

/// Mirrors modelopt.zig:328 "recipes this engine does not read are refused by module".
#[test]
fn recipes_this_engine_does_not_read_are_refused_by_module() {
    expect_recipes_refused("", "without quantized_layers");
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.q\": {\"quant_algo\": \"INT4_AWQ\", \"group_size\": 128}}",
        "m.q: INT4_AWQ",
    );
    // the slab encoding (csf) is not read
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.experts\": {\"quant_algo\": \"NVFP4\", \"group_size\": 16, \"weight_scale_encoding\": \"csf\"}}",
        "m.experts: NVFP4",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.e\": {\"quant_algo\": \"W4A16_NVFP4\", \"group_size\": 16, \"weight_scale_encoding\": \"csf_32x2_v1\"}}",
        "m.e: W4A16_NVFP4",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.o\": {\"quant_algo\": \"MXFP8\", \"group_size\": 16}}",
        "m.o: MXFP8",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.o\": {\"quant_algo\": \"MXFP8\", \"group_size\": 32, \"weight_block_size\": [1, 64]}}",
        "m.o: MXFP8",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.s\": {\"quant_algo\": \"FP8_PB_WO\", \"weight_block_size\": [64, 64]}}",
        "m.s: FP8_PB_WO",
    );
    expect_recipes_refused(", \"quantized_layers\": {\"m.s\": 7}", "m.s: no recipe");
    // per-tensor FP8 has one scale: a group or block size is not it
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.f\": {\"quant_algo\": \"FP8\", \"group_size\": 128}}",
        "m.f: FP8",
    );
    let mut why = Why::default();
    // a single-format FP8 config is read as stored, like single-format NVFP4: no module declares a recipe
    let fp8 = admit_recipes(
        r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"}}"#,
        &mut why,
    )
    .expect("single-format FP8 admitted");
    assert!(!fp8.mixed && fp8.modules.is_empty());
    let r = admit_recipes(
        r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {"m.experts": {"quant_algo": "NVFP4", "group_size": 16}}}}"#,
        &mut why,
    )
    .expect("router experts recipe admitted");
    assert_eq!(r.of("m.experts.0.gate_proj.weight"), Some(Recipe::Nvfp4));
    let mixed = admit_recipes(
        r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {"m.out_proj": {"quant_algo": "FP8"}, "m.mlp.up_proj": {"quant_algo": "NVFP4", "group_size": 16}}}}"#,
        &mut why,
    )
    .expect("mixed FP8/NVFP4 recipes admitted");
    assert_eq!(mixed.of("m.out_proj.weight_scale"), Some(Recipe::Fp8));
    assert_eq!(mixed.of("m.mlp.up_proj"), Some(Recipe::Nvfp4));
}

/// Mirrors modelopt.zig:376 "csf0_v1 is NVFP4 at group 32 alone; a group of
/// 32 without it, or any other pairing, is refused by module".
#[test]
fn csf0_v1_is_nvfp4_at_group_32_alone() {
    let mut why = Why::default();
    let r = admit_recipes(
        r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {"m.3.experts": {"quant_algo": "NVFP4", "group_size": 32, "weight_scale_encoding": "csf0_v1"}, "m.45.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16}}}}"#,
        &mut why,
    )
    .expect("csf0_v1 and W4A16 recipes admitted");
    assert_eq!(
        r.of("m.3.experts.0.gate_proj.weight"),
        Some(Recipe::Nvfp4Csf0)
    );
    assert_eq!(
        r.of("m.45.experts.0.gate_proj.weight"),
        Some(Recipe::W4a16Nvfp4)
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.e\": {\"quant_algo\": \"NVFP4\", \"group_size\": 32}}",
        "m.e: NVFP4",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.e\": {\"quant_algo\": \"NVFP4\", \"group_size\": 16, \"weight_scale_encoding\": \"csf0_v1\"}}",
        "m.e: NVFP4",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.e\": {\"quant_algo\": \"NVFP4\", \"group_size\": 64, \"weight_scale_encoding\": \"csf0_v1\"}}",
        "m.e: NVFP4",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.e\": {\"quant_algo\": \"NVFP4\", \"weight_scale_encoding\": \"csf0_v1\"}}",
        "m.e: NVFP4",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.e\": {\"quant_algo\": \"W4A16_NVFP4\", \"group_size\": 32, \"weight_scale_encoding\": \"csf0_v1\"}}",
        "m.e: W4A16_NVFP4",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.e\": {\"quant_algo\": \"NVFP4\", \"group_size\": 32, \"weight_block_size\": [1, 32], \"weight_scale_encoding\": \"csf0_v1\"}}",
        "m.e: NVFP4",
    );
}

/// Mirrors modelopt.zig:406 "NVFP4_NZ5 is csf0_v1's layout read with 0b1000
/// as +5; a code map on any other recipe is refused by module".
#[test]
fn nvfp4_nz5_code_maps_and_refusals() {
    let mut why = Why::default();
    let r = admit_recipes(
        r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {"m.3.experts": {"quant_algo": "NVFP4_NZ5", "group_size": 32, "weight_scale_encoding": "csf0_v1", "code_map": "e2m1_nz5"}, "m.4.experts": {"quant_algo": "NVFP4_NZ5", "group_size": 32, "weight_scale_encoding": "csf0_v1"}}}}"#,
        &mut why,
    )
    .expect("NVFP4_NZ5 recipes admitted");
    assert_eq!(
        r.of("m.3.experts.0.gate_proj.weight"),
        Some(Recipe::Nvfp4Nz5)
    );
    assert_eq!(
        r.of("m.4.experts.7.down_proj.weight"),
        Some(Recipe::Nvfp4Nz5)
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.e\": {\"quant_algo\": \"NVFP4\", \"group_size\": 32, \"weight_scale_encoding\": \"csf0_v1\", \"code_map\": \"e2m1_nz5\"}}",
        "m.e: NVFP4",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.e\": {\"quant_algo\": \"NVFP4\", \"group_size\": 16, \"code_map\": \"e2m1\"}}",
        "m.e: NVFP4",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.e\": {\"quant_algo\": \"NVFP4_NZ5\", \"group_size\": 32, \"weight_scale_encoding\": \"csf0_v1\", \"code_map\": \"e2m1\"}}",
        "m.e: NVFP4_NZ5",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.e\": {\"quant_algo\": \"NVFP4_NZ5\", \"group_size\": 32}}",
        "m.e: NVFP4_NZ5",
    );
    expect_recipes_refused(
        ", \"quantized_layers\": {\"m.e\": {\"quant_algo\": \"NVFP4_NZ5\", \"group_size\": 16, \"weight_scale_encoding\": \"csf0_v1\"}}",
        "m.e: NVFP4_NZ5",
    );
}

/// Mirrors modelopt.zig:433 "empty MIXED_PRECISION recipes retain their
/// identity beside single-format NVFP4".
#[test]
fn empty_mixed_precision_retains_its_identity() {
    let mut why = Why::default();
    let mixed = admit_recipes(
        r#"{"quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{}}}"#,
        &mut why,
    )
    .expect("empty MIXED_PRECISION admitted");
    assert!(mixed.mixed);
    assert!(mixed.modules.is_empty());
    let nv = admit_recipes(GLM53_FLASH_NVFP4, &mut why).expect("single-format NVFP4 admitted");
    assert!(!nv.mixed);
}

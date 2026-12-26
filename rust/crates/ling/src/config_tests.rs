//! Ling-3.1-flash's own config.json (`fixtures/config.json`) parsed, and each
//! refusal on a one-edit copy.
//!
//! Port of `zig/src/families/ling/config_test.zig` (326 lines).

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::config::{self, Config, Error, Kind, Quant, RopeStyle, Why};
use crate::synth;

const REAL: &str = synth::REAL_CONFIG;

fn load() -> Config {
    let mut why = Why::default();
    config::parse(REAL.as_bytes(), &mut why).unwrap()
}

fn edit(from: &str, to: &str) -> String {
    assert_eq!(1, REAL.matches(from).count(), "anchor {from}");
    REAL.replace(from, to)
}

fn refused(from: &str, to: &str, want: Error, says: &str) {
    let json = edit(from, to);
    let mut why = Why::default();
    assert_eq!(Err(want), config::parse(json.as_bytes(), &mut why).map(|_| ()), "{from} -> {to}");
    assert!(
        why.text().contains(says),
        "why {:?} lacks {says:?}",
        why.text()
    );
}

/// Mirrors `config_test.zig:27  test "the checkpoint's config.json parses to Ling-3.1-flash's shape"`.
#[test]
fn the_checkpoints_config_json_parses_to_ling31_flashs_shape() {
    let c = load();
    assert_eq!(4096, c.hidden);
    assert_eq!(72, c.layers);
    assert_eq!(157184, c.vocab);
    assert_eq!(1e-6f32, c.eps);
    assert_eq!(6_000_000f64, c.rope_theta);
    assert_eq!(64, c.rope_dim);
    assert_eq!(RopeStyle::Gptj, c.rope_style);
    assert_eq!(8, c.group);
    assert_eq!(4, c.dense_layers);
    assert_eq!(10240, c.dense_inter);
    assert_eq!(64, c.kda_heads);
    assert_eq!(128, c.kda_dim);
    assert_eq!(4, c.conv);
    assert_eq!(-5.0f32, c.lower_bound);
    assert_eq!(64, c.mla_heads);
    assert_eq!(1536, c.q_lora);
    assert_eq!(512, c.kv_lora);
    assert_eq!(128, c.nope);
    assert_eq!(128, c.v_dim);
    assert_eq!(192, c.qk_dim());
    assert_eq!((1.0 / 192.0f64.sqrt()) as f32, c.sm_scale());
    assert!(c.head_gate);
    assert_eq!(512, c.experts);
    assert_eq!(8, c.topk);
    assert_eq!(8, c.n_group);
    assert_eq!(4, c.topk_group);
    assert_eq!(2.5f32, c.routed_scale);
    assert!(c.norm_topk && c.expert_bias);
    assert_eq!(1280, c.moe_inter);
    assert_eq!(1280, c.shared_inter);
    assert_eq!(1, c.mtp);
    assert!(!c.tie);
    assert_eq!(1, c.eos_n);
    assert_eq!(156895, c.eos[0]);
    assert!(c.bos.is_none());
    assert_eq!(Quant::Fp8Block128, c.quant);
    assert_eq!(14, c.plain_n);
}

/// Mirrors `config_test.zig:68  test "the schedule: MLA exactly on 7, 15, ..., 71 (9 layers), KDA on the other 63, dense 0-3, the MTP layer MLA + MoE"`.
#[test]
fn the_schedule_mla_on_7_15_71_kda_63_dense_0_3_mtp_mla_moe() {
    let c = load();
    let mla: Vec<u32> = (0..c.layers)
        .filter(|&i| c.kind(i) == Kind::Mla)
        .collect();
    assert_eq!(9, mla.len());
    assert_eq!(
        vec![7, 15, 23, 31, 39, 47, 55, 63, 71],
        mla
    );
    assert_eq!(9, c.count_kind(Kind::Mla));
    assert_eq!(63, c.count_kind(Kind::Kda));
    for i in 0..c.layers {
        assert_eq!(i >= 4, c.is_moe(i));
    }
    assert_eq!(Kind::Mla, c.kind(72));
    assert!(c.is_moe(72));
}

/// Mirrors `config_test.zig:85  test "a tail past the last full group is MLA, as the modeling's schedule says"`.
#[test]
fn a_tail_past_the_last_full_group_is_mla() {
    let mut c = load();
    c.layers = 10;
    c.group = 4;
    for (i, want) in [
        Kind::Kda,
        Kind::Kda,
        Kind::Kda,
        Kind::Mla,
        Kind::Kda,
        Kind::Kda,
        Kind::Kda,
        Kind::Mla,
        Kind::Mla,
        Kind::Mla,
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(want, c.kind(i as u32));
    }
}

/// Mirrors `config_test.zig:92  test "SwiGLU limits from the file: 10 on routed experts of layers 65-71 and shared ones of 64-71, else 0"`.
#[test]
fn swiglu_limits_from_the_file() {
    let c = load();
    for i in 0..c.layers as usize {
        assert_eq!(if i >= 65 { 10.0 } else { 0.0 }, c.expert_limit[i]);
        assert_eq!(if i >= 64 { 10.0 } else { 0.0 }, c.shared_limit[i]);
    }
}

/// Mirrors `config_test.zig:100  test "modules_to_not_convert matches whole dotted tails: mlp.gate is the router, not gate_proj"`.
#[test]
fn modules_to_not_convert_matches_whole_dotted_tails() {
    let c = load();
    assert!(c.unconverted("model.layers.4.mlp.gate"));
    assert!(!c.unconverted("model.layers.4.mlp.gate_proj"));
    assert!(!c.unconverted("model.layers.4.mlp.shared_experts.gate_proj"));
    assert!(c.unconverted("model.layers.0.attention.b_proj"));
    assert!(!c.unconverted("model.layers.7.attention.q_b_proj"));
    assert!(c.unconverted("model.layers.7.attention.g_proj"));
    assert!(!c.unconverted("model.layers.72.attention.g_proj"));
    assert!(c.unconverted("model.layers.72.eh_proj"));
    assert!(c.unconverted("lm_head") && !c.scaled("lm_head"));
    assert!(c.scaled("model.layers.0.attention.q_proj"));
}

/// Mirrors `config_test.zig:114  test "refusals: one edit each, with the reason"`.
#[test]
fn refusals_one_edit_each_with_the_reason() {
    refused(
        "\"BailingMoeV3ForCausalLM\"",
        "\"BailingMoeV2ForCausalLM\"",
        Error::NotLing,
        "not a Ling-3.1",
    );
    refused(
        "\"score_function\": \"sigmoid\"",
        "\"score_function\": \"softmax\"",
        Error::ScoreFunction,
        "score_function",
    );
    refused(
        "\"scoring_func\": \"sigmoid\"",
        "\"scoring_func\": \"softmax\"",
        Error::ScoreFunction,
        "scoring_func",
    );
    refused(
        "\"no_kda_lora\": true",
        "\"no_kda_lora\": false",
        Error::KdaLora,
        "no_kda_lora",
    );
    refused(
        "\"use_kda_lora\": false",
        "\"use_kda_lora\": true",
        Error::KdaLora,
        "no_kda_lora",
    );
    refused(
        "\"kda_safe_gate\": true",
        "\"kda_safe_gate\": false",
        Error::KdaGate,
        "kda_safe_gate",
    );
    refused(
        "\"head_wise\"",
        "\"element_wise\"",
        Error::GateGranularity,
        "element_wise",
    );
    refused(
        "\"rope_scaling\": null",
        "\"rope_scaling\": {\"type\": \"yarn\", \"factor\": 4}",
        Error::RopeScaling,
        "rope_scaling",
    );
    refused(
        "\"n_group\": 8",
        "\"n_group\": 7",
        Error::Routing,
        "groups",
    );
    refused(
        "\"topk_group\": 4",
        "\"topk_group\": 9",
        Error::Routing,
        "groups",
    );
    refused(
        "\"num_experts\": 512",
        "\"num_experts\": 1024",
        Error::Routing,
        "glue.select",
    );
    refused(
        "\"norm_topk_prob\": true",
        "\"norm_topk_prob\": false",
        Error::Routing,
        "norm_topk_prob",
    );
    refused(
        "\"expert_swiglu_limit_list\": [\n    0,\n",
        "\"expert_swiglu_limit_list\": [\n",
        Error::LimitList,
        "71 entries for 72",
    );
    refused(
        "\"share_expert_swiglu_limit_list\": [\n    0,\n",
        "\"share_expert_swiglu_limit_list\": [\n    0,\n    0,\n",
        Error::LimitList,
        "73 entries",
    );
    refused(
        "\"share_expert_swiglu_limit_list\": [\n    0,\n",
        "\"share_expert_swiglu_limit_list\": [\n    -1,\n",
        Error::LimitList,
        "[0]",
    );
    refused(
        "\"expert_swiglu_limit_list\": [\n    0,\n",
        "\"expert_swiglu_limit_list\": [\n    7,\n",
        Error::LimitList,
        "layer 0 is dense",
    );
    refused(
        "\"quant_method\": \"fp8\"",
        "\"quant_method\": \"gptq\"",
        Error::Quant,
        "gptq",
    );
    refused(
        "\"num_nextn_predict_layers\": 1",
        "\"num_nextn_predict_layers\": 2",
        Error::Mtp,
        "MTP",
    );
    refused(
        "\"mtp_use_kda\": false",
        "\"mtp_use_kda\": true",
        Error::Mtp,
        "MTP",
    );
    refused(
        "\"hidden_act\": \"silu\"",
        "\"hidden_act\": \"gelu\"",
        Error::Activation,
        "hidden_act",
    );
    refused(
        "\"use_qkv_bias\": false",
        "\"use_qkv_bias\": true",
        Error::Bias,
        "bias",
    );
    refused(
        "\"eos_token_id\": 156895",
        "\"eos_token_id\": 157184",
        Error::BadConfig,
        "eos_token_id",
    );
    refused(
        "\"num_hidden_layers\": 72",
        "\"num_hidden_layers\": 73",
        Error::LimitList,
        "72 entries for 73",
    );
    refused(
        "\"hidden_size\": 4096",
        "\"hidden_sz\": 4096",
        Error::BadConfig,
        "hidden_size",
    );
}

/// Mirrors `config_test.zig:141  test "optional keys: no quantization reads bf16, a null q_lora_rank one q_proj"`.
#[test]
fn optional_keys_no_quantization_reads_bf16_a_null_q_lora_rank_one_q_proj() {
    let mut root: Value = serde_json::from_str(REAL).unwrap();
    root.as_object_mut()
        .unwrap()
        .insert("q_lora_rank".into(), Value::Null);
    root.as_object_mut().unwrap().remove("quantization_config");
    let mut why = Why::default();
    let c = config::parse(root.to_string().as_bytes(), &mut why).unwrap();
    assert_eq!(Quant::Bf16, c.quant);
    assert_eq!(0, c.q_lora);
    assert_eq!(RopeStyle::Gptj, c.rope_style);
    assert!(!c.scaled("model.layers.0.attention.q_proj"));
}

fn plain_json() -> String {
    let mut root: Value = serde_json::from_str(REAL).unwrap();
    root.as_object_mut().unwrap().remove("quantization_config");
    root.to_string()
}

/// Mirrors `config_test.zig:163  test "ModelOpt NVFP4 from quantization_config: ignore globs and names pick the bf16 modules, the rest is nvfp4"`.
#[test]
fn modelopt_nvfp4_from_quantization_config_ignore_globs_and_names() {
    let json = edit(
        "\"quant_method\": \"fp8\",",
        "\"quant_method\": \"modelopt\", \"quant_algo\": \"NVFP4\", \"ignore\": [\"*.attention.b_proj\", \"model.layers.7.mlp*\"],",
    );
    let mut why = Why::default();
    let c = config::parse(json.as_bytes(), &mut why).unwrap();
    assert_eq!(Quant::Nvfp4, c.quant);
    assert_eq!(Quant::Nvfp4, c.format("model.layers.0.attention.q_proj"));
    assert_eq!(Quant::Bf16, c.format("model.layers.30.attention.b_proj"));
    assert_eq!(
        Quant::Bf16,
        c.format("model.layers.7.mlp.experts.3.up_proj")
    );
    assert_eq!(
        Quant::Nvfp4,
        c.format("model.layers.17.mlp.experts.3.up_proj")
    );
    assert_eq!(Quant::Bf16, c.format("lm_head"));
}

/// Mirrors `config_test.zig:176  test "hf_quant_config.json's NVFP4 block when config.json has none; groups other than 16 and other algorithms refused"`.
#[test]
fn hf_quant_configs_nvfp4_block_when_config_has_none() {
    let json = plain_json();
    let mut why = Why::default();
    let hf = r#"{"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4", "group_size": 16, "exclude_modules": ["lm_head", "model.layers.*.mlp.gate"]}}"#;
    let c = config::parse_with(json.as_bytes(), Some(hf.as_bytes()), &mut why).unwrap();
    assert_eq!(Quant::Nvfp4, c.quant);
    assert_eq!(Quant::Bf16, c.format("model.layers.40.mlp.gate"));
    assert_eq!(Quant::Nvfp4, c.format("model.layers.40.mlp.gate_proj"));
    let g32 = r#"{"quantization": {"quant_algo": "NVFP4", "group_size": 32}}"#;
    assert_eq!(
        Err(Error::Quant),
        config::parse_with(json.as_bytes(), Some(g32.as_bytes()), &mut why).map(|_| ())
    );
    assert!(why.text().contains("groups of 16"));
    let fp8 = r#"{"quantization": {"quant_algo": "FP8"}}"#;
    assert_eq!(
        Err(Error::Quant),
        config::parse_with(json.as_bytes(), Some(fp8.as_bytes()), &mut why).map(|_| ())
    );
    assert!(why.text().contains("ModelOpt FP8"));
    assert_eq!(
        Quant::Bf16,
        config::parse_with(json.as_bytes(), None, &mut why).unwrap().quant
    );
}

/// Mirrors `config_test.zig:194  test "EXL3 is refused naming #832; a glob matches whole names only"`.
#[test]
fn exl3_is_refused_naming_832_a_glob_matches_whole_names_only() {
    refused(
        "\"quant_method\": \"fp8\"",
        "\"quant_method\": \"exl3\"",
        Error::Exl3,
        "#832",
    );
    assert!(config::glob("*.mlp.gate", "model.layers.4.mlp.gate"));
    assert!(!config::glob("*.mlp.gate", "model.layers.4.mlp.gate_proj"));
    assert!(config::glob(
        "model.layers.*.attention*",
        "model.layers.12.attention.q_proj"
    ));
    assert!(!config::glob("model.layers.1*", "model.layers.0.mlp"));
    assert!(config::glob("a*b*c", "a.b.x.c") && !config::glob("a*b*c", "a.c"));
}

/// The tiny config (synth, FP8) with `key` set to `value` and `also`'s pair, parsed.
fn tiny(
    key: &str,
    value: &str,
    also: Option<(&str, &str)>,
    why: &mut Why,
) -> Result<Config, Error> {
    let base = synth::config_json(Quant::Fp8Block128, 4).unwrap();
    let mut root: Value = serde_json::from_str(&base).unwrap();
    let o = root.as_object_mut().unwrap();
    o.insert(key.into(), serde_json::from_str(value).unwrap());
    if let Some((k, v)) = also {
        o.insert(k.into(), serde_json::from_str(v).unwrap());
    }
    config::parse(root.to_string().as_bytes(), why)
}

struct Case {
    key: &'static str,
    value: &'static str,
    err: Error,
    says: &'static str,
    also: Option<(&'static str, &'static str)>,
}

impl Case {
    const fn new(key: &'static str, value: &'static str, err: Error, says: &'static str) -> Case {
        Case {
            key,
            value,
            err,
            says,
            also: None,
        }
    }

    const fn with(
        key: &'static str,
        value: &'static str,
        err: Error,
        says: &'static str,
        also: (&'static str, &'static str),
    ) -> Case {
        Case {
            key,
            value,
            err,
            says,
            also: Some(also),
        }
    }
}

/// Mirrors `config_test.zig:218  test "geometry the kernels do not take is refused at load, one value at a time on the tiny config, with the reason"`.
#[test]
fn geometry_the_kernels_do_not_take_is_refused_at_load() {
    use Error::{KdaGeometry, MlaGeometry, TiedHead, Width};
    let cases = [
        Case::new("head_dim", "64", KdaGeometry, "head_dim 64"),
        Case::new("head_dim", "256", KdaGeometry, "128-wide heads"),
        Case::new(
            "short_conv_kernel_size",
            "3",
            KdaGeometry,
            "short_conv_kernel_size 3",
        ),
        Case::new(
            "short_conv_kernel_size",
            "5",
            KdaGeometry,
            "4 taps",
        ),
        Case::new(
            "num_attention_heads",
            "0",
            KdaGeometry,
            "0 attention heads",
        ),
        Case::with(
            "num_attention_heads",
            "0",
            KdaGeometry,
            "0 attention heads, 0",
            ("num_key_value_heads", "0"),
        ),
        Case::new(
            "num_key_value_heads",
            "2",
            KdaGeometry,
            "2 key/value heads",
        ),
        Case::new("kv_lora_rank", "256", MlaGeometry, "kv_lora_rank 256"),
        Case::new("kv_lora_rank", "1024", MlaGeometry, "take 512"),
        Case::new(
            "qk_nope_head_dim",
            "64",
            MlaGeometry,
            "qk_nope_head_dim 64",
        ),
        Case::new(
            "qk_nope_head_dim",
            "192",
            MlaGeometry,
            "qk_nope_head_dim 192",
        ),
        Case::new("v_head_dim", "256", MlaGeometry, "v_head_dim 256"),
        Case::new("v_head_dim", "64", MlaGeometry, "v_head_dim 64"),
        Case::new(
            "qk_rope_head_dim",
            "32",
            MlaGeometry,
            "qk_rope_head_dim 32",
        ),
        Case::new(
            "qk_rope_head_dim",
            "128",
            MlaGeometry,
            "qk_rope_head_dim 128",
        ),
        Case::new("rope_interleave", "false", MlaGeometry, "GPT-J"),
        Case::new("q_lora_rank", "768", MlaGeometry, "q_lora_rank 768"),
        Case::new("q_lora_rank", "1024", MlaGeometry, "q_lora_rank 1024"),
        Case::new("hidden_size", "1024", Width, "hidden_size 1024"),
        Case::new("hidden_size", "640", Width, "hidden_size 640"),
        Case::new("intermediate_size", "200", Width, "intermediate_size 200"),
        Case::new("intermediate_size", "0", Width, "intermediate_size 0"),
        Case::new(
            "moe_intermediate_size",
            "96",
            Width,
            "moe_intermediate_size 96",
        ),
        Case::new(
            "moe_intermediate_size",
            "192",
            Width,
            "moe_intermediate_size 192",
        ),
        Case::new(
            "moe_shared_expert_intermediate_size",
            "64",
            Width,
            "shared expert's width 64",
        ),
        Case::new("tie_word_embeddings", "true", TiedHead, "lm_head"),
    ];
    for x in cases {
        let mut why = Why::default();
        match tiny(x.key, x.value, x.also, &mut why) {
            Ok(_) => panic!("{} {}: accepted", x.key, x.value),
            Err(e) => {
                assert_eq!(x.err, e, "{} {}: {:?}", x.key, x.value, why.text());
                assert!(
                    why.text().contains(x.says),
                    "{} {}: {:?} lacks {}",
                    x.key,
                    x.value,
                    why.text(),
                    x.says
                );
            }
        }
    }
}

/// Mirrors `config_test.zig:260  test "the shapes the kernels take are accepted: the tiny config as written and with these values, the real one"`.
#[test]
fn the_shapes_the_kernels_take_are_accepted() {
    let mut why = Why::default();
    let ok = [
        ("head_dim", "128"),
        ("short_conv_kernel_size", "4"),
        ("num_key_value_heads", "4"),
        ("q_lora_rank", "1536"),
        ("q_lora_rank", "null"),
        ("hidden_size", "4096"),
        ("hidden_size", "1536"),
        ("moe_intermediate_size", "1280"),
        ("intermediate_size", "10240"),
        ("rope_interleave", "true"),
    ];
    for (k, v) in ok {
        tiny(k, v, None, &mut why)
            .unwrap_or_else(|e| panic!("{k} {v}: {e:?}, {:?}", why.text()));
    }
    let c = load();
    assert!(c.kda_dim == 128 && c.conv == 4 && c.kv_lora == 512);
}

/// Mirrors `config_test.zig:276  test "routing groups: groups of one and a single pick refused (HF's rule differs there); one group, all groups kept, groups of two accepted"`.
#[test]
fn routing_groups_groups_of_one_and_a_single_pick_refused() {
    let refusals = [
        Case::with(
            "n_group",
            "16",
            Error::Routing,
            "16 groups of 1 experts",
            ("topk_group", "4"),
        ),
        Case::with(
            "n_group",
            "16",
            Error::Routing,
            "best two",
            ("topk_group", "16"),
        ),
        Case::new(
            "num_experts_per_tok",
            "1",
            Error::Routing,
            "num_experts_per_tok 1",
        ),
        Case::new(
            "n_group",
            "1",
            Error::Routing,
            "past glue.select's bounds",
        ),
    ];
    for x in refusals {
        let mut why = Why::default();
        match tiny(x.key, x.value, x.also, &mut why) {
            Ok(_) => panic!("{} {}: accepted", x.key, x.value),
            Err(e) => {
                assert_eq!(x.err, e, "{} {}: {:?}", x.key, x.value, why.text());
                assert!(
                    why.text().contains(x.says),
                    "{} {}: {:?} lacks {}",
                    x.key,
                    x.value,
                    why.text(),
                    x.says
                );
            }
        }
    }
    let ok = [
        ("n_group", "1", "topk_group", "1"),
        ("n_group", "4", "topk_group", "4"),
        ("n_group", "8", "topk_group", "2"),
        ("n_group", "8", "topk_group", "8"),
    ];
    for (k, v, k2, v2) in ok {
        let mut why = Why::default();
        let c = tiny(k, v, Some((k2, v2)), &mut why)
            .unwrap_or_else(|e| panic!("{k} {v}, {k2} {v2}: {e:?}, {:?}", why.text()));
        assert!(c.experts / c.n_group >= 2 && c.topk_group <= c.n_group);
    }
}

/// Mirrors `config_test.zig:310  test "fixtures/config.json is inclusionAI/Ling-3.1-flash's at a6943f4b, byte for byte (oracle/ling_hf.py pins the same)"`.
#[test]
fn fixtures_config_json_is_ling31_flash_at_a6943f4b_byte_for_byte() {
    let digest = Sha256::digest(REAL.as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        "6f3773e52a12509e772e698aacacaa156d2402ebb8250812a1da52a03d92f084",
        hex
    );
}

/// Mirrors `config_test.zig:316  test "Ling admission refuses invalid norm arithmetic before loading weights"`.
#[test]
fn ling_admission_refuses_invalid_norm_arithmetic() {
    refused(
        "\"rms_norm_eps\": 1e-06",
        "\"rms_norm_eps\": -1e-06",
        Error::NumericRange,
        "rms_norm_eps",
    );
    refused(
        "\"rms_norm_eps\": 1e-06",
        "\"rms_norm_eps\": 1e300",
        Error::NumericRange,
        "rms_norm_eps",
    );
    refused(
        "\"rope_theta\": 6000000",
        "\"rope_theta\": 0",
        Error::NumericRange,
        "rope_theta",
    );
    refused(
        "\"routed_scaling_factor\": 2.5",
        "\"routed_scaling_factor\": 1e300",
        Error::NumericRange,
        "routed_scaling_factor",
    );
}

/// Mirrors `config_test.zig:323  test "Ling admission refuses overflowing layer and shared expert sizes"`.
#[test]
fn ling_admission_refuses_overflowing_layer_and_shared_expert_sizes() {
    refused(
        "\"num_hidden_layers\": 72",
        "\"num_hidden_layers\": 4294967295",
        Error::TooManyLayers,
        "layers",
    );
    refused(
        "\"num_shared_experts\": 1",
        "\"num_shared_experts\": 4294967295",
        Error::Width,
        "shared expert",
    );
}


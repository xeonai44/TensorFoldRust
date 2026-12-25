//! LFM2 host tests mirroring `zig/src/families/lfm2/config.zig` and `weights.zig` tests.

use serde_json::Value;
use tensorfold_lfm2::config::{Config, D1_CONFIG, Kind, Vision};
use tensorfold_lfm2::weights::{self, Entry, Header, Plan};
use tensorfold_safetensors::dtype::DType;

const OWN_MODEL_HELP: &str = "To run a model or checkpoint TensorFold has no recipe for, write one with the recipe book (https://github.com/ashhart/TensorFold/blob/main/docs/recipes/README.md: adding a family on a Mac, adding a CUDA family on NVIDIA GPUs), and read the runbook first (https://github.com/ashhart/TensorFold/blob/main/RUNBOOK.md).";

fn changed(changes: &[(&str, &str)]) -> String {
    let doc: Value = serde_json::from_str(D1_CONFIG).unwrap();
    let mut text = serde_json::to_string(&doc).unwrap();
    for (from, to) in changes {
        assert!(text.contains(from), "missing {from}");
        text = text.replace(from, to);
    }
    text
}

#[test]
fn the_d1_checkpoints_config_reads_as_its_text_and_vision_geometry() {
    let mut problem = String::new();
    let c = Config::parse(D1_CONFIG, &mut problem).unwrap().unwrap();
    assert_eq!(c.layers.len(), 30);
    let attention: Vec<usize> = c
        .layers
        .iter()
        .enumerate()
        .filter(|(_, k)| **k == Kind::Attention)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(attention, vec![2, 5, 9, 13, 17, 21, 24, 27]);
    assert_eq!(
        [c.hidden, c.ffn, c.heads, c.kv_heads, c.dim, c.taps, c.vocab],
        [2048, 10752, 32, 8, 64, 3, 128000]
    );
    assert_eq!([c.eps, c.theta], [1e-5, 1e6]);
    assert_eq!([c.bos, c.eos, c.image_token.unwrap()], [124894, 124900, 124907]);
    assert_eq!(
        c.vision.unwrap(),
        Vision {
            hidden: 1152,
            ffn: 4304,
            layers: 27,
            heads: 16,
            channels: 3,
            patch: 16,
            num_patches: 256,
            eps: 1e-6,
            downsample: 2,
            projector_hidden: 2048,
        }
    );
}

#[test]
fn a_plain_lfm2_text_config_reads_without_a_vision_tower_auto_adjust_narrows_mlp() {
    let doc: Value = serde_json::from_str(D1_CONFIG).unwrap();
    let plain = serde_json::to_string(&doc["text_config"]).unwrap();
    let mut problem = String::new();
    let c = Config::parse(&plain, &mut problem).unwrap().unwrap();
    assert!(c.vision.is_none() && c.image_token.is_none());
    assert_eq!([c.bos, c.eos, c.layers.len() as u32, c.ffn as u32], [124894, 124900, 30, 10752]);
    let narrowed = changed(&[
        ("\"block_auto_adjust_ff_dim\":false", "\"block_auto_adjust_ff_dim\":true"),
        ("\"intermediate_size\":10752", "\"intermediate_size\":10000"),
    ]);
    let n = Config::parse(&narrowed, &mut problem).unwrap().unwrap();
    assert_eq!(n.ffn, 6912);
}

#[test]
fn a_null_rope_scaling_or_a_default_rope_type_keeps_theta_a_theta_only_config_reads_as_before() {
    let same: [&[(&str, &str)]; 3] = [
        &[("\"rope_parameters\":", "\"rope_scaling\":null,\"rope_parameters\":")],
        &[("\"rope_type\":\"default\"", "\"type\":\"default\"")],
        &[(
            "\"rope_parameters\":{\"rope_theta\":1000000.0,\"rope_type\":\"default\"}",
            "\"rope_theta\":1000000.0",
        )],
    ];
    for change in same {
        let mut problem = String::new();
        let c = Config::parse(&changed(change), &mut problem).unwrap().unwrap();
        assert_eq!([c.theta, c.dim as f32], [1e6, 64.0]);
    }
}

fn has(what: &str) -> String {
    format!("TensorFold's LFM2 kernels cover Liquid AI's d1 decision checkpoints (LiquidAI/d1-3B); this one has {what}. {OWN_MODEL_HELP}")
}

fn stores(what: &str) -> String {
    format!("LFM2 d1 runs the checkpoint's own bf16 weights (LiquidAI/d1-3B) and quantizes nothing at load; this checkpoint stores {what}. Serve the bf16 checkpoint it ships. {OWN_MODEL_HELP}")
}

#[test]
fn refusals_list_every_problem_in_the_checks_words_and_order() {
    let cases: Vec<(Vec<(&str, &str)>, String)> = vec![
        (vec![("\"conv_bias\":false", "\"conv_bias\":true")], has("a convolution bias")),
        (
            vec![
                ("\"dtype\":\"bfloat16\"", "\"dtype\":\"float16\""),
                ("\"num_key_value_heads\":8", "\"num_key_value_heads\":33"),
            ],
            has("a dtype other than bfloat16, no grouped attention"),
        ),
        (vec![("\"full_attention\"", "\"sliding_attention\"")], has("a layer that is neither conv nor full_attention")),
        (vec![("\"layer_types\":", "\"unread_layer_types\":")], has("no layer_types")),
        (
            vec![("\"conv_bias\":false", "\"conv_bias\":false,\"attention_bias\":true")],
            has("an attention bias"),
        ),
        (vec![("\"block_use_swiglu\":true", "\"block_use_swiglu\":false")], has("no SwiGLU block")),
        (vec![("\"conv_L_cache\":3", "\"conv_L_cache\":0")], has("no short convolution (conv_L_cache)")),
        (
            vec![("\"num_attention_heads\":32", "\"num_attention_heads\":30")],
            has("a hidden size that is not a whole number of heads"),
        ),
        (
            vec![
                ("\"vocab_size\":128000", "\"vocab_size\":0"),
                ("\"intermediate_size\":10752", "\"intermediate_size\":0"),
            ],
            has("no vocabulary, no MLP width (intermediate_size)"),
        ),
        (
            vec![
                ("\"norm_eps\":", "\"unread_a\":"),
                ("\"block_norm_eps\":", "\"unread_b\":"),
            ],
            has("no normalization epsilon"),
        ),
        (
            vec![("\"rope_type\":\"default\"", "\"rope_type\":\"yarn\",\"factor\":4.0")],
            has("a rope_parameters.rope_type other than default (the kernels run plain RoPE)"),
        ),
        (
            vec![(
                "\"rope_parameters\":",
                "\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0},\"rope_parameters\":",
            )],
            has("a rope_scaling (the kernels run plain RoPE)"),
        ),
        (
            vec![(
                "\"model_type\":\"lfm2_vl\"",
                "\"model_type\":\"lfm2_vl\",\"quantization\":{\"bits\":4,\"group_size\":64}",
            )],
            stores("MLX 4-bit, groups of 64"),
        ),
        (
            vec![(
                "\"model_type\":\"lfm2\",",
                "\"model_type\":\"lfm2\",\"quantization_config\":{\"quant_method\":\"FP8\",\"quant_algo\":\"FP8_BLOCK\",\"bits\":8},",
            )],
            stores("fp8 FP8_BLOCK (8-bit)"),
        ),
    ];
    for (change, want) in cases {
        let mut problem = String::new();
        let got = Config::parse(&changed(&change), &mut problem).unwrap();
        assert!(got.is_none(), "{change:?}");
        assert_eq!(problem, want, "{change:?}");
    }
}

// ===== weights.zig tests =====

const TINY_VISION: Vision = Vision {
    hidden: 4,
    ffn: 6,
    layers: 1,
    heads: 2,
    channels: 3,
    patch: 2,
    num_patches: 4,
    eps: 1e-6,
    downsample: 2,
    projector_hidden: 5,
};

fn tiny_cfg(vision: Option<Vision>) -> Config {
    Config {
        hidden: 4,
        ffn: 6,
        layers: vec![Kind::Conv, Kind::Attention],
        heads: 2,
        kv_heads: 1,
        dim: 2,
        taps: 3,
        eps: 1e-5,
        theta: 1e6,
        vocab: 8,
        bos: 1,
        eos: 2,
        image_token: Some(7),
        vision,
    }
}

const TINY_TENSORS: &[(&str, &[usize])] = &[
    ("model.language_model.layers.0.feed_forward.w3.weight", &[6, 4]),
    ("model.language_model.embed_tokens.weight", &[8, 4]),
    ("model.language_model.embedding_norm.weight", &[4]),
    ("model.language_model.layers.0.operator_norm.weight", &[4]),
    ("model.language_model.layers.0.ffn_norm.weight", &[4]),
    ("model.language_model.layers.0.feed_forward.w1.weight", &[6, 4]),
    ("model.language_model.layers.0.feed_forward.w2.weight", &[4, 6]),
    ("model.language_model.layers.0.conv.in_proj.weight", &[12, 4]),
    ("model.language_model.layers.0.conv.out_proj.weight", &[4, 4]),
    ("model.language_model.layers.0.conv.conv.weight", &[4, 1, 3]),
    ("model.language_model.layers.1.operator_norm.weight", &[4]),
    ("model.language_model.layers.1.ffn_norm.weight", &[4]),
    ("model.language_model.layers.1.feed_forward.w1.weight", &[6, 4]),
    ("model.language_model.layers.1.feed_forward.w3.weight", &[6, 4]),
    ("model.language_model.layers.1.feed_forward.w2.weight", &[4, 6]),
    ("model.language_model.layers.1.self_attn.v_proj.weight", &[2, 4]),
    ("model.language_model.layers.1.self_attn.k_proj.weight", &[2, 4]),
    ("model.language_model.layers.1.self_attn.q_proj.weight", &[4, 4]),
    ("model.language_model.layers.1.self_attn.out_proj.weight", &[4, 4]),
    ("model.language_model.layers.1.self_attn.q_layernorm.weight", &[2]),
    ("model.language_model.layers.1.self_attn.k_layernorm.weight", &[2]),
    ("model.vision_tower.vision_model.embeddings.patch_embedding.weight", &[4, 12]),
    ("model.vision_tower.vision_model.embeddings.patch_embedding.bias", &[4]),
    ("model.vision_tower.vision_model.embeddings.position_embedding.weight", &[4, 4]),
    ("model.vision_tower.vision_model.encoder.layers.0.layer_norm1.weight", &[4]),
    ("model.vision_tower.vision_model.encoder.layers.0.layer_norm1.bias", &[4]),
    ("model.vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.weight", &[4, 4]),
    ("model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight", &[4, 4]),
    ("model.vision_tower.vision_model.encoder.layers.0.self_attn.v_proj.weight", &[4, 4]),
    ("model.vision_tower.vision_model.encoder.layers.0.self_attn.v_proj.bias", &[4]),
    ("model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.bias", &[4]),
    ("model.vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.bias", &[4]),
    ("model.vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.weight", &[4, 4]),
    ("model.vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.bias", &[4]),
    ("model.vision_tower.vision_model.encoder.layers.0.layer_norm2.weight", &[4]),
    ("model.vision_tower.vision_model.encoder.layers.0.layer_norm2.bias", &[4]),
    ("model.vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight", &[6, 4]),
    ("model.vision_tower.vision_model.encoder.layers.0.mlp.fc1.bias", &[6]),
    ("model.vision_tower.vision_model.encoder.layers.0.mlp.fc2.weight", &[4, 6]),
    ("model.vision_tower.vision_model.encoder.layers.0.mlp.fc2.bias", &[4]),
    ("model.vision_tower.vision_model.post_layernorm.weight", &[4]),
    ("model.vision_tower.vision_model.post_layernorm.bias", &[4]),
    ("model.multi_modal_projector.linear_1.weight", &[5, 16]),
    ("model.multi_modal_projector.linear_1.bias", &[5]),
    ("model.multi_modal_projector.linear_2.weight", &[4, 5]),
    ("model.multi_modal_projector.linear_2.bias", &[4]),
];

fn fake_header(tensors: &[(&str, &[usize])], f32_name: Option<&str>) -> Header {
    let mut header = Header::new();
    let mut at = 0usize;
    for (name, shape) in tensors {
        let wide = f32_name == Some(*name);
        let n = shape.iter().product::<usize>() * if wide { 4 } else { 2 };
        header.insert(
            (*name).to_string(),
            Entry {
                dtype: if wide { DType::F32 } else { DType::BF16 },
                shape: shape.to_vec(),
                begin: at,
                end: at + n,
            },
        );
        at += n;
    }
    header
}

fn piece_of(p: &Plan, name: &str) -> weights::Piece {
    p.pieces.iter().find(|x| x.name == name).unwrap().clone()
}

#[test]
fn plan_stacks_w1_w3_and_q_k_v_rows_back_to_back_on_256_byte_boundaries() {
    let header = fake_header(TINY_TENSORS, None);
    let mut problem = String::new();
    let p = weights::plan(&tiny_cfg(Some(TINY_VISION)), &header, true, &mut problem).unwrap();
    assert_eq!(p.pieces.len(), TINY_TENSORS.len());
    assert_eq!((p.embed, p.norm), (0, 256));
    let (conv, attention) = (p.layers[0], p.layers[1]);
    let w1 = piece_of(&p, TINY_TENSORS[5].0);
    let w3 = piece_of(&p, TINY_TENSORS[0].0);
    assert_eq!((conv.up, conv.up + 48), (w1.dst, w3.dst));
    assert_eq!((w1.src, w3.src), (header[TINY_TENSORS[5].0].begin, 0));
    let q = piece_of(&p, TINY_TENSORS[17].0);
    let k = piece_of(&p, TINY_TENSORS[16].0);
    let v = piece_of(&p, TINY_TENSORS[15].0);
    assert_eq!(
        (attention.proj, attention.proj + 32, attention.proj + 48),
        (q.dst, k.dst, v.dst)
    );
    assert_eq!((conv.q_norm, conv.k_norm, attention.conv), (0, 0, 0));
    assert!(conv.conv != 0 && attention.q_norm != 0 && attention.k_norm != 0);
    let vision = p.vision.as_ref().unwrap();
    let vq = piece_of(&p, TINY_TENSORS[27].0);
    let vk_bias = piece_of(&p, TINY_TENSORS[31].0);
    assert_eq!((vision.layers[0].qkv, vision.layers[0].qkv_bias + 8), (vq.dst, vk_bias.dst));
    for at in [
        conv.up,
        conv.down,
        conv.proj,
        conv.conv,
        attention.proj,
        attention.k_norm,
        vision.layers[0].qkv,
        vision.linear_2_bias,
    ] {
        assert_eq!(at % 256, 0);
    }
    let mut end = 0u64;
    for piece in &p.pieces {
        assert!(piece.dst >= end);
        let e = &header[&piece.name];
        assert_eq!((e.end - e.begin) as u64, piece.len as u64);
        end = piece.dst + piece.len as u64;
    }
    assert_eq!(end, p.bytes);
    let base: u64 = 1 << 40;
    let mut placed = conv;
    weights::place(&mut placed, base);
    assert_eq!(
        (placed.up, placed.conv, placed.q_norm, placed.k_norm),
        (conv.up + base, conv.conv + base, 0, 0)
    );
    let mut tower = vision.clone();
    weights::shift_vision(&mut tower, base);
    let mut layer = vision.layers[0];
    weights::shift_layer(&mut layer, base);
    assert_eq!(
        (tower.patch, tower.linear_2_bias, layer.fc2_bias),
        (
            vision.patch + base,
            vision.linear_2_bias + base,
            vision.layers[0].fc2_bias + base
        )
    );
}

#[test]
fn a_text_only_checkpoints_model_names_plan_without_a_vision_tower() {
    let text: Vec<(String, Vec<usize>)> = TINY_TENSORS[..21]
        .iter()
        .map(|(n, s)| (n.replace("model.language_model.", "model."), s.to_vec()))
        .collect();
    let refs: Vec<(&str, &[usize])> = text.iter().map(|(n, s)| (n.as_str(), s.as_slice())).collect();
    let header = fake_header(&refs, None);
    let mut problem = String::new();
    let p = weights::plan(&tiny_cfg(None), &header, true, &mut problem).unwrap();
    assert_eq!(p.pieces.len(), 21);
    assert!(p.vision.is_none());
    assert_eq!(p.pieces[0].name, "model.embed_tokens.weight");
}

#[test]
fn without_vision_a_vl_checkpoint_plans_its_language_model_alone_no_tower_byte_read_or_placed() {
    let header = fake_header(TINY_TENSORS, None);
    let mut problem = String::new();
    let full = weights::plan(&tiny_cfg(Some(TINY_VISION)), &header, true, &mut problem).unwrap();
    let text = weights::plan(&tiny_cfg(Some(TINY_VISION)), &header, false, &mut problem).unwrap();
    assert!(text.vision.is_none() && text.pieces.len() == 21);
    for (t, f) in text.pieces.iter().zip(full.pieces.iter()) {
        assert_eq!(f, t);
    }
    assert_eq!(full.pieces[20].dst + full.pieces[20].len as u64, text.bytes);
    assert!(weights::plan(&tiny_cfg(Some(TINY_VISION)), &fake_header(&TINY_TENSORS[..21], None), false, &mut problem).is_some());
}

fn refusal(drop: Option<&str>, add: Option<(&str, &[usize])>, f32_name: Option<&str>) -> String {
    let mut tensors: Vec<(&str, &[usize])> = TINY_TENSORS
        .iter()
        .copied()
        .filter(|(n, _)| drop != Some(*n))
        .collect();
    if let Some(t) = add {
        tensors.push(t);
    }
    let mut problem = String::new();
    assert!(weights::plan(&tiny_cfg(Some(TINY_VISION)), &fake_header(&tensors, f32_name), true, &mut problem).is_none());
    problem
}

#[test]
fn plan_refuses_a_missing_mistyped_misshapen_or_unread_tensor_by_name() {
    let k_proj = "model.language_model.layers.1.self_attn.k_proj.weight";
    assert_eq!(
        refusal(Some(k_proj), None, None),
        format!("the checkpoint has no {k_proj}, which an LFM2 forward needs")
    );
    let norm = "model.language_model.embedding_norm.weight";
    assert_eq!(
        refusal(None, None, Some(norm)),
        format!("{norm} is stored as f32, and LFM2 d1 reads bf16 weights")
    );
    let conv = "model.language_model.layers.0.conv.conv.weight";
    assert_eq!(
        refusal(Some(conv), Some((conv, &[4, 3])), None),
        format!("{conv} is shaped {{ 4, 3 }}, and the config needs {{ 4, 1, 3 }}")
    );
    let head = "model.language_model.lm_head.weight";
    assert_eq!(
        refusal(None, Some((head, &[8, 4])), None),
        format!("1 language tensor(s) the LFM2 kernels do not read: {head}")
    );
    let fc2_bias = "model.vision_tower.vision_model.encoder.layers.0.mlp.fc2.bias";
    assert_eq!(
        refusal(Some(fc2_bias), None, None),
        format!("the checkpoint has no {fc2_bias}, which the LFM2-VL tower needs")
    );
    assert_eq!(
        refusal(None, None, Some(fc2_bias)),
        "vision_model.encoder.layers.0.mlp.fc2.bias is stored as f32, and the LFM2-VL tower reads bf16 weights"
    );
    let probe = "model.vision_tower.vision_model.head.probe.weight";
    assert_eq!(
        refusal(None, Some((probe, &[4])), Some(probe)),
        "vision_model.head.probe.weight is stored as f32, and the LFM2-VL tower reads bf16 weights"
    );
    let projector_norm = "model.multi_modal_projector.layer_norm.weight";
    assert_eq!(
        refusal(None, Some((projector_norm, &[16])), None),
        format!("1 projector tensor(s) the LFM2-VL tower does not read: {projector_norm}")
    );
    assert_eq!(
        refusal(None, Some((projector_norm, &[16])), Some(projector_norm)),
        "layer_norm.weight is stored as f32, and the LFM2-VL tower reads bf16 weights"
    );
    let mut problem = String::new();
    assert!(weights::plan(&tiny_cfg(Some(TINY_VISION)), &fake_header(&TINY_TENSORS[21..], None), true, &mut problem).is_none());
    assert_eq!(problem, "no language-model tensors in this checkpoint (a complete d1 checkpoint is needed)");
    assert!(weights::plan(&tiny_cfg(Some(TINY_VISION)), &fake_header(&TINY_TENSORS[..21], None), true, &mut problem).is_none());
    assert_eq!(problem, "no vision tower tensors in this checkpoint, which its config's vision_config needs");
}


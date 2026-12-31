//! The weight-pack builder against a synthetic checkpoint, each transform
//! checked against a hand-computed value.
//!
//! Port of `zig/src/families/flashnext/pack_test.zig` (525 lines) — the
//! upstream fixture generator whole, the three packs byte for byte.

use tensorfold_flashnext::pack;
use tensorfold_flashnext::pack::f32_to_bf16;
use sha2::{Digest, Sha256};
use tensorfold_safetensors::{DType, SafeTensors};

const BF16_ONE: u16 = 0x3F80; // 1.0
const BF16_HALF: u16 = 0x3F00; // 0.5
const BF16_ONE_AND_A_QUARTER: u16 = 0x3FA0; // 1.25
const F32_TWO_AND_A_QUARTER: u32 = 0x40100000; // 1.0 + 1.25
const F32_EPS: u32 = 0x358637BD; // 1e-6

/// A tensor's explicit bytes for the synthetic shard.
struct Spec {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// One quantized linear's three tensors: u32 words base+i, then bf16 scales
/// 0x3C00+row and biases 0x3B00+row.
fn qspecs(
    list: &mut Vec<Spec>,
    name: String,
    rows: usize,
    base: u32,
    scale_base: u16,
    bias_base: u16,
) {
    let words: Vec<u8> = (0..rows * 6)
        .flat_map(|i| (base + i as u32).to_le_bytes())
        .collect();
    let s: Vec<u8> = (0..rows)
        .flat_map(|j| (scale_base + (j % 256) as u16).to_le_bytes())
        .collect();
    let b: Vec<u8> = (0..rows)
        .flat_map(|j| (bias_base + (j % 256) as u16).to_le_bytes())
        .collect();
    list.push(Spec { name: format!("{name}.weight"), dtype: "U32", shape: vec![rows, 6], bytes: words });
    list.push(Spec { name: format!("{name}.scales"), dtype: "BF16", shape: vec![rows, 1], bytes: s });
    list.push(Spec { name: format!("{name}.biases"), dtype: "BF16", shape: vec![rows, 1], bytes: b });
}

/// One hc module: down (32 rows), block_inject (32 rows, inject only),
/// hc_norm (1.25), up (32 rows).
fn hc_specs(list: &mut Vec<Spec>, stem: &str, base: u32, inject: bool, down_scale: u16, inject_scale: u16) {
    qspecs(
        list,
        format!("{stem}.input_mix_weight_down"),
        32,
        base,
        down_scale,
        down_scale - 0x100,
    );
    if inject {
        qspecs(
            list,
            format!("{stem}.block_inject_weight"),
            32,
            base + 1_000_000,
            inject_scale,
            inject_scale - 0x100,
        );
    }
    let norm: Vec<u8> = (0..32)
        .flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes())
        .collect();
    list.push(Spec { name: format!("{stem}.hc_norm.weight"), dtype: "BF16", shape: vec![32], bytes: norm });
    qspecs(
        list,
        format!("{stem}.input_mix_weight_up"),
        32,
        base + 2_000_000,
        down_scale,
        down_scale - 0x100,
    );
}

fn gate_specs(list: &mut Vec<Spec>, stem: &str, base: u16) {
    let gate: Vec<u8> = (0..4 * 32)
        .flat_map(|i| (base + (i % 256) as u16).to_le_bytes())
        .collect();
    list.push(Spec {
        name: format!("{stem}.mlp.gate.weight"),
        dtype: "BF16",
        shape: vec![4, 32],
        bytes: gate,
    });
    // The shared gate is a u32-affine linear whose dequantized row joins the
    // router.
    let mut words = [0u32; 6];
    words[0] = 0xC00000C0;
    words[1] = 0x0000000F;
    words[2] = 0x00000300; // code 12 (bit 72) = 3
    let words: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    list.push(Spec {
        name: format!("{stem}.mlp.shared_expert_gate.weight"),
        dtype: "U32",
        shape: vec![1, 6],
        bytes: words,
    });
    list.push(Spec {
        name: format!("{stem}.mlp.shared_expert_gate.scales"),
        dtype: "BF16",
        shape: vec![1, 1],
        bytes: BF16_ONE.to_le_bytes().to_vec(), // 1.0
    });
    list.push(Spec {
        name: format!("{stem}.mlp.shared_expert_gate.biases"),
        dtype: "BF16",
        shape: vec![1, 1],
        bytes: 0u16.to_le_bytes().to_vec(), // 0.0
    });
}

const CONFIG_JSON: &str = r#"{
  "model_type": "qwen4_exp",
  "hidden_size": 32,
  "num_attention_heads": 2,
  "head_dim": 8,
  "vocab_size": 128,
  "num_hidden_layers": 2,
  "rms_norm_eps": 1e-6,
  "num_key_value_heads": 1,
  "linear_num_key_heads": 1,
  "linear_key_head_dim": 8,
  "linear_num_value_heads": 1,
  "linear_value_head_dim": 32,
  "linear_conv_kernel_dim": 4,
  "num_experts": 4,
  "num_experts_per_tok": 1,
  "moe_intermediate_size": 16,
  "shared_expert_intermediate_size": 16,
  "hc_count": 1,
  "hc_lowrank": 32,
  "indexer_n_heads": 2,
  "indexer_head_dim": 16,
  "ngram_size": 3,
  "heads_per_ngram": 1,
  "split_ngram_parts": 16,
  "ple_embed_dim": 8,
  "ple_layer_ids": [2],
  "layer_types": ["linear_attention", "full_attention"],
  "quantization": {"bits": 6, "group_size": 32, "quant_method": "mlx"},
  "mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"]}
}"#;

/// The synthetic checkpoint is gdn then attention, and every quantized K is
/// 32 so stacks land on the lane width (upstream's writeCheckpoint).
fn write_checkpoint(dir: &std::path::Path) {
    std::fs::create_dir_all(dir).unwrap();
    let mut list: Vec<Spec> = Vec::new();
    for i in 0..2 {
        let stem = format!("language_model.model.layers.{i}");
        hc_specs(
            &mut list,
            &format!("{stem}.attn_hyper_connection"),
            3_000_000 + i as u32 * 0x1000000,
            true,
            0x3C00,
            0x3400,
        );
        hc_specs(
            &mut list,
            &format!("{stem}.mlp_hyper_connection"),
            3_500_000 + i as u32 * 0x1000000,
            true,
            0x3C00,
            0x3400,
        );
        gate_specs(&mut list, &stem, 0x3F80);
    }
    {
        // layer 0's gdn block
        let stem = "language_model.model.layers.0.linear_attn";
        qspecs(&mut list, format!("{stem}.in_proj_qkv"), 24, 1_000_000, 0x3C00, 0x3B00);
        qspecs(&mut list, format!("{stem}.in_proj_z"), 4, 1_100_000, 0x3D00, 0x3C00);
        qspecs(&mut list, format!("{stem}.in_proj_b"), 2, 1_200_000, 0x3E00, 0x3D00);
        qspecs(&mut list, format!("{stem}.in_proj_a"), 2, 1_300_000, 0x3F00, 0x3E00);
        qspecs(&mut list, format!("{stem}.out_proj"), 32, 1_400_000, 0x3C00, 0x3B00);
        let conv: Vec<u8> = (0..32 * 4).flat_map(|_| BF16_HALF.to_le_bytes()).collect();
        list.push(Spec { name: format!("{stem}.conv1d.weight"), dtype: "BF16", shape: vec![32, 4, 1], bytes: conv });
        let alog: Vec<u8> = (0..8)
            .flat_map(|i| (2.0f32 + i as f32).to_bits().to_le_bytes())
            .collect(); // 2.0..9.0, exact in bf16
        list.push(Spec { name: format!("{stem}.A_log"), dtype: "F32", shape: vec![8], bytes: alog });
        let dt: Vec<u8> = (0..8)
            .flat_map(|i| (1.5f32 + i as f32).to_bits().to_le_bytes())
            .collect(); // 1.5..8.5, exact in bf16
        list.push(Spec { name: format!("{stem}.dt_bias"), dtype: "F32", shape: vec![8], bytes: dt });
        let norm: Vec<u8> = (0..32).flat_map(|_| BF16_ONE.to_le_bytes()).collect();
        list.push(Spec { name: format!("{stem}.norm.weight"), dtype: "BF16", shape: vec![32], bytes: norm });
    }
    {
        // layer 1's attention block and the PLE tables
        let stem = "language_model.model.layers.1";
        qspecs(&mut list, format!("{stem}.self_attn.q_proj"), 32, 5_000_000, 0x3C00, 0x3B00);
        qspecs(&mut list, format!("{stem}.self_attn.k_proj"), 8, 5_100_000, 0x3D00, 0x3C00);
        qspecs(&mut list, format!("{stem}.self_attn.v_proj"), 8, 5_200_000, 0x3E00, 0x3D00);
        qspecs(&mut list, format!("{stem}.self_attn.indexer.index_qk_proj"), 48, 5_300_000, 0x3F00, 0x3E00);
        qspecs(&mut list, format!("{stem}.self_attn.o_proj"), 32, 5_400_000, 0x3C00, 0x3B00);
        for n in ["q_norm", "k_norm"] {
            let norm: Vec<u8> = (0..8).flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes()).collect();
            list.push(Spec {
                name: format!("{stem}.self_attn.{n}.weight"),
                dtype: "BF16",
                shape: vec![8],
                bytes: norm,
            });
        }
        for n in ["q_layernorm", "k_layernorm"] {
            let norm: Vec<u8> = (0..16).flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes()).collect();
            list.push(Spec {
                name: format!("{stem}.self_attn.indexer.{n}.weight"),
                dtype: "BF16",
                shape: vec![16],
                bytes: norm,
            });
        }
        let ple = format!("{stem}.ple");
        qspecs(&mut list, format!("{ple}.key_proj"), 32, 7_000_000, 0x3C00, 0x3B00);
        qspecs(&mut list, format!("{ple}.value_proj"), 32, 7_100_000, 0x3D00, 0x3C00);
        for n in ["norm_key", "norm_query", "norm_conv"] {
            let norm: Vec<u8> = (0..32).flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes()).collect();
            list.push(Spec { name: format!("{ple}.{n}.weight"), dtype: "BF16", shape: vec![32], bytes: norm });
        }
        let pconv: Vec<u8> = (0..32 * 4).flat_map(|_| BF16_HALF.to_le_bytes()).collect();
        list.push(Spec { name: format!("{ple}.conv1d.weight"), dtype: "BF16", shape: vec![32, 4, 1], bytes: pconv });
        for s in 0..16 {
            let rows = s + 1;
            let emb: Vec<u8> = (0..rows * 4).flat_map(|_| BF16_HALF.to_le_bytes()).collect();
            list.push(Spec {
                name: format!("{ple}.ple_embedding.ngram_embedding.shard_{s}.weight"),
                dtype: "BF16",
                shape: vec![rows, 4],
                bytes: emb,
            });
        }
    }
    hc_specs(&mut list, "language_model.model.hyper_connection_mixer", 8_000_000, false, 0x3C00, 0x3400);
    // the vision tower's rank-five entry: the builder never reads it, and it
    // must not stop the load
    list.push(Spec {
        name: "model.visual.patch_embed.proj.weight".into(),
        dtype: "BF16",
        shape: vec![1, 1, 1, 1, 1],
        bytes: vec![0, 0],
    });
    qspecs(&mut list, "language_model.model.embed_tokens".to_string(), 128, 600_000, 0x3C00, 0x3B00); // read raw by the engine
    qspecs(&mut list, "language_model.lm_head".to_string(), 128, 500_000, 0x3C00, 0x3B00);
    let mtp = "language_model.mtp";
    hc_specs(&mut list, &format!("{mtp}.layers.0.attn_hyper_connection"), 13_000_000, true, 0x3C00, 0x3400);
    hc_specs(&mut list, &format!("{mtp}.layers.0.mlp_hyper_connection"), 13_500_000, true, 0x3C00, 0x3400);
    gate_specs(&mut list, &format!("{mtp}.layers.0"), 0x3F80);
    qspecs(&mut list, format!("{mtp}.layers.0.self_attn.q_proj"), 32, 15_000_000, 0x3C00, 0x3B00);
    qspecs(&mut list, format!("{mtp}.layers.0.self_attn.k_proj"), 8, 15_100_000, 0x3D00, 0x3C00);
    qspecs(&mut list, format!("{mtp}.layers.0.self_attn.v_proj"), 8, 15_200_000, 0x3E00, 0x3D00);
    qspecs(&mut list, format!("{mtp}.layers.0.self_attn.indexer.index_qk_proj"), 48, 15_300_000, 0x3F00, 0x3E00);
    qspecs(&mut list, format!("{mtp}.layers.0.self_attn.o_proj"), 32, 15_400_000, 0x3C00, 0x3B00);
    for n in ["q_norm", "k_norm"] {
        let norm: Vec<u8> = (0..8).flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes()).collect();
        list.push(Spec {
            name: format!("{mtp}.layers.0.self_attn.{n}.weight"),
            dtype: "BF16",
            shape: vec![8],
            bytes: norm,
        });
    }
    for n in ["q_layernorm", "k_layernorm"] {
        let norm: Vec<u8> = (0..16).flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes()).collect();
        list.push(Spec {
            name: format!("{mtp}.layers.0.self_attn.indexer.{n}.weight"),
            dtype: "BF16",
            shape: vec![16],
            bytes: norm,
        });
    }
    hc_specs(&mut list, &format!("{mtp}.hyper_connection_mixer"), 18_000_000, false, 0x3C00, 0x3400);
    qspecs(&mut list, format!("{mtp}.fc_embedding"), 32, 16_000_000, 0x3C00, 0x3B00);
    qspecs(&mut list, format!("{mtp}.fc_hidden"), 32, 16_100_000, 0x3D00, 0x3C00);
    for n in ["pre_fc_norm_embedding", "pre_fc_norm_hidden"] {
        let norm: Vec<u8> = (0..32).flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes()).collect();
        list.push(Spec { name: format!("{mtp}.{n}.weight"), dtype: "BF16", shape: vec![32], bytes: norm });
    }
    // one shard holding every tensor, plus the index the PLE starts and the
    // shard spelling come from
    let mut header = String::from("{");
    let mut at = 0u64;
    let mut index = String::from("{\"weight_map\":{");
    for (i, s) in list.iter().enumerate() {
        if i > 0 {
            header.push(',');
            index.push(',');
        }
        header.push_str(&format!("\"{}\":{{\"dtype\":\"{}\",\"shape\":[", s.name, s.dtype));
        for (j, d) in s.shape.iter().enumerate() {
            if j > 0 {
                header.push(',');
            }
            header.push_str(&d.to_string());
        }
        header.push_str(&format!(
            "],\"data_offsets\":[{},{}]}}",
            at,
            at + s.bytes.len() as u64
        ));
        at += s.bytes.len() as u64;
        index.push_str(&format!("\"{}\":\"model.safetensors\"", s.name));
    }
    header.push('}');
    index.push_str("}}");
    write_shard(dir, "model.safetensors", &header, &list);
    std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG_JSON).unwrap();
}

/// One safetensors shard from the header text and the tensor list, the data
/// start 4-byte aligned (the safetensors convention).
fn write_shard(dir: &std::path::Path, name: &str, header: &str, list: &[Spec]) {
    let mut padded = header.to_string();
    while (8 + padded.len()) % 4 != 0 {
        padded.push(' ');
    }
    let mut image = Vec::new();
    image.extend_from_slice(&(padded.len() as u64).to_le_bytes());
    image.extend_from_slice(padded.as_bytes());
    for s in list {
        image.extend_from_slice(&s.bytes);
    }
    std::fs::write(dir.join(name), image).unwrap();
}

fn parse_pack(path: &std::path::Path) -> SafeTensors<'static> {
    let bytes = std::fs::read(path).unwrap();
    // Safety: the bytes outlive the SafeTensors through the test's leak; the
    // tests read them before process end.
    let leaked: &'static [u8] = Box::leak(bytes.into_boxed_slice());
    SafeTensors::parse(leaked).unwrap()
}

fn expect_tensor(st: &SafeTensors<'_>, name: &str, dtype: DType, shape: &[usize]) {
    let e = st.get(name).unwrap_or_else(|| panic!("no tensor {name}"));
    assert_eq!(dtype, e.dtype, "{name}");
    assert_eq!(shape, e.shape, "{name}");
}

fn words(st: &SafeTensors<'_>, name: &str) -> Vec<u32> {
    let e = st.get(name).unwrap();
    e.data
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn halves(st: &SafeTensors<'_>, name: &str) -> Vec<u16> {
    let e = st.get(name).unwrap();
    e.data
        .chunks(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Centered scale subtracts one only when the checkpoint stores gamma
/// around one (upstream's first test).
#[test]
fn the_centered_scale_subtracts_one_only_around_one() {
    let dir = std::env::temp_dir().join(format!("fz-pack-centered-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let bits = [BF16_ONE_AND_A_QUARTER, BF16_HALF, BF16_ONE];
    let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let header = format!(
        "{{\"w\":{{\"dtype\":\"BF16\",\"shape\":[3],\"data_offsets\":[0,{}]}}}}",
        bits.len() * 2
    );
    write_shard(&dir, "model.safetensors", &header, &[Spec {
        name: "w".into(),
        dtype: "BF16",
        shape: vec![3],
        bytes,
    }]);
    let ck = tensorfold_core::checkpoint::Checkpoint::open(&dir).unwrap();
    // Stored around one, the pack holds the f32 round trip, so 1.25, 0.5 and
    // 1.0 stay unchanged.
    let around_one = pack::centered_scale(&ck, "w", true).unwrap();
    let one_words: Vec<u32> = around_one
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(0x3FA00000, one_words[0]); // 1.0 + (1.25 - 1.0)
    assert_eq!(0x3F000000, one_words[1]); // 1.0 + (0.5 - 1.0)
    assert_eq!(0x3F800000, one_words[2]); // 1.0 + (1.0 - 1.0)
    // stored around zero: the -1 step does not run, so the pack holds
    // 1.0 + fp32(w) directly
    let around_zero = pack::centered_scale(&ck, "w", false).unwrap();
    let zero_words: Vec<u32> = around_zero
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(F32_TWO_AND_A_QUARTER, zero_words[0]); // 1.0 + 1.25
    assert_eq!(0x3FC00000, zero_words[1]); // 1.0 + 0.5
    assert_eq!(0x40000000, zero_words[2]); // 1.0 + 1.0
    let _ = std::fs::remove_dir_all(&dir);
}

/// Norm storage detection reads every layer's hc norm mean and refuses an
/// ambiguous checkpoint (upstream's normsAroundOne test).
#[test]
fn the_norm_storage_detection_pins_and_refuses() {
    for (value, want) in [
        (BF16_ONE, Some(true)),     // mean 1.0: share 1.0, median 1.0
        (BF16_HALF, None),          // mean 0.5: share 0.0 but median 0.5 outside both bands
        (0x3E80u16, Some(false)),   // 0.25: share 0.0, median 0.25
    ] {
        let dir = std::env::temp_dir().join(format!(
            "fz-pack-norms-{}-{:x}",
            std::process::id(),
            value
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut header = String::from("{");
        let mut at = 0u64;
        for i in 0..8 {
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"language_model.model.layers.{i}.attn_hyper_connection.hc_norm.weight\":{{\"dtype\":\"BF16\",\"shape\":[32],\"data_offsets\":[{at},{}]}}",
                at + 64
            ));
            at += 64;
        }
        header.push('}');
        let norm: Vec<u8> = (0..32).flat_map(|_| value.to_le_bytes()).collect();
        let mut list = Vec::new();
        for i in 0..8 {
            list.push(Spec {
                name: format!("language_model.model.layers.{i}.attn_hyper_connection.hc_norm.weight"),
                dtype: "BF16",
                shape: vec![32],
                bytes: norm.clone(),
            });
        }
        write_shard(&dir, "model.safetensors", &header, &list);
        let config = r#"{"model_type": "qwen4_exp", "hidden_size": 32, "num_attention_heads": 2, "vocab_size": 128,
  "num_hidden_layers": 8, "rms_norm_eps": 1e-6, "num_key_value_heads": 1, "linear_num_key_heads": 1,
  "linear_key_head_dim": 8, "linear_num_value_heads": 1, "linear_value_head_dim": 32,
  "linear_conv_kernel_dim": 4, "num_experts": 4, "num_experts_per_tok": 1, "moe_intermediate_size": 16,
  "shared_expert_intermediate_size": 16, "hc_count": 1, "hc_lowrank": 32,
  "layer_types": ["full_attention","full_attention","full_attention","full_attention",
    "full_attention","full_attention","full_attention","full_attention"],
  "quantization": {"bits": 6, "group_size": 32, "quant_method": "mlx"}}"#;
        let config = config.to_string();
        std::fs::write(dir.join("config.json"), config).unwrap();
        let cfg = tensorfold_flashnext::config::Config::read(dir.to_str().unwrap()).unwrap();
        let ck = tensorfold_core::checkpoint::Checkpoint::open(&dir).unwrap();
        match want {
            Some(want) => assert_eq!(want, pack::norms_around_one(&ck, &cfg, 32).unwrap()),
            None => assert!(pack::norms_around_one(&ck, &cfg, 32).is_err(), "the ambiguous {value:#x} refuses"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
    // model.py:353 returns false before reading anything when there are
    // fewer than 8 anchors
    {
        let dir = std::env::temp_dir().join(format!("fz-pack-norms-few-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let config = r#"{"model_type": "qwen4_exp", "hidden_size": 32, "num_attention_heads": 2, "vocab_size": 128,
  "num_hidden_layers": 2, "rms_norm_eps": 1e-6, "num_key_value_heads": 1, "linear_num_key_heads": 1,
  "linear_key_head_dim": 8, "linear_num_value_heads": 1, "linear_value_head_dim": 32,
  "linear_conv_kernel_dim": 4, "num_experts": 4, "num_experts_per_tok": 1, "moe_intermediate_size": 16,
  "shared_expert_intermediate_size": 16, "hc_count": 1, "hc_lowrank": 32,
  "layer_types": ["full_attention", "full_attention"],
  "quantization": {"bits": 6, "group_size": 32, "quant_method": "mlx"}}"#;
        std::fs::write(dir.join("config.json"), config).unwrap();
        let header = "{\"w\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
        write_shard(&dir, "model.safetensors", header, &[Spec {
            name: "w".into(),
            dtype: "BF16",
            shape: vec![4],
            bytes: vec![0; 8],
        }]);
        let cfg = tensorfold_flashnext::config::Config::read(dir.to_str().unwrap()).unwrap();
        let ck = tensorfold_core::checkpoint::Checkpoint::open(&dir).unwrap();
        assert!(!pack::norms_around_one(&ck, &cfg, 32).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The full build writes the three packs byte for byte against
/// hand-computed values (upstream's main test).
#[test]
fn the_full_build_writes_the_three_packs() {
    let dir = std::env::temp_dir().join(format!("fz-pack-build-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    let out = dir.join("out");
    write_checkpoint(&model);
    std::fs::create_dir_all(&out).unwrap();
    let report = pack::build(&model, &out, None).unwrap();
    assert_eq!(63, report.decode_tensors);
    assert_eq!(15, report.mlx_tensors);
    assert_eq!(9, report.mtp_mlx_tensors);
    assert!(!report.norms_around_one); // fewer than 8 anchors stores around zero

    let st = parse_pack(&out.join("pack.safetensors"));
    expect_tensor(&st, "eps", DType::F32, &[1]);
    assert_eq!(F32_EPS, words(&st, "eps")[0]);
    expect_tensor(&st, "L0.ahc.scale", DType::F32, &[32]);
    for w in words(&st, "L0.ahc.scale") {
        assert_eq!(F32_TWO_AND_A_QUARTER, w); // 1.0 + 1.25, the around-zero branch
    }
    // down stack: input_mix_weight_down (base 3,000,000) then block_inject
    // (base 3,100,000), pure byte concat
    expect_tensor(&st, "L0.ahc.down.w", DType::U32, &[64, 6]);
    let down = words(&st, "L0.ahc.down.w");
    assert_eq!(3_000_000, down[0]);
    assert_eq!(4_000_000, down[32 * 6]); // block_inject row 0
    expect_tensor(&st, "L0.ahc.down.s", DType::BF16, &[64, 1]);
    let down_s = halves(&st, "L0.ahc.down.s");
    assert_eq!(0x3C00, down_s[0]);
    assert_eq!(0x3400, down_s[32]); // block_inject's own scale base
    expect_tensor(&st, "L0.ahc.up.w", DType::U32, &[32, 6]);
    assert_eq!(5_000_000, words(&st, "L0.ahc.up.w")[0]);
    // gdn in stack: qkv(24) z(4) b(2) a(2) rows, kw 6, one group per row so
    // the tile is the identity
    expect_tensor(&st, "L0.gdn.in.wq", DType::U32, &[32, 6]);
    let in_wq = words(&st, "L0.gdn.in.wq");
    assert_eq!(1_000_000, in_wq[0]);
    assert_eq!(1_100_000, in_wq[24 * 6]); // z row 0 follows qkv row 23
    assert_eq!(1_300_000, in_wq[30 * 6]); // a row 0
    expect_tensor(&st, "L0.gdn.in.sbt", DType::BF16, &[1, 32, 2]);
    let in_sbt = halves(&st, "L0.gdn.in.sbt");
    assert_eq!(0x3C00, in_sbt[0]); // qkv scale row 0
    assert_eq!(0x3B00, in_sbt[1]); // its bias
    assert_eq!(0x3F00, in_sbt[30 * 2]); // a's scale
    expect_tensor(&st, "L0.gdn.conv", DType::BF16, &[32, 4]);
    assert_eq!(BF16_HALF, halves(&st, "L0.gdn.conv")[0]);
    expect_tensor(&st, "L0.gdn.alog", DType::BF16, &[8]);
    let alog_bits = halves(&st, "L0.gdn.alog");
    assert_eq!(0x4000, alog_bits[0]); // 2.0, rounded from the f32 store
    assert_eq!(0x4040, alog_bits[1]); // 3.0
    assert_eq!(0x4110, alog_bits[7]); // 9.0
    expect_tensor(&st, "L0.gdn.dt", DType::BF16, &[8]);
    let dt_bits = halves(&st, "L0.gdn.dt");
    assert_eq!(0x3FC0, dt_bits[0]); // 1.5
    assert_eq!(0x4108, dt_bits[7]); // 8.5
    expect_tensor(&st, "L0.gdn.norm", DType::BF16, &[32]);
    // attention stack: q(32) k(8) v(8) index_qk(48) rows over three 32-row
    // tiles, identity per group of one
    expect_tensor(&st, "L1.att.proj.wq", DType::U32, &[96, 6]);
    let proj = words(&st, "L1.att.proj.wq");
    assert_eq!(5_000_000, proj[0]);
    assert_eq!(5_100_000, proj[32 * 6]);
    assert_eq!(5_300_000, proj[48 * 6]);
    expect_tensor(&st, "L1.att.qn", DType::F32, &[8]);
    expect_tensor(&st, "L1.att.pool", DType::F32, &[16]);
    // router rows: the gate then the shared-expert gate; the shared row
    // dequantizes code*scale+bias
    expect_tensor(&st, "L0.moe.router", DType::BF16, &[5, 32]);
    let router = halves(&st, "L0.moe.router");
    assert_eq!(0x3F80, router[0]);
    assert_eq!(0x0000, router[4 * 32]); // code 0
    assert_eq!(0x4040, router[4 * 32 + 1]); // code 1 = 3.0
    assert_eq!(0x427C, router[4 * 32 + 5]); // code 5 = 63.0, across words 0 and 1
    assert_eq!(0x4040, router[4 * 32 + 12]); // code 12 = 3.0, in word 2
    // head: 128 rows over four tiles
    expect_tensor(&st, "head.wq", DType::U32, &[128, 6]);
    let head = words(&st, "head.wq");
    assert_eq!(500_000, head[0]);
    assert_eq!(500_000 + 127 * 6 + 5, head[127 * 6 + 5]);
    // ple: the lane over key then value, f32 widened conv, and the table
    // starts
    expect_tensor(&st, "ple.kv.wq", DType::U32, &[64, 6]);
    let kv = words(&st, "ple.kv.wq");
    assert_eq!(7_000_000, kv[0]);
    assert_eq!(7_100_000, kv[32 * 6]);
    expect_tensor(&st, "ple.conv", DType::F32, &[32, 4]);
    assert_eq!(0x3F000000, words(&st, "ple.conv")[0]);
    expect_tensor(&st, "ple.starts", DType::U32, &[8]);
    let starts = words(&st, "ple.starts");
    for (g, want) in [0u32, 3, 10, 21, 36, 55, 78, 105].iter().enumerate() {
        assert_eq!(*want, starts[g]);
    }
    // the mixer keeps only input_mix_weight_down (no block inject)
    expect_tensor(&st, "mix.down.w", DType::U32, &[32, 6]);
    assert!(st.get("mix.down.w").is_some() && st.get("mix.block_inject.w").is_none());

    let mlx = parse_pack(&out.join("pack_mlx.safetensors"));
    expect_tensor(&mlx, "L0.gdn.in.mw", DType::U32, &[32, 6]);
    let mw = words(&mlx, "L0.gdn.in.mw");
    assert_eq!(1_000_000, mw[0]);
    assert_eq!(1_100_000, mw[24 * 6]);
    expect_tensor(&mlx, "L0.gdn.in.ms", DType::BF16, &[32, 1]);
    expect_tensor(&mlx, "ple.kv.mw", DType::U32, &[64, 6]);

    let mtp = parse_pack(&out.join("pack_mtp_mlx.safetensors"));
    expect_tensor(&mtp, "mtp.att.proj.mw", DType::U32, &[96, 6]);
    assert_eq!(
        15_000_000,
        words(&mtp, "mtp.att.proj.mw")[0]
    );
    expect_tensor(&mtp, "mtp.fce.mw", DType::U32, &[32, 6]);
    expect_tensor(&mtp, "mtp.fch.mw", DType::U32, &[32, 6]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The digest of the synthetic 6/32 checkpoint's three packs' tensors: a
/// uniform pack keeps every byte.
///
/// Upstream: `pack_hash_test.zig:11  const uniform_digest`.
const UNIFORM_DIGEST: &str =
    "21fa29e16708022181ed842263cc03478cf76de2e213426f94feb05b58d8112e";

fn backing_int(dtype: DType) -> u8 {
    match dtype {
        DType::Bool => 0,
        DType::U8 => 1,
        DType::I8 => 2,
        DType::U16 => 3,
        DType::I16 => 4,
        DType::F16 => 5,
        DType::BF16 => 6,
        DType::U32 => 7,
        DType::I32 => 8,
        DType::F32 => 9,
        DType::U64 => 10,
        DType::I64 => 11,
        DType::F64 => 12,
        DType::F8E4M3 => 13,
        DType::F8E5M2 => 14,
        DType::F8E8M0 => 15,
    }
}

/// Absorb one safetensors image's tensors in name order (upstream
/// `pack_hash_test.zig:15  fn absorb`).
fn absorb(h: &mut Sha256, path: &std::path::Path) {
    let bytes = std::fs::read(path).unwrap();
    let st = SafeTensors::parse(&bytes).unwrap();
    let mut entries: Vec<(&str, &tensorfold_safetensors::Entry)> =
        st.entries().iter().map(|(n, e)| (n.as_str(), e)).collect();
    entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    for (name, e) in entries {
        h.update(name.as_bytes());
        h.update([backing_int(e.dtype), e.shape.len() as u8]);
        for &d in &e.shape {
            h.update((d as u64).to_le_bytes());
        }
        let t = st.get(name).unwrap();
        h.update(t.data);
    }
}

/// The uniform 6-bit group-32 packs hash as they did before mixed widths
/// (upstream `pack_hash_test.zig:31`).
#[test]
fn the_uniform_6_bit_group_32_packs_hash_as_they_did_before_mixed_widths() {
    let dir = std::env::temp_dir().join(format!("fz-pack-hash-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    let out = dir.join("out");
    write_checkpoint(&model);
    std::fs::create_dir_all(&out).unwrap();
    let report = pack::build(&model, &out, None).unwrap();
    assert_eq!(63, report.decode_tensors);
    let mut h = Sha256::new();
    for name in ["pack.safetensors", "pack_mlx.safetensors", "pack_mtp_mlx.safetensors"] {
        absorb(&mut h, &out.join(name));
    }
    let digest: [u8; 32] = h.finalize().into();
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(UNIFORM_DIGEST, hex);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The draft vocabulary builds the mtp decode tensors and gathers the
/// head's rows (upstream's draft test).
#[test]
fn the_draft_vocab_builds_the_mtp_decode_tensors() {
    let dir = std::env::temp_dir().join(format!("fz-pack-draft-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    let out = dir.join("out");
    write_checkpoint(&model);
    let vocab_ids: Vec<String> = (10..72).map(|id| id.to_string()).collect();
    let vocab_path = dir.join("vocab.txt");
    std::fs::write(&vocab_path, vocab_ids.join("\n")).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    let report = pack::build(&model, &out, Some(vocab_path.to_str().unwrap())).unwrap();
    assert_eq!(102, report.decode_tensors); // 63 + the 39 mtp decode tensors
    assert_eq!(64, report.draft_ids);
    let st = parse_pack(&out.join("pack.safetensors"));
    expect_tensor(&st, "mtp.draft_ids", DType::U32, &[64]);
    let ids = words(&st, "mtp.draft_ids");
    assert_eq!(0, ids[0]);
    assert_eq!(1, ids[1]);
    assert_eq!(10, ids[2]);
    assert_eq!(71, ids[63]);
    // the draft head gathers lm_head's rows by id, then tiles (identity at
    // one group); sorted ids put the pads first
    expect_tensor(&st, "mtp.draft.wq", DType::U32, &[64, 6]);
    let draft = words(&st, "mtp.draft.wq");
    assert_eq!(500_000, draft[0]); // pad id 0's row
    assert_eq!(500_000 + 10 * 6, draft[2 * 6]); // id 10's first word
    assert_eq!(500_000 + 71 * 6 + 5, draft[63 * 6 + 5]);
    expect_tensor(&st, "mtp.draft.sbt", DType::BF16, &[1, 64, 2]);
    expect_tensor(&st, "mtp.ahc.scale", DType::F32, &[32]);
    expect_tensor(&st, "mtp.enorm.scale", DType::F32, &[32]);
    expect_tensor(&st, "mtp.hnorm.scale", DType::F32, &[32]);
    expect_tensor(&st, "mtp.fce.wq", DType::U32, &[32, 6]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[allow(dead_code)]
fn unused(_: u16, _: u32) {
    let _ = f32_to_bf16(0);
}

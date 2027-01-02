//! Text-only 8-bit/group-64 checkpoints without MTP weights build their two
//! packs and skip the MTP payload even when config.json lists an MTP layer.
//!
//! Mirrors `zig/src/families/flashnext/pack_text_only_test.zig:168` (the
//! second walk, the top-level 4-bit g64 fixture, is already mirrored by
//! `tests/build.rs`). Labelled adaptations: the header is padded to 4-byte
//! alignment and the synthetic checkpoint is written under a PID-unique temp
//! directory; no fixture files are copied.

use tensorfold_flashnext::pack;
use tensorfold_safetensors::SafeTensors;

const BF16_ONE: u16 = 0x3F80;
const BF16_HALF: u16 = 0x3F00;

struct Entries(Vec<(String, String, Vec<usize>, Vec<u8>)>);

impl Entries {
    fn new() -> Entries {
        Entries(Vec::new())
    }

    fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: Vec<u8>) {
        self.0
            .push((name.to_string(), dtype.to_string(), shape.to_vec(), bytes));
    }

    fn encode(&self) -> Vec<u8> {
        let mut header = String::from("{");
        let mut at = 0usize;
        for (i, (name, dtype, shape, data)) in self.0.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let end = at + data.len();
            header.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{},{}]}}",
                name.replace('\\', "\\\\").replace('"', "\\\""),
                dtype,
                shape,
                at,
                end
            ));
            at = end;
        }
        header.push('}');
        while (8 + header.len()) % 4 != 0 {
            header.push(' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for (_, _, _, data) in &self.0 {
            out.extend_from_slice(data);
        }
        out
    }
}

fn u16s(count: usize, value: u16) -> Vec<u8> {
    (0..count).flat_map(|_| value.to_le_bytes()).collect()
}

fn u32s(count: usize, value: u32) -> Vec<u8> {
    (0..count).flat_map(|_| value.to_le_bytes()).collect()
}

/// Upstream `pack_text_only_test.zig:14 q8`: 8-bit/group-64 rows of 16 words.
fn q8(entries: &mut Entries, name: &str, rows: usize, base: u32) {
    let words: Vec<u8> = (0..rows * 16)
        .flat_map(|i| (base + i as u32).to_le_bytes())
        .collect();
    entries.add(&format!("{name}.weight"), "U32", &[rows, 16], words);
    entries.add(
        &format!("{name}.scales"),
        "BF16",
        &[rows, 1],
        u16s(rows, BF16_ONE),
    );
    entries.add(&format!("{name}.biases"), "BF16", &[rows, 1], u16s(rows, 0));
}

/// Upstream `pack_text_only_test.zig:24 hc8`.
fn hc8(entries: &mut Entries, stem: &str, base: u32, inject: bool) {
    q8(entries, &format!("{stem}.input_mix_weight_down"), 64, base);
    if inject {
        q8(
            entries,
            &format!("{stem}.block_inject_weight"),
            64,
            base + 100_000,
        );
    }
    entries.add(
        &format!("{stem}.hc_norm.weight"),
        "BF16",
        &[64],
        u16s(64, BF16_ONE),
    );
    q8(
        entries,
        &format!("{stem}.input_mix_weight_up"),
        64,
        base + 200_000,
    );
}

const CONFIG_JSON: &str = r#"{
  "model_type": "qwen4_moe",
  "hidden_size": 64,
  "num_attention_heads": 2,
  "head_dim": 8,
  "vocab_size": 128,
  "num_hidden_layers": 2,
  "rms_norm_eps": 1e-6,
  "num_key_value_heads": 1,
  "linear_num_key_heads": 1,
  "linear_key_head_dim": 8,
  "linear_num_value_heads": 1,
  "linear_value_head_dim": 64,
  "linear_conv_kernel_dim": 4,
  "num_experts": 4,
  "num_experts_per_tok": 1,
  "moe_intermediate_size": 16,
  "shared_expert_intermediate_size": 16,
  "hc_count": 1,
  "hc_lowrank": 64,
  "indexer_n_heads": 2,
  "indexer_head_dim": 16,
  "ngram_size": 3,
  "heads_per_ngram": 1,
  "split_ngram_parts": 16,
  "ple_embed_dim": 8,
  "ple_layer_ids": [2],
  "layer_types": ["linear_attention", "full_attention"],
  "quantization": {"bits": 8, "group_size": 64, "quant_method": "mlx"},
  "mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"]}
}"#;

fn write_text_only_checkpoint(dir: &std::path::Path) {
    std::fs::create_dir_all(dir).unwrap();
    let mut entries = Entries::new();
    for i in 0..2usize {
        let stem = format!("language_model.model.layers.{i}");
        let layer_base = 1_000_000 + i as u32 * 500_000;
        hc8(
            &mut entries,
            &format!("{stem}.attn_hyper_connection"),
            layer_base,
            true,
        );
        hc8(
            &mut entries,
            &format!("{stem}.mlp_hyper_connection"),
            layer_base + 300_000,
            true,
        );
        q8(&mut entries, &format!("{stem}.mlp.gate"), 4, 2_000_000);
        q8(
            &mut entries,
            &format!("{stem}.mlp.shared_expert_gate"),
            1,
            2_100_000,
        );
    }
    {
        let stem = "language_model.model.layers.0.linear_attn";
        q8(&mut entries, &format!("{stem}.in_proj_qkv"), 24, 3_000_000);
        q8(&mut entries, &format!("{stem}.in_proj_z"), 4, 3_100_000);
        q8(&mut entries, &format!("{stem}.in_proj_b"), 2, 3_200_000);
        q8(&mut entries, &format!("{stem}.in_proj_a"), 2, 3_300_000);
        q8(&mut entries, &format!("{stem}.out_proj"), 64, 3_400_000);
        entries.add(
            &format!("{stem}.conv1d.weight"),
            "BF16",
            &[64, 4, 1],
            u16s(64 * 4, BF16_HALF),
        );
        entries.add(
            &format!("{stem}.A_log"),
            "F32",
            &[8],
            u32s(8, 2.0f32.to_bits()),
        );
        entries.add(
            &format!("{stem}.dt_bias"),
            "F32",
            &[8],
            u32s(8, 1.5f32.to_bits()),
        );
        entries.add(
            &format!("{stem}.norm.weight"),
            "BF16",
            &[64],
            u16s(64, BF16_ONE),
        );
    }
    {
        let stem = "language_model.model.layers.1";
        q8(
            &mut entries,
            &format!("{stem}.self_attn.q_proj"),
            64,
            4_000_000,
        );
        q8(
            &mut entries,
            &format!("{stem}.self_attn.k_proj"),
            8,
            4_100_000,
        );
        q8(
            &mut entries,
            &format!("{stem}.self_attn.v_proj"),
            8,
            4_200_000,
        );
        q8(
            &mut entries,
            &format!("{stem}.self_attn.indexer.index_qk_proj"),
            48,
            4_300_000,
        );
        q8(
            &mut entries,
            &format!("{stem}.self_attn.o_proj"),
            64,
            4_400_000,
        );
        for n in ["q_norm", "k_norm"] {
            entries.add(
                &format!("{stem}.self_attn.{n}.weight"),
                "BF16",
                &[8],
                u16s(8, BF16_ONE),
            );
        }
        for n in ["q_layernorm", "k_layernorm"] {
            entries.add(
                &format!("{stem}.self_attn.indexer.{n}.weight"),
                "BF16",
                &[16],
                u16s(16, BF16_ONE),
            );
        }
        let ple = "language_model.model.layers.1.ple";
        q8(&mut entries, &format!("{ple}.key_proj"), 64, 5_000_000);
        q8(&mut entries, &format!("{ple}.value_proj"), 64, 5_100_000);
        for n in ["norm_key", "norm_query", "norm_conv"] {
            entries.add(
                &format!("{ple}.{n}.weight"),
                "BF16",
                &[64],
                u16s(64, BF16_ONE),
            );
        }
        entries.add(
            &format!("{ple}.conv1d.weight"),
            "BF16",
            &[64, 4, 1],
            u16s(64 * 4, BF16_HALF),
        );
        for s in 0..16usize {
            entries.add(
                &format!("{ple}.ple_embedding.ngram_embedding.shard_{s}.weight"),
                "BF16",
                &[s + 1, 4],
                u16s((s + 1) * 4, BF16_HALF),
            );
        }
    }
    hc8(
        &mut entries,
        "language_model.model.hyper_connection_mixer",
        6_000_000,
        false,
    );
    q8(&mut entries, "language_model.lm_head", 128, 7_000_000);
    q8(
        &mut entries,
        "language_model.model.embed_tokens",
        128,
        7_500_000,
    );

    let weight_map: serde_json::Map<String, serde_json::Value> = entries
        .0
        .iter()
        .map(|(name, _, _, _)| {
            (
                name.clone(),
                serde_json::Value::String("model-00001-of-00001.safetensors".into()),
            )
        })
        .collect();
    let index = serde_json::json!({
        "weight_map": weight_map,
        "metadata": {"total_size": 1}
    });
    std::fs::write(dir.join("config.json"), CONFIG_JSON).unwrap();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_string(&index).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("model-00001-of-00001.safetensors"),
        entries.encode(),
    )
    .unwrap();
}

/// Mirrors `pack_text_only_test.zig:168` test "text-only 8b/g64 checkpoint
/// without MTP weights builds two packs and skips MTP tensors".
#[test]
fn text_only_8b_g64_checkpoint_without_mtp_weights_builds_two_packs_and_skips_mtp_tensors() {
    let root = std::env::temp_dir().join(format!("flash-pack-text-only-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let model = root.join("model");
    let out = root.join("out");
    write_text_only_checkpoint(&model);
    std::fs::write(root.join("vocab.txt"), "0\n1\n2\n").unwrap();
    std::fs::create_dir_all(&out).unwrap();
    let vocab = root.join("vocab.txt");
    let report = pack::build(&model, &out, Some(vocab.to_str().unwrap())).unwrap();
    assert_eq!(0, report.mtp_mlx_tensors);
    assert_eq!(0, report.draft_ids);
    assert!(!out.join("pack_mtp_mlx.safetensors").exists());

    let dec_bytes = std::fs::read(out.join("pack.safetensors")).unwrap();
    let dec = SafeTensors::parse(&dec_bytes).unwrap();
    assert!(dec.get("L0.moe.router").is_some());
    assert!(dec.get("mtp.draft_ids").is_none());
    assert!(dec.get("mtp.ahc.scale").is_none());

    let mlx_bytes = std::fs::read(out.join("pack_mlx.safetensors")).unwrap();
    let mlx = SafeTensors::parse(&mlx_bytes).unwrap();
    assert!(mlx.get("L0.gdn.in.parts").is_some());

    let _ = std::fs::remove_dir_all(&root);
}

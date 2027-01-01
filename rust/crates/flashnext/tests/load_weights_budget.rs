//! The metadata payload budget bounds actual pack payloads, including the
//! optional gathered draft vocabulary.
//!
//! Port of `zig/src/families/flashnext/load_weights_test.zig` (69 lines):
//! both metadata-payload-budget walks build a synthetic checkpoint in a
//! temporary directory, read the production `load_weights::read` inventory,
//! run the production `pack::build` builder, and sum the safetensors payload
//! spans of the emitted packs. The synthetic checkpoint writers are the
//! ported `pack_test.zig` fixture (`writeCheckpoint`) and the top-level
//! 4-bit fixture from `pack_text_only_test.zig` (`writeTopLevel4Bit`).

use tensorfold_flashnext::load_weights;
use tensorfold_flashnext::pack;
use tensorfold_safetensors::SafeTensors;

/// The two synthetic checkpoint builders live here because integration test
/// files are separate crates; `write_checkpoint` mirrors the fixture already
/// used by `tests/pack.rs`/`tests/pack_source.rs` (upstream `pack_test.zig`).
mod fixture {
    pub struct Spec {
        pub name: String,
        pub dtype: &'static str,
        pub shape: Vec<usize>,
        pub bytes: Vec<u8>,
    }

    const BF16_ONE: u16 = 0x3F80; // 1.0
    const BF16_HALF: u16 = 0x3F00; // 0.5
    const BF16_ONE_AND_A_QUARTER: u16 = 0x3FA0; // 1.25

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
        list.push(Spec {
            name: format!("{name}.weight"),
            dtype: "U32",
            shape: vec![rows, 6],
            bytes: words,
        });
        list.push(Spec {
            name: format!("{name}.scales"),
            dtype: "BF16",
            shape: vec![rows, 1],
            bytes: s,
        });
        list.push(Spec {
            name: format!("{name}.biases"),
            dtype: "BF16",
            shape: vec![rows, 1],
            bytes: b,
        });
    }

    fn hc_specs(
        list: &mut Vec<Spec>,
        stem: &str,
        base: u32,
        inject: bool,
        down_scale: u16,
        inject_scale: u16,
    ) {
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
        list.push(Spec {
            name: format!("{stem}.hc_norm.weight"),
            dtype: "BF16",
            shape: vec![32],
            bytes: norm,
        });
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
        let mut words = [0u32; 6];
        words[0] = 0xC00000C0;
        words[1] = 0x0000000F;
        words[2] = 0x00000300;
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
            bytes: BF16_ONE.to_le_bytes().to_vec(),
        });
        list.push(Spec {
            name: format!("{stem}.mlp.shared_expert_gate.biases"),
            dtype: "BF16",
            shape: vec![1, 1],
            bytes: 0u16.to_le_bytes().to_vec(),
        });
    }

    pub const CONFIG_JSON: &str = r#"{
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

    /// Upstream `pack_test.zig:72  writeCheckpoint`: the synthetic GDN then
    /// attention checkpoint, every quantized K 32 so stacks land on the lane
    /// width.
    pub fn write_checkpoint(dir: &std::path::Path) {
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
            let stem = "language_model.model.layers.0.linear_attn";
            qspecs(
                &mut list,
                format!("{stem}.in_proj_qkv"),
                24,
                1_000_000,
                0x3C00,
                0x3B00,
            );
            qspecs(
                &mut list,
                format!("{stem}.in_proj_z"),
                4,
                1_100_000,
                0x3D00,
                0x3C00,
            );
            qspecs(
                &mut list,
                format!("{stem}.in_proj_b"),
                2,
                1_200_000,
                0x3E00,
                0x3D00,
            );
            qspecs(
                &mut list,
                format!("{stem}.in_proj_a"),
                2,
                1_300_000,
                0x3F00,
                0x3E00,
            );
            qspecs(
                &mut list,
                format!("{stem}.out_proj"),
                32,
                1_400_000,
                0x3C00,
                0x3B00,
            );
            let conv: Vec<u8> = (0..32 * 4).flat_map(|_| BF16_HALF.to_le_bytes()).collect();
            list.push(Spec {
                name: format!("{stem}.conv1d.weight"),
                dtype: "BF16",
                shape: vec![32, 4, 1],
                bytes: conv,
            });
            let alog: Vec<u8> = (0..8)
                .flat_map(|i| (2.0f32 + i as f32).to_bits().to_le_bytes())
                .collect();
            list.push(Spec {
                name: format!("{stem}.A_log"),
                dtype: "F32",
                shape: vec![8],
                bytes: alog,
            });
            let dt: Vec<u8> = (0..8)
                .flat_map(|i| (1.5f32 + i as f32).to_bits().to_le_bytes())
                .collect();
            list.push(Spec {
                name: format!("{stem}.dt_bias"),
                dtype: "F32",
                shape: vec![8],
                bytes: dt,
            });
            let norm: Vec<u8> = (0..32).flat_map(|_| BF16_ONE.to_le_bytes()).collect();
            list.push(Spec {
                name: format!("{stem}.norm.weight"),
                dtype: "BF16",
                shape: vec![32],
                bytes: norm,
            });
        }
        {
            let stem = "language_model.model.layers.1";
            qspecs(
                &mut list,
                format!("{stem}.self_attn.q_proj"),
                32,
                5_000_000,
                0x3C00,
                0x3B00,
            );
            qspecs(
                &mut list,
                format!("{stem}.self_attn.k_proj"),
                8,
                5_100_000,
                0x3D00,
                0x3C00,
            );
            qspecs(
                &mut list,
                format!("{stem}.self_attn.v_proj"),
                8,
                5_200_000,
                0x3E00,
                0x3D00,
            );
            qspecs(
                &mut list,
                format!("{stem}.self_attn.indexer.index_qk_proj"),
                48,
                5_300_000,
                0x3F00,
                0x3E00,
            );
            qspecs(
                &mut list,
                format!("{stem}.self_attn.o_proj"),
                32,
                5_400_000,
                0x3C00,
                0x3B00,
            );
            for n in ["q_norm", "k_norm"] {
                let norm: Vec<u8> = (0..8)
                    .flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes())
                    .collect();
                list.push(Spec {
                    name: format!("{stem}.self_attn.{n}.weight"),
                    dtype: "BF16",
                    shape: vec![8],
                    bytes: norm,
                });
            }
            for n in ["q_layernorm", "k_layernorm"] {
                let norm: Vec<u8> = (0..16)
                    .flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes())
                    .collect();
                list.push(Spec {
                    name: format!("{stem}.self_attn.indexer.{n}.weight"),
                    dtype: "BF16",
                    shape: vec![16],
                    bytes: norm,
                });
            }
            let ple = format!("{stem}.ple");
            qspecs(
                &mut list,
                format!("{ple}.key_proj"),
                32,
                7_000_000,
                0x3C00,
                0x3B00,
            );
            qspecs(
                &mut list,
                format!("{ple}.value_proj"),
                32,
                7_100_000,
                0x3D00,
                0x3C00,
            );
            for n in ["norm_key", "norm_query", "norm_conv"] {
                let norm: Vec<u8> = (0..32)
                    .flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes())
                    .collect();
                list.push(Spec {
                    name: format!("{ple}.{n}.weight"),
                    dtype: "BF16",
                    shape: vec![32],
                    bytes: norm,
                });
            }
            let pconv: Vec<u8> = (0..32 * 4).flat_map(|_| BF16_HALF.to_le_bytes()).collect();
            list.push(Spec {
                name: format!("{ple}.conv1d.weight"),
                dtype: "BF16",
                shape: vec![32, 4, 1],
                bytes: pconv,
            });
            for s in 0..16 {
                let rows = s + 1;
                let emb: Vec<u8> = (0..rows * 4)
                    .flat_map(|_| BF16_HALF.to_le_bytes())
                    .collect();
                list.push(Spec {
                    name: format!("{ple}.ple_embedding.ngram_embedding.shard_{s}.weight"),
                    dtype: "BF16",
                    shape: vec![rows, 4],
                    bytes: emb,
                });
            }
        }
        hc_specs(
            &mut list,
            "language_model.model.hyper_connection_mixer",
            8_000_000,
            false,
            0x3C00,
            0x3400,
        );
        list.push(Spec {
            name: "model.visual.patch_embed.proj.weight".into(),
            dtype: "BF16",
            shape: vec![1, 1, 1, 1, 1],
            bytes: vec![0, 0],
        });
        qspecs(
            &mut list,
            "language_model.lm_head".to_string(),
            128,
            500_000,
            0x3C00,
            0x3B00,
        );
        qspecs(
            &mut list,
            "language_model.model.embed_tokens".to_string(),
            128,
            600_000,
            0x3C00,
            0x3B00,
        );
        let mtp = "language_model.mtp";
        hc_specs(
            &mut list,
            &format!("{mtp}.layers.0.attn_hyper_connection"),
            13_000_000,
            true,
            0x3C00,
            0x3400,
        );
        hc_specs(
            &mut list,
            &format!("{mtp}.layers.0.mlp_hyper_connection"),
            13_500_000,
            true,
            0x3C00,
            0x3400,
        );
        gate_specs(&mut list, &format!("{mtp}.layers.0"), 0x3F80);
        qspecs(
            &mut list,
            format!("{mtp}.layers.0.self_attn.q_proj"),
            32,
            15_000_000,
            0x3C00,
            0x3B00,
        );
        qspecs(
            &mut list,
            format!("{mtp}.layers.0.self_attn.k_proj"),
            8,
            15_100_000,
            0x3D00,
            0x3C00,
        );
        qspecs(
            &mut list,
            format!("{mtp}.layers.0.self_attn.v_proj"),
            8,
            15_200_000,
            0x3E00,
            0x3D00,
        );
        qspecs(
            &mut list,
            format!("{mtp}.layers.0.self_attn.indexer.index_qk_proj"),
            48,
            15_300_000,
            0x3F00,
            0x3E00,
        );
        qspecs(
            &mut list,
            format!("{mtp}.layers.0.self_attn.o_proj"),
            32,
            15_400_000,
            0x3C00,
            0x3B00,
        );
        for n in ["q_norm", "k_norm"] {
            let norm: Vec<u8> = (0..8)
                .flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes())
                .collect();
            list.push(Spec {
                name: format!("{mtp}.layers.0.self_attn.{n}.weight"),
                dtype: "BF16",
                shape: vec![8],
                bytes: norm,
            });
        }
        for n in ["q_layernorm", "k_layernorm"] {
            let norm: Vec<u8> = (0..16)
                .flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes())
                .collect();
            list.push(Spec {
                name: format!("{mtp}.layers.0.self_attn.indexer.{n}.weight"),
                dtype: "BF16",
                shape: vec![16],
                bytes: norm,
            });
        }
        hc_specs(
            &mut list,
            &format!("{mtp}.hyper_connection_mixer"),
            18_000_000,
            false,
            0x3C00,
            0x3400,
        );
        qspecs(
            &mut list,
            format!("{mtp}.fc_embedding"),
            32,
            16_000_000,
            0x3C00,
            0x3B00,
        );
        qspecs(
            &mut list,
            format!("{mtp}.fc_hidden"),
            32,
            16_100_000,
            0x3D00,
            0x3C00,
        );
        for n in ["pre_fc_norm_embedding", "pre_fc_norm_hidden"] {
            let norm: Vec<u8> = (0..32)
                .flat_map(|_| BF16_ONE_AND_A_QUARTER.to_le_bytes())
                .collect();
            list.push(Spec {
                name: format!("{mtp}.{n}.weight"),
                dtype: "BF16",
                shape: vec![32],
                bytes: norm,
            });
        }
        let (header, index) = wide_header_and_index(&list, "model.safetensors");
        write_shard(dir, "model.safetensors", &header, &list);
        std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        std::fs::write(dir.join("config.json"), CONFIG_JSON).unwrap();
    }

    fn wide_header_and_index(list: &[Spec], shard: &str) -> (String, String) {
        let mut header = String::from("{");
        let mut at = 0u64;
        let mut index = String::from("{\"weight_map\":{");
        for (i, s) in list.iter().enumerate() {
            if i > 0 {
                header.push(',');
                index.push(',');
            }
            header.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[",
                s.name, s.dtype
            ));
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
            index.push_str(&format!("\"{}\":\"{shard}\"", s.name));
        }
        header.push('}');
        index.push_str("}}");
        (header, index)
    }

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

    fn q4(list: &mut Vec<Spec>, name: &str, rows: usize, cols: usize, base: u32) {
        let kw = cols / 8;
        let kg = cols / 64;
        let words: Vec<u8> = (0..rows * kw)
            .flat_map(|i| (base + i as u32).to_le_bytes())
            .collect();
        let s: Vec<u8> = (0..rows * kg)
            .flat_map(|i| (0x3c00u16 + i as u16).to_le_bytes())
            .collect();
        let b: Vec<u8> = (0..rows * kg)
            .flat_map(|i| (0x3400u16 + i as u16).to_le_bytes())
            .collect();
        list.push(Spec {
            name: format!("{name}.weight"),
            dtype: "U32",
            shape: vec![rows, kw],
            bytes: words,
        });
        list.push(Spec {
            name: format!("{name}.scales"),
            dtype: "BF16",
            shape: vec![rows, kg],
            bytes: s,
        });
        list.push(Spec {
            name: format!("{name}.biases"),
            dtype: "BF16",
            shape: vec![rows, kg],
            bytes: b,
        });
    }

    fn hc4_fused(list: &mut Vec<Spec>, stem: &str, down_rows: usize, base: u32) {
        q4(
            list,
            &format!("{stem}.input_mix_weight_down"),
            down_rows,
            256,
            base,
        );
        let norm: Vec<u8> = (0..256).flat_map(|_| BF16_ONE.to_le_bytes()).collect();
        list.push(Spec {
            name: format!("{stem}.hc_norm.weight"),
            dtype: "BF16",
            shape: vec![256],
            bytes: norm,
        });
        q4(
            list,
            &format!("{stem}.input_mix_weight_up"),
            256,
            64,
            base + 200_000,
        );
    }

    const TOP_LEVEL_4BIT_CONFIG: &str = r#"{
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
  "moe_intermediate_size": 64,
  "shared_expert_intermediate_size": 64,
  "hc_count": 4,
  "hc_lowrank": 64,
  "indexer_n_heads": 2,
  "indexer_head_dim": 16,
  "ngram_size": 3,
  "heads_per_ngram": 8,
  "ngram_vocab_size_base": 10,
  "split_ngram_parts": 128,
  "ple_embed_dim": 1024,
  "ple_layer_ids": [2],
  "layer_types": ["linear_attention", "full_attention"],
  "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
  "mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"]}
}"#;

    /// Upstream `pack_text_only_test.zig:251  writeTopLevel4Bit`.
    pub fn write_top_level_4bit(
        dir: &std::path::Path,
        fused_down_rows: usize,
        bad_prime_head: Option<usize>,
    ) {
        const PRIMES: [usize; 16] = [
            11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
        ];
        std::fs::create_dir_all(dir).unwrap();
        let mut list: Vec<Spec> = Vec::new();
        for i in 0..2 {
            let stem = format!("model.layers.{i}");
            hc4_fused(
                &mut list,
                &format!("{stem}.attn_hyper_connection"),
                fused_down_rows,
                1_000_000 + i as u32 * 500_000,
            );
            hc4_fused(
                &mut list,
                &format!("{stem}.mlp_hyper_connection"),
                fused_down_rows,
                1_300_000 + i as u32 * 500_000,
            );
            let gate: Vec<u8> = (0..4 * 64).flat_map(|_| BF16_HALF.to_le_bytes()).collect();
            list.push(Spec {
                name: format!("{stem}.mlp.gate.weight"),
                dtype: "BF16",
                shape: vec![4, 64],
                bytes: gate,
            });
            q4(
                &mut list,
                &format!("{stem}.mlp.shared_expert_gate"),
                1,
                64,
                2_100_000,
            );
        }
        {
            let stem = "model.layers.0.linear_attn";
            q4(&mut list, &format!("{stem}.in_proj_qkv"), 24, 64, 3_000_000);
            q4(&mut list, &format!("{stem}.in_proj_z"), 4, 64, 3_100_000);
            q4(&mut list, &format!("{stem}.in_proj_b"), 2, 64, 3_200_000);
            q4(&mut list, &format!("{stem}.in_proj_a"), 2, 64, 3_300_000);
            q4(&mut list, &format!("{stem}.out_proj"), 64, 64, 3_400_000);
            let conv: Vec<u8> = (0..64 * 4).flat_map(|_| BF16_HALF.to_le_bytes()).collect();
            list.push(Spec {
                name: format!("{stem}.conv1d.weight"),
                dtype: "BF16",
                shape: vec![64, 4, 1],
                bytes: conv,
            });
            let alog: Vec<u8> = (0..8).flat_map(|_| BF16_ONE.to_le_bytes()).collect();
            list.push(Spec {
                name: format!("{stem}.A_log"),
                dtype: "BF16",
                shape: vec![8],
                bytes: alog,
            });
            let dt: Vec<u8> = (0..8).flat_map(|_| BF16_HALF.to_le_bytes()).collect();
            list.push(Spec {
                name: format!("{stem}.dt_bias"),
                dtype: "BF16",
                shape: vec![8],
                bytes: dt,
            });
            let norm: Vec<u8> = (0..64).flat_map(|_| BF16_ONE.to_le_bytes()).collect();
            list.push(Spec {
                name: format!("{stem}.norm.weight"),
                dtype: "BF16",
                shape: vec![64],
                bytes: norm,
            });
        }
        {
            let stem = "model.layers.1";
            q4(
                &mut list,
                &format!("{stem}.self_attn.q_proj"),
                64,
                64,
                4_000_000,
            );
            q4(
                &mut list,
                &format!("{stem}.self_attn.k_proj"),
                8,
                64,
                4_100_000,
            );
            q4(
                &mut list,
                &format!("{stem}.self_attn.v_proj"),
                8,
                64,
                4_200_000,
            );
            q4(
                &mut list,
                &format!("{stem}.self_attn.indexer.index_qk_proj"),
                48,
                64,
                4_300_000,
            );
            q4(
                &mut list,
                &format!("{stem}.self_attn.o_proj"),
                64,
                64,
                4_400_000,
            );
            for n in ["q_norm", "k_norm"] {
                let norm: Vec<u8> = (0..8).flat_map(|_| BF16_ONE.to_le_bytes()).collect();
                list.push(Spec {
                    name: format!("{stem}.self_attn.{n}.weight"),
                    dtype: "BF16",
                    shape: vec![8],
                    bytes: norm,
                });
            }
            for n in ["q_layernorm", "k_layernorm"] {
                let norm: Vec<u8> = (0..16).flat_map(|_| BF16_ONE.to_le_bytes()).collect();
                list.push(Spec {
                    name: format!("{stem}.self_attn.indexer.{n}.weight"),
                    dtype: "BF16",
                    shape: vec![16],
                    bytes: norm,
                });
            }
            let ple = "model.layers.1.ple";
            q4(&mut list, &format!("{ple}.key_proj"), 256, 64, 5_000_000);
            q4(&mut list, &format!("{ple}.value_proj"), 64, 64, 5_100_000);
            for n in ["norm_key", "norm_query", "norm_conv"] {
                let norm: Vec<u8> = (0..256).flat_map(|_| BF16_ONE.to_le_bytes()).collect();
                list.push(Spec {
                    name: format!("{ple}.{n}.weight"),
                    dtype: "BF16",
                    shape: vec![256],
                    bytes: norm,
                });
            }
            let pconv: Vec<u8> = (0..256 * 4).flat_map(|_| BF16_HALF.to_le_bytes()).collect();
            list.push(Spec {
                name: format!("{ple}.conv1d.weight"),
                dtype: "BF16",
                shape: vec![256, 4, 1],
                bytes: pconv,
            });
            for (h, rows_h) in PRIMES.iter().enumerate() {
                let rows = if bad_prime_head == Some(h) {
                    rows_h + 1
                } else {
                    *rows_h
                };
                q4(
                    &mut list,
                    &format!("{ple}.ple_embedding.ngram_embedding.{h}"),
                    rows,
                    64,
                    5_500_000 + h as u32 * 1000,
                );
            }
        }
        hc4_fused(&mut list, "model.hyper_connection_mixer", 64, 6_000_000);
        q4(&mut list, "lm_head", 128, 64, 7_000_000);
        q4(&mut list, "model.embed_tokens", 128, 64, 7_500_000);
        // Vision tensors under model.vision_tower.* (including rank-5) must
        // be ignored during text pack construction.
        let vbytes: Vec<u8> = (0..2 * 2 * 2 * 2 * 2)
            .flat_map(|_| BF16_HALF.to_le_bytes())
            .collect();
        list.push(Spec {
            name: "model.vision_tower.patch_embed.proj.weight".into(),
            dtype: "BF16",
            shape: vec![2, 2, 2, 2, 2],
            bytes: vbytes,
        });
        let (header, index) = wide_header_and_index(&list, "model-00001-of-00001.safetensors");
        write_shard(dir, "model-00001-of-00001.safetensors", &header, &list);
        std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        std::fs::write(dir.join("config.json"), TOP_LEVEL_4BIT_CONFIG).unwrap();
    }
}

/// Sum the safetensors payload spans (`end - begin`) of the named packs.
fn payload_bytes(out: &std::path::Path, names: &[&str]) -> u64 {
    let mut payload = 0u64;
    for name in names {
        let bytes = std::fs::read(out.join(name)).unwrap();
        let st = SafeTensors::parse(&bytes).unwrap();
        for (_, e) in st.entries() {
            payload += (e.end - e.start) as u64;
        }
    }
    payload
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("fz-load-weights-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// Upstream `load_weights_test.zig:9`: the real pack builder stays inside the
/// metadata payload budget for both the headless build and the gathered
/// draft-vocabulary build.
#[test]
fn the_real_pack_builder_stays_inside_the_metadata_payload_budget() {
    let dir = temp_dir("budget");
    let model = dir.join("model");
    let out = dir.join("out");
    fixture::write_checkpoint(&model);
    std::fs::create_dir_all(&out).unwrap();
    let vocab_path = dir.join("draft.txt");
    std::fs::write(&vocab_path, "0 1 2 3").unwrap();
    let vocab = vocab_path.to_str().unwrap();
    let inventory = load_weights::read(&model).unwrap();
    for draft in [None, Some(vocab)] {
        pack::build(&model, &out, draft).unwrap();
        let payload = payload_bytes(
            &out,
            &[
                "pack.safetensors",
                "pack_mlx.safetensors",
                "pack_mtp_mlx.safetensors",
            ],
        );
        assert!(inventory.source > 0);
        assert!(payload <= inventory.resident().unwrap());
        assert!(inventory.building().unwrap() >= inventory.resident().unwrap());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Upstream `load_weights_test.zig:39`: the top-level 4-bit pack builder
/// stays inside its metadata payload budget.
#[test]
fn the_top_level_4_bit_pack_builder_stays_inside_its_metadata_payload_budget() {
    let dir = temp_dir("budget-4bit");
    let model = dir.join("model");
    let out = dir.join("out");
    fixture::write_top_level_4bit(&model, 68, None);
    std::fs::create_dir_all(&out).unwrap();
    let inventory = load_weights::read(&model).unwrap();
    pack::build(&model, &out, None).unwrap();
    let payload = payload_bytes(&out, &["pack.safetensors", "pack_mlx.safetensors"]);
    assert!(inventory.source > 0);
    assert!(inventory.raw > 0);
    assert!(inventory.ple > 0);
    assert!(payload <= inventory.resident().unwrap());
    assert!(inventory.building().unwrap() >= inventory.resident().unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

//! A reader accepts a pack from the checkpoint beside it and refuses a
//! different or unmarked pack; the pack cache is ready only complete and
//! matching.
//!
//! Port of `zig/src/families/flashnext/pack_source_test.zig` (167 lines) —
//! the fixture generator rides tests/pack.rs's shared builder, re-created
//! here as a small module the integration test can call.

use tensorfold_flashnext::pack;
use tensorfold_flashnext::pack_io;

/// The synthetic checkpoint (the same fixture tests/pack.rs builds; the two
/// integration tests share the shape through this one copy).
mod fixture {
    pub struct Spec {
        pub name: String,
        pub dtype: &'static str,
        pub shape: Vec<usize>,
        pub bytes: Vec<u8>,
    }

    fn qspecs(list: &mut Vec<Spec>, name: String, rows: usize, base: u32, scale_base: u16, bias_base: u16) {
        let words: Vec<u8> = (0..rows * 6).flat_map(|i| (base + i as u32).to_le_bytes()).collect();
        let s: Vec<u8> = (0..rows).flat_map(|j| (scale_base + (j % 256) as u16).to_le_bytes()).collect();
        let b: Vec<u8> = (0..rows).flat_map(|j| (bias_base + (j % 256) as u16).to_le_bytes()).collect();
        list.push(Spec { name: format!("{name}.weight"), dtype: "U32", shape: vec![rows, 6], bytes: words });
        list.push(Spec { name: format!("{name}.scales"), dtype: "BF16", shape: vec![rows, 1], bytes: s });
        list.push(Spec { name: format!("{name}.biases"), dtype: "BF16", shape: vec![rows, 1], bytes: b });
    }

    fn hc_specs(list: &mut Vec<Spec>, stem: &str, base: u32, inject: bool, down_scale: u16, inject_scale: u16) {
        qspecs(list, format!("{stem}.input_mix_weight_down"), 32, base, down_scale, down_scale - 0x100);
        if inject {
            qspecs(list, format!("{stem}.block_inject_weight"), 32, base + 1_000_000, inject_scale, inject_scale - 0x100);
        }
        let norm: Vec<u8> = (0..32).flat_map(|_| 0x3FA0u16.to_le_bytes()).collect();
        list.push(Spec { name: format!("{stem}.hc_norm.weight"), dtype: "BF16", shape: vec![32], bytes: norm });
        qspecs(list, format!("{stem}.input_mix_weight_up"), 32, base + 2_000_000, down_scale, down_scale - 0x100);
    }

    fn gate_specs(list: &mut Vec<Spec>, stem: &str, base: u16) {
        let gate: Vec<u8> = (0..4 * 32).flat_map(|i| (base + (i % 256) as u16).to_le_bytes()).collect();
        list.push(Spec { name: format!("{stem}.mlp.gate.weight"), dtype: "BF16", shape: vec![4, 32], bytes: gate });
        let mut words = [0u32; 6];
        words[0] = 0xC00000C0;
        words[1] = 0x0000000F;
        words[2] = 0x00000300;
        let words: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        list.push(Spec { name: format!("{stem}.mlp.shared_expert_gate.weight"), dtype: "U32", shape: vec![1, 6], bytes: words });
        list.push(Spec { name: format!("{stem}.mlp.shared_expert_gate.scales"), dtype: "BF16", shape: vec![1, 1], bytes: 0x3F80u16.to_le_bytes().to_vec() });
        list.push(Spec { name: format!("{stem}.mlp.shared_expert_gate.biases"), dtype: "BF16", shape: vec![1, 1], bytes: 0u16.to_le_bytes().to_vec() });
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

    pub fn write_checkpoint(dir: &std::path::Path) {
        std::fs::create_dir_all(dir).unwrap();
        let mut list: Vec<Spec> = Vec::new();
        for i in 0..2 {
            let stem = format!("language_model.model.layers.{i}");
            hc_specs(&mut list, &format!("{stem}.attn_hyper_connection"), 3_000_000 + i as u32 * 0x1000000, true, 0x3C00, 0x3400);
            hc_specs(&mut list, &format!("{stem}.mlp_hyper_connection"), 3_500_000 + i as u32 * 0x1000000, true, 0x3C00, 0x3400);
            gate_specs(&mut list, &stem, 0x3F80);
        }
        {
            let stem = "language_model.model.layers.0.linear_attn";
            qspecs(&mut list, format!("{stem}.in_proj_qkv"), 24, 1_000_000, 0x3C00, 0x3B00);
            qspecs(&mut list, format!("{stem}.in_proj_z"), 4, 1_100_000, 0x3D00, 0x3C00);
            qspecs(&mut list, format!("{stem}.in_proj_b"), 2, 1_200_000, 0x3E00, 0x3D00);
            qspecs(&mut list, format!("{stem}.in_proj_a"), 2, 1_300_000, 0x3F00, 0x3E00);
            qspecs(&mut list, format!("{stem}.out_proj"), 32, 1_400_000, 0x3C00, 0x3B00);
            let conv: Vec<u8> = (0..32 * 4).flat_map(|_| 0x3F00u16.to_le_bytes()).collect();
            list.push(Spec { name: format!("{stem}.conv1d.weight"), dtype: "BF16", shape: vec![32, 4, 1], bytes: conv });
            let alog: Vec<u8> = (0..8).flat_map(|i| (2.0f32 + i as f32).to_bits().to_le_bytes()).collect();
            list.push(Spec { name: format!("{stem}.A_log"), dtype: "F32", shape: vec![8], bytes: alog });
            let dt: Vec<u8> = (0..8).flat_map(|i| (1.5f32 + i as f32).to_bits().to_le_bytes()).collect();
            list.push(Spec { name: format!("{stem}.dt_bias"), dtype: "F32", shape: vec![8], bytes: dt });
            let norm: Vec<u8> = (0..32).flat_map(|_| 0x3F80u16.to_le_bytes()).collect();
            list.push(Spec { name: format!("{stem}.norm.weight"), dtype: "BF16", shape: vec![32], bytes: norm });
        }
        {
            let stem = "language_model.model.layers.1";
            qspecs(&mut list, format!("{stem}.self_attn.q_proj"), 32, 5_000_000, 0x3C00, 0x3B00);
            qspecs(&mut list, format!("{stem}.self_attn.k_proj"), 8, 5_100_000, 0x3D00, 0x3C00);
            qspecs(&mut list, format!("{stem}.self_attn.v_proj"), 8, 5_200_000, 0x3E00, 0x3D00);
            qspecs(&mut list, format!("{stem}.self_attn.indexer.index_qk_proj"), 48, 5_300_000, 0x3F00, 0x3E00);
            qspecs(&mut list, format!("{stem}.self_attn.o_proj"), 32, 5_400_000, 0x3C00, 0x3B00);
            for n in ["q_norm", "k_norm"] {
                let norm: Vec<u8> = (0..8).flat_map(|_| 0x3FA0u16.to_le_bytes()).collect();
                list.push(Spec { name: format!("{stem}.self_attn.{n}.weight"), dtype: "BF16", shape: vec![8], bytes: norm });
            }
            for n in ["q_layernorm", "k_layernorm"] {
                let norm: Vec<u8> = (0..16).flat_map(|_| 0x3FA0u16.to_le_bytes()).collect();
                list.push(Spec { name: format!("{stem}.self_attn.indexer.{n}.weight"), dtype: "BF16", shape: vec![16], bytes: norm });
            }
            let ple = format!("{stem}.ple");
            qspecs(&mut list, format!("{ple}.key_proj"), 32, 7_000_000, 0x3C00, 0x3B00);
            qspecs(&mut list, format!("{ple}.value_proj"), 32, 7_100_000, 0x3D00, 0x3C00);
            for n in ["norm_key", "norm_query", "norm_conv"] {
                let norm: Vec<u8> = (0..32).flat_map(|_| 0x3FA0u16.to_le_bytes()).collect();
                list.push(Spec { name: format!("{ple}.{n}.weight"), dtype: "BF16", shape: vec![32], bytes: norm });
            }
            let pconv: Vec<u8> = (0..32 * 4).flat_map(|_| 0x3F00u16.to_le_bytes()).collect();
            list.push(Spec { name: format!("{ple}.conv1d.weight"), dtype: "BF16", shape: vec![32, 4, 1], bytes: pconv });
            for s in 0..16 {
                let rows = s + 1;
                let emb: Vec<u8> = (0..rows * 4).flat_map(|_| 0x3F00u16.to_le_bytes()).collect();
                list.push(Spec {
                    name: format!("{ple}.ple_embedding.ngram_embedding.shard_{s}.weight"),
                    dtype: "BF16",
                    shape: vec![rows, 4],
                    bytes: emb,
                });
            }
        }
        hc_specs(&mut list, "language_model.model.hyper_connection_mixer", 8_000_000, false, 0x3C00, 0x3400);
        list.push(Spec {
            name: "model.visual.patch_embed.proj.weight".into(),
            dtype: "BF16",
            shape: vec![1, 1, 1, 1, 1],
            bytes: vec![0, 0],
        });
        qspecs(&mut list, "language_model.model.embed_tokens".to_string(), 128, 400_000, 0x3C00, 0x3B00);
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
            let norm: Vec<u8> = (0..8).flat_map(|_| 0x3FA0u16.to_le_bytes()).collect();
            list.push(Spec { name: format!("{mtp}.layers.0.self_attn.{n}.weight"), dtype: "BF16", shape: vec![8], bytes: norm });
        }
        for n in ["q_layernorm", "k_layernorm"] {
            let norm: Vec<u8> = (0..16).flat_map(|_| 0x3FA0u16.to_le_bytes()).collect();
            list.push(Spec { name: format!("{mtp}.layers.0.self_attn.indexer.{n}.weight"), dtype: "BF16", shape: vec![16], bytes: norm });
        }
        hc_specs(&mut list, &format!("{mtp}.hyper_connection_mixer"), 18_000_000, false, 0x3C00, 0x3400);
        qspecs(&mut list, format!("{mtp}.fc_embedding"), 32, 16_000_000, 0x3C00, 0x3B00);
        qspecs(&mut list, format!("{mtp}.fc_hidden"), 32, 16_100_000, 0x3D00, 0x3C00);
        for n in ["pre_fc_norm_embedding", "pre_fc_norm_hidden"] {
            let norm: Vec<u8> = (0..32).flat_map(|_| 0x3FA0u16.to_le_bytes()).collect();
            list.push(Spec { name: format!("{mtp}.{n}.weight"), dtype: "BF16", shape: vec![32], bytes: norm });
        }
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
            header.push_str(&format!("],\"data_offsets\":[{},{}]}}", at, at + s.bytes.len() as u64));
            at += s.bytes.len() as u64;
            index.push_str(&format!("\"{}\":\"model.safetensors\"", s.name));
        }
        header.push('}');
        index.push_str("}}");
        let mut padded = header;
        while (8 + padded.len()) % 4 != 0 {
            padded.push(' ');
        }
        let mut image = Vec::new();
        image.extend_from_slice(&(padded.len() as u64).to_le_bytes());
        image.extend_from_slice(padded.as_bytes());
        for s in &list {
            image.extend_from_slice(&s.bytes);
        }
        std::fs::write(dir.join("model.safetensors"), image).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        std::fs::write(dir.join("config.json"), CONFIG_JSON).unwrap();
    }
}

fn build_packs(model: &std::path::Path, out: &std::path::Path) {
    fixture::write_checkpoint(model);
    std::fs::create_dir_all(out).unwrap();
    pack::build_with_cache(model, out, None, None).unwrap();
}

/// Upstream: `pack_source_test.zig:20  test "the reader accepts a pack whose identity matches the checkpoint beside it"`.
#[test]
fn the_reader_accepts_a_matching_pack() {
    let dir = std::env::temp_dir().join(format!("fz-src-accept-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (model, out) = (dir.join("model"), dir.join("out"));
    build_packs(&model, &out);
    let pack_path = out.join("pack.safetensors");
    pack_io::check_source(pack_path.to_str().unwrap(), model.to_str().unwrap()).unwrap();
    // the mapped-bytes form the engine uses agrees
    let image = std::fs::read(&pack_path).unwrap();
    let identity = pack_io::source_identity(model.to_str().unwrap()).unwrap();
    pack_io::check_source_mapped(
        &image,
        &identity,
        "pack.safetensors",
        model.to_str().unwrap(),
    )
    .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Upstream: `pack_source_test.zig:42  test "the reader refuses a pack whose checkpoint changed after the build"`.
#[test]
fn the_reader_refuses_a_changed_checkpoint() {
    let dir = std::env::temp_dir().join(format!("fz-src-changed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (model, out) = (dir.join("model"), dir.join("out"));
    build_packs(&model, &out);
    // a shard that grows after the build changes its size and header hash
    let image = std::fs::read(model.join("model.safetensors")).unwrap();
    let mut grown = image.clone();
    grown.push(b'x');
    std::fs::write(model.join("model.safetensors"), &grown).unwrap();
    let pack_path = out.join("pack.safetensors");
    assert_eq!(
        pack_io::check_source_with_cache(pack_path.to_str().unwrap(), model.to_str().unwrap(), None),
        Err(pack_io::PackError::PackSourceMismatch)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Upstream: `pack_source_test.zig:59  test "the reader refuses a pack with no recorded source and a mismatching one"`.
#[test]
fn the_reader_refuses_an_unmarked_pack_and_a_mismatch() {
    let dir = std::env::temp_dir().join(format!("fz-src-unmarked-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // A legacy dump has no source binding; it must be rebuilt from its checkpoint.
    let header = "{\"w\":{\"dtype\":\"U32\",\"shape\":[1,1],\"data_offsets\":[0,4]}}";
    let mut image = Vec::new();
    image.extend_from_slice(&(header.len() as u64).to_le_bytes());
    image.extend_from_slice(header.as_bytes());
    image.extend_from_slice(&[0, 0, 0, 0]);
    let pack_path = dir.join("pack.safetensors");
    std::fs::write(&pack_path, &image).unwrap();
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    let model_dir = dir.clone();
    assert_eq!(
        pack_io::check_source(pack_path.to_str().unwrap(), model_dir.to_str().unwrap()),
        Err(pack_io::PackError::PackHasNoSource)
    );
    // The mapped-bytes form refuses the same missing binding.
    assert_eq!(
        pack_io::check_source_mapped(
            &image,
            "index absent\n",
            "pack.safetensors",
            model_dir.to_str().unwrap()
        ),
        Err(pack_io::PackError::PackHasNoSource)
    );
    // a pack whose recorded source names another checkpoint still refuses
    let marked_json = format!(
        "{{\"__metadata__\":{{\"tf_source\":\"index {}\"}},\"w\":{{\"dtype\":\"U32\",\"shape\":[1,1],\"data_offsets\":[0,4]}}}}",
        "0".repeat(64)
    );
    let mut marked = Vec::new();
    marked.extend_from_slice(&(marked_json.len() as u64).to_le_bytes());
    marked.extend_from_slice(marked_json.as_bytes());
    marked.extend_from_slice(&[0, 0, 0, 0]);
    let marked_path = dir.join("marked.safetensors");
    std::fs::write(&marked_path, &marked).unwrap();
    assert_eq!(
        pack_io::check_source(marked_path.to_str().unwrap(), model_dir.to_str().unwrap()),
        Err(pack_io::PackError::PackSourceMismatch)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Upstream: `pack_source_test.zig:101  test "the io and mapped identity paths produce the same text"`.
#[test]
fn the_identity_paths_agree() {
    let dir = std::env::temp_dir().join(format!("fz-src-identity-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    fixture::write_checkpoint(&model);
    let through_io = pack_io::source_identity(model.to_str().unwrap()).unwrap();
    // the engine's path: mapped bytes for the index and every weight_map shard
    let index_bytes = std::fs::read(model.join("model.safetensors.index.json")).unwrap();
    let config_bytes = std::fs::read(model.join("config.json")).unwrap();
    let parsed: serde_json::Value =
        serde_json::from_str(&String::from_utf8(index_bytes.clone()).unwrap()).unwrap();
    let mut shards: Vec<pack_io::MappedShard> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for name in parsed
        .get("weight_map")
        .unwrap()
        .as_object()
        .unwrap()
        .values()
        .filter_map(|v| v.as_str())
    {
        if seen.iter().any(|n| n == name) {
            continue;
        }
        seen.push(name.to_string());
        let bytes = std::fs::read(model.join(name)).unwrap();
        shards.push(pack_io::MappedShard {
            name: name.to_string(),
            size: bytes.len() as u64,
            bytes,
            stamp: None,
            payload_sha256: None,
        });
    }
    let through_maps =
        pack_io::identity_from_mapped(Some(&index_bytes), Some(&config_bytes), &shards).unwrap();
    assert_eq!(through_io, through_maps);
    assert!(through_maps.starts_with("flashnext pack 5\nindex "));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Upstream: `pack_source_test.zig:135  test "the identity string does not depend on the shard list's order"`.
#[test]
fn the_identity_text_is_order_free() {
    let h1 = pack_io::hash_bytes(b"a");
    let h2 = pack_io::hash_bytes(b"b");
    let one = [
        pack_io::ShardId {
            name: "model-00001.safetensors".into(),
            size: 10,
            header_sha256: h1,
            ..Default::default()
        },
        pack_io::ShardId {
            name: "model-00002.safetensors".into(),
            size: 20,
            header_sha256: h2,
            ..Default::default()
        },
    ];
    let two = [one[1].clone(), one[0].clone()];
    let s1 = pack_io::identity_string_v5(Some(h1), Some(h2), &one);
    let s2 = pack_io::identity_string_v5(Some(h1), Some(h2), &two);
    assert_eq!(s1, s2);
    assert!(s1.contains("shard model-00001.safetensors 10 "));
    assert!(s1.contains("shard model-00002.safetensors 20 "));
}

/// Upstream: `pack_source_test.zig:157  test "the no-dump pack cache is ready only complete and matching, resolved from any working directory"`.
#[test]
fn the_pack_cache_readiness_pins() {
    let dir = std::env::temp_dir().join(format!("fz-src-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (model, cache) = (dir.join("model"), dir.join("cache"));
    std::fs::create_dir_all(&cache).unwrap();
    fixture::write_checkpoint(&model);
    let identity = pack_io::source_identity(model.to_str().unwrap()).unwrap();
    // an empty cache: not ready, the loader builds
    assert!(!pack_io::packs_ready(cache.to_str().unwrap(), &identity));
    // a real build into the cache: ready
    pack::build(&model, &cache, None).unwrap();
    assert!(pack_io::packs_ready(cache.to_str().unwrap(), &identity));
    // a cache interrupted between the two pack writes: not ready, the
    // loader rebuilds
    std::fs::remove_file(cache.join("pack_mlx.safetensors")).unwrap();
    assert!(!pack_io::packs_ready(cache.to_str().unwrap(), &identity));
    // an empty pack_mlx.safetensors is as bad as a missing one
    std::fs::write(cache.join("pack_mlx.safetensors"), "").unwrap();
    assert!(!pack_io::packs_ready(cache.to_str().unwrap(), &identity));
    std::fs::remove_file(cache.join("pack_mlx.safetensors")).unwrap();
    // a pack built before the checkpoint changed: not ready
    pack::build(&model, &cache, None).unwrap();
    let image = std::fs::read(model.join("model.safetensors")).unwrap();
    let mut grown = image.clone();
    grown.push(b'x');
    std::fs::write(model.join("model.safetensors"), &grown).unwrap();
    let changed = pack_io::source_identity(model.to_str().unwrap()).unwrap();
    assert!(!pack_io::packs_ready(cache.to_str().unwrap(), &changed));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Upstream: `pack_source_test.zig:185  test "a config-only change (the widths the pack is cut at) gives a new identity, so a stale pack is never reused"`.
#[test]
fn a_config_only_change_gives_a_new_identity() {
    let dir = std::env::temp_dir().join(format!("fz-src-config-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    fixture::write_checkpoint(&model);
    let before = pack_io::source_identity(model.to_str().unwrap()).unwrap();
    assert!(before.contains("\nconfig "));
    let config = std::fs::read(model.join("config.json")).unwrap();
    let mut changed = config.clone();
    changed.push(b' ');
    std::fs::write(model.join("config.json"), &changed).unwrap();
    let after = pack_io::source_identity(model.to_str().unwrap()).unwrap();
    assert_ne!(before, after);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Upstream: `pack_source_test.zig:201  test "the reader admits copied packs and real builds are identical with cold and warm digests"`.
#[test]
fn copied_packs_and_cold_warm_builds_are_identical() {
    let dir = std::env::temp_dir().join(format!("fz-src-copy-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (original, copied) = (dir.join("original"), dir.join("copied"));
    fixture::write_checkpoint(&original);
    std::fs::create_dir_all(&copied).unwrap();
    for name in ["config.json", "model.safetensors.index.json", "model.safetensors"] {
        std::fs::copy(original.join(name), copied.join(name)).unwrap();
    }
    let root = original.join("digests");
    let cold = pack_io::source_identity_with_cache(original.to_str().unwrap(), Some(&root)).unwrap();
    for name in ["cold", "warm"] {
        let out = original.join(name);
        std::fs::create_dir_all(&out).unwrap();
        pack::build_with_cache(original.as_path(), &out, None, Some(&root)).unwrap();
    }
    let rebuilt = copied.join("rebuilt");
    std::fs::create_dir_all(&rebuilt).unwrap();
    pack::build_with_cache(copied.as_path(), &rebuilt, None, Some(&root)).unwrap();
    let warm = pack_io::source_identity_with_cache(original.to_str().unwrap(), Some(&root)).unwrap();
    assert_eq!(cold, warm);
    assert_eq!(
        cold,
        pack_io::source_identity_with_cache(copied.to_str().unwrap(), Some(&root)).unwrap()
    );
    for name in ["pack.safetensors", "pack_mlx.safetensors", "pack_mtp_mlx.safetensors"] {
        let first = std::fs::read(original.join(format!("cold/{name}"))).unwrap();
        let second = std::fs::read(original.join(format!("warm/{name}"))).unwrap();
        let third = std::fs::read(copied.join(format!("rebuilt/{name}"))).unwrap();
        assert_eq!(first, second, "{name}");
        assert_eq!(first, third, "{name}");
        let path = copied.join(name);
        std::fs::write(&path, &first).unwrap();
        pack_io::check_source_with_cache(path.to_str().unwrap(), copied.to_str().unwrap(), None)
            .unwrap();
        pack_io::check_source_with_cache(
            path.to_str().unwrap(),
            original.to_str().unwrap(),
            Some(&root),
        )
        .unwrap();
        assert!(pack_io::pack_ready(path.to_str().unwrap(), &cold));
    }
    let mut data = std::fs::read(original.join("model.safetensors")).unwrap();
    let last = data.len() - 1;
    data[last] ^= 1;
    std::fs::write(original.join("model.safetensors"), &data).unwrap();
    assert_eq!(
        pack_io::check_source_with_cache(
            original
                .join("cold/pack.safetensors")
                .to_str()
                .unwrap(),
            original.to_str().unwrap(),
            Some(&root),
        ),
        Err(pack_io::PackError::DigestFileChanged)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

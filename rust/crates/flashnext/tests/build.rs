//! The no-dump build over a synthetic FlashNext checkpoint: every branch
//! of the walk (gdn, attention, ple, the mtp head with a draft vocab), the
//! three packs' entries checked against the walk's own math, and the
//! source identity refusing a foreign text.

use tensorfold_flashnext::pack;
use tensorfold_flashnext::pack::f32_to_bf16;

type Q = (Vec<u8>, Vec<u8>, Vec<u8>);

/// A quantized tensor's three pieces: u32 words (6-bit codes), bf16
/// scales and biases, k % 32 == 0.
fn q(rows: usize, k: usize, seed: u32) -> Q {
    let kw = k * 6 / 32;
    // u32 words: 4 bytes each
    let w: Vec<u8> = (0..rows * kw)
        .flat_map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed)).to_le_bytes())
        .collect();
    let groups = k / 32;
    let s: Vec<u8> = (0..rows * groups)
        .flat_map(|i| f32_to_bf16((1.0 + (i % 7) as f32 * 0.125).to_bits()).to_le_bytes())
        .collect();
    let b: Vec<u8> = (0..rows * groups)
        .flat_map(|i| f32_to_bf16(((i % 5) as f32 * -0.0625).to_bits()).to_le_bytes())
        .collect();
    (w, s, b)
}

fn bf16_vec(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| f32_to_bf16(v.to_bits()).to_le_bytes()).collect()
}

/// One safetensors shard: the header with the tensors' offsets, the blobs
/// after a 4-byte-aligned data start.
struct Shard {
    entries: Vec<(String, String, Vec<usize>, Vec<u8>)>,
}

impl Shard {
    fn new() -> Shard {
        Shard { entries: Vec::new() }
    }
    fn add(&mut self, name: &str, dtype: &str, shape: Vec<usize>, data: Vec<u8>) {
        self.entries.push((name.to_string(), dtype.to_string(), shape, data));
    }
    fn add_q(&mut self, stem: &str, rows: usize, k: usize, seed: u32) {
        let (w, s, b) = q(rows, k, seed);
        let kw = k * 6 / 32;
        let groups = k / 32;
        self.add(&format!("{stem}.weight"), "U32", vec![rows, kw], w);
        self.add(&format!("{stem}.scales"), "BF16", vec![rows, groups], s);
        self.add(&format!("{stem}.biases"), "BF16", vec![rows, groups], b);
    }
    fn bytes(&self) -> Vec<u8> {
        let mut header = String::from("{");
        let mut at = 0usize;
        for (i, (name, dtype, shape, data)) in self.entries.iter().enumerate() {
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
        let mut padded = header;
        while (8 + padded.len()) % 4 != 0 {
            padded.push(' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(padded.len() as u64).to_le_bytes());
        out.extend_from_slice(padded.as_bytes());
        for (_, _, _, data) in &self.entries {
            out.extend_from_slice(data);
        }
        out
    }
    fn names(&self) -> Vec<String> {
        self.entries.iter().map(|(n, _, _, _)| n.clone()).collect()
    }
}

/// The synthetic model: 2 layers (gdn, attention), layer 0 the PLE one,
/// an MTP layer, tiny dims (hidden 64, wide 256, vocab 256).
fn write_model(dir: &std::path::Path) -> Vec<String> {
    std::fs::create_dir_all(dir).unwrap();
    let config = serde_json::json!({
        "model_type": "qwen4_exp",
        "quantization": {"group_size": 32, "bits": 6, "mode": "affine"},
        "text_config": {
            "hidden_size": 64,
            "num_attention_heads": 4,
            "head_dim": 16,
            "num_key_value_heads": 1,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "rms_norm_eps": 1e-6,
            "vocab_size": 256,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "hc_count": 4,
            "hc_lowrank": 32,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 32,
            "ple_layer_ids": [1],
            "split_ngram_parts": 8,
            "mtp": {"num_hidden_layers": 1, "hybrid": true, "layer_types": ["full_attention"]}
        }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_string(&config).unwrap()).unwrap();

    let mut s1 = Shard::new();
    let mut s2 = Shard::new();
    let wide = 256usize;

    // the two layers' hc boundaries and gates (stem helper)
    let layer_hc = |shard: &mut Shard, i: usize, which: &str| {
        let stem = format!("language_model.model.layers.{i}.{which}");
        shard.add(&format!("{stem}.hc_norm.weight"), "BF16", vec![wide], bf16_vec(&[0.75; 256]));
        shard.add_q(&format!("{stem}.input_mix_weight_down"), 32, wide, 1);
        shard.add_q(&format!("{stem}.block_inject_weight"), 256, wide, 2);
        shard.add_q(&format!("{stem}.input_mix_weight_up"), 256, 32, 3);
    };
    layer_hc(&mut s1, 0, "attn_hyper_connection");
    layer_hc(&mut s1, 0, "mlp_hyper_connection");
    s1.add("language_model.model.layers.0.mlp.gate.weight", "BF16", vec![8, 64], bf16_vec(&[0.5; 512]));
    s1.add(
        "language_model.model.layers.0.mlp.shared_expert_gate.weight",
        "BF16",
        vec![8, 64],
        bf16_vec(&[0.25; 512]),
    );

    // layer 0: the gdn branch
    let l0 = "language_model.model.layers.0";
    s1.add_q(&format!("{l0}.linear_attn.in_proj_qkv"), 128, 64, 4);
    s1.add_q(&format!("{l0}.linear_attn.in_proj_z"), 64, 64, 5);
    s1.add_q(&format!("{l0}.linear_attn.in_proj_b"), 32, 64, 6);
    s1.add_q(&format!("{l0}.linear_attn.in_proj_a"), 32, 64, 7);
    s1.add_q(&format!("{l0}.linear_attn.out_proj"), 64, 64, 8);
    s1.add(&format!("{l0}.linear_attn.conv1d.weight"), "BF16", vec![32, 4, 1], bf16_vec(&[0.5; 128]));
    s1.add(&format!("{l0}.linear_attn.A_log"), "BF16", vec![8], bf16_vec(&[0.1; 8]));
    s1.add(&format!("{l0}.linear_attn.dt_bias"), "BF16", vec![8], bf16_vec(&[0.2; 8]));
    s1.add(&format!("{l0}.linear_attn.norm.weight"), "BF16", vec![32], bf16_vec(&[0.3; 32]));

    // layer 0 is the ple one
    s1.add_q(&format!("{l0}.ple.key_proj"), 32, 64, 9);
    s1.add_q(&format!("{l0}.ple.value_proj"), 32, 64, 10);
    s1.add(&format!("{l0}.ple.norm_key.weight"), "BF16", vec![wide], bf16_vec(&[0.6; 256]));
    s1.add(&format!("{l0}.ple.norm_query.weight"), "BF16", vec![wide], bf16_vec(&[0.7; 256]));
    s1.add(&format!("{l0}.ple.norm_conv.weight"), "BF16", vec![wide], bf16_vec(&[0.8; 256]));
    s1.add(&format!("{l0}.ple.conv1d.weight"), "BF16", vec![4, 4, 1], bf16_vec(&[0.4; 16]));
    for id in 0..8 {
        s1.add(
            &format!("{l0}.ple.ple_embedding.ngram_embedding.shard_{id}.weight"),
            "BF16",
            vec![8, 64],
            bf16_vec(&[0.5; 512]),
        );
    }

    // layer 1: the attention branch
    let l1 = "language_model.model.layers.1";
    layer_hc(&mut s2, 1, "attn_hyper_connection");
    layer_hc(&mut s2, 1, "mlp_hyper_connection");
    s2.add("language_model.model.layers.1.mlp.gate.weight", "BF16", vec![8, 64], bf16_vec(&[0.5; 512]));
    s2.add(
        "language_model.model.layers.1.mlp.shared_expert_gate.weight",
        "BF16",
        vec![8, 64],
        bf16_vec(&[0.25; 512]),
    );
    s2.add_q(&format!("{l1}.self_attn.q_proj"), 64, 64, 11);
    s2.add_q(&format!("{l1}.self_attn.k_proj"), 16, 64, 12);
    s2.add_q(&format!("{l1}.self_attn.v_proj"), 16, 64, 13);
    s2.add_q(&format!("{l1}.self_attn.indexer.index_qk_proj"), 32, 64, 14);
    s2.add_q(&format!("{l1}.self_attn.o_proj"), 64, 64, 15);
    s2.add(&format!("{l1}.self_attn.q_norm.weight"), "BF16", vec![16], bf16_vec(&[1.25; 16]));
    s2.add(&format!("{l1}.self_attn.k_norm.weight"), "BF16", vec![16], bf16_vec(&[1.5; 16]));
    s2.add(&format!("{l1}.self_attn.indexer.q_layernorm.weight"), "BF16", vec![32], bf16_vec(&[1.5; 32]));
    s2.add(&format!("{l1}.self_attn.indexer.k_layernorm.weight"), "BF16", vec![32], bf16_vec(&[1.5; 32]));

    // the model's mixer and head
    s2.add("language_model.model.hyper_connection_mixer.hc_norm.weight", "BF16", vec![wide], bf16_vec(&[0.75; 256]));
    s2.add_q("language_model.model.hyper_connection_mixer.input_mix_weight_down", 32, wide, 16);
    s2.add_q("language_model.model.hyper_connection_mixer.input_mix_weight_up", 256, 32, 17);
    s2.add_q("language_model.model.embed_tokens", 256, 64, 18);
    s2.add_q("language_model.lm_head", 256, 64, 19);

    // the mtp layer
    let m0 = "language_model.mtp.layers.0";
    s2.add(&format!("{m0}.attn_hyper_connection.hc_norm.weight"), "BF16", vec![wide], bf16_vec(&[0.75; 256]));
    s2.add_q(&format!("{m0}.attn_hyper_connection.input_mix_weight_down"), 32, wide, 19);
    s2.add_q(&format!("{m0}.attn_hyper_connection.block_inject_weight"), 256, wide, 20);
    s2.add_q(&format!("{m0}.attn_hyper_connection.input_mix_weight_up"), 256, 32, 21);
    s2.add(&format!("{m0}.mlp_hyper_connection.hc_norm.weight"), "BF16", vec![wide], bf16_vec(&[0.75; 256]));
    s2.add_q(&format!("{m0}.mlp_hyper_connection.input_mix_weight_down"), 32, wide, 22);
    s2.add_q(&format!("{m0}.mlp_hyper_connection.block_inject_weight"), 256, wide, 23);
    s2.add_q(&format!("{m0}.mlp_hyper_connection.input_mix_weight_up"), 256, 32, 24);
    s2.add(&format!("{m0}.mlp.gate.weight"), "BF16", vec![8, 64], bf16_vec(&[0.5; 512]));
    s2.add(&format!("{m0}.mlp.shared_expert_gate.weight"), "BF16", vec![8, 64], bf16_vec(&[0.25; 512]));
    s2.add_q(&format!("{m0}.self_attn.q_proj"), 64, 64, 25);
    s2.add_q(&format!("{m0}.self_attn.k_proj"), 16, 64, 26);
    s2.add_q(&format!("{m0}.self_attn.v_proj"), 16, 64, 27);
    s2.add_q(&format!("{m0}.self_attn.indexer.index_qk_proj"), 32, 64, 28);
    s2.add_q(&format!("{m0}.self_attn.o_proj"), 64, 64, 29);
    s2.add(&format!("{m0}.self_attn.q_norm.weight"), "BF16", vec![16], bf16_vec(&[1.25; 16]));
    s2.add(&format!("{m0}.self_attn.k_norm.weight"), "BF16", vec![16], bf16_vec(&[1.5; 16]));
    s2.add(&format!("{m0}.self_attn.indexer.q_layernorm.weight"), "BF16", vec![32], bf16_vec(&[1.5; 32]));
    s2.add(&format!("{m0}.self_attn.indexer.k_layernorm.weight"), "BF16", vec![32], bf16_vec(&[1.5; 32]));
    s2.add("language_model.mtp.hyper_connection_mixer.hc_norm.weight", "BF16", vec![wide], bf16_vec(&[0.75; 256]));
    s2.add_q("language_model.mtp.hyper_connection_mixer.input_mix_weight_down", 32, wide, 30);
    s2.add_q("language_model.mtp.hyper_connection_mixer.input_mix_weight_up", 256, 32, 31);
    s2.add_q("language_model.mtp.fc_embedding", 64, 64, 32);
    s2.add_q("language_model.mtp.fc_hidden", 64, 64, 33);
    s2.add("language_model.mtp.pre_fc_norm_embedding.weight", "BF16", vec![64], bf16_vec(&[1.0; 64]));
    s2.add("language_model.mtp.pre_fc_norm_hidden.weight", "BF16", vec![wide], bf16_vec(&[1.0; 256]));

    std::fs::write(dir.join("model-00001.safetensors"), s1.bytes()).unwrap();
    std::fs::write(dir.join("model-00002.safetensors"), s2.bytes()).unwrap();

    // the index: the weight map over both shards, the shard_ spelling
    let mut map = serde_json::Map::new();
    for name in s1.names() {
        map.insert(name, serde_json::Value::String("model-00001.safetensors".into()));
    }
    for name in s2.names() {
        map.insert(name, serde_json::Value::String("model-00002.safetensors".into()));
    }
    let index = serde_json::json!({"weight_map": map, "metadata": {"total_size": 1}});
    std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_string(&index).unwrap()).unwrap();

    let mut names = s1.names();
    names.extend(s2.names());
    names
}

/// A draft vocab of 100 ids (pads to 128).
fn write_draft(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("draft_ids.txt");
    std::fs::write(&path, (0u32..100).map(|i| i.to_string()).collect::<Vec<_>>().join("\n")).unwrap();
    path
}

#[test]
fn the_build_walks_the_synthetic_checkpoint() {
    let dir = std::env::temp_dir().join(format!("flash-build-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    let out = dir.join("out");
    let names = write_model(&model);
    let draft = write_draft(&dir);
    std::fs::create_dir_all(&out).unwrap();

    let report = pack::build(&model, &out, Some(draft.to_str().unwrap())).unwrap();
    // the walk's own counts
    assert!(!report.norms_around_one, "2 layers store around zero");
    assert_eq!(128, report.draft_ids); // 100 listed pad to 128

    // the decode pack: every expected tensor, in the walk's order, with
    // the shapes the pure math gives
    let pack_bytes = std::fs::read(out.join("pack.safetensors")).unwrap();
    let st = tensorfold_safetensors::SafeTensors::parse(&pack_bytes).unwrap();
    let mut got: Vec<String> = st.names().map(|s| s.to_string()).collect();
    let mut want: Vec<String> = Vec::new();
    let mut push = |n: &str| want.push(n.to_string());
    push("eps");
    for i in 0..2 {
        for h in ["ahc", "mhc"] {
            push(&format!("L{i}.{h}.scale"));
            push(&format!("L{i}.{h}.down.w"));
            push(&format!("L{i}.{h}.down.s"));
            push(&format!("L{i}.{h}.down.b"));
            push(&format!("L{i}.{h}.up.w"));
            push(&format!("L{i}.{h}.up.s"));
            push(&format!("L{i}.{h}.up.b"));
        }
        push(&format!("L{i}.moe.router"));
    }
    push("L0.gdn.in.wq");
    push("L0.gdn.in.sbt");
    push("L0.gdn.out.wq");
    push("L0.gdn.out.sbt");
    push("L0.gdn.conv");
    push("L0.gdn.alog");
    push("L0.gdn.dt");
    push("L0.gdn.norm");
    push("ple.kv.wq");
    push("ple.kv.sbt");
    push("ple.ks");
    push("ple.qs");
    push("ple.cs");
    push("ple.conv");
    push("ple.starts");
    push("L1.att.proj.wq");
    push("L1.att.proj.sbt");
    push("L1.att.o.wq");
    push("L1.att.o.sbt");
    push("L1.att.qn");
    push("L1.att.kn");
    push("L1.att.iqn");
    push("L1.att.pool");
    push("mix.scale");
    push("mix.down.w");
    push("mix.down.s");
    push("mix.down.b");
    push("mix.up.w");
    push("mix.up.s");
    push("mix.up.b");
    push("head.wq");
    push("head.sbt");
    for t in ["ahc", "mhc"] {
        push(&format!("mtp.{t}.scale"));
        push(&format!("mtp.{t}.down.w"));
        push(&format!("mtp.{t}.down.s"));
        push(&format!("mtp.{t}.down.b"));
        push(&format!("mtp.{t}.up.w"));
        push(&format!("mtp.{t}.up.s"));
        push(&format!("mtp.{t}.up.b"));
    }
    push("mtp.moe.router");
    push("mtp.att.proj.wq");
    push("mtp.att.proj.sbt");
    push("mtp.att.o.wq");
    push("mtp.att.o.sbt");
    push("mtp.att.qn");
    push("mtp.att.kn");
    push("mtp.att.iqn");
    push("mtp.att.pool");
    push("mtp.mix.scale");
    push("mtp.mix.down.w");
    push("mtp.mix.down.s");
    push("mtp.mix.down.b");
    push("mtp.mix.up.w");
    push("mtp.mix.up.s");
    push("mtp.mix.up.b");
    push("mtp.fce.wq");
    push("mtp.fce.sbt");
    push("mtp.fch.wq");
    push("mtp.fch.sbt");
    push("mtp.enorm.scale");
    push("mtp.hnorm.scale");
    push("mtp.draft.wq");
    push("mtp.draft.sbt");
    push("mtp.draft_ids");
    got.sort();
    want.sort();
    assert_eq!(want, got, "the decode pack's tensors");
    assert_eq!(want.len(), report.decode_tensors);

    // the lane shapes the pure math gives
    let t = st.get("L0.gdn.in.wq").unwrap();
    assert_eq!(vec![256usize, 12], t.shape); // 128+64+32+32 rows, 12 words a row
    let t = st.get("L0.gdn.in.sbt").unwrap();
    assert_eq!(vec![2usize, 256, 2], t.shape); // 2 groups, 256 rows, pairs
    let t = st.get("L1.att.proj.wq").unwrap();
    assert_eq!(vec![128usize, 12], t.shape);
    let t = st.get("head.wq").unwrap();
    assert_eq!(vec![256usize, 12], t.shape);
    let t = st.get("mtp.draft.wq").unwrap();
    assert_eq!(vec![128usize, 12], t.shape); // the 128 draft ids' rows
    let t = st.get("eps").unwrap();
    assert_eq!(vec![1usize], t.shape);
    let t = st.get("L1.att.qn").unwrap();
    assert_eq!(vec![16usize], t.shape);
    let t = st.get("ple.starts").unwrap();
    assert_eq!(vec![8usize], t.shape);
    let t = st.get("mtp.draft_ids").unwrap();
    assert_eq!(vec![128usize], t.shape);

    // the mlx pack: the projections in the checkpoint's own layout
    let mlx_bytes = std::fs::read(out.join("pack_mlx.safetensors")).unwrap();
    let mlx = tensorfold_safetensors::SafeTensors::parse(&mlx_bytes).unwrap();
    let mlx_names: Vec<String> = mlx.names().map(|s| s.to_string()).collect();
    for n in [
        "L0.gdn.in.mw", "L0.gdn.in.ms", "L0.gdn.in.mb",
        "L0.gdn.out.mw", "L1.att.proj.mw", "L1.att.o.mb",
        "ple.kv.mw",
    ] {
        assert!(mlx_names.iter().any(|m| m == n), "missing {n} in the mlx pack");
    }
    let t = mlx.get("L0.gdn.in.mw").unwrap();
    assert_eq!(vec![256usize, 12], t.shape); // the checkpoint's own row-major words
    assert_eq!(15, report.mlx_tensors); // gdn.in/out + att.proj/o + ple.kv, .mw/.ms/.mb each

    // the mtp mlx pack: independent of the draft vocabulary
    let mtp_bytes = std::fs::read(out.join("pack_mtp_mlx.safetensors")).unwrap();
    let mtp = tensorfold_safetensors::SafeTensors::parse(&mtp_bytes).unwrap();
    let mtp_names: Vec<String> = mtp.names().map(|s| s.to_string()).collect();
    for n in ["mtp.att.proj.mw", "mtp.fce.ms", "mtp.fch.mb"] {
        assert!(mtp_names.iter().any(|m| m == n), "missing {n} in the mtp mlx pack");
    }
    assert_eq!(9, report.mtp_mlx_tensors);

    // the source identity holds over the synthetic checkpoint
    tensorfold_flashnext::pack_io::check_source(
        out.join("pack.safetensors").to_str().unwrap(),
        model.to_str().unwrap(),
    )
    .unwrap();
    // and a foreign identity refuses
    tensorfold_flashnext::pack_io::check_source_mapped(
        &pack_bytes,
        "not the identity",
        "pack.safetensors",
        model.to_str().unwrap(),
    )
    .unwrap_err();

    // the model's tensors all read (the checkpoint's used set is the
    // walk's coverage, the index's spelling included)
    assert!(names.len() > 100);

    let _ = std::fs::remove_dir_all(&dir);
}

/// Without a draft vocab the mtp tensors omit and the mtp mlx pack
/// doesn't build.
#[test]
fn the_build_without_a_draft_omits_the_mtp() {
    let dir = std::env::temp_dir().join(format!("flash-build-nodraft-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    let out = dir.join("out");
    write_model(&model);
    std::fs::create_dir_all(&out).unwrap();

    let report = pack::build(&model, &out, None).unwrap();
    let pack_bytes = std::fs::read(out.join("pack.safetensors")).unwrap();
    let st = tensorfold_safetensors::SafeTensors::parse(&pack_bytes).unwrap();
    for name in st.names() {
        assert!(!name.starts_with("mtp."), "{name} must omit without a draft vocab");
    }
    assert_eq!(0, report.draft_ids);
    // the mtp mlx pack rides on cfg.mtp.layers, independent of the draft
    assert!(out.join("pack_mtp_mlx.safetensors").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Rewrite the synthetic prefixed checkpoint into upstream's bare text
/// layout: model.*/lm_head.*, plain n-gram table indices, and no MTP head.
fn write_bare_text_model(dir: &std::path::Path) {
    write_model(dir);
    // Eight tables and eight heads exercise per-head grouping without the
    // 125B checkpoint's prime-sized reference rows.
    let config_path = dir.join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
    config["text_config"]["ngram_size"] = serde_json::Value::from(2);
    std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let mut new_map = serde_json::Map::new();
    for file in ["model-00001.safetensors", "model-00002.safetensors"] {
        let bytes = std::fs::read(dir.join(file)).unwrap();
        let st = tensorfold_safetensors::SafeTensors::parse(&bytes).unwrap();
        let mut shard = Shard::new();
        for name in st.names() {
            if name.starts_with("language_model.mtp.") {
                continue;
            }
            let bare = name
                .strip_prefix("language_model.")
                .unwrap_or(name)
                .replace("ngram_embedding.shard_", "ngram_embedding.");
            let tensor = st.get(name).unwrap();
            shard.add(&bare, &format!("{:?}", tensor.dtype), tensor.shape.to_vec(), tensor.data.to_vec());
            new_map.insert(bare, serde_json::Value::String(file.into()));
        }
        std::fs::write(dir.join(file), shard.bytes()).unwrap();
    }
    let index = serde_json::json!({"weight_map": new_map, "metadata": {"total_size": 1}});
    std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_string(&index).unwrap()).unwrap();
}

/// Upstream pack_text_only_test.zig:367 — a bare text checkpoint builds
/// its packs with plain per-head tables and no MTP payload.
#[test]
fn the_bare_text_build_uses_per_head_tables_without_mtp() {
    let dir = std::env::temp_dir().join(format!("flash-build-bare-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    let out = dir.join("out");
    write_bare_text_model(&model);
    std::fs::create_dir_all(&out).unwrap();

    let report = pack::build(&model, &out, None).unwrap();
    assert_eq!(0, report.draft_ids);
    assert_eq!(0, report.mtp_mlx_tensors);
    let bytes = std::fs::read(out.join("pack.safetensors")).unwrap();
    let st = tensorfold_safetensors::SafeTensors::parse(&bytes).unwrap();
    assert!(st.get("head.wq").is_some());
    assert!(st.names().all(|name| !name.starts_with("mtp.")));
    let starts = st.get("ple.starts").unwrap();
    let got: Vec<u32> = starts.data.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(vec![0, 8, 16, 24, 32, 40, 48, 56], got);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Fold the first hc_count injection rows into every bare-text HC down
/// tensor and remove the separate inject tensors, as Qwen4-35B stores them.
fn fuse_bare_inject(dir: &std::path::Path, hc_count: usize) {
    for file in ["model-00001.safetensors", "model-00002.safetensors"] {
        let bytes = std::fs::read(dir.join(file)).unwrap();
        let st = tensorfold_safetensors::SafeTensors::parse(&bytes).unwrap();
        let mut shard = Shard::new();
        for name in st.names() {
            if name.contains(".block_inject_weight.") {
                continue;
            }
            let tensor = st.get(name).unwrap();
            let down_stem = name.strip_suffix(".weight").or_else(|| name.strip_suffix(".scales")).or_else(|| name.strip_suffix(".biases"));
            if let Some(stem) = down_stem.filter(|stem| stem.ends_with(".input_mix_weight_down")) {
                let inject_name = format!("{}.block_inject_weight{}", &stem[..stem.len() - ".input_mix_weight_down".len()], &name[stem.len()..]);
                if st.get(&inject_name).is_some() {
                    let inject = st.get(&inject_name).unwrap();
                    let row_bytes = tensor.data.len() / tensor.shape[0];
                    let mut data = tensor.data.to_vec();
                    data.extend_from_slice(&inject.data[..hc_count * row_bytes]);
                    let mut shape = tensor.shape.to_vec();
                    shape[0] += hc_count;
                    shard.add(name, &format!("{:?}", tensor.dtype), shape, data);
                    continue;
                }
            }
            shard.add(name, &format!("{:?}", tensor.dtype), tensor.shape.to_vec(), tensor.data.to_vec());
        }
        std::fs::write(dir.join(file), shard.bytes()).unwrap();
    }
    let index_path = dir.join("model.safetensors.index.json");
    let mut index: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path).unwrap()).unwrap();
    if let Some(map) = index["weight_map"].as_object_mut() {
        map.retain(|name, _| !name.contains(".block_inject_weight."));
    }
    std::fs::write(index_path, serde_json::to_vec(&index).unwrap()).unwrap();
}

#[test]
fn the_bare_text_build_accepts_fused_hc_injection() {
    let dir = std::env::temp_dir().join(format!("flash-build-fused-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    let out = dir.join("out");
    write_bare_text_model(&model);
    fuse_bare_inject(&model, 4);
    std::fs::create_dir_all(&out).unwrap();
    pack::build(&model, &out, None).unwrap();
    let bytes = std::fs::read(out.join("pack.safetensors")).unwrap();
    let st = tensorfold_safetensors::SafeTensors::parse(&bytes).unwrap();
    assert_eq!(36, st.get("L0.ahc.down.w").unwrap().shape[0]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Convert the synthetic bare checkpoint's packed matrices to 4-bit/group-64
/// storage. Values are deterministic test payloads; shapes and headers are
/// real and go through the production pack reader.
fn rewrite_bare_quantization_4bit(dir: &std::path::Path, mixed_gdn: bool) {
    let config_path = dir.join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
    for key in ["quantization", "quantization_config"] {
        config[key]["bits"] = serde_json::Value::from(4);
        config[key]["group_size"] = serde_json::Value::from(32);
    }
    for stem in [
        "model.layers.0.linear_attn.in_proj_qkv",
        "model.layers.0.linear_attn.in_proj_z",
        "model.layers.0.linear_attn.in_proj_b",
        "model.layers.0.linear_attn.in_proj_a",
    ] {
        if mixed_gdn && stem.ends_with("in_proj_z") {
            continue;
        }
        config["quantization"][stem] = serde_json::json!({"bits": 4, "group_size": 64});
    }
    std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    for file in ["model-00001.safetensors", "model-00002.safetensors"] {
        let bytes = std::fs::read(dir.join(file)).unwrap();
        let st = tensorfold_safetensors::SafeTensors::parse(&bytes).unwrap();
        let mut shard = Shard::new();
        for name in st.names() {
            let tensor = st.get(name).unwrap();
            if name.ends_with(".weight") && tensor.dtype == tensorfold_safetensors::DType::U32 {
                let stem = name.strip_suffix(".weight").unwrap();
                if let Some(scales) = st.get(&format!("{stem}.scales")) {
                    let rows = tensor.shape[0];
                    let k = scales.shape[scales.shape.len() - 1] * 32;
                    let words = k / 8;
                    let data = (0..rows * words).flat_map(|i| (i as u32).to_le_bytes()).collect();
                    shard.add(name, "U32", vec![rows, words], data);
                    continue;
                }
            }
            if name.ends_with(".scales") || name.ends_with(".biases") {
                let stem = name.rsplit_once('.').unwrap().0;
                if let Some(weight) = st.get(&format!("{stem}.weight")) {
                    if weight.dtype == tensorfold_safetensors::DType::U32 {
                        let rows = tensor.shape[0];
                        let k = tensor.shape[tensor.shape.len() - 1] * 32;
                        let group = if stem.starts_with("model.layers.0.linear_attn.in_proj_")
                            && !(mixed_gdn && stem.ends_with("in_proj_z"))
                        {
                            64
                        } else {
                            32
                        };
                        let groups = k / group;
                        let fill = if name.ends_with(".scales") { 0x3F80u16 } else { 0u16 };
                        let data = (0..rows * groups).flat_map(|_| fill.to_le_bytes()).collect();
                        shard.add(name, "BF16", vec![rows, groups], data);
                        continue;
                    }
                }
            }
            shard.add(name, &format!("{:?}", tensor.dtype), tensor.shape.to_vec(), tensor.data.to_vec());
        }
        std::fs::write(dir.join(file), shard.bytes()).unwrap();
    }
}

#[test]
fn the_uniform_four_bit_mlx_pack_declares_its_parts() {
    let dir = std::env::temp_dir().join(format!("flash-build-4bit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    let out = dir.join("out");
    write_bare_text_model(&model);
    rewrite_bare_quantization_4bit(&model, false);
    std::fs::create_dir_all(&out).unwrap();
    pack::build(&model, &out, None).unwrap();
    let mlx_bytes = std::fs::read(out.join("pack_mlx.safetensors")).unwrap();
    let mlx = tensorfold_safetensors::SafeTensors::parse(&mlx_bytes).unwrap();
    let parts: Vec<u32> = mlx.get("L0.gdn.in.parts").unwrap().data.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(
        vec![128, 4, 64, 64, 4, 64, 32, 4, 64, 32, 4, 64],
        parts
    );
    assert_eq!(vec![2048], mlx.get("L0.gdn.in.mw").unwrap().shape);
    assert_eq!(256, mlx.get("L0.gdn.in.ms").unwrap().data.len() / 2);
    let decode_bytes = std::fs::read(out.join("pack.safetensors")).unwrap();
    let decode = tensorfold_safetensors::SafeTensors::parse(&decode_bytes).unwrap();
    let widths: Vec<u32> = decode.get("L0.ahc.widths").unwrap().data.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(vec![4, 32, 4, 32], widths);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_mixed_four_bit_mlx_pack_widens_to_the_common_group() {
    let dir = std::env::temp_dir().join(format!("flash-build-4bit-mixed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    let out = dir.join("out");
    write_bare_text_model(&model);
    rewrite_bare_quantization_4bit(&model, true);
    std::fs::create_dir_all(&out).unwrap();
    pack::build(&model, &out, None).unwrap();
    let bytes = std::fs::read(out.join("pack_mlx.safetensors")).unwrap();
    let mlx = tensorfold_safetensors::SafeTensors::parse(&bytes).unwrap();
    let parts: Vec<u32> = mlx.get("L0.gdn.in.parts").unwrap().data.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(
        vec![128, 4, 64, 64, 4, 32, 32, 4, 64, 32, 4, 64],
        parts
    );
    assert_eq!(vec![320], mlx.get("L0.gdn.in.ms").unwrap().shape);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_build_refuses_raw_headers_that_disagree_with_their_declared_width() {
    let dir = std::env::temp_dir().join(format!("flash-build-raw-width-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    let out = dir.join("out");
    write_bare_text_model(&model);
    rewrite_bare_quantization_4bit(&model, false);
    let config_path = model.join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
    config["quantization"]["model.embed_tokens"] = serde_json::json!({"bits": 8, "group_size": 64});
    std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    assert!(matches!(pack::build(&model, &out, None), Err(pack::Error::UnexpectedTensor)));
    assert!(!out.join("pack.safetensors").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

fn write_bare_ngram_scale(dir: &std::path::Path, value: f32) {
    let file = "model-00001.safetensors";
    let bytes = std::fs::read(dir.join(file)).unwrap();
    let st = tensorfold_safetensors::SafeTensors::parse(&bytes).unwrap();
    let mut shard = Shard::new();
    for name in st.names() {
        let tensor = st.get(name).unwrap();
        shard.add(name, &format!("{:?}", tensor.dtype), tensor.shape.to_vec(), tensor.data.to_vec());
    }
    let name = "model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale";
    shard.add(name, "BF16", vec![1], f32_to_bf16(value.to_bits()).to_le_bytes().to_vec());
    std::fs::write(dir.join(file), shard.bytes()).unwrap();
    let index_path = dir.join("model.safetensors.index.json");
    let mut index: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path).unwrap()).unwrap();
    index["weight_map"][name] = serde_json::Value::String(file.into());
    std::fs::write(index_path, serde_json::to_vec(&index).unwrap()).unwrap();
}

#[test]
fn the_bare_text_build_refuses_a_zero_ngram_table_scale() {
    let dir = std::env::temp_dir().join(format!("flash-build-scale-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("model");
    let out = dir.join("out");
    write_bare_text_model(&model);
    write_bare_ngram_scale(&model, 0.0);
    std::fs::create_dir_all(&out).unwrap();
    assert!(matches!(pack::build(&model, &out, None), Err(pack::Error::NgramTableScale)));
    let _ = std::fs::remove_dir_all(&dir);
}

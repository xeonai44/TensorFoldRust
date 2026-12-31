//! Host tests for the Hy4-flash W8A16/NVFP4 checkpoint map and the
//! top-level partition floors.
//!
//! Mirrors `zig/src/families/hy4_flash/fp8_weights_test.zig` (3 walks) and
//! `fp8_weights_nvfp4_test.zig` (3 walks). Labelled adaptations: the Zig
//! `Fixture`/tmpDir writer becomes a safe `Vec<Item>` + core
//! `checkpoint_fixture` image; checkpoint reads use `Checkpoint::open`;
//! `Header.of(t, layer_id)` over `config.Text` is mirrored locally; tmp dirs
//! use `std::env::temp_dir`.

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tensorfold_core::checkpoint::Checkpoint;
    use tensorfold_core::checkpoint_fixture::{self, Entry};
    use tensorfold_core::quant::fp8;
    use tensorfold_safetensors::DType;

    use crate::config::{self, Attention, FeedForward, Text};
    use crate::engram::{self, EngramConfig};
    use crate::fp8_engram_pack::{self, Header};
    use crate::fp8_map::{self, Mlp, Proj, Stored};
    use crate::fp8_map_nvfp4;
    use crate::fp8_text_partition::{self as part, Scale, Share};
    use crate::nvfp4_weights;

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Scratch {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "tf-hy4-map-{tag}-{}-{nanos}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("scratch");
            Scratch(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn release() -> config::Model {
        config::parse(include_bytes!("../fixtures/config_fixture.json")).expect("release config")
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BadMode {
        None,
        ExtraTensor,
        StrayScale,
        BadDtype,
    }

    struct Item {
        name: String,
        dtype: &'static str,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    struct Fixture {
        items: Vec<Item>,
    }

    impl Fixture {
        fn add(&mut self, dtype: &'static str, shape: &[usize], name: String) {
            let unit = match dtype {
                "BF16" => 2,
                "F8_E4M3" | "U8" => 1,
                _ => 4,
            };
            let n: usize = shape.iter().product::<usize>().max(1) * unit;
            self.items.push(Item {
                name,
                dtype,
                shape: shape.to_vec(),
                bytes: vec![0u8; n],
            });
        }

        fn proj(&mut self, q: bool, n: usize, k: usize, module: &str) {
            if !q {
                self.add("BF16", &[n, k], format!("{module}.weight"));
                return;
            }
            self.add("F8_E4M3", &[n, k], format!("{module}.weight"));
            self.add(
                "BF16",
                &[fp8::blocks(n), fp8::blocks(k)],
                format!("{module}.weight_scale_inv"),
            );
        }

        fn nv(&mut self, n: usize, k: usize, module: &str) {
            self.add("U8", &[n, k / 2], format!("{module}.weight"));
            self.add("F8_E4M3", &[n, k / 16], format!("{module}.weight_scale"));
            self.add("F32", &[], format!("{module}.weight_scale_2"));
            self.add("F32", &[], format!("{module}.input_scale"));
        }

        fn write(&self, dir: &Path) {
            let entries: Vec<Entry<'_>> = self
                .items
                .iter()
                .map(|i| Entry {
                    name: &i.name,
                    dtype: i.dtype,
                    shape: &i.shape,
                    bytes: &i.bytes,
                })
                .collect();
            checkpoint_fixture::write(&dir.join("model.safetensors"), &entries).expect("write");
        }
    }

    /// Upstream: `fp8_weights_test.zig:51  tinyText`.
    fn tiny_text(base: &Text) -> Text {
        let mut t = base.clone();
        t.num_hidden_layers = 4;
        t.hidden_size = 256;
        t.vocab_size = 8;
        t.q_lora_rank = 128;
        t.num_attention_heads = 1;
        t.swa_num_attention_heads = 2;
        t.layer_types = vec![
            Attention::DeepseekSparseAttention,
            Attention::SlidingAttention,
            Attention::DeepseekSparseAttention,
            Attention::SlidingAttention,
        ];
        t.mlp_layer_types = vec![
            FeedForward::Dense,
            FeedForward::Sparse,
            FeedForward::Sparse,
            FeedForward::Sparse,
        ];
        t.intermediate_size = 128;
        t.n_routed_experts = 2;
        t.moe_intermediate_size = 128;
        t.routed_expert_hidden_size = 128;
        t.engram_layer_ids = vec![1, 2, 3, 4];
        t.engram_lookup_table_size = 16;
        let mut vocab = BTreeMap::new();
        for k in ["1", "2", "3", "4"] {
            vocab.insert(k.to_string(), vec![vec![2u32; 8]; 2]);
        }
        t.engram_layer_head_vocab_sizes = vocab;
        t
    }

    /// Upstream: `fp8_weights_test.zig:82  writeTinyAs`.
    fn write_tiny_as(dir: &Path, t: &Text, bad: BadMode, stored: Stored) {
        let nv = stored == Stored::Nvfp4;
        let mut f = Fixture { items: Vec::new() };
        let d = t.hidden_size as usize;
        let m = t.hc_mult as usize;
        f.add(
            "BF16",
            &[t.vocab_size as usize, d],
            "model.embed_tokens.weight".into(),
        );
        f.add("BF16", &[d], "model.norm.weight".into());
        f.add(
            if nv { "F32" } else { "BF16" },
            &[t.vocab_size as usize, d],
            "lm_head.weight".into(),
        );
        f.add("F32", &[m, m * d], "model.hc_head.hc_head_fn".into());
        f.add("F32", &[m], "model.hc_head.hc_head_base".into());
        f.add("F32", &[1], "model.hc_head.hc_head_scale".into());
        f.add(
            "BF16",
            &[2, 2],
            "model.dfly_layers.0.mlp.up_proj.weight".into(),
        );
        f.add(
            "BF16",
            &[2, 2],
            "vit.embeddings.patch_embedding.weight".into(),
        );
        if bad == BadMode::ExtraTensor {
            f.add(
                "BF16",
                &[2],
                "model.layers.0.self_attn.q_norm.weight".into(),
            );
        }
        for i in 0..t.num_hidden_layers as usize {
            let h = t.head_shape(i as u32);
            let q = i > 0 && !nv;
            for n in ["input_layernorm", "post_attention_layernorm"] {
                f.add("BF16", &[d], format!("model.layers.{i}.{n}.weight"));
            }
            for s in ["hc_attn_layer", "hc_mlp_layer"] {
                f.add(
                    "F32",
                    &[2 * m, m * d],
                    format!("model.layers.{i}.{s}.hc_pre.hc_fn"),
                );
                f.add(
                    "F32",
                    &[2 * m],
                    format!("model.layers.{i}.{s}.hc_pre.hc_base"),
                );
                f.add("F32", &[2], format!("model.layers.{i}.{s}.hc_pre.hc_scale"));
            }
            let a = format!("model.layers.{i}.self_attn.");
            f.add(
                "BF16",
                &[t.q_lora_rank as usize, d],
                format!("{a}q_a_proj.weight"),
            );
            f.add(
                "BF16",
                &[t.q_lora_rank as usize],
                format!("{a}q_a_layernorm.weight"),
            );
            if i == 0 && bad == BadMode::BadDtype {
                f.add(
                    "F32",
                    &[h.query_rows() as usize, t.q_lora_rank as usize],
                    format!("{a}q_b_proj.weight"),
                );
            } else {
                f.proj(
                    q,
                    h.query_rows() as usize,
                    t.q_lora_rank as usize,
                    &format!("{a}q_b_proj"),
                );
                if i == 0 && bad == BadMode::StrayScale {
                    f.add("BF16", &[2, 1], format!("{a}q_b_proj.weight_scale_inv"));
                }
            }
            f.add(
                "BF16",
                &[t.kv_lora_rank as usize + h.rotary as usize, d],
                format!("{a}kv_a_proj_with_mqa.weight"),
            );
            f.add(
                "BF16",
                &[t.kv_lora_rank as usize],
                format!("{a}kv_a_layernorm.weight"),
            );
            f.add(
                "BF16",
                &[h.kv_rows() as usize, t.kv_lora_rank as usize],
                format!("{a}kv_b_proj.weight"),
            );
            let heads = h.heads as usize;
            let value = h.value as usize;
            f.proj(q, heads * value, d, &format!("{a}linear_gate"));
            f.proj(q, d, heads * value, &format!("{a}o_proj"));
            f.add("BF16", &[d], format!("{a}post_proj_norm.weight"));
            f.add("F32", &[heads], format!("{a}learnable_sink_param"));
            if t.layer_types[i] == Attention::DeepseekSparseAttention {
                let x = format!("{a}compressed_indexer.");
                let n = t.compressed_indexer_head_dim as usize;
                let ih = t.compressed_indexer_num_attention_heads as usize;
                f.add(
                    "BF16",
                    &[ih * n, t.q_lora_rank as usize],
                    format!("{x}query_projection.weight"),
                );
                f.add(
                    "BF16",
                    &[ih, d],
                    format!("{x}head_weight_projection.weight"),
                );
                f.add("BF16", &[n, d], format!("{x}token_key_projection.weight"));
                f.add("BF16", &[n], format!("{x}token_key_norm.weight"));
                f.add("F32", &[n, n], format!("{x}key_value_projection.weight"));
                f.add("F32", &[n, n], format!("{x}key_gate_projection.weight"));
                f.add("F32", &[n], format!("{x}key_norm.weight"));
                f.add(
                    "F32",
                    &[t.compressed_indexer_compress_ratio as usize, n],
                    format!("{x}intra_group_ape"),
                );
            }
            let p = format!("model.layers.{i}.mlp.");
            if nv && t.mlp_layer_types[i] == FeedForward::Dense {
                f.nv(t.intermediate_size as usize, d, &format!("{p}gate_proj"));
                f.nv(t.intermediate_size as usize, d, &format!("{p}up_proj"));
                f.nv(d, t.intermediate_size as usize, &format!("{p}down_proj"));
                f.add("BF16", &[d], format!("{p}post_fc2_norm.weight"));
            } else if nv {
                let e = t.n_routed_experts as usize;
                let w = t.moe_intermediate_size as usize;
                let l = t.routed_expert_hidden_size as usize;
                f.add("BF16", &[e, d], format!("{p}gate.weight"));
                f.add("F32", &[e], format!("{p}gate.e_score_correction_bias"));
                f.add(
                    "BF16",
                    &[l, d],
                    format!("{p}routed_expert_down_proj.weight"),
                );
                f.add("BF16", &[d, l], format!("{p}routed_expert_up_proj.weight"));
                for x in 0..e {
                    f.nv(w, l, &format!("{p}experts.{x}.gate_proj"));
                    f.nv(w, l, &format!("{p}experts.{x}.up_proj"));
                    f.nv(l, w, &format!("{p}experts.{x}.down_proj"));
                }
                f.nv(w, d, &format!("{p}shared_experts.gate_proj"));
                f.nv(w, d, &format!("{p}shared_experts.up_proj"));
                f.nv(d, w, &format!("{p}shared_experts.down_proj"));
                f.add("BF16", &[d], format!("{p}combine_output_norm.weight"));
            } else if t.mlp_layer_types[i] == FeedForward::Dense {
                f.add(
                    "BF16",
                    &[t.intermediate_size as usize, d],
                    format!("{p}gate_proj.weight"),
                );
                f.add(
                    "BF16",
                    &[t.intermediate_size as usize, d],
                    format!("{p}up_proj.weight"),
                );
                f.add(
                    "BF16",
                    &[d, t.intermediate_size as usize],
                    format!("{p}down_proj.weight"),
                );
                f.add("BF16", &[d], format!("{p}post_fc2_norm.weight"));
            } else {
                let e = t.n_routed_experts as usize;
                let w = t.moe_intermediate_size as usize;
                let l = t.routed_expert_hidden_size as usize;
                f.add("BF16", &[e, d], format!("{p}gate.weight"));
                f.add("F32", &[e], format!("{p}gate.e_score_correction_bias"));
                f.add(
                    "BF16",
                    &[l, d],
                    format!("{p}routed_expert_down_proj.weight"),
                );
                f.add("BF16", &[d, l], format!("{p}routed_expert_up_proj.weight"));
                f.add(
                    "F8_E4M3",
                    &[e, 2 * w, l],
                    format!("{p}experts.gate_up_proj"),
                );
                f.add(
                    "BF16",
                    &[e, 2 * w / 128, l / 128],
                    format!("{p}experts.gate_up_proj_scale_inv"),
                );
                f.add("F8_E4M3", &[e, l, w], format!("{p}experts.down_proj"));
                f.add(
                    "BF16",
                    &[e, l / 128, w / 128],
                    format!("{p}experts.down_proj_scale_inv"),
                );
                f.add(
                    "BF16",
                    &[w, d],
                    format!("{p}shared_experts.gate_proj.weight"),
                );
                f.add("BF16", &[w, d], format!("{p}shared_experts.up_proj.weight"));
                f.add(
                    "BF16",
                    &[d, w],
                    format!("{p}shared_experts.down_proj.weight"),
                );
                f.add("BF16", &[d], format!("{p}combine_output_norm.weight"));
            }
            let g = format!("model.layers.{i}.engram_layer.");
            let head_dim = (t.engram_n_embed_per_ngram / t.engram_n_head_per_ngram) as usize;
            let rows = t.engram_rows(i as u32 + 1).expect("rows");
            let k = engram::COLUMNS * head_dim;
            if nv {
                f.add(
                    "F8_E4M3",
                    &[rows, head_dim],
                    format!("{g}multi_head_embedding.embedding.weight"),
                );
                f.add(
                    "BF16",
                    &[rows],
                    format!("{g}multi_head_embedding.embedding.weight_scale_inv"),
                );
            } else {
                f.add(
                    "BF16",
                    &[rows, head_dim],
                    format!("{g}multi_head_embedding.embedding.weight"),
                );
            }
            f.add(
                "I32",
                &[t.engram_lookup_table_size as usize],
                format!("{g}lookup_table"),
            );
            for head in 0..engram::COLUMNS {
                f.add(
                    "BF16",
                    &[head_dim],
                    format!("{g}lookup_per_head_norms.{head}.weight"),
                );
            }
            f.add("BF16", &[d, k], format!("{g}value_proj.weight"));
            f.add("BF16", &[d], format!("{g}value_proj.bias"));
            for j in 0..4 {
                f.add("BF16", &[d, k], format!("{g}key_projs.{j}.weight"));
                f.add("BF16", &[d], format!("{g}key_projs.{j}.bias"));
                f.add("BF16", &[d], format!("{g}norm_key.{j}.weight"));
                f.add("BF16", &[d], format!("{g}norm_query.{j}.weight"));
                f.add("BF16", &[d], format!("{g}unified_per_hc_scales.{j}"));
            }
            f.add("BF16", &[d], format!("{g}unified_pre_gamma"));
        }
        f.write(dir);
    }

    fn write_tiny(dir: &Path, t: &Text, bad: BadMode) {
        write_tiny_as(dir, t, bad, Stored::Fp8);
    }

    fn engram_config(t: &Text) -> EngramConfig {
        EngramConfig {
            lookup_table_size: t.engram_lookup_table_size,
            pad_id: t.engram_pad_id,
            seed: t.engram_seed,
            max_ngram_size: t.engram_max_ngram_size,
            n_head_per_ngram: t.engram_n_head_per_ngram,
            layer_head_vocab_sizes: t.engram_layer_head_vocab_sizes.clone(),
        }
    }

    /// Upstream `engram_fp8.Header.of` over `config.Text`.
    fn header_of(t: &Text, layer_id: u32) -> Result<Header, fp8_map::Error> {
        if layer_id == 0 {
            return Err(fp8_map::Error::BadEngramGeometry);
        }
        let groups = t
            .engram_layer_head_vocab_sizes
            .get(&layer_id.to_string())
            .ok_or(fp8_map::Error::BadEngramGeometry)?;
        let mut sizes = [0u64; engram::COLUMNS];
        let mut total = 0u64;
        let mut at = 0usize;
        for g in groups {
            for &prime in g {
                if at >= sizes.len() || prime < 2 {
                    return Err(fp8_map::Error::BadEngramGeometry);
                }
                sizes[at] = u64::from(prime);
                total = total
                    .checked_add(u64::from(prime))
                    .ok_or(fp8_map::Error::Overflow)?;
                at += 1;
            }
        }
        if at != sizes.len() {
            return Err(fp8_map::Error::BadEngramGeometry);
        }
        Ok(Header {
            layer: layer_id - 1,
            layer_id,
            seed: t.engram_seed,
            rows: total,
            sizes,
        })
    }

    fn check_header_config(h: &Header, t: &Text, layer_id: u32) -> Result<(), fp8_map::Error> {
        let want = header_of(t, layer_id)?;
        if h.layer_id != want.layer_id || h.seed != want.seed || h.rows != want.rows {
            return Err(fp8_map::Error::UnsupportedEngram);
        }
        if h.sizes != want.sizes {
            return Err(fp8_map::Error::UnsupportedEngram);
        }
        Ok(())
    }

    /// Mirrors `fp8_weights_test.zig:206`: W8A16 checkpoint map admits bf16
    /// and e4m3 projections and refuses leftover or invalid tensors.
    #[test]
    fn w8a16_checkpoint_map_admits_bf16_and_e4m3_projections_and_refuses_leftover_or_invalid_tensors()
     {
        let parsed = release();
        let t = tiny_text(&parsed.text_config);
        {
            let s = Scratch::new("w8a16-ok");
            write_tiny(s.path(), &t, BadMode::None);
            let ck = Checkpoint::open(s.path()).expect("open");
            let mut why = tensorfold_core::modelopt::Why::default();
            let m = fp8_map::map(&ck, &t, Some(&mut why)).expect("map");
            assert!(matches!(m.layers[0].attn.q_b, Proj::Bf16(_)));
            assert!(matches!(m.layers[1].attn.q_b, Proj::Fp8(_)));
            assert!(matches!(m.layers[3].attn.o, Proj::Fp8(_)));
            match &m.layers[1].attn.o {
                Proj::Fp8(f) => assert_eq!(f.scale_inv.dtype, DType::BF16),
                _ => panic!("o fp8"),
            }
            assert!(m.layers[0].attn.indexer.is_some());
            assert!(m.layers[1].attn.indexer.is_none());
            assert!(matches!(m.layers[0].mlp, Mlp::Dense(_)));
            assert!(matches!(m.layers[1].mlp, Mlp::Moe(_)));
            assert_eq!(m.layers[2].engram.as_ref().unwrap().table.dim(0), 32);
            assert_eq!(m.layers[3].attn.q_b.rows(), 2 * 256);
        }
        for (bad, err) in [
            (BadMode::ExtraTensor, fp8_map::Error::UnusedTensors),
            (BadMode::StrayScale, fp8_map::Error::UnexpectedTensor),
            (BadMode::BadDtype, fp8_map::Error::UnsupportedQuantization),
        ] {
            let s = Scratch::new("w8a16-bad");
            write_tiny(s.path(), &t, bad);
            let ck = Checkpoint::open(s.path()).expect("open");
            let mut why = tensorfold_core::modelopt::Why::default();
            assert_eq!(fp8_map::map(&ck, &t, Some(&mut why)).map(|_| ()), Err(err));
            if bad == BadMode::ExtraTensor {
                assert!(
                    why.text()
                        .contains("model.layers.0.self_attn.q_norm.weight")
                );
            }
        }
    }

    /// Mirrors `fp8_weights_test.zig:248`: TP=1/2/4 splits and memory floors
    /// match official Hy4-flash-FP8 byte totals.
    #[test]
    fn w8a16_tp_splits_and_memory_floors_match_official_hy4_flash_fp8_byte_totals() {
        let parsed = release();
        let t = &parsed.text_config;
        let experts_bytes: usize = 3_624_321_024;
        let engram_bytes: usize = 47_782_856;
        assert_eq!(
            part::layer_bytes(t, 0, 0, 1, Scale::Stored).unwrap(),
            402_782_160
        );
        assert_eq!(
            part::layer_bytes(t, 1, 0, 1, Scale::Stored).unwrap(),
            139_598_800 + experts_bytes + engram_bytes
        );
        assert_eq!(
            part::layer_bytes(t, 2, 0, 1, Scale::Stored).unwrap(),
            207_793_488 + experts_bytes
        );
        assert_eq!(
            part::layer_bytes(t, 5, 0, 1, Scale::Stored).unwrap(),
            139_598_800 + experts_bytes
        );
        assert_eq!(
            part::weight_bytes(t, 0, 1, Scale::Stored).unwrap(),
            158_445_453_396
        );
        assert_eq!(
            part::engram_table_bytes(t, 0, 1, false).unwrap(),
            126_721_231_872
        );
        assert_eq!(part::token_bytes(t), 12 * (1_152 + 256));
        assert_eq!(part::ring_bytes(t), 30 * 512 * 1_152);

        let mut why = tensorfold_core::modelopt::Why::default();
        for world in [2usize, 4] {
            part::check(t, world, &mut why).unwrap();
            let w0 = part::weight_bytes(t, 0, world, Scale::Packed).unwrap();
            let mut row_sum = 0usize;
            for r in 0..world {
                assert_eq!(part::weight_bytes(t, r, world, Scale::Packed).unwrap(), w0);
                let e = part::Engram::of(t, r, world).unwrap();
                assert_eq!(e.bias, r == 0);
                row_sum += part::engram_table_bytes(t, r, world, true).unwrap();
            }
            assert_eq!(row_sum, 660_006_416 * 100);
            if world == 2 {
                assert!(w0 > 74 * (1usize << 30) && w0 < 76 * (1usize << 30));
            }
            if world == 4 {
                assert!(w0 > 38 * (1usize << 30) && w0 < 39 * (1usize << 30));
            }
        }
        assert_eq!(
            part::Attn::of(t, 0, 3, 4).unwrap().heads,
            Share { lo: 24, len: 8 }
        );
        assert_eq!(
            part::Attn::of(t, 2, 3, 4).unwrap().heads,
            Share { lo: 48, len: 16 }
        );
        assert_eq!(
            part::expert(t, 3, 4).unwrap(),
            Share {
                lo: 1_152,
                len: 384
            }
        );
        assert_eq!(
            part::vocab(t, 3, 4).unwrap(),
            Share {
                lo: 90_624,
                len: 30_208
            }
        );

        assert_eq!(
            part::check(t, 0, &mut why),
            Err(part::Error::UnsupportedWorld)
        );
        assert_eq!(
            part::check(t, 3, &mut why),
            Err(part::Error::UnsupportedWorld)
        );
        assert_eq!(
            part::check(t, 5, &mut why),
            Err(part::Error::UnsupportedWorld)
        );
        let mut bad = t.clone();
        bad.moe_intermediate_size = 1_408;
        assert_eq!(
            part::check(&bad, 2, &mut why),
            Err(part::Error::SplitNotOnBlocks)
        );
        assert!(why.text().contains("routed expert width 1408"));
    }

    fn ref_e4m3_rne(x: f32) -> u8 {
        if x.is_nan() {
            return if x.to_bits() >> 31 != 0 { 0xff } else { 0x7f };
        }
        let sign: u8 = if x.to_bits() >> 31 != 0 { 0x80 } else { 0 };
        let a = f64::from(x.abs());
        if a > 464.0 {
            return sign | 0x7f;
        }
        if a == 0.0 {
            return sign;
        }
        let mut best_code: u8 = 0;
        let mut best_dist = a;
        for code in 1..0x7f {
            let c = code as u8;
            let d = (a - fp8::e4m3(c).abs()).abs();
            if d < best_dist || (d == best_dist && (c & 1) == 0) {
                best_dist = d;
                best_code = c;
            }
        }
        sign | best_code
    }

    /// Mirrors `fp8_weights_test.zig:311`: Engram 100-byte FP8 rows match
    /// exact e4m3fn RNE, fp64 scaling, HY4ENGR1 headers, and layer tiling.
    #[test]
    fn engram_100_byte_fp8_rows_match_e4m3fn_rne_fp64_scaling_headers_and_layer_tiling() {
        assert_eq!(fp8_engram_pack::e4m3_rne(0.0), 0x00);
        assert_eq!(fp8_engram_pack::e4m3_rne(-0.0), 0x80);
        assert_eq!(fp8_engram_pack::e4m3_rne(448.0), 0x7e);
        assert_eq!(fp8_engram_pack::e4m3_rne(464.0001), 0x7f);
        assert_eq!(fp8_engram_pack::e4m3_rne(1.0625), 0x38);
        assert_eq!(fp8_engram_pack::e4m3_rne(1.1875), 0x3a);
        for u in 0..65536u32 {
            let x = f32::from_bits(u << 16);
            assert_eq!(fp8_engram_pack::e4m3_rne(x), ref_e4m3_rne(x), "u {u}");
        }

        let mut raw = [0u8; fp8_engram_pack::dim * 2];
        let mut rec = [0u8; fp8_engram_pack::row_bytes];
        fp8_engram_pack::pack_row(&raw, &mut rec);
        for &b in &rec[..fp8_engram_pack::dim] {
            assert_eq!(b, 0);
        }
        let mut state: u64 = 2026;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        for _ in 0..128 {
            let mut amax: f64 = 1e-12;
            for j in 0..fp8_engram_pack::dim {
                let u: u16 = ((next() % 0x7f00) | ((next() % 2) << 15)) as u16;
                raw[2 * j..2 * j + 2].copy_from_slice(&u.to_le_bytes());
                amax = amax.max(f64::from(f32::from_bits(u32::from(u) << 16)).abs());
            }
            fp8_engram_pack::pack_row(&raw, &mut rec);
            let mut vals = [0f32; fp8_engram_pack::dim];
            fp8_engram_pack::unpack_row_f32(&rec, &mut vals);
            let s64 = amax / fp8_engram_pack::fp8_max;
            for j in 0..fp8_engram_pack::dim {
                let got = f64::from(vals[j]);
                let want = fp8::e4m3(rec[j]) * s64;
                assert!((got - want).abs() / amax <= 1e-6, "j {j}");
            }
        }

        let parsed = release();
        let t = &parsed.text_config;
        let expected_rows: [u64; 4] = [164_994_380, 164_999_008, 165_004_086, 165_008_942];
        for (layer_id, want_rows) in t.engram_layer_ids.iter().copied().zip(expected_rows) {
            let _ = engram::Layer::open(&engram_config(t), layer_id).expect("layer open");
            let h = header_of(t, layer_id).expect("header");
            assert_eq!(h.rows, want_rows);
            let enc = h.encode();
            let size = fp8_engram_pack::header_bytes as usize
                + want_rows as usize * fp8_engram_pack::row_bytes;
            let got = Header::parse(
                &enc,
                fp8_engram_pack::header_bytes + want_rows * fp8_engram_pack::row_bytes as u64,
            )
            .expect("parse");
            check_header_config(&got, t, layer_id).expect("config");
            assert_eq!(
                Header::parse(
                    &enc,
                    fp8_engram_pack::header_bytes + want_rows * fp8_engram_pack::row_bytes as u64
                        - 1
                ),
                Err(fp8_engram_pack::Error::BadHy4EngramPack)
            );
            let _ = size;
            let mut bad_magic = enc;
            bad_magic[0] ^= 1;
            assert_eq!(
                Header::parse(
                    &bad_magic,
                    fp8_engram_pack::header_bytes + want_rows * fp8_engram_pack::row_bytes as u64
                ),
                Err(fp8_engram_pack::Error::NotHy4EngramPack)
            );
            let mut tiled = 0usize;
            for r in 0..4 {
                let sh = part::Engram::of(t, r, 4)
                    .unwrap()
                    .rows(t, layer_id)
                    .unwrap();
                assert_eq!(sh.lo, tiled);
                tiled += sh.len;
            }
            assert_eq!(tiled as u64, want_rows);
        }
        let mut seeded = t.clone();
        seeded.engram_seed = 1;
        let h2 = header_of(t, 2).expect("header 2");
        assert_eq!(
            check_header_config(&h2, &seeded, 2),
            Err(fp8_map::Error::UnsupportedEngram)
        );
    }

    /// Mirrors `fp8_weights_nvfp4_test.zig:10`: an NVFP4 build maps its MLPs,
    /// Engram rows and head, and leaves no tensor unused.
    #[test]
    fn an_nvfp4_build_maps_its_mlps_engram_rows_and_head_and_leaves_no_tensor_unused() {
        let parsed = release();
        let t = tiny_text(&parsed.text_config);
        let s = Scratch::new("nvfp4-ok");
        write_tiny_as(s.path(), &t, BadMode::None, Stored::Nvfp4);
        let ck = Checkpoint::open(s.path()).expect("open");
        let mut why = tensorfold_core::modelopt::Why::default();
        let m = fp8_map::map_as(&ck, &t, Stored::Nvfp4, Some(&mut why)).expect("map");
        assert_eq!(m.top.head.dtype, DType::F32);
        assert!(matches!(m.layers[0].mlp, Mlp::Dense4(_)));
        assert!(matches!(m.layers[1].mlp, Mlp::Moe4(_)));
        assert!(matches!(m.layers[0].attn.q_b, Proj::Bf16(_)));
        assert!(matches!(m.layers[3].attn.o, Proj::Bf16(_)));
        let moe = match &m.layers[2].mlp {
            Mlp::Moe4(m) => m,
            _ => panic!("moe4"),
        };
        assert_eq!(moe.experts, 2);
        let down = moe.expert(1, "down_proj").expect("expert down");
        assert_eq!(tensorfold_core::nvfp4_slice::shapes(&down).unwrap().k, 128);
        let g = m.layers[2].engram.as_ref().unwrap();
        assert_eq!(g.table.dtype, DType::F8E4M3);
        assert_eq!(g.table_scale.as_ref().unwrap().dim(0), 32);
    }

    /// Mirrors `fp8_weights_nvfp4_test.zig:37`: the FP8 map refuses an NVFP4
    /// build, and the NVFP4 map the FP8 release.
    #[test]
    fn the_fp8_map_refuses_an_nvfp4_build_and_the_nvfp4_map_the_fp8_release() {
        let parsed = release();
        let t = tiny_text(&parsed.text_config);
        for (on_disk, asked) in [(Stored::Nvfp4, Stored::Fp8), (Stored::Fp8, Stored::Nvfp4)] {
            let s = Scratch::new("cross");
            write_tiny_as(s.path(), &t, BadMode::None, on_disk);
            let ck = Checkpoint::open(s.path()).expect("open");
            assert_eq!(
                fp8_map::map_as(&ck, &t, asked, None).map(|_| ()),
                Err(fp8_map::Error::UnsupportedQuantization)
            );
        }
    }

    /// Mirrors `fp8_weights_nvfp4_test.zig:54`: the build's storage comes from
    /// hf_quant_config.json: absent is the FP8 release, NVFP4 g16 is NVFP4.
    #[test]
    fn the_builds_storage_comes_from_hf_quant_config_json() {
        let s = Scratch::new("stored");
        assert_eq!(Stored::read(s.path()).unwrap(), Stored::Fp8);
        std::fs::write(
            s.path().join("hf_quant_config.json"),
            "{\"quantization\":{\"quant_algo\":\"NVFP4\",\"group_size\":16,\"kv_cache_quant_algo\":null}}",
        )
        .unwrap();
        assert_eq!(Stored::read(s.path()).unwrap(), Stored::Nvfp4);
        std::fs::write(
            s.path().join("hf_quant_config.json"),
            "{\"quantization\":{\"quant_algo\":\"FP8\",\"group_size\":16}}",
        )
        .unwrap();
        assert_eq!(
            Stored::read(s.path()),
            Err(fp8_map_nvfp4::Error::UnsupportedHy4Quant)
        );
        let _ = nvfp4_weights::GROUP;
    }
}

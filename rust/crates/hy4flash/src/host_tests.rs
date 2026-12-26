//! Host tests for the Hy4-flash loader, Engram table gather and CUDA
//! auxiliary ownership plan.
//!
//! Port of `zig/src/families/hy4_flash/host_tests.zig` (332 lines). The Zig
//! `core.checkpoint_fixture` writer is the safe Rust
//! `tensorfold_core::checkpoint_fixture` image/`write`, and temporary
//! directories replace `std.testing.tmpDir`.

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tensorfold_core::checkpoint::Checkpoint;
    use tensorfold_core::checkpoint_fixture::{self, Entry};
    use tensorfold_core::quant::mlx_dequant::Host;
    use tensorfold_safetensors::{DType, Tensor};

    use crate::config::{self, Attention as LayerKind, FeedForward, Model};
    use crate::engram::{self, Layer, TokenMap};
    use crate::engram_rows::{self, Table};
    use crate::loader::{self, Error as LoaderError};
    use crate::rank_weights::Affine;

    static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Scratch {
            let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "tf-hy4-host-{tag}-{}-{nanos}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create scratch dir");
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

    fn tensor_at<'a>(dtype: DType, shape: &'a [usize], bytes: &'a [u8]) -> Tensor<'a> {
        Tensor {
            dtype,
            shape,
            data: bytes,
        }
    }

    /// Upstream: `host_tests.zig:8  test { ... }` — the host module imports
    /// resolve. Device-only imports are not present in this host crate.
    #[test]
    fn host_modules_resolve() {
        let _ = crate::config::parse as fn(&[u8]) -> Result<Model, config::Error>;
        let _ = crate::loader::finish_cuda
            as fn(&Checkpoint, &Model) -> Result<(), LoaderError>;
        let _ = crate::loader::refuse_leftovers::<LoaderError>;
        let _ = crate::route_window::MAX_ROWS;
        let _: Option<crate::serve_snapshot_layout::Header> = None;
        let _: Option<crate::attention_slots::Cache<'static>> = None;
        let _: Option<crate::mla_attention::Shape> = None;
        let _: Option<crate::index_groups::PoolShape> = None;
        let _: Option<crate::rope::Parameters> = None;
        let _: Option<crate::rank_weights::Range> = None;
        let _: Option<crate::index_recall::Shape> = None;
        let _: Option<crate::forward::Query> = None;
        let _: Option<crate::exl3_weights::Error> = None;
        let _: Option<crate::mla_weights::HeadRange> = None;
        let _: Option<crate::vision_config::Config> = None;
        let _: Option<crate::engram_trellis::Layout> = None;
        let _: Option<crate::bf16_rows::Error> = None;
        let _: Option<crate::dfly_config::TargetConfig<'static>> = None;
    }

    /// Upstream: `host_tests.zig:48` "Engram gathers the selected affine rows
    /// in token and head order".
    #[test]
    fn engram_gathers_the_selected_affine_rows_in_token_and_head_order() {
        let n = engram::COLUMNS * 2;
        let mut words = [[0u32; 4]; engram::COLUMNS * 2];
        let mut offsets = [0u32; engram::COLUMNS];
        for (i, row) in words.iter_mut().enumerate() {
            *row = [if i % 2 == 0 { 0x1111_1111 } else { 0xeeee_eeee }; 4];
        }
        for (i, offset) in offsets.iter_mut().enumerate() {
            *offset = (i * 2) as u32;
        }
        let scales: [u16; 32] = [0x3f80; 32]; // BF16 1.0
        let biases: [u16; 32] = [0xbf80; 32]; // BF16 -1.0
        let lookup = [0u32, 1];
        let mut words_bytes = Vec::with_capacity(n * 16);
        for word in &words {
            for v in word {
                words_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut scales_bytes = Vec::with_capacity(n * 2);
        for v in &scales {
            scales_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut biases_bytes = Vec::with_capacity(n * 2);
        for v in &biases {
            biases_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut lookup_bytes = Vec::with_capacity(8);
        for v in lookup {
            lookup_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let words_shape = [n, 4];
        let table_shape = [n, 1];
        let table = Table {
            map: TokenMap {
                bytes: &lookup_bytes,
                pad: 0,
            },
            hash: Layer {
                multipliers: [3, 5, 7],
                primes: [2; engram::COLUMNS],
                offsets,
            },
            affine: Affine::from_host(Host {
                words: tensor_at(DType::U32, &words_shape, &words_bytes),
                scales: tensor_at(DType::BF16, &table_shape, &scales_bytes),
                biases: tensor_at(DType::BF16, &table_shape, &biases_bytes),
                bits: 4,
                group: 32,
            }),
            width: 32,
        };
        let window0 = [1u32, 0, 1];
        let window1 = [0xffff_ffffu32, 0, 1];
        let mut out = [0u16; 2 * engram::COLUMNS * 32];
        table.gather(&[window0, window1], &mut out).expect("gather");
        for (i, &word) in out.iter().enumerate() {
            let head = (i / 32) % engram::COLUMNS;
            let from_first = i / 32 < engram::COLUMNS;
            let on = from_first == (head < engram::HEADS);
            assert_eq!(word, if on { 0x4150 } else { 0 }); // BF16 13.0 or 0.0
        }
        assert!(matches!(
            table.gather(&[window0], &mut out[1..]),
            Err(LoaderError::EngramRows(
                engram_rows::Error::BadEngramOutput
            ))
        ));
    }

    const AUX_DATA: [u8; 2] = [0, 0];
    const AUX_WIDE: [u8; 4] = [0, 0, 0, 0];
    const S1: &[usize] = &[1];
    const S4: &[usize] = &[4];
    const S14: &[usize] = &[1, 4];

    fn auxiliary_entries(with_stray: bool) -> Vec<Entry<'static>> {
        let mut entries = vec![
            Entry { name: "model.norm.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.token_key_projection.weight", dtype: "U32", shape: S1, bytes: &AUX_WIDE },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.token_key_projection.scales", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.token_key_projection.biases", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.query_projection.weight", dtype: "U32", shape: S1, bytes: &AUX_WIDE },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.query_projection.scales", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.query_projection.biases", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.head_weight_projection.weight", dtype: "U32", shape: S1, bytes: &AUX_WIDE },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.head_weight_projection.scales", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.head_weight_projection.biases", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.key_value_projection.weight", dtype: "F32", shape: S1, bytes: &AUX_WIDE },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.key_gate_projection.weight", dtype: "F32", shape: S1, bytes: &AUX_WIDE },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.intra_group_ape", dtype: "F32", shape: S1, bytes: &AUX_WIDE },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.key_norm.weight", dtype: "F32", shape: S1, bytes: &AUX_WIDE },
            Entry { name: "model.layers.0.self_attn.compressed_indexer.token_key_norm.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.final_norm.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.confidence_head.proj.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.confidence_head.proj.bias", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.mtp_fusion.enorm.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.mtp_fusion.hnorm.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.mtp_fusion.gate", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.mtp_fusion.eh_proj.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.hidden_correction.embed_norm.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.hidden_correction.hidden_norm.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.hidden_correction.gate_proj.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.hidden_correction.up_proj.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.hidden_correction.down_proj.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.input_layernorm.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.post_attention_layernorm.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.self_attn.post_proj_norm.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.self_attn.q_a_layernorm.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.self_attn.kv_a_layernorm.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.self_attn.q_a_proj.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.self_attn.q_b_proj.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.self_attn.kv_a_proj_with_mqa.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.self_attn.kv_b_proj.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.self_attn.linear_gate.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.self_attn.o_proj.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.self_attn.learnable_sink_param", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.mlp.gate_proj.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.mlp.up_proj.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "model.dfly_layers.0.mlp.down_proj.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
            Entry { name: "vit.embeddings.patch_embedding.weight", dtype: "BF16", shape: S1, bytes: &AUX_DATA },
        ];
        if with_stray {
            entries.push(Entry {
                name: "model.dfly_layers.stray.weight",
                dtype: "BF16",
                shape: S1,
                bytes: &AUX_DATA,
            });
        }
        entries
    }

    fn tiny_model() -> Model {
        let mut model = config::parse(include_str!("../fixtures/config_fixture.json").as_bytes())
            .expect("fixture config");
        model.text_config.num_hidden_layers = 1;
        model.text_config.layer_types = vec![LayerKind::DeepseekSparseAttention];
        model.text_config.mlp_layer_types = vec![FeedForward::Dense];
        model.text_config.engram_layer_ids = vec![];
        model.dfly_num_hidden_layers = 1;
        model.dfly_target_index_layer = vec![0];
        model.dfly_target_kv_layers = vec![0];
        model
    }

    /// Upstream: `host_tests.zig:132` "the CUDA loader owns complete auxiliary
    /// tensors but refuses a stray".
    #[test]
    fn the_cuda_loader_owns_complete_auxiliary_tensors_but_refuses_a_stray() {
        let model = tiny_model();
        for with_stray in [false, true] {
            let scratch = Scratch::new("auxiliary");
            let entries = auxiliary_entries(with_stray);
            checkpoint_fixture::write(&scratch.path().join("model.safetensors"), &entries)
                .expect("write fixture");
            let ck = Checkpoint::open(scratch.path()).expect("open model");
            let _ = ck
                .expect("model.norm.weight", DType::BF16, &[1])
                .expect("norm");
            if with_stray {
                assert!(matches!(
                    loader::finish_cuda(&ck, &model),
                    Err(LoaderError::UnusedHy4Tensors)
                ));
            } else {
                loader::finish_cuda(&ck, &model).expect("complete auxiliary set");
            }
        }
    }

    /// Upstream: `host_tests.zig:167` "a direct Engram table loads, while a
    /// stray hy4 tensor refuses at the checkpoint's last read site".
    #[test]
    fn a_direct_engram_table_loads_while_a_stray_hy4_tensor_refuses() {
        let scratch = Scratch::new("engram-direct");
        let table_data = [0u8; 8];
        let table_name = "model.layers.0.engram_layer.multi_head_embedding.embedding.weight";
        let table_extra = concat!(
            "model.layers.0.engram_layer.multi_head_embedding.embedding.weight",
            ".extra"
        );
        let entries = [
            Entry { name: "model.norm.weight", dtype: "BF16", shape: S4, bytes: &table_data },
            Entry { name: table_name, dtype: "BF16", shape: S14, bytes: &table_data },
            Entry { name: table_extra, dtype: "BF16", shape: S4, bytes: &table_data },
            Entry { name: "model.stray.weight", dtype: "BF16", shape: S4, bytes: &table_data },
        ];
        checkpoint_fixture::write(&scratch.path().join("model.safetensors"), &entries)
            .expect("write fixture");
        let ck = Checkpoint::open(scratch.path()).expect("open model");
        let _ = ck
            .expect("model.norm.weight", DType::BF16, &[4])
            .expect("norm");
        // Exact ownership: the table's own name is taken, and a name that
        // merely shares its prefix is not.
        assert!(ck.stored(table_name).is_some());
        assert!(matches!(
            loader::refuse_leftovers(&ck, LoaderError::UnusedHy4Tensors),
            Err(LoaderError::UnusedHy4Tensors)
        ));
        let _ = ck
            .expect("model.stray.weight", DType::BF16, &[4])
            .expect("stray");
        assert!(matches!(
            loader::refuse_leftovers(&ck, LoaderError::UnusedHy4Tensors),
            Err(LoaderError::UnusedHy4Tensors)
        ));
        let _ = ck
            .expect(table_extra, DType::BF16, &[4])
            .expect("extra");
        loader::refuse_leftovers(&ck, LoaderError::UnusedHy4Tensors).expect("all names taken");
    }

    const EXL3_DATA: [u8; 2] = [0, 0];
    const EXL3_SUFFIXES: [&str; 4] = ["trellis", "suh", "svh", "mul1"];

    #[derive(Clone)]
    struct OwnedEntry {
        name: String,
        dtype: &'static str,
        shape: Vec<usize>,
        bytes: &'static [u8],
    }

    fn add_entry(entries: &mut Vec<OwnedEntry>, name: impl Into<String>) {
        entries.push(OwnedEntry {
            name: name.into(),
            dtype: "BF16",
            shape: vec![1],
            bytes: &EXL3_DATA,
        });
    }

    /// A Full-EXL3 pack's auxiliary names for the tiny fixture: whole indexer
    /// weights, EXL3 tuples elsewhere (upstream `host_tests.zig:211`).
    fn exl3_auxiliary(model: &Model) -> Vec<OwnedEntry> {
        let mut entries = Vec::new();
        for name in [
            "model.layers.0.self_attn.compressed_indexer.token_key_projection.weight",
            "model.layers.0.self_attn.compressed_indexer.head_weight_projection.weight",
            "model.layers.0.self_attn.compressed_indexer.key_value_projection.weight",
            "model.layers.0.self_attn.compressed_indexer.key_gate_projection.weight",
            "model.layers.0.self_attn.compressed_indexer.intra_group_ape",
            "model.layers.0.self_attn.compressed_indexer.key_norm.weight",
            "model.layers.0.self_attn.compressed_indexer.token_key_norm.weight",
            "model.dfly_layers.final_norm.weight",
            "model.dfly_layers.confidence_head.proj.weight",
            "model.dfly_layers.confidence_head.proj.bias",
            "model.dfly_layers.mtp_fusion.enorm.weight",
            "model.dfly_layers.mtp_fusion.hnorm.weight",
            "model.dfly_layers.mtp_fusion.gate",
            "model.dfly_layers.hidden_correction.embed_norm.weight",
            "model.dfly_layers.hidden_correction.hidden_norm.weight",
            "vit.embeddings.patch_embedding.weight",
            "vit.embeddings.patch_embedding.bias",
            "vit.embeddings.position_embedding.weight",
            "vit.perceive.image_newline",
            "vit.perceive.norm.weight",
            "vit.perceive.proj.0.weight",
            "vit.perceive.proj.0.bias",
            "vit.perceive.proj.2.weight",
            "vit.perceive.proj.2.bias",
        ] {
            add_entry(&mut entries, name);
        }
        for name in [
            "model.layers.0.self_attn.compressed_indexer.query_projection",
            "model.dfly_layers.mtp_fusion.eh_proj",
            "model.dfly_layers.hidden_correction.gate_proj",
            "model.dfly_layers.hidden_correction.up_proj",
            "model.dfly_layers.hidden_correction.down_proj",
        ] {
            for suffix in EXL3_SUFFIXES {
                add_entry(&mut entries, format!("{name}.{suffix}"));
            }
        }
        for layer in 0..model.dfly_num_hidden_layers {
            for name in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.post_proj_norm.weight",
                "self_attn.q_a_layernorm.weight",
                "self_attn.kv_a_layernorm.weight",
                "self_attn.learnable_sink_param",
            ] {
                add_entry(&mut entries, format!("model.dfly_layers.{layer}.{name}"));
            }
            for name in [
                "self_attn.q_a_proj",
                "self_attn.q_b_proj",
                "self_attn.kv_a_proj_with_mqa",
                "self_attn.kv_b_proj",
                "self_attn.linear_gate",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                for suffix in EXL3_SUFFIXES {
                    add_entry(
                        &mut entries,
                        format!("model.dfly_layers.{layer}.{name}.{suffix}"),
                    );
                }
            }
        }
        for layer in 0..model.vision_config.num_hidden_layers {
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                for suffix in ["weight", "bias"] {
                    add_entry(&mut entries, format!("vit.layers.{layer}.{norm}.{suffix}"));
                }
            }
            for name in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.dense_h_to_4h",
                "mlp.dense_4h_to_h",
            ] {
                add_entry(&mut entries, format!("vit.layers.{layer}.{name}.bias"));
                for suffix in EXL3_SUFFIXES {
                    add_entry(
                        &mut entries,
                        format!("vit.layers.{layer}.{name}.{suffix}"),
                    );
                }
            }
        }
        entries
    }

    fn remove_entry(entries: &mut Vec<OwnedEntry>, name: &str) {
        if let Some(pos) = entries.iter().position(|entry| entry.name == name) {
            entries.remove(pos);
        }
    }

    /// Write one fixture checkpoint, open it as the CUDA target does and run
    /// the loader's last check (upstream `host_tests.zig:271`).
    fn finish_entries(entries: &[OwnedEntry], model: &Model) -> Result<(), LoaderError> {
        let scratch = Scratch::new("finish");
        let fixture: Vec<Entry<'_>> = entries
            .iter()
            .map(|entry| Entry {
                name: &entry.name,
                dtype: entry.dtype,
                shape: &entry.shape,
                bytes: entry.bytes,
            })
            .collect();
        checkpoint_fixture::write(&scratch.path().join("model.safetensors"), &fixture)
            .expect("write fixture");
        let ck = Checkpoint::open(scratch.path()).expect("open model");
        loader::finish_cuda(&ck, model)
    }

    /// Upstream: `host_tests.zig:278` "a Full-EXL3 auxiliary set passes the
    /// CUDA loader while a partial tuple or a stray fails".
    #[test]
    fn a_full_exl3_auxiliary_set_passes_while_a_partial_tuple_or_stray_fails() {
        let mut model = tiny_model();
        model.vision_config.num_hidden_layers = 1;
        let entries = exl3_auxiliary(&model);
        finish_entries(&entries, &model).expect("complete Full-EXL3 auxiliary set");

        let mut partial = entries.clone();
        remove_entry(&mut partial, "model.dfly_layers.mtp_fusion.eh_proj.svh");
        assert!(matches!(
            finish_entries(&partial, &model),
            Err(LoaderError::UnusedHy4Tensors)
        ));

        let mut stray = entries.clone();
        add_entry(
            &mut stray,
            "model.dfly_layers.stray.weight",
        );
        assert!(matches!(
            finish_entries(&stray, &model),
            Err(LoaderError::UnusedHy4Tensors)
        ));
    }

    /// Upstream: `host_tests.zig:313` "a packed U32 affine weight without its
    /// scales and biases is refused".
    #[test]
    fn a_packed_u32_affine_weight_without_its_scales_and_biases_is_refused() {
        let mut model = tiny_model();
        model.vision_config.num_hidden_layers = 1;
        // A U32 weight is a packed affine table: owning it alone would leave
        // the decoder without its scales.
        let entries = [OwnedEntry {
            name: "model.layers.0.self_attn.compressed_indexer.query_projection.weight"
                .to_owned(),
            dtype: "U32",
            shape: vec![1],
            bytes: &AUX_WIDE,
        }];
        assert!(matches!(
            finish_entries(&entries, &model),
            Err(LoaderError::UnusedHy4Tensors)
        ));
    }
}

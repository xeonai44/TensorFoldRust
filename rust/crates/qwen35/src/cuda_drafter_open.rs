//! `--drafter` over the Qwen CUDA engine: DFlash2 or the target
//! checkpoint's own MTP layer.
//!
//! Port of the host directory/safetensors half of
//! `zig/src/families/qwen3_5/cuda_drafter_open.zig`: `selectDrafterDirectory`
//! and its directory fixture tests (the first two selection tests and
//! `loopRoute` live in [`crate::cuda_drafter`]). The engine/device tap-sizing
//! test remains a device/lane gap.

use std::path::Path;

use crate::cuda_drafter::{select_drafter, DrafterKind, DrafterSelectError};
use crate::cuda_mtp_weights;

/// Classify a real checkpoint directory using the same format markers as the
/// serving path.
///
/// Upstream: `cuda_drafter_open.zig:51  fn selectDrafterDirectory`.
///
/// # Errors
/// [`DrafterSelectError`] from the declared markers' selection.
pub fn select_drafter_directory(
    dir: &Path,
    depth: Option<u32>,
) -> Result<DrafterKind, DrafterSelectError> {
    select_drafter(
        crate::cuda_draft_config::declared(dir),
        cuda_mtp_weights::has_head(dir),
        depth,
    )
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;
    use crate::cuda_draft_config;
    use crate::cuda_mtp_weights::{self, AllocationPlan, MtpError, Source};
    use crate::cuda_sm110::{Arith, Geometry};
    use crate::loop_config;

    fn fixture_geometry() -> Geometry {
        let mut g = Geometry::default();
        g.hidden = 256;
        g.intermediate = 128;
        g.layers = 1;
        g.vocab = 256;
        g.k_heads = 1;
        g.v_heads = 1;
        g.q_heads = 2;
        g.kv_heads = 1;
        g.eps = 1e-6;
        g.tied = false;
        g.context = 512;
        g
    }

    /// Mirrors `cuda_drafter_open.zig:151  test "MTP drafter selection: dense heads require indexed BF16; standalone affine-4 remains routed-only"`.
    #[test]
    fn dense_heads_require_indexed_bf16_standalone_affine4_remains_routed_only() {
        let mut dense = fixture_geometry();
        dense.hidden = 64;
        dense.kinds.modelopt = true;
        assert_eq!(
            Err(MtpError::UnsupportedMtpWeightFormat),
            cuda_mtp_weights::source_for_target(&dense, true, false, false)
        );
        assert_eq!(
            Ok(Source::IndexedBf16),
            cuda_mtp_weights::source_for_target(&dense, false, true, false)
        );
        assert_eq!(
            Err(MtpError::UnsupportedMtpWeightFormat),
            cuda_mtp_weights::source_for_target(&dense, false, true, true)
        );
        dense.kinds.modelopt = false;
        assert_eq!(
            Err(MtpError::UnsupportedMtpWeightFormat),
            cuda_mtp_weights::source_for_target(&dense, true, false, false)
        );
        assert_eq!(
            Ok(Source::IndexedBf16),
            cuda_mtp_weights::source_for_target(&dense, false, true, false)
        );
        assert_eq!(
            Err(MtpError::NoMtpLayer),
            cuda_mtp_weights::source_for_target(&dense, false, false, false)
        );
        dense.kinds.modelopt = true;
        dense.experts = 4;
        assert_eq!(
            Ok(Source::StandaloneAffine4),
            cuda_mtp_weights::source_for_target(&dense, true, false, false)
        );
    }

    struct FixtureTensor {
        name: &'static str,
        rows: usize,
        columns: usize,
    }

    fn dense_mtp_fixture(intermediate: usize) -> (String, usize) {
        let tensors = [
            FixtureTensor { name: "mtp.fc.weight", rows: 256, columns: 512 },
            FixtureTensor { name: "mtp.pre_fc_norm_embedding.weight", rows: 256, columns: 0 },
            FixtureTensor { name: "mtp.pre_fc_norm_hidden.weight", rows: 256, columns: 0 },
            FixtureTensor { name: "mtp.norm.weight", rows: 256, columns: 0 },
            FixtureTensor { name: "mtp.layers.0.input_layernorm.weight", rows: 256, columns: 0 },
            FixtureTensor { name: "mtp.layers.0.post_attention_layernorm.weight", rows: 256, columns: 0 },
            FixtureTensor { name: "mtp.layers.0.self_attn.q_norm.weight", rows: 256, columns: 0 },
            FixtureTensor { name: "mtp.layers.0.self_attn.k_norm.weight", rows: 256, columns: 0 },
            FixtureTensor { name: "mtp.layers.0.self_attn.q_proj.weight", rows: 1024, columns: 256 },
            FixtureTensor { name: "mtp.layers.0.self_attn.k_proj.weight", rows: 256, columns: 256 },
            FixtureTensor { name: "mtp.layers.0.self_attn.v_proj.weight", rows: 256, columns: 256 },
            FixtureTensor { name: "mtp.layers.0.self_attn.o_proj.weight", rows: 256, columns: 512 },
            FixtureTensor { name: "mtp.layers.0.mlp.gate_proj.weight", rows: intermediate, columns: 256 },
            FixtureTensor { name: "mtp.layers.0.mlp.up_proj.weight", rows: intermediate, columns: 256 },
            FixtureTensor { name: "mtp.layers.0.mlp.down_proj.weight", rows: 256, columns: intermediate },
        ];
        let mut json = String::from("{");
        let mut offset = 0usize;
        for (i, t) in tensors.iter().enumerate() {
            if i != 0 {
                json.push(',');
            }
            let elements = t.rows * if t.columns == 0 { 1 } else { t.columns };
            let end = offset + elements * 2;
            if t.columns == 0 {
                json.push_str(&format!(
                    "\"{}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                    t.name, t.rows, offset, end
                ));
            } else {
                json.push_str(&format!(
                    "\"{}\":{{\"dtype\":\"BF16\",\"shape\":[{},{}],\"data_offsets\":[{},{}]}}",
                    t.name, t.rows, t.columns, offset, end
                ));
            }
            offset = end;
        }
        json.push('}');
        (json, offset)
    }

    fn write_safetensors(path: &Path, header: &str, payload: usize) {
        use std::io::Write;
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        f.set_len((8 + header.len() + payload) as u64).unwrap();
    }

    fn temp_root(tag: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!(
            "fz-drafteropen-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    /// Mirrors `cuda_drafter_open.zig:251  test "MTP drafter selection: directory distinguishes compatible dense MTP, DFlash2, and neither"`.
    #[test]
    fn directory_distinguishes_compatible_dense_mtp_dflash2_and_neither() {
        let root = temp_root("dir");
        let g = fixture_geometry();
        let dense = root.join("dense");
        std::fs::create_dir_all(&dense).unwrap();
        std::fs::write(dense.join("config.json"), r#"{"model_type":"qwen3_5_text"}"#).unwrap();
        let (header, payload) = dense_mtp_fixture(g.intermediate);
        write_safetensors(&dense.join("model.safetensors"), &header, payload);
        let indexed = cuda_mtp_weights::allocation_plan(&g, &dense).unwrap();
        let mut scheduled = g;
        scheduled.loop_ = Some(loop_config::Config {
            start: 0,
            end: 0,
            count: 1,
            mhc: None,
        });
        assert_eq!(
            indexed,
            cuda_mtp_weights::allocation_plan(&scheduled, &dense).unwrap()
        );
        assert_eq!(
            DrafterKind::Mtp,
            select_drafter_directory(&dense, None).unwrap()
        );

        let dflash = root.join("dflash");
        std::fs::create_dir_all(&dflash).unwrap();
        let dflash_config = r#"{"model_type":"qwen3","hidden_size":256,"intermediate_size":128,"num_hidden_layers":1,"vocab_size":256,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":128,"sliding_window":16,"rms_norm_eps":0.000001,"use_sliding_window":true,"layer_types":["sliding_attention"],"rope_parameters":{"rope_theta":10000,"rope_type":"default"},"dflash_config":{"block_size":8,"mask_token_id":0,"conv_group_size":64,"selector_rank":16,"selector_top_k":2,"conv_kernel_size":2,"target_layer_ids":[0]}}"#;
        std::fs::write(dflash.join("config.json"), dflash_config).unwrap();
        assert_eq!(
            cuda_draft_config::Kind::Dflash2,
            cuda_draft_config::Config::read(&dflash, &g).unwrap().kind
        );
        assert_eq!(
            DrafterKind::Dflash,
            select_drafter_directory(&dflash, None).unwrap()
        );

        let ambiguous = root.join("ambiguous");
        std::fs::create_dir_all(&ambiguous).unwrap();
        std::fs::write(ambiguous.join("config.json"), dflash_config).unwrap();
        write_safetensors(&ambiguous.join("model.safetensors"), &header, payload);
        assert_eq!(
            Err(DrafterSelectError::AmbiguousDrafterFormat),
            select_drafter_directory(&ambiguous, None)
        );

        let neither = root.join("neither");
        std::fs::create_dir_all(&neither).unwrap();
        std::fs::write(neither.join("config.json"), r#"{"model_type":"qwen3_5_text"}"#).unwrap();
        write_safetensors(
            &neither.join("model.safetensors"),
            r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[1,1],"data_offsets":[0,2]}}"#,
            2,
        );
        assert_eq!(
            Err(DrafterSelectError::UnsupportedDrafterFormat),
            select_drafter_directory(&neither, None)
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `cuda_drafter_open.zig:304  test "MTP drafter selection: dense MTP explicitly refuses the standalone affine-4 drafter format"`.
    #[test]
    fn dense_mtp_explicitly_refuses_the_standalone_affine4_drafter_format() {
        let root = temp_root("standalone");
        let dir = root.join("standalone");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(cuda_mtp_weights::FILE), []).unwrap();
        assert_eq!(
            DrafterKind::Mtp,
            select_drafter_directory(&dir, None).unwrap()
        );
        assert_eq!(
            Err(MtpError::UnsupportedMtpWeightFormat),
            cuda_mtp_weights::allocation_plan(&fixture_geometry(), &dir)
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mirrors `cuda_drafter_open.zig:322  test "MTP drafter selection: Loop admission prices BF16 shards, FC halves, padded MLP and optional main norm"`.
    #[test]
    fn loop_admission_prices_bf16_shards_fc_halves_padded_mlp_and_optional_main_norm() {
        let root = temp_root("loop");
        let mut g = fixture_geometry();
        g.arith = Arith::SenseNova;
        g.loop_ = Some(loop_config::Config {
            start: 0,
            end: 0,
            count: 1,
            mhc: None,
        });
        g.intermediate = 64;
        assert_eq!(
            Err(MtpError::NoLoopMtpFile),
            cuda_mtp_weights::allocation_plan(&g, &root)
        );
        let mtp = root.join("mtp");
        std::fs::create_dir_all(&mtp).unwrap();
        let (header, payload) = dense_mtp_fixture(g.intermediate);
        write_safetensors(&mtp.join("head.safetensors"), &header, payload);
        let expected = AllocationPlan {
            resident: 2 * (2 * 256 * 256
                + 1024 * 256
                + 2 * 256 * 256
                + 256 * 512
                + 2 * 128 * 256
                + 256 * 64)
                + 7 * 512,
            staging: 1024 * 256 * 2,
        };
        assert_eq!(
            expected,
            cuda_mtp_weights::allocation_plan(&g, &root).unwrap()
        );
        let main =
            r#"{"mtp.main_norm.weight":{"dtype":"F32","shape":[256],"data_offsets":[0,1024]}}"#;
        write_safetensors(&mtp.join("norm.safetensors"), main, 1024);
        let with_norm = cuda_mtp_weights::allocation_plan(&g, &root).unwrap();
        assert_eq!(expected.resident + 512, with_norm.resident);
        assert_eq!(expected.staging, with_norm.staging);
        write_safetensors(&mtp.join("duplicate.safetensors"), main, 1024);
        assert_eq!(
            Err(MtpError::DuplicateTensor),
            cuda_mtp_weights::allocation_plan(&g, &root)
        );
        // A root head wins over shards even when that head is incomplete or incompatible.
        write_safetensors(&root.join("mtp.safetensors"), main, 1024);
        assert_eq!(
            Err(MtpError::MissingTensor),
            cuda_mtp_weights::allocation_plan(&g, &root)
        );
        let mut bad_geometry = g;
        bad_geometry.hidden = 128;
        write_safetensors(&root.join("mtp.safetensors"), &header, payload);
        assert_eq!(
            Err(MtpError::UnexpectedTensor),
            cuda_mtp_weights::allocation_plan(&bad_geometry, &root)
        );
        assert_eq!(
            expected,
            cuda_mtp_weights::allocation_plan(&g, &root).unwrap()
        );
        let _ = std::fs::remove_dir_all(&root);
    }
    /// Mirrors `cuda_drafter_open.zig:363  test "MTP drafter selection: whole windows and paged runs count the target tap exactly once"`.
    #[test]
    fn mtp_drafter_selection_whole_windows_and_paged_runs_count_the_target_tap_exactly_once() {
        use crate::cuda_mtp_memory::{
            EngineSizing, MtpSizing, MAX_CHAIN_TOKENS, MOST_WINDOW,
        };
        use crate::cuda_native_plan::{
            cache_bytes, pages_layout, LanesPlan,
        };
        use tensorfold_lanes::config::Cost;
        use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
        use tensorfold_lanes::{drafted::Drafted, fake::Fake};

        struct MtpDrafter {
            tap: [u32; 1],
            stream_bytes: usize,
        }
        impl Drafter for MtpDrafter {
            fn taps(&self) -> &[u32] {
                &self.tap
            }
            fn facts(&self) -> Facts<'_> {
                Facts {
                    depth: 3,
                    step_ms: 0.0,
                    trees: false,
                    stream_bytes: self.stream_bytes,
                    ..Facts::default()
                }
            }
            fn open(
                &mut self,
                _s: *mut tensorfold_lanes::Stream<'_>,
            ) -> Result<(), tensorfold_lanes::Error> {
                Ok(())
            }
            fn absorb(
                &mut self,
                _items: &[Absorb<'_, '_>],
            ) -> Result<(), tensorfold_lanes::Error> {
                Ok(())
            }
            fn hold_legacy(
                &mut self,
                _items: &[Hold<'_, '_>],
            ) -> Result<(), tensorfold_lanes::Error> {
                Ok(())
            }
            fn held(
                &mut self,
                _streams: &[*mut tensorfold_lanes::Stream<'_>],
                _out: &mut [&mut [u32]],
            ) -> Result<(), tensorfold_lanes::Error> {
                Ok(())
            }
            fn release(&mut self, _s: *mut tensorfold_lanes::Stream<'_>) {}
        }

        let mut e = EngineSizing {
            g: fixture_geometry(),
            kv8: false,
            scratch_rows: 4096,
            taps: [0; 8],
            n_taps: 0,
            rollback_capable: true,
        };
        e.g.hidden = 4096;
        let mut d = MtpSizing {
            capacity: 512,
            depth: 3,
            trees: false,
            tap: [0],
            ring_bytes: 0,
            step_offset: 0,
            area_bytes: 0,
            stream_bytes: 0,
            scratch_bytes: 0,
            costs: [Cost { width: 0, ms: 0.0 }; MOST_WINDOW],
            step_ms: 0.0,
            n_costs: 0,
        };
        d.initialize_memory_sizes(&e).unwrap();
        let before = cache_bytes(&e, d.capacity, 0).unwrap();
        e.set_taps(d.taps()).unwrap();
        let own = 2 * d.capacity * d.kv_width(&e) * 2
            + 2 * e.g.hidden * 2
            + MAX_CHAIN_TOKENS * 4;
        assert_eq!(48 << 20, e.tap_bytes());
        assert_eq!(own + e.tap_bytes(), d.stream_bytes);
        let target = Fake::new();
        let wrapped = Drafted::init(
            Box::new(target),
            Box::new(MtpDrafter {
                tap: [0],
                stream_bytes: d.stream_bytes,
            }),
        )
        .unwrap();
        let reported = wrapped.stream_bytes(before).unwrap();
        assert_eq!(cache_bytes(&e, d.capacity, 0).unwrap() + own, reported);

        let mut l = LanesPlan {
            e: &e,
            capacity: d.capacity,
            page_tokens: 256,
            ring_bytes: d.area_bytes(),
            has_drafter: true,
            extra: 0,
        };
        let expected =
            pages_layout(&e, d.capacity, l.page_tokens, d.area_bytes(), 0);
        assert_eq!(
            expected,
            l.paged_layout((reported - before) as u64).unwrap()
        );
    }

}

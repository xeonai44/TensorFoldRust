//! The two checkpoint formats the family admits: the EXL3 trellises and the
//! release's own FP8 blocks and MXFP4.
//!
//! Host tests of `zig/src/families/deepseek_v41/format_test.zig` (237 lines).
//! The first three config tests live in [`crate::config`]'s tests; this module
//! mirrors the projection and release-name tests.

#[cfg(test)]
mod tests {
    use crate::config::Config;
    use crate::names;
    use crate::pack::{header_only, image, Error as PackError, Pack, Spec};
    use crate::projection::{self, Projection};

    fn pack_of(specs: &[Spec<'_>]) -> Pack {
        let bytes = image(specs).unwrap();
        let mut p = Pack::new();
        p.add_header_dump("model.safetensors", &bytes).unwrap();
        p
    }

    fn header_pack_of(specs: &[Spec<'_>]) -> Pack {
        let bytes = header_only(specs).unwrap();
        let mut p = Pack::new();
        p.add_header_dump("model.safetensors", &bytes).unwrap();
        p
    }

    /// Mirrors `format_test.zig:103  test "the release's own tensor shapes are
    /// admitted as they stand"`.
    #[test]
    fn the_releases_own_tensor_shapes_are_admitted_as_they_stand() {
        // the release's own shapes, as RELEASE-LAYOUTS.md measures them from
        // the drafter shards
        let p = header_pack_of(&[
            // dense FP8: E4M3 with one E8M0 scale per 32x32 block
            Spec { name: "wq_a.weight", dtype: "F8_E4M3", shape: &[1280, 5120], fill: 0 },
            Spec { name: "wq_a.scale", dtype: "F8_E8M0", shape: &[40, 160], fill: 0 },
            Spec { name: "wo_b.weight", dtype: "F8_E4M3", shape: &[5120, 8192], fill: 0 },
            Spec { name: "wo_b.scale", dtype: "F8_E8M0", shape: &[160, 256], fill: 0 },
            Spec { name: "shared.w2.weight", dtype: "F8_E4M3", shape: &[5120, 2304], fill: 0 },
            Spec { name: "shared.w2.scale", dtype: "F8_E8M0", shape: &[160, 72], fill: 0 },
            // routed experts: I8 holding two E2M1 codes a byte, one E8M0 scale
            // per 32 along K
            Spec { name: "w1.weight", dtype: "I8", shape: &[2304, 2560], fill: 0 },
            Spec { name: "w1.scale", dtype: "F8_E8M0", shape: &[2304, 160], fill: 0 },
            Spec { name: "w2.weight", dtype: "I8", shape: &[5120, 1152], fill: 0 },
            Spec { name: "w2.scale", dtype: "F8_E8M0", shape: &[5120, 72], fill: 0 },
        ]);
        let wq_a = projection::read(&p, "wq_a").unwrap();
        let Projection::Fp8Block { k, n, .. } = wq_a else {
            panic!("expected fp8_block");
        };
        assert_eq!(5120, k);
        assert_eq!(1280, n);
        let wo_b = projection::read(&p, "wo_b").unwrap();
        let Projection::Fp8Block { k, .. } = wo_b else {
            panic!("expected fp8_block");
        };
        assert_eq!(8192, k);
        let shared = projection::read(&p, "shared.w2").unwrap();
        let Projection::Fp8Block { k, .. } = shared else {
            panic!("expected fp8_block");
        };
        assert_eq!(2304, k);
        // an expert's stored width is half its logical K: 2560 bytes hold 5120
        // codes
        let w1 = projection::read(&p, "w1").unwrap();
        let Projection::Mxfp4 { k, n, .. } = w1 else {
            panic!("expected mxfp4");
        };
        assert_eq!(5120, k);
        assert_eq!(2304, n);
        let w2 = projection::read(&p, "w2").unwrap();
        let Projection::Mxfp4 { k, n, .. } = w2 else {
            panic!("expected mxfp4");
        };
        assert_eq!(2304, k);
        assert_eq!(5120, n);
    }

    /// Mirrors `format_test.zig:145  test "the release's dense FP8 blocks and
    /// its MXFP4 experts are admitted with their scales"`.
    #[test]
    fn the_releases_dense_fp8_blocks_and_its_mxfp4_experts_are_admitted_with_their_scales() {
        // a 64x96 E4M3 matrix with one E8M0 scale per 32x32 block: 2 x 3
        let p = pack_of(&[
            Spec { name: "dense.weight", dtype: "F8_E4M3", shape: &[64, 96], fill: 0 },
            Spec { name: "dense.scale", dtype: "F8_E8M0", shape: &[2, 3], fill: 0 },
            // an expert's 32x256 logical matrix as I8 [32,128], one E8M0 scale
            // per 32 of K
            Spec { name: "expert.weight", dtype: "I8", shape: &[32, 128], fill: 0 },
            Spec { name: "expert.scale", dtype: "F8_E8M0", shape: &[32, 8], fill: 0 },
        ]);
        let dense = projection::read(&p, "dense").unwrap();
        let Projection::Fp8Block { k, n, scale, .. } = dense else {
            panic!("expected fp8_block");
        };
        assert_eq!(96, k);
        assert_eq!(64, n);
        assert_eq!(p.get("dense.scale").unwrap(), scale);
        let expert = projection::read(&p, "expert").unwrap();
        let Projection::Mxfp4 { k, n, scale, .. } = expert else {
            panic!("expected mxfp4");
        };
        assert_eq!(256, k);
        assert_eq!(32, n);
        assert_eq!(p.get("expert.scale").unwrap(), scale);
        // the CUDA rank image executes only EXL3 trellises
        assert_eq!(Err(PackError::UnsupportedProjection), dense.cuda_group());
        assert_eq!(Err(PackError::UnsupportedProjection), expert.cuda_group());
    }

    /// Mirrors `format_test.zig:176  test "the release's Engram table is scaled
    /// a row at a time"`.
    #[test]
    fn the_releases_engram_table_is_scaled_a_row_at_a_time() {
        let p = pack_of(&[
            Spec { name: "embed.weight", dtype: "F8_E4M3", shape: &[64, 256], fill: 0 },
            Spec { name: "embed.scale", dtype: "F8_E8M0", shape: &[64, 8], fill: 0 },
        ]);
        let embed = projection::read(&p, "embed").unwrap();
        let Projection::Fp8Rows { k, n, .. } = embed else {
            panic!("expected fp8_rows");
        };
        assert_eq!(256, k);
        assert_eq!(64, n);
        assert_eq!(Err(PackError::UnsupportedProjection), embed.cuda_group());
    }

    /// Mirrors `format_test.zig:188  test "a release weight with a bad scale
    /// shape or the wrong dtype is refused"`.
    #[test]
    fn a_release_weight_with_a_bad_scale_shape_or_the_wrong_dtype_is_refused() {
        // a 64x64 matrix wants 2 x 2 blocked scales or 64 x 2 row scales; 4 x 2
        // is neither
        let p = pack_of(&[
            Spec { name: "dense.weight", dtype: "F8_E4M3", shape: &[64, 64], fill: 0 },
            Spec { name: "dense.scale", dtype: "F8_E8M0", shape: &[4, 2], fill: 0 },
        ]);
        assert_eq!(Err(PackError::BadScales), projection::read(&p, "dense"));
        // a missing scale is missing, not bad
        let q = pack_of(&[Spec {
            name: "dense.weight",
            dtype: "F8_E4M3",
            shape: &[64, 64],
            fill: 0,
        }]);
        assert_eq!(Err(PackError::MissingTensor), projection::read(&q, "dense"));
        // an expert's scales run one per 32 of K, not one per 32x32 block
        let r = pack_of(&[
            Spec { name: "expert.weight", dtype: "I8", shape: &[32, 128], fill: 0 },
            Spec { name: "expert.scale", dtype: "F8_E8M0", shape: &[1, 8], fill: 0 },
        ]);
        assert_eq!(Err(PackError::BadScales), projection::read(&r, "expert"));
        // an odd stored width cannot hold two codes a byte
        let s = pack_of(&[
            Spec { name: "expert.weight", dtype: "I8", shape: &[32, 7], fill: 0 },
            Spec { name: "expert.scale", dtype: "F8_E8M0", shape: &[32, 1], fill: 0 },
        ]);
        assert_eq!(Err(PackError::BadScales), projection::read(&s, "expert"));
        // a dtype the release does not use is refused
        let t = pack_of(&[
            Spec { name: "dense.weight", dtype: "F32", shape: &[64, 64], fill: 0 },
            Spec { name: "dense.scale", dtype: "F8_E8M0", shape: &[2, 2], fill: 0 },
        ]);
        assert_eq!(
            Err(PackError::UnsupportedProjection),
            projection::read(&t, "dense")
        );
    }

    /// Mirrors `format_test.zig:217  test "the release's names are the ones the
    /// release stores"`.
    #[test]
    fn the_releases_names_are_the_ones_the_release_stores() {
        assert_eq!(
            "layers.1.attn.wq_a.weight",
            names::release_name("layers.1", "attn.wq_a")
        );
        assert_eq!(
            "layers.1.ffn.experts.3.w2.weight",
            names::release_expert_name("layers.1", 3, names::ExpertProj::W2)
        );
        assert_eq!(
            "layers.14.engram.embed.weight",
            names::release_name("layers.14", "engram.embed")
        );
        let c = Config::default();
        let r = names::release_blocks(&c, 14, true).unwrap();
        let mut seen_embed = false;
        let mut seen_wkv = false;
        for s in r.items() {
            if s.proj == names::ReleaseProj::EngramEmbed {
                seen_embed = true;
            }
            if s.proj == names::ReleaseProj::EngramWkv {
                seen_wkv = true;
            }
        }
        assert!(seen_embed && seen_wkv);
        // a layer without Engram carries neither
        let r2 = names::release_blocks(&c, 2, true).unwrap();
        for s in r2.items() {
            assert!(s.proj != names::ReleaseProj::EngramEmbed);
            assert!(s.proj != names::ReleaseProj::EngramWkv);
        }
    }
}

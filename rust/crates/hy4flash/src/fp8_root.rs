//! Hy4-flash FP8 root module: host-side reachability check.
//!
//! Port of `zig/src/families/hy4_flash/fp8/root.zig` (68 lines): upstream's
//! root only re-exports the family's modules and has a test that references
//! each. The full `test { _ = ...; }` walk cannot be mirrored yet because the
//! group A modules (`engram_hash`, `engram_pack`, `memory`, `head`, `cache`,
//! `tp`, `vision`, `media`, `sample`, `pages`, `snap`, `batch`, `disk`,
//! `config`, `engram`, `logprobs`) and the device classes (`cuda_hc`,
//! `cuda_ihc`, `cuda_route`) are not ported in this tranche. This module
//! mirrors the group B declarations that are present; [`ROOT_GAP`] names the
//! withheld imports.

/// The root imports still waiting on group A or device tranches.
pub const ROOT_GAP: &[&str] = &[
    "config",
    "engram_hash",
    "engram_pack",
    "engram_pack_io",
    "memory",
    "cuda_hc",
    "cuda_ihc",
    "engram",
    "cuda_route",
    "cuda_head",
    "cuda_cache",
    "cuda_tp",
    "cuda_vision",
    "cuda_media",
    "cuda_sample",
    "cuda_pages",
    "cuda_snap",
    "cuda_batch",
    "cuda_disk",
    "logprobs",
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: mirrors the group B part of `root.zig:39`'s `test` walk by
    /// touching every host module this tranche ported from `fp8/`.
    #[test]
    fn port_added_group_b_root_walk() {
        let _ = crate::fp8_partition::MAX_WORLD;
        let _ = crate::fp8_index_weights::HEADS;
        let _ = crate::fp8_mla_weights::LATENT;
        let _ = crate::fp8_weights::FP8_EXPERTS_BLOCK;
        let _ = crate::fp8_weights_nvfp4::NVFP4_EXPERTS_WORDS;
        let _ = crate::fp8_engram_nvme::OpenSpec::new("x", 0, 1, 1);
        let _ = crate::fp8_engram_reader::DEFAULT_CACHE_ROWS;
        let _ = crate::fp8_index::RATIO_;
        let _ = crate::fp8_layer::MAX_SEGS;
        let _ = crate::fp8_layer_virtual::RankInfo {
            layer_idx: 0,
            rank: 0,
            world: 1,
        };
        let _ = crate::fp8_mla::ATTN_SMEM;
        let _ = crate::fp8_mlp::check_rows(0, 0);
        let _ = crate::fp8_model::PROMPT_ROWS;
        let _ = crate::fp8_native::MODEL_TYPE;
        let _ = crate::fp8_backend::PROMPT_ROWS_U32;
        let _ = crate::fp8_dfly::QW;
        let _ = crate::fp8_dfly_run::AttnMode::Dense;
        let _ = crate::fp8_follower::Error::BadPlan;
        let _ = crate::fp8_prof::Bucket::COUNT;
        let _ = crate::dfly_config::LAYERS;
        assert!(ROOT_GAP.contains(&"config"));
    }
}

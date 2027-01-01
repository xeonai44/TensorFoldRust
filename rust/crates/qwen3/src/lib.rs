//! Qwen3 dense host side: config, head declaration, reranker scoring, host
//! checks and the CUDA/Metal host geometry, scratch, admission and packing
//! rules.
//!
//! Port of `zig/src/families/qwen3` (host package; GPU/HIP/CUDA/Metal
//! execution is not ported).

pub mod checks;
pub mod config;
pub mod cuda_engine;
pub mod cuda_gemm;
pub mod cuda_lm;
pub mod cuda_native;
pub mod cuda_plan;
pub mod cuda_store;
pub mod cuda_weights;
pub mod engine;
pub mod forward_host;
pub mod head;
pub mod lane;
pub mod metal;
pub mod metal_batch;
pub mod metal_config;
pub mod metal_weights;
pub mod model;
pub mod names;
pub mod score;

/// The family root (upstream `qwen3.zig`, 35 lines): module aggregation and
/// its tests. `lane`'s host backend is a safe seam over the unported device
/// engines; `forward`, `prompt`, `native` and `engine`'s device `Engine` /
/// `model`'s HIP `Model` are device follow-ups; the host gates
/// (`engine::check_batch`, `cuda_plan`, `metal`, `model::interleave`) are ported.
#[cfg(test)]
mod family_root {
    /// Mirrors `qwen3.zig:24`.
    #[test]
    fn the_family_root_aggregates() {
        let _ = (
            std::any::type_name::<crate::config::Spec>(),
            std::any::type_name::<crate::names::Error>(),
            std::any::type_name::<crate::head::Rerank>(),
            std::any::type_name::<crate::score::Heads>(),
            std::any::type_name::<crate::checks::InputPin>(),
            std::any::type_name::<crate::engine::Error>(),
            std::any::type_name::<crate::model::Layout>(),
            std::any::type_name::<crate::lane::LaneError>(),
            std::any::type_name::<crate::cuda_plan::Scratch>(),
            std::any::type_name::<crate::metal::Dense>(),
        );
    }
}

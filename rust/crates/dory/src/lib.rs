//! Dory: the host side (port of `zig/src/families/dory`).

pub mod config;
pub mod cuda_backend;
pub mod cuda_disk;
pub mod cuda_model;
pub mod cuda_native;
pub mod cuda_pages;
pub mod cuda_snap;
pub mod cuda_weights;
pub mod decode_groups;
pub mod memory;
pub mod names;
/// The float64 forward the kernels and the CUDA model are checked against.
///
/// Upstream: `dory.zig:9  pub const ref` (Rust spells the raw identifier).
pub mod r#ref;
pub mod ref_fixture;
pub mod schedule;

#[cfg(test)]
mod rope_test;

pub use config::{Config, Kind, Quant};
pub use memory::{parameters, proj_bytes, stream_bytes, token_bytes, weight_bytes};
pub use schedule::{build, Schedule, Step, MAX_STEPS};

/// The family root (upstream dory.zig:1, 36 lines): the host module index and
/// its test aggregate. The CUDA modules (`cuda_model`, `cuda_backend`,
/// `cuda_snap`, its host paging plan (`cuda_pages.rs`) and `cuda_run`, `cuda_native`,
/// `cuda_disk`, `cuda_kernels`, `cuda_upload_test`) remain device/runtime
/// gaps; `cuda_weights.rs` ports the host scale-vector and BF16/MXFP8
/// admission subset, and `rope_test` is ported host-side in `rope_test.rs`.
#[cfg(test)]
mod family_root {
    /// Mirrors dory.zig:18: the root aggregates the host modules.
    #[test]
    fn the_family_root_aggregates() {
        let _ = (
            std::any::type_name::<crate::config::Config>(),
            std::any::type_name::<crate::names::Map<'static>>(),
            std::any::type_name::<crate::schedule::Step>(),
            std::any::type_name::<fn(&crate::config::Config, usize, usize) -> usize>(),
            std::any::type_name::<crate::r#ref::Weights>(),
        );
    }
}

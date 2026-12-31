//! Step-5 host side: config admission, snapshot piece planning, image patcher geometry
//! and vision tensor validation.
//!
//! Port of `zig/src/families/step5/` host modules (config, snapshot pieces/bytes,
//! state cache geometry, image window/crop geometry, vision host tensor validation).
//! Metal forward/kernels/model/weights, image resampling (float torch antialias weights
//! not exposed by core picture_resample) and container decoding are not part of this slice.

pub mod backend_host;
pub mod budget;
pub mod config;
pub mod forward_host;
pub mod image;
pub mod model_host;
pub mod residency;
pub mod snapshot;
pub mod tensor_shape;
pub mod vision_host;
pub mod weights_host;

/// The family root (upstream `step5.zig`, 18 lines): aggregation of the host
/// modules and their tests. `weights`, `Model` (`model.zig`), `forward`,
/// `backend` and `vision`'s GPU launches are not ported; host vision checks
/// live in `vision_host`.
#[cfg(test)]
mod family_root {
    /// Mirrors `step5.zig:14`.
    #[test]
    fn the_family_root_aggregates() {
        let _ = (
            std::any::type_name::<crate::config::Config>(),
            std::any::type_name::<crate::snapshot::CacheLayout>(),
            std::any::type_name::<crate::image::Piece>(),
            std::any::type_name::<crate::vision_host::Error>(),
        );
        let _ = crate::budget::caches as fn(u64, u64, Option<&str>, u64) -> _;
        let _ = crate::budget::longest as fn(&crate::config::Config, u64, usize) -> usize;
    }
}

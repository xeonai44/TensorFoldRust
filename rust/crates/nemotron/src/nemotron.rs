//! Nemotron-H (Nemotron 3.5 Lightning): the family root index.
//!
//! Port of `zig/src/families/nemotron/nemotron.zig` (55 lines). Upstream
//! re-exports the Metal modules and `Model`; the port's root lives in
//! `lib.rs`, and this module names the host-side modules and the root's test
//! aggregate. Metal-only modules stay `#[cfg(target_os = "macos")]` in
//! `lib.rs`; xpu device modules (`xpu_model`, `xpu_win`, `xpu_mtp`,
//! `xpu_engine`, `train_forward`) are represented by the host planning in
//! `xpu_host`.

pub use crate::config;
pub use crate::draft_ids;
pub use crate::glue_math;
pub use crate::glue_ref;
pub use crate::xpu;
pub use crate::xpu_config;

#[cfg(target_os = "macos")]
pub use crate::model::Model;

#[cfg(test)]
mod tests {
    /// Mirrors nemotron.zig:47: the root aggregates its modules.
    #[test]
    fn the_nemotron_root_aggregates() {
        let _ = (
            std::any::type_name::<crate::config::Config>(),
            std::any::type_name::<crate::draft_ids::Coverage>(),
            std::any::type_name::<fn(f32) -> u16>(),
            std::any::type_name::<crate::xpu_config::Config>(),
            std::any::type_name::<crate::xpu::Engine>(),
            std::any::type_name::<crate::prefill_w::Gathers>(),
            std::any::type_name::<crate::prefill_steps::Steps>(),
        );
        #[cfg(target_os = "macos")]
        let _ = (
            std::any::type_name::<crate::state::Kv>(),
            std::any::type_name::<fn(u16) -> f64>(),
            std::any::type_name::<crate::model::Model>(),
            std::any::type_name::<crate::timing::Timing>(),
            std::any::type_name::<crate::round_depth::Depth>(),
        );
    }
}

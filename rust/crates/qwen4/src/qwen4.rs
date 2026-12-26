//! Dense Qwen4 checkpoint admission and the shared Flash Next layer graph.
//!
//! Port of `zig/src/families/qwen4/qwen4.zig` (131 lines) — the root
//! re-exports for the ported family modules. Upstream's root test block
//! imports every family test; the port's `lib.rs` registers the ported set
//! and the checks below pin the root aliases (device-only modules stay gaps).

pub use crate::config;
pub use crate::quant;
pub use crate::arena;
pub use crate::weights;
pub use crate::graph;
pub use crate::batch_state;
pub use crate::mapped_admission;
pub use crate::native_admission;
pub use crate::serve_context;
pub use crate::profile;
pub use crate::cuda_storage;
pub use crate::state_layout;
pub use crate::hc_layout;
pub use crate::hc_native_contract;
pub use crate::metal_control;
#[cfg(target_os = "macos")]
pub use crate::metal_storage;
pub use crate::cuda_attention;
pub use crate::attention_plan;
pub use crate::metal_attention;
pub use crate::cuda_gdn;
pub use crate::gdn_reference;
pub use crate::gdn_contract;
pub use crate::metal_exlr8;
pub use crate::moe_contract;
pub use crate::ple_contract;
pub use crate::qsa_norm_contract;
pub use crate::qsa_scores_contract;
pub use crate::qsa_select_contract;
pub use crate::qsa_attn_contract;
pub use crate::qsa_backward;
pub use crate::qsa_control_source;
#[cfg(target_os = "macos")]
pub use crate::metal_ple;

// the T1522 host planning/geometry modules
pub use crate::metal_tfq6_layout;
pub use crate::vulkan_gdn;
pub use crate::vulkan_hc;
pub use crate::vulkan_ple;
pub use crate::vulkan_project;
pub use crate::vulkan_qsa;
pub use crate::vulkan_storage;
pub use crate::vulkan_tfp6;

/// Upstream qwen4.zig:63-64 aliases.
pub use crate::config::Config;
pub use crate::fields::Problem;

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the root aliases and the newly ported host modules are
    /// reachable through the family root.
    #[test]
    fn the_root_reexports_the_ported_family_modules() {
        assert_eq!(
            std::any::type_name::<Config>(),
            "tensorfold_qwen4::config::Config"
        );
        assert_eq!(
            std::any::type_name::<Problem>(),
            "tensorfold_qwen4::fields::Problem"
        );
        assert_eq!(vulkan_storage::allocation_bytes(2), Ok(4));
        assert_eq!(metal_tfq6_layout::SHARED_ID, 256);
        let _ = attention_plan::Plan::init;
        let _ = vulkan_qsa::GEOMETRY;
    }
}

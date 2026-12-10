//! Kimi K3 on Metal: KDA and MLA layers, latent MoE with MXFP4 experts,
//! attention residuals, mixed lane rounds.
//!
//! Port of `zig/src/families/kimi_k3/kimi_k3.zig` (19 lines) — the root's
//! public surface, grown tranche by tranche.

pub mod config;
pub mod experts;
pub mod forward;
pub mod layer;
pub mod parallel;
pub mod prepare;
pub mod kernels;
pub mod round;
pub mod shards;
pub mod state;
pub mod store;
pub mod weights;

#[cfg(test)]
mod family_root {
    //! The family root (upstream kimi_k3.zig, 19 lines): the module index
    //! plus its `refAllDecls` aggregate — every module named into the test
    //! binary. The engine/model halves upstream folds into main.zig's
    //! runner land with the serve tranche (the K3 engine entry is not a
    //! family file).

    #[test]
    fn the_family_root_aggregates() {
        let _ = (
            std::any::type_name::<crate::config::Config>(),
            std::any::type_name::<crate::parallel::Plan>(),
        );
        #[cfg(target_os = "macos")]
        let _ = std::any::type_name::<crate::store::Tensor>();
    }

    /// The Metal-bound modules.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_family_root_names_the_metal_modules() {
        let _ = (
            std::any::type_name::<crate::kernels::Kernels>(),
            std::any::type_name::<crate::shards::Shards>(),
            std::any::type_name::<crate::weights::Layer>(),
            std::any::type_name::<crate::prepare::Owned>(),
            std::any::type_name::<crate::state::State>(),
            std::any::type_name::<crate::round::Scratch>(),
            std::any::type_name::<crate::experts::Local<'_>>(),
            std::any::type_name::<crate::layer::Ctx<'_>>(),
            std::any::type_name::<crate::forward::Stage<'_>>(),
        );
    }
}

pub mod shard_header;

pub mod dsa_config;

pub mod core_safetensors;

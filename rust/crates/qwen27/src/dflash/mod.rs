//! The DFlash2 drafter: a separate five-layer GQA contract beside the
//! target's GDN (upstream `families/qwen27/dflash/`).
pub mod admit;
pub mod attention_host;
pub mod config;
pub mod draft;
pub mod execution;
pub mod fixtures;
pub mod lanes_backend;
pub mod generation;
pub mod operators;
pub mod runtime_frame;
pub mod round_gpu;
pub mod runtime_backend;
pub mod runtime_context;
pub mod runtime_head;
pub mod runtime_lattice;
pub mod runtime_model;
pub mod target;
pub mod session;
pub mod selector;
pub mod weights;

#[cfg(test)]
mod family_root {
    //! The dflash root (upstream dflash/root.zig, 22 lines): the module
    //! index plus its test aggregate. execution_test rides
    //! tests/dflash_exec.rs.

    #[test]
    fn the_dflash_root_aggregates() {
        let _ = (
            std::any::type_name::<crate::dflash::config::Config>(),
            std::any::type_name::<crate::dflash::weights::Graph>(),
            std::any::type_name::<crate::dflash::operators::Preparation>(),
            std::any::type_name::<crate::dflash::selector::Tree>(),
        );
        #[cfg(target_os = "macos")]
        let _ = std::any::type_name::<crate::dflash::session::Session>();
    }

    /// The runtime modules (upstream's `_ = runtime_head; ...`).
    #[cfg(target_os = "macos")]
    #[test]
    fn the_dflash_root_names_the_runtime_modules() {
        let _ = (
            std::any::type_name::<crate::dflash::runtime_head::Head>(),
            std::any::type_name::<crate::dflash::runtime_frame::Frame>(),
            std::any::type_name::<crate::dflash::runtime_model::Model>(),
            std::any::type_name::<crate::dflash::round_gpu::Matcher>(),
            std::any::type_name::<crate::dflash::generation::GenResult>(),
        );
    }
}

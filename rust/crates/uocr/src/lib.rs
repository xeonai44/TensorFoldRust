//! UOCR (Unlimited-OCR-2): the host side (port of `zig/src/families/uocr`).
//!
//! Ported host modules: config, gate, generate, preprocess, prompt, prompt_plan,
//! serve (host prefill gate), resize, and the host chat constants. Device modules
//! (`kernels`, `weights`, `vision`, `decoder`, `decoder_pass`) are not ported.

pub mod chat;
pub mod config;
pub mod decoder_host;
pub mod dots_tower;
pub mod gate;
pub mod generate;
pub mod preprocess;
pub mod prompt;
pub mod prompt_plan;
pub mod resize;
pub mod serve;
pub mod vision_host;

/// The family root (upstream `uocr.zig`, 17 lines): module aggregation and its
/// refAllDecls test. The device modules are listed as gaps in the crate docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// Upstream `config.zig:182  error.UnsupportedConfig`; the reason is the
    /// same string `problem` gives.
    UnsupportedConfig(&'static str),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::UnsupportedConfig(why) => f.write_str(why),
        }
    }
}
impl std::error::Error for ConfigError {}

#[cfg(test)]
mod family_root {
    /// Mirrors `uocr.zig:15` (`test { refAllDecls(@This()); }`) — every ported
    /// host module is reachable from the root.
    #[test]
    fn the_family_root_aggregates() {
        let _ = (
            std::any::type_name::<crate::gate::Verdict>(),
            std::any::type_name::<crate::generate::Guard>(),
            std::any::type_name::<crate::preprocess::Views>(),
            std::any::type_name::<crate::prompt::Prompt>(),
            std::any::type_name::<crate::prompt_plan::Plan>(),
            std::any::type_name::<crate::serve::HostModel>(),
            std::any::type_name::<crate::dots_tower::Marks>(),
            std::any::type_name::<crate::ConfigError>(),
        );
        assert_eq!(crate::chat::MODEL_TYPE, "unlimited-ocr");
        let _ = crate::config::ROPE_PAIRS;
        let _ = (crate::resize::bf16 as fn(f32) -> u16, crate::resize::widen as fn(u16) -> f32);
    }
}

//! Qwen3-ASR (0.6B, 1.7B): the audio tower and Qwen3 language model's host
//! side (port of `zig/src/families/qwen3_asr`). Device schedules are not ported.

pub mod case;
pub mod chunks;
pub mod config;
pub mod cuda_host;
pub mod forced;
pub mod lm;
pub mod mel;
pub mod names;
pub mod prompt;
pub mod ref_ops;
pub mod store;
pub mod tower;
pub mod tower_ref;
pub mod wav;

/// The package root (upstream `qwen3_asr.zig`, 24 lines): every host module
/// is reachable and its tests are aggregated. The float64 reference tower
/// (`tower_ref`), the host schedule/weights/buffers seams (`tower`, `lm`) and
/// the `schedule_test`/`lm_test` host walks are ported; only the real device
/// runners, backend caches and allocators remain GPU follow-ups.
#[cfg(test)]
mod family_root {
    /// Mirrors `qwen3_asr.zig:15`.
    #[test]
    fn the_family_root_aggregates() {
        let _ = (
            std::any::type_name::<crate::config::Config>(),
            std::any::type_name::<crate::chunks::Plan>(),
            std::any::type_name::<crate::mel::Features>(),
            std::any::type_name::<crate::wav::Error>(),
            std::any::type_name::<crate::names::Want>(),
            std::any::type_name::<crate::ref_ops::Points>(),
            std::any::type_name::<crate::case::Match>(),
            std::any::type_name::<crate::tower::Act>(),
            std::any::type_name::<crate::lm::Splice>(),
            std::any::type_name::<crate::forced::Top>(),
        );
        assert_eq!(crate::prompt::AUDIO_PAD, "<|audio_pad|>");
    }
}

/// The XPU root (upstream `qwen3_asr_xpu.zig`, 11 lines): the host package
/// plus the Intel GPU model, which is not ported.
pub mod xpu_root {
    /// Mirrors `qwen3_asr_xpu.zig:9`.
    #[cfg(test)]
    #[test]
    fn the_xpu_root_re_exports_the_host_package() {
        let _ = std::any::type_name::<crate::config::Config>();
        let _ = crate::names::TOWER;
    }
}

//! Nemotron 3.5 Transcribe's audio encoder host side: config admission, the
//! WAV reader, the streaming speaker cache, the weights layout and the kernel
//! source registry.
//!
//! Port of `zig/src/families/nemo_audio/nemo_audio.zig` (16 lines) and its
//! modules. The port is a pure host crate: the CUDA device orchestration of
//! `encoder.zig` and the kernel launches of `kernels.zig` stay out of this
//! tranche (the copied kernel sources live under `rust/kernels/cuda/`), while
//! every host-visible type, constant, admission rule, layout table and UI
//! error is kept.

pub mod config;
pub mod encoder;
pub mod kernels;
pub mod speaker;
pub mod wav;
pub mod weights;

pub use config::Config;
pub use encoder::{Dump, DumpSink, Kind};

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream `nemo_audio.zig:9`'s test block only imports the modules so
    /// their tests run. The port's module declarations compile all of them;
    /// this pin checks the root's re-exports and the linked geometry.
    #[test]
    fn nemo_audio_module_surface_matches_upstream() {
        assert_eq!(encoder::ASR_ROWS, 600);
        assert_eq!(encoder::SPK_ROWS, 828);
        const {
            assert!(encoder::SPK_ROWS <= kernels::ATTENTION_ROWS);
            assert!(encoder::SPK_ROWS <= weights::ROPE_ROWS);
        }
        assert_eq!(Config::RATE as u32, wav::RATE);
        assert_eq!(kernels::FUNCTIONS.len(), 8);
        assert_eq!(kernels::SOURCES.len(), 5);
    }
}

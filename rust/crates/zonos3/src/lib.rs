//! Zonos 3: the host side (port of `zig/src/families/zonos3`).

pub mod config;
pub mod features;
pub mod codec;
pub mod codec_weights;
pub mod quantizer;
pub mod engine;
pub mod host;
pub mod generation;
pub mod npy;
pub mod prompt;
pub mod release;
pub mod request;
pub mod sampler;
pub mod speech;
pub mod voices;

#[cfg(test)]
mod tests {
    /// Mirrors `zonos3.zig:29`'s root import block (`port-added`: the host
    /// modules compile and the root's geometry stays linked; the CUDA
    /// `weights`/`kernels`/`engine`/`codec_weights`/`quantizer` and `codec`
    /// launches remain device-bound gaps).
    #[test]
    fn zonos3_root_imports_and_geometry_stay_linked() {
        use super::*;
        assert_eq!(config::LAYERS, 11);
        assert_eq!(config::CODEBOOKS, 10);
        assert!(config::uses_gdn(0) && !config::uses_gdn(3));
        assert_eq!(features::MEL_BINS, 80);
        assert_eq!(sampler::Sampling::default().temperature, request::TEMPERATURE);
        assert_eq!(release::DEFAULT_DECODER, "keep2_plain");
        assert!(npy::parse(b"not npy").is_err());
        assert_eq!(prompt::BOS, 2);
        assert_eq!(speech::pcm16(0.0), 0);
        assert_eq!(voices::MAX_VOICES, 256);
        let _ = std::mem::size_of::<generation::Generated>();
    }
}

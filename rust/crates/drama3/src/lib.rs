//! Drama 3: the host side (port of `zig/src/families/drama3`).

pub mod codec_load;
pub mod codec_map;
pub mod codec_net;
pub mod codec_schema;
pub mod config;
pub mod common;
pub mod completion;
pub mod kv_state;
pub mod load_limit;
pub mod quant_format;
pub mod quant_reference;
pub mod reference_rows;
pub mod speech_decode;
pub mod weight_names;
pub mod reference_cache;
pub mod replay;
pub mod speed_probe;
pub mod drama_reference;
pub mod guidance;
pub mod model;
pub mod prompt;
pub mod shards;

#[cfg(test)]
mod tests {
    /// Mirrors `drama3.zig:26`'s root import block (`port-added`: the host
    /// modules compile and the root's constants stay linked; the CUDA engine,
    /// weights, kernels and codec launch modules remain device-bound gaps).
    #[test]
    fn drama3_root_imports_and_geometry_stay_linked() {
        use super::*;
        assert_eq!(config::HIDDEN, 2048);
        assert_eq!(config::FRAME_WIDTH, [0i32; config::FRAME_WIDTH].len());
        assert_eq!(codec_net::SAMPLES_PER_FRAME, 2048);
        assert_eq!(codec_net::Options::default().max_chunk, 32);
        assert!(!weight_names::expert(0, 0, "gate_proj", "").is_empty());
        assert!(common::Options::default().validate_prefill().is_ok());
        assert!(codec_schema::count("vq.table").is_ok());
        let _ = codec_map::fold(&mut [], &[]);
        let _ = completion::State::default();
        let _ = kv_state::State::default();
    }
}

//! Idol: the host side (port of `zig/src/families/idol`).

pub mod birefnet;
pub mod birefnet_decoder;
pub mod birefnet_erf;
pub mod birefnet_reference;
pub mod birefnet_weights;
pub mod case_file;
pub mod config;
pub mod decode;
pub mod decode_reference;
pub mod decode_trace;
pub mod decoder;
pub mod decoder_config;
pub mod decoder_weights;
pub mod dino;
pub mod dino_config;
pub mod dino_host;
pub mod dino_model;
pub mod dino_reference;
pub mod dino_weights;
pub mod gaussian;
pub mod host;
pub mod model;
pub mod octree;
pub mod photo;
pub mod picture;
pub mod preprocess;
pub mod reference;
pub mod run_flags;
pub mod run_noise;
pub mod torch_rng;
pub mod vae;
pub mod vae_weights;
pub mod weights;

/// Round `n` up to a multiple of `to` (upstream `std.mem.alignForward`).
pub(crate) const fn align_const(n: usize, to: usize) -> usize {
    n.div_ceil(to) * to
}

/// Round `n` up to the 256-byte GPU buffer alignment.
pub(crate) const fn align_256(n: usize) -> usize {
    align_const(n, 256)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors idol.zig:46's root `test { _ = ...; }` import block. Port-added
    /// runtime assertions stand in for the compile-time imports: every host
    /// module is wired and the shared geometry agrees across modules.
    #[test]
    fn the_idol_root_wires_every_host_module() {
        assert_eq!(12294, config::JOINT_ROWS);
        assert_eq!(26, config::MODULATED);
        assert_eq!([3456usize, 1920, 960, 480], birefnet_decoder::LEVEL_IN);
        assert_eq!(5760, birefnet_weights::SQUEEZE_IN);
        assert_eq!(4101, dino_config::ROWS);
        assert_eq!(192usize, birefnet_weights::EMBED);
        assert!(decoder_weights::later(
            "gs.blocks.0.self_attn.to_qkv.weight",
            2
        ));
        assert!(decoder::scratch_bytes(1) > 0);
        assert!(model::scratch_bytes() > 0);
        assert!(decode::Timing::default().octree == 0.0);
        assert!(decode_trace::Trace::default().parents[0].is_empty());
        assert_eq!(0, decode_reference::counts(&[1], &[1], 1).rows);
        assert_eq!(1024, preprocess::SIZE);
        assert_eq!(16384, preprocess::MAX_CROP_SIDE);
        assert_eq!(1024, picture::SIDE);
        assert_eq!(4101, vae::ROWS);
        assert_eq!(128, vae::CHANNELS);
        assert_eq!(32, vae_weights::LATENT_CHANNELS);
        assert_eq!(256, weights::ALIGNMENT);
        assert!(photo::is_photo("a.png"));
        assert_eq!(Ok(50), run_flags::steps("50"));
    }
}

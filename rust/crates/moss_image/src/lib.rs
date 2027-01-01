//! MOSS image: the host side (port of `zig/src/families/moss_image`).

pub mod config;
pub mod decoder;
pub mod encoder;
pub mod encoder_config;
pub mod generate;
pub mod host;
pub mod lora;
pub mod lora_file;
pub mod model;
pub mod noise;
pub mod png;
pub mod reference;
pub mod schedule;
pub mod serving;
pub mod weights_plan;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    /// Mirrors `moss_image.zig:22`'s root import block (`port-added`: the
    /// host modules compile and the root's constants stay linked; the device
    /// `weights`/`kernels`/`generate` launches remain gaps).
    #[test]
    fn moss_image_root_imports_and_geometry_stay_linked() {
        assert_eq!(config::HIDDEN, 3072);
        assert_eq!(encoder_config::HIDDEN, 4096);
        assert_eq!(decoder::LATENT_CHANNELS, 32);
        assert_eq!(model::Scratch::of(1, 1).unwrap().parts.len(), 17);
        assert_eq!(
            lora_file::split("x.lora_down.weight").unwrap().0,
            "x"
        );
        let _ = encoder::format("x");
    }

    /// The port's SplitMix64 generator (Zig's DefaultPrng stream is not
    /// reproduced; the walks are properties, not frozen vectors).
    pub struct Rng(u64);

    impl Rng {
        pub fn new(seed: u64) -> Rng {
            Rng(seed)
        }

        pub fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// A value in `[0, 1)`.
        pub fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }

        /// A value in `[-1, 1)`.
        pub fn norm(&mut self) -> f32 {
            self.unit() * 2.0 - 1.0
        }
    }
}

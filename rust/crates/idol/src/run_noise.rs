//! Where a tf-idol-generate run's VAE posterior noise came from, as its JSON
//! record reports it.
//!
//! Port of `zig/src/families/idol/run_noise.zig` (25 lines).

/// Where the VAE posterior noise came from.
///
/// Upstream: `run_noise.zig:4  pub const VaeNoise`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaeNoise {
    /// The native seeded generator.
    Native,
    /// The `--noise` file's `noise` tensor.
    Given,
    /// `--features` skipped both encoders.
    Unused,
}

impl VaeNoise {
    /// A `--noise` file without `noise` (only `latent` and `camera`) leaves
    /// the posterior's noise native.
    ///
    /// Upstream: `run_noise.zig:13  pub fn of`.
    pub fn of(features_given: bool, noise_tensor: bool) -> VaeNoise {
        if features_given {
            return VaeNoise::Unused;
        }
        if noise_tensor {
            VaeNoise::Given
        } else {
            VaeNoise::Native
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors run_noise.zig:19: a `--noise` file reports given posterior
    /// noise only when it holds a noise tensor.
    #[test]
    fn a_noise_file_reports_given_posterior_noise_only_when_it_holds_a_noise_tensor() {
        // --noise with `latent` and `camera` alone: the encoder drew native
        // noise, and the record says so.
        assert_eq!(VaeNoise::of(false, false), VaeNoise::Native);
        assert_eq!(VaeNoise::of(false, true), VaeNoise::Given);
        assert_eq!(VaeNoise::of(true, true), VaeNoise::Unused);
        assert_eq!(VaeNoise::of(true, false), VaeNoise::Unused);
    }
}

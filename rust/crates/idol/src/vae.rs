//! Idol's image encoder on Metal: FLUX.2's VAE encoder in fp32, a 1024 x 1024
//! picture to the condition's 4,101 rows.
//!
//! Port of `zig/src/families/idol/vae.zig` (233 lines). The pure host side is
//! ported here: the geometry, the condition-row counts and the encoder gate.
//! Gap: the Metal `Encoder` (load, encode, pipelines, buffers) is not ported.

use crate::reference::{matching, within, Match};
use crate::vae_weights::WIDTHS;

/// The picture the encoder sees, its latent grid, and the condition rows: 5
/// zero rows, then a row a 2 x 2 patch.
///
/// Upstream: `vae.zig:10  pub const size`.
pub const SIZE: usize = 1024;
/// Upstream: `vae.zig:11  pub const latent`.
pub const LATENT: usize = SIZE / 8;
/// Upstream: `vae.zig:12  pub const pad`.
pub const PAD: usize = 5;
/// Upstream: `vae.zig:13  pub const rows`.
pub const ROWS: usize = PAD + (LATENT / 2) * (LATENT / 2);
/// Upstream: `vae.zig:14  pub const channels`.
pub const CHANNELS: usize = 4 * crate::vae_weights::LATENT_CHANNELS;

/// The widest picture tensor: the first stage's 1024 x 1024 x 128.
///
/// Upstream: `vae.zig:22  const most`.
pub const MOST: usize = SIZE * SIZE * WIDTHS[0];

/// Seconds of each step.
///
/// Upstream: `vae.zig:16  pub const Timing`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub wall: f64,
    pub gpu: f64,
}

/// The encoder's gate against the float64 ruler: worst row and 1 - cosine
/// within twice the SDK's own, rows of 128.
///
/// Upstream: `vae.zig:190  pub const Verdict`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verdict {
    pub ours: Match,
    pub sdk: Match,
    pub pass: bool,
}

/// Upstream: `vae.zig:192  pub fn gate`.
///
/// # Panics
/// When the slices do not hold [`ROWS`] rows of [`CHANNELS`] values.
#[must_use]
pub fn gate(ours: &[f32], sdk: &[f32], ruler: &[f32]) -> Verdict {
    let n = ROWS * CHANNELS;
    assert!(ours.len() == n && sdk.len() == n && ruler.len() == n);
    let o = matching(&ours[PAD * CHANNELS..], &ruler[PAD * CHANNELS..], CHANNELS);
    let s = matching(&sdk[PAD * CHANNELS..], &ruler[PAD * CHANNELS..], CHANNELS);
    let zeros = ours[..PAD * CHANNELS].iter().all(|&z| z == 0.0);
    Verdict {
        ours: o,
        sdk: s,
        pass: zeros && within(o, s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors vae.zig:201: the encoder's scratch fits a GPU buffer and the
    /// rows are the denoiser's condition rows.
    #[test]
    fn the_encoders_scratch_fits_a_gpu_buffer_and_the_rows_are_the_denoisers_condition_rows() {
        assert_eq!(4101, ROWS);
        assert_eq!(128, CHANNELS);
        const { assert!(4 * MOST * 4 < 1 << 33) };
    }

    /// Mirrors vae.zig:207: a planted mismatch in one condition row fails the
    /// encoder's gate, as does a padding row not zero.
    #[test]
    fn a_planted_mismatch_in_one_condition_row_fails_the_encoders_gate_as_does_a_padding_row_not_zero() {
        let n = ROWS * CHANNELS;
        let mut ruler = vec![0.0f32; n];
        let mut sdk = vec![0.0f32; n];
        let mut ours = vec![0.0f32; n];
        // splitmix64 in place of Zig's DefaultPrng: uniform f32 in [-1, 1]
        let mut state: u64 = 11;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        for i in 0..n {
            let z = i < PAD * CHANNELS;
            let r = if z { 0.0 } else { next() };
            ruler[i] = r;
            sdk[i] = r * (1.0 + 4e-3 * next());
            ours[i] = r * (1.0 + 1e-6 * next());
        }
        assert!(gate(&ours, &sdk, &ruler).pass);
        let row = 2000;
        for o in &mut ours[row * CHANNELS..][..CHANNELS] {
            *o *= 1.02;
        }
        let v = gate(&ours, &sdk, &ruler);
        assert!(!v.pass);
        assert!(v.ours.worst_row > 0.019);
        for (o, &r) in ours[row * CHANNELS..][..CHANNELS]
            .iter_mut()
            .zip(&ruler[row * CHANNELS..][..CHANNELS])
        {
            *o = r;
        }
        assert!(gate(&ours, &sdk, &ruler).pass);
        ours[3 * CHANNELS + 7] = 1e-3;
        assert!(!gate(&ours, &sdk, &ruler).pass);
    }
}

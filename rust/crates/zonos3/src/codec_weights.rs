//! ZONOS3's codec decoder weights: the published geometry constants and the
//! host synthesis-matrix builder (windowed inverse real FFT, periodic Hann).
//!
//! Port of the host half of `zig/src/families/zonos3/cuda/codec_weights.zig`
//! (constants `:5-27`, `synthesis` `:135`, inline walk `:295` mirrored). The
//! CUDA loader and device buffers stay device-bound gaps.

/// Latent width of the ten quantizers and the residual tables.
///
/// Upstream: `cuda/codec_weights.zig:6  pub const latent_dim`.
pub const LATENT_DIM: usize = 1024;
/// The semantic head's and the iSTFT head's width, and stages 2..8's.
///
/// Upstream: `cuda/codec_weights.zig:7  pub const width`.
pub const WIDTH: usize = 768;
/// ConvNeXt hidden width.
///
/// Upstream: `cuda/codec_weights.zig:8  pub const hidden`.
pub const HIDDEN: usize = 2048;
/// Codes a codebook holds.
///
/// Upstream: `cuda/codec_weights.zig:9  pub const codebook_size`.
pub const CODEBOOK_SIZE: usize = 4096;
/// Width of one quantizer code.
///
/// Upstream: `cuda/codec_weights.zig:10  pub const codebook_dim`.
pub const CODEBOOK_DIM: usize = 8;
/// Residual codebooks past the semantic one.
///
/// Upstream: `cuda/codec_weights.zig:11  pub const residuals`.
pub const RESIDUALS: usize = 9;
/// Semantic decoder blocks.
///
/// Upstream: `cuda/codec_weights.zig:12  pub const sem_blocks`.
pub const SEM_BLOCKS: usize = 4;
/// Head blocks.
///
/// Upstream: `cuda/codec_weights.zig:13  pub const head_blocks`.
pub const HEAD_BLOCKS: usize = 8;
/// Internal samples a head frame (44160 Hz / 240).
///
/// Upstream: `cuda/codec_weights.zig:14  pub const hop`.
pub const HOP: usize = 184;
/// The two head transform sizes.
///
/// Upstream: `cuda/codec_weights.zig:15  pub const n_ffts`.
pub const N_FFTS: [usize; 2] = [736, 2208];
/// FIR resampler taps.
///
/// Upstream: `cuda/codec_weights.zig:16  pub const fir`.
pub const FIR: usize = 127;
/// Resampler input columns.
///
/// Upstream: `cuda/codec_weights.zig:17  pub const resample_in`.
pub const RESAMPLE_IN: usize = 736;
/// Resampler output rows.
///
/// Upstream: `cuda/codec_weights.zig:18  pub const resample_out`.
pub const RESAMPLE_OUT: usize = 735;
/// Resampler stored taps per output row.
///
/// Upstream: `cuda/codec_weights.zig:19  pub const resample_taps`.
pub const RESAMPLE_TAPS: usize = 770;

/// One transformer stage's shape.
///
/// Upstream: `cuda/codec_weights.zig:21  pub const StageShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageShape {
    pub r#in: usize,
    pub d: usize,
    pub ff: usize,
    pub ctx: usize,
    pub out: usize,
    pub layers: usize,
}

/// The five transformer stages, 15 Hz to 240 Hz; out 0: the last stage's
/// features feed the head as they are.
///
/// Upstream: `cuda/codec_weights.zig:24  pub const stages`.
pub const STAGES: [StageShape; 5] = [
    StageShape {
        r#in: 1024,
        d: 1280,
        ff: 5120,
        ctx: 150,
        out: 1280,
        layers: 2,
    },
    StageShape {
        r#in: 640,
        d: 768,
        ff: 3072,
        ctx: 300,
        out: 768,
        layers: 2,
    },
    StageShape {
        r#in: 384,
        d: 768,
        ff: 3072,
        ctx: 480,
        out: 768,
        layers: 2,
    },
    StageShape {
        r#in: 384,
        d: 768,
        ff: 3072,
        ctx: 480,
        out: 768,
        layers: 2,
    },
    StageShape {
        r#in: 384,
        d: 768,
        ff: 3072,
        ctx: 480,
        out: 0,
        layers: 2,
    },
];

/// The synthesis builder's refusals (upstream's inferred error set plus a
/// safe window-length contract).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthesisError {
    ZeroSize,
    ShortWindow,
}

impl std::fmt::Display for SynthesisError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SynthesisError::ZeroSize => "ZeroSize",
            SynthesisError::ShortWindow => "ShortWindow",
        })
    }
}

impl std::error::Error for SynthesisError {}

/// The windowed inverse real FFT as a matrix `[n][n + 2]` over
/// `[real | imaginary]` bins, periodic Hann, plus the window squared.
///
/// Upstream: `cuda/codec_weights.zig:135  fn synthesis`.
///
/// Labelled adaptation: the allocator argument is an owned `Vec`, and the
/// caller's `win2` slice is bounds-checked against `n`.
///
/// # Errors
/// [`SynthesisError::ZeroSize`] for `n == 0` and [`SynthesisError::ShortWindow`]
/// when `win2.len() < n`.
pub fn synthesis(n: usize, win2: &mut [f32]) -> Result<Vec<f32>, SynthesisError> {
    if n == 0 {
        return Err(SynthesisError::ZeroSize);
    }
    if win2.len() < n {
        return Err(SynthesisError::ShortWindow);
    }
    let half = n / 2 + 1;
    let mut m = vec![0f32; n * 2 * half];
    let nf = n as f64;
    for t in 0..n {
        let win = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * t as f64 / nf).cos();
        win2[t] = (win * win) as f32;
        for k in 0..half {
            let edge = k == 0 || k == n / 2;
            let gain = (if edge { 1.0 } else { 2.0 }) * win / nf;
            let angle = 2.0 * std::f64::consts::PI * ((k * t) % n) as f64 / nf;
            m[t * 2 * half + k] = (gain * angle.cos()) as f32;
            m[t * 2 * half + half + k] = if edge {
                0.0
            } else {
                (-gain * angle.sin()) as f32
            };
        }
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda/codec_weights.zig:295` "synthesis: a lone DC bin gives
    /// the window over n".
    #[test]
    fn synthesis_a_lone_dc_bin_gives_the_window_over_n() {
        let mut win2 = [0f32; 8];
        let m = synthesis(8, &mut win2).expect("synthesis");
        for n in 0..8usize {
            let win = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / 8.0).cos();
            assert!((m[n * 10] - (win / 8.0) as f32).abs() <= 1e-7);
            assert!((win2[n] - (win * win) as f32).abs() <= 1e-7);
            assert_eq!(m[n * 10 + 5], 0.0);
        }
    }
}

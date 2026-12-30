//! ZONOS3's codec quantizer host helper: teacher rows averaged onto a lane's
//! first frames.
//!
//! Port of the host half of `zig/src/families/zonos3/cuda/quantizer.zig`
//! (`lane_frames`/`codebooks` `:12-13`, `pool` `:27`, inline walk `:201`
//! mirrored). The CUDA quantizer, its probe and device buffers stay
//! device-bound gaps.

use crate::codec_weights::{LATENT_DIM, RESIDUALS};

/// The frames a teacher lane's rows pool onto.
///
/// Upstream: `cuda/quantizer.zig:12  pub const lane_frames`.
pub const LANE_FRAMES: usize = 300;
/// Codebooks a frame carries: the semantic one plus the residuals.
///
/// Upstream: `cuda/quantizer.zig:13  pub const codebooks`.
pub const CODEBOOKS: usize = 1 + RESIDUALS;

/// The pooling refusals (upstream's inferred error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadTeacherRows,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadTeacherRows => "BadTeacherRows",
        })
    }
}

impl std::error::Error for Error {}

/// The teacher's rows averaged onto the lane's first `frames` frames: a
/// window two frames wide each.
///
/// Upstream: `cuda/quantizer.zig:27  pub fn pool`.
///
/// # Errors
/// [`Error::BadTeacherRows`] for zero frames, past [`LANE_FRAMES`], zero
/// rows, or rows not a multiple of the latent width.
pub fn pool(ssl: &[f32], frames: usize) -> Result<Vec<f32>, Error> {
    let d = LATENT_DIM;
    let rows = ssl.len() / d;
    if rows == 0 || ssl.len() % d != 0 || frames == 0 || frames > LANE_FRAMES {
        return Err(Error::BadTeacherRows);
    }
    let mut out = vec![0f32; frames * d];
    let ratio: f32 = rows as f32 / LANE_FRAMES as f32;
    let limit: f32 = rows as f32;
    let mut sum = vec![0f64; d];
    for f in 0..frames {
        let centre = (f as f32 + 0.5) * ratio;
        let left = (centre - ratio).max(0.0).min(limit);
        let right = (centre + ratio).max(0.0).min(limit);
        sum.fill(0.0);
        let mut cell: usize = left.floor() as usize;
        while cell < rows && (cell as f32) < right {
            let lo = left.max(cell as f32);
            let hi = right.min((cell + 1) as f32);
            let part: f64 = f64::from(hi - lo);
            for (s, &v) in sum.iter_mut().zip(&ssl[cell * d..][..d]) {
                *s += part * f64::from(v);
            }
            cell += 1;
        }
        let span: f64 = f64::from(right - left);
        for (o, &s) in out[f * d..][..d].iter_mut().zip(&sum) {
            *o = (s / span) as f32;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda/quantizer.zig:201` "pool: each frame averages a window
    /// two frames wide, clipped at the lane's ends".
    #[test]
    fn pool_each_frame_averages_two_frame_window_clipped_at_lane_ends() {
        let d = LATENT_DIM;
        // 600 teacher rows on 300 frames: two rows a frame, each window four rows
        let mut ssl = vec![0f32; 600 * d];
        for (r, row) in ssl.chunks_exact_mut(d).enumerate() {
            row.fill(r as f32);
        }
        let got = pool(&ssl, 3).expect("pool");
        assert!((got[0] - 1.0).abs() <= 1e-6); // rows 0..2 (the window starts before the lane)
        assert!((got[d] - 2.5).abs() <= 1e-6); // rows 1..4
        assert!((got[2 * d] - 4.5).abs() <= 1e-6); // rows 3..6
    }
}

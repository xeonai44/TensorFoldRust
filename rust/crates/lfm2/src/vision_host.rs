//! LFM2-VL vision tower host planning: position table resize (torch's
//! antialiased bilinear interpolate) and shape admission.
//!
//! Port of the host-testable parts of `zig/src/families/lfm2/vision.zig`
//! (`finite`, `weights`, `resize`, `resizePositions` math). CUDA kernels, the
//! tower forward and the pinned weights need a device and are not part of this
//! slice.

use crate::config::Vision;

/// A 512-pixel tile, or a thumbnail of at most 256 tokens.
pub const PATCHES_MOST: usize = 1024;
/// `max_tiles` and the thumbnail.
pub const TILES_MOST: usize = crate::image::MAX_GRID + 1;
/// A picture's bf16 patches, 256-byte aligned.
pub const PX_BYTES: usize = 2 * TILES_MOST * PATCHES_MOST * crate::image::PATCH_WIDTH;

/// Every value finite: the resize skips zero weights, so a NaN or infinity
/// there must not be dropped silently.
///
/// Upstream: `vision.zig:192  fn finite`.
#[must_use]
pub fn finite(values: &[f32]) -> bool {
    values.iter().all(|x| x.is_finite())
}

/// The tower's shape checks from `Vision.init`, without a device: hidden and
/// head split, norm width, downsample 2, square patch grid and channel width.
///
/// Upstream: `vision.zig:51  Vision.init` shape refusal.
///
/// # Errors
/// [`VisionError::VisionShape`].
pub fn check_shape(c: &Vision) -> Result<(), VisionError> {
    let dim = c.hidden / c.heads;
    let side = (c.num_patches as f64).sqrt() as usize;
    if dim * c.heads != c.hidden
        || c.hidden > 768
        || c.downsample != 2
        || side * side != c.num_patches
        || c.channels * c.patch * c.patch != crate::image::PATCH_WIDTH
    {
        return Err(VisionError::VisionShape);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionError {
    VisionShape,
}

impl std::fmt::Display for VisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("VisionShape")
    }
}

impl std::error::Error for VisionError {}

/// torch's antialiased bilinear weights from `from` samples to `to`
/// (align_corners false), `[to][from]`.
///
/// Upstream: `vision.zig:203  fn weights`.
#[must_use]
pub fn weights(from: usize, to: usize) -> Vec<f64> {
    let mut out = vec![0f64; to * from];
    let scale = from as f64 / to as f64;
    let support = scale.max(1.0);
    let inv = 1.0 / scale.max(1.0);
    for (i, row) in out.chunks_exact_mut(from).enumerate() {
        let center = scale * (i as f64 + 0.5);
        let lo = (center - support + 0.5).max(0.0) as usize;
        let hi = ((center + support + 0.5) as usize).min(from);
        let mut total: f64 = 0.0;
        for (j, cell) in row.iter_mut().enumerate().take(hi).skip(lo) {
            *cell = (1.0 - (j as f64 - center + 0.5).abs() * inv).max(0.0);
            total += *cell;
        }
        if total != 0.0 {
            for cell in &mut row[lo..hi] {
                *cell /= total;
            }
        }
    }
    out
}

/// `F.interpolate(bilinear, antialias)` `[side, side, c] -> [h, w, c]`: a
/// column at a time, zero weights skipped.
///
/// Upstream: `vision.zig:230  fn resize`.
#[must_use]
pub fn resize(table: &[f32], side: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let wy = weights(side, h);
    let wx = weights(side, w);
    let mut out = vec![0f32; h * w * c];
    let mut across = vec![0f64; side * c];
    let mut sum = vec![0f64; c];
    for x in 0..w {
        across.fill(0.0);
        for i in 0..side {
            for (j, &f) in wx[x * side..x * side + side].iter().enumerate() {
                if f == 0.0 {
                    continue;
                }
                for k in 0..c {
                    across[i * c + k] += f * table[(i * side + j) * c + k] as f64;
                }
            }
        }
        for y in 0..h {
            sum.fill(0.0);
            for (i, &f) in wy[y * side..y * side + side].iter().enumerate() {
                if f == 0.0 {
                    continue;
                }
                for k in 0..c {
                    sum[k] += f * across[i * c + k];
                }
            }
            for k in 0..c {
                out[(y * w + x) * c + k] = sum[k] as f32;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `vision.zig:248  test "a position table with a NaN or an infinity is refused"`.
    #[test]
    fn a_position_table_with_a_nan_or_an_infinity_is_refused() {
        let mut table = [0.5f32, -1.0, 0.0, 3.0];
        assert!(finite(&table));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            table[2] = bad;
            assert!(!finite(&table));
        }
    }

    /// Upstream: `vision.zig:314  test "position rows resize as torch's antialiased bilinear interpolate"`.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn position_rows_resize_as_torchs_antialiased_bilinear_interpolate() {
        let side = 16usize;
        let c = 3usize;
        let mut table = vec![0f32; side * side * c];
        for i in 0..side {
            for j in 0..side {
                for k in 0..c {
                    table[(i * side + j) * c + k] = (0.37 * i as f64
                        + 0.11 * j as f64
                        + 0.05 * k as f64)
                        .sin() as f32;
                }
            }
        }
        struct Pick {
            y: usize,
            x: usize,
            k: usize,
            v: f32,
        }
        let cases: [(usize, usize, [Pick; 4]); 4] = [
            (
                32,
                32,
                [
                    Pick { y: 0, x: 0, k: 0, v: 0.0 },
                    Pick { y: 31, x: 31, k: 2, v: 0.8504366278648376 },
                    Pick { y: 16, x: 10, k: 1, v: -0.290686696767807 },
                    Pick { y: 1, x: 30, k: 0, v: 0.9759851694107056 },
                ],
            ),
            (
                8,
                34,
                [
                    Pick { y: 0, x: 0, k: 0, v: 0.25130489468574524 },
                    Pick { y: 7, x: 33, k: 2, v: 0.6617922186851501 },
                    Pick { y: 4, x: 11, k: 1, v: -0.5310338735580444 },
                    Pick { y: 1, x: 32, k: 0, v: 0.5272247195243835 },
                ],
            ),
            (
                22,
                14,
                [
                    Pick { y: 0, x: 0, k: 0, v: 0.018296388909220695 },
                    Pick { y: 21, x: 13, k: 2, v: 0.8399547338485718 },
                    Pick { y: 11, x: 4, k: 1, v: -0.31715455651283264 },
                    Pick { y: 1, x: 12, k: 0, v: 0.9701255559921265 },
                ],
            ),
            (
                4,
                100,
                [
                    Pick { y: 0, x: 0, k: 0, v: 0.559954822063446 },
                    Pick { y: 3, x: 99, k: 2, v: 0.27992990612983704 },
                    Pick { y: 2, x: 33, k: 1, v: -0.6748089790344238 },
                    Pick { y: 1, x: 98, k: 0, v: -0.4268251955509186 },
                ],
            ),
        ];
        for (h, w, picks) in cases {
            let out = resize(&table, side, c, h, w);
            for p in picks {
                let got = out[(p.y * w + p.x) * c + p.k];
                assert!((got - p.v).abs() < 1e-6, "{got} vs {}", p.v);
            }
        }
    }

    /// Upstream: `vision.zig:337  test "position rows: a column at a time, zero weights skipped, bit for bit as every weight in row-major passes"`.
    #[test]
    fn position_rows_a_column_at_a_time_zero_weights_skipped_bit_for_bit_as_every_weight_in_row_major_passes()
    {
        let side = 16usize;
        let c = 40usize;
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let x = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
            (x * 0.06) as f32
        };
        let table: Vec<f32> = (0..side * side * c).map(|_| next()).collect();
        for (h, w) in [
            (32usize, 32usize),
            (26, 38),
            (22, 14),
            (8, 34),
            (4, 100),
            (16, 16),
            (2, 50),
            (50, 2),
        ] {
            let got = resize(&table, side, c, h, w);
            let wy = weights(side, h);
            let wx = weights(side, w);
            for y in 0..h {
                for x in 0..w {
                    for k in 0..c {
                        let mut sum = 0f64;
                        for i in 0..side {
                            let mut across = 0f64;
                            for j in 0..side {
                                across += wx[x * side + j]
                                    * table[(i * side + j) * c + k] as f64;
                            }
                            sum += wy[y * side + i] * across;
                        }
                        assert_eq!(
                            (sum as f32).to_bits(),
                            got[(y * w + x) * c + k].to_bits()
                        );
                    }
                }
            }
        }
    }
}

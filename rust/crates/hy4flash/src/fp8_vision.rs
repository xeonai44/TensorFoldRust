//! Hy4-flash CUDA Vision Tower host geometry: arena byte counts and encode input guards.
//!
//! Port of `zig/src/families/hy4_flash/fp8/vision.zig` (398 lines). Ported:
//! `aligned`, `weightArenaBytes`, `scratchArenaBytes`, the `encode` grid/patch
//! guards, `Vision.open`'s limits validation, and `Grid`. `Tower.load`'s CUDA
//! modules/cuBLASLt plans, weight uploads, the per-block forward and `Gemms`
//! cache are device runtime and omitted; `Vision::prepare` is the core picture
//! path from `vision_config`.
#![allow(non_upper_case_globals)]

use crate::vision_config::{Config, Limits, MAX_PATCHES, MERGE, NUM_POSITIONS, PATCH_WIDTH};

pub const workspace_bytes: usize = 32 << 20;
pub const max_depth: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadImageGrid,
    BadImagePatches,
    BadImageLimits,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadImageGrid => "BadImageGrid",
            Error::BadImagePatches => "BadImagePatches",
            Error::BadImageLimits => "BadImageLimits",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Upstream: `vision.zig:16  pub const Grid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub h: u32,
    pub w: u32,
}

/// Upstream: `vision.zig:37  fn aligned`.
#[must_use]
pub fn aligned(n: usize) -> usize {
    n.div_ceil(256) * 256
}

/// Upstream: `vision.zig:45  pub fn weightArenaBytes`.
#[must_use]
pub fn weight_arena_bytes(c: &Config) -> usize {
    let h = c.hidden;
    let inter = c.intermediate;
    let m = Config::merged_width(*c);
    let out_h = c.out_hidden;
    let mut n = aligned(h * PATCH_WIDTH * 2) + aligned(h * 2) + aligned(NUM_POSITIONS * h * 2);
    n += c.depth
        * (4 * aligned(h * 2)
            + aligned(3 * h * h * 2)
            + aligned(3 * h * 2)
            + aligned(h * h * 2)
            + aligned(h * 2)
            + aligned(inter * h * 2)
            + aligned(inter * 2)
            + aligned(h * inter * 2)
            + aligned(h * 2));
    n += aligned(h * 2)
        + aligned(m * m * 2)
        + aligned(m * 2)
        + aligned(out_h * m * 2)
        + aligned(out_h * 2)
        + aligned(out_h * 2);
    n
}

/// Upstream: `vision.zig:59  pub fn scratchArenaBytes`.
#[must_use]
pub fn scratch_arena_bytes(c: &Config, max_p: usize) -> usize {
    let h = c.hidden;
    let inter = c.intermediate;
    let m = Config::merged_width(*c);
    let m4 = max_p / 4;
    aligned(max_p * PATCH_WIDTH * 2) // d_px
        + aligned(max_p * h * 2) // x
        + aligned(max_p * h * 2) // h_norm
        + aligned((max_p * (3 * h).max(inter)).max(m4 * m) * 4) // fp32 GEMM acc
        + 3 * aligned(max_p * h * 2) // q, k, v
        + aligned((max_p * h).max(m4 * c.out_hidden) * 2) // att / merged proj2 out
        + aligned((max_p * inter).max(m4 * m) * 2) // mid / merge_gather
        + aligned(max_p * 4 * 4) // d_idx
        + aligned(max_p * 4 * 4) // d_wts
        + workspace_bytes
}

/// Host half of `Tower.encode`'s opening guards: validates grids and pixels,
/// returning the total patch count `n` (0 is refused like upstream).
///
/// Upstream: `vision.zig:254  Tower.encode` first two checks.
///
/// # Errors
/// `BadImageGrid` for a zero or non-merge-aligned grid; `BadImagePatches` for
/// no patches, more than 16,384, or a pixel slice not matching `n * 768`.
pub fn validate_grids(grids: &[Grid], pixels_len: usize) -> Result<usize, Error> {
    let mut n = 0usize;
    for g in grids {
        if g.h == 0 || g.w == 0 || g.h % MERGE != 0 || g.w % MERGE != 0 {
            return Err(Error::BadImageGrid);
        }
        n += g.h as usize * g.w as usize;
    }
    if n == 0 || n > MAX_PATCHES || pixels_len != n * PATCH_WIDTH {
        return Err(Error::BadImagePatches);
    }
    Ok(n)
}

/// Upstream: `vision.zig:322  Vision.open` limits guard.
///
/// # Errors
/// `BadImageLimits` when `image_tokens < 2` or `max_images` is 0 or > 64.
pub fn validate_limits(limits: Limits) -> Result<(), Error> {
    if limits.image_tokens < 2 || limits.max_images == 0 || limits.max_images > 64 {
        return Err(Error::BadImageLimits);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `vision.zig:391  test "cuda_vision declarations and arena geometry compile on host"`.
    #[test]
    fn declarations_and_arena_geometry_compile_on_host() {
        let c = Config::default();
        assert!(weight_arena_bytes(&c) > 880 << 20);
    }

    /// Port-added: exact default arena numbers, alignment, scratch size
    /// monotonicity, grid validation and vision limits.
    #[test]
    fn port_added_arena_numbers_guards_and_limits() {
        assert_eq!(aligned(0), 0);
        assert_eq!(aligned(1), 256);
        assert_eq!(aligned(256), 256);
        assert_eq!(aligned(257), 512);
        let c = Config::default();
        assert_eq!(c.hidden, 1152);
        assert_eq!(c.depth, 27);
        assert_eq!(Config::merged_width(c), 4608);
        // Pin the exact arithmetic for the default fixture config: 933,261,312 B
        // weights and 675,282,944 B scratch plus the 32 MiB cuBLASLt workspace.
        let w = weight_arena_bytes(&c);
        assert_eq!(w, 933_261_312);
        assert!(w > 880 << 20);
        let s = scratch_arena_bytes(&c, MAX_PATCHES);
        assert_eq!(s, 675_282_944 + workspace_bytes);
        assert!(scratch_arena_bytes(&c, 4096) < s);
        assert_eq!(
            validate_grids(&[Grid { h: 4, w: 4 }], 16 * PATCH_WIDTH),
            Ok(16)
        );
        assert_eq!(
            validate_grids(&[Grid { h: 3, w: 4 }], 12 * PATCH_WIDTH),
            Err(Error::BadImageGrid)
        );
        assert_eq!(validate_grids(&[], 0), Err(Error::BadImagePatches));
        assert_eq!(
            validate_grids(&[Grid { h: 4, w: 4 }], 8),
            Err(Error::BadImagePatches)
        );
        assert_eq!(
            validate_grids(&[Grid { h: 128, w: 128 }, Grid { h: 2, w: 2 }], 0),
            Err(Error::BadImagePatches)
        );
        assert_eq!(validate_limits(Limits::default()), Ok(()));
        assert_eq!(
            validate_limits(Limits {
                image_tokens: 1,
                max_images: 4
            }),
            Err(Error::BadImageLimits)
        );
        assert_eq!(
            validate_limits(Limits {
                image_tokens: 4224,
                max_images: 65
            }),
            Err(Error::BadImageLimits)
        );
        assert_eq!(
            validate_limits(Limits {
                image_tokens: 4224,
                max_images: 0
            }),
            Err(Error::BadImageLimits)
        );
    }
}

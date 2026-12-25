//! Qwen3.5's native HIP image tower and merger: BF16 rows, FP32
//! accumulators and losslessly widened weights.
//!
//! Port of the host half of `zig/src/vision/qwen_hip.zig` (292 lines) and
//! its `qwen_hip_test.zig` device-free witnesses. The HIP tower launch is
//! the GPU gap.

use crate::qwen_hip_ops as op;
use crate::qwen_vl::Config;
use std::fmt;

/// Upstream: `qwen_hip.zig:6  pub const Kernels = op.Kernels`.
pub use crate::qwen_hip_ops::Kernels;
pub use crate::qwen_vl::Config as TowerConfig;

/// Upstream: `qwen_hip.zig:11  pub const Grid`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grid {
    pub h: u32,
    pub w: u32,
}

/// Upstream: `qwen_hip.zig:12  pub const max_depth`.
pub const MAX_DEPTH: usize = 32;
/// Upstream: `qwen_hip.zig:13  pub const max_patches`.
pub const MAX_PATCHES: usize = op::MAX_ROWS;
/// Upstream: `qwen_hip.zig:14  pub const patch_width`.
pub const PATCH_WIDTH: usize = 1536;
/// Upstream: `qwen_hip.zig:15  pub const merge`.
pub const MERGE: usize = 2;
/// Upstream: `qwen_hip.zig:16  pub const grid_side`.
pub const GRID_SIDE: usize = 48;
/// Upstream: `qwen_hip.zig:17  pub const eps`.
pub const EPS: f32 = 1e-6;

/// Upstream: `hip.Error || error{VisionShape}` narrowed to the host refusals
/// this module raises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedQwenVision,
    BadImageGrid,
    BadImagePatches,
    VisionWeightSize,
    ArenaExhausted,
    Aliasing,
    VisionShape,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::UnsupportedQwenVision => "UnsupportedQwenVision",
            Error::BadImageGrid => "BadImageGrid",
            Error::BadImagePatches => "BadImagePatches",
            Error::VisionWeightSize => "VisionWeightSize",
            Error::ArenaExhausted => "ArenaExhausted",
            Error::Aliasing => "Aliasing",
            Error::VisionShape => "VisionShape",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `qwen_hip.zig:27  pub fn check`.
pub fn check(c: &Config) -> Result<(), Error> {
    if c.hidden == 0
        || c.hidden > 2048
        || c.heads == 0
        || c.hidden / c.heads != 64
        || c.hidden % c.heads != 0
        || c.depth == 0
        || c.depth as usize > MAX_DEPTH
        || c.intermediate == 0
        || c.intermediate > 8192
        || c.out_hidden == 0
        || c.out_hidden > 8192
        || c.patch != 16
        || c.temporal != 2
        || c.merge as usize != MERGE
        || c.positions as usize != GRID_SIDE * GRID_SIDE
    {
        return Err(Error::UnsupportedQwenVision);
    }
    Ok(())
}

fn aligned(n: usize) -> usize {
    n.div_ceil(256) * 256
}

/// Every stored BF16 tensor is widened to FP32, with a separately aligned
/// inverse-frequency vector.
///
/// Upstream: `qwen_hip.zig:35  pub fn weightBytes`.
pub fn weight_bytes(c: &Config) -> Result<usize, Error> {
    check(c)?;
    let h = c.hidden as usize;
    let mid = c.intermediate as usize;
    let merged = c.merged() as usize;
    let mut n = aligned(h * PATCH_WIDTH * 4)
        + aligned(h * 4)
        + aligned(GRID_SIDE * GRID_SIDE * h * 4);
    n += (c.depth as usize)
        * (4 * aligned(h * 4)
            + aligned(3 * h * h * 4)
            + aligned(3 * h * 4)
            + aligned(h * h * 4)
            + aligned(h * 4)
            + aligned(mid * h * 4)
            + aligned(mid * 4)
            + aligned(h * mid * 4)
            + aligned(h * 4));
    n += 2 * aligned(h * 4)
        + aligned(merged * merged * 4)
        + aligned(merged * 4)
        + aligned(c.out_hidden as usize * merged * 4)
        + aligned(c.out_hidden as usize * 4);
    Ok(n + aligned(16 * 4))
}

/// Upstream: `qwen_hip.zig:54  pub const Scratch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub pixels: usize,
    pub x: usize,
    pub norm: usize,
    pub acc: usize,
    pub q: usize,
    pub key: usize,
    pub value: usize,
    pub attention: usize,
    pub mid: usize,
    pub hw: usize,
    pub index: usize,
    pub weights: usize,
    pub bytes: usize,
}

impl Scratch {
    /// Upstream: `qwen_hip.zig:70  pub fn init`.
    pub fn init(c: &Config, n: usize) -> Result<Scratch, Error> {
        check(c)?;
        if n == 0 || n > MAX_PATCHES {
            return Err(Error::BadImagePatches);
        }
        let h = c.hidden as usize;
        let widest = (3 * h)
            .max(c.intermediate as usize)
            .max(c.merged() as usize)
            .max((c.out_hidden as usize).div_ceil(4));
        let mut p: usize = 0;
        let mut take = |n: usize| -> usize {
            let at = p;
            p += aligned(n);
            at
        };
        Ok(Scratch {
            pixels: take(n * PATCH_WIDTH * 2),
            x: take(n * h * 2),
            norm: take(n * h * 2),
            acc: take(n * widest * 4),
            q: take(n * h * 2),
            key: take(n * h * 2),
            value: take(n * h * 2),
            attention: take(n * h * 2),
            mid: take(n * (c.intermediate as usize).max(c.merged() as usize) * 2),
            hw: take(n * 2 * 4),
            index: take(n * 4 * 4),
            weights: take(n * 4 * 4),
            bytes: p,
        })
    }
}

/// Upstream: `qwen_hip.zig:103  pub fn scratchBytes`.
pub fn scratch_bytes(c: &Config, n: usize) -> Result<usize, Error> {
    Ok(Scratch::init(c, n)?.bytes)
}

/// Upstream: `qwen_hip.zig:235  pub fn rowsOf`.
pub fn rows_of(grids: &[Grid], pixel_values: usize) -> Result<usize, Error> {
    let mut n: usize = 0;
    for g in grids {
        if g.h == 0 || g.w == 0 || g.h % MERGE as u32 != 0 || g.w % MERGE as u32 != 0 {
            return Err(Error::BadImageGrid);
        }
        let product = (g.h as usize)
            .checked_mul(g.w as usize)
            .ok_or(Error::BadImagePatches)?;
        n = n.checked_add(product).ok_or(Error::BadImagePatches)?;
    }
    if n == 0 || n > MAX_PATCHES || pixel_values != n * PATCH_WIDTH {
        return Err(Error::BadImagePatches);
    }
    Ok(n)
}

/// Upstream: `qwen_hip.zig:247  pub fn tables`.
pub fn tables(grids: &[Grid], hw: &mut [i32], index: &mut [i32], weights: &mut [f32]) {
    let mut at = 0usize;
    for grid in grids {
        let n = grid.h as usize * grid.w as usize;
        for i in 0..n {
            let xy = crate::qwen_vl::grid::place(i, grid.w, MERGE as u32);
            hw[(at + i) * 2] = xy[0] as i32;
            hw[(at + i) * 2 + 1] = xy[1] as i32;
            let taps = crate::qwen_vl::grid::torch_taps(
                xy[0],
                xy[1],
                grid.h,
                grid.w,
                GRID_SIDE as u32,
            );
            for j in 0..4 {
                index[(at + i) * 4 + j] = taps.index[j] as i32;
                weights[(at + i) * 4 + j] = taps.weight[j];
            }
        }
        at += n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(big: bool) -> Config {
        Config {
            depth: if big { 24 } else { 12 },
            hidden: if big { 1024 } else { 768 },
            heads: if big { 16 } else { 12 },
            intermediate: if big { 4096 } else { 3072 },
            out_hidden: if big { 2560 } else { 1024 },
            patch: 16,
            temporal: 2,
            merge: 2,
            positions: 2304,
            image_token: 248056,
            vision_start: 248053,
            vision_end: 248054,
            video_token: None,
            min_pixels: 4096,
            max_pixels: 16777216,
            rescale: 1.0 / 255.0,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            deepstack: [0; 4],
            deepstack_len: 0,
        }
    }

    /// Upstream: `qwen_hip_test.zig:32  test "LightOnOCR Qwen towers admit their separate graphs and account for widened storage"`.
    #[test]
    fn lightonocr_qwen_towers_admit_their_graphs_and_account_for_widened_storage() {
        let small = config(false);
        let big = config(true);
        check(&small).expect("small");
        check(&big).expect("big");
        assert_eq!(402_371_840, weight_bytes(&small).expect("small"));
        assert_eq!(1_334_057_216, weight_bytes(&big).expect("big"));
        assert!(scratch_bytes(&small, 4).expect("s") < scratch_bytes(&big, 4).expect("b"));
        let sc = Scratch::init(&big, MAX_PATCHES).expect("scratch");
        let offsets = [
            sc.pixels, sc.x, sc.norm, sc.acc, sc.q, sc.key, sc.value, sc.attention, sc.mid,
            sc.hw, sc.index, sc.weights,
        ];
        let mut previous = 0usize;
        for off in offsets {
            assert_eq!(0, off % 256);
            assert!(off >= previous);
            previous = off;
        }
        assert_eq!(
            scratch_bytes(&big, MAX_PATCHES).expect("scratch"),
            sc.bytes
        );
        let mut other = small.clone();
        other.hidden = 1152;
        other.heads = 16;
        assert_eq!(Err(Error::UnsupportedQwenVision), check(&other));
        assert_eq!(Err(Error::BadImagePatches), scratch_bytes(&small, 0));
        assert_eq!(
            Err(Error::BadImagePatches),
            scratch_bytes(&small, MAX_PATCHES + 1)
        );
    }

    /// Upstream: `qwen_hip_test.zig:58  test "image admission rejects partial patches and invalid image boundaries"`.
    #[test]
    fn image_admission_rejects_partial_patches_and_invalid_boundaries() {
        assert_eq!(
            12,
            rows_of(
                &[Grid { h: 2, w: 4 }, Grid { h: 2, w: 2 }],
                12 * PATCH_WIDTH
            )
            .expect("rows")
        );
        assert_eq!(
            Err(Error::BadImageGrid),
            rows_of(&[Grid { h: 3, w: 4 }], 12 * PATCH_WIDTH)
        );
        assert_eq!(
            Err(Error::BadImageGrid),
            rows_of(&[Grid { h: 0, w: 4 }], 0)
        );
        assert_eq!(
            Err(Error::BadImagePatches),
            rows_of(&[Grid { h: 2, w: 4 }], 8 * PATCH_WIDTH - 1)
        );
        assert_eq!(Err(Error::BadImagePatches), rows_of(&[], 0));
        assert_eq!(
            Err(Error::BadImagePatches),
            rows_of(&[Grid { h: 130, w: 128 }], 16640 * PATCH_WIDTH)
        );
    }

    /// Upstream: `qwen_hip_test.zig:67  test "a narrow vision tower reserves its wide merger output accumulator"`.
    #[test]
    fn a_narrow_vision_tower_reserves_its_wide_merger_output_accumulator() {
        let mut c = config(false);
        c.hidden = 64;
        c.heads = 1;
        c.intermediate = 64;
        c.out_hidden = 8192;
        let sc = Scratch::init(&c, 4).expect("scratch");
        assert!(sc.q - sc.acc >= c.out_hidden as usize * 4);
        let small = Scratch::init(&config(false), MAX_PATCHES).expect("small");
        let big = Scratch::init(&config(true), MAX_PATCHES).expect("big");
        assert_eq!(503_971_840, small.bytes);
        assert_eq!(654_966_784, big.bytes);
        assert_eq!(
            24_115_968,
            scratch_bytes(&config(false), 4 * 196).expect("small")
        );
        assert_eq!(
            31_341_312,
            scratch_bytes(&config(true), 4 * 196).expect("big")
        );
    }

    /// Upstream: `qwen_hip_test.zig:83  test "merge-order positions preserve each image's learned-grid corners"`.
    #[test]
    fn merge_order_positions_preserve_learned_grid_corners() {
        let mut hw = [0i32; 24];
        let mut index = [0i32; 48];
        let mut weights = [0f32; 48];
        tables(
            &[Grid { h: 2, w: 4 }, Grid { h: 2, w: 2 }],
            &mut hw,
            &mut index,
            &mut weights,
        );
        assert_eq!(
            &[
                0, 0, 0, 1, 1, 0, 1, 1, 0, 2, 0, 3, 1, 2, 1, 3, 0, 0, 0, 1, 1, 0, 1, 1
            ],
            &hw
        );
        assert_eq!(0, index[0]);
        assert_eq!(2303, index[7 * 4]);
        assert_eq!(0, index[8 * 4]);
        assert_eq!(2303, index[11 * 4]);
        for i in 0..12 {
            let mut sum = 0.0f32;
            for w in &weights[i * 4..][..4] {
                sum += w;
            }
            assert!((sum - 1.0).abs() < 1e-6);
        }
    }
}

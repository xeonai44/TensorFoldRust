//! Shared host-only validity and row thresholds for the actual Metal dense
//! pipelines.
//!
//! Port of `zig/src/families/inkling2/metal/dense_plan.zig` (13 lines).

/// One dense call's geometry.
///
/// Upstream: `dense_plan.zig:2  pub const Call`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub ldy: u32,
}

/// The rows at which the matrix path takes over.
///
/// Upstream: `dense_plan.zig:3  pub const min_rows`.
pub const MIN_ROWS: u32 = 16;

/// The rows at which the tiled path takes over.
///
/// Upstream: `dense_plan.zig:4  pub const tiled_min_rows`.
pub const TILED_MIN_ROWS: u32 = 8;

/// Whether the call's geometry is valid for a dense pipeline: nonzero rows, a
/// nonzero `n` that is a multiple of 8, a nonzero `k` that is a multiple of
/// 256, and a leading dimension of at least `n`.
///
/// Upstream: `dense_plan.zig:5  pub fn valid`.
pub fn valid(c: Call) -> bool {
    c.rows != 0 && c.n != 0 && c.n % 8 == 0 && c.k != 0 && c.k % 256 == 0 && c.ldy >= c.n
}

/// Whether the call takes the matrix path: at least [`MIN_ROWS`] rows and a
/// valid geometry.
///
/// Upstream: `dense_plan.zig:8  pub fn mma`.
pub fn mma(c: Call) -> bool {
    c.rows >= MIN_ROWS && valid(c)
}

/// Whether the call takes the tiled path: at least [`TILED_MIN_ROWS`] rows
/// and a valid geometry.
///
/// Upstream: `dense_plan.zig:11  pub fn tiled`.
pub fn tiled(c: Call) -> bool {
    c.rows >= TILED_MIN_ROWS && valid(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(rows: u32, n: u32, k: u32, ldy: u32) -> Call {
        Call { rows, n, k, ldy }
    }

    /// Upstream has no walk; the port pins the geometry gate and the two row
    /// thresholds.
    #[test]
    fn the_path_follows_the_geometry_and_the_row_thresholds() {
        let good = call(16, 8, 256, 8);
        assert!(valid(good) && mma(good) && tiled(good));

        let tiled_only = call(8, 8, 256, 8);
        assert!(valid(tiled_only) && !mma(tiled_only) && tiled(tiled_only));

        let below_both = call(7, 8, 256, 8);
        assert!(valid(below_both) && !mma(below_both) && !tiled(below_both));

        for bad in [
            call(0, 8, 256, 8),
            call(16, 0, 256, 8),
            call(16, 12, 256, 12),
            call(16, 8, 0, 8),
            call(16, 8, 128, 8),
            call(16, 8, 256, 7),
        ] {
            assert!(!valid(bad), "{bad:?}");
            assert!(!mma(bad) && !tiled(bad), "{bad:?}");
        }
    }
}

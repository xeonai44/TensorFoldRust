//! Ripple's glue kernels on CUDA (ricursive.cu): the launch geometry and the
//! add-norm layout.
//!
//! Port of the host helpers of `zig/src/families/ricursive/cuda_kernels.zig`
//! (`threads`, `most_width`, `ceil`, `plane`, `NormRows`, `normLayout`). Kernel
//! launches need a CUDA stream/function and are not part of this slice.

/// Threads a block in every glue launch (ricursive.cuh's NT).
pub const THREADS: usize = 256;
/// The widest row tf_rc_add_norm holds: each thread four 8-value chunks (MOST).
pub const MOST_WIDTH: usize = 8 * THREADS * 4;

/// Upstream: `cuda_kernels.zig:14  fn ceil`.
#[must_use]
pub fn ceil(n: usize, d: usize) -> u32 {
    n.div_ceil(d) as u32
}

/// An elementwise launch's grid: 256 of a row's values a block, a grid row a
/// row (at most 65,535).
///
/// Upstream: `cuda_kernels.zig:48  fn plane`.
///
/// # Errors
/// [`ShapeError::UnsupportedShape`].
pub fn plane(rows: usize, width: usize) -> Result<[u32; 2], ShapeError> {
    if rows == 0 || rows > 65535 || width == 0 {
        return Err(ShapeError::UnsupportedShape);
    }
    Ok([ceil(width, THREADS), rows as u32])
}

/// One tf_rc_add_norm launch: `branch` 0 skips the add (and `post`), `v0` 0
/// skips the lerp (and `vx`).
///
/// Upstream: `cuda_kernels.zig:67  pub const NormRows`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormRows {
    /// R, read and written in place.
    pub resid: u64,
    /// Y: the attention's or the FFN's output rows.
    pub branch: u64,
    /// w_post, Y's norm weight.
    pub post: u64,
    /// w_next, the next norm's weight.
    pub next: u64,
    /// the value residual's source rows.
    pub v0: u64,
    /// X: the next norm's rows.
    pub x: u64,
    /// lerp(V0, X, blend): v's input.
    pub vx: u64,
    pub rows: usize,
    pub width: usize,
    pub eps: f32,
    pub blend: f32,
}

/// tf_rc_add_norm's layout: 8-value chunks, at most most_width a row, every
/// pointer 16-byte aligned.
///
/// Upstream: `cuda_kernels.zig:83  pub fn normLayout`.
///
/// # Errors
/// [`ShapeError`] naming the refusal.
pub fn norm_layout(p: &NormRows) -> Result<(), ShapeError> {
    if p.width == 0 || p.width % 8 != 0 || p.width > MOST_WIDTH {
        return Err(ShapeError::UnsupportedWidth);
    }
    if p.rows == 0 || p.rows > i32::MAX as usize {
        return Err(ShapeError::UnsupportedShape);
    }
    if (p.branch == 0) != (p.post == 0) || (p.v0 == 0) != (p.vx == 0) {
        return Err(ShapeError::MissingOperand);
    }
    for v in [p.resid, p.branch, p.post, p.next, p.v0, p.x, p.vx] {
        if v % 16 != 0 {
            return Err(ShapeError::Misaligned);
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeError {
    UnsupportedShape,
    UnsupportedWidth,
    MissingOperand,
    Misaligned,
}

impl std::fmt::Display for ShapeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ShapeError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_kernels.zig:148  test "launch geometry: ceilings and the add-norm's layout"`.
    #[test]
    fn launch_geometry_ceilings_and_the_add_norms_layout() {
        assert_eq!(ceil(5120, THREADS), 20);
        assert_eq!(ceil(10240, THREADS), 40);
        assert_eq!(ceil(40960, THREADS), 160);
        assert_eq!(MOST_WIDTH, 8192);
        assert_eq!(plane(65536, 5120), Err(ShapeError::UnsupportedShape));
        assert_eq!(plane(1, 0), Err(ShapeError::UnsupportedShape));
        let p = NormRows {
            resid: 256,
            branch: 0,
            post: 0,
            next: 512,
            v0: 0,
            x: 768,
            vx: 0,
            rows: 2048,
            width: 5120,
            eps: 1e-6,
            blend: 0.0,
        };
        norm_layout(&p).unwrap();
        for w in [5124usize, 8200, 0] {
            let bad = NormRows { width: w, ..p };
            assert_eq!(norm_layout(&bad), Err(ShapeError::UnsupportedWidth));
        }
        let bad = NormRows { branch: 1024, ..p };
        assert_eq!(norm_layout(&bad), Err(ShapeError::MissingOperand));
        let bad = NormRows { v0: 1024, ..p };
        assert_eq!(norm_layout(&bad), Err(ShapeError::MissingOperand));
        let bad = NormRows { x: 776, ..p };
        assert_eq!(norm_layout(&bad), Err(ShapeError::Misaligned));
    }
}

//! Spark2.5's weights on CUDA: MLX affine projections in qlinear's tiles
//! (q|k|v and the head gate as one), fp32 norms.
//!
//! Port of the host-only gate/up view split of `zig/src/families/spark25/weights.zig`
//! (242 lines) and its host test (`weights.zig:216`). Checkpoint loading and
//! CUDA packing are skipped.

/// The four-wide MLX affine projection view (`cuda.qlinear.Affine4`'s fields
/// as `weights.zig` reads them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affine4 {
    pub w: u64,
    pub s: u64,
    pub b: u64,
    pub n: usize,
    pub k: usize,
    pub npad: usize,
}

/// Upstream `cuda.qlinear.splitK` (qlinear.zig:227): split-K count from the
/// output tiles and 64-wide K groups.
#[must_use]
pub fn split_k(n: usize, k: usize) -> usize {
    let tiles = n.div_ceil(64);
    let groups = k / 64;
    let mut sk: usize = 1;
    while sk < 8 && tiles * sk < 192 && groups % (sk * 2) == 0 && groups / (sk * 2) >= 8 {
        sk *= 2;
    }
    sk
}

/// Two aligned members of one packed gate|up allocation, retaining each
/// member's n and the stack's metadata stride.
///
/// Upstream: `weights.zig:207  pub fn gateUpViews`.
///
/// # Errors
/// The error variant name `UnsupportedGateUpStack` when the stack is not a
/// valid pair of aligned views.
pub fn gate_up_views(stack: Affine4, n: usize) -> Result<[Affine4; 2], GateUpError> {
    if n == 0
        || n % 128 != 0
        || stack.n != 2 * n
        || stack.npad < stack.n
        || stack.npad % 128 != 0
        || stack.k == 0
        || stack.k % 64 != 0
    {
        return Err(GateUpError::UnsupportedGateUpStack);
    }
    let mut gate = stack;
    gate.n = n;
    let mut up = gate;
    up.w += (n * stack.k / 2) as u64;
    up.s += (n * 2) as u64;
    up.b += (n * 2) as u64;
    Ok([gate, up])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateUpError {
    UnsupportedGateUpStack,
}

impl std::fmt::Display for GateUpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnsupportedGateUpStack")
    }
}

impl std::error::Error for GateUpError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SPARK4B;

    #[test]
    fn spark_gate_up_stack_preserves_each_members_codes_metadata_stride_and_split_k() {
        // Mirrors weights.zig:216.
        let n = SPARK4B.intermediate;
        let k = SPARK4B.hidden;
        let stack = Affine4 {
            w: 0x10_0000,
            s: 0x200_0000,
            b: 0x300_0000,
            n: 2 * n,
            k,
            npad: 2 * n,
        };
        let views = gate_up_views(stack, n).expect("views");
        for (member, view) in views.into_iter().enumerate() {
            assert_eq!(n, view.n);
            assert_eq!(k, view.k);
            assert_eq!(stack.npad, view.npad);
            assert_eq!(2, split_k(view.n, view.k));
            for g in 0..k / 64 {
                for col in 0..n {
                    let absolute = g * stack.npad + member * n + col;
                    assert_eq!(stack.s + (absolute * 2) as u64, view.s + ((g * view.npad + col) * 2) as u64);
                    assert_eq!(stack.b + (absolute * 2) as u64, view.b + ((g * view.npad + col) * 2) as u64);
                }
                for tile in 0..n / 64 {
                    for word in [0usize, 17, 511] {
                        let local = (tile * (k / 64) + g) * 512 + word;
                        let absolute = ((member * n / 64 + tile) * (k / 64) + g) * 512 + word;
                        assert_eq!(stack.w + (absolute * 4) as u64, view.w + (local * 4) as u64);
                    }
                }
            }
        }
        assert_eq!(1, split_k(stack.n, stack.k));
        assert_eq!(
            gate_up_views(stack, n - 1),
            Err(GateUpError::UnsupportedGateUpStack)
        );
        assert_eq!(
            gate_up_views(stack, n / 2),
            Err(GateUpError::UnsupportedGateUpStack)
        );
    }
}

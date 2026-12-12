//! 1-D rotary inverse frequencies as HF's default rope computes them in
//! float32; angles and cos/sin are device work.
//!
//! Port of `zig/src/cuda_dense/rope.zig` (31 lines).

/// Frequencies a head of `dim` dims takes: one a rotated pair.
///
/// Upstream: `rope.zig:5  pub fn count`.
pub const fn count(dim: usize) -> usize {
    dim / 2
}

/// `out[i] = 1 / theta^(2i / dim)`: the exponent an f32 quotient, the power of
/// the f32 operands rounded once to f32.
///
/// Upstream: `rope.zig:10  pub fn inverse`.
pub fn inverse(theta: f64, dim: usize, out: &mut [f32]) {
    assert_eq!(out.len(), count(dim));
    let base = theta as f32;
    for (i, v) in out.iter_mut().enumerate() {
        let e = (2 * i) as f32 / dim as f32;
        let pw = f64::from(base).powf(f64::from(e)) as f32;
        *v = 1.0 / pw;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors rope.zig:20: the inverse frequencies for theta 1e6 and head dim
    /// 128 in float32.
    #[test]
    fn the_inverse_frequencies_are_float32() {
        let mut got = [0f32; 64];
        inverse(1e6, 128, &mut got);
        for (i, v) in got.iter().enumerate() {
            let e = (i * 2) as f32 / 128.0;
            let want = 1.0f32 / (f64::from(1e6f32).powf(f64::from(e)) as f32);
            assert_eq!(want.to_bits(), v.to_bits(), "{i}");
        }
        assert_eq!(got[0], 1.0);
        assert_eq!(got[32], 1e-3); // theta^(1/2): 1000 exactly
        assert!(got[63] < got[62] && got[63] > 1e-6);
        assert_eq!(count(128), 64);
    }
}

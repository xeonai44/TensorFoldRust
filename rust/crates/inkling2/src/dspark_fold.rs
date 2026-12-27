//! One-time binary64 folding of DSpark's rank-256 hidden head into the
//! target unembedding.
//!
//! Port of `zig/src/families/inkling2/metal/dspark_fold.zig` (112 lines)
//! and its two host tests. The fold runs on the host over BF16 bit arrays;
//! only the Metal upload/launch of `phi`/`beta` stays a device gap.

use crate::bf16_round;

pub const HIDDEN: usize = 2304;
pub const RANK: usize = 256;
pub const VOCABULARY: usize = 201_024;

/// Why a fold was refused (`dspark_fold.zig:57  error.DSparkFoldShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldError {
    DSparkFoldShape,
}

impl std::fmt::Display for FoldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DSparkFoldShape")
    }
}

impl std::error::Error for FoldError {}

/// The binary64 value of BF16 bits (`dspark_fold.zig:7  pub fn value`).
#[must_use]
pub fn value(h: u16) -> f64 {
    f64::from(bf16_round::value(h))
}

/// The reference's binary64 dot, rounded once through binary32 to BF16
/// (`dspark_fold.zig:13  pub fn dot`).
///
/// # Panics
/// When `u.len() != w.len()` (upstream `std.debug.assert`).
#[must_use]
pub fn dot(u: &[f64], w: &[f64]) -> u16 {
    assert_eq!(u.len(), w.len());
    let mut sum = 0.0f64;
    for (x, y) in u.iter().zip(w) {
        sum += x * y;
    }
    bf16_round::bits(sum as f32)
}

struct Work<'a> {
    unembed: &'a [u16],
    hidden_w: &'a [f64],
    hidden_b: &'a [f64],
    begin: usize,
    end: usize,
}

impl Work<'_> {
    /// Folds rows `begin..end` into local `(phi columns, beta)` buffers.
    fn run(&self) -> (Vec<u16>, Vec<u16>) {
        let rows = self.end - self.begin;
        let mut phi = vec![0u16; RANK * rows];
        let mut beta = vec![0u16; rows];
        let mut u = [0.0f64; HIDDEN];
        for (local, v) in (self.begin..self.end).enumerate() {
            for (x, &h) in u.iter_mut().zip(&self.unembed[v * HIDDEN..][..HIDDEN]) {
                *x = value(h);
            }
            for r in 0..RANK {
                phi[r * rows + local] = dot(&u, &self.hidden_w[r * HIDDEN..][..HIDDEN]);
            }
            beta[local] = dot(&u, self.hidden_b);
        }
        (phi, beta)
    }
}

/// `phi[r,v] = bf16(f32(f64(U[v]) . f64(hidden_out[:,r])))`, `beta[v]` likewise
/// for its bias (`dspark_fold.zig:48  pub fn fold`).
///
/// `hidden_weight` is the checkpoint's row-major `[hidden][rank]` layout.
/// The port computes each part into local buffers and joins them in rank
/// order, avoiding aliasing writes into the shared output slices.
///
/// # Errors
/// [`FoldError::DSparkFoldShape`] when any slice length does not match the
/// published hidden/rank/vocabulary shapes or `beta` is empty.
#[allow(clippy::too_many_arguments, reason = "mirrors upstream fold's four arrays")]
pub fn fold(
    unembed: &[u16],
    hidden_weight: &[u16],
    hidden_bias: &[u16],
    phi: &mut [u16],
    beta: &mut [u16],
) -> Result<(), FoldError> {
    let v = beta.len();
    if unembed.len() != v * HIDDEN
        || hidden_weight.len() != HIDDEN * RANK
        || hidden_bias.len() != HIDDEN
        || phi.len() != v * RANK
        || v == 0
    {
        return Err(FoldError::DSparkFoldShape);
    }
    let mut hw = vec![0.0f64; HIDDEN * RANK];
    let mut hb = vec![0.0f64; HIDDEN];
    for (i, &h) in hidden_weight.iter().enumerate() {
        hw[(i % RANK) * HIDDEN + i / RANK] = value(h);
    }
    for (x, &h) in hb.iter_mut().zip(hidden_bias) {
        *x = value(h);
    }

    let count = 8usize.min(v);
    let chunk = v.div_ceil(count);
    let mut ranges = Vec::with_capacity(count);
    for i in 0..count {
        let begin = (i * chunk).min(v);
        let end = (begin + chunk).min(v);
        ranges.push((begin, end));
    }
    type FoldPart = (Vec<u16>, Vec<u16>);
    type FoldHandle<'s> = Option<std::thread::ScopedJoinHandle<'s, FoldPart>>;
    let mut parts: Vec<Option<FoldPart>> = (0..count).map(|_| None).collect();
    std::thread::scope(|scope| {
        let mut handles: Vec<(usize, FoldHandle<'_>)> = Vec::with_capacity(count);
        for (i, &(begin, end)) in ranges.iter().enumerate() {
            let work = Work {
                unembed,
                hidden_w: &hw,
                hidden_b: &hb,
                begin,
                end,
            };
            let handle = std::thread::Builder::new()
                .spawn_scoped(scope, move || work.run())
                .ok();
            handles.push((i, handle));
        }
        for (i, handle) in handles {
            parts[i] = Some(match handle {
                Some(h) => h.join().expect("a fold worker joins"),
                None => {
                    let (begin, end) = ranges[i];
                    Work {
                        unembed,
                        hidden_w: &hw,
                        hidden_b: &hb,
                        begin,
                        end,
                    }
                    .run()
                }
            });
        }
    });
    for (i, part) in parts.into_iter().enumerate() {
        let (p, b) = part.expect("every fold part ran");
        let (begin, end) = ranges[i];
        let rows = end - begin;
        for r in 0..RANK {
            phi[r * v + begin..r * v + end].copy_from_slice(&p[r * rows..][..rows]);
        }
        beta[begin..end].copy_from_slice(&b);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16_round::{bits, value as bf_value};

    /// Mirrors `dspark_fold.zig:77` test "the binary64 fold does not collapse a
    /// discriminating binary32 intermediate".
    #[test]
    fn binary64_fold_keeps_discriminating_binary32_intermediate() {
        let mut u = [0.0f64; 4];
        u[0] = 1.0;
        u[1] = 2f64.powi(-8);
        u[2] = 2f64.powi(-24);
        u[3] = 2f64.powi(-24);
        let w = [1.0f64; 4];
        let got = bf_value(dot(&u, &w));
        assert_eq!(1.0078125f32, got);
        let mut sum = 0.0f32;
        for (x, y) in u.iter().zip(w) {
            sum += (*x * y) as f32;
        }
        assert_eq!(1.0f32, bf_value(bits(sum)));
    }

    /// Mirrors `dspark_fold.zig:90` test "fold checks every published shape".
    #[test]
    fn fold_checks_published_shapes_and_transposes_hidden_rows() {
        let u = vec![0u16; HIDDEN];
        let mut w = vec![0u16; HIDDEN * RANK];
        let mut p = vec![0u16; RANK];
        let mut b = vec![0u16; 1];
        assert_eq!(
            Err(FoldError::DSparkFoldShape),
            fold(&[], &w, &u, &mut p, &mut b)
        );
        fold(&u, &w, &u, &mut p, &mut b).unwrap();
        assert!(p.iter().all(|&x| x == 0));
        assert_eq!(0, b[0]);
        let mut u = u;
        u[1] = bits(1.0);
        w[RANK + 2] = bits(1.0); // hidden row 1, rank column 2 in the checkpoint's row-major layout
        fold(&u, &w, &u, &mut p, &mut b).unwrap();
        assert_eq!(bits(1.0), p[2]);
        assert_eq!(bits(1.0), b[0]);
        for (r, &x) in p.iter().enumerate() {
            if r != 2 {
                assert_eq!(0, x);
            }
        }
        let mut u_two = vec![0u16; 2 * HIDDEN];
        let mut p_two = vec![0u16; 2 * RANK];
        let mut b_two = vec![0u16; 2];
        u_two[HIDDEN + 1] = bits(1.0);
        fold(&u_two, &w, &u, &mut p_two, &mut b_two).unwrap();
        assert_eq!(bits(1.0), p_two[2 * 2 + 1]);
        assert_eq!(0, p_two[2 * 2]);
        assert_eq!(bits(1.0), b_two[1]);
    }
}

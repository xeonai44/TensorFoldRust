//! CPU reference for the Looped Qwen3.8 adapter glue, in the kernels'
//! operation and reduction order.
//!
//! Port of `zig/src/cuda/loop_ref.zig` (141 lines): the pure-host reference
//! arithmetic. The Looped CUDA adapter kernels that mirror it stay with the
//! unported `cuda/loop.zig` device runtime.

use crate::mhc_ref::bf;

const THREADS: usize = 256;

/// One warp's xor butterfly, offsets 16 down to 1 (`common/reduce.cuh`'s
/// `warp_sum`); every lane gets lane 0's total.
///
/// Upstream: `loop_ref.zig:8  fn butterfly`.
fn butterfly(v: &mut [f32; 32]) -> f32 {
    let mut o = 16usize;
    while o > 0 {
        let mut next = [0f32; 32];
        for (l, slot) in next.iter_mut().enumerate() {
            *slot = v[l] + v[l ^ o];
        }
        *v = next;
        o /= 2;
    }
    v[0]
}

/// The kernels' block sum (`block_sum_tree`): each warp's butterfly, then one
/// over the eight warp sums.
///
/// Upstream: `loop_ref.zig:20  fn tree`.
fn tree(parts: &[f32; THREADS]) -> f32 {
    let mut sums = [0f32; 32];
    for w in 0..THREADS / 32 {
        let mut lane = [0f32; 32];
        lane.copy_from_slice(&parts[w * 32..][..32]);
        sums[w] = butterfly(&mut lane);
    }
    butterfly(&mut sums)
}

/// Upstream: `loop_ref.zig:29  fn sumSquares`.
fn sum_squares(x: &[f32]) -> f32 {
    let mut parts = [0f32; THREADS];
    for (t, p) in parts.iter_mut().enumerate() {
        let mut s = 0f32;
        let mut i = t;
        while i < x.len() {
            s += x[i] * x[i];
            i += THREADS;
        }
        *p = s;
    }
    tree(&parts)
}

/// Upstream: `loop_ref.zig:40  fn inverse`.
fn inverse(x: &[f32], eps: f32) -> f32 {
    1.0 / (sum_squares(x) / x.len() as f32 + eps).sqrt()
}

/// `u[k]` for one row: the normalized x0 (and x1) against row k of `a`, which
/// is `[rank][parts * d]`.
///
/// Upstream: `loop_ref.zig:45  pub fn down`.
#[allow(clippy::too_many_arguments)]
pub fn down(
    x0: &[f32],
    w0: &[f32],
    x1: Option<&[f32]>,
    w1: &[f32],
    a: &[f32],
    rank: usize,
    eps: f32,
    u: &mut [f32],
) {
    let d = x0.len();
    let xs = [Some(x0), x1];
    let ws = [w0, w1];
    let parts = if x1.is_some() { 2 } else { 1 };
    let mut inv = [0f32; 2];
    for q in 0..parts {
        inv[q] = inverse(xs[q].expect("part present"), eps);
    }
    for (k, uk) in u.iter_mut().take(rank).enumerate() {
        let mut partial = [0f32; THREADS];
        for (t, p) in partial.iter_mut().enumerate() {
            let mut acc = 0f32;
            for q in 0..parts {
                let xq = xs[q].expect("part present");
                let mut i = t;
                while i < d {
                    acc += xq[i] * inv[q] * ws[q][i] * a[k * parts * d + q * d + i];
                    i += THREADS;
                }
            }
            *p = acc;
        }
        *uk = tree(&partial);
    }
}

/// Upstream: `loop_ref.zig:67  fn lowRank`.
fn low_rank(u: &[f32], b: &[f32], i: usize) -> f32 {
    let mut delta = 0f32;
    for k in 0..u.len() {
        delta += u[k] * b[i * u.len() + k];
    }
    delta
}

/// One row of the workspace entry; `b` is `[d][rank]`. Results are FP32,
/// before the BF16 store.
///
/// Upstream: `loop_ref.zig:74  pub fn entry`.
#[allow(clippy::too_many_arguments)]
pub fn entry(
    anchor: &[f32],
    s_prev: &[f32],
    ws: &[f32],
    u: &[f32],
    b: &[f32],
    gs: &[f32],
    gm: &[f32],
    eps: f32,
    match_eps: f32,
    out: &mut [f32],
) {
    let d = anchor.len();
    let inv = inverse(s_prev, eps);
    let mut s_parts = [0f32; THREADS];
    let mut t_parts = [0f32; THREADS];
    for t in 0..THREADS {
        let mut s = 0f32;
        let mut r = 0f32;
        let mut i = t;
        while i < d {
            let ns = s_prev[i] * inv * ws[i];
            s += ns * ns;
            r += anchor[i] * anchor[i];
            i += THREADS;
        }
        s_parts[t] = s;
        t_parts[t] = r;
    }
    let n = d as f32;
    let scale = (tree(&t_parts) / n + match_eps).sqrt() / (tree(&s_parts) / n + match_eps).sqrt();
    for i in 0..d {
        let ns = s_prev[i] * inv * ws[i];
        out[i] = anchor[i] + gs[i] * (ns * scale - anchor[i]) + gm[i] * low_rank(u, b, i);
    }
}

/// One row of the cross-pass mixer, in place on `x` (FP32 values of its BF16
/// inputs): `x + dk * x + g * delta`.
///
/// Upstream: `loop_ref.zig:101  pub fn mix`.
pub fn mix(x: &mut [f32], u: &[f32], b: &[f32], g: &[f32], dk: &[f32]) {
    for (i, v) in x.iter_mut().enumerate() {
        *v = bf(*v + dk[i] * *v + g[i] * low_rank(u, b, i));
    }
}

/// One row of a LoRA's first matrix: `t[k] = bf16(x @ a_t[:, k])`; `a_t` is
/// `[in][rank]`.
///
/// Upstream: `loop_ref.zig:107  pub fn loraDown`.
pub fn lora_down(x: &[f32], a_t: &[f32], rank: usize, t: &mut [f32]) {
    for (k, tk) in t.iter_mut().take(rank).enumerate() {
        let mut partial = [0f32; THREADS];
        for (th, p) in partial.iter_mut().enumerate() {
            let mut acc = 0f32;
            let mut i = th;
            while i < x.len() {
                acc += x[i] * a_t[i * rank + k];
                i += THREADS;
            }
            *p = acc;
        }
        *tk = bf(tree(&partial));
    }
}

/// One row of a LoRA's second matrix added to `out[col0..][..n]`:
/// `bf16(out + bf16(t @ b_t))`; `b_t` is `[rank][n]`.
///
/// Upstream: `loop_ref.zig:122  pub fn loraUp`.
pub fn lora_up(out: &mut [f32], col0: usize, n: usize, t: &[f32], b_t: &[f32]) {
    for j in 0..n {
        let mut acc = 0f32;
        for k in 0..t.len() {
            acc += t[k] * b_t[k * n + j];
        }
        out[col0 + j] = bf(out[col0 + j] + bf(acc));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `loop_ref.zig:131` "loop reference: a zero mixer leaves x and a
    /// zero LoRA leaves the output".
    #[test]
    fn a_zero_mixer_leaves_x_and_a_zero_lora_leaves_the_output() {
        let mut x = [1f32, 2.0, 3.0, 4.0];
        let zero = [0f32; 4];
        let none = [0f32; 8];
        mix(&mut x, &[1.0, 1.0], &none, &zero, &zero);
        assert_eq!(&[1f32, 2.0, 3.0, 4.0], &x);
        let mut out = [1f32, 2.0, 3.0, 4.0];
        let flat = [0f32; 4];
        lora_up(&mut out, 1, 2, &[1.0, 1.0], &flat);
        assert_eq!(&[1f32, 2.0, 3.0, 4.0], &out);
    }

    /// Port-added: a constant row makes `down`, `entry`, `mix` and `loraDown`
    /// follow the documented normalization/rounding math without pinning a
    /// device fixture.
    #[test]
    fn down_entry_and_lora_down_follow_the_reference_arithmetic() {
        let x0 = [1f32, 1.0];
        let w0 = [1f32, 1.0];
        let a = [1f32, 1.0, 2.0, 2.0]; // rank 2, parts 1, d 2
        let mut u = [0f32; 2];
        down(&x0, &w0, None, &[], &a, 2, 0.0, &mut u);
        assert!((u[0] - 2.0).abs() < 1e-6);
        assert!((u[1] - 4.0).abs() < 1e-6);

        let anchor = [2f32, 2.0];
        let s_prev = [1f32, 1.0];
        let ws = [1f32, 1.0];
        let b = [1f32, 0.0, 0.0, 0.0];
        let gs = [0f32, 0.0];
        let gm = [0f32, 0.0];
        let mut out = [0f32; 2];
        entry(&anchor, &s_prev, &ws, &u, &b, &gs, &gm, 0.0, 0.0, &mut out);
        for (got, want) in out.iter().zip(anchor.iter()) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }

        let mut mixed = [2f32, 4.0];
        mix(&mut mixed, &u, &b, &[0.5, 0.25], &[0.5, 0.5]);
        assert!((mixed[0] - 4.0).abs() < 1e-4, "{}", mixed[0]);
        assert!((mixed[1] - 6.0).abs() < 1e-4, "{}", mixed[1]);

        let mut t = [0f32; 2];
        lora_down(&[1f32, 2.0], &[1f32, 0.0, 2.0, 0.0], 2, &mut t);
        assert_eq!(t, [bf(5.0), 0.0]);
    }
}

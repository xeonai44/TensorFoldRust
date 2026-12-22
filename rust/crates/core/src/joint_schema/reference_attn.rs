//! The head's attention layers on the host: torch MultiheadAttention, the
//! evidence layers and the decoder layers.
//!
//! Port of `zig/src/core/joint_schema/reference_attn.zig` (56 lines).

use super::reference::{self as r, Ctx};
use crate::joint_schema::tensors;

/// MultiheadAttention, no mask; bf16 mode rounds Q, K, V and the context once,
/// scores, softmax and P·V stay exact.
///
/// Upstream: `reference_attn.zig:8  pub fn mha`.
pub fn mha(
    c: Ctx,
    m: &tensors::Attention<'_>,
    q: &[f64],
    nq: usize,
    kv: &[f64],
    nk: usize,
    heads: usize,
) -> Vec<f64> {
    let w = m.in_weight.dim(1);
    let dh = w / heads;
    let qp = r::linear_rows(c, q, nq, &m.in_weight, Some(&m.in_bias), 0, w);
    let kp = r::linear_rows(c, kv, nk, &m.in_weight, Some(&m.in_bias), w, w);
    let vp = r::linear_rows(c, kv, nk, &m.in_weight, Some(&m.in_bias), 2 * w, w);
    let mut ctx = vec![0.0; nq * w];
    let mut s = vec![0.0; nk];
    let scale = 1.0 / (dh as f64).sqrt();
    for i in 0..nq {
        for hh in 0..heads {
            let qi = &qp[i * w + hh * dh..][..dh];
            for (j, x) in s.iter_mut().enumerate() {
                let mut d: f64 = 0.0;
                for (a, b) in qi.iter().zip(&kp[j * w + hh * dh..][..dh]) {
                    d += a * b;
                }
                *x = d * scale;
            }
            r::softmax(&mut s);
            let o = &mut ctx[i * w + hh * dh..][..dh];
            o.fill(0.0);
            for (j, p) in s.iter().enumerate() {
                for (x, v) in o.iter_mut().zip(&vp[j * w + hh * dh..][..dh]) {
                    *x += p * v;
                }
            }
            for x in o.iter_mut() {
                *x = c.r(*x);
            }
        }
    }
    r::linear(c, &ctx, nq, &m.out)
}

/// Linear, GELU, Linear, each output rounded.
fn feed_forward(
    c: Ctx,
    up: &tensors::Linear<'_>,
    down: &tensors::Linear<'_>,
    x: &[f64],
    n: usize,
) -> Vec<f64> {
    let mut mid = r::linear(c, x, n, up);
    r::gelu(c, &mut mid);
    r::linear(c, &mid, n, down)
}

/// EvidenceRoutingLayer: the options attend to the normed memory, then a
/// feed-forward step, both residual.
///
/// Upstream: `reference_attn.zig:43  pub fn evidence`.
pub fn evidence(
    c: Ctx,
    e: &tensors::Evidence<'_>,
    x: &mut [f64],
    n: usize,
    memory: &[f64],
    nm: usize,
    heads: usize,
) {
    let qn = r::layer_norm(c, x, n, &e.query_norm);
    let mn = r::layer_norm(c, memory, nm, &e.memory_norm);
    let attended = mha(c, &e.attention, &qn, n, &mn, nm, heads);
    r::add_into(c, x, &attended);
    let ff_in = r::layer_norm(c, x, n, &e.feedforward_norm);
    let ff = feed_forward(c, &e.up, &e.down, &ff_in, n);
    r::add_into(c, x, &ff);
}

/// TransformerDecoderLayer with norm_first: self-attention, attention to the
/// unnormed memory, feed-forward.
///
/// Upstream: `reference_attn.zig:51  pub fn decoder`.
pub fn decoder(
    c: Ctx,
    d: &tensors::Decoder<'_>,
    x: &mut [f64],
    n: usize,
    memory: &[f64],
    nm: usize,
    heads: usize,
) {
    let n1 = r::layer_norm(c, x, n, &d.norm1);
    let self_attended = mha(c, &d.self_attn, &n1, n, &n1, n, heads);
    r::add_into(c, x, &self_attended);
    let n2 = r::layer_norm(c, x, n, &d.norm2);
    let cross = mha(c, &d.cross_attn, &n2, n, memory, nm, heads);
    r::add_into(c, x, &cross);
    let n3 = r::layer_norm(c, x, n, &d.norm3);
    let ff = feed_forward(c, &d.up, &d.down, &n3, n);
    r::add_into(c, x, &ff);
}

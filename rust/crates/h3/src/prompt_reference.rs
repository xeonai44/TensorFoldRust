//! The prompt path on the host, sums in S (f64 or f32), rounded to bf16
//! where the Metal kernels round: the oracle.
//!
//! Port of `zig/src/families/h3/prompt_reference.zig` (210 lines). Upstream's
//! comptime `S: type` is the [`Sum`] trait.

use tensorfold_core::bf16_round;

use crate::picture_prompt as rules;

/// The head width (picture_prompt.HEAD_DIM).
const D: usize = rules::HEAD_DIM;

/// The sum's precision: upstream's comptime `S` (f64 or f32).
pub trait Sum:
    Copy
    + PartialOrd
    + std::ops::AddAssign
    + std::ops::Add<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Neg<Output = Self>
{
    fn zero() -> Self;
    fn one() -> Self;
    fn from_f32(v: f32) -> Self;
    fn from_usize(v: usize) -> Self;
    fn to_f64(self) -> f64;
    fn exp(self) -> Self;
    fn sqrt(self) -> Self;
    fn neg_inf() -> Self;
    fn max(self, other: Self) -> Self;
}

macro_rules! sum_for {
    ($t:ty) => {
        impl Sum for $t {
            fn zero() -> Self {
                0.0
            }
            fn one() -> Self {
                1.0
            }
            fn from_f32(v: f32) -> Self {
                v as $t
            }
            fn from_usize(v: usize) -> Self {
                v as $t
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn exp(self) -> Self {
                <$t>::exp(self)
            }
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            fn neg_inf() -> Self {
                <$t>::NEG_INFINITY
            }
            fn max(self, other: Self) -> Self {
                <$t>::max(self, other)
            }
        }
    };
}
sum_for!(f64);
sum_for!(f32);

/// A value rounded to bf16 and back, as the kernels round it
/// (prompt_reference.zig:16).
fn bf(v: f64) -> f32 {
    bf16_round::round32(v as f32)
}

/// The two ways the kernels round a norm and a gate (prompt_reference.zig:7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Qwen,
    H3,
}

/// Activations and weights as f32 values that bf16 holds exactly
/// (prompt_reference.zig:9).
pub type Layer<'a> = rules::Layer<&'a [f32]>;
pub type Block<'a> = rules::Block<&'a [f32]>;

/// The text model's weights (prompt_reference.zig:11).
pub struct Text<'a> {
    pub embed: &'a [f32],
    pub layers: &'a [Layer<'a>],
}

/// `prompt.Vision`'s rows as f32 values (prompt_reference.zig:13).
pub struct Vision<'a> {
    pub pads: &'a [u32],
    pub rows: &'a [f32],
    pub deepstack: [&'a [f32]; 3],
}

/// The refiner's weights (prompt_reference.zig:14).
pub struct Refiner<'a> {
    pub cond_w: &'a [f32],
    pub cond_b: &'a [f32],
    pub final_norm: &'a [f32],
    pub blocks: &'a [Block<'a>],
}

/// y [M, N] = bf16(x [M, K] w [N, K]^T (+ b)), each element's sum in order:
/// the oracle the GPU is gated against (prompt_reference.zig:21).
#[allow(clippy::too_many_arguments)]
pub fn gemm<S: Sum>(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    y: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    for row in 0..m {
        for col in 0..n {
            let mut s = S::zero();
            for (p, q) in x[row * k..][..k].iter().zip(&w[col * k..][..k]) {
                s += S::from_f32(*p) * S::from_f32(*q);
            }
            let v = match b {
                Some(v) => s + S::from_f32(v[col]),
                None => s,
            };
            y[row * n + col] = bf(v.to_f64());
        }
    }
}

/// One normalised value, rounded as `mode` (prompt_reference.zig:34).
fn normed<S: Sum>(x: f32, r: S, w: f32, mode: Mode) -> f32 {
    match mode {
        Mode::Qwen => {
            bf((S::from_f32(w) * S::from_f32(bf((S::from_f32(x) * r).to_f64()))).to_f64())
        }
        Mode::H3 => bf(((S::from_f32(x) * r) * S::from_f32(w)).to_f64()),
    }
}

/// The inverse RMS of `x` at `eps`, summed in S (prompt_reference.zig:38).
fn inverse<S: Sum>(x: &[f32], eps: f32) -> S {
    let mut s = S::zero();
    for v in x {
        s += S::from_f32(*v) * S::from_f32(*v);
    }
    S::one() / (s / S::from_usize(x.len()) + S::from_f32(eps)).sqrt()
}

/// y [rows, width] = RMSNorm(x) by w (prompt_reference.zig:43).
pub fn norm<S: Sum>(x: &[f32], w: &[f32], y: &mut [f32], width: usize, eps: f32, mode: Mode) {
    let mut at: usize = 0;
    while at < x.len() {
        let r = inverse::<S>(&x[at..][..width], eps);
        for ((o, g), v) in y[at..][..width].iter_mut().zip(w).zip(&x[at..][..width]) {
            *o = normed::<S>(*v, r, *g, mode);
        }
        at += width;
    }
}

/// Heads of 128 `stride` apart in rows `row` apart, normed in place and turned
/// by cos, sin [rows, 64] if given (prompt_reference.zig:52).
#[allow(clippy::too_many_arguments)]
pub fn heads<S: Sum>(
    x: &mut [f32],
    count: usize,
    row: usize,
    stride: usize,
    w: &[f32],
    rot: Option<[&[f32]; 2]>,
    rows: usize,
    eps: f32,
    mode: Mode,
) {
    for r in 0..rows {
        for h in 0..count {
            let v = &mut x[r * row + h * stride..][..D];
            let inv = inverse::<S>(v, eps);
            for (o, g) in v.iter_mut().zip(w) {
                *o = normed::<S>(*o, inv, *g, mode);
            }
            let Some(t) = rot else { continue };
            let mut turned = [0f32; D];
            for c in 0..D {
                let f = r * 64 + c % 64;
                let half: S = if c < 64 {
                    -S::from_f32(v[c + 64])
                } else {
                    S::from_f32(v[c - 64])
                };
                let left = S::from_f32(bf((S::from_f32(v[c]) * S::from_f32(t[0][f])).to_f64()));
                let right = S::from_f32(bf((half * S::from_f32(t[1][f])).to_f64()));
                turned[c] = bf((left + right).to_f64());
            }
            v.copy_from_slice(&turned);
        }
    }
}

/// Where a projection's heads sit, as `prompt_kernels.Heads`
/// (prompt_reference.zig:69).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Heads {
    pub count: usize,
    pub row: usize,
    pub head: usize,
}

/// o [rows, q heads x 128] = softmax(q k^T / sqrt(128)) v over earlier rows
/// when `causal`, else every row (prompt_reference.zig:72).
#[allow(clippy::too_many_arguments)]
pub fn attention<S: Sum>(
    q: &[f32],
    qh: Heads,
    k: &[f32],
    v: &[f32],
    kh: Heads,
    o: &mut [f32],
    rows: usize,
    causal: bool,
) {
    let mut p = vec![S::zero(); rows];
    let group = qh.count / kh.count;
    for r in 0..rows {
        for h in 0..qh.count {
            let qr = &q[r * qh.row + h * qh.head..][..D];
            let kv = h / group;
            let end = if causal { r + 1 } else { rows };
            let mut top = S::neg_inf();
            for j in 0..end {
                let mut s = S::zero();
                for (x, y) in qr.iter().zip(&k[j * kh.row + kv * kh.head..][..D]) {
                    s += S::from_f32(*x) * S::from_f32(*y);
                }
                p[j] = s * (S::one() / S::from_f32(128.0).sqrt());
                top = top.max(p[j]);
            }
            let mut total = S::zero();
            for e in &mut p[..end] {
                *e = (*e - top).exp();
                total += *e;
            }
            for c in 0..D {
                let mut s = S::zero();
                for j in 0..end {
                    s += p[j] * S::from_f32(v[j * kh.row + kv * kh.head + c]);
                }
                o[r * qh.count * D + h * D + c] = bf((s / total).to_f64());
            }
        }
    }
}

/// o [rows, width] = silu(g) v, rounded as `mode`
/// (prompt_reference.zig:101).
#[allow(clippy::too_many_arguments)]
pub fn glu<S: Sum>(
    g: &[f32],
    v: &[f32],
    o: &mut [f32],
    rows: usize,
    width: usize,
    g_row: usize,
    v_row: usize,
    mode: Mode,
) {
    for r in 0..rows {
        for c in 0..width {
            let x = S::from_f32(g[r * g_row + c]);
            let e = S::one() + (-x).exp();
            let s: S = match mode {
                Mode::Qwen => S::from_f32(bf((x / e).to_f64())),
                Mode::H3 => {
                    S::from_f32(bf((x * S::from_f32(bf((S::one() / e).to_f64()))).to_f64()))
                }
            };
            o[r * width + c] = bf((s * S::from_f32(v[r * v_row + c])).to_f64());
        }
    }
}

/// x += y, summed in f64 and rounded once (prompt_reference.zig:113).
pub fn add(x: &mut [f32], y: &[f32]) {
    for (p, q) in x.iter_mut().zip(y) {
        *p = bf(f64::from(*p) + f64::from(*q));
    }
}

/// The encode pass's scratch, one buffer per activation, shared by every
/// layer (prompt_reference.zig:118).
pub struct Scratch {
    pub xn: Vec<f32>,
    pub y: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub att: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub act: Vec<f32>,
}

impl Scratch {
    /// The buffers for `t` rows of `g` (prompt_reference.zig:129).
    #[must_use]
    pub fn init(g: rules::Text, t: usize) -> Scratch {
        Scratch {
            xn: vec![0.0; t * g.hidden],
            y: vec![0.0; t * g.hidden],
            gate: vec![0.0; t * g.ffn],
            up: vec![0.0; t * g.ffn],
            act: vec![0.0; t * g.ffn],
            q: vec![0.0; t * g.heads * D],
            att: vec![0.0; t * g.heads * D],
            k: vec![0.0; t * g.kv_heads * D],
            v: vec![0.0; t * g.kv_heads * D],
        }
    }
}

/// One text layer over x [T, hidden] in place: attention, MLP, DeepStack rows
/// after layers 0-2; callers stream weights (prompt_reference.zig:140).
#[allow(clippy::too_many_arguments)]
pub fn encode_layer<S: Sum>(
    g: rules::Text,
    l: &Layer<'_>,
    li: usize,
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    vision: Option<&Vision<'_>>,
    s: &mut Scratch,
) {
    let t = x.len() / g.hidden;
    let h = g.hidden;
    let qn = g.heads * D;
    let kvn = g.kv_heads * D;
    norm::<S>(x, l.norm1, &mut s.xn, h, g.eps, Mode::Qwen);
    gemm::<S>(&s.xn, l.q, None, &mut s.q, t, qn, h);
    gemm::<S>(&s.xn, l.k, None, &mut s.k, t, kvn, h);
    gemm::<S>(&s.xn, l.v, None, &mut s.v, t, kvn, h);
    heads::<S>(
        &mut s.q,
        g.heads,
        qn,
        D,
        l.q_norm,
        Some([cos, sin]),
        t,
        g.eps,
        Mode::Qwen,
    );
    heads::<S>(
        &mut s.k,
        g.kv_heads,
        kvn,
        D,
        l.k_norm,
        Some([cos, sin]),
        t,
        g.eps,
        Mode::Qwen,
    );
    attention::<S>(
        &s.q,
        Heads {
            count: g.heads,
            row: qn,
            head: D,
        },
        &s.k,
        &s.v,
        Heads {
            count: g.kv_heads,
            row: kvn,
            head: D,
        },
        &mut s.att,
        t,
        true,
    );
    gemm::<S>(&s.att, l.o, None, &mut s.y, t, h, qn);
    add(x, &s.y);
    norm::<S>(x, l.norm2, &mut s.xn, h, g.eps, Mode::Qwen);
    gemm::<S>(&s.xn, l.gate, None, &mut s.gate, t, g.ffn, h);
    gemm::<S>(&s.xn, l.up, None, &mut s.up, t, g.ffn, h);
    glu::<S>(
        &s.gate,
        &s.up,
        &mut s.act,
        t,
        g.ffn,
        g.ffn,
        g.ffn,
        Mode::Qwen,
    );
    gemm::<S>(&s.act, l.down, None, &mut s.y, t, h, g.ffn);
    add(x, &s.y);
    let Some(seen) = vision else { return };
    if li < 3 {
        for (i, at) in seen.pads.iter().enumerate() {
            add(
                &mut x[*at as usize * h..][..h],
                &seen.deepstack[li][i * h..][..h],
            );
        }
    }
}

/// The text model's rows leaving its last layer [T, hidden] for `ids`, cos and
/// sin [T, 64] (prompt_reference.zig:165).
#[allow(clippy::too_many_arguments)]
pub fn encode<S: Sum>(
    g: rules::Text,
    w: &Text<'_>,
    ids: &[u32],
    cos: &[f32],
    sin: &[f32],
    vision: Option<&Vision<'_>>,
    out: &mut [f32],
) {
    let t = ids.len();
    let h = g.hidden;
    for (r, id) in ids.iter().enumerate() {
        out[r * h..][..h].copy_from_slice(&w.embed[*id as usize * h..][..h]);
    }
    if let Some(v) = vision {
        for (i, at) in v.pads.iter().enumerate() {
            out[*at as usize * h..][..h].copy_from_slice(&v.rows[i * h..][..h]);
        }
    }
    let mut s = Scratch::init(g, t);
    for (li, l) in w.layers[..g.layers].iter().enumerate() {
        encode_layer::<S>(g, l, li, out, cos, sin, vision, &mut s);
    }
}

/// condition_proj, the refiner's blocks over every row and its final norm:
/// rows [T, text] to out [T, hidden] (prompt_reference.zig:179).
///
/// # Errors
/// None in the port: the buffers are owned, so upstream's allocation refusals
/// cannot occur.
pub fn refine<S: Sum>(g: rules::Refiner, w: &Refiner<'_>, rows: &[f32], out: &mut [f32]) {
    let t = rows.len() / g.text;
    let h = g.hidden;
    let inner = g.heads * D;
    let mut x = vec![0f32; t * h];
    let mut xn = vec![0f32; t * h];
    let mut y = vec![0f32; t * h];
    let mut qkv = vec![0f32; t * 3 * inner];
    let mut att = vec![0f32; t * inner];
    let mut wide = vec![0f32; t * 2 * g.mlp];
    let mut act = vec![0f32; t * g.mlp];
    gemm::<S>(rows, w.cond_w, Some(w.cond_b), &mut x, t, h, g.text);
    let fused = Heads {
        count: g.heads,
        row: 3 * inner,
        head: 3 * D,
    };
    for b in &w.blocks[..g.blocks] {
        norm::<S>(&x, b.norm1, &mut xn, h, g.eps, Mode::H3);
        gemm::<S>(&xn, b.qkv, None, &mut qkv, t, 3 * inner, h);
        heads::<S>(
            &mut qkv,
            g.heads,
            3 * inner,
            3 * D,
            b.q_norm,
            None,
            t,
            g.qk_eps,
            Mode::H3,
        );
        heads::<S>(
            &mut qkv[D..],
            g.heads,
            3 * inner,
            3 * D,
            b.k_norm,
            None,
            t,
            g.qk_eps,
            Mode::H3,
        );
        attention::<S>(
            &qkv,
            fused,
            &qkv[D..],
            &qkv[2 * D..],
            fused,
            &mut att,
            t,
            false,
        );
        gemm::<S>(&att, b.out, None, &mut y, t, h, inner);
        add(&mut x, &y);
        norm::<S>(&x, b.norm2, &mut xn, h, g.eps, Mode::H3);
        gemm::<S>(&xn, b.fc1, None, &mut wide, t, 2 * g.mlp, h);
        glu::<S>(
            &wide,
            &wide[g.mlp..],
            &mut act,
            t,
            g.mlp,
            2 * g.mlp,
            2 * g.mlp,
            Mode::H3,
        );
        gemm::<S>(&act, b.fc2, None, &mut y, t, h, g.mlp);
        add(&mut x, &y);
    }
    norm::<S>(&x, w.final_norm, out, h, g.final_eps, Mode::H3);
}

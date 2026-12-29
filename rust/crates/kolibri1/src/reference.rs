//! Kolibri-1's whole forward in float64 over every row of a prompt, rounded
//! where the engine rounds (decode points).
//!
//! Port of `zig/src/families/kolibri1/ref.zig` (347 lines). The reference is
//! host-only: it reads the mapped checkpoint (`names::Map`) and runs the
//! float64 math over rows, so it needs no device.
//!
//! Labelled adaptations:
//! - Zig's worker-thread `rows` pool (up to 64 threads over disjoint rows)
//!   becomes a sequential row walk: each row writes disjoint slices and the
//!   reference's arithmetic is per row, so the result is identical without
//!   shared mutable state or `unsafe`.
//! - Zig's `Allocator` failure set is replaced by `Vec` growth; the reference's
//!   own error tags (`TopKPastReference`, `Kolibri11NotCovered`,
//!   `TokenPastVocab`) are kept.

use std::fmt;

use tensorfold_core::quant::fp8::e4m3;
use tensorfold_safetensors::Tensor;

use crate::config::Config;
use crate::names::Map;

/// Rows after each layer's attention half and its MoE half (fp32 residuals),
/// then the logits of every row.
///
/// Upstream: `ref.zig:11  pub const Out`.
#[derive(Clone, Debug, PartialEq)]
pub struct Out {
    /// `[layer][rows * D]`
    pub attn: Vec<Vec<f64>>,
    /// `[layer][rows * D]`
    pub moe: Vec<Vec<f64>>,
    /// `[rows * V]`
    pub logits: Vec<f64>,
}

/// Why the reference refused the run.
///
/// Upstream: `ref.zig`'s error tags (`error.TopKPastReference`,
/// `error.Kolibri11NotCovered`, `error.TokenPastVocab`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefError {
    TopKPastReference,
    Kolibri11NotCovered,
    TokenPastVocab,
}

impl RefError {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            RefError::TopKPastReference => "TopKPastReference",
            RefError::Kolibri11NotCovered => "Kolibri11NotCovered",
            RefError::TokenPastVocab => "TokenPastVocab",
        }
    }
}

impl fmt::Display for RefError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for RefError {}

/// One bf16 tensor element as f64.
///
/// Upstream: `ref.zig:17  pub fn bf16At`.
#[must_use]
pub fn bf16_at(t: &Tensor<'_>, i: usize) -> f64 {
    let bits = u16::from_le_bytes([t.data[2 * i], t.data[2 * i + 1]]) as u32;
    f64::from(f32::from_bits(bits << 16))
}

/// One fp32 tensor element as f64.
///
/// Upstream: `ref.zig:21  fn f32At`.
fn f32_at(t: &Tensor<'_>, i: usize) -> f64 {
    let bytes: [u8; 4] = t.data[4 * i..4 * i + 4].try_into().expect("4 bytes");
    f64::from(f32::from_le_bytes(bytes))
}

/// `x` rounded to bf16, nearest even (through fp32 first, as a kernel's fp32
/// value would be stored).
///
/// Upstream: `ref.zig:26  pub fn roundBf16`.
#[must_use]
pub fn round_bf16(x: f64) -> f64 {
    let b = (x as f32).to_bits();
    let rounded = b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1) & 0xffff_0000;
    f64::from(f32::from_bits(rounded))
}

/// Upstream: `ref.zig:31  pub fn roundF32`.
#[must_use]
pub fn round_f32(x: f64) -> f64 {
    f64::from(x as f32)
}

/// `out[j] = sum over 128-column blocks of (sum of x * code) * the block's
/// scale`: the kernels' order of operations.
///
/// Upstream: `ref.zig:36  fn fp8Rows`.
fn fp8_rows(lut: &[f64; 256], w: &Tensor<'_>, s: &Tensor<'_>, x: &[f64], out: &mut [f64]) {
    let k = w.dim(1);
    let kb = k.div_ceil(128);
    for (j, o) in out.iter_mut().enumerate() {
        let row = &w.data[j * k..j * k + k];
        let mut acc: f64 = 0.0;
        for b in 0..kb {
            let mut part: f64 = 0.0;
            let end = k.min(b * 128 + 128);
            for c in b * 128..end {
                part += x[c] * lut[row[c] as usize];
            }
            acc += part * f32_at(s, (j / 128) * kb + b);
        }
        *o = acc;
    }
}

/// Root-mean-square norm with bf16 weights.
///
/// Upstream: `ref.zig:52  fn rms`.
fn rms(x: &[f64], w: &Tensor<'_>, eps: f64, out: &mut [f64]) {
    let mut ss: f64 = 0.0;
    for &v in x {
        ss += v * v;
    }
    let r = 1.0 / (ss / x.len() as f64 + eps).sqrt();
    for (i, (o, &v)) in out.iter_mut().zip(x.iter()).enumerate() {
        *o = v * r * bf16_at(w, i);
    }
}

/// Checks only: a bug class run in float64, to see whether a gate's bound
/// catches it (`bound.rs`).
///
/// Upstream: `ref.zig:81  pub const Fault`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fault {
    #[default]
    None,
    /// qkv not rounded to bf16 (rounding-level: within a correct backend's own error)
    RawQkv,
    /// 1/sqrt(dh) rounded to bf16 (rounding-level, as above)
    ScaleBf16,
    /// each row's own key and value read one position back
    KvShift,
    /// row 1's first route runs the next expert's weights
    WrongExpert,
}

impl Fault {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Fault::None => "none",
            Fault::RawQkv => "raw_qkv",
            Fault::ScaleBf16 => "scale_bf16",
            Fault::KvShift => "kv_shift",
            Fault::WrongExpert => "wrong_expert",
        }
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Per row's routes recorded or forced (upstream `Routes.picks`/`keys` are
/// written in place; safe Rust takes `&mut` slices).
///
/// Upstream: `ref.zig:272  pub const Routes`.
pub struct Routes<'a> {
    /// `[layer][row * (top_k + 1)]`
    pub picks: Option<&'a mut [Vec<u32>]>,
    /// `[layer][row * experts]`
    pub keys: Option<&'a mut [Vec<f64>]>,
    /// `[layer][row * (top_k + 1)]` experts to run instead of its own
    pub force: Option<&'a [Vec<u32>]>,
    pub fault: Fault,
}

impl Default for Routes<'_> {
    fn default() -> Self {
        Routes {
            picks: None,
            keys: None,
            force: None,
            fault: Fault::None,
        }
    }
}

struct Ctx<'a, 'm> {
    m: &'a Map<'m>,
    c: &'a Config,
    lut: [f64; 256],
    layer: usize,
    res: Vec<f64>,
    x: Vec<f64>,
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    att: Vec<f64>,
}

/// q, k and v of one row: projections, per-head norms, RoPE on sliding layers
/// (fp32 tables), each rounded to bf16.
///
/// Upstream: `ref.zig:105  fn qkvRow`.
fn qkv_row(cx: &mut Ctx<'_, '_>, r: usize, t: &mut [f64], fault: Fault) {
    let Ctx {
        m,
        c,
        lut,
        layer,
        q,
        k,
        v,
        x,
        ..
    } = cx;
    let layer = *layer;
    let c: &Config = c;
    let l = &m.layers[layer];
    let d = c.hidden;
    let dh = c.head_dim;
    let qkv_len = c.qkv_dim();
    let (qkv, tail) = t.split_at_mut(qkv_len);
    let xr = &x[r * d..(r + 1) * d];
    let q_dim = c.heads * dh;
    let kv_dim = c.kv_heads * dh;
    fp8_rows(
        lut,
        &l.q.w,
        l.q.s.as_ref().expect("q scales"),
        xr,
        &mut qkv[..q_dim],
    );
    fp8_rows(
        lut,
        &l.k.as_ref().expect("k").w,
        l.k.as_ref().expect("k").s.as_ref().expect("k scales"),
        xr,
        &mut qkv[q_dim..q_dim + kv_dim],
    );
    fp8_rows(
        lut,
        &l.v.as_ref().expect("v").w,
        l.v.as_ref().expect("v").s.as_ref().expect("v scales"),
        xr,
        &mut qkv[q_dim + kv_dim..q_dim + 2 * kv_dim],
    );
    if fault != Fault::RawQkv {
        for val in qkv.iter_mut() {
            *val = round_bf16(*val);
        }
    }
    let full = c.full[layer];
    let y = &mut tail[..dh];
    for hd in 0..c.heads + c.kv_heads {
        let norm = if hd < c.heads {
            &l.q_norm
        } else {
            l.k_norm.as_ref().expect("k norm")
        };
        rms(&qkv[hd * dh..(hd + 1) * dh], norm, f64::from(c.eps), y);
        if hd < c.heads {
            let base = (r * c.heads + hd) * dh;
            for i in 0..dh {
                if full {
                    q[base + i] = round_bf16(y[i]);
                    continue;
                }
                let j = i % (dh / 2);
                let frac = (2 * j) as f64 / dh as f64;
                let ang = r as f64 / f64::from(c.rope_theta).powf(frac);
                let rot = if i < dh / 2 {
                    -y[i + dh / 2]
                } else {
                    y[i - dh / 2]
                };
                q[base + i] = round_bf16(y[i] * round_f32(ang.cos()) + rot * round_f32(ang.sin()));
            }
        } else {
            let base = (r * c.kv_heads + hd - c.heads) * dh;
            for i in 0..dh {
                if full {
                    k[base + i] = round_bf16(y[i]);
                    continue;
                }
                let j = i % (dh / 2);
                let frac = (2 * j) as f64 / dh as f64;
                let ang = r as f64 / f64::from(c.rope_theta).powf(frac);
                let rot = if i < dh / 2 {
                    -y[i + dh / 2]
                } else {
                    y[i - dh / 2]
                };
                k[base + i] = round_bf16(y[i] * round_f32(ang.cos()) + rot * round_f32(ang.sin()));
            }
        }
    }
    let v_start = (c.heads + c.kv_heads) * dh;
    let dst = &mut v[r * kv_dim..(r + 1) * kv_dim];
    dst.copy_from_slice(&qkv[v_start..v_start + kv_dim]);
}

/// Row r's attention: keys `(r - window, r]` on a sliding layer, `[0, r]` on a
/// full one; softmax in float64.
///
/// Upstream: `ref.zig:139  fn attnRow`.
fn attn_row(cx: &mut Ctx<'_, '_>, r: usize, t: &mut [f64], fault: Fault) {
    let Ctx {
        c,
        q,
        k,
        v,
        att,
        layer,
        ..
    } = cx;
    let layer = *layer;
    let c: &Config = c;
    let dh = c.head_dim;
    let lo = if !c.full[layer] && r + 1 > c.window {
        r + 1 - c.window
    } else {
        0
    };
    let len = r + 1 - lo;
    let sc = &mut t[..len];
    let exact = 1.0 / (dh as f64).sqrt();
    let scale = if fault == Fault::ScaleBf16 {
        round_bf16(exact)
    } else {
        exact
    };
    let shift = fault == Fault::KvShift && r > 0; // key r read from row r - 1
    for hd in 0..c.heads {
        let g = hd / (c.heads / c.kv_heads);
        let qb = (r * c.heads + hd) * dh;
        let mut most = f64::NEG_INFINITY;
        for (idx, p) in (lo..=r).enumerate() {
            let kp = if shift && p == r { r - 1 } else { p };
            let kb = (kp * c.kv_heads + g) * dh;
            let mut dot: f64 = 0.0;
            for i in 0..dh {
                dot += q[qb + i] * k[kb + i];
            }
            let s = dot * scale;
            sc[idx] = s;
            most = most.max(s);
        }
        let mut sum: f64 = 0.0;
        for s in sc.iter_mut() {
            *s = (*s - most).exp();
            sum += *s;
        }
        for e in 0..dh {
            let mut acc: f64 = 0.0;
            for (idx, p) in (lo..=r).enumerate() {
                let vp = if shift && p == r { r - 1 } else { p };
                acc += sc[idx] * v[(vp * c.kv_heads + g) * dh + e];
            }
            att[(r * c.heads + hd) * dh + e] = round_bf16(acc / sum);
        }
    }
}

/// o, the post-attention norm into the residual.
///
/// Upstream: `ref.zig:172  fn restRow` (attention half only; the MoE half is
/// `moe_row`).
fn rest_row(cx: &mut Ctx<'_, '_>, r: usize, t: &mut [f64]) {
    let Ctx {
        m,
        c,
        lut,
        layer,
        att,
        res,
        ..
    } = cx;
    let layer = *layer;
    let c: &Config = c;
    let l = &m.layers[layer];
    let d = c.hidden;
    let (o, u) = t.split_at_mut(d);
    let att_row = &att[r * c.heads * c.head_dim..(r + 1) * c.heads * c.head_dim];
    fp8_rows(lut, &l.o.w, l.o.s.as_ref().expect("o scales"), att_row, o);
    for val in o.iter_mut() {
        *val = round_bf16(*val);
    }
    rms(o, &l.post_attn_norm, f64::from(c.eps), &mut u[..d]);
    let res_row = &mut res[r * d..(r + 1) * d];
    for (v, &w) in res_row.iter_mut().zip(u[..d].iter()) {
        *v = round_f32(*v + w);
    }
}

/// Top-k by fp32 logit + bias (lower id on ties), weight fp32
/// sigmoid(logit) unnormalised; the shared expert at 1.
///
/// Upstream: `ref.zig:205  fn moe`.
#[allow(clippy::too_many_arguments)]
fn moe(
    m: &Map<'_>,
    c: &Config,
    lut: &[f64; 256],
    layer: usize,
    r: usize,
    x: &[f64],
    out: &mut [f64],
    t: &mut [f64],
    picks: Option<&mut [u32]>,
    keys: Option<&mut [f64]>,
    force: Option<&[u32]>,
    fault: Fault,
) {
    let d = c.hidden;
    let width = c.moe_width;
    let experts = c.experts;
    let l = &m.layers[layer];
    let router = l.router.as_ref().expect("router");
    let bias = l.bias.as_ref().expect("bias");
    let (logit, rest) = t.split_at_mut(experts);
    let (key, rest) = rest.split_at_mut(experts);
    let (gate, rest) = rest.split_at_mut(width);
    let (up, y_rest) = rest.split_at_mut(width);
    let y = &mut y_rest[..d];
    for e in 0..experts {
        let mut acc: f64 = 0.0;
        for (i, &v) in x.iter().enumerate() {
            acc += v * bf16_at(router, e * d + i);
        }
        logit[e] = round_f32(acc);
        // the kernels rank one fp32 sum (core/moe_ref.zig)
        key[e] = round_f32(logit[e] + bf16_at(bias, e));
    }
    let slots = c.top_k + 1;
    if let Some(k) = keys {
        k[..experts].copy_from_slice(&key[..experts]);
    }
    let mut own = [0u32; 64];
    for o in own[..c.top_k].iter_mut() {
        let idx = index_of_max_f64(&key[..experts]);
        *o = idx as u32; // the lower id on ties
        key[idx] = f64::NEG_INFINITY;
    }
    own[c.top_k] = experts as u32;
    if let Some(p) = picks {
        p[..slots].copy_from_slice(&own[..slots]);
    }
    let use_routes = force.unwrap_or(&own[..slots]);
    for (slot, &pe) in use_routes.iter().enumerate().take(slots) {
        let e = pe as usize;
        let w: f64 = if slot < c.top_k {
            round_f32(1.0 / (1.0 + (-logit[e]).exp()))
        } else {
            1.0
        };
        let ex_index = if fault == Fault::WrongExpert && r == 1 && slot == 0 {
            (e + 1) % experts
        } else {
            e
        };
        let ex = &l.experts[ex_index];
        fp8_rows(lut, &ex.gate.w, &ex.gate.s, x, gate);
        fp8_rows(lut, &ex.up.w, &ex.up.s, x, up);
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            *g = round_bf16(*g / (1.0 + (-*g).exp()) * u);
        }
        fp8_rows(lut, &ex.down.w, &ex.down.s, gate, y);
        for (o, &v) in out.iter_mut().zip(y.iter()) {
            *o += w * round_f32(v);
        }
    }
}

/// The MoE half of one row: `res` becomes the layer's output residual and `x`
/// the next layer's normed input.
///
/// Upstream: `ref.zig:185  fn moeRow`.
#[allow(clippy::too_many_arguments)]
fn moe_row(
    m: &Map<'_>,
    c: &Config,
    lut: &[f64; 256],
    layer: usize,
    r: usize,
    res: &mut [f64],
    x: &mut [f64],
    t: &mut [f64],
    picks: Option<&mut [u32]>,
    keys: Option<&mut [f64]>,
    force: Option<&[u32]>,
    fault: Fault,
) {
    let d = c.hidden;
    rms(res, &m.layers[layer].pre_moe_norm, f64::from(c.eps), x);
    for v in x.iter_mut() {
        *v = round_bf16(*v);
    }
    let (out, scratch) = t.split_at_mut(d);
    out.fill(0.0);
    moe(
        m, c, lut, layer, r, x, out, scratch, picks, keys, force, fault,
    );
    for v in out.iter_mut() {
        *v = round_bf16(*v);
    }
    rms(out, &m.layers[layer].post_moe_norm, f64::from(c.eps), x);
    for i in 0..d {
        res[i] = round_f32(res[i] + x[i]);
    }
    let next = if layer + 1 < c.layers {
        &m.layers[layer + 1].input_norm
    } else {
        &m.norm
    };
    rms(res, next, f64::from(c.eps), x);
    for v in x.iter_mut() {
        *v = round_bf16(*v);
    }
}

/// Logits of one row against the head.
///
/// Upstream: `ref.zig:255  fn headRow`.
fn head_row(m: &Map<'_>, c: &Config, x: &[f64], out: &mut [f64]) {
    let d = c.hidden;
    for (j, o) in out.iter_mut().enumerate().take(c.vocab) {
        let mut acc: f64 = 0.0;
        for (i, &v) in x.iter().enumerate() {
            acc += v * bf16_at(&m.head, j * d + i);
        }
        *o = acc;
    }
}

/// First index of the largest value (the lower id on ties).
fn index_of_max_f64(values: &[f64]) -> usize {
    let mut at = 0usize;
    let mut most = values[0];
    for (i, &v) in values.iter().enumerate().skip(1) {
        if v > most {
            most = v;
            at = i;
        }
    }
    at
}

/// One layer's MoE half alone: `res` `[n, D]` (the attention half's residual)
/// becomes the layer's output residual.
///
/// Upstream: `ref.zig:243  pub fn moeHalf`.
///
/// # Errors
/// [`RefError::TopKPastReference`] when `top_k >= 64`.
pub fn moe_half(
    m: &Map<'_>,
    c: &Config,
    layer: usize,
    res: &mut [f64],
    picks: Option<&mut [u32]>,
    keys: Option<&mut [f64]>,
) -> Result<(), RefError> {
    if c.top_k >= 64 {
        return Err(RefError::TopKPastReference);
    }
    let d = c.hidden;
    let n = res.len() / d;
    let per = 3 * d + 2 * c.experts + 2 * c.moe_width;
    let mut lut = [0.0f64; 256];
    for (i, v) in lut.iter_mut().enumerate() {
        *v = e4m3(i as u8);
    }
    let mut x = vec![0.0f64; n * d];
    let mut t = vec![0.0f64; per];
    let slots = c.top_k + 1;
    let experts = c.experts;
    let mut picks = picks;
    let mut keys = keys;
    for r in 0..n {
        let p_slice = picks
            .as_deref_mut()
            .map(|p| &mut p[r * slots..r * slots + slots]);
        let k_slice = keys
            .as_deref_mut()
            .map(|k| &mut k[r * experts..r * experts + experts]);
        moe_row(
            m,
            c,
            &lut,
            layer,
            r,
            &mut res[r * d..(r + 1) * d],
            &mut x[r * d..(r + 1) * d],
            &mut t,
            p_slice,
            k_slice,
            None,
            Fault::None,
        );
    }
    Ok(())
}

/// `tokens` at positions 0.. through every layer of `m` (Kolibri-1, block
/// FP8): taps and every row's logits.
///
/// Upstream: `ref.zig:267  pub fn run`.
///
/// # Errors
/// [`RefError`] (`TopKPastReference`, `Kolibri11NotCovered`, `TokenPastVocab`).
pub fn run(m: &Map<'_>, c: &Config, tokens: &[u32]) -> Result<Out, RefError> {
    run_with(m, c, tokens, Routes::default())
}

/// The `run` above, with each layer's routes recorded or forced.
///
/// Upstream: `ref.zig:275  pub fn runWith`.
///
/// # Errors
/// [`RefError`] (`TopKPastReference`, `Kolibri11NotCovered`, `TokenPastVocab`).
pub fn run_with(
    m: &Map<'_>,
    c: &Config,
    tokens: &[u32],
    routes: Routes<'_>,
) -> Result<Out, RefError> {
    if c.top_k >= 64 {
        return Err(RefError::TopKPastReference);
    }
    if c.v11 {
        return Err(RefError::Kolibri11NotCovered);
    }
    let n = tokens.len();
    let d = c.hidden;
    let per = (c.qkv_dim() + c.head_dim)
        .max(n)
        .max(3 * d + 2 * c.experts + 2 * c.moe_width);
    let mut lut = [0.0f64; 256];
    for (i, v) in lut.iter_mut().enumerate() {
        *v = e4m3(i as u8);
    }
    let mut cx = Ctx {
        m,
        c,
        lut,
        layer: 0,
        res: vec![0.0f64; n * d],
        x: vec![0.0f64; n * d],
        q: vec![0.0f64; n * c.heads * c.head_dim],
        k: vec![0.0f64; n * c.kv_heads * c.head_dim],
        v: vec![0.0f64; n * c.kv_heads * c.head_dim],
        att: vec![0.0f64; n * (c.heads * c.head_dim).max(c.vocab)],
    };
    for (r, &token) in tokens.iter().enumerate() {
        if token as usize >= c.vocab {
            return Err(RefError::TokenPastVocab);
        }
        let t = token as usize;
        for i in 0..d {
            cx.res[r * d + i] = bf16_at(&m.embed, t * d + i);
        }
        let Ctx { res, x, .. } = &mut cx;
        rms(
            &res[r * d..(r + 1) * d],
            &m.layers[0].input_norm,
            f64::from(c.eps),
            &mut x[r * d..(r + 1) * d],
        );
        for v in &mut x[r * d..(r + 1) * d] {
            *v = round_bf16(*v);
        }
    }
    let Routes {
        picks,
        keys,
        force,
        fault,
    } = routes;
    let mut picks = picks;
    let mut keys = keys;
    let mut out = Out {
        attn: Vec::with_capacity(c.layers),
        moe: Vec::with_capacity(c.layers),
        logits: Vec::new(),
    };
    for layer in 0..c.layers {
        cx.layer = layer;
        let mut t = vec![0.0f64; per];
        for r in 0..n {
            qkv_row(&mut cx, r, &mut t, fault);
        }
        for r in 0..n {
            attn_row(&mut cx, r, &mut t, fault);
        }
        for r in 0..n {
            rest_row(&mut cx, r, &mut t);
        }
        out.attn.push(cx.res.clone());
        let slots = c.top_k + 1;
        let experts = c.experts;
        for r in 0..n {
            let p_slice = picks
                .as_deref_mut()
                .map(|p| &mut p[layer][r * slots..r * slots + slots]);
            let k_slice = keys
                .as_deref_mut()
                .map(|k| &mut k[layer][r * experts..r * experts + experts]);
            let f_slice = force.map(|f| &f[layer][r * slots..r * slots + slots]);
            let Ctx {
                m, c, lut, res, x, ..
            } = &mut cx;
            moe_row(
                m,
                c,
                lut,
                layer,
                r,
                &mut res[r * d..(r + 1) * d],
                &mut x[r * d..(r + 1) * d],
                &mut t,
                p_slice,
                k_slice,
                f_slice,
                fault,
            );
        }
        out.moe.push(cx.res.clone());
    }
    for r in 0..n {
        let Ctx { m, c, x, att, .. } = &mut cx;
        head_row(
            m,
            c,
            &x[r * d..(r + 1) * d],
            &mut att[r * c.vocab..(r + 1) * c.vocab],
        );
    }
    out.logits = cx.att[..n * c.vocab].to_vec();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{self, Shape};
    use crate::names;
    use tensorfold_core::checkpoint::Checkpoint;

    fn read_config(dir: &std::path::Path) -> Config {
        let text = std::fs::read_to_string(dir.join("config.json")).expect("config");
        let mut why = crate::config::Why::default();
        let c = crate::config::parse(&text, &mut why).expect("parse config");
        crate::config::check_shapes(&c, &mut why).expect("shapes");
        c
    }

    /// Upstream: `ref.zig:324  test "Kolibri reference: a sliding row past the window ignores the keys before it, a full row does not"`.
    #[test]
    fn kolibri_reference_a_sliding_row_past_the_window_ignores_the_keys_before_it_a_full_row_does_not()
     {
        let tmp = fixture::TempDir::new();
        let s = Shape {
            full: &[false, true],
            experts: 3,
            top_k: 2,
            vocab: 32,
            hidden: 128,
            heads: 4,
            kv_heads: 1,
            width: 128,
            window: 3,
            eos: 31,
            ..Shape::default()
        };
        fixture::write(tmp.path(), s).expect("write fixture");
        let c = read_config(tmp.path());
        let ck = Checkpoint::open(tmp.path()).expect("open checkpoint");
        let m = names::map(&ck, &c).expect("map names");
        let one = run(&m, &c, &[5, 7, 9, 11, 13]).expect("run one");
        let two = run(&m, &c, &[6, 7, 9, 11, 13]).expect("run two");
        let d = c.hidden;
        assert_eq!(one.attn[0][4 * d..5 * d], two.attn[0][4 * d..5 * d]);
        assert_ne!(one.attn[1][4 * d..5 * d], two.attn[1][4 * d..5 * d]);
        assert_ne!(one.attn[0][2 * d..3 * d], two.attn[0][2 * d..3 * d]);
    }
}

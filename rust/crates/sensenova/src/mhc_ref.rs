//! IEEE-754 float64 reference and PyTorch BF16-rounded simulation for
//! two-stream mHC (H <= 4096).
//!
//! Port of `zig/src/families/sensenova_loop/mhc_ref.zig` (561 lines).
//! Rust cannot spell the unstable `f16` primitive, so the `f16` accumulation
//! arm uses the core IEEE half conversion helpers
//! (`tensorfold_core::exl3_format::{f64_of_f16_rounded, f64_of_f16_bits}`),
//! and BF16 conversion reuses `tensorfold_core::bf16_round`.

use tensorfold_core::bf16_round;
use tensorfold_core::exl3_format::{f64_of_f16_bits, f64_of_f16_rounded};

/// Upstream `mhc_ref.zig:4  pub const streams`.
pub const STREAMS: usize = 2;
/// Upstream `mhc_ref.zig:5  pub const max_hidden`.
pub const MAX_HIDDEN: usize = 4096;
/// `{ post0, post1, mix00, mix01, mix10, mix11 }`
/// (upstream `mhc_ref.zig:6  pub const coeff_width`).
pub const COEFF_WIDTH: usize = 6;

/// Upstream `mhc_ref.zig:8  pub const Accum`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accum {
    None,
    F32,
    F16,
    Bf16,
}

/// Upstream `mhc_ref.zig:9  pub const Order`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Sequential,
    Pairwise,
    Strided,
}

/// Upstream `mhc_ref.zig:11  pub const Params`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub hidden: usize,
    pub iterations: u32,
    pub pre_scale: f32,
    pub eps: f32,
    pub shift_norm: bool,
    pub exit: bool,
    pub xs_group: usize,
    pub xs_stride: usize,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            hidden: 0,
            iterations: 20,
            pre_scale: 1.0,
            eps: 1e-6,
            shift_norm: true,
            exit: false,
            xs_group: 0,
            xs_stride: 0,
        }
    }
}

/// Upstream `mhc_ref.zig:22  pub const PreIn`.
#[derive(Clone, Copy, Debug)]
pub struct PreIn<'a> {
    pub r_in: &'a [u16],
    pub w: &'a [f32],
    pub b: &'a [f32],
    pub sub_w: &'a [u16],
}

/// Upstream `mhc_ref.zig:29  pub const PreRefOut`.
#[derive(Debug)]
pub struct PreRefOut<'a> {
    pub coeff: &'a mut [f64],
    pub mag_coeff: &'a mut [f64],
    pub norm: &'a mut [f64],
    pub mag_norm: &'a mut [f64],
    pub xs: Option<&'a mut [f64]>,
    pub mag_xs: Option<&'a mut [f64]>,
}

/// Upstream `mhc_ref.zig:38  pub const PreSimOut`.
#[derive(Debug)]
pub struct PreSimOut<'a> {
    pub coeff: &'a mut [u16],
    pub norm: &'a mut [u16],
    pub xs: Option<&'a mut [f32]>,
}

/// fp32 to bf16 bits, round to nearest even (NaN stays NaN).
/// Upstream `mhc_ref.zig:45  pub fn toBf16`.
#[must_use]
pub fn to_bf16(v: f32) -> u16 {
    bf16_round::bits(v)
}

/// Upstream `mhc_ref.zig:51  pub fn fromBf16`.
#[must_use]
pub fn from_bf16(h: u16) -> f32 {
    bf16_round::value(h)
}

/// Upstream `mhc_ref.zig:55  pub fn roundBf16`.
#[must_use]
pub fn round_bf16(v: f32) -> f32 {
    bf16_round::round32(v)
}

/// Exact IEEE-754 float64 value rounded to nearest BF16 (ties to even),
/// returned as float64. Upstream `mhc_ref.zig:60  pub fn bf64`.
#[must_use]
pub fn bf64(v: f64) -> f64 {
    bf16_round::bf16(v)
}

fn bf_val(h: u16) -> f64 {
    f64::from(from_bf16(h))
}

fn round_in(acc: Accum, v: f64) -> f64 {
    match acc {
        Accum::F32 => f64::from(v as f32),
        Accum::F16 => f64_of_f16_bits(f64_of_f16_rounded(v)),
        Accum::Bf16 => f64::from(from_bf16(to_bf16(v as f32))),
        Accum::None => v,
    }
}

fn chain_sum(acc: Accum, t: &[f64], stride: usize, first: usize) -> f64 {
    let mut s: f64 = 0.0;
    let mut i = first;
    while i < t.len() {
        s = round_in(acc, s + round_in(acc, t[i]));
        i += stride;
    }
    s
}

fn halves_sum(acc: Accum, t: &[f64]) -> f64 {
    if t.is_empty() {
        return 0.0;
    }
    if t.len() == 1 {
        return round_in(acc, t[0]);
    }
    let mid = t.len() / 2;
    round_in(acc, halves_sum(acc, &t[..mid]) + halves_sum(acc, &t[mid..]))
}

/// Upstream `mhc_ref.zig:99  pub fn sumIn`.
#[must_use]
pub fn sum_in(acc: Accum, order: Order, t: &[f64]) -> f64 {
    if acc == Accum::None {
        let mut s: f64 = 0.0;
        for &v in t {
            s += v;
        }
        return s;
    }
    match order {
        Order::Sequential => chain_sum(acc, t, 1, 0),
        Order::Pairwise => halves_sum(acc, t),
        Order::Strided => {
            let mut lanes = [0.0f64; 32];
            for (i, lane) in lanes.iter_mut().enumerate() {
                *lane = chain_sum(acc, t, 32, i);
            }
            halves_sum(acc, &lanes)
        }
    }
}

fn lse2(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    let mx = a.max(b);
    if mx.is_infinite() && mx < 0.0 {
        return mx;
    }
    mx + (1.0 + (-(a - b).abs()).exp()).ln()
}

fn lse2_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::NAN;
    }
    let mx = a.max(b);
    if mx.is_infinite() && mx < 0.0 {
        return mx;
    }
    mx + (1.0 + (-(a - b).abs()).exp()).ln()
}

fn sinkhorn2x2(z: [f64; 4], iters: u32) -> [f64; 4] {
    let mut l = z;
    for _ in 0..iters {
        let r0 = lse2(l[0], l[1]);
        l[0] -= r0;
        l[1] -= r0;
        let r1 = lse2(l[2], l[3]);
        l[2] -= r1;
        l[3] -= r1;
        let c0 = lse2(l[0], l[2]);
        l[0] -= c0;
        l[2] -= c0;
        let c1 = lse2(l[1], l[3]);
        l[1] -= c1;
        l[3] -= c1;
    }
    [l[0].exp(), l[1].exp(), l[2].exp(), l[3].exp()]
}

fn sinkhorn2x2_f32(z: [f32; 4], iters: u32) -> [f32; 4] {
    let mut l = z;
    for _ in 0..iters {
        let r0 = lse2_f32(l[0], l[1]);
        l[0] -= r0;
        l[1] -= r0;
        let r1 = lse2_f32(l[2], l[3]);
        l[2] -= r1;
        l[3] -= r1;
        let c0 = lse2_f32(l[0], l[2]);
        l[0] -= c0;
        l[2] -= c0;
        let c1 = lse2_f32(l[1], l[3]);
        l[1] -= c1;
        l[3] -= c1;
    }
    [l[0].exp(), l[1].exp(), l[2].exp(), l[3].exp()]
}

/// Float64 reference for `sn_mhc_enter`: expands `h` (optionally
/// `bf16(h + pending)`) to two identical streams.
/// Upstream `mhc_ref.zig:169  pub fn enterRef`.
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn enter_ref(
    h_in: &[u16],
    pending: Option<&[u16]>,
    rows: usize,
    hidden: usize,
    r_out: &mut [f64],
    r_mag: &mut [f64],
    mut h_out: Option<&mut [f64]>,
    mut h_mag: Option<&mut [f64]>,
) {
    for r in 0..rows {
        for d in 0..hidden {
            let hv = bf_val(h_in[r * hidden + d]);
            let v = match pending {
                Some(pend) => bf64(hv + bf_val(pend[r * hidden + d])),
                None => hv,
            };
            let mg = match pending {
                Some(pend) => hv.abs() + bf_val(pend[r * hidden + d]).abs(),
                None => 0.0,
            };
            r_out[(r * 2) * hidden + d] = v;
            r_out[(r * 2 + 1) * hidden + d] = v;
            r_mag[(r * 2) * hidden + d] = mg;
            r_mag[(r * 2 + 1) * hidden + d] = mg;
            if let Some(ho) = h_out.as_deref_mut() {
                ho[r * hidden + d] = v;
            }
            if let Some(hm) = h_mag.as_deref_mut() {
                hm[r * hidden + d] = mg;
            }
        }
    }
}

/// PyTorch BF16 simulation for `sn_mhc_enter`.
/// Upstream `mhc_ref.zig:195  pub fn enterSim`.
pub fn enter_sim(
    h_in: &[u16],
    pending: Option<&[u16]>,
    rows: usize,
    hidden: usize,
    r_out: &mut [u16],
    mut h_out: Option<&mut [u16]>,
) {
    for r in 0..rows {
        for d in 0..hidden {
            let bits = match pending {
                Some(pend) => to_bf16(
                    from_bf16(h_in[r * hidden + d]) + from_bf16(pend[r * hidden + d]),
                ),
                None => h_in[r * hidden + d],
            };
            r_out[(r * 2) * hidden + d] = bits;
            r_out[(r * 2 + 1) * hidden + d] = bits;
            if let Some(ho) = h_out.as_deref_mut() {
                ho[r * hidden + d] = bits;
            }
        }
    }
}

/// Float64 reference (and Gate 4 sum simulator) for `sn_mhc_pre_norm`.
/// Upstream `mhc_ref.zig:210  pub fn preNormRef`.
pub fn pre_norm_ref(pre: PreIn<'_>, rows: usize, p: &Params, acc: Accum, order: Order, out: PreRefOut<'_>) {
    let h = p.hidden;
    let two_h = 2 * h;
    let mut rv = vec![0.0f64; two_h];
    let mut tmp = vec![0.0f64; two_h];
    let mut br = vec![0.0f64; h];

    let PreRefOut {
        coeff,
        mag_coeff,
        norm,
        mag_norm,
        mut xs,
        mut mag_xs,
    } = out;

    for r in 0..rows {
        let rx = &pre.r_in[r * two_h..][..two_h];
        for j in 0..two_h {
            let v = bf_val(rx[j]);
            rv[j] = v;
            tmp[j] = v * v;
        }
        let ss = sum_in(acc, order, &tmp);
        let inv_rms = 1.0 / (ss / two_h as f64 + f64::from(p.eps)).sqrt();

        let mut z = [0.0f64; 8];
        let mut dz = [0.0f64; 8];
        for m in 0..8 {
            let wm = &pre.w[m * two_h..][..two_h];
            let mut abs_dot: f64 = 0.0;
            for j in 0..two_h {
                let prod = rv[j] * f64::from(wm[j]);
                tmp[j] = prod;
                abs_dot += prod.abs();
            }
            let dot = sum_in(acc, order, &tmp);
            z[m] = dot * inv_rms + f64::from(pre.b[m]);
            dz[m] = abs_dot * inv_rms.abs() + 0.5 * (dot * inv_rms).abs();
        }

        let pre0 = 1.0 / (1.0 + (-z[0]).exp());
        let pre1 = 1.0 / (1.0 + (-z[1]).exp());
        let post0 = 2.0 / (1.0 + (-z[2]).exp());
        let post1 = 2.0 / (1.0 + (-z[3]).exp());
        let mix = sinkhorn2x2([z[4], z[5], z[6], z[7]], p.iterations);

        coeff[r * COEFF_WIDTH..][..COEFF_WIDTH]
            .copy_from_slice(&[post0, post1, mix[0], mix[1], mix[2], mix[3]]);
        let cm = &mut mag_coeff[r * COEFF_WIDTH..][..COEFF_WIDTH];
        cm[0] = dz[2] + post0.abs() * (z[2].abs() + 3.0);
        cm[1] = dz[3] + post1.abs() * (z[3].abs() + 3.0);
        let dz_max = dz[4].max(dz[5]).max(dz[6].max(dz[7]));
        let sk_scale: f64 = f64::from(p.iterations) * 4.0 + 6.0;
        for k in 0..4 {
            cm[2 + k] = dz_max * sk_scale + mix[k].abs() * (z[4 + k].abs() + sk_scale);
        }

        let p0 = bf64(pre0);
        let p1 = bf64(pre1);
        for d in 0..h {
            let b_unscaled = bf64(p0 * rv[d] + p1 * rv[h + d]);
            let bv = if p.pre_scale != 1.0 {
                bf64(f64::from(p.pre_scale) * b_unscaled)
            } else {
                b_unscaled
            };
            br[d] = bv;
            tmp[d] = bv * bv;
        }
        let ss_b = sum_in(acc, order, &tmp[..h]);
        let inv_b = 1.0 / (ss_b / h as f64 + f64::from(p.eps)).sqrt();
        for d in 0..h {
            let sw = bf_val(pre.sub_w[d]);
            let w_eff = if p.shift_norm { 1.0 + sw } else { sw };
            let yv = (br[d] * inv_b) * w_eff;
            norm[r * h + d] = yv;
            mag_norm[r * h + d] = yv.abs() * 0.5;
        }
        if p.xs_group > 0 {
            let xs_w = xs.as_deref_mut().expect("xs buffer when xs_group > 0");
            let xs_m = mag_xs
                .as_deref_mut()
                .expect("mag_xs buffer when xs_group > 0");
            let groups = h.checked_div(p.xs_group).expect("positive xs_group");
            for g in 0..groups {
                let base = g * p.xs_group;
                let mut ab: f64 = 0.0;
                for i in 0..p.xs_group {
                    let oq = bf64(norm[r * h + base + i]);
                    tmp[i] = oq;
                    ab += oq.abs();
                }
                xs_w[g * p.xs_stride + r] = sum_in(acc, order, &tmp[..p.xs_group]);
                xs_m[g * p.xs_stride + r] = ab;
            }
        }
    }
}

/// Exact PyTorch BF16-rounded FP32 simulation for `sn_mhc_pre_norm`.
/// Upstream `mhc_ref.zig:296  pub fn preNormSim`.
pub fn pre_norm_sim(pre: PreIn<'_>, rows: usize, p: &Params, out: PreSimOut<'_>) {
    let h = p.hidden;
    let two_h = 2 * h;
    let mut rv = vec![0.0f32; two_h];
    let mut br = vec![0.0f32; h];

    let PreSimOut {
        coeff,
        norm,
        mut xs,
    } = out;

    for r in 0..rows {
        let mut ss: f32 = 0.0;
        for j in 0..two_h {
            let v = from_bf16(pre.r_in[r * two_h + j]);
            rv[j] = v;
            ss += v * v;
        }
        let inv_rms = 1.0 / (ss / two_h as f32 + p.eps).sqrt();

        let mut z = [0.0f32; 8];
        for m in 0..8 {
            let wm = &pre.w[m * two_h..][..two_h];
            let mut dot: f32 = 0.0;
            for j in 0..two_h {
                dot += rv[j] * wm[j];
            }
            z[m] = dot * inv_rms + pre.b[m];
        }

        let pre0 = 1.0 / (1.0 + (-z[0]).exp());
        let pre1 = 1.0 / (1.0 + (-z[1]).exp());
        let post0 = 2.0 / (1.0 + (-z[2]).exp());
        let post1 = 2.0 / (1.0 + (-z[3]).exp());
        let mix = sinkhorn2x2_f32([z[4], z[5], z[6], z[7]], p.iterations);

        coeff[r * COEFF_WIDTH..][..COEFF_WIDTH].copy_from_slice(&[
            to_bf16(post0),
            to_bf16(post1),
            to_bf16(mix[0]),
            to_bf16(mix[1]),
            to_bf16(mix[2]),
            to_bf16(mix[3]),
        ]);

        let p0 = round_bf16(pre0);
        let p1 = round_bf16(pre1);
        let mut ss_b: f32 = 0.0;
        for d in 0..h {
            let mut bv = round_bf16(p0 * rv[d] + p1 * rv[h + d]);
            if p.pre_scale != 1.0 {
                bv = round_bf16(p.pre_scale * bv);
            }
            br[d] = bv;
            ss_b += bv * bv;
        }
        let inv_b = 1.0 / (ss_b / h as f32 + p.eps).sqrt();
        for d in 0..h {
            let sw = from_bf16(pre.sub_w[d]);
            let w_eff = if p.shift_norm { 1.0 + sw } else { sw };
            norm[r * h + d] = to_bf16((br[d] * inv_b) * w_eff);
        }
        if p.xs_group > 0 {
            let xs_out = xs.as_deref_mut().expect("xs buffer when xs_group > 0");
            let groups = h.checked_div(p.xs_group).expect("positive xs_group");
            for g in 0..groups {
                let base = g * p.xs_group;
                let mut gs: f32 = 0.0;
                for i in 0..p.xs_group {
                    gs += from_bf16(norm[r * h + base + i]);
                }
                xs_out[g * p.xs_stride + r] = gs;
            }
        }
    }
}

/// Float64 reference (and Gate 4 sum simulator) for `sn_mhc_post_merge`
/// (exit or stream carry).
/// Upstream `mhc_ref.zig:358  pub fn postMergeRef`.
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn post_merge_ref(
    r_in: &[u16],
    y_in: &[u16],
    coeff: &[u16],
    rows: usize,
    hidden: usize,
    exit: bool,
    acc: Accum,
    order: Order,
    want: &mut [f64],
    mag: &mut [f64],
) {
    for r in 0..rows {
        let co = &coeff[r * COEFF_WIDTH..][..COEFF_WIDTH];
        let post = [bf_val(co[0]), bf_val(co[1])];
        let mix = [
            bf_val(co[2]),
            bf_val(co[3]),
            bf_val(co[4]),
            bf_val(co[5]),
        ];
        for d in 0..hidden {
            let r0 = bf_val(r_in[(r * 2) * hidden + d]);
            let r1 = bf_val(r_in[(r * 2 + 1) * hidden + d]);
            let yv = bf_val(y_in[r * hidden + d]);
            let mut rn = [0.0f64; 2];
            let mut rm = [0.0f64; 2];
            for s in 0..2 {
                let mt = [mix[s * 2] * r0, mix[s * 2 + 1] * r1];
                let mixed = bf64(sum_in(acc, order, &mt));
                let upd = bf64(post[s] * yv);
                let add_t = [mixed, upd];
                rn[s] = sum_in(acc, order, &add_t);
                rm[s] = mt[0].abs() + mt[1].abs() + upd.abs();
            }
            if exit {
                let b0 = bf64(rn[0]);
                let b1 = bf64(rn[1]);
                let et = [0.5 * b0, 0.5 * b1];
                want[r * hidden + d] = sum_in(acc, order, &et);
                mag[r * hidden + d] = 0.5 * (b0.abs() + b1.abs()) + 0.5 * (rm[0] + rm[1]);
            } else {
                want[(r * 2) * hidden + d] = rn[0];
                want[(r * 2 + 1) * hidden + d] = rn[1];
                mag[(r * 2) * hidden + d] = rm[0];
                mag[(r * 2 + 1) * hidden + d] = rm[1];
            }
        }
    }
}

/// Exact PyTorch BF16-rounded FP32 simulation for `sn_mhc_post_merge`.
/// Upstream `mhc_ref.zig:405  pub fn postMergeSim`.
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn post_merge_sim(
    r_in: &[u16],
    y_in: &[u16],
    coeff: &[u16],
    rows: usize,
    hidden: usize,
    exit: bool,
    out: &mut [u16],
) {
    for r in 0..rows {
        let co = &coeff[r * COEFF_WIDTH..][..COEFF_WIDTH];
        let post = [from_bf16(co[0]), from_bf16(co[1])];
        let mix = [
            from_bf16(co[2]),
            from_bf16(co[3]),
            from_bf16(co[4]),
            from_bf16(co[5]),
        ];
        for d in 0..hidden {
            let r0 = from_bf16(r_in[(r * 2) * hidden + d]);
            let r1 = from_bf16(r_in[(r * 2 + 1) * hidden + d]);
            let yv = from_bf16(y_in[r * hidden + d]);
            let mut rn = [0u16; 2];
            for s in 0..2 {
                let mixed = round_bf16(mix[s * 2] * r0 + mix[s * 2 + 1] * r1);
                let upd = round_bf16(post[s] * yv);
                rn[s] = to_bf16(mixed + upd);
            }
            if exit {
                out[r * hidden + d] = to_bf16(0.5 * (from_bf16(rn[0]) + from_bf16(rn[1])));
            } else {
                out[(r * 2) * hidden + d] = rn[0];
                out[(r * 2 + 1) * hidden + d] = rn[1];
            }
        }
    }
}

/// Float64 reference for fused `sn_mhc_post_and_pre_norm`, matching
/// sequential `postMerge` -> `preNorm`.
/// Upstream `mhc_ref.zig:439  pub fn postAndPreNormRef`.
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn post_and_pre_norm_ref(
    r_in: &[u16],
    y_in: &[u16],
    coeff_in: &[u16],
    w_next: &[f32],
    b_next: &[f32],
    sub_w_next: &[u16],
    rows: usize,
    p: &Params,
    acc: Accum,
    order: Order,
    want_r_next: &mut [f64],
    mag_r_next: &mut [f64],
    out: PreRefOut<'_>,
) {
    post_merge_ref(
        r_in,
        y_in,
        coeff_in,
        rows,
        p.hidden,
        false,
        acc,
        order,
        want_r_next,
        mag_r_next,
    );
    let mut r_bf = vec![0u16; rows * 2 * p.hidden];
    for (dst, &v) in r_bf.iter_mut().zip(want_r_next.iter()) {
        *dst = to_bf16(bf64(v) as f32);
    }
    pre_norm_ref(
        PreIn {
            r_in: &r_bf,
            w: w_next,
            b: b_next,
            sub_w: sub_w_next,
        },
        rows,
        p,
        acc,
        order,
        out,
    );
}

/// Exact PyTorch BF16 simulation for fused `sn_mhc_post_and_pre_norm`.
/// Upstream `mhc_ref.zig:463  pub fn postAndPreNormSim`.
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn post_and_pre_norm_sim(
    r_in: &[u16],
    y_in: &[u16],
    coeff_in: &[u16],
    w_next: &[f32],
    b_next: &[f32],
    sub_w_next: &[u16],
    rows: usize,
    p: &Params,
    r_next_out: &mut [u16],
    out: PreSimOut<'_>,
) {
    post_merge_sim(r_in, y_in, coeff_in, rows, p.hidden, false, r_next_out);
    pre_norm_sim(
        PreIn {
            r_in: r_next_out,
            w: w_next,
            b: b_next,
            sub_w: sub_w_next,
        },
        rows,
        p,
        out,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::contract::zig_random::Random;

    /// Zig's `Random.float(f32)` (the same arm as qwen35's test-only
    /// `ZigRandomExt`: 23 mantissa bits and the leading-zero exponent).
    fn float_f32(rng: &mut Random) -> f32 {
        let rand = rng.next();
        let mut rand_lz = rand.leading_zeros();
        if rand_lz >= 41 {
            rand_lz = 41 + rng.next().leading_zeros();
            if rand_lz == 41 + 64 {
                rand_lz += ((rng.next() as u32) | 0x7FF).leading_zeros();
            }
        }
        let mantissa = (rand as u32) & 0x7f_ffff;
        let exponent = (126 - rand_lz) << 23;
        f32::from_bits(exponent | mantissa)
    }

    #[test]
    fn mhc_ref_sinkhorn_produces_doubly_stochastic_2x2_matrix_and_prenorm_postmerge_match() {
        // upstream families/sensenova_loop/mhc_ref.zig:480
        let h: usize = 64;
        let rows: usize = 2;
        let mut r_in = vec![0u16; rows * 2 * h];
        let mut w = vec![0f32; 8 * 2 * h];
        let b = [
            -1.0986123f32,
            1.0986123,
            0.0,
            0.0,
            2.639057,
            0.0,
            0.0,
            2.639057,
        ];
        let mut sub_w = vec![0u16; h];
        let mut y_in = vec![0u16; rows * h];

        let mut rng = Random::new(42);
        for v in r_in.iter_mut() {
            *v = to_bf16((float_f32(&mut rng) * 2.0 - 1.0) * 3.0);
        }
        for v in w.iter_mut() {
            *v = (float_f32(&mut rng) * 2.0 - 1.0) * 0.02;
        }
        for v in sub_w.iter_mut() {
            *v = to_bf16((float_f32(&mut rng) * 2.0 - 1.0) * 0.1);
        }
        for v in y_in.iter_mut() {
            *v = to_bf16((float_f32(&mut rng) * 2.0 - 1.0) * 2.0);
        }

        let p = Params {
            hidden: h,
            iterations: 20,
            pre_scale: 0.5,
            eps: 1e-6,
            shift_norm: true,
            exit: false,
            xs_group: 64,
            xs_stride: rows,
        };
        let mut wc = vec![0f64; rows * COEFF_WIDTH];
        let mut mc = vec![0f64; rows * COEFF_WIDTH];
        let mut wn = vec![0f64; rows * h];
        let mut mn = vec![0f64; rows * h];
        let mut wxs = vec![0f64; rows];
        let mut mxs = vec![0f64; rows];

        let pin = PreIn {
            r_in: &r_in,
            w: &w,
            b: &b,
            sub_w: &sub_w,
        };
        pre_norm_ref(
            pin,
            rows,
            &p,
            Accum::None,
            Order::Sequential,
            PreRefOut {
                coeff: &mut wc,
                mag_coeff: &mut mc,
                norm: &mut wn,
                mag_norm: &mut mn,
                xs: Some(&mut wxs),
                mag_xs: Some(&mut mxs),
            },
        );
        for r in 0..rows {
            let c = &wc[r * COEFF_WIDTH..];
            assert!((c[2] + c[3] - 1.0).abs() <= 1e-3);
            assert!((c[4] + c[5] - 1.0).abs() <= 1e-3);
            assert!((c[2] + c[4] - 1.0).abs() <= 1e-12);
            assert!((c[3] + c[5] - 1.0).abs() <= 1e-12);
        }

        let mut sc = vec![0u16; rows * COEFF_WIDTH];
        let mut sn = vec![0u16; rows * h];
        let mut sxs = vec![0f32; rows];
        pre_norm_sim(
            pin,
            rows,
            &p,
            PreSimOut {
                coeff: &mut sc,
                norm: &mut sn,
                xs: Some(&mut sxs),
            },
        );
        for (&ref_v, &sim_bits) in wn.iter().zip(sn.iter()) {
            let sim_v: f64 = f64::from(from_bf16(sim_bits));
            assert!(
                (ref_v - sim_v).abs() <= ref_v.abs() * 2f64.powi(-6) + 2f64.powi(-12),
                "ref {ref_v} sim {sim_v}"
            );
        }

        let mut r_fused = vec![0u16; rows * 2 * h];
        let mut c_fused = vec![0u16; rows * COEFF_WIDTH];
        let mut n_fused = vec![0u16; rows * h];
        let mut xs_fused = vec![0f32; rows];
        post_and_pre_norm_sim(
            &r_in,
            &y_in,
            &sc,
            &w,
            &b,
            &sub_w,
            rows,
            &p,
            &mut r_fused,
            PreSimOut {
                coeff: &mut c_fused,
                norm: &mut n_fused,
                xs: Some(&mut xs_fused),
            },
        );

        let mut r_seq = vec![0u16; rows * 2 * h];
        let mut c_seq = vec![0u16; rows * COEFF_WIDTH];
        let mut n_seq = vec![0u16; rows * h];
        let mut xs_seq = vec![0f32; rows];
        post_merge_sim(&r_in, &y_in, &sc, rows, h, false, &mut r_seq);
        pre_norm_sim(
            PreIn {
                r_in: &r_seq,
                w: &w,
                b: &b,
                sub_w: &sub_w,
            },
            rows,
            &p,
            PreSimOut {
                coeff: &mut c_seq,
                norm: &mut n_seq,
                xs: Some(&mut xs_seq),
            },
        );
        assert_eq!(r_seq, r_fused);
        assert_eq!(c_seq, c_fused);
        assert_eq!(n_seq, n_fused);
        assert_eq!(xs_seq, xs_fused);
    }

    // port-added: the enter/exit paths and every accumulation/sum order,
    // plus the f16 arm and the fused float64 reference.
    #[test]
    fn mhc_ref_enter_exit_and_accumulation_orders_match_their_definitions() {
        let h = 4;
        let rows = 1;
        let h_in = [to_bf16(1.0), to_bf16(-2.0), to_bf16(0.5), to_bf16(3.0)];
        let pend = [to_bf16(0.5), to_bf16(1.0), to_bf16(0.25), to_bf16(-1.0)];
        let mut r_out = vec![0u16; rows * 2 * h];
        let mut h_out = vec![0u16; h];
        enter_sim(
            &h_in,
            Some(&pend),
            rows,
            h,
            &mut r_out,
            Some(&mut h_out),
        );
        assert_eq!(h_out, [
            to_bf16(1.5),
            to_bf16(-1.0),
            to_bf16(0.75),
            to_bf16(2.0)
        ]);
        assert_eq!(&r_out[..h], &h_out[..]);
        assert_eq!(&r_out[h..], &h_out[..]);

        let mut rr = vec![0f64; rows * 2 * h];
        let mut rm = vec![0f64; rows * 2 * h];
        let mut rh = vec![0f64; h];
        let mut rhm = vec![0f64; h];
        enter_ref(
            &h_in,
            Some(&pend),
            rows,
            h,
            &mut rr,
            &mut rm,
            Some(&mut rh),
            Some(&mut rhm),
        );
        assert_eq!(rh[0], 1.5);
        assert_eq!(rhm[0], 1.0 + 0.5);
        assert_eq!(&rr[..h], &rr[h..]);
        enter_ref(&h_in, None, rows, h, &mut rr, &mut rm, None, None);
        assert_eq!(rm[0], 0.0);

        let vals = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        assert_eq!(sum_in(Accum::None, Order::Sequential, &vals), 45.0);
        for acc in [Accum::F32, Accum::F16, Accum::Bf16, Accum::None] {
            for order in [Order::Sequential, Order::Pairwise, Order::Strided] {
                let total = sum_in(acc, order, &vals);
                assert!((total - 45.0).abs() < 1.0, "{acc:?} {order:?} {total}");
            }
        }
        assert_eq!(sum_in(Accum::F32, Order::Pairwise, &[]), 0.0);
        assert_eq!(round_bf16(1.0 + 2f32.powi(-8)), 1.0);
        assert!(from_bf16(to_bf16(f32::NAN)).is_nan());
        assert!(bf64(2f64.powi(128) * 0.9999).is_infinite());

        // exit post-merge averages the two streams into one row.
        let coeff = [to_bf16(1.0), to_bf16(1.0), to_bf16(1.0), to_bf16(0.0), to_bf16(0.0), to_bf16(1.0)];
        let r_in = [
            to_bf16(1.0),
            to_bf16(2.0),
            to_bf16(3.0),
            to_bf16(4.0),
            to_bf16(5.0),
            to_bf16(6.0),
            to_bf16(7.0),
            to_bf16(8.0),
        ];
        let y_in = [to_bf16(1.0), to_bf16(0.0), to_bf16(0.0), to_bf16(1.0)];
        let mut out = vec![0u16; h];
        post_merge_sim(&r_in, &y_in, &coeff, rows, h, true, &mut out);
        for (d, &v) in out.iter().enumerate() {
            let r0 = f32::from_bits((r_in[d] as u32) << 16);
            let r1 = f32::from_bits((r_in[h + d] as u32) << 16);
            let yv = from_bf16(y_in[d]);
            let mixed0 = round_bf16(r0);
            let upd = round_bf16(yv);
            let s0 = to_bf16(mixed0 + upd);
            let mixed1 = round_bf16(r1);
            let s1 = to_bf16(mixed1 + upd);
            assert_eq!(v, to_bf16(0.5 * (from_bf16(s0) + from_bf16(s1))));
        }
    }
}

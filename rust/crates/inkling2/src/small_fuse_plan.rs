//! ABI, flags, launch geometry and bit-exact FP32/BF16 reference models for
//! Inkling 2 Mini small-kernel fusions.
//!
//! Port of `zig/src/families/inkling2/small_fuse_plan.zig` (446 lines).

pub const HIDDEN: u32 = 2304;
pub const RANK: u32 = 64;
pub const EXPERTS: u32 = 128;
pub const TOPK: u32 = 8;
pub const MAX_ROWS: u32 = 64;
pub const MAX_GROUP_PAIRS: u32 = 512;
pub const EXL3_ACTIVE_WORDS: u32 = 4;
pub const EXL3_DOWN_ARG: u32 = 136;
pub const EXL3_META_WORDS: u32 = 140;
pub const EPS: f32 = 1e-6;
/// binary32(0x3caaaaab).
pub const AR_SCALE: f32 = f32::from_bits(0x3caa_aaab);

/// The fused path's flags.
///
/// Upstream: `small_fuse_plan.zig:15  pub const Flags`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flags {
    pub mlp_post: bool,
}

impl Flags {
    /// Whether any flag is set.
    ///
    /// Upstream: `small_fuse_plan.zig:19  pub fn any`.
    pub fn any(self) -> bool {
        self.mlp_post
    }

    /// Whether the post library is wanted.
    ///
    /// Upstream: `small_fuse_plan.zig:22  pub fn wantsPostLib`.
    pub fn wants_post_lib(self) -> bool {
        self.mlp_post
    }
}

/// Upstream: `small_fuse_plan.zig:26  pub const PostConvSegsArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostConvSegsArgs {
    pub raw_base: u64,
    pub width: u32,
    pub n_segs: u32,
    pub boundary: u32,
    pub pad: u32,
}

/// Upstream: `small_fuse_plan.zig:27  pub const PostConvStaticArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostConvStaticArgs {
    pub rows: u32,
    pub channels: u32,
    pub boundary: u32,
}

/// Upstream: `small_fuse_plan.zig:28  pub const ArNormArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArNormArgs {
    pub sources: u32,
    pub queries: u32,
    pub rows: u32,
}

/// Upstream: `small_fuse_plan.zig:29  pub const LoopArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoopArgs {
    pub rows: u32,
    pub stride: u32,
    pub roles: u32,
    pub scratch_stride: u32,
}

/// The post kernels' exported symbols (small_fuse_plan.zig:30).
pub const POST_SYMBOLS: [&str; 4] = [
    "tf_ink2_stage_conv_mlp_partial",
    "tf_ink2_stage_conv_attn_partial",
    "tf_ink2_conv_static_mlp_partial",
    "tf_ink2_conv_static_attn_partial",
];

/// The bf16 bits of `x`: nearest, ties to even, NaN kept.
///
/// Upstream: `small_fuse_plan.zig:37  pub fn bf16Bits`.
pub fn bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    (bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1) >> 16) as u16
}

/// The f32 a bf16 bit pattern means.
///
/// Upstream: `small_fuse_plan.zig:42  pub fn bf16ToF32`.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn rsqrt_f32(x: f32) -> f32 {
    1.0 / x.sqrt()
}

fn sigmoid_f32(x: f32) -> f32 {
    let e: f32 = (-x.abs()).exp();
    if x < 0.0 {
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + e)
    }
}

fn order_key(v_in: f32) -> u32 {
    let v = if v_in == 0.0 { 0.0 } else { v_in };
    let b = v.to_bits();
    if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

fn simd_sum32(vals: [f32; 32]) -> f32 {
    let mut s = vals;
    let mut step: usize = 16;
    while step >= 1 {
        for i in 0..step {
            s[i] += s[i + step];
        }
        step >>= 1;
    }
    s[0]
}

/// Simulates the norm kernel on one FP32 row of width 2304 with 256 threads
/// and explicit fma.
///
/// Upstream: `small_fuse_plan.zig:79  pub fn spNormRowRef`.
pub fn sp_norm_row_ref(x: &[f32], nw: &[u16], out: &mut [u16]) {
    let hidden = HIDDEN as usize;
    assert!(x.len() == hidden && nw.len() == hidden && out.len() == hidden);
    let mut part = [0f32; 8];
    for (sg, p) in part.iter_mut().enumerate() {
        let mut lanes = [0f32; 32];
        for (lane, l) in lanes.iter_mut().enumerate() {
            let t = sg * 32 + lane;
            let mut sum: f32 = 0.0;
            for k in 0..9 {
                let v = x[t + k * 256];
                sum = v.mul_add(v, sum);
            }
            *l = sum;
        }
        *p = simd_sum32(lanes);
    }
    let mut total: f32 = 0.0;
    for s in part {
        total += s;
    }
    let inv = rsqrt_f32(total / 2304.0 + EPS);
    for d in 0..hidden {
        out[d] = bf16_bits(bf16_to_f32(nw[d]) * (x[d] * inv));
    }
}

/// One row of the static convolution with the staged history, committing the
/// ring when asked.
///
/// Upstream: `small_fuse_plan.zig:106  pub fn stageConvStaticStep`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's buffer list
pub fn stage_conv_static_step(
    hist: &mut [u16],
    raw: &[u16],
    weight: &[u16],
    staged: &mut [u16],
    out: &mut [u16],
    rows: usize,
    width: usize,
    commit: bool,
) {
    let norm = 5.0f32.sqrt();
    for c in 0..width {
        let mut t0 = hist[c];
        let mut t1 = hist[width + c];
        let mut t2 = hist[2 * width + c];
        staged[c] = t0;
        staged[width + c] = t1;
        staged[2 * width + c] = t2;
        let w0 = bf16_to_f32(weight[c * 4]);
        let w1 = bf16_to_f32(weight[c * 4 + 1]);
        let w2 = bf16_to_f32(weight[c * 4 + 2]);
        let w3 = bf16_to_f32(weight[c * 4 + 3]);
        for r in 0..rows {
            let t3 = raw[r * width + c];
            staged[(3 + r) * width + c] = t3;
            let mut sum = bf16_to_f32(t3);
            sum += w0 * bf16_to_f32(t0);
            sum += w1 * bf16_to_f32(t1);
            sum += w2 * bf16_to_f32(t2);
            sum += w3 * bf16_to_f32(t3);
            out[r * width + c] = bf16_bits(sum / norm);
            t0 = t1;
            t1 = t2;
            t2 = t3;
        }
        if commit {
            hist[c] = t0;
            hist[width + c] = t1;
            hist[2 * width + c] = t2;
        }
    }
}

/// The fused stage conv + MLP partial.
///
/// Upstream: `small_fuse_plan.zig:135  pub fn fusedStageConvMlpPartial`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's buffer list
pub fn fused_stage_conv_mlp_partial(
    hist: &mut [u16],
    raw: &[u16],
    weight: &[u16],
    staged: &mut [u16],
    partial: &[f32],
    p_out: &mut [u16],
    row0: usize,
    rows: usize,
    width: usize,
    commit: bool,
) {
    let norm = 5.0f32.sqrt();
    for c in 0..width {
        let mut t0 = hist[c];
        let mut t1 = hist[width + c];
        let mut t2 = hist[2 * width + c];
        staged[c] = t0;
        staged[width + c] = t1;
        staged[2 * width + c] = t2;
        let w0 = bf16_to_f32(weight[c * 4]);
        let w1 = bf16_to_f32(weight[c * 4 + 1]);
        let w2 = bf16_to_f32(weight[c * 4 + 2]);
        let w3 = bf16_to_f32(weight[c * 4 + 3]);
        for r in 0..rows {
            let t3 = raw[r * width + c];
            staged[(3 + r) * width + c] = t3;
            let mut sum = bf16_to_f32(t3);
            sum += w0 * bf16_to_f32(t0);
            sum += w1 * bf16_to_f32(t1);
            sum += w2 * bf16_to_f32(t2);
            sum += w3 * bf16_to_f32(t3);
            let conv_bf = bf16_bits(sum / norm);
            let idx = (row0 + r) * width + c;
            p_out[idx] = bf16_bits(partial[idx] + bf16_to_f32(conv_bf));
            t0 = t1;
            t1 = t2;
            t2 = t3;
        }
        if commit {
            hist[c] = t0;
            hist[width + c] = t1;
            hist[2 * width + c] = t2;
        }
    }
}

/// The fused stage conv + attention partial: a boundary row keeps the
/// convolution, the rest add it, and the boundary row's input is staged.
///
/// Upstream: `small_fuse_plan.zig:163  pub fn fusedStageConvAttnPartial`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's buffer list
pub fn fused_stage_conv_attn_partial(
    hist: &mut [u16],
    raw: &[u16],
    weight: &[u16],
    staged: &mut [u16],
    p_in: &[u16],
    blocks: &mut [u16],
    partial: &mut [f32],
    row0: usize,
    rows: usize,
    width: usize,
    boundary: u32,
    commit: bool,
) {
    let norm = 5.0f32.sqrt();
    for c in 0..width {
        let mut t0 = hist[c];
        let mut t1 = hist[width + c];
        let mut t2 = hist[2 * width + c];
        staged[c] = t0;
        staged[width + c] = t1;
        staged[2 * width + c] = t2;
        let w0 = bf16_to_f32(weight[c * 4]);
        let w1 = bf16_to_f32(weight[c * 4 + 1]);
        let w2 = bf16_to_f32(weight[c * 4 + 2]);
        let w3 = bf16_to_f32(weight[c * 4 + 3]);
        for r in 0..rows {
            let t3 = raw[r * width + c];
            staged[(3 + r) * width + c] = t3;
            let mut sum = bf16_to_f32(t3);
            sum += w0 * bf16_to_f32(t0);
            sum += w1 * bf16_to_f32(t1);
            sum += w2 * bf16_to_f32(t2);
            sum += w3 * bf16_to_f32(t3);
            let conv_bf = bf16_bits(sum / norm);
            let gr = row0 + r;
            let idx = gr * width + c;
            let pv = p_in[idx];
            partial[idx] = if boundary != 0 {
                bf16_to_f32(conv_bf)
            } else {
                bf16_to_f32(pv) + bf16_to_f32(conv_bf)
            };
            if boundary != 0 {
                blocks[(gr * 4 + (boundary as usize - 1)) * width + c] = pv;
            }
            t0 = t1;
            t1 = t2;
            t2 = t3;
        }
        if commit {
            hist[c] = t0;
            hist[width + c] = t1;
            hist[2 * width + c] = t2;
        }
    }
}

/// One AR row over the blocks, a f32 or bf16 partial, and the query, in the
/// kernel's strided reduction order.
///
/// Upstream: `small_fuse_plan.zig:193  pub fn arRowRef`.
pub fn ar_row_ref(
    blocks: &[u16],
    partial_f32: Option<&[f32]>,
    partial_bf16: Option<&[u16]>,
    query: &[f32],
    sources: usize,
    out: &mut [f32],
) {
    let hidden = HIDDEN as usize;
    let mut means = [0f32; 5];
    let mut weights = [0f32; 5];
    let source = |s: usize, d: usize| -> f32 {
        if s + 1 == sources {
            match partial_f32 {
                Some(pf) => pf[d],
                None => bf16_to_f32(partial_bf16.expect("a partial")[d]),
            }
        } else {
            bf16_to_f32(blocks[s * hidden + d])
        }
    };
    for (s, mean) in means.iter_mut().enumerate().take(sources) {
        let mut red = [0f32; 8];
        for (sg, r) in red.iter_mut().enumerate() {
            let mut lanes = [0f32; 32];
            for (lane, l) in lanes.iter_mut().enumerate() {
                let t = sg * 32 + lane;
                let mut ss: f32 = 0.0;
                for k in 0..9 {
                    let x = source(s, t + k * 256);
                    ss += x * x;
                }
                *l = ss;
            }
            *r = simd_sum32(lanes);
        }
        let mut ss: f32 = 0.0;
        for j in red {
            ss += j;
        }
        *mean = rsqrt_f32(ss / 2304.0 + EPS);
    }
    let mut peak: f32 = f32::NEG_INFINITY;
    for s in 0..sources {
        let mut red = [0f32; 8];
        for (sg, r) in red.iter_mut().enumerate() {
            let mut lanes = [0f32; 32];
            for (lane, l) in lanes.iter_mut().enumerate() {
                let t = sg * 32 + lane;
                let mut dot: f32 = 0.0;
                for k in 0..9 {
                    let d = t + k * 256;
                    dot += query[d] * (source(s, d) * means[s]);
                }
                *l = dot;
            }
            *r = simd_sum32(lanes);
        }
        let mut dot: f32 = 0.0;
        for j in red {
            dot += j;
        }
        weights[s] = dot * AR_SCALE;
        peak = peak.max(weights[s]);
    }
    let mut den: f32 = 0.0;
    for w in &mut weights[..sources] {
        *w = (*w - peak).exp();
        den += *w;
    }
    for w in &mut weights[..sources] {
        *w /= den;
    }
    for (d, o) in out.iter_mut().take(hidden).enumerate() {
        let mut acc: f32 = 0.0;
        for s in 0..sources {
            acc += weights[s] * (source(s, d) * means[s]);
        }
        *o = acc;
    }
}

/// The fused AR + norm row.
///
/// Upstream: `small_fuse_plan.zig:238  pub fn fusedArNormRow`.
pub fn fused_ar_norm_row(
    blocks: &[u16],
    partial_f32: Option<&[f32]>,
    partial_bf16: Option<&[u16]>,
    query: &[f32],
    nw: &[u16],
    sources: usize,
    out: &mut [u16],
) {
    let mut ar_tmp = [0f32; HIDDEN as usize];
    ar_row_ref(
        blocks,
        partial_f32,
        partial_bf16,
        query,
        sources,
        &mut ar_tmp,
    );
    sp_norm_row_ref(&ar_tmp, nw, out);
}

/// The blend reference: tanh gated forget and gain over the rank-64 zeta.
///
/// Upstream: `small_fuse_plan.zig:244  pub fn blendRowRef`.
pub fn blend_row_ref(
    h: &[f32],
    m: &[f32],
    zeta: &[u16],
    forget: &[u16],
    gain: &[u16],
    out: &mut [f32],
) {
    for d in 0..HIDDEN as usize {
        let mut fdot: f32 = 0.0;
        let mut gdot: f32 = 0.0;
        for r in 0..RANK as usize {
            let z = bf16_to_f32(zeta[r]);
            fdot += bf16_to_f32(forget[d * RANK as usize + r]) * z;
            gdot += bf16_to_f32(gain[d * RANK as usize + r]) * z;
        }
        let f = fdot.tanh();
        let g = gdot.tanh();
        let keep: f32 = 1.0 - f;
        out[d] = keep * h[d] + g * m[d];
    }
}

/// The fused blend + norm row: the blend's values then the norm kernel's
/// reduction.
///
/// Upstream: `small_fuse_plan.zig:258  pub fn fusedBlendNormRow`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's buffer list
pub fn fused_blend_norm_row(
    h: &[f32],
    m: &[f32],
    zeta: &[u16],
    forget: &[u16],
    gain: &[u16],
    nw: &[u16],
    out: &mut [u16],
) {
    let hidden = HIDDEN as usize;
    let rank = RANK as usize;
    let mut z_tg = [0f32; RANK as usize];
    for (r, z) in z_tg.iter_mut().enumerate() {
        *z = bf16_to_f32(zeta[r]);
    }
    let mut vals = [0f32; HIDDEN as usize];
    let mut part = [0f32; 8];
    for (sg, p) in part.iter_mut().enumerate() {
        let mut lanes = [0f32; 32];
        for (lane, l) in lanes.iter_mut().enumerate() {
            let t = sg * 32 + lane;
            let mut sum: f32 = 0.0;
            let mut k0: usize = 0;
            while k0 < 9 {
                let mut fd = [0f32; 3];
                let mut gd = [0f32; 3];
                let ds = [t + k0 * 256, t + (k0 + 1) * 256, t + (k0 + 2) * 256];
                let mut r: usize = 0;
                while r < rank {
                    for b in 0..3 {
                        for u in 0..4 {
                            fd[b] += bf16_to_f32(forget[ds[b] * rank + r + u]) * z_tg[r + u];
                            gd[b] += bf16_to_f32(gain[ds[b] * rank + r + u]) * z_tg[r + u];
                        }
                    }
                    r += 4;
                }
                for b in 0..3 {
                    let keep: f32 = 1.0 - fd[b].tanh();
                    let v = keep * h[ds[b]] + gd[b].tanh() * m[ds[b]];
                    vals[ds[b]] = v;
                    sum = v.mul_add(v, sum);
                }
                k0 += 3;
            }
            *l = sum;
        }
        *p = simd_sum32(lanes);
    }
    let mut total: f32 = 0.0;
    for s in part {
        total += s;
    }
    let inv = rsqrt_f32(total / 2304.0 + EPS);
    for d in 0..hidden {
        out[d] = bf16_bits(bf16_to_f32(nw[d]) * (vals[d] * inv));
    }
}

#[allow(clippy::too_many_arguments)] // upstream's scalar signature, one register each
fn router_dot4(a0: f32, a1: f32, a2: f32, a3: f32, b0: f32, b1: f32, b2: f32, b3: f32) -> f32 {
    (a0 * b0 + a1 * b1) + (a2 * b2 + a3 * b3)
}

/// The router's score row: each expert's sigmoid dot in the kernel's lane
/// order.
///
/// Upstream: `small_fuse_plan.zig:330  pub fn routerScoreRow`.
pub fn router_score_row(x: &[u16], weight: &[u16], scores: &mut [f32; EXPERTS as usize]) {
    let hidden = HIDDEN as usize;
    for (e, score) in scores.iter_mut().enumerate() {
        let mut lanes = [0f32; 32];
        for (lane, l) in lanes.iter_mut().enumerate() {
            let mut acc: f32 = 0.0;
            let mut i: usize = 8 * lane;
            while i < hidden {
                let d0 = router_dot4(
                    bf16_to_f32(weight[e * hidden + i]),
                    bf16_to_f32(weight[e * hidden + i + 1]),
                    bf16_to_f32(weight[e * hidden + i + 2]),
                    bf16_to_f32(weight[e * hidden + i + 3]),
                    bf16_to_f32(x[i]),
                    bf16_to_f32(x[i + 1]),
                    bf16_to_f32(x[i + 2]),
                    bf16_to_f32(x[i + 3]),
                );
                let d1 = router_dot4(
                    bf16_to_f32(weight[e * hidden + i + 4]),
                    bf16_to_f32(weight[e * hidden + i + 5]),
                    bf16_to_f32(weight[e * hidden + i + 6]),
                    bf16_to_f32(weight[e * hidden + i + 7]),
                    bf16_to_f32(x[i + 4]),
                    bf16_to_f32(x[i + 5]),
                    bf16_to_f32(x[i + 6]),
                    bf16_to_f32(x[i + 7]),
                );
                acc += d0 + d1;
                i += 256;
            }
            *l = acc;
        }
        *score = sigmoid_f32(simd_sum32(lanes));
    }
}

/// The router's pick: the top-k by biased score (the ordered-key path when no
/// key is NaN, else a bitmask or bool set), sorted ids, normalized weights.
///
/// Upstream: `small_fuse_plan.zig:347  pub fn routerPickRow`.
pub fn router_pick_row(
    scores: &[f32; EXPERTS as usize],
    bias: &[f32],
    ids: &mut [u32],
    weights: &mut [f32],
    use_bitmask_nan: bool,
) {
    let experts = EXPERTS as usize;
    let topk = TOPK as usize;
    let mut has_nan = false;
    let mut key = [0f32; EXPERTS as usize];
    for e in 0..experts {
        key[e] = scores[e] + bias[e];
        if key[e].is_nan() {
            has_nan = true;
        }
    }
    let mut picked = [0u32; TOPK as usize];
    let mut chosen = [0f32; TOPK as usize];
    if !has_nan {
        let mut okey = [0u32; EXPERTS as usize];
        for e in 0..experts {
            okey[e] = order_key(key[e]);
        }
        let mut taken = [false; EXPERTS as usize];
        for r in 0..topk {
            let mut best_k: u32 = 0;
            let mut best_e: u32 = u32::MAX;
            for e in 0..experts {
                if !taken[e] && (okey[e] > best_k || (okey[e] == best_k && (e as u32) < best_e)) {
                    best_k = okey[e];
                    best_e = e as u32;
                }
            }
            taken[best_e as usize] = true;
            picked[r] = best_e;
            chosen[r] = scores[best_e as usize];
        }
    } else if use_bitmask_nan {
        let mut used = [0u32; 4];
        for j in 0..topk {
            let mut best: usize = experts;
            for e in 0..experts {
                if (used[e >> 5] >> (e & 31)) & 1 == 0 {
                    let ke = scores[e] + bias[e];
                    let kb: f32 = if best == experts {
                        0.0
                    } else {
                        scores[best] + bias[best]
                    };
                    if best == experts || ke > kb {
                        best = e;
                    }
                }
            }
            used[best >> 5] |= 1 << (best & 31);
            picked[j] = best as u32;
            chosen[j] = scores[best];
        }
    } else {
        let mut used = [false; EXPERTS as usize];
        for j in 0..topk {
            let mut best: usize = experts;
            for e in 0..experts {
                if !used[e] {
                    let ke = scores[e] + bias[e];
                    let kb: f32 = if best == experts {
                        0.0
                    } else {
                        scores[best] + bias[best]
                    };
                    if best == experts || ke > kb {
                        best = e;
                    }
                }
            }
            used[best] = true;
            picked[j] = best as u32;
            chosen[j] = scores[best];
        }
    }
    for j in 1..topk {
        let id = picked[j];
        let sc = chosen[j];
        let mut k = j;
        while k > 0 && picked[k - 1] > id {
            picked[k] = picked[k - 1];
            chosen[k] = chosen[k - 1];
            k -= 1;
        }
        picked[k] = id;
        chosen[k] = sc;
    }
    let mut den: f32 = 1e-20;
    for c in chosen {
        den += c;
    }
    for j in 0..topk {
        ids[j] = picked[j];
        weights[j] = chosen[j] / den * 8.0;
    }
}

/// The deterministic grouping: counts, members in ascending pair order, then
/// the EXL3 active-word and down-argument metadata.
///
/// Upstream: `small_fuse_plan.zig:406  pub fn groupCompactRef`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's buffer list
pub fn group_compact_ref(
    ids: &[u32],
    counts: &mut [u32],
    members: &mut [u32],
    meta: &mut [u32],
    cap: u32,
    gu_tiles: u32,
    down_tiles: u32,
) {
    counts.fill(0);
    for e in 0..EXPERTS as usize {
        let mut n: u32 = 0;
        for (p, &id) in ids.iter().enumerate() {
            if id == e as u32 {
                if n < cap {
                    members[e * cap as usize + n as usize] = p as u32;
                }
                n += 1;
            }
        }
        counts[e] = n.min(cap);
    }
    let mut nactive: u32 = 0;
    for (e, &count) in counts.iter().enumerate() {
        if count != 0 {
            meta[EXL3_ACTIVE_WORDS as usize + nactive as usize] = e as u32;
            nactive += 1;
        }
    }
    meta[0] = gu_tiles;
    meta[1] = nactive;
    meta[2] = 1;
    meta[EXL3_DOWN_ARG as usize] = down_tiles;
    meta[EXL3_DOWN_ARG as usize + 1] = nactive;
    meta[EXL3_DOWN_ARG as usize + 2] = 1;
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: usize = HIDDEN as usize;
    const R: usize = RANK as usize;
    const E: usize = EXPERTS as usize;
    const KE: usize = TOPK as usize;

    /// Upstream has no walks for this file; these pin the bit helpers and each
    /// reference on an analytic input.
    #[test]
    fn the_bf16_helpers_round_trip_and_round_ties_to_even() {
        assert_eq!(bf16_to_f32(bf16_bits(1.0)), 1.0);
        assert_eq!(bf16_to_f32(bf16_bits(-3.5)), -3.5);
        let nan = bf16_bits(f32::NAN);
        assert!(nan & 0x40 != 0);
        assert!(bf16_to_f32(nan).is_nan());
        assert_eq!(bf16_bits(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16_bits(f32::from_bits(0x3f81_8000)), 0x3f82);
    }

    #[test]
    fn the_norm_row_simulates_the_kernel() {
        let x = [2.0f32; H];
        let nw = [bf16_bits(1.0); H];
        let mut out = [0u16; H];
        sp_norm_row_ref(&x, &nw, &mut out);
        for v in out {
            assert_eq!(v, bf16_bits(1.0), "2 * 1/sqrt(4) rounds to one");
        }
    }

    #[test]
    fn the_static_conv_step_commits_the_ring() {
        let mut hist = [bf16_bits(1.0), bf16_bits(2.0), bf16_bits(3.0)];
        let raw = [bf16_bits(4.0)];
        let weight = [bf16_bits(1.0); 4];
        let mut staged = [0u16; 4];
        let mut out = [0u16; 1];
        stage_conv_static_step(&mut hist, &raw, &weight, &mut staged, &mut out, 1, 1, true);
        assert_eq!(
            staged,
            [
                bf16_bits(1.0),
                bf16_bits(2.0),
                bf16_bits(3.0),
                bf16_bits(4.0)
            ]
        );
        assert_eq!(out[0], bf16_bits(14.0 / 5.0f32.sqrt()));
        assert_eq!(hist, [bf16_bits(2.0), bf16_bits(3.0), bf16_bits(4.0)]);
    }

    #[test]
    fn the_mlp_partial_adds_the_conv() {
        let mut hist = [0u16; 3];
        let raw = [bf16_bits(4.0)];
        let weight = [bf16_bits(1.0); 4];
        let mut staged = [0u16; 4];
        let partial = [2.0f32];
        let mut p_out = [0u16; 1];
        fused_stage_conv_mlp_partial(
            &mut hist,
            &raw,
            &weight,
            &mut staged,
            &partial,
            &mut p_out,
            0,
            1,
            1,
            false,
        );
        let conv = bf16_bits(8.0 / 5.0f32.sqrt());
        assert_eq!(p_out[0], bf16_bits(2.0 + bf16_to_f32(conv)));
        assert_eq!(hist, [0, 0, 0], "not committed");
    }

    #[test]
    fn the_attention_partial_keeps_the_boundary() {
        let raw = [bf16_bits(4.0)];
        let weight = [bf16_bits(1.0); 4];
        let p_in = [bf16_bits(2.0)];
        let conv = bf16_bits(8.0 / 5.0f32.sqrt());
        // a boundary row: the conv alone, and its input staged
        let mut hist = [0u16; 3];
        let mut staged = [0u16; 4];
        let mut blocks = [0u16; 4];
        let mut partial = [0f32; 1];
        fused_stage_conv_attn_partial(
            &mut hist,
            &raw,
            &weight,
            &mut staged,
            &p_in,
            &mut blocks,
            &mut partial,
            0,
            1,
            1,
            1,
            false,
        );
        assert_eq!(partial[0], bf16_to_f32(conv));
        assert_eq!(blocks[0], p_in[0]);
        // a non-boundary row: its input plus the conv, nothing staged
        let mut blocks = [0u16; 4];
        let mut partial = [0f32; 1];
        fused_stage_conv_attn_partial(
            &mut hist,
            &raw,
            &weight,
            &mut staged,
            &p_in,
            &mut blocks,
            &mut partial,
            0,
            1,
            1,
            0,
            false,
        );
        assert_eq!(partial[0], bf16_to_f32(p_in[0]) + bf16_to_f32(conv));
        assert_eq!(blocks, [0; 4]);
    }

    #[test]
    fn the_ar_row_normalizes_one_source() {
        let partial = vec![1.0f32; H];
        let query = vec![1.0f32; H];
        let mut out = [0f32; H];
        ar_row_ref(&[], Some(&partial), None, &query, 1, &mut out);
        let means = 1.0 / (1.0 + EPS).sqrt();
        assert!((out[0] - means).abs() < 1e-6);
        assert!((out[H - 1] - means).abs() < 1e-6);
    }

    #[test]
    fn the_blend_row_is_the_tanh_gate() {
        let h = [1.0f32; H];
        let m = [2.0f32; H];
        let zeta = [0u16; R];
        let forget = [0u16; H * R];
        let gain = [0u16; H * R];
        let mut out = [0f32; H];
        blend_row_ref(&h, &m, &zeta, &forget, &gain, &mut out);
        assert!(out.iter().all(|&v| v == 1.0), "keep 1, gain 0");
    }

    #[test]
    fn the_fused_blend_norm_row_normalizes() {
        let h = [1.0f32; H];
        let m = [1.0f32; H];
        let zeta = [0u16; R];
        let forget = [0u16; H * R];
        let gain = [0u16; H * R];
        let nw = [bf16_bits(1.0); H];
        let mut out = [0u16; H];
        fused_blend_norm_row(&h, &m, &zeta, &forget, &gain, &nw, &mut out);
        for v in out {
            assert_eq!(v, bf16_bits(1.0));
        }
    }

    #[test]
    fn the_router_score_row_is_the_sigmoid_dot() {
        let x = [0u16; H];
        let weight = [0u16; E * H];
        let mut scores = [0f32; E];
        router_score_row(&x, &weight, &mut scores);
        for s in scores {
            assert_eq!(s, 0.5);
        }
    }

    #[test]
    fn the_router_pick_sorts_and_normalizes() {
        let scores = [0.5f32; E];
        let bias: Vec<f32> = (0..E).map(|e| e as f32).collect();
        let mut ids = [0u32; KE];
        let mut weights = [0f32; KE];
        router_pick_row(&scores, &bias, &mut ids, &mut weights, false);
        let want: Vec<u32> = (120..128).collect();
        assert_eq!(ids, want[..]);
        for w in weights {
            assert!((w - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn the_router_pick_handles_nan_keys_in_both_paths() {
        let mut scores = [0.5f32; E];
        scores[3] = f32::NAN;
        let bias = [0f32; E];
        for bitmask in [false, true] {
            let mut ids = [0u32; KE];
            let mut weights = [0f32; KE];
            router_pick_row(&scores, &bias, &mut ids, &mut weights, bitmask);
            let mut sorted = ids;
            sorted.sort_unstable();
            assert_eq!(sorted, ids, "the ids are sorted");
            assert!(ids.iter().all(|&id| (id as usize) < E));
            let _ = weights; // a NaN key poisons its weight, as upstream
        }
    }

    #[test]
    fn the_group_compact_counts_caps_and_marks() {
        let ids = [0u32, 1, 0, 2, 1, 0];
        let mut counts = [0u32; E];
        let mut members = [0u32; E * 2];
        let mut meta = [0u32; EXL3_META_WORDS as usize];
        group_compact_ref(&ids, &mut counts, &mut members, &mut meta, 2, 7, 9);
        assert_eq!(counts[0], 2);
        assert_eq!(counts[1], 2);
        assert_eq!(counts[2], 1);
        assert_eq!(&members[0..2], &[0, 2]);
        assert_eq!(&members[2..4], &[1, 4]);
        assert_eq!(members[4], 3);
        assert_eq!(&meta[EXL3_ACTIVE_WORDS as usize..][..3], &[0, 1, 2]);
        assert_eq!(meta[0], 7);
        assert_eq!(meta[1], 3);
        assert_eq!(meta[2], 1);
        assert_eq!(meta[EXL3_DOWN_ARG as usize], 9);
        assert_eq!(meta[EXL3_DOWN_ARG as usize + 1], 3);
        assert_eq!(meta[EXL3_DOWN_ARG as usize + 2], 1);
    }

    #[test]
    fn the_flags_and_symbols_are_the_tables() {
        assert!(!Flags::default().any());
        assert!(!Flags::default().wants_post_lib());
        let f = Flags { mlp_post: true };
        assert!(f.any() && f.wants_post_lib());
        assert_eq!(POST_SYMBOLS.len(), 4);
        assert!(POST_SYMBOLS.iter().all(|s| s.starts_with("tf_ink2_")));
    }
}

//! Inkling 2's attention in float64, each device rounding point named: the
//! fixed reference of the attn contracts.
//!
//! Port of `zig/src/core/contract/inkling2_attn_ref.zig` (596 lines). The
//! fixed `Keys` arrays are sized by [`MAX_KEYS`] as upstream's are. Three of
//! upstream's eight walks are mirrored (the rounding helpers, the call's
//! defaults, and the pinned CUDA bits); the extent-defaults walk, the
//! key-by-key equivalence (which needs Zig's ziggurat `floatNorm`) and the
//! pinned-hash walk are deferred, and the pinned bits carry one ulp of slack
//! where Rust's and Zig's `exp` differ.

use crate::contract::rows::{self, Order};
use crate::contract::{Accum, from_bf16, to_bf16};

pub const D: usize = 128;
/// A call's default query heads: CUDA's served Small rank (TP=2); a Call
/// names its own.
pub const HEADS: usize = 24;
/// And its default key heads.
pub const KV: usize = 4;
pub const GROUP: usize = HEADS / KV;
/// A call's default rel_extent, and the longest one: the bias covers
/// distances 0..1023.
pub const EXTENT: usize = 1024;
pub const D_REL: usize = 16;
pub const QK_CLIP: f64 = 22.627416997969522; // config.json qk_l2_clip_threshold
pub const REL_CLIP: f64 = 8.0;
/// Small's and Mini's log_scaling_n_floor (tiny-random's is 128,000: `tau_at`).
pub const FLOOR_POS: f64 = 8192.0;
pub const ALPHA: f64 = 0.1; // log_scaling_alpha
pub const EPS: f64 = 1e-6; // rms_norm_eps
pub const SCALE: f64 = 0.08838834764831845; // 128^-1/2; the device's fp32 constant is within 2^-24 of it
/// Distinct keys a row's reference walks: ring slots, then the biased
/// distances.
pub const MAX_KEYS: usize = 4096 + EXTENT;

const U: f64 = 1.0 / 16_777_216.0; // 2^-24, the fp32 unit roundoff
const U_BF: f64 = 1.0 / 256.0; // 2^-8, the bf16 unit roundoff (8 significant bits)
#[allow(dead_code)]
const LOG2E: f64 = std::f64::consts::LOG2_E;

/// A bf16 half widened.
///
/// Upstream: `inkling2_attn_ref.zig:25  pub fn bf`.
pub fn bf(h: u16) -> f64 {
    f64::from(from_bf16(h))
}

/// `x` rounded once to bf16 from float64 (nearest, ties to even); non-finite
/// values pass.
///
/// Upstream: `inkling2_attn_ref.zig:30  pub fn rn`.
pub fn rn(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let mut b: u64 = x.to_bits();
    b += (1u64 << 44) - 1 + ((b >> 45) & 1);
    b &= !((1u64 << 45) - 1);
    f64::from_bits(b)
}

/// `rn(x)` as the bits a device buffer holds.
///
/// Upstream: `inkling2_attn_ref.zig:39  pub fn bits`.
pub fn bits(x: f64) -> u16 {
    to_bf16(rn(x) as f32)
}

/// fmin as the device's fminf: a NaN operand drops out and the other is
/// returned (IEEE minNum), so `min_num(NaN, 1)` is 1.
///
/// Upstream: `inkling2_attn_ref.zig:44  pub fn minNum`.
pub fn min_num(x: f64, y: f64) -> f64 {
    if x.is_nan() {
        return y;
    }
    if y.is_nan() {
        return x;
    }
    x.min(y)
}

/// Inkling2L2Clip's factor in float64: `min(thr / (|x| + 1e-6), 1)`, with
/// fminf's NaN rule.
///
/// Upstream: `inkling2_attn_ref.zig:51  pub fn clipFactor`.
pub fn clip_factor(x: &[f64], thr: f64) -> f64 {
    let mut ss: f64 = 0.0;
    for v in x {
        ss += v * v;
    }
    min_num(thr / (ss.sqrt() + 1e-6), 1.0)
}

/// The log-scaling factor of a global layer's q and rel at position `pos` with
/// Small's floor.
///
/// Upstream: `inkling2_attn_ref.zig:58  pub fn tau`.
pub fn tau(pos: usize) -> f64 {
    tau_at(pos, FLOOR_POS)
}

/// The log-scaling factor at `pos` for a model's n_floor:
/// `1 + alpha ln(max((pos + 1) / floor, 1))`.
///
/// Upstream: `inkling2_attn_ref.zig:63  pub fn tauAt`.
pub fn tau_at(pos: usize, floor: f64) -> f64 {
    1.0 + ALPHA * (((pos + 1) as f64) / floor).max(1.0).ln()
}

/// A backend's fp32 chains: adds in a q.k dot and in a 64-key tile of a row's
/// P.V sum, and each add's unit roundoff.
///
/// Upstream: `inkling2_attn_ref.zig:68  pub const Chain`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chain {
    pub dot: f64,
    pub tile: f64,
    pub unit: f64,
    pub fold: Fold,
}

/// How a row's keys are folded: P.V tiles in a block, sub-chunk folds, keys a
/// global chunk; a sliding row's.
///
/// Upstream: `inkling2_attn_ref.zig:74  pub const Fold`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fold {
    pub global_tiles: f64,
    pub global_subs: f64,
    pub global_chunk: usize,
    pub sliding_tiles: f64,
    pub sliding_chunks: f64,
}

impl Default for Fold {
    fn default() -> Fold {
        Fold {
            global_tiles: 16.0,
            global_subs: 16.0,
            global_chunk: 16384,
            sliding_tiles: 4.0,
            sliding_chunks: 5.0,
        }
    }
}

impl Chain {
    /// 8 chained mma (k16) a dot, 4 a tile and its rescale; a tensor-core add
    /// may truncate (2^-23).
    pub const CUDA: Chain = Chain {
        dot: 8.0 * 17.0,
        tile: 4.0 * 17.0 + 1.0,
        unit: 1.0 / 8_388_608.0, // 2^-23
        fold: Fold {
            global_tiles: 16.0,
            global_subs: 16.0,
            global_chunk: 16384,
            sliding_tiles: 4.0,
            sliding_chunks: 5.0,
        },
    };
    /// HIP's scalar IEEE adds: 128 a dot from 0, a tile's 64 keys after its
    /// rescale.
    pub const HIP: Chain = Chain {
        dot: 128.0,
        tile: 64.0 + 1.0,
        unit: U,
        fold: Fold {
            global_tiles: 16.0,
            global_subs: 16.0,
            global_chunk: 16384,
            sliding_tiles: 4.0,
            sliding_chunks: 5.0,
        },
    };
}

/// One attention call's host inputs as the device holds them (bf16 bits) and
/// where its rows sit.
///
/// Upstream: `inkling2_attn_ref.zig:84  pub const Call`.
#[derive(Clone, Copy)]
pub struct Call<'a> {
    /// [rows][heads][D]: prep's clipped q (tau-scaled on a global layer)
    pub q: &'a [u16],
    /// [streams][kv][ring][D]: a stream's key at position p sits in slot p % ring
    pub k: &'a [u16],
    pub v: &'a [u16],
    /// [rows][heads][extent]: the bf16 bias table, rel . rel_logits_proj rounded once
    pub tab: &'a [u16],
    /// [rows][heads]
    pub sink: &'a [u16],
    /// [rows][heads][D]
    pub gate: &'a [u16],
    pub pos: &'a [usize],
    pub stream: &'a [usize],
    pub ring: usize,
    /// 0: a global layer, every key from 0
    pub window: usize,
    /// The layer's bias extent (config's extent(i)): no bias at distances from it on
    pub extent: usize,
    /// Gate 4's rows: every p is 1 and every sum an integer below 2^24
    pub exact: bool,
    /// The call's query heads, then its key heads (GQA groups of heads / kv)
    pub heads: usize,
    pub kv: usize,
    pub chain: Chain,
}

impl<'a> Call<'a> {
    /// A call with upstream's defaults.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        q: &'a [u16],
        k: &'a [u16],
        v: &'a [u16],
        tab: &'a [u16],
        sink: &'a [u16],
        gate: &'a [u16],
        pos: &'a [usize],
        stream: &'a [usize],
        ring: usize,
        window: usize,
    ) -> Call<'a> {
        Call {
            q,
            k,
            v,
            tab,
            sink,
            gate,
            pos,
            stream,
            ring,
            window,
            extent: EXTENT,
            exact: false,
            heads: HEADS,
            kv: KV,
            chain: Chain::CUDA,
        }
    }

    fn group_size(&self) -> usize {
        self.heads / self.kv
    }

    /// The fp32 sums' longest chain at a row: a 64-key tile's adds and its
    /// rescale (`chain.tile`), then the folds.
    ///
    /// Upstream: `inkling2_attn_ref.zig:106  fn depth`.
    fn depth(&self, pos: usize) -> f64 {
        let global = self.window == 0;
        let f = self.chain.fold;
        let tiles: f64 = if global {
            f.global_tiles
        } else {
            f.sliding_tiles
        };
        let chunks: f64 = if global {
            (pos / f.global_chunk + 1) as f64
        } else {
            f.sliding_chunks
        };
        let subs: f64 = if global { f.global_subs } else { 0.0 };
        tiles * self.chain.tile + 2.0 * (subs + chunks) + 8.0
    }

    /// Rescales a key's weight meets (exp2f within 2 ulp, then a product):
    /// in-tile, sub-chunk and chunk folds.
    ///
    /// Upstream: `inkling2_attn_ref.zig:116  fn rescales`.
    fn rescales(&self, pos: usize) -> f64 {
        let global = self.window == 0;
        let f = self.chain.fold;
        (if global {
            f.global_tiles + f.global_subs + (pos / f.global_chunk + 1) as f64
        } else {
            f.sliding_tiles + f.sliding_chunks
        }) + 2.0
    }

    /// The 128 values of one (stream, key head, ring slot).
    ///
    /// Upstream: `inkling2_attn_ref.zig:122  fn keyRow`.
    fn key_row<'w>(&self, which: &'w [u16], st: usize, kvh: usize, slot: usize) -> &'w [u16] {
        &which[((st * self.kv + kvh) * self.ring + slot) * D..][..D]
    }
}

/// A row's keys for the reference: a slot, its multiplicity and its bias;
/// scores and error terms filled later.
///
/// Upstream: `inkling2_attn_ref.zig:128  pub const Keys`.
pub struct Keys {
    pub n: usize,
    pub slot: [usize; MAX_KEYS],
    pub mult: [f64; MAX_KEYS],
    pub bias: [f64; MAX_KEYS],
    pub s: [f64; MAX_KEYS],
    /// `exp(s - M)`, then times mult
    pub w: [f64; MAX_KEYS],
    /// The weight's relative error on the device
    pub e: [f64; MAX_KEYS],
}

impl Default for Keys {
    fn default() -> Keys {
        Keys {
            n: 0,
            slot: [0; MAX_KEYS],
            mult: [0.0; MAX_KEYS],
            bias: [0.0; MAX_KEYS],
            s: [0.0; MAX_KEYS],
            w: [0.0; MAX_KEYS],
            e: [0.0; MAX_KEYS],
        }
    }
}

impl Keys {
    /// Keys lo..pos: past the bias extent a slot's keys share one score
    /// (global rings wrap), so they group by slot.
    ///
    /// Upstream: `inkling2_attn_ref.zig:138  fn gather`.
    fn gather(&mut self, call: &Call<'_>, r: usize, h: usize) {
        let pos = call.pos[r];
        let ext = call.extent;
        assert!(ext <= EXTENT); // max_keys holds a ring's slots and at most 1,024 biased distances
        let lo = if call.window > 0 {
            (pos + 1).saturating_sub(call.window)
        } else {
            0
        };
        self.n = 0;
        let mut near = lo;
        if call.window == 0 && pos >= ext {
            let last = pos - ext; // keys 0..last see no bias
            for slot in 0..call.ring.min(last + 1) {
                self.add(slot, ((last - slot) / call.ring + 1) as f64, 0.0);
            }
            near = last + 1;
        }
        let tab = &call.tab[(r * call.heads + h) * ext..][..ext];
        for p in near..pos + 1 {
            self.add(
                p % call.ring,
                1.0,
                if pos - p < ext { bf(tab[pos - p]) } else { 0.0 },
            );
        }
    }

    /// One key group.
    ///
    /// Upstream: `inkling2_attn_ref.zig:154  fn add`.
    fn add(&mut self, slot: usize, m: f64, b: f64) {
        self.slot[self.n] = slot;
        self.mult[self.n] = m;
        self.bias[self.n] = b;
        self.n += 1;
    }
}

/// Zig's `@max` with NaN propagating.
fn max_nan(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        f64::NAN
    } else {
        x.max(y)
    }
}

fn sigmoid(g: f64) -> f64 {
    1.0 / (1.0 + (-g).exp())
}

/// Row r, head h: `y = sum p v / (sum p + exp(sink - M))`,
/// `out = y sigmoid(gate)`, `p = exp(s - M)`; tol bounds it.
///
/// Upstream: `inkling2_attn_ref.zig:171  pub fn row`.
pub fn row(call: &Call<'_>, r: usize, h: usize, ks: &mut Keys, want: &mut [f64], tol: &mut [f64]) {
    ks.gather(call, r, h);
    let st = call.stream[r];
    let kvh = h / call.group_size();
    let pos = call.pos[r];
    let qr = &call.q[(r * call.heads + h) * D..][..D];
    let z = bf(call.sink[r * call.heads + h]);
    let mut most = z;
    for i in 0..ks.n {
        let kr = call.key_row(call.k, st, kvh, ks.slot[i]);
        let mut dot: f64 = 0.0;
        let mut abs: f64 = 0.0;
        for (qv, kv_) in qr.iter().zip(kr) {
            dot += bf(*qv) * bf(*kv_); // bf16 x bf16: exact in fp32, so the mma's 128 products are exact
            abs += (bf(*qv) * bf(*kv_)).abs();
        }
        ks.s[i] = dot * SCALE + ks.bias[i]; // fp32 on the device: the dot's chain, then scale, bias, log2e
        ks.e[i] = abs * SCALE * call.chain.dot * call.chain.unit
            + ((dot * SCALE).abs() + ks.bias[i].abs()) * 6.0 * U;
        most = max_nan(most, ks.s[i]);
    }
    let chain = call.depth(pos) * call.chain.unit + call.rescales(pos) * 2f64.powi(-22);
    let mut l: f64 = (z - most).exp(); // the sink: one extra logit with no value
    for i in 0..ks.n {
        ks.w[i] = (ks.s[i] - most).exp() * ks.mult[i];
        l += ks.w[i];
        ks.e[i] += (most - ks.s[i]) * U + 2f64.powi(-22) + U_BF + chain;
    }
    let p0 = (z - most).exp();
    let e0 = (z.abs() * 3.0 + (most - z)) * U + 2f64.powi(-22) + chain;
    let gate = &call.gate[(r * call.heads + h) * D..][..D];
    for d in 0..D {
        let mut num: f64 = 0.0;
        for i in 0..ks.n {
            num += ks.w[i] * bf(call.key_row(call.v, st, kvh, ks.slot[i])[d]);
        }
        let y = num / l;
        let sg = sigmoid(bf(gate[d])); // fp32 on the device: expf, add, divide, then the product
        want[d] = y * sg;
        if call.exact {
            // q = 0, no bias, no sink: p = exp2(0) = 1 exactly, so only the division, gate and output round
            tol[d] = want[d].abs() * (U_BF + 12.0 * U) + 2f64.powi(-132);
            continue;
        }
        let mut spread: f64 = p0 * y.abs() * e0;
        for i in 0..ks.n {
            let vd = bf(call.key_row(call.v, st, kvh, ks.slot[i])[d]);
            // a weight's error moves y by p (v - y)
            spread += (ks.w[i] * ks.e[i] + ks.mult[i] * 2f64.powi(-133)) * (vd.abs() + y.abs());
        }
        tol[d] = sg * spread / l + want[d].abs() * (U_BF + 12.0 * U) + 2f64.powi(-132); // then the output rounds to bf16
    }
}

/// Row r, head h with every sum in `acc` and `order` over the keys one by one
/// (gate 4), output rounded to bf16.
///
/// Upstream: `inkling2_attn_ref.zig:221  pub fn simulate`.
#[allow(clippy::too_many_arguments)]
pub fn simulate(
    call: &Call<'_>,
    r: usize,
    h: usize,
    acc: Accum,
    order: Order,
    p: &mut [f64],
    col: &mut [f64],
    out: &mut [f64],
) {
    let st = call.stream[r];
    let kvh = h / call.group_size();
    let pos = call.pos[r];
    let lo = if call.window > 0 {
        (pos + 1).saturating_sub(call.window)
    } else {
        0
    };
    let n = pos + 1 - lo;
    let qr = &call.q[(r * call.heads + h) * D..][..D];
    let tab = &call.tab[(r * call.heads + h) * call.extent..][..call.extent];
    let z = bf(call.sink[r * call.heads + h]);
    let mut most = z;
    for (i, kp) in (lo..pos + 1).enumerate() {
        let mut dot: f64 = 0.0;
        for (qv, kv_) in qr.iter().zip(call.key_row(call.k, st, kvh, kp % call.ring)) {
            dot += bf(*qv) * bf(*kv_);
        }
        p[i] = dot * SCALE
            + if pos - kp < call.extent {
                bf(tab[pos - kp])
            } else {
                0.0
            };
        most = max_nan(most, p[i]);
    }
    for x in &mut p[..n] {
        *x = (*x - most).exp();
    }
    let l = rows::sum_in(acc, order, &p[..n]) + (z - most).exp();
    let gate = &call.gate[(r * call.heads + h) * D..][..D];
    for (d, o) in out.iter_mut().enumerate() {
        for i in 0..n {
            col[i] = p[i] * bf(call.key_row(call.v, st, kvh, (lo + i) % call.ring)[d]);
        }
        let y = rows::sum_in(acc, order, &col[..n]) / l * sigmoid(bf(gate[d]));
        *o = f64::from(from_bf16(to_bf16(y as f32)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `inkling2_attn_ref.zig:247  test "rn rounds once to nearest
    /// even and keeps bf16 values"`.
    #[test]
    fn rn_rounds_once_to_nearest_even_and_keeps_bf16_values() {
        assert_eq!(rn(1.00390625), 1.0); // halfway: to even
        assert_eq!(rn(1.005859375), 1.0078125); // halfway: to even, up
        assert_eq!(rn(-3.0), -3.0);
        assert_eq!(bits(1.001), 0x3f80);
        assert!(min_num(f64::NAN, f64::NAN).is_nan());
        assert_eq!(min_num(f64::NAN, 1.0), 1.0);
        assert_eq!(tau(8190), 1.0);
    }

    /// Upstream: `inkling2_attn_ref.zig:257  test "a call carries its rank's
    /// heads, key heads and chains; tau takes the model's floor"`.
    #[test]
    fn a_call_carries_its_ranks_heads_key_heads_and_chains() {
        assert_eq!(tau_at(127_999, 128_000.0), 1.0);
        assert!((tau_at(255_999, 128_000.0) - (1.0 + 0.1 * 2f64.ln())).abs() <= 1e-15);
        assert_eq!(tau(300_000), tau_at(300_000, FLOOR_POS));
        let call = Call::new(&[], &[], &[], &[], &[], &[], &[], &[], 4096, 0);
        assert_eq!(call.heads, HEADS);
        assert_eq!(call.kv, KV);
        assert_eq!(call.chain, Chain::CUDA);
        const {
            assert!(Chain::HIP.unit < Chain::CUDA.unit && Chain::HIP.tile < Chain::CUDA.tile);
        }
        assert_eq!(Chain::CUDA.fold, Chain::HIP.fold);
    }

    /// A pinned small value: deterministic bf16 bits.
    fn pinned(i: usize, m: usize) -> u16 {
        let x = ((i * 37 + m) % 29) as i64 - 14;
        to_bf16(x as f32 * 0.0625)
    }

    /// Upstream: `inkling2_attn_ref.zig:274  test "CUDA's defaults keep the
    /// bits the reference had in zig/tests/cuda (#4125)"`.
    #[test]
    fn cudas_defaults_keep_the_bits_the_reference_had() {
        let mut q = vec![0u16; HEADS * D];
        let mut k = vec![0u16; KV * 128 * D];
        let mut v = vec![0u16; KV * 128 * D];
        let mut tab = vec![0u16; HEADS * EXTENT];
        let mut sink = vec![0u16; HEADS];
        let mut gate = vec![0u16; HEADS * D];
        for (x, m) in [
            (q.as_mut_slice(), 1usize),
            (k.as_mut_slice(), 2),
            (v.as_mut_slice(), 3),
            (tab.as_mut_slice(), 4),
            (gate.as_mut_slice(), 5),
            (sink.as_mut_slice(), 6),
        ] {
            for (i, e) in x.iter_mut().enumerate() {
                *e = pinned(i, m);
            }
        }
        let pos = [100usize];
        let st = [0usize];
        let want: [[u64; 4]; 2] = [
            [
                0xbfc6dd62d3109c22,
                0xbfbd967537eb01a7,
                0x3f64049c6441daa5,
                0x3f584dec199b1a8c,
            ],
            [
                0xbfc2ef9685604c58,
                0xbfbd36245440324a,
                0x3f617d0618cb7670,
                0x3f579dc3fed2449e,
            ],
        ];
        for (window, bits_) in [0usize, 32].into_iter().zip(want) {
            let call = Call::new(&q, &k, &v, &tab, &sink, &gate, &pos, &st, 128, window);
            let mut ks = Keys::default();
            let mut w = [0f64; D];
            let mut t = [0f64; D];
            row(&call, 0, 13, &mut ks, &mut w, &mut t);
            // Every value is within one ulp of the pinned bits: the weights and
            // tolerances both ride on `exp`, and Rust's and Zig's exp differ in
            // the last bit on some inputs (the pinned file is Zig's).
            let got = [
                w[0].to_bits(),
                w[77].to_bits(),
                t[0].to_bits(),
                t[77].to_bits(),
            ];
            for (got, want) in got.into_iter().zip(bits_) {
                assert!(got.abs_diff(want) <= 1, "{got:#x} vs {want:#x}");
            }
        }
    }
}

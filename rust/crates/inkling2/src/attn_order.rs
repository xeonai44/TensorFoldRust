//! Inkling 2's attention in the order of #4125's kernels, in fp32 on the
//! host (docs/inkling2-attention-reference.md).
//!
//! Port of `zig/src/families/inkling2/attn_order.zig` (169 lines) and its
//! hand-computed walk `attn_order_hand_test.zig` (301 lines).

use crate::attn::{self, AttnError, Inputs, Shape};
use crate::bf16_round;

/// Keys a tile, a global sub-chunk, a sliding chunk and a global chunk hold
/// (attention.cu kKeys, kSub; kernels.zig).
pub const TILE: usize = 64;
pub const SUB: usize = 1024;
pub const SLIDING_CHUNK: usize = 256;
pub const GLOBAL_CHUNK: usize = 16384;
/// (row, head) pairs a decode block holds (kernels.zig tile_pairs): its rows
/// decide which keys a row's block loads.
pub const BLOCK_PAIRS: usize = 64;

const LOG2E: f32 = std::f32::consts::LOG2_E;
const INF: f32 = f32::INFINITY;

/// `round_out` false leaves the gated output unrounded (fp32), for the bound.
///
/// Upstream: `attn_order.zig:14  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub round_out: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { round_out: true }
    }
}

fn rn(x: f32) -> f32 {
    bf16_round::round32(x)
}

/// The kernels' scale constant: fp32 1 / sqrt(hd) (kernels.zig:180).
///
/// Upstream: `attn_order.zig:18  pub fn scale`.
pub fn scale(hd: usize) -> f32 {
    1.0 / (hd as f32).sqrt()
}

/// A running (max, sum, weighted values) in log2 units.
#[derive(Clone, Copy)]
struct Acc {
    m: f32,
    l: f32,
    o: [f32; attn::MOST_HD],
}

impl Default for Acc {
    fn default() -> Self {
        Acc {
            m: -INF,
            l: 0.0,
            o: [0.0; attn::MOST_HD],
        }
    }
}

impl Acc {
    /// A part (m, l, o) folded in: both sides scaled by exp2 of their max
    /// less the joint max, each operation rounded.
    fn fold(&mut self, hd: usize, m: f32, l: f32, o: &[f32]) {
        let mn = self.m.max(m);
        let x = (self.m - mn).exp2();
        let y = (m - mn).exp2();
        self.l = self.l * x + l * y;
        for (d, w) in self.o[..hd].iter_mut().zip(o) {
            *d = *d * x + w * y;
        }
        self.m = mn;
    }
}

/// One (row, head) pair: its inputs, its key head, its position and the keys
/// its block loads.
struct Pair<'a> {
    s: Shape,
    input: &'a Inputs<'a>,
    q: &'a [f32],
    rel: &'a [f32],
    kh: usize,
    t: usize,
    lo: usize,
    tile_lo: usize,
    tile_hi: usize,
}

impl<'a> Pair<'a> {
    /// The bias table's entry: the sum over the taps in order, rounded once
    /// to bf16.
    fn table(&self, dist: usize) -> f32 {
        let mut acc: f32 = 0.0;
        for (j, a) in self.rel.iter().enumerate() {
            acc += a * self.input.proj[j * self.s.rext + dist];
        }
        rn(acc)
    }

    /// The key's score in log2 units: `(dot * scale + bias) * log2e`, the dot
    /// a chain of k16 mma (here: in order).
    fn logit(&self, key: usize) -> f32 {
        let k = &self.input.k[(key * self.s.kv_heads + self.kh) * self.s.hd..][..self.s.hd];
        let mut dot: f32 = 0.0;
        for (a, b) in self.q.iter().zip(k) {
            dot += a * b;
        }
        let dist = self.t - key;
        let bias: f32 = if dist < self.s.rext {
            self.table(dist)
        } else {
            0.0
        };
        (dot * scale(self.s.hd) + bias) * LOG2E
    }

    /// Keys s_lo..s_hi as the kernel's block runs them: tiles of 64 from the
    /// block's first loaded key, a rescale each.
    fn step(&self, s_lo: usize, s_hi: usize, a: &mut Acc) {
        let hd = self.s.hd;
        *a = Acc::default();
        let mut lane: [f32; 4] = [0.0; 4];
        let k_lo = s_lo.max(self.tile_lo);
        let k_hi = s_hi.min(self.tile_hi);
        let mut kt = k_lo / TILE * TILE;
        while kt <= k_hi {
            let mut sc = [-INF; TILE];
            let mut mx: f32 = -INF;
            for (i, x) in sc.iter_mut().enumerate() {
                let key = kt + i;
                let live = key >= self.lo && key <= self.t && key >= s_lo && key <= s_hi;
                *x = if live { self.logit(key) } else { -INF };
                mx = mx.max(*x);
            }
            let mn = a.m.max(mx);
            let mu: f32 = if mn == -INF { 0.0 } else { mn };
            let alpha = (a.m - mu).exp2();
            a.m = mn;
            for x in &mut lane {
                *x *= alpha;
            }
            let mut p = [0.0f32; TILE];
            for (x, v) in p.iter_mut().zip(sc.iter()) {
                *x = rn((*v - mu).exp2());
            }
            for t4 in 0..4 {
                for j in 0..TILE / 8 {
                    for b in 0..2 {
                        lane[t4] += p[8 * j + 2 * t4 + b];
                    }
                }
            }
            for d in 0..hd {
                let mut acc = a.o[d] * alpha;
                for (i, w) in p.iter().enumerate() {
                    let key = kt + i;
                    if key < k_lo || key > k_hi {
                        continue;
                    }
                    acc += w * self.input.v[(key * self.s.kv_heads + self.kh) * hd + d];
                }
                a.o[d] = acc;
            }
            kt += TILE;
        }
        a.l = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    }
}

/// Row `row`, head `h` of a call into `out[0..hd]`; its block is the 64 pairs
/// (row, head) of its key head it sits in.
fn pair(s: Shape, input: &Inputs<'_>, row: usize, h: usize, out: &mut [f32], opt: Options) {
    let hd = s.hd;
    let g = s.heads / s.kv_heads;
    let t = s.pos0 + row;
    let hrow = row * s.heads + h;
    let m = row * g + h % g;
    let m0 = m / BLOCK_PAIRS * BLOCK_PAIRS;
    let c = Pair {
        s,
        input,
        q: &input.q[hrow * hd..][..hd],
        rel: &input.rel[hrow * s.drel..][..s.drel],
        kh: h / g,
        t,
        lo: attn::first(s, t),
        tile_lo: if s.window > 0 {
            (s.pos0 + m0 / g + 1).saturating_sub(s.window)
        } else {
            0
        },
        tile_hi: s.pos0 + (m0 + BLOCK_PAIRS - 1).min(s.rows * g - 1) / g,
    };
    let chunk: usize = if s.window > 0 { SLIDING_CHUNK } else { GLOBAL_CHUNK };
    let mut run = Acc::default();
    let mut ch = c.lo / chunk;
    while ch <= t / chunk {
        let mut part = Acc::default();
        if s.window > 0 {
            c.step(ch * chunk, ch * chunk + chunk - 1, &mut part);
        } else {
            let mut s_lo = ch * chunk;
            while s_lo < (ch + 1) * chunk && s_lo <= t {
                let mut one = Acc::default();
                c.step(s_lo, s_lo + SUB - 1, &mut one);
                part.fold(hd, one.m, one.l, &one.o[..hd]);
                s_lo += SUB;
            }
        }
        run.fold(hd, part.m, part.l, &part.o[..hd]);
        ch += 1;
    }
    let sk = input.sink[hrow] * LOG2E;
    let mf = run.m.max(sk);
    let a = (run.m - mf).exp2();
    let den = run.l * a + (sk - mf).exp2();
    for (o, d) in out.iter_mut().zip(0..) {
        let y = run.o[d] * a / den;
        let r = y * (1.0 / (1.0 + (-input.gate[hrow * hd + d]).exp()));
        *o = if opt.round_out { rn(r) } else { r };
    }
}

/// The attention of `s` in the kernels' order into `out` `[rows, heads, hd]`:
/// bf16 values in fp32 unless `!round_out`.
///
/// Upstream: `attn_order.zig:165  pub fn attendOrder`.
///
/// # Errors
/// [`AttnError::AttnShape`] for a bad shape or arrays.
pub fn attend_order(
    s: Shape,
    input: &Inputs<'_>,
    out: &mut [f32],
    opt: Options,
) -> Result<(), AttnError> {
    attn::shaped_within(s, input, out.len(), usize::MAX)?;
    for row in 0..s.rows {
        for h in 0..s.heads {
            let at = (row * s.heads + h) * s.hd;
            pair(s, input, row, h, &mut out[at..][..s.hd], opt);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: f32 = -100.0;

    /// hd 1, one head: the keys' scores are `k` (q is 1), no bias, a sink of
    /// -100 and a gate of 100 unless given.
    #[derive(Clone, Copy)]
    struct Mini<'a> {
        k: &'a [f32],
        v: &'a [f32],
        window: usize,
        sink: f32,
        gate: f32,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        hd: usize,
        q: &'a [f32],
        rel: f32,
        rels: &'a [f32],
        proj: &'a [f32],
        rext: usize,
    }

    impl<'a> Default for Mini<'a> {
        fn default() -> Self {
            Mini {
                k: &[],
                v: &[],
                window: 0,
                sink: NONE,
                gate: 100.0,
                rows: 1,
                heads: 1,
                kv_heads: 1,
                hd: 1,
                q: &[1.0],
                rel: 0.0,
                rels: &[],
                proj: &[0.0],
                rext: 1,
            }
        }
    }

    impl<'a> Mini<'a> {
        fn run(&self, out: &mut [f32], round_out: bool) -> Result<(), AttnError> {
            let pos = self.k.len() / self.kv_heads / self.hd;
            let s = Shape {
                rows: self.rows,
                pos0: pos - self.rows,
                heads: self.heads,
                kv_heads: self.kv_heads,
                hd: self.hd,
                drel: self.rels.len().max(1),
                rext: self.rext,
                window: self.window,
            };
            let mut qs = [0f32; 64];
            let mut sinks = [0f32; 8];
            let mut gates = [0f32; 64];
            let mut rels = [0f32; 64];
            for i in 0..self.rows * self.heads {
                for d in 0..self.hd {
                    qs[i * self.hd + d] = self.q[d % self.q.len()];
                    gates[i * self.hd + d] = self.gate;
                }
                sinks[i] = self.sink;
                if self.rels.is_empty() {
                    rels[i] = self.rel;
                } else {
                    for (j, r) in self.rels.iter().enumerate() {
                        rels[i * self.rels.len() + j] = *r;
                    }
                }
            }
            let n = self.rows * self.heads;
            let input = Inputs {
                q: &qs[..n * self.hd],
                k: self.k,
                v: self.v,
                rel: &rels[..n * self.rels.len().max(1)],
                proj: self.proj,
                sink: &sinks[..n],
                gate: &gates[..n * self.hd],
            };
            attend_order(s, &input, out, Options { round_out })
        }
    }

    fn near(want: f64, got: f32) {
        let got = f64::from(got);
        assert!(
            (want - got).abs() <= 1e-5 * want.abs().max(got.abs()),
            "want {want}, got {got}"
        );
    }

    /// Upstream's hand walk (`attn_order_hand_test.zig:57`).
    #[test]
    fn table_bf16_once_a_tie_to_even() {
        let mut y = [0f32; 1];
        Mini {
            k: &[0.0, 0.0],
            v: &[1.0, 2.0],
            q: &[0.0],
            rel: 1.5,
            proj: &[1.0078125, 0.0],
            rext: 2,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(1.8198558847077662, y[0]);
    }

    #[test]
    fn p_bf16_once_in_the_products_and_the_denominator() {
        let mut y = [0f32; 1];
        Mini {
            k: &[0.0, -0.5],
            v: &[1.0, -1.0],
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(0.24574209245742093, y[0]);
    }

    #[test]
    fn output_bf16_once_after_the_gate() {
        let mut y = [0f32; 1];
        Mini {
            k: &[0.0, -0.5],
            v: &[1.0, -1.0],
            ..Default::default()
        }
        .run(&mut y, true)
        .unwrap();
        assert_eq!(0x3e7c, bf16_round::bits(y[0]));
        assert_eq!(0, y[0].to_bits() & 0xffff);
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn score_the_dot_and_the_scale_stay_fp32() {
        let mut y = [0f32; 2];
        Mini {
            k: &[-2.0, -0.008056640625, 0.0, 0.0],
            v: &[1.0, 1.0, 2.0, 2.0],
            hd: 2,
            q: &[1.0, 1.0],
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(1.8050314465408805, y[0]);
    }

    #[test]
    fn sink_at_the_merge_unrounded() {
        let mut y = [0f32; 1];
        Mini {
            k: &[0.0],
            v: &[1.0],
            sink: -0.5,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(0.6224593312018546, y[0]);
    }

    #[test]
    fn gate_its_sigmoid() {
        let mut y = [0f32; 1];
        Mini {
            k: &[0.0],
            v: &[1.0],
            sink: -0.5,
            gate: 0.0,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(0.3112296656009273, y[0]);
    }

    #[test]
    fn gate_past_minus_88_7_the_kernels_sigmoid_is_zero() {
        let mut y = [0f32; 1];
        Mini {
            k: &[0.0],
            v: &[1.0],
            gate: -89.0,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        assert_eq!(0.0f32, y[0]);
        let mut want = [0f64; 1];
        let s = Shape {
            rows: 1,
            pos0: 0,
            heads: 1,
            kv_heads: 1,
            hd: 1,
            drel: 1,
            rext: 1,
            window: 0,
        };
        let input = Inputs {
            q: &[1.0],
            k: &[0.0],
            v: &[1.0],
            rel: &[0.0],
            proj: &[0.0],
            sink: &[NONE],
            gate: &[-89.0],
        };
        attn::attend_f64(s, &input, &mut want).unwrap();
        assert!((want[0] - 2.2273635617957434e-39).abs() <= 1e-9 * 2.2273635617957434e-39);
    }

    #[test]
    fn window_exactly_window_keys() {
        let mut y = [0f32; 1];
        Mini {
            k: &[0.0, 0.0, 0.0, 0.0],
            v: &[10.0, 20.0, 30.0, 40.0],
            window: 2,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(35.0, y[0]);
        Mini {
            k: &[0.0, 0.0, 0.0, 0.0],
            v: &[10.0, 20.0, 30.0, 40.0],
            window: 3,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(30.0, y[0]);
    }

    #[test]
    fn bias_distances_under_rext_only() {
        let mut y = [0f32; 1];
        Mini {
            k: &[0.0, 0.0],
            v: &[1.0, 2.0],
            q: &[0.0],
            rel: 1.0,
            proj: &[3.0],
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(1.9525581395348837, y[0]);
    }

    #[test]
    fn group_the_groups_key_head() {
        let mut y = [0f32; 4];
        Mini {
            k: &[0.0, 0.0],
            v: &[1.0, 2.0],
            heads: 4,
            kv_heads: 2,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        assert_eq!(&[1.0, 1.0, 2.0, 2.0], &y);
    }

    fn keys(n: usize, at: &[(usize, f32, f32)]) -> (Vec<f32>, Vec<f32>) {
        let mut k = vec![-1000.0; n];
        let mut v = vec![0.0; n];
        for (i, kv, vv) in at {
            k[*i] = *kv;
            v[*i] = *vv;
        }
        (k, v)
    }

    fn seam(window: usize, n: usize, at: &[(usize, f32, f32)]) -> f32 {
        let (k, v) = keys(n, at);
        let mut y = [0f32; 1];
        Mini {
            k: &k,
            v: &v,
            window,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        y[0]
    }

    #[test]
    fn tile_seam_p_rounds_against_its_tiles_maximum_then_rescales() {
        let y = seam(0, 65, &[(0, 0.0, 1.0), (1, -0.5, -1.0), (64, 0.5, 2.0)]);
        near(1.134529258560611, y);
    }

    #[test]
    fn tile_a_weak_key_rounds_against_a_strong_one_after_it() {
        let y = seam(0, 41, &[(0, -0.5, 1.0), (40, 0.0, -1.0)]);
        near(-0.24574209245742093, y);
    }

    #[test]
    fn sub_chunk_seam_starts_from_its_own_maximum() {
        let y = seam(0, 1025, &[(1023, 0.0, 1.0), (1024, -0.5, -1.0)]);
        near(0.24491866240370913, y);
    }

    #[test]
    fn chunk_seam_at_256_sliding_starts_afresh_global_does_not() {
        let at = [(255usize, 0.0f32, 1.0f32), (256, -0.5, -1.0)];
        near(0.24491866240370913, seam(1024, 257, &at));
        near(0.24574209245742093, seam(0, 257, &at));
    }

    const BIG: f32 = 16_777_216.0;

    #[test]
    fn tiles_one_chain_ones_between_2_24_and_minus_2_24_are_absorbed() {
        let y = seam(
            0,
            193,
            &[(0, 0.0, BIG), (64, 0.0, 1.0), (128, 0.0, 1.0), (192, 0.0, -BIG)],
        );
        assert_eq!(0.0f32, y.abs());
    }

    #[test]
    fn sub_chunk_summed_alone_then_folded() {
        let y = seam(
            0,
            2049,
            &[(0, 0.0, BIG), (1024, 0.0, 1.0), (1600, 0.0, 1.0), (2048, 0.0, -BIG)],
        );
        near(0.5, y);
    }

    #[test]
    fn sliding_chunk_summed_alone_then_merged() {
        let y = seam(
            1024,
            513,
            &[(0, 0.0, BIG), (256, 0.0, 1.0), (448, 0.0, 1.0), (512, 0.0, -BIG)],
        );
        near(0.5, y);
    }

    #[test]
    fn global_chunk_its_sub_chunks_fold_first() {
        let y = seam(
            0,
            32769,
            &[
                (0, 0.0, BIG),
                (16384, 0.0, 1.0),
                (32000, 0.0, 1.0),
                (32768, 0.0, -BIG),
            ],
        );
        near(0.5, y);
    }

    #[test]
    fn nan_a_non_finite_v_at_a_masked_key_a_block_loads() {
        let mut y = [0f32; 2];
        Mini {
            k: &[0.0, 0.0, 0.0],
            v: &[1.0, 2.0, f32::INFINITY],
            rows: 2,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        assert!(y[0].is_nan());
        assert!(y[1].is_infinite());
    }

    #[test]
    fn nan_a_masked_key_no_block_loads_is_harmless() {
        let mut y = [0f32; 1];
        Mini {
            k: &[0.0, 0.0, 0.0, 0.0, 0.0],
            v: &[1.0, f32::INFINITY, 1.0, 1.0, 1.0],
            window: 2,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(1.0, y[0]);
    }

    #[test]
    fn nan_a_masked_keys_k_is_replaced_by_minus_inf() {
        let mut y = [0f32; 2];
        Mini {
            k: &[0.0, 0.0, f32::NAN],
            v: &[1.0, 2.0, 3.0],
            rows: 2,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        assert!(y[0].is_finite());
        assert!(y[1].is_nan());
        Mini {
            k: &[0.0, 0.0, f32::INFINITY],
            v: &[1.0, 2.0, 3.0],
            rows: 2,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        assert!(y[0].is_finite());
    }

    #[test]
    fn nan_below_the_window_a_key_another_rows_block_loads() {
        let mut y = [0f32; 2];
        Mini {
            k: &[0.0, 0.0, 0.0, 0.0, 0.0],
            v: &[1.0, 1.0, f32::INFINITY, 1.0, 1.0],
            rows: 2,
            window: 2,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        assert!(y[0].is_infinite());
        assert!(y[1].is_nan());
    }

    #[test]
    fn nan_live_keys_and_the_sink() {
        let mut y = [0f32; 1];
        Mini {
            k: &[0.0, 0.0],
            v: &[f32::INFINITY, 2.0],
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        assert!(y[0].is_infinite());
        Mini {
            k: &[f32::NAN, 0.0],
            v: &[1.0, 2.0],
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        assert!(y[0].is_nan());
        Mini {
            k: &[0.0, 0.0],
            v: &[1.0, 2.0],
            sink: f32::NAN,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        assert!(y[0].is_nan());
        Mini {
            k: &[0.0, 0.0],
            v: &[1.0, 2.0],
            sink: f32::INFINITY,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        assert!(y[0].is_nan());
        Mini {
            k: &[0.0, 0.0],
            v: &[1.0, 2.0],
            sink: f32::NEG_INFINITY,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(1.5, y[0]);
    }

    #[test]
    fn nan_the_gate() {
        let mut y = [0f32; 1];
        Mini {
            k: &[0.0],
            v: &[1.0],
            gate: f32::INFINITY,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(1.0, y[0]);
        Mini {
            k: &[0.0],
            v: &[1.0],
            gate: f32::NEG_INFINITY,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        assert_eq!(0.0f32, y[0]);
        Mini {
            k: &[0.0],
            v: &[1.0],
            gate: f32::NAN,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        assert!(y[0].is_nan());
    }

    #[test]
    fn sub_chunks_fold_in_order() {
        let y = seam(
            0,
            3073,
            &[(0, 0.0, BIG), (1024, 0.0, 1.0), (2048, 0.0, 1.0), (3072, 0.0, -BIG)],
        );
        assert_eq!(0.0f32, y.abs());
    }

    #[test]
    fn sliding_chunks_merge_in_order() {
        let y = seam(
            1024,
            769,
            &[(0, 0.0, BIG), (256, 0.0, 1.0), (512, 0.0, 1.0), (768, 0.0, -BIG)],
        );
        assert_eq!(0.0f32, y.abs());
    }

    #[test]
    fn global_chunks_merge_in_order() {
        let y = seam(
            0,
            49153,
            &[
                (0, 0.0, BIG),
                (16384, 0.0, 1.0),
                (32768, 0.0, 1.0),
                (49152, 0.0, -BIG),
            ],
        );
        assert_eq!(0.0f32, y.abs());
    }

    #[test]
    fn table_taps_in_order() {
        let mut y = [0f32; 1];
        Mini {
            k: &[0.0, 0.0],
            v: &[1.0, 2.0],
            q: &[0.0],
            rels: &[BIG, 1.0, -BIG],
            proj: &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            rext: 2,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(1.5, y[0]);
    }

    #[test]
    fn score_one_chain_across_k16_blocks() {
        let mut k = [0f32; 66];
        k[0] = BIG;
        k[16] = 1.0;
        k[32] = -BIG;
        let mut v = [1f32; 66];
        for x in &mut v[33..] {
            *x = 2.0;
        }
        let mut y = [0f32; 33];
        Mini {
            k: &k,
            v: &v,
            hd: 33,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(1.5, y[0]);
    }

    #[test]
    fn shapes_over_8192_keys_is_accepted_a_refusal_stays_a_refusal() {
        let (k, v) = keys(20_000, &[(0, 0.0, 1.0), (19_999, 0.0, 3.0)]);
        let mut y = [0f32; 1];
        Mini {
            k: &k,
            v: &v,
            ..Default::default()
        }
        .run(&mut y, false)
        .unwrap();
        near(2.0, y[0]);
        let mut z = [0f32; 3];
        assert_eq!(
            Mini {
                k: &[0.0, 0.0],
                v: &[1.0, 2.0],
                heads: 3,
                kv_heads: 2,
                ..Default::default()
            }
            .run(&mut z, false),
            Err(AttnError::AttnShape)
        );
    }
}

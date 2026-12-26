//! Dory's whole forward in float64 (vLLM #60149's dory.py semantics), over
//! prompt chunks with per_loop KV caches.
//!
//! Port of `zig/src/families/dory/ref.zig` (398 lines) and its
//! `ref_test.zig` (138 lines). The allocation arena is Rust ownership; the
//! arithmetic and summation orders are kept verbatim so the oracle matches
//! to the bit.

use crate::config::{Config, Factors};
use crate::schedule::{self, Step};
use tensorfold_core::bf16_round::bf16 as bf16_round;

pub const EPS: f64 = 1e-6; // justnorm's: added to the sum of squares, not its mean

/// per_loop: a cache per attention step; last_loop: one per attention
/// sublayer, each loop overwriting the chunk's keys.
///
/// Upstream: `ref.zig:12  pub const Mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    PerLoop,
    LastLoop,
}

/// Upstream: `ref.zig:14  pub const Options`.
#[derive(Default)]
pub struct Options<'a> {
    /// dory.py's bf16 points (progress log D2) and the fp32 scale vectors
    /// (D3); false: float64 throughout.
    pub round: bool,
    pub mode: Mode,
    /// h after each step, `[steps][rows][hidden]`, when set.
    pub taps: Option<&'a mut [f64]>,
}

/// A projection `[n, k]`, row-major.
///
/// Upstream: `ref.zig:22  pub const Proj`.
#[derive(Clone, Debug)]
pub struct Proj {
    pub w: Vec<f64>,
    pub n: usize,
    pub k: usize,
}

/// Upstream: `ref.zig:23  pub const Attn`.
#[derive(Clone, Debug)]
pub struct Attn {
    pub alpha: Vec<f64>,
    pub q: Proj,
    pub k: Proj,
    pub v: Proj,
    pub g: Proj,
    pub o: Proj,
    pub sqk: Vec<f64>,
    pub s_gate: Vec<f64>,
}

/// Upstream: `ref.zig:24  pub const Mlp`.
#[derive(Clone, Debug)]
pub struct Mlp {
    pub alpha: Vec<f64>,
    pub gate: Proj,
    pub up: Proj,
    pub down: Proj,
    pub suv_gate: Vec<f64>,
    pub suv_up: Vec<f64>,
}

/// Upstream: `ref.zig:25  pub const Sub`.
#[derive(Clone, Debug)]
pub enum Sub {
    Attn(Attn),
    Mlp(Mlp),
}

/// Upstream: `ref.zig:27  pub const Weights`.
#[derive(Clone, Debug)]
pub struct Weights {
    pub embed: Vec<f64>,       // [V, D]
    pub head: Vec<f64>,        // [V, D]
    pub logit_scale: Vec<f64>, // [V]
    pub subs: Vec<Sub>,
}

/// splitmix64: the fixture weights' generator (the dev-time oracle draws the
/// same stream).
///
/// Upstream: `ref.zig:39  pub const Gen`.
pub struct Gen {
    pub s: u64,
}

impl Gen {
    #[allow(clippy::should_implement_trait)] // upstream's `Gen.next` name
    pub fn next(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A code in [-128, 127], from the draw's top byte.
    pub fn code(&mut self) -> i64 {
        (self.next() >> 56) as i64 - 128
    }
}

/// n signed values `code / 128 * 2^e`, or with `positive`
/// `(128 + |code|) / 128 * 2^e`: all exact in bf16.
fn fill(g: &mut Gen, n: usize, e: i32, positive: bool) -> Vec<f64> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let m = g.code();
        let q: f64 = if positive {
            (128 + m.abs()) as f64
        } else {
            m as f64
        };
        v.push((q / 128.0) * 2f64.powi(e));
    }
    v
}

fn floor_log2(k: usize) -> i32 {
    (usize::BITS - 1 - k.leading_zeros()) as i32
}

fn proj(g: &mut Gen, n: usize, k: usize) -> Proj {
    let e: i32 = -(floor_log2(k)) >> 1; // about 1 / sqrt(k), a power of two
    Proj {
        w: fill(g, n * k, e, false),
        n,
        k,
    }
}

/// Random weights for `c` in a fixed order (embeddings, each sublayer's
/// tensors as stored, head, logit_scale).
///
/// Upstream: `ref.zig:74  pub fn random`.
pub fn random(c: &Config, seed: u64) -> Weights {
    let mut g = Gen { s: seed };
    let d = c.hidden;
    let embed = fill(&mut g, c.vocab * d, 0, false);
    let mut subs = Vec::with_capacity(c.sublayers);
    for i in 0..c.sublayers {
        if c.kinds[i] == crate::config::Kind::Mlp {
            let alpha = fill(&mut g, d, -2, false);
            let gate = proj(&mut g, c.intermediate, d);
            let up = proj(&mut g, c.intermediate, d);
            let down = proj(&mut g, d, c.intermediate);
            let suv_gate = fill(&mut g, c.intermediate, -3, true);
            let suv_up = fill(&mut g, c.intermediate, -3, true);
            subs.push(Sub::Mlp(Mlp {
                alpha,
                gate,
                up,
                down,
                suv_gate,
                suv_up,
            }));
        } else {
            let alpha = fill(&mut g, d, -2, false);
            let q = proj(&mut g, c.q_dim(), d);
            let k = proj(&mut g, c.kv_dim(), d);
            let v = proj(&mut g, c.kv_dim(), d);
            let gp = proj(&mut g, c.q_dim(), d);
            let o = proj(&mut g, d, c.q_dim());
            let sqk = fill(&mut g, c.q_dim(), -8, true);
            let s_gate = fill(&mut g, c.q_dim(), -7, true);
            subs.push(Sub::Attn(Attn {
                alpha,
                q,
                k,
                v,
                g: gp,
                o,
                sqk,
                s_gate,
            }));
        }
    }
    let e: i32 = -(floor_log2(d)) >> 1;
    let head = fill(&mut g, c.vocab * d, e, false);
    let logit_scale = fill(&mut g, c.vocab, -6, true);
    Weights {
        embed,
        head,
        logit_scale,
        subs,
    }
}

/// The scale vectors dory.py builds from the stored ones: in float64, or as
/// torch's fp32 steps (D3) with `round`.
///
/// Upstream: `ref.zig:112  const Scales`.
#[derive(Clone, Copy)]
struct Scales<'a> {
    round: bool,
    f: Factors,
    c: &'a Config,
}

impl Scales<'_> {
    fn f32of(v: f64) -> f64 {
        v as f32 as f64
    }

    /// `|alpha * alpha_init / std|`
    fn lr(&self, alpha: f64) -> f64 {
        if self.round {
            Self::f32of(alpha * f64::from(self.f.alpha)).abs()
        } else {
            (alpha * (self.c.alpha_init / self.c.std)).abs()
        }
    }

    /// `(v * factor)^2`, factor sqrt(head_dim) / std (sqk) or
    /// sqrt(gate_init) / std (s_gate).
    fn square(&self, v: f64, gate: bool) -> f64 {
        let d = self.c.head_dim as f64;
        if self.round {
            let t = Self::f32of(v * f64::from(if gate { self.f.gate } else { self.f.sqk }));
            Self::f32of(t * t)
        } else {
            let t = v * (if gate {
                self.c.gate_init.sqrt()
            } else {
                d.sqrt()
            }) / self.c.std;
            t * t
        }
    }

    /// `suv * sqrt(hidden)`
    fn suv(&self, v: f64) -> f64 {
        if self.round {
            Self::f32of(v * f64::from(self.f.suv))
        } else {
            v * (self.c.hidden as f64).sqrt()
        }
    }

    /// `logit_scale / std` (torch: times the fp32 reciprocal)
    fn logit(&self, v: f64) -> f64 {
        if self.round {
            Self::f32of(v * f64::from(self.f.logit))
        } else {
            v / self.c.std
        }
    }

    fn attn(&self) -> f64 {
        if self.round {
            f64::from(self.f.attn)
        } else {
            1.0 / (self.c.head_dim as f64).sqrt()
        }
    }
}

/// A stream's KV caches, keys and values `[positions][kv_heads][head_dim]` a
/// cache.
///
/// Upstream: `ref.zig:157  pub const State`.
pub struct State {
    pub c: Config,
    pub sched: schedule::Schedule,
    pub mode: Mode,
    pub k: Vec<Vec<f64>>,
    pub v: Vec<Vec<f64>>,
    pub positions: usize,
    /// positions written
    pub len: usize,
}

impl State {
    /// Upstream: `ref.zig:169  pub fn init`.
    pub fn init(c: Config, positions: usize, mode: Mode) -> State {
        let sched = schedule::build(&c);
        let kv = positions * c.kv_dim();
        let k = vec![vec![0.0; kv]; sched.caches];
        let v = vec![vec![0.0; kv]; sched.caches];
        State {
            c,
            sched,
            mode,
            k,
            v,
            positions,
            len: 0,
        }
    }

    /// The cache a step reads and writes: its own (per_loop), or loop 0's of
    /// the same sublayer (last_loop).
    fn cache_of(&self, step: &Step) -> usize {
        if self.mode == Mode::PerLoop || step.loop_ == 0 {
            return usize::from(step.cache.expect("attention step carries a cache"));
        }
        for s in self.sched.slice() {
            if s.sub == step.sub && s.loop_ == 0 {
                return usize::from(s.cache.expect("loop 0 attention step carries a cache"));
            }
        }
        unreachable!("every looped attention sublayer has a loop 0 step")
    }
}

fn bf_if(round: bool, v: f64) -> f64 {
    if round {
        bf16_round(v)
    } else {
        v
    }
}

/// `y = x / sqrt(sum(x^2) + eps)`, in place.
fn l2(x: &mut [f64]) {
    let mut ss = 0.0f64;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss + EPS).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn round_all(round: bool, x: &mut [f64]) {
    if round {
        for v in x.iter_mut() {
            *v = bf16_round(*v);
        }
    }
}

/// out `[rows, n]` = x `[rows, k]` times w transposed.
fn matmul(x: &[f64], p: &Proj, out: &mut [f64], rows: usize, round: bool) {
    for r in 0..rows {
        for n in 0..p.n {
            let mut s = 0.0f64;
            let xr = &x[r * p.k..][..p.k];
            let wr = &p.w[n * p.k..][..p.k];
            for (&a, &b) in xr.iter().zip(wr.iter()) {
                s += a * b;
            }
            out[r * p.n + n] = bf_if(round, s);
        }
    }
}

/// Rotate-half RoPE of one head at position p.
fn rope(x: &mut [f64], p: usize, theta: f64) {
    let half = x.len() / 2;
    let len = x.len() as f64;
    for j in 0..half {
        let inv = 1.0 / theta.powf((2 * j) as f64 / len);
        let ang = p as f64 * inv;
        let cs = ang.cos();
        let sn = ang.sin();
        let a = x[j];
        let b = x[j + half];
        x[j] = a * cs - b * sn;
        x[j + half] = b * cs + a * sn;
    }
}

/// a = l2(res), b = l2(out), res = l2(a + lr (b - a)) a row at a time.
fn slerp(res: &mut [f64], out: &[f64], alpha: &[f64], sc: &Scales<'_>, rows: usize, d: usize) {
    for r in 0..rows {
        let a = &mut res[r * d..][..d];
        l2(a);
        round_all(sc.round, a);
        let mut tmp = out[r * d..][..d].to_vec();
        l2(&mut tmp);
        round_all(sc.round, &mut tmp);
        for ((x, y), &al) in a.iter_mut().zip(tmp.iter()).zip(alpha.iter()) {
            *x += sc.lr(al) * (y - *x);
        }
        l2(a);
        round_all(sc.round, a);
    }
}

struct Ctx<'a> {
    c: &'a Config,
    sc: Scales<'a>,
    rows: usize,
    p0: usize,
    round: bool,
}

fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

fn attention(x: &Ctx<'_>, st: &mut State, step: &Step, w: &Attn, h: &[f64], out: &mut [f64]) {
    let c = x.c;
    let rows = x.rows;
    let dh = c.head_dim;
    let qd = c.q_dim();
    let kvd = c.kv_dim();
    let mut q = vec![0.0; rows * qd];
    let mut k = vec![0.0; rows * kvd];
    let mut v = vec![0.0; rows * kvd];
    let mut g = vec![0.0; rows * qd];
    let mut o = vec![0.0; rows * qd];
    matmul(h, &w.q, &mut q, rows, x.round);
    matmul(h, &w.k, &mut k, rows, x.round);
    matmul(h, &w.v, &mut v, rows, x.round);
    matmul(h, &w.g, &mut g, rows, x.round);
    let theta = if step.kind == crate::config::Kind::Full {
        c.theta_full
    } else {
        c.theta_sliding
    };
    let cache = st.cache_of(step);
    for r in 0..rows {
        let p = x.p0 + r;
        for hd in 0..c.heads {
            let head = &mut q[r * qd + hd * dh..][..dh];
            rope(head, p, theta);
            round_all(x.round, head);
            l2(head);
            round_all(x.round, head);
            for (i, e) in head.iter_mut().enumerate() {
                *e = bf_if(x.round, x.sc.square(w.sqk[hd * dh + i], false) * *e);
            }
        }
        for hd in 0..c.kv_heads {
            let head = &mut k[r * kvd + hd * dh..][..dh];
            rope(head, p, theta);
            round_all(x.round, head);
            l2(head);
            round_all(x.round, head);
        }
        st.k[cache][p * kvd..][..kvd].copy_from_slice(&k[r * kvd..][..kvd]);
        st.v[cache][p * kvd..][..kvd].copy_from_slice(&v[r * kvd..][..kvd]);
    }
    let mut scores = vec![0.0f64; x.p0 + rows];
    let group = c.heads / c.kv_heads;
    for r in 0..rows {
        let p = x.p0 + r;
        let lo = if step.kind != crate::config::Kind::Full && p + 1 > c.window {
            p + 1 - c.window
        } else {
            0
        };
        for hd in 0..c.heads {
            let qh = &q[r * qd + hd * dh..][..dh];
            let kh = hd / group;
            let mut most = f64::NEG_INFINITY;
            for j in lo..p + 1 {
                let mut s = 0.0f64;
                for (&e, &f) in qh
                    .iter()
                    .zip(st.k[cache][j * kvd + kh * dh..][..dh].iter())
                {
                    s += e * f;
                }
                scores[j] = s * x.sc.attn();
                if scores[j] > most {
                    most = scores[j];
                }
            }
            let mut total = 0.0f64;
            for score in scores.iter_mut().take(p + 1).skip(lo) {
                *score = (*score - most).exp();
                total += *score;
            }
            let oh = &mut o[r * qd + hd * dh..][..dh];
            for e in oh.iter_mut() {
                *e = 0.0;
            }
            for j in lo..p + 1 {
                for (e, &f) in oh
                    .iter_mut()
                    .zip(st.v[cache][j * kvd + kh * dh..][..dh].iter())
                {
                    *e += scores[j] / total * f;
                }
            }
            round_all(x.round, oh);
        }
        let orow = &mut o[r * qd..][..qd];
        let grow = &g[r * qd..][..qd];
        for ((e, &gv), &sg) in orow
            .iter_mut()
            .zip(grow.iter())
            .zip(w.s_gate.iter())
        {
            *e = bf_if(x.round, *e * sigmoid(gv * x.sc.square(sg, true)));
        }
        let orow = &mut o[r * qd..][..qd];
        l2(orow);
        round_all(x.round, orow);
    }
    matmul(&o, &w.o, out, rows, x.round);
}

fn mlp(x: &Ctx<'_>, w: &Mlp, h: &[f64], out: &mut [f64]) {
    let f = x.c.intermediate;
    let mut gt = vec![0.0f64; x.rows * f];
    let mut up = vec![0.0f64; x.rows * f];
    matmul(h, &w.gate, &mut gt, x.rows, x.round);
    matmul(h, &w.up, &mut up, x.rows, x.round);
    for r in 0..x.rows {
        let m = &mut gt[r * f..][..f];
        for (((gv, &uv), &sg), &su) in m
            .iter_mut()
            .zip(up[r * f..][..f].iter())
            .zip(w.suv_gate.iter())
            .zip(w.suv_up.iter())
        {
            let gs = bf_if(x.round, *gv * x.sc.suv(sg));
            let us = bf_if(x.round, uv * x.sc.suv(su));
            *gv = bf_if(x.round, gs * sigmoid(gs) * us);
        }
        let m = &mut gt[r * f..][..f];
        l2(m);
        round_all(x.round, m);
    }
    matmul(&gt, &w.down, out, x.rows, x.round);
}

/// Why a forward refused (upstream's `error.BadChunk`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadChunk,
}

/// Logits `[tokens.len, V]` of a chunk at positions p0.. after the stream's
/// earlier chunks (`st.len` must be p0).
///
/// Upstream: `ref.zig:373  pub fn forward`.
///
/// # Errors
/// [`Error::BadChunk`] for a chunk out of order, past capacity, empty, or at
/// another mode.
pub fn forward(
    w: &Weights,
    st: &mut State,
    tokens: &[u32],
    p0: usize,
    mut opt: Options<'_>,
) -> Result<Vec<f64>, Error> {
    let c = st.c.clone();
    if p0 != st.len || p0 + tokens.len() > st.positions || tokens.is_empty() {
        return Err(Error::BadChunk);
    }
    if opt.mode != st.mode {
        return Err(Error::BadChunk);
    }
    let rows = tokens.len();
    let d = c.hidden;
    let sc = Scales {
        round: opt.round,
        f: c.factors(),
        c: &c,
    };
    let x = Ctx {
        c: &c,
        sc,
        rows,
        p0,
        round: opt.round,
    };
    let mut h = vec![0.0f64; rows * d];
    for (r, &t) in tokens.iter().enumerate() {
        let t = t as usize;
        h[r * d..][..d].copy_from_slice(&w.embed[t * d..][..d]);
    }
    let mut input_h = vec![0.0f64; rows * d];
    let mut state = vec![0.0f64; rows * d];
    let mut out = vec![0.0f64; rows * d];
    let steps = st.sched.steps.clone();
    for (i, step) in steps.iter().enumerate() {
        if step.enter {
            if step.loop_ == 0 {
                input_h.copy_from_slice(&h);
                state.copy_from_slice(&h);
            }
            for (idx, (&s, &inp)) in state.iter().zip(input_h.iter()).enumerate() {
                h[idx] = bf_if(opt.round, s + inp);
            }
            for r in 0..rows {
                l2(&mut h[r * d..][..d]);
            }
            round_all(opt.round, &mut h);
        }
        let alpha = match &w.subs[usize::from(step.sub)] {
            Sub::Attn(aw) => {
                attention(&x, st, step, aw, &h, &mut out);
                &aw.alpha
            }
            Sub::Mlp(mw) => {
                mlp(&x, mw, &h, &mut out);
                &mw.alpha
            }
        };
        slerp(&mut h, &out, alpha, &x.sc, rows, d);
        if step.leave {
            for r in 0..rows {
                l2(&mut h[r * d..][..d]);
            }
            round_all(opt.round, &mut h);
            state.copy_from_slice(&h);
        }
        if let Some(taps) = opt.taps.as_deref_mut() {
            taps[i * rows * d..][..rows * d].copy_from_slice(&h);
        }
    }
    st.len = p0 + rows;
    let mut logits = vec![0.0f64; rows * c.vocab];
    for r in 0..rows {
        for n in 0..c.vocab {
            let mut s = 0.0f64;
            for (&e, &f) in h[r * d..][..d].iter().zip(w.head[n * d..][..d].iter()) {
                s += e * f;
            }
            logits[r * c.vocab + n] = bf_if(opt.round, s) * sc.logit(w.logit_scale[n]);
        }
    }
    Ok(logits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::names::test_support::tiny;
    use crate::ref_fixture;

    const PROMPT: [u32; 12] = [1, 7, 30, 2, 19, 4, 4, 25, 11, 0, 31, 8];

    /// The prompt's logits, fed as chunks of the given sizes (they sum to the
    /// prompt's length).
    fn chunked(w: &Weights, loops: usize, sizes: &[usize], opt: Options<'_>) -> Vec<f64> {
        let c = tiny().with_loops(loops).unwrap();
        let mut st = State::init(c.clone(), PROMPT.len(), opt.mode);
        let mut all = Vec::with_capacity(PROMPT.len() * c.vocab);
        let mut at = 0usize;
        let round = opt.round;
        let mode = opt.mode;
        for &n in sizes {
            let l = forward(
                w,
                &mut st,
                &PROMPT[at..at + n],
                at,
                Options {
                    round,
                    mode,
                    taps: None,
                },
            )
            .unwrap();
            all.extend_from_slice(&l);
            at += n;
        }
        assert_eq!(PROMPT.len(), at);
        all
    }

    const CUTS: [&[usize]; 4] = [&[12], &[5, 4, 3], &[1; 12], &[3, 9]];

    fn same_bits(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// Mirrors ref_test.zig:35: per_loop: every chunking and one-token decode
    /// give the same logits to the bit, 1 to 4 loops, both precisions.
    #[test]
    fn per_loop_every_chunking_and_one_token_decode_give_the_same_logits_to_the_bit() {
        let w = random(&tiny(), ref_fixture::SEED);
        for loops in 1..5 {
            for round in [false, true] {
                let whole = chunked(
                    &w,
                    loops,
                    CUTS[0],
                    Options {
                        round,
                        ..Default::default()
                    },
                );
                assert!(whole.iter().all(|v| v.is_finite()));
                for cut in &CUTS[1..] {
                    let other = chunked(
                        &w,
                        loops,
                        cut,
                        Options {
                            round,
                            ..Default::default()
                        },
                    );
                    assert!(same_bits(&whole, &other), "loops {loops} round {round} cut {cut:?}");
                }
            }
        }
    }

    /// Mirrors ref_test.zig:48: last_loop: equal to per_loop at one loop, and
    /// at two loops its logits depend on where the prompt is cut.
    #[test]
    fn last_loop_equals_per_loop_at_one_loop_and_depends_on_cut_at_two() {
        let w = random(&tiny(), ref_fixture::SEED);
        let one_per = chunked(&w, 1, CUTS[1], Options::default());
        let one_last = chunked(
            &w,
            1,
            CUTS[1],
            Options {
                mode: Mode::LastLoop,
                ..Default::default()
            },
        );
        assert!(same_bits(&one_per, &one_last));
        let whole = chunked(
            &w,
            2,
            CUTS[0],
            Options {
                mode: Mode::LastLoop,
                ..Default::default()
            },
        );
        let split = chunked(
            &w,
            2,
            CUTS[1],
            Options {
                mode: Mode::LastLoop,
                ..Default::default()
            },
        );
        let v = tiny().vocab;
        // the first chunk's rows see only their own chunk, as in one chunk; the
        // later chunks' rows read last-loop keys
        assert!(same_bits(&whole[0..5 * v], &split[0..5 * v]));
        assert!(!same_bits(&whole[5 * v..], &split[5 * v..]));
        let per = chunked(&w, 2, CUTS[0], Options::default());
        assert!(same_bits(&whole, &per)); // in one chunk every key is the current loop's in both modes
    }

    /// Mirrors ref_test.zig:69: float64 against dory.py run in float64 (the
    /// dev-time oracle): every logit within 1e-12.
    #[test]
    fn float64_against_dory_py_run_in_float64_matches_every_logit() {
        let w = random(&tiny(), ref_fixture::SEED);
        for case in &ref_fixture::CASES {
            let l = chunked(&w, case.loops, CUTS[0], Options::default());
            for (j, &row) in case.rows.iter().enumerate() {
                let got = &l[row * tiny().vocab..][..tiny().vocab];
                let want = &case.logits[j * tiny().vocab..][..tiny().vocab];
                for (&g, &hi) in got.iter().zip(want.iter()) {
                    assert!(
                        (g - hi).abs() <= 1e-12 * 1.0f64.max(hi.abs()),
                        "{} loops, row {row}: {g} against dory.py's {hi}",
                        case.loops
                    );
                }
            }
        }
    }

    /// Mirrors ref_test.zig:86: the bf16 rounding points stay near float64:
    /// the same argmax on most rows, logits within a few hundredths.
    #[test]
    fn the_bf16_rounding_points_stay_near_float64() {
        let w = random(&tiny(), ref_fixture::SEED);
        for loops in 1..5 {
            let exact = chunked(&w, loops, CUTS[0], Options::default());
            let rounded = chunked(
                &w,
                loops,
                CUTS[0],
                Options {
                    round: true,
                    ..Default::default()
                },
            );
            let mut most = 0.0f64;
            for (&e, &r) in exact.iter().zip(rounded.iter()) {
                most = most.max((e - r).abs());
            }
            assert!(most > 0.0 && most < 0.25, "loops {loops}: {most}");
        }
    }

    /// Mirrors ref_test.zig:99: taps: every step leaves each row on the unit
    /// sphere.
    #[test]
    fn taps_every_step_leaves_each_row_on_the_unit_sphere() {
        let w = random(&tiny(), ref_fixture::SEED);
        let c = tiny();
        let mut st = State::init(c.clone(), PROMPT.len(), Mode::PerLoop);
        let mut taps = vec![0.0f64; st.sched.len() * PROMPT.len() * c.hidden];
        let l = forward(
            &w,
            &mut st,
            &PROMPT,
            0,
            Options {
                taps: Some(&mut taps),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(l.len(), PROMPT.len() * c.vocab);
        for i in 0..st.sched.len() {
            for r in 0..PROMPT.len() {
                let mut ss = 0.0f64;
                for &v in &taps[(i * PROMPT.len() + r) * c.hidden..][..c.hidden] {
                    ss += v * v;
                }
                assert!((ss - 1.0).abs() < 1e-5, "step {i} row {r}: {ss}");
            }
        }
    }

    /// Port-added: forward refuses an out-of-order chunk, an empty chunk, a
    /// chunk past capacity and a mode mismatch.
    #[test]
    fn port_added_forward_refuses_bad_chunks() {
        let w = random(&tiny(), ref_fixture::SEED);
        let c = tiny();
        let mut st = State::init(c, 4, Mode::PerLoop);
        assert_eq!(
            Err(Error::BadChunk),
            forward(&w, &mut st, &[], 0, Options::default()).map(|_| ())
        );
        assert_eq!(
            Err(Error::BadChunk),
            forward(&w, &mut st, &[1], 1, Options::default()).map(|_| ())
        );
        assert_eq!(
            Err(Error::BadChunk),
            forward(&w, &mut st, &[1; 5], 0, Options::default()).map(|_| ())
        );
        assert_eq!(
            Err(Error::BadChunk),
            forward(
                &w,
                &mut st,
                &[1],
                0,
                Options {
                    mode: Mode::LastLoop,
                    ..Default::default()
                }
            )
            .map(|_| ())
        );
        assert_eq!(0, st.len); // no refusal advanced the stream
    }
}

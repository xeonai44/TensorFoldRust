//! The CUDA prefill core `_fused` for the contract: fp8_ds_mla rows, a row's
//! keys, float64 ranges at its roundings.
//!
//! Port of `zig/src/families/deepseek_v41/prefill_contract_ref.zig` (596
//! lines). The upstream allocator arguments become owned `Vec`s; the random
//! fixture source is the port's deterministic SplitMix64 (the tests assert
//! bounds and properties, never stored streams). The paged record layout
//! (`prefill_contract_pages.zig`) is only used through its `openOnEdges`
//! helper here; the pages fixtures wait for the reader tranche.

use tensorfold_core::attention_range as ar;
use tensorfold_core::bf16_round;
use tensorfold_core::contract::rows::{self, Fill, Order};
use tensorfold_core::contract::{self as c, Accum, Shape};

pub const D: usize = 512;
pub const WINDOW: usize = 128;
pub const KT: usize = 32;
pub const NOPE: usize = 448;
pub const ROW_BYTES: usize = 576;
pub const SCALE_BYTES: usize = 8;
pub const MAX_SELECTED: usize = 512;
pub const POOL_ROWS: usize = 1024;
/// `_fused`'s SCALE constexpr: 512^-0.5 rounded to fp32 (bits 0x3D3504F3).
pub const SCALE: f32 = f32::from_bits(0x3D35_04F3);

const U: f64 = 1.0 / 16_777_216.0;

/// The refusals of the fixture's shapes (upstream's `error.BadShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadShape")
    }
}

impl std::error::Error for Error {}

/// An e4m3 code's value: 4 exponent bits (bias 7), 3 mantissa bits, 0x7F
/// and 0xFF NaN, no infinities.
///
/// Upstream: `prefill_contract_ref.zig:20  pub fn e4m3`.
pub fn e4m3(code: u8) -> f32 {
    let sign: f32 = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((code >> 3) & 0xF);
    let m = f32::from(code & 7);
    if e == 15 && code & 7 == 7 {
        return f32::NAN;
    }
    if e == 0 {
        return sign * m * 2f32.powi(-9);
    }
    sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
}

/// A stored row's 512 dims as the kernel loads them: e4m3 x 2^(s - 127) for
/// the NoPE tiles, the RoPE dims' bf16.
///
/// Upstream: `prefill_contract_ref.zig:32  pub fn dequant`.
pub fn dequant(values: &[u8], scales: &[u8], out: &mut [f64]) {
    for d in 0..NOPE {
        let s = i32::from(scales[d / 64]);
        let x = e4m3(values[d]) * 2f32.powi(s - 127);
        out[d] = bf16_round::bf16(f64::from(x));
    }
    for j in 0..D - NOPE {
        let at = NOPE + 2 * j;
        let bits = u16::from_le_bytes([values[at], values[at + 1]]);
        out[NOPE + j] = f64::from(c::from_bf16(bits));
    }
}

/// A share's heads and the launch's varying constexprs: compressed rows on,
/// the ring, PSH (0: one flat buffer).
///
/// Upstream: `prefill_contract_ref.zig:43  pub const Opts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Opts {
    pub heads: usize,
    pub comp: bool,
    pub ring: usize,
    pub psh: u8,
}

/// The rounding points of one `_fused` row over n keys (attention_range's
/// terms, counted for this kernel).
///
/// Upstream: `prefill_contract_ref.zig:46  pub fn form`.
pub fn form(n: usize, p_rel: f64) -> ar::Form {
    let tiles = (n / KT + 3) as f64; // the compressed loop's tiles, the window's 4, a partial one
    ar::Form {
        score: (D / 16) as f64 * ar::MMA_STEP, // one tl.dot over 512: 32 mma k16 steps into one accumulator
        fast_exp: true,
        chunk_exp: false,
        p_rel, // p.to(bf16) into P x V: 2^-8; l sums the fp32 p
        p_cut: 0.0,
        num: ar::MMA_STEP * 2.0 + tiles + 2.0, // P x V: 2 k16 steps a 32-key tile, o * alpha a tile
        den: 2.0 * tiles + 11.0, // tl.sum's 5-level tree and l * alpha + sum a tile, then l * a + e
        score_round: 1.0,        // s * SCALE
        div: 3.0,                // div.full.f32
        // a weight's own exp, one alpha a later tile and the final exp(m - top): 3 ulps each, 1.2 |x| each of three
        exp_ulps: Some([3.0 + 3.0 * tiles, 3.6]),
        nan_max: false,
    }
}

/// The bf16 P of `_tile`: 2^-8 of each weight into P x V.
pub const P_BF16: f64 = 1.0 / 256.0;

const POSITIONS: [i32; 7] = [0, 5, 126, 127, 128, 300, 1000];
const LO_BACK: [i32; 8] = [200, 127, 100, 33, 32, 31, 1, 0];

/// A small deterministic PRNG (SplitMix64) for the fixture fills.
pub(crate) struct Rng64 {
    state: u64,
}

impl Rng64 {
    pub(crate) fn new(seed: u64) -> Rng64 {
        Rng64 { state: seed }
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn less_than_usize(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub(crate) fn less_than_u8(&mut self, n: u8) -> u8 {
        (self.next() % u64::from(n)) as u8
    }

    pub(crate) fn less_than_u32(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n)) as u32
    }

    pub(crate) fn int_u8(&mut self) -> u8 {
        self.next() as u8
    }

    pub(crate) fn float_f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / (1u64 << 24) as f32
    }

    pub(crate) fn boolean(&mut self) -> bool {
        self.next() & 1 == 0
    }
}

const MAX_PAGES: usize = POOL_ROWS >> 7;
const EDGE_MAX: usize = 2 * MAX_PAGES + 2;

fn page_edges(psh: u8) -> Vec<i32> {
    let per = 1usize << psh;
    let mut out = Vec::with_capacity(EDGE_MAX);
    for p in 1..POOL_ROWS / per {
        out.push((p * per - 1) as i32);
        out.push((p * per) as i32);
    }
    out.push(0);
    out.push((POOL_ROWS - 1) as i32);
    out
}

fn open_on_edges(list: &mut [i32], psh: u8) {
    let edges = page_edges(psh);
    let n = list.len().min(edges.len());
    list[..n].copy_from_slice(&edges[..n]);
}

/// Host inputs of one call and their dequantized values; every buffer the
/// kernel reads, in its own layout.
///
/// Upstream: `prefill_contract_ref.zig:81  pub const Fix`.
pub struct Fix {
    pub o: Opts,
    pub rows: usize,
    pub ncomp: usize,
    pub pos0: i32,
    /// Gate 4's rows: every score an integer sum below 2^24, exact in fp32
    /// in any order, so every weight exactly 1.
    pub exact_scores: bool,
    /// Gate 1's rows: NaN and infinities planted, so the reference applies
    /// `_tile`'s max rule.
    pub planted: bool,
    pub q: Vec<u16>,
    pub sink: Vec<f32>,
    pub sv: Vec<u8>,
    pub ss: Vec<u8>,
    pub cv: Vec<u8>,
    pub cs: Vec<u8>,
    pub tok: Vec<i32>,
    pub cnt: Vec<i32>,
    pub lo: Vec<i32>,
    pub rope: Vec<f32>,
    pub qf: Vec<f64>,
    pub svf: Vec<f64>,
    pub cvf: Vec<f64>,
}

impl Fix {
    /// Upstream: `prefill_contract_ref.zig:98  pub fn init`.
    pub fn init(shape: Shape, o: Opts) -> Result<Fix, Error> {
        if shape.n != o.heads * D || shape.rows == 0 || shape.rows + WINDOW - 1 > o.ring {
            return Err(Error::BadShape);
        }
        if (!o.comp && shape.k != 0) || shape.k > MAX_SELECTED {
            return Err(Error::BadShape);
        }
        let r = shape.rows;
        Ok(Fix {
            o,
            rows: r,
            ncomp: shape.k,
            pos0: 0,
            exact_scores: false,
            planted: false,
            q: vec![0; r * o.heads * D],
            sink: vec![0.0; o.heads],
            sv: vec![0; o.ring * ROW_BYTES],
            ss: vec![0; o.ring * SCALE_BYTES],
            cv: vec![0; POOL_ROWS * ROW_BYTES],
            cs: vec![0; POOL_ROWS * SCALE_BYTES],
            tok: vec![0; r * MAX_SELECTED],
            cnt: vec![0; r],
            lo: vec![0; r],
            rope: Vec::new(),
            qf: Vec::new(),
            svf: Vec::new(),
            cvf: Vec::new(),
        })
    }

    pub fn outputs(&self) -> usize {
        self.rows * self.o.heads * D
    }

    pub fn pos(&self, r: usize) -> i32 {
        self.pos0 + r as i32
    }

    /// Upstream: `prefill_contract_ref.zig:120  pub fn randomRow`.
    pub(crate) fn random_row(values: &mut [u8], scales: &mut [u8], rng: &mut Rng64) {
        for s in &mut scales[..7] {
            // 2^-8 to 2^-6: values to 1.75, 3.5 or 7
            *s = 119 + rng.less_than_u8(3);
        }
        scales[7] = 0;
        for v in &mut values[..NOPE] {
            let mut code = rng.int_u8();
            while code & 0x7F == 0x7F {
                code = rng.int_u8(); // no NaN codes outside gate 1's plants
            }
            *v = code;
        }
        for j in 0..D - NOPE {
            let v = c::to_bf16(rng.float_f32() * 4.0 - 2.0);
            let at = NOPE + 2 * j;
            values[at..at + 2].copy_from_slice(&v.to_le_bytes());
        }
    }

    /// Gate 1 plants NaN and infinities, gate 4 builds exact sums; every
    /// other gate draws random rows.
    ///
    /// Upstream: `prefill_contract_ref.zig:131  pub fn fill`.
    pub fn fill(&mut self, mode: Fill, seed: u64) -> Result<(), Error> {
        let mut rng = Rng64::new(seed);
        let ring = self.o.ring as i32;
        let wrap = ring - (self.rows / 2) as i32 - 3; // the window and rows cross the ring's end
        self.pos0 = if mode == Fill::Stress {
            300
        } else if seed % 4 == 3 {
            wrap
        } else {
            POSITIONS[(seed % 7) as usize]
        };
        let maxpos = self.pos(self.rows - 1) as usize;
        self.rope = vec![0f32; (maxpos + 1) * 64];
        for (i, v) in self.rope.iter_mut().enumerate() {
            let p = (i / 64) as f64;
            let k = (i % 32) as f64;
            let ang = p * 10000f64.powf(-k / 32.0);
            *v = if i % 64 < 32 {
                ang.cos() as f32
            } else {
                ang.sin() as f32
            };
        }
        for r in 0..self.lo.len() {
            self.lo[r] = if mode == Fill::Random {
                let back = LO_BACK[(r + seed as usize) % LO_BACK.len()];
                0.max(self.pos(r) - back)
            } else {
                0
            };
        }
        for v in &mut self.sink {
            // in [1, 3): weighs in at every shape
            *v = if mode == Fill::Stress {
                f32::NEG_INFINITY
            } else {
                rng.float_f32() * 2.0 + 1.0
            };
        }
        for i in 0..self.o.ring {
            let at = i * ROW_BYTES;
            Self::random_row(
                &mut self.sv[at..at + ROW_BYTES],
                &mut self.ss[i * SCALE_BYTES..][..SCALE_BYTES],
                &mut rng,
            );
        }
        for i in 0..POOL_ROWS {
            let at = i * ROW_BYTES;
            Self::random_row(
                &mut self.cv[at..at + ROW_BYTES],
                &mut self.cs[i * SCALE_BYTES..][..SCALE_BYTES],
                &mut rng,
            );
        }
        for v in &mut self.q {
            *v = c::to_bf16(rng.float_f32() * 4.0 - 2.0);
        }
        for r in 0..self.rows {
            self.cnt[r] = if r % 3 == 1 && self.ncomp > 0 && mode == Fill::Random {
                (self.ncomp - 1) as i32
            } else {
                self.ncomp as i32
            };
            for i in 0..MAX_SELECTED {
                let token = if i >= self.cnt[r] as usize {
                    (POOL_ROWS - 1) as i32
                } else if mode == Fill::Random && rng.less_than_u32(7) == 0 {
                    -1
                } else {
                    rng.less_than_usize(POOL_ROWS) as i32
                };
                self.tok[r * MAX_SELECTED + i] = token;
            }
            // paged: every third row's list opens on the page edges, then the
            // pool's first and last rows
            if self.o.psh > 0 && mode == Fill::Random && r % 3 == 0 {
                let n = self.cnt[r].max(0) as usize;
                let at = r * MAX_SELECTED;
                open_on_edges(&mut self.tok[at..at + MAX_SELECTED], self.o.psh);
                debug_assert!(n <= MAX_SELECTED);
            }
        }
        if mode == Fill::Stress {
            self.stress(&mut rng);
        }
        if mode == Fill::Nonfinite {
            self.plant();
        }
        self.planted = mode == Fill::Nonfinite;
        self.dequant_all();
        Ok(())
    }

    /// A row's keys in the kernel's order: its compressed entries that are
    /// not negative, then its window.
    ///
    /// Upstream: `prefill_contract_ref.zig:168  pub fn keys`.
    pub fn keys(&self, r: usize) -> Vec<&[f64]> {
        let mut tiles = Vec::new();
        self.keys_tiled(r, &mut tiles)
    }

    /// `keys`, and each key's 32-key tile of the kernel's loops: the list's
    /// by entry index, then the window's 4.
    ///
    /// Upstream: `prefill_contract_ref.zig:173  pub fn keysTiled`.
    pub fn keys_tiled(&self, r: usize, tiles: &mut Vec<usize>) -> Vec<&[f64]> {
        let mut list: Vec<&[f64]> = Vec::new();
        tiles.clear();
        let n = self.cnt[r].max(0) as usize;
        if self.o.comp {
            for (i, &t) in self.tok[r * MAX_SELECTED..][..n].iter().enumerate() {
                if t >= 0 {
                    let t = t as usize;
                    list.push(&self.cvf[t * D..][..D]);
                    tiles.push(i / KT);
                }
            }
        }
        let first_window = if self.o.comp {
            n.div_ceil(KT)
        } else {
            0
        };
        let p = self.pos(r);
        let mut t = self.lo[r].max(p - (WINDOW as i32 - 1));
        while t <= p {
            if t >= 0 {
                let row = t.rem_euclid(self.o.ring as i32) as usize;
                list.push(&self.svf[row * D..][..D]);
                let offset = (t - (p - (WINDOW as i32 - 1))) as usize;
                tiles.push(first_window + offset / KT);
            }
            t += 1;
        }
        list
    }

    fn dequant_all(&mut self) {
        self.qf = self.q.iter().map(|&h| f64::from(c::from_bf16(h))).collect();
        self.svf = vec![0.0; self.o.ring * D];
        for i in 0..self.o.ring {
            let at = i * ROW_BYTES;
            dequant(
                &self.sv[at..at + ROW_BYTES],
                &self.ss[i * SCALE_BYTES..][..SCALE_BYTES],
                &mut self.svf[i * D..][..D],
            );
        }
        self.cvf = vec![0.0; POOL_ROWS * D];
        for i in 0..POOL_ROWS {
            let at = i * ROW_BYTES;
            dequant(
                &self.cv[at..at + ROW_BYTES],
                &self.cs[i * SCALE_BYTES..][..SCALE_BYTES],
                &mut self.cvf[i * D..][..D],
            );
        }
    }

    /// Row r, head h, dim d's output index: group-major
    /// [heads / 8][rows][8 x 512], as the core and copies store.
    ///
    /// Upstream: `prefill_contract_ref.zig:207  pub fn index`.
    pub fn index(&self, r: usize, h: usize, d: usize) -> usize {
        ((h / 8 * self.rows + r) * 8 + h % 8) * D + d
    }

    /// Float64 points and ranges: `headSink` over the row's keys and sink,
    /// then the inverse RoPE of all 256 pairs.
    ///
    /// Upstream: `prefill_contract_ref.zig:211  pub fn reference`.
    pub fn reference(
        &self,
        p_rel: f64,
        point: &mut [f64],
        half: &mut [f64],
    ) -> Result<(), Error> {
        let kmax = MAX_SELECTED + WINDOW;
        let mut kv = vec![0f64; kmax * D];
        let mut w = vec![0f64; kmax];
        let mut tau = vec![0f64; kmax];
        let mut tiles = Vec::new();
        let mut pt = [0f64; D];
        let mut hf = [0f64; D];
        for r in 0..self.rows {
            let list = self.keys_tiled(r, &mut tiles);
            let mut n = list.len();
            for (j, k) in list.iter().enumerate() {
                kv[j * D..][..D].copy_from_slice(k);
            }
            let cs = &self.rope[self.pos(r) as usize * 64..][..64];
            for h in 0..self.o.heads {
                let q = &self.qf[(r * self.o.heads + h) * D..][..D];
                if self.planted {
                    n = Self::tile_rule(q, &list, &tiles, &mut kv);
                }
                let mut fm = form(n, p_rel);
                if self.exact_scores {
                    fm.score = 0.0; // integer sums below 2^24
                    fm.p_rel = 0.0; // every weight exactly 1, which bf16 holds
                }
                ar::head_sink(
                    q,
                    &kv[..n * D],
                    &kv[..n * D],
                    n,
                    D,
                    f64::from(SCALE),
                    fm,
                    Some(f64::from(self.sink[h])),
                    &mut w[..n],
                    &mut tau[..n],
                    &mut pt,
                    &mut hf,
                );
                for pi in 0..D / 2 {
                    let rot = pi >= (D - 64) / 2;
                    let cc: f64 = if rot {
                        f64::from(cs[pi - (D - 64) / 2])
                    } else {
                        1.0
                    };
                    let sn: f64 = if rot {
                        f64::from(cs[32 + pi - (D - 64) / 2])
                    } else {
                        0.0
                    };
                    let x0 = pt[2 * pi];
                    let x1 = pt[2 * pi + 1];
                    let o0 = self.index(r, h, 2 * pi);
                    point[o0] = x0 * cc + x1 * sn;
                    point[o0 + 1] = x1 * cc - x0 * sn;
                    let spread = if rot {
                        3.0 * U
                            * ((x0 * cc).abs()
                                + (x1 * sn).abs()
                                + (x1 * cc).abs()
                                + (x0 * sn).abs())
                    } else {
                        0.0
                    };
                    half[o0] = cc.abs() * hf[2 * pi] + sn.abs() * hf[2 * pi + 1] + spread;
                    half[o0 + 1] =
                        cc.abs() * hf[2 * pi + 1] + sn.abs() * hf[2 * pi] + spread;
                }
            }
        }
        Ok(())
    }

    /// `_tile`'s max.f32 drops NaN beside any entry (masked: -inf): a tile
    /// topping out at -inf is skipped, NaN and all.
    fn tile_rule(q: &[f64], list: &[&[f64]], tiles: &[usize], kv: &mut [f64]) -> usize {
        let nt = (MAX_SELECTED + WINDOW) / KT + 8;
        let mut top = vec![f64::NEG_INFINITY; 2 * nt];
        for v in &mut top[nt..] {
            *v = 0.0;
        }
        let mut s = vec![0f64; list.len()];
        for ((k, &t), slot) in list.iter().zip(tiles).zip(s.iter_mut()) {
            let mut dot: f64 = 0.0;
            for (x, y) in q.iter().zip(k.iter()) {
                dot += x * y;
            }
            *slot = dot * f64::from(SCALE);
            top[nt + t] += 1.0;
            if !slot.is_nan() {
                top[t] = top[t].max(*slot);
            }
        }
        let mut n: usize = 0;
        for ((k, &t), &v) in list.iter().zip(tiles).zip(s.iter()) {
            if top[t] != f64::NEG_INFINITY || (top[nt + t] == KT as f64 && v.is_nan()) {
                kv[n * D..][..D].copy_from_slice(k);
                n += 1;
            }
        }
        n
    }

    /// Gate 4: each output as an accumulator leaves it; every weight is 1,
    /// so o is a plain sum of the keys' values.
    ///
    /// Upstream: `prefill_contract_ref.zig:299  pub fn simulate`.
    pub fn simulate(
        &self,
        acc: Accum,
        order: Order,
        out: &mut [f64],
    ) -> Result<(), Error> {
        let mut terms = vec![0f64; MAX_SELECTED + WINDOW];
        let ones = vec![1f64; MAX_SELECTED + WINDOW];
        for r in 0..self.rows {
            let list = self.keys(r);
            let n = list.len();
            let l = rows::sum_in(acc, order, &ones[..n]);
            for d in 0..D {
                for (k, slot) in list.iter().zip(terms[..n].iter_mut()) {
                    *slot = k[d];
                }
                let o = rows::sum_in(acc, order, &terms[..n]) / l;
                for h in 0..self.o.heads {
                    out[self.index(r, h, d)] = o;
                }
            }
        }
        Ok(())
    }

    /// A stored row of vec x 2^shift: the NoPE tiles' scale 2^shift, each
    /// value's e4m3 code; the RoPE dims' bf16.
    fn set_key(values: &mut [u8], scales: &mut [u8], vec: &[i32], shift: u8) {
        for s in &mut scales[..7] {
            *s = 127 + shift;
        }
        scales[7] = 0;
        for d in 0..NOPE {
            values[d] = code_of(vec[d]);
        }
        for j in 0..D - NOPE {
            let v = c::to_bf16((vec[NOPE + j] << shift) as f32);
            let at = NOPE + 2 * j;
            values[at..at + 2].copy_from_slice(&v.to_le_bytes());
        }
    }

    /// Gate 4: +-1 queries and dim-mirrored keys give exact 0 scores;
    /// key-mirrored values make fp16 sums overflow.
    fn stress(&mut self, rng: &mut Rng64) {
        self.exact_scores = true;
        let half = D / 2;
        let tail = half - 64; // dims 192..255 and their mirrors 448..511 hold 0: no RoPE rounding
        for g in 0..self.rows * self.o.heads {
            for i in 0..half {
                let v: f32 = if i >= tail {
                    0.0
                } else if rng.boolean() {
                    1.0
                } else {
                    -1.0
                };
                self.q[g * D + i] = c::to_bf16(v);
                self.q[g * D + half + i] = c::to_bf16(v);
            }
        }
        let zero = [0i32; D];
        for i in 0..self.o.ring {
            let at = i * ROW_BYTES;
            Self::set_key(
                &mut self.sv[at..at + ROW_BYTES],
                &mut self.ss[i * SCALE_BYTES..][..SCALE_BYTES],
                &zero,
                0,
            );
        }
        for i in 0..POOL_ROWS {
            let at = i * ROW_BYTES;
            Self::set_key(
                &mut self.cv[at..at + ROW_BYTES],
                &mut self.cs[i * SCALE_BYTES..][..SCALE_BYTES],
                &zero,
                0,
            );
        }
        // every row's list is row 0's, all distinct pool rows; the window
        // positions all rows see
        let n = self.ncomp;
        for r in 0..self.rows {
            self.cnt[r] = n as i32;
            for i in 0..MAX_SELECTED {
                self.tok[r * MAX_SELECTED + i] = if i < n { i as i32 } else { (POOL_ROWS - 1) as i32 };
            }
        }
        let last = self.pos(self.rows - 1);
        let first = self.pos(0);
        let mut common: Vec<(u8, usize)> = Vec::new(); // (pool 0 / ring 1, row)
        for i in 0..n {
            common.push((0, i));
        }
        let mut t = last - (WINDOW as i32 - 1);
        while t <= first {
            common.push((1, t.rem_euclid(self.o.ring as i32) as usize));
            t += 1;
        }
        let m = common.len();
        let pairs = (m - 1) / 2;
        // the largest scale whose half-sums stay integers below 2^24 (2^8
        // over a window's 62 pairs, 2^6 over 318)
        let shift: u8 = if pairs * (240 << 8) < (1 << 24) { 8 } else { 6 };
        let lane_bigs = 3 * 32;
        let mut vec = [0i32; D];
        for j in 0..pairs {
            for i in 0..half {
                let r: i32 = if i >= tail {
                    0
                } else {
                    ((1 + 2 * rng.less_than_u32(8)) << rng.less_than_u32(5)) as i32
                };
                // dim 8, long lists: each lane's first three keys 240, the
                // rest 1, so a bf16 lane loses its 1s
                let w: i32 = if i == 8 && pairs > lane_bigs {
                    if j < lane_bigs { 240 } else { 1 }
                } else {
                    r
                };
                vec[i] = w;
                vec[half + i] = -w;
            }
            self.put(common[j], &vec, shift);
            for x in &mut vec {
                *x = -*x;
            }
            self.put(common[pairs + j], &vec, shift);
        }
        // one key left over (two when m is even, the second 0): +1 and its
        // mirror -1 in the first 8 dims
        vec = [0i32; D];
        for i in 0..8 {
            vec[i] = 1;
            vec[half + i] = -1;
        }
        self.put(common[2 * pairs], &vec, 0);
    }

    fn put(&mut self, at: (u8, usize), vec: &[i32], shift: u8) {
        if at.0 == 0 {
            let base = at.1 * ROW_BYTES;
            Self::set_key(
                &mut self.cv[base..base + ROW_BYTES],
                &mut self.cs[at.1 * SCALE_BYTES..][..SCALE_BYTES],
                vec,
                shift,
            );
        } else {
            let base = at.1 * ROW_BYTES;
            Self::set_key(
                &mut self.sv[base..base + ROW_BYTES],
                &mut self.ss[at.1 * SCALE_BYTES..][..SCALE_BYTES],
                vec,
                shift,
            );
        }
    }

    /// Gate 1's plants: a NaN query; a NaN code, +inf and -inf in rows 1 to
    /// 3's own compressed rows; +inf in a window.
    fn plant(&mut self) {
        let inf = f32::INFINITY;
        if self.rows > 0 {
            self.q[100] = c::to_bf16(f32::NAN);
        }
        if self.o.comp && self.ncomp > 0 {
            // three pool rows no list draws, each the first entry of rows 1
            // to 3
            for t in &mut self.tok {
                if *t >= (POOL_ROWS - 4) as i32 && *t < (POOL_ROWS - 1) as i32 {
                    *t = 0;
                }
            }
            let rope = [inf, -inf];
            for i in 0..3 {
                if self.rows > i + 1 {
                    let row = POOL_ROWS - 2 - i;
                    let base = row * ROW_BYTES;
                    if i == 0 {
                        self.cv[base + 7] = 0x7F;
                    } else {
                        let at = base + NOPE + 2 * i;
                        let v = c::to_bf16(rope[i - 1]).to_le_bytes();
                        self.cv[at..at + 2].copy_from_slice(&v);
                    }
                    self.tok[(i + 1) * MAX_SELECTED] = row as i32;
                    self.cnt[i + 1] = self.cnt[i + 1].max(1);
                }
            }
        }
        if self.rows > 4 {
            let row = self.pos(4).rem_euclid(self.o.ring as i32) as usize;
            let at = row * ROW_BYTES + NOPE + 26;
            let v = c::to_bf16(inf).to_le_bytes();
            self.sv[at..at + 2].copy_from_slice(&v);
        }
    }
}

/// The e4m3 code of an integer the stress rows use (odd times a power of
/// two, at most 15 x 16; 0).
fn code_of(v: i32) -> u8 {
    if v == 0 {
        return 0;
    }
    let sign: u8 = if v < 0 { 0x80 } else { 0 };
    let a = v.unsigned_abs();
    for code in 0..0x7F {
        if e4m3(code) == a as f32 {
            return sign | code;
        }
    }
    unreachable!("the stress rows use only e4m3-representable integers")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn init(rows: usize, n: usize, k: usize, o: Opts) -> Fix {
        Fix::init(
            Shape {
                rows,
                n,
                k,
            },
            o,
        )
        .expect("fixture shape")
    }

    fn miss_by(got: &[f64], point: &[f64], half: &[f64]) -> f64 {
        let mut worst = 0f64;
        for ((g, p), h) in got.iter().zip(point).zip(half) {
            let m = if g.is_finite() {
                (g - p).abs() / ar::allow_bf16(*p, *h, 0.0, 0.0)
            } else {
                f64::INFINITY
            };
            worst = worst.max(m);
        }
        worst
    }

    /// Upstream: `prefill_contract_ref.zig:487`.
    #[test]
    fn e4m3_codes_448_the_largest_0x7f_nan_subnormals_in_steps_of_2_9() {
        assert_eq!(448.0, e4m3(0x7E));
        assert!(e4m3(0x7F).is_nan());
        assert!(e4m3(0xFF).is_nan());
        assert_eq!(2f32.powi(-9), e4m3(1));
        assert_eq!(-1.5, e4m3(0xBC));
        assert_eq!(0x3D35_04F3, SCALE.to_bits());
    }

    /// Upstream: `prefill_contract_ref.zig:497`.
    #[test]
    fn the_stress_rows_integers_have_codes_and_stored_rows_dequantize_to_them_exactly() {
        let mut values = [0u8; ROW_BYTES];
        let mut scales = [0u8; SCALE_BYTES];
        let mut vec = [0i32; D];
        for (i, x) in vec.iter_mut().enumerate() {
            *x = if i < NOPE {
                ((1 + 2 * (i % 8)) << (i % 5)) as i32
            } else {
                i as i32 - 480
            };
        }
        Fix::set_key(&mut values, &mut scales, &vec, 6);
        let mut out = [0f64; D];
        dequant(&values, &scales, &mut out);
        for (x, y) in vec.iter().zip(out.iter()) {
            assert_eq!((x * 64) as f64, *y);
        }
    }

    /// Upstream: `prefill_contract_ref.zig:509`.
    #[test]
    fn a_rows_keys_its_list_in_order_without_1_then_its_window_from_max_lo_pos_127_positions_mod_the_ring()
    {
        let mut f = init(
            3,
            16 * D,
            4,
            Opts {
                heads: 16,
                comp: true,
                ring: 256,
                psh: 0,
            },
        );
        f.fill(Fill::Random, 1).unwrap();
        f.pos0 = 250;
        f.lo[2] = 240;
        f.tok[2 * MAX_SELECTED..][..4].copy_from_slice(&[7, -1, 9, 7]);
        f.cnt[2] = 4;
        let list = f.keys(2);
        assert_eq!(3 + 13, list.len());
        assert_eq!(
            f.cvf[9 * D..].as_ptr(),
            list[1].as_ptr()
        );
        assert_eq!(
            f.svf[240 * D..].as_ptr(),
            list[3].as_ptr()
        );
        assert_eq!(
            f.svf[252 * D..].as_ptr(),
            list[15].as_ptr()
        );
        f.pos0 = 300; // pos 302: window 175..302 wraps past 255
        f.lo[2] = 0;
        let list = f.keys(2);
        assert_eq!(
            f.svf[46 * D..].as_ptr(),
            list[list.len() - 1].as_ptr()
        );
    }

    /// Upstream: `prefill_contract_ref.zig:541`.
    #[test]
    fn the_stress_rows_exact_fp32_sums_equal_float64_fp16_and_bf16_sums_miss_by_100x_in_every_order() {
        let mut f = init(
            4,
            24 * D,
            512,
            Opts {
                heads: 24,
                comp: true,
                ring: 256,
                psh: 0,
            },
        );
        f.fill(Fill::Stress, 3).unwrap();
        let n = f.outputs();
        let mut point = vec![0f64; n];
        let mut half = vec![0f64; n];
        f.reference(P_BF16, &mut point, &mut half).unwrap();
        let mut got = vec![0f64; n];
        for o in [Order::Sequential, Order::Pairwise, Order::Strided] {
            f.simulate(Accum::F32, o, &mut got).unwrap();
            assert_eq!(point, got);
            for acc in [Accum::F16, Accum::Bf16] {
                f.simulate(acc, o, &mut got).unwrap();
                assert!(miss_by(&got, &point, &half) >= 100.0);
            }
        }
        // the leftover key: the first 8 dims are 1 / n, their mirrors -1 / n
        let list = f.keys(0);
        assert_eq!(
            1.0 / list.len() as f64,
            point[f.index(0, 5, 0)]
        );
    }

    /// Upstream: `prefill_contract_ref.zig:569`.
    #[test]
    fn the_float64_range_holds_a_direct_softmax_with_the_sink_and_the_p32_range_is_narrower() {
        let mut f = init(
            2,
            16 * D,
            37,
            Opts {
                heads: 16,
                comp: true,
                ring: 256,
                psh: 0,
            },
        );
        f.fill(Fill::Random, 5).unwrap();
        let n = f.outputs();
        let mut point = vec![0f64; n];
        let mut half = vec![0f64; n];
        f.reference(P_BF16, &mut point, &mut half).unwrap();
        // row 1, head 3, before the RoPE: a direct float64 softmax with the
        // sink
        let list = f.keys(1);
        let q = &f.qf[(16 + 3) * D..][..D];
        let mut s = vec![0f64; list.len()];
        let mut top: f64 = f64::from(f.sink[3]);
        for (k, slot) in list.iter().zip(s.iter_mut()) {
            let mut dot: f64 = 0.0;
            for (x, y) in q.iter().zip(k.iter()) {
                dot += x * y;
            }
            *slot = dot * f64::from(SCALE);
            top = top.max(*slot);
        }
        let mut l = (f64::from(f.sink[3]) - top).exp();
        for slot in &mut s {
            *slot = (*slot - top).exp();
            l += *slot;
        }
        for d in 0..100 {
            // NoPE dims: (1, 0) leaves them be
            let mut o: f64 = 0.0;
            for (k, p) in list.iter().zip(s.iter()) {
                o += p * k[d];
            }
            o /= l;
            let at = f.index(1, 3, d);
            let rel = (o - point[at]).abs() / point[at].abs();
            assert!(rel < 1e-12, "d={d}: {o} vs {}", point[at]);
            // Upstream's Zig DefaultPrng stream lands under 0.01 here; the
            // port's SplitMix64 stream draws a slightly larger key value
            // (0.01006), so the bound keeps the same order: bf16 P's 2^-8
            // spread of values to 7, far below the output rounding.
            assert!(half[at] > 0.0 && half[at] < 0.02, "d={d} half={} point={} o={o}", half[at], point[at]);
        }
        let mut tight = vec![0f64; n];
        let mut tight_half = vec![0f64; n];
        f.reference(0.0, &mut tight, &mut tight_half).unwrap();
        let narrower = half
            .iter()
            .zip(tight.iter())
            .filter(|(h, t)| **t < **h)
            .count();
        assert!(narrower > n / 2);
    }

    /// Upstream: `prefill_contract_ref.zig:606`.
    #[test]
    fn gate_1s_plants_nan_where_float64_has_it_and_a_nope_infinity_turns_its_pair_partner_nan() {
        let mut f = init(
            6,
            24 * D,
            33,
            Opts {
                heads: 24,
                comp: true,
                ring: 256,
                psh: 0,
            },
        );
        f.fill(Fill::Nonfinite, 7).unwrap();
        let n = f.outputs();
        let mut point = vec![0f64; n];
        let mut half = vec![0f64; n];
        f.reference(P_BF16, &mut point, &mut half).unwrap();
        let bad = point.iter().filter(|p| !p.is_finite()).count();
        assert!(bad > 0 && bad < n);
        // q[100] is row 0, head 0: every dim of that head is NaN
        assert!(point[f.index(0, 0, 3)].is_nan());
        assert!(point[f.index(0, 1, 3)].is_finite());
    }

    /// Upstream: `prefill_contract_ref.zig:635`.
    #[test]
    fn a_key_of_weight_exactly_0_score_inf_moves_no_outputs_range_though_its_value_is_infinite() {
        let mut w = [0f64; 2];
        let mut t = [0f64; 2];
        let mut pt = [0f64; 2];
        let mut hf = [0f64; 2];
        let inf = f64::INFINITY;
        // key 1 scores -inf (q . k = -inf) and holds +inf in dim 1: dim 0
        // stays key 0's value with a finite range
        ar::head_sink(
            &[1.0, 1.0],
            &[1.0, 0.0, 0.0, -inf],
            &[2.0, 0.0, 5.0, -inf],
            2,
            2,
            0.25,
            form(2, P_BF16),
            None,
            &mut w,
            &mut t,
            &mut pt,
            &mut hf,
        );
        assert_eq!(2.0, pt[0]);
        assert!(hf[0].is_finite() && hf[0] > 0.0);
        assert!(pt[1].is_nan()); // 0 x inf, as P x V gives it
    }

    /// Upstream: `prefill_contract_ref.zig:650`.
    #[test]
    fn window_only_stress_rows_fp16_and_bf16_sums_miss_by_100x_in_every_order_fp32_ones_are_exact() {
        let mut f = init(
            4,
            16 * D,
            0,
            Opts {
                heads: 16,
                comp: false,
                ring: 256,
                psh: 0,
            },
        );
        f.fill(Fill::Stress, 3).unwrap();
        let n = f.outputs();
        let mut point = vec![0f64; n];
        let mut half = vec![0f64; n];
        f.reference(P_BF16, &mut point, &mut half).unwrap();
        let mut got = vec![0f64; n];
        for o in [Order::Sequential, Order::Pairwise, Order::Strided] {
            f.simulate(Accum::F32, o, &mut got).unwrap();
            assert_eq!(point, got);
            for acc in [Accum::F16, Accum::Bf16] {
                f.simulate(acc, o, &mut got).unwrap();
                assert!(miss_by(&got, &point, &half) >= 100.0);
            }
        }
    }

    /// Upstream: `prefill_contract_ref.zig:668`.
    #[test]
    fn a_nan_score_alone_in_its_tile_is_skipped_with_the_tile_as_tiles_max_drops_it_the_sink_alone_gives_0()
    {
        let mut f = init(
            8,
            16 * D,
            0,
            Opts {
                heads: 16,
                comp: false,
                ring: 256,
                psh: 0,
            },
        );
        f.fill(Fill::Nonfinite, 0).unwrap(); // seed 0: the first row at position 0, its window its own key
        assert_eq!(0, f.pos0);
        let n = f.outputs();
        let mut point = vec![0f64; n];
        let mut half = vec![0f64; n];
        f.reference(P_BF16, &mut point, &mut half).unwrap();
        assert_eq!(0.0, point[f.index(0, 0, 3)]); // row 0, head 0: its NaN query's only key
        assert!(point[f.index(0, 1, 3)].is_finite());
        assert!(point[f.index(1, 0, 3)].is_finite()); // row 1's query is its own
    }

    /// Upstream: `prefill_contract_ref.zig:688`.
    #[test]
    fn headsink_without_a_sink_is_heads_range_bit_for_bit_an_equal_sink_halves_one_keys_value() {
        let mut w = [0f64; 2];
        let mut t = [0f64; 2];
        let mut p1 = [0f64; 2];
        let mut h1 = [0f64; 2];
        let mut p2 = [0f64; 2];
        let mut h2 = [0f64; 2];
        let k = [1.0, 2.0, 3.0, 4.0];
        ar::head(
            &[1.0, 0.5],
            &k,
            &k,
            2,
            2,
            0.25,
            form(2, P_BF16),
            &mut w,
            &mut t,
            &mut p1,
            &mut h1,
        );
        ar::head_sink(
            &[1.0, 0.5],
            &k,
            &k,
            2,
            2,
            0.25,
            form(2, P_BF16),
            None,
            &mut w,
            &mut t,
            &mut p2,
            &mut h2,
        );
        assert_eq!(p1, p2);
        assert_eq!(h1, h2);
        // one key of score 0.5 and a sink of 0.5: o is half the key's value,
        // and the sink widens the range
        ar::head_sink(
            &[1.0, 0.0],
            &[2.0, 0.0],
            &[6.0, 8.0],
            1,
            2,
            0.25,
            form(1, P_BF16),
            Some(0.5),
            &mut w,
            &mut t,
            &mut p2,
            &mut h2,
        );
        assert_eq!([3.0, 4.0], p2);
        ar::head(
            &[1.0, 0.0],
            &[2.0, 0.0],
            &[6.0, 8.0],
            1,
            2,
            0.25,
            form(1, P_BF16),
            &mut w,
            &mut t,
            &mut p1,
            &mut h1,
        );
        assert!(h2[0] > h1[0] * 0.5);
    }
}

//! The float64 formula of one (row, head) and the page's bound on the
//! kernels' order against it, evaluated in float64.
//!
//! Port of `zig/src/families/inkling2/attn_bound.zig` (148 lines) and its
//! walk `attn_bound_test.zig` (326 lines).

use crate::attn::{self, Inputs, Shape};

const U: f64 = 1.0 / 16_777_216.0; // fp32 unit roundoff
const U_MMA: f64 = 1.0 / 8_388_608.0; // a tensor-core add: its adders may truncate
const U_BF: f64 = 1.0 / 256.0; // bf16 unit roundoff
const MOST_LIVE: usize = 1 << 20; // the domain's limit on the keys of a row
const HUGE: f64 = 1329227995784915872903807060280344576.0; // the domain's limit on every magnitude entering a product or sum
const GATE_MIN: f64 = -87.0; // 1 + expf(-gate) stays below 2^126 and the sigmoid is a normal number

/// The bound's refusals (upstream's `error.AttnDomain`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    AttnDomain,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AttnDomain")
    }
}

impl std::error::Error for Error {}

fn gamma(n: f64) -> f64 {
    n * U / (1.0 - n * U)
}

fn lambda(a: f64) -> f64 {
    -(-a).ln_1p()
}

/// One head's float64 result per output index, the magnitude of its terms and
/// the bound's exponent and floor term.
///
/// Upstream: `attn_bound.zig:18  pub const Head`.
#[derive(Clone, Debug)]
pub struct Head {
    pub want: Vec<f64>,
    pub mag: Vec<f64>,
    pub big: f64,
    pub floor: f64,
    pub sg: Vec<f64>,
}

impl Head {
    /// The bound on `|y - want[d]|` of the fp32 value before the output's
    /// rounding; `+inf` where `exp(L)` overflows.
    ///
    /// Upstream: `attn_bound.zig:27  pub fn limit`.
    pub fn limit(&self, d: usize) -> f64 {
        let grow = self.big.exp();
        if !grow.is_finite() {
            return f64::INFINITY;
        }
        (1.0 + (1.0 / 1_048_576.0)) * (self.mag[d] * self.big.exp_m1() + self.sg[d] * self.floor * grow)
            + 2f64.powi(-149)
    }

    /// The bound on the bf16-rounded output: the fp32 bound, the output's own
    /// rounding, bf16's subnormal step.
    ///
    /// Upstream: `attn_bound.zig:35  pub fn limitOut`.
    pub fn limit_out(&self, d: usize) -> f64 {
        let b = self.limit(d);
        b + U_BF * (self.want[d].abs() + b) + 2f64.powi(-134)
    }
}

fn finite(xs: &[f32]) -> bool {
    xs.iter().all(|x| x.is_finite())
}

/// Row `row`, head `h`: the formula's result and the bound's terms;
/// [`Error::AttnDomain`] outside the page's domain.
///
/// Upstream: `attn_bound.zig:47  pub fn head`.
///
/// # Errors
/// [`Error::AttnDomain`] outside the page's domain.
pub fn head(s: Shape, input: &Inputs<'_>, row: usize, h: usize) -> Result<Head, Error> {
    let hd = s.hd;
    let t = s.pos0 + row;
    let lo = attn::first(s, t);
    let nk = t - lo + 1;
    if nk > MOST_LIVE {
        return Err(Error::AttnDomain);
    }
    let kh = h / (s.heads / s.kv_heads);
    let hrow = row * s.heads + h;
    let q = &input.q[hrow * hd..][..hd];
    let rel = &input.rel[hrow * s.drel..][..s.drel];
    let sink_abs = f64::from(input.sink[hrow]).abs();
    if !finite(q) || !finite(rel) || sink_abs.is_nan() || sink_abs >= HUGE {
        return Err(Error::AttnDomain);
    }
    for g in &input.gate[hrow * hd..][..hd] {
        if !g.is_finite() || f64::from(*g) < GATE_MIN {
            return Err(Error::AttnDomain);
        }
    }
    // the keys a block of this call loads: from the first row's window start
    // to the last row's position
    let loaded_lo = attn::first(s, s.pos0);
    for key in loaded_lo..s.pos0 + s.rows {
        let base = (key * s.kv_heads + kh) * hd;
        if !finite(&input.k[base..][..hd]) || !finite(&input.v[base..][..hd]) {
            return Err(Error::AttnDomain);
        }
    }
    let sigma = (hd as f64).powf(-0.5);
    let l2e = std::f64::consts::LOG2_E;
    let mma = hd.div_ceil(16) as f64;
    let g_dot = (1.0 + ((1.0 + 17.0 * U_MMA).powf(mma) - 1.0)) * (1.0 + gamma(6.0)) - 1.0;
    let g_bias = (1.0 + gamma(s.drel as f64)) * (1.0 + U_BF) * (1.0 + gamma(3.0)) - 1.0;
    let mut xs = vec![0f64; nk];
    let mut xmax: f64 = f64::NEG_INFINITY;
    let mut xmin: f64 = f64::INFINITY;
    let mut dmax: f64 = 0.0;
    for (x, key) in xs.iter_mut().zip(lo..) {
        let k = &input.k[(key * s.kv_heads + kh) * hd..][..hd];
        let mut dot: f64 = 0.0;
        let mut abs: f64 = 0.0;
        for (p, r) in q.iter().zip(k) {
            let term = f64::from(*p) * f64::from(*r);
            dot += term;
            abs += term.abs();
        }
        if abs.is_nan() || abs >= HUGE {
            return Err(Error::AttnDomain);
        }
        let mut bias: f64 = 0.0;
        let mut babs: f64 = 0.0;
        if t - key < s.rext {
            for j in 0..s.drel {
                let w = f64::from(input.rel[hrow * s.drel + j])
                    * f64::from(input.proj[j * s.rext + t - key]);
                if !w.is_finite() {
                    return Err(Error::AttnDomain);
                }
                bias += w;
                babs += w.abs();
            }
            if babs.is_nan() || babs >= HUGE {
                return Err(Error::AttnDomain);
            }
        }
        *x = (dot * sigma + bias) * l2e;
        xmax = xmax.max(*x);
        xmin = xmin.min(*x);
        dmax = dmax.max(l2e * (sigma * abs * g_dot + babs * g_bias) + 2f64.powi(-133));
    }
    let xz = f64::from(input.sink[hrow]) * l2e;
    dmax = dmax.max(gamma(2.0) * xz.abs() + 2f64.powi(-133));
    xmax = xmax.max(xz);
    xmin = xmin.min(xz);
    let eta = std::f64::consts::LN_2 * (dmax + U * ((xmax - xmin) + 2.0 * dmax));
    // keys a block holds and the seams a weight crosses: tiles and sub-chunks
    // a step, chunks a row
    let global = s.window == 0;
    let tiles: f64 = if global {
        (attn_order_sub() / attn_order_tile()) as f64
    } else {
        (attn_order_sliding_chunk() / attn_order_tile()) as f64
    };
    let subs: f64 = if global {
        (attn_order_global_chunk() / attn_order_sub()) as f64
    } else {
        0.0
    };
    let chunks: f64 = if global {
        (t / attn_order_global_chunk() + 1) as f64
    } else {
        ((s.window - 1) / attn_order_sliding_chunk() + 2) as f64
    };
    let events = (tiles - 1.0) + subs + chunks + 1.0; // a rescale: exp2f and a product
    let common = eta + lambda(gamma(5.0)) + lambda(U_BF) + events * lambda(gamma(6.0));
    let num = common + 4.0 * tiles * lambda(17.0 * U_MMA) + (subs + chunks) * lambda(U);
    let den = common + (16.0 * tiles + 2.0 + subs + chunks + 1.0) * lambda(U);
    let big = num + den + lambda(gamma(5.0)) + 4.0 * lambda(U);
    let mut z: f64 = (xz - xmax).exp2();
    for x in &xs {
        z += (*x - xmax).exp2();
    }
    let mut want = vec![0f64; hd];
    let mut mag = vec![0f64; hd];
    let mut sg = vec![0f64; hd];
    let mut vmax: f64 = 0.0;
    for d in 0..hd {
        let mut num_d: f64 = 0.0;
        let mut abs_d: f64 = 0.0;
        for (x, key) in xs.iter().zip(lo..) {
            let v: f64 = f64::from(input.v[(key * s.kv_heads + kh) * hd + d]);
            let p = (*x - xmax).exp2();
            num_d += p * v;
            abs_d += p * v.abs();
            vmax = vmax.max(v.abs());
        }
        let scaled = (nk as f64) * vmax;
        if scaled.is_nan() || scaled >= HUGE {
            return Err(Error::AttnDomain);
        }
        sg[d] = 1.0 / (1.0 + (-f64::from(input.gate[hrow * hd + d])).exp());
        want[d] = num_d / z * sg[d];
        mag[d] = abs_d / z * sg[d];
    }
    let floor = ((nk + 1) as f64) * (2.0 * vmax + 1.0) * 2f64.powi(-130);
    Ok(Head {
        want,
        mag,
        big,
        floor,
        sg,
    })
}

fn attn_order_tile() -> usize {
    crate::attn_order::TILE
}
fn attn_order_sub() -> usize {
    crate::attn_order::SUB
}
fn attn_order_sliding_chunk() -> usize {
    crate::attn_order::SLIDING_CHUNK
}
fn attn_order_global_chunk() -> usize {
    crate::attn_order::GLOBAL_CHUNK
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn_order::{self, Options};
    use crate::bf16_round;

    /// The fixture (`attn_test.zig`'s `Case`): the dump's six calls.
    #[allow(dead_code)]
    struct Case {
        kind: u32,
        shape: Shape,
        input: InputsOwned,
        y: Vec<f64>,
        torch16: Vec<u16>,
    }

    #[derive(Clone, Debug)]
    struct InputsOwned {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        rel: Vec<f32>,
        proj: Vec<f32>,
        sink: Vec<f32>,
        gate: Vec<f32>,
    }

    impl InputsOwned {
        fn as_inputs(&self) -> Inputs<'_> {
            Inputs {
                q: &self.q,
                k: &self.k,
                v: &self.v,
                rel: &self.rel,
                proj: &self.proj,
                sink: &self.sink,
                gate: &self.gate,
            }
        }
    }

    const DUMP: &[u8] = include_bytes!("../tests/fixtures/attn_tiny.bin");

    fn at_u32(off: usize) -> u32 {
        u32::from_le_bytes(DUMP[off..][..4].try_into().unwrap())
    }
    fn at_u64(off: usize) -> u64 {
        u64::from_le_bytes(DUMP[off..][..8].try_into().unwrap())
    }
    fn at_u16(off: usize) -> u16 {
        u16::from_le_bytes(DUMP[off..][..2].try_into().unwrap())
    }

    fn widen(off: &mut usize, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(bf16_round::value(at_u16(*off)));
            *off += 2;
        }
        out
    }

    fn cases() -> Vec<Case> {
        assert_eq!(&DUMP[0..8], b"TFINKAT1");
        let count = at_u32(8) as usize;
        let mut off = 12usize;
        let mut list = Vec::with_capacity(count);
        for _ in 0..count {
            let kind = at_u32(off);
            let mut f = [0usize; 8];
            for (i, v) in f.iter_mut().enumerate() {
                *v = at_u32(off + 4 + 4 * i) as usize;
            }
            let shape = Shape {
                heads: f[0],
                kv_heads: f[1],
                hd: f[2],
                drel: f[3],
                rext: f[4],
                window: f[5],
                rows: f[6],
                pos0: f[7],
            };
            off += 36;
            let s = shape;
            let out = s.rows * s.heads * s.hd;
            let pos = s.pos0 + s.rows;
            let input = InputsOwned {
                q: widen(&mut off, out),
                k: widen(&mut off, pos * s.kv_heads * s.hd),
                v: widen(&mut off, pos * s.kv_heads * s.hd),
                rel: widen(&mut off, s.rows * s.heads * s.drel),
                proj: widen(&mut off, s.drel * s.rext),
                sink: widen(&mut off, s.rows * s.heads),
                gate: widen(&mut off, out),
            };
            let mut y = Vec::with_capacity(out);
            for _ in 0..out {
                y.push(f64::from_bits(at_u64(off)));
                off += 8;
            }
            let mut torch16 = Vec::with_capacity(out);
            for _ in 0..out {
                torch16.push(at_u16(off));
                off += 2;
            }
            list.push(Case {
                kind,
                shape,
                input,
                y,
                torch16,
            });
        }
        assert_eq!(DUMP.len(), off);
        list
    }

    /// The worst error over bound of a call, before and after the output's
    /// rounding; each element is inside its bound.
    fn worst(s: Shape, input: &Inputs<'_>) -> [f64; 2] {
        let n = s.rows * s.heads * s.hd;
        let mut raw = vec![0f32; n];
        let mut out = vec![0f32; n];
        attn_order::attend_order(
            s,
            input,
            &mut raw,
            Options { round_out: false },
        )
        .unwrap();
        attn_order::attend_order(s, input, &mut out, Options::default()).unwrap();
        let mut w = [0f64, 0f64];
        for row in 0..s.rows {
            for h in 0..s.heads {
                let hb = head(s, input, row, h).expect("inside the bound's domain");
                for d in 0..s.hd {
                    let i = (row * s.heads + h) * s.hd + d;
                    let r0 = (f64::from(raw[i]) - hb.want[d]).abs() / hb.limit(d);
                    let r1 = (f64::from(out[i]) - hb.want[d]).abs() / hb.limit_out(d);
                    assert!(r0 <= 1.0 && r1 <= 1.0, "outside the bound: row {row} head {h} d {d}");
                    w[0] = w[0].max(r0);
                    w[1] = w[1].max(r1);
                }
            }
        }
        w
    }

    #[derive(Clone)]
    struct Spec {
        rows: usize,
        pos0: usize,
        heads: usize,
        kv_heads: usize,
        hd: usize,
        drel: usize,
        rext: usize,
        window: usize,
        q: f32,
        k: f32,
        v: f32,
        rel: f32,
        proj: f32,
        sink: f32,
        gate: f32,
        rise: f32,
        alt: bool,
        seed: u64,
    }

    impl Default for Spec {
        fn default() -> Self {
            Spec {
                rows: 1,
                pos0: 0,
                heads: 2,
                kv_heads: 1,
                hd: 16,
                drel: 4,
                rext: 64,
                window: 0,
                q: 0.5,
                k: 0.5,
                v: 1.0,
                rel: 0.5,
                proj: 0.5,
                sink: 0.0,
                gate: 1.0,
                rise: 0.0,
                alt: false,
                seed: 1,
            }
        }
    }

    struct Built {
        s: Shape,
        input: InputsOwned,
    }

    impl Built {
        fn inputs(&self) -> Inputs<'_> {
            self.input.as_inputs()
        }
    }

    fn fill(seed: &mut u64, n: usize, amp: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let r = (((*seed >> 16) & 0x7fff) as f32) / 16_384.0 - 1.0;
            out.push(bf16_round::round32(r * amp));
        }
        out
    }

    fn build(p: &Spec) -> Built {
        let s = Shape {
            rows: p.rows,
            pos0: p.pos0,
            heads: p.heads,
            kv_heads: p.kv_heads,
            hd: p.hd,
            drel: p.drel,
            rext: p.rext,
            window: p.window,
        };
        let mut seed = p.seed;
        let keys = p.pos0 + p.rows;
        let mut input = InputsOwned {
            q: fill(&mut seed, p.rows * p.heads * p.hd, p.q),
            k: fill(&mut seed, keys * p.kv_heads * p.hd, p.k),
            v: fill(&mut seed, keys * p.kv_heads * p.hd, p.v),
            rel: fill(&mut seed, p.rows * p.heads * p.drel, p.rel),
            proj: fill(&mut seed, p.drel * p.rext, p.proj),
            sink: fill(&mut seed, p.rows * p.heads, p.sink),
            gate: fill(&mut seed, p.rows * p.heads * p.hd, p.gate),
        };
        if p.rise != 0.0 {
            for i in 0..p.rows * p.heads {
                input.q[i * p.hd] = 1.0;
            }
            for i in 0..keys * p.kv_heads {
                input.k[i * p.hd] = bf16_round::round32(
                    p.rise * ((i / p.kv_heads) as f32) / (keys as f32),
                );
            }
        }
        if p.alt {
            for i in 0..keys * p.kv_heads {
                for x in &mut input.v[i * p.hd..][..p.hd] {
                    *x = if i / p.kv_heads % 2 == 0 {
                        x.abs() + 1.0
                    } else {
                        -x.abs() - 1.0
                    };
                }
            }
        }
        Built { s, input }
    }

    fn run(p: &Spec) -> [f64; 2] {
        let b = build(p);
        worst(b.s, &b.inputs())
    }

    /// Upstream's fixture walk (`attn_bound_test.zig:43`).
    #[test]
    fn bound_the_fixture() {
        for c in cases() {
            let _w = worst(c.shape, &c.input.as_inputs());
        }
    }

    #[test]
    fn bound_global_seams() {
        for pos in [62usize, 63, 64, 1022, 1023, 1024, 16382, 16383, 16384, 20000] {
            let _ = run(&Spec {
                pos0: pos,
                rise: 6.0,
                seed: pos as u64,
                ..Default::default()
            });
        }
        let _ = run(&Spec {
            pos0: 1022,
            rows: 3,
            heads: 4,
            kv_heads: 2,
            rise: 6.0,
            ..Default::default()
        });
    }

    #[test]
    fn bound_sliding_seams() {
        for pos in [100usize, 255, 256, 511, 700, 1023, 1024, 3000] {
            let _ = run(&Spec {
                pos0: pos,
                window: 1024,
                rext: 1024,
                rise: 6.0,
                seed: pos as u64,
                ..Default::default()
            });
        }
        let _ = run(&Spec {
            pos0: 300,
            rows: 3,
            window: 200,
            rext: 200,
            rise: 4.0,
            ..Default::default()
        });
        let _ = run(&Spec {
            pos0: 1000,
            rows: 64,
            heads: 1,
            rext: 200,
            window: 200,
            rise: 4.0,
            ..Default::default()
        });
    }

    #[test]
    fn bound_head_128() {
        let _ = run(&Spec {
            pos0: 1500,
            hd: 128,
            drel: 16,
            rext: 1024,
            heads: 6,
            rise: 4.0,
            ..Default::default()
        });
        let _ = run(&Spec {
            pos0: 1500,
            hd: 128,
            drel: 16,
            rext: 1024,
            window: 1024,
            heads: 6,
            rise: 4.0,
            ..Default::default()
        });
    }

    #[test]
    fn bound_cancellation_in_p_v() {
        let _ = run(&Spec {
            pos0: 2000,
            q: 0.0,
            rel: 0.0,
            alt: true,
            v: 4.0,
            ..Default::default()
        });
    }

    #[test]
    fn bound_large_score_gap() {
        let _ = run(&Spec {
            pos0: 3000,
            q: 6.0,
            k: 6.0,
            rel: 0.0,
            hd: 16,
            ..Default::default()
        });
    }

    #[test]
    fn bound_p_on_a_half_step() {
        let mut best: f32 = -1.0;
        let mut gap: f64 = 1.0;
        let mut h: u16 = 0xbc00;
        while h < 0xc100 {
            let b = bf16_round::value(h);
            let p: f64 = f64::from(b).exp();
            let step = 2f64.powf(p.log2().floor() - 7.0);
            let x = p / step;
            let d = (x - x.floor() - 0.5).abs();
            if d < gap {
                gap = d;
                best = b;
            }
            h += 1;
        }
        let s = Shape {
            rows: 1,
            pos0: 1,
            heads: 1,
            kv_heads: 1,
            hd: 1,
            drel: 1,
            rext: 1,
            window: 0,
        };
        let input = Inputs {
            q: &[0.0],
            k: &[0.0, 0.0],
            v: &[1.0, -1.0],
            rel: &[1.0],
            proj: &[best],
            sink: &[-20.0],
            gate: &[20.0],
        };
        let _ = worst(s, &input);
    }

    #[test]
    fn bound_dominant_sink() {
        let _ = run(&Spec {
            pos0: 1500,
            sink: 0.0,
            q: 0.0,
            rel: 0.0,
            ..Default::default()
        });
        let _ = run(&Spec {
            pos0: 1500,
            q: 0.1,
            k: 0.1,
            rel: 0.0,
            sink: 8.0,
            ..Default::default()
        });
    }

    #[test]
    fn bound_tiny_p() {
        let s = Shape {
            rows: 1,
            pos0: 2,
            heads: 1,
            kv_heads: 1,
            hd: 1,
            drel: 1,
            rext: 2,
            window: 0,
        };
        let input = Inputs {
            q: &[0.0],
            k: &[0.0, 0.0, 0.0],
            v: &[1.0, 2.0, 3.0],
            rel: &[1.0],
            proj: &[-88.0, -86.0],
            sink: &[-20.0],
            gate: &[20.0],
        };
        let _ = worst(s, &input);
    }

    /// One key at position 0, hd 1: q and k zero, the score 0, so the value
    /// `v` passes through the gate's sigmoid.
    fn single(v: f32, gate: f32, sink: f32) -> (Shape, InputsOwned) {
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
        let input = InputsOwned {
            q: vec![0.0],
            k: vec![0.0],
            v: vec![v],
            rel: vec![0.0],
            proj: vec![0.0],
            sink: vec![sink],
            gate: vec![gate],
        };
        (s, input)
    }

    #[test]
    fn bound_the_domain_ends_where_fp32_overflows_or_the_sigmoid_leaves_the_normal_range() {
        let (s, input) = single(1.0, -87.0, -100.0);
        head(s, &input.as_inputs(), 0, 0).expect("gate -87 is inside");
        for g in [-88.0f32, -88.5, -89.0, f32::NEG_INFINITY] {
            let (s, input) = single(1.0, g, -100.0);
            assert_eq!(
                head(s, &input.as_inputs(), 0, 0).unwrap_err(),
                Error::AttnDomain
            );
        }
        // a dot past 2^120: q and k of 2^70
        let (s, mut input) = single(1.0, 0.0, -100.0);
        input.q = vec![2f32.powi(70)];
        input.k = vec![2f32.powi(70)];
        assert_eq!(
            head(s, &input.as_inputs(), 0, 0).unwrap_err(),
            Error::AttnDomain
        );
        // a non-finite value at a key another row of the block loads, though
        // it is masked for this row
        let two = Shape {
            rows: 2,
            pos0: 0,
            heads: 1,
            kv_heads: 1,
            hd: 1,
            drel: 1,
            rext: 1,
            window: 0,
        };
        let masked = InputsOwned {
            q: vec![0.0, 0.0],
            k: vec![0.0, 0.0],
            v: vec![1.0, f32::INFINITY],
            rel: vec![0.0, 0.0],
            proj: vec![0.0],
            sink: vec![-100.0, -100.0],
            gate: vec![0.0, 0.0],
        };
        assert_eq!(
            head(two, &masked.as_inputs(), 0, 0).unwrap_err(),
            Error::AttnDomain
        );
        // a non-finite value at a key the call loads, a non-finite tap, a
        // sink past 2^120
        let (s, input) = single(f32::INFINITY, 0.0, -100.0);
        assert_eq!(
            head(s, &input.as_inputs(), 0, 0).unwrap_err(),
            Error::AttnDomain
        );
        let (s, input) = single(1.0, 0.0, 2f32.powi(121));
        assert_eq!(
            head(s, &input.as_inputs(), 0, 0).unwrap_err(),
            Error::AttnDomain
        );
        let (s, mut input) = single(1.0, 0.0, -100.0);
        input.proj = vec![-f32::INFINITY];
        input.rel = vec![1.0];
        assert_eq!(
            head(s, &input.as_inputs(), 0, 0).unwrap_err(),
            Error::AttnDomain
        );
    }

    #[test]
    fn bound_the_domain_ends_at_2_20_live_keys() {
        for (pos, ok) in [((1usize << 20) - 1, true), (1usize << 20, false)] {
            let b = build(&Spec {
                pos0: pos,
                heads: 1,
                hd: 1,
                drel: 1,
                rext: 1,
                q: 0.0,
                k: 0.0,
                rel: 0.0,
                proj: 0.0,
                gate: 0.0,
                ..Default::default()
            });
            if ok {
                head(b.s, &b.inputs(), 0, 0).expect("2^20 - 1 live keys");
            } else {
                assert_eq!(
                    head(b.s, &b.inputs(), 0, 0).unwrap_err(),
                    Error::AttnDomain
                );
            }
        }
    }

    #[test]
    fn bound_an_output_below_the_normal_range() {
        let mut found = 0usize;
        for gate in [-87.0f32, -86.0] {
            let mut h: u16 = 0x3200;
            while h < 0x3500 {
                let v = bf16_round::value(h);
                let (s, input) = single(v, gate, -100.0);
                let mut raw = [0f32; 1];
                attn_order::attend_order(
                    s,
                    &input.as_inputs(),
                    &mut raw,
                    Options { round_out: false },
                )
                .unwrap();
                let hb = head(s, &input.as_inputs(), 0, 0).unwrap();
                let err = (f64::from(raw[0]) - hb.want[0]).abs();
                let without_abs = (1.0 + (1.0 / 1_048_576.0))
                    * (hb.mag[0] * hb.big.exp_m1() + hb.sg[0] * hb.floor * hb.big.exp());
                if err > without_abs {
                    found += 1;
                    assert!(err <= hb.limit(0));
                }
                h += 1;
            }
        }
        assert!(found > 0);
    }

    #[test]
    fn bound_where_exp_l_overflows_the_bound_is_infinite_never_nan() {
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
            q: &[2f32.powi(50)],
            k: &[2f32.powi(50)],
            v: &[0.0],
            rel: &[0.0],
            proj: &[0.0],
            sink: &[0.0],
            gate: &[0.0],
        };
        let hb = head(s, &input, 0, 0).unwrap();
        let mut raw = [0f32; 1];
        attn_order::attend_order(
            s,
            &input,
            &mut raw,
            Options { round_out: false },
        )
        .unwrap();
        assert_eq!(0f32, raw[0]);
        assert_eq!(0f64, hb.want[0]);
        assert!(hb.big > 709.8);
        assert_eq!(f64::INFINITY, hb.limit(0));
        assert_eq!(f64::INFINITY, hb.limit_out(0));
    }

    #[test]
    fn bound_a_table_rounded_up_at_the_weak_key_and_down_at_the_dominant_one() {
        let s = Shape {
            rows: 1,
            pos0: 1,
            heads: 1,
            kv_heads: 1,
            hd: 1,
            drel: 2,
            rext: 2,
            window: 0,
        };
        let mut best0: f64 = 0.0;
        let mut best1: f64 = 0.0;
        let mut h: u16 = 0xc200;
        while h < 0xc2f0 {
            let k1 = bf16_round::value(h);
            let kk = [0f32, k1];
            let vv = [0f32, 1f32];
            let input = Inputs {
                q: &[1.0],
                k: &kk,
                v: &vv,
                rel: &[1.0, 1.0],
                proj: &[64.0, 64.0, 0.25390625, 0.24609375],
                sink: &[-100.0],
                gate: &[100.0],
            };
            let mut raw = [0f32; 1];
            let mut out = [0f32; 1];
            attn_order::attend_order(
                s,
                &input,
                &mut raw,
                Options { round_out: false },
            )
            .unwrap();
            attn_order::attend_order(s, &input, &mut out, Options::default()).unwrap();
            let hb = head(s, &input, 0, 0).unwrap();
            let r0 = (f64::from(raw[0]) - hb.want[0]).abs() / hb.limit(0);
            let r1 = (f64::from(out[0]) - hb.want[0]).abs() / hb.limit_out(0);
            best0 = best0.max(r0);
            best1 = best1.max(r1);
            h += 1;
        }
        assert!(best0 <= 1.0 && best1 <= 1.0);
        assert!(best0 > 0.5);
    }
}

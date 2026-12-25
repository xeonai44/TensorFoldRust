//! MLX affine-quantized projections for the contract: synthetic weights and rows,
//! float64 reference, simulated sums.
//!
//! Port of `zig/src/core/contract/affine.zig` (452 lines). Host inputs are
//! owned `Vec`s; the float64 reference and simulation partition outputs across
//! [`crate::contract::reference_threads`] jobs exactly as upstream does.

use crate::contract::rows::{self, Fill, Order};
use crate::contract::reference_threads::{self, Job, Mode};
use crate::contract::{from_bf16, to_bf16, Accum, Shape};
use crate::test_rng::Rng;

/// A formula a kernel computes: MLX's per-group `s*sum(q x) + b*sum(x)`, or each weight `s*q + b` first.
///
/// Upstream: `affine.zig:8  pub const Form`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Factored,
    Dequantized,
}

/// The affine fixture's refusals (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    GroupSplitsRow,
    StressPastFp32,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::GroupSplitsRow => "GroupSplitsRow",
            Error::StressPastFp32 => "StressPastFp32",
        })
    }
}

impl std::error::Error for Error {}

/// Host inputs of `y = x W^T`: `x` [rows, k] bf16, `codes` [n, k], scales and
/// biases [n, k / group] bf16.
///
/// Upstream: `affine.zig:11  pub const Affine`.
pub struct Affine {
    pub shape: Shape,
    pub bits: u8,
    pub group: usize,
    pub form: Form,
    /// What the kernel adds to each code before its sums (`affine_mm`'s 4-bit codes enter as q + 128): the sums' size.
    pub off: f64,
    pub x: Vec<u16>,
    pub codes: Vec<u8>,
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
}

impl Affine {
    /// Upstream: `affine.zig:21  pub fn init(a, shape, bits, group)`.
    pub fn init(shape: Shape, bits: u8, group: usize) -> Result<Affine, Error> {
        if group == 0 || shape.k % group != 0 {
            return Err(Error::GroupSplitsRow);
        }
        let scales_len = shape.n * (shape.k / group);
        Ok(Affine {
            shape,
            bits,
            group,
            form: Form::Factored,
            off: 0.0,
            x: vec![0; shape.rows * shape.k],
            codes: vec![0; shape.n * shape.k],
            scales: vec![0; scales_len],
            biases: vec![0; scales_len],
        })
    }

    /// Upstream: `affine.zig:34  pub fn outputs`.
    pub fn outputs(&self) -> usize {
        self.shape.rows * self.shape.n
    }

    /// Upstream: `affine.zig:38  pub fn fill`.
    pub fn fill(&mut self, mode: Fill, seed: u64) -> Result<(), Error> {
        let mut rng = Rng::new(seed);
        let top: u32 = 1u32 << self.bits;
        for q in &mut self.codes {
            *q = rng.less_than(top) as u8;
        }
        for s in &mut self.scales {
            *s = to_bf16(rng.float32() * 0.02 + 0.001);
        }
        for b in &mut self.biases {
            *b = to_bf16((rng.float32() - 0.66) * 0.15);
        }
        for (i, v) in self.x.iter_mut().enumerate() {
            *v = if i % 29 == 0 {
                0
            } else {
                to_bf16(rng.float32() * 4.0 - 2.0)
            };
        }
        match mode {
            Fill::Random => Ok(()),
            Fill::Nonfinite => {
                let k = self.shape.k;
                let at = [[0usize, k / 3], [1, k / 2], [2, k - 1], [3, 0], [3, k - 1]];
                let put = [
                    to_bf16(f32::NAN),
                    to_bf16(f32::INFINITY),
                    to_bf16(f32::NEG_INFINITY),
                    to_bf16(f32::INFINITY),
                    to_bf16(f32::NEG_INFINITY),
                ];
                for (p, v) in at.into_iter().zip(put) {
                    if p[0] < self.shape.rows {
                        self.x[p[0] * k + p[1]] = v;
                    }
                }
                Ok(())
            }
            Fill::Stress => self.stress(&mut rng),
        }
    }

    /// Gate 4's inputs: s 1, b -2^(bits-1); the second half mirrors the first, w negated and 8 inputs nudged by one.
    ///
    /// Upstream: `affine.zig:59  fn stress`.
    fn stress(&mut self, rng: &mut Rng) -> Result<(), Error> {
        let k = self.shape.k;
        let h = k / 2;
        let half: u64 = 1u64 << (self.bits - 1);
        let top: u64 = 2 * half + self.off as u64;
        let xmax: u64 = 255u64.min(((1u64 << 24) - 1) / (top * k as u64));
        if xmax == 0 {
            return Err(Error::StressPastFp32);
        }
        for s in &mut self.scales {
            *s = to_bf16(1.0);
        }
        let bias = to_bf16(-(half as f32));
        self.biases.fill(bias);
        for j in 0..self.shape.n {
            for i in 0..h {
                let q = half + 1 + rng.less_than((half - 1) as u32) as u64;
                self.codes[j * k + i] = q as u8;
                self.codes[j * k + h + i] = (2 * half - q) as u8;
            }
        }
        for r in 0..self.shape.rows {
            for i in 0..h {
                let v = 1 + rng.less_than(xmax as u32) as u64;
                self.x[r * k + i] = to_bf16(v as f32);
                self.x[r * k + h + i] = to_bf16((v + u64::from(i < 8)) as f32);
            }
            if k % 2 == 1 {
                self.x[r * k + k - 1] = 0;
            }
        }
        Ok(())
    }

    /// The codes as MLX packs them: a little-endian bit stream, k * bits / 32 words a row.
    ///
    /// Upstream: `affine.zig:89  pub fn words`.
    pub fn words(&self, out: &mut [u32]) {
        if self.bits == 4 && self.codes.len() == out.len() * 8 {
            pack_words4(&self.codes, out);
            return;
        }
        out.fill(0);
        for (i, &q) in self.codes.iter().enumerate() {
            for b in 0..self.bits as usize {
                if (q >> b) & 1 != 0 {
                    let at = i * self.bits as usize + b;
                    out[at / 32] |= 1u32 << (at % 32);
                }
            }
        }
    }

    fn xv(&self, r: usize, i: usize) -> f64 {
        f64::from(from_bf16(self.x[r * self.shape.k + i]))
    }

    fn sb(&self, j: usize, g: usize) -> [f64; 2] {
        let at = j * (self.shape.k / self.group) + g;
        [
            f64::from(from_bf16(self.scales[at])),
            f64::from(from_bf16(self.biases[at])),
        ]
    }

    /// Output `(r, j)` in float64 by the kernel's form, and the magnitude of the terms its sums add.
    ///
    /// Upstream: `affine.zig:122  pub fn one`.
    pub fn one(&self, r: usize, j: usize) -> [f64; 2] {
        self.one_with_row(r, j, None)
    }

    fn one_with_row(&self, r: usize, j: usize, row_x: Option<&[f64]>) -> [f64; 2] {
        let k = self.shape.k;
        let mut y: f64 = 0.0;
        let mut mag: f64 = 0.0;
        for g in 0..k / self.group {
            let p = self.sb(j, g);
            let mut qx: f64 = 0.0;
            let mut xs: f64 = 0.0;
            let mut qa: f64 = 0.0;
            let mut xa: f64 = 0.0;
            for i in g * self.group..(g + 1) * self.group {
                let x = match row_x {
                    Some(rx) => rx[i],
                    None => self.xv(r, i),
                };
                let q = f64::from(self.codes[j * k + i]);
                match self.form {
                    Form::Factored => {
                        qx += q * x;
                        xs += x;
                    }
                    Form::Dequantized => qx += (p[0] * q + p[1]) * x,
                }
                qa += ((q + self.off) * x).abs();
                xa += x.abs();
            }
            y += match self.form {
                Form::Factored => p[0] * qx + p[1] * xs,
                Form::Dequantized => qx,
            };
            mag += p[0].abs() * qa + (p[1] - self.off * p[0]).abs() * xa;
        }
        [y, mag]
    }

    /// Upstream: `affine.zig:151  pub fn reference`.
    pub fn reference(&self, want: &mut [f64], mag: &mut [f64]) {
        self.reference_parallel(want, mag, reference_threads::MAXIMUM, Mode::Normal);
    }

    fn reference_parallel(
        &self,
        want: &mut [f64],
        mag: &mut [f64],
        requested: usize,
        mode: Mode,
    ) {
        let jobs_count = reference_threads::count(requested, self.outputs());
        if jobs_count == 0 {
            return;
        }
        let total = self.outputs();
        let mut want_rest = want;
        let mut mag_rest = mag;
        let mut jobs = Vec::with_capacity(jobs_count);
        for worker in 0..jobs_count {
            let lo = worker * total / jobs_count;
            let hi = (worker + 1) * total / jobs_count;
            let (w_chunk, w_tail) = want_rest.split_at_mut(hi - lo);
            want_rest = w_tail;
            let (m_chunk, m_tail) = mag_rest.split_at_mut(hi - lo);
            mag_rest = m_tail;
            jobs.push(ReferenceJob {
                f: self,
                first: lo,
                end: hi,
                want: w_chunk,
                mag: m_chunk,
            });
        }
        reference_threads::run(&mut jobs, mode);
    }

    /// Upstream: `affine.zig:164  pub fn referenceSerial`.
    pub fn reference_serial(&self, want: &mut [f64], mag: &mut [f64]) {
        for r in 0..self.shape.rows {
            for j in 0..self.shape.n {
                let o = self.one(r, j);
                want[r * self.shape.n + j] = o[0];
                mag[r * self.shape.n + j] = o[1];
            }
        }
    }

    /// On gate 4's inputs (one scale and bias): each output as an accumulator leaves it, closest of three structures.
    ///
    /// Upstream: `affine.zig:175  pub fn simulate`.
    pub fn simulate(&self, acc: Accum, order: Order, out: &mut [f64]) {
        self.simulate_parallel(acc, order, out, reference_threads::MAXIMUM, Mode::Normal);
    }

    fn simulate_parallel(
        &self,
        acc: Accum,
        order: Order,
        out: &mut [f64],
        requested: usize,
        mode: Mode,
    ) {
        let total = self.outputs();
        let jobs_count = reference_threads::count(requested, total);
        if jobs_count == 0 {
            return;
        }
        let k = self.shape.k;
        let groups = k / self.group;
        let mut out_rest = out;
        let mut jobs = Vec::with_capacity(jobs_count);
        for worker in 0..jobs_count {
            let lo = worker * total / jobs_count;
            let hi = (worker + 1) * total / jobs_count;
            let (chunk, tail) = out_rest.split_at_mut(hi - lo);
            out_rest = tail;
            jobs.push(SimulateJob {
                f: self,
                acc,
                order,
                first: lo,
                end: hi,
                out: chunk,
                t: vec![0.0; 2 * k],
                gs: vec![0.0; groups],
            });
        }
        reference_threads::run(&mut jobs, mode);
    }

    /// Upstream: `affine.zig:197  pub fn simulateSerial`.
    pub fn simulate_serial(&self, acc: Accum, order: Order, out: &mut [f64]) {
        self.simulate_parallel(acc, order, out, 1, Mode::Normal);
    }
}

fn pack_words4(codes: &[u8], out: &mut [u32]) {
    for (w, word) in out.iter_mut().enumerate() {
        let s = &codes[w * 8..w * 8 + 8];
        *word = (u32::from(s[0]) & 0xf)
            | ((u32::from(s[1]) & 0xf) << 4)
            | ((u32::from(s[2]) & 0xf) << 8)
            | ((u32::from(s[3]) & 0xf) << 12)
            | ((u32::from(s[4]) & 0xf) << 16)
            | ((u32::from(s[5]) & 0xf) << 20)
            | ((u32::from(s[6]) & 0xf) << 24)
            | ((u32::from(s[7]) & 0xf) << 28);
    }
}

struct ReferenceJob<'a> {
    f: &'a Affine,
    first: usize,
    end: usize,
    want: &'a mut [f64],
    mag: &'a mut [f64],
}

impl Job for ReferenceJob<'_> {
    fn run(&mut self) {
        let k = self.f.shape.k;
        let mut row_buf = [0f64; 8192];
        let mut cached_r = usize::MAX;
        for index in self.first..self.end {
            let r = index / self.f.shape.n;
            let j = index % self.f.shape.n;
            let row_x: Option<&[f64]> = if k <= row_buf.len() {
                if r != cached_r {
                    for (i, slot) in row_buf.iter_mut().enumerate().take(k) {
                        *slot = self.f.xv(r, i);
                    }
                    cached_r = r;
                }
                Some(&row_buf[..k])
            } else {
                None
            };
            let result = self.f.one_with_row(r, j, row_x);
            self.want[index - self.first] = result[0];
            self.mag[index - self.first] = result[1];
        }
    }
}

struct SimulateJob<'a> {
    f: &'a Affine,
    acc: Accum,
    order: Order,
    first: usize,
    end: usize,
    out: &'a mut [f64],
    t: Vec<f64>,
    gs: Vec<f64>,
}

impl Job for SimulateJob<'_> {
    fn run(&mut self) {
        let f = self.f;
        let k = f.shape.k;
        let mut cached_r = usize::MAX;
        for index in self.first..self.end {
            let r = index / f.shape.n;
            let j = index % f.shape.n;
            if r != cached_r {
                for i in 0..k {
                    self.t[k + i] = f.xv(r, i);
                }
                cached_r = r;
            }
            let want = f.one_with_row(r, j, Some(&self.t[k..k + k]))[0];
            let p = f.sb(j, 0);
            for i in 0..k {
                let q = f64::from(f.codes[j * k + i]);
                self.t[i] = (q + f.off) * self.t[k + i];
            }
            let whole = rows::sum_in(self.acc, self.order, &self.t[0..k]) * p[0]
                + rows::sum_in(self.acc, self.order, &self.t[k..]) * (p[1] - f.off * p[0]);
            for g in 0..f.shape.k / f.group {
                let pg = f.sb(j, g);
                self.gs[g] = rows::sum_in(
                    self.acc,
                    Order::Sequential,
                    &self.t[g * f.group..(g + 1) * f.group],
                ) * pg[0]
                    + rows::sum_in(
                        self.acc,
                        Order::Sequential,
                        &self.t[k + g * f.group..k + (g + 1) * f.group],
                    ) * (pg[1] - f.off * pg[0]);
            }
            let grouped = rows::sum_in(self.acc, self.order, &self.gs);
            for i in 0..k {
                self.t[i] = (p[0] * f64::from(f.codes[j * k + i]) + p[1]) * self.t[k + i];
            }
            let direct = rows::sum_in(self.acc, self.order, &self.t[0..k]);
            let mut best = whole;
            for v in [grouped, direct] {
                if !best.is_finite() || (v - want).abs() < (best - want).abs() {
                    best = v;
                }
            }
            self.out[index - self.first] = best;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::Class;

    /// Mirrors `affine.zig:289` test "the stress weights: exact fp32 sums, every fp16
    /// and bf16 structure far off".
    #[test]
    fn the_stress_weights_are_exact_in_fp32_and_far_off_in_half() {
        for (i, bits) in [2u8, 4, 8, 4].into_iter().enumerate() {
            let mut f = Affine::init(Shape { rows: 2, n: 8, k: 4096 }, bits, 64).unwrap();
            if i == 3 {
                f.off = 128.0;
            }
            f.fill(Fill::Stress, u64::from(bits)).unwrap();
            let mut want = [0f64; 16];
            let mut mag = [0f64; 16];
            f.reference(&mut want, &mut mag);
            let mut got = [0f64; 16];
            for o in [Order::Sequential, Order::Pairwise, Order::Strided] {
                f.simulate(Accum::F32, o, &mut got);
                assert_eq!(&want, &got);
                for acc in [Accum::F16, Accum::Bf16] {
                    f.simulate(acc, o, &mut got);
                    let mut most: f64 = 0.0;
                    for (&g, &w) in got.iter().zip(want.iter()) {
                        most = most.max(if g.is_finite() {
                            (g - w).abs() / (2f64.powi(-8) * w.abs() + 2f64.powi(-133))
                        } else {
                            f64::INFINITY
                        });
                    }
                    assert!(most >= 100.0);
                }
            }
        }
    }

    /// Mirrors `affine.zig:310` test "MLX's bit stream: 3-bit codes cross word boundaries".
    #[test]
    fn mlx_bit_stream_crosses_word_boundaries() {
        let mut f = Affine::init(Shape { rows: 1, n: 1, k: 32 }, 3, 32).unwrap();
        for (i, q) in f.codes.iter_mut().enumerate() {
            *q = (i % 8) as u8;
        }
        let mut w = [0u32; 3];
        f.words(&mut w);
        assert_eq!(
            w[0] & 0x7fff,
            0b10_001_000 | (0b011 << 9) | (0b100 << 12)
        );
        assert_eq!((w[0] >> 30) | ((w[1] & 1) << 2), 2);
    }

    fn check_parallel(f: &Affine) {
        let n = f.outputs();
        let mut values = vec![0f64; 4 * n];
        let (want, rest) = values.split_at_mut(n);
        let (mag, rest) = rest.split_at_mut(n);
        let (got, got_mag) = rest.split_at_mut(n);
        f.reference_serial(want, mag);
        for workers in [1usize, 2, 4, 8] {
            for mode in [Mode::Normal, Mode::PartialFailure, Mode::AllFailure] {
                got.fill(-517.0);
                got_mag.fill(-519.0);
                f.reference_parallel(got, got_mag, workers, mode);
                assert_eq!(
                    want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    got.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(
                    mag.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    got_mag.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
            }
        }
    }

    /// Mirrors `affine.zig:321` test "affine parallel reference retains all forms bits
    /// groups offsets mutation and failure bytes".
    #[test]
    fn affine_parallel_reference_retains_every_variant() {
        for bits in [2u8, 3, 4, 5, 6, 8] {
            for form in [Form::Factored, Form::Dequantized] {
                for group in [128usize, 32, 64, 32] {
                    let mut f =
                        Affine::init(Shape { rows: 5, n: 7, k: 256 }, bits, group).unwrap();
                    f.form = form;
                    for off in [0.0, 128.0] {
                        f.off = off;
                        for fill in [Fill::Random, Fill::Stress, Fill::Nonfinite] {
                            f.fill(fill, u64::from(bits) + group as u64).unwrap();
                            check_parallel(&f);
                            f.x[0] = to_bf16(7.0);
                            f.scales[0] = to_bf16(-0.5);
                            f.biases[0] = to_bf16(0.25);
                            check_parallel(&f);
                        }
                    }
                }
            }
        }
    }

    /// Mirrors `affine.zig:341` test "affine parallel reference preserves signed
    /// nonfinite classes and empty single row shapes".
    #[test]
    fn affine_parallel_reference_preserves_nonfinite_classes_and_empty_shapes() {
        for form in [Form::Factored, Form::Dequantized] {
            let mut f = Affine::init(Shape { rows: 3, n: 3, k: 128 }, 6, 64).unwrap();
            f.form = form;
            f.x.fill(to_bf16(1.0));
            f.codes.fill(1);
            f.scales.fill(to_bf16(1.0));
            f.biases.fill(0);
            f.scales[0] = to_bf16(f32::INFINITY);
            f.scales[2] = to_bf16(f32::NEG_INFINITY);
            f.biases[4] = to_bf16(f32::NAN);
            check_parallel(&f);
            assert_eq!(crate::contract::class_of(f.one(0, 0)[0]), Class::PosInf);
            assert_eq!(crate::contract::class_of(f.one(0, 1)[0]), Class::NegInf);
            assert_eq!(crate::contract::class_of(f.one(0, 2)[0]), Class::Nan);
        }
        for shape in [
            Shape { rows: 0, n: 3, k: 64 },
            Shape { rows: 3, n: 0, k: 64 },
            Shape { rows: 1, n: 7, k: 64 },
        ] {
            let mut f = Affine::init(shape, 4, 32).unwrap();
            f.fill(Fill::Random, 517).unwrap();
            check_parallel(&f);
        }
    }

    /// Mirrors `affine.zig:365` test "affine parallel simulate and 4-bit word
    /// packing match serial bytes exactly".
    #[test]
    fn affine_parallel_simulate_and_word_packing_match_serial_bytes() {
        let mut f = Affine::init(Shape { rows: 3, n: 11, k: 128 }, 4, 64).unwrap();
        f.fill(Fill::Stress, 99).unwrap();
        let mut serial = vec![0f64; f.outputs()];
        let mut par = vec![0f64; f.outputs()];
        for order in [Order::Sequential, Order::Pairwise, Order::Strided] {
            for acc in [Accum::F32, Accum::F16, Accum::Bf16] {
                f.simulate_serial(acc, order, &mut serial);
                for mode in [Mode::Normal, Mode::PartialFailure, Mode::AllFailure] {
                    par.fill(-517.0);
                    f.simulate_parallel(acc, order, &mut par, 4, mode);
                    assert_eq!(
                        serial.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        par.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }
            }
        }
        let mut got_words = vec![0u32; f.codes.len() / 8];
        let mut ref_words = vec![0u32; f.codes.len() / 8];
        f.words(&mut got_words);
        for (i, &q) in f.codes.iter().enumerate() {
            for b in 0..4 {
                if (q >> b) & 1 != 0 {
                    let at = i * 4 + b;
                    ref_words[at / 32] |= 1u32 << (at % 32);
                }
            }
        }
        assert_eq!(ref_words, got_words);
    }
}

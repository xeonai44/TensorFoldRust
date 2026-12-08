//! Independent binary64 PLE nodes retain BF16 storage cuts and propagate
//! F32 reduction envelopes.
//!
//! Port of `zig/src/families/qwen4/ple_reference.zig` (147 lines): the PLE
//! gated convolution, the key/query normalization, the output walk and the
//! tail, in float64 with [`Value`]'s envelopes over the contract's
//! accumulation orders.

use crate::rounding_bound::Value;
use tensorfold_core::contract::rows::{self, Fill, Order};
use tensorfold_core::contract::{self, Accum};

/// Which output the fixture writes (upstream ple_reference.zig:6 Part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Gated,
    Normed,
    Output,
    Tail,
}

/// The PLE walk's shape (upstream ple_reference.zig:7 Shape).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub rows: usize,
    pub hidden: usize,
    pub streams: usize,
    pub taps: usize,
    pub dilation: usize,
    pub eps: f32,
}

impl Shape {
    /// The fields with upstream's defaults (taps 4, dilation 3, eps 1e-6).
    pub fn new(rows: usize, hidden: usize, streams: usize) -> Shape {
        Shape {
            rows,
            hidden,
            streams,
            taps: 4,
            dilation: 3,
            eps: 1e-6,
        }
    }
}

/// The PLE reference fixture.
pub struct Fixture {
    pub p: Shape,
    pub part: Part,
    pub inputs: [Vec<u8>; 7],
    pub want: Vec<f64>,
    pub error_bound: Vec<f64>,
}

fn set_u16(b: &mut [u8], i: usize, v: u16) {
    b[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
}

fn set_f32(b: &mut [u8], i: usize, v: f32) {
    b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

impl Fixture {
    /// The inputs filled as asked, the reference computed (upstream
    /// ple_reference.zig:14 make).
    pub fn make(
        p: Shape,
        part: Part,
        fill: Fill,
        seed: u64,
    ) -> Result<Fixture, Box<dyn std::error::Error>> {
        let w = p.hidden * p.streams;
        let tail = (p.taps - 1) * p.dilation;
        let mut rng = tensorfold_core::test_rng::Rng::new(seed);
        let sizes = [
            p.rows * (w + p.hidden) * 2,
            p.rows * w * 2,
            w * 4,
            w * 4,
            w * 4,
            w * p.taps * 4,
            tail * w * 2,
        ];
        let mut inputs: [Vec<u8>; 7] = std::array::from_fn(|i| vec![0u8; sizes[i]]);
        for (i, bytes) in inputs.iter_mut().enumerate() {
            if i < 2 || i == 6 {
                for j in 0..bytes.len() / 2 {
                    let v = if fill == Fill::Stress {
                        32.0
                    } else {
                        (rng.float32() * 2.0 - 1.0) / 4.0
                    };
                    set_u16(bytes, j, contract::to_bf16(v));
                }
            } else {
                for j in 0..bytes.len() / 4 {
                    let v: f32 = if i == 5 {
                        contract::from_bf16(contract::to_bf16((rng.float32() * 2.0 - 1.0) / 128.0))
                    } else {
                        1.0
                    };
                    set_f32(bytes, j, v);
                }
            }
        }
        if fill == Fill::Nonfinite {
            let at = (p.rows - 1) * (w + p.hidden) + w;
            for (i, v) in [0x7fc0u16, 0x7f80, 0xff80].into_iter().enumerate() {
                set_u16(&mut inputs[0], at + i, v);
            }
        }
        let count = p.rows * w * if part == Part::Tail { tail } else { 1 };
        let mut f = Fixture {
            p,
            part,
            inputs,
            want: vec![0f64; count],
            error_bound: vec![0f64; count],
        };
        let mut want = vec![0f64; count];
        let mut errors = vec![0f64; count];
        f.compute(Accum::None, Order::Sequential, &mut want, &mut errors)?;
        f.want = want;
        f.error_bound = errors;
        Ok(f)
    }

    /// The output part with a big negative gate: silu's negative side
    /// (upstream ple_reference.zig:39 negativeSilu).
    pub fn negative_silu() -> Result<Fixture, Box<dyn std::error::Error>> {
        let mut f = Fixture::make(Shape::new(1, 256, 2), Part::Output, Fill::Random, 0x367)?;
        for bytes in f.inputs.iter_mut() {
            bytes.fill(0);
        }
        for bytes in &mut f.inputs[2..5] {
            for j in 0..bytes.len() / 4 {
                set_f32(bytes, j, 1.0);
            }
        }
        for j in 0..f.inputs[6].len() / 2 {
            set_u16(&mut f.inputs[6], j, contract::to_bf16(-89.0));
        }
        for d in 0..512 {
            set_f32(&mut f.inputs[5], d * 4, 1.0);
        }
        let mut want = vec![0f64; f.want.len()];
        let mut errors = vec![0f64; f.want.len()];
        f.compute(Accum::None, Order::Sequential, &mut want, &mut errors)?;
        f.want = want;
        f.error_bound = errors;
        Ok(f)
    }

    /// The gated part whose denominator is dominated by one stream
    /// (upstream ple_reference.zig:49 denominator).
    pub fn denominator() -> Result<Fixture, Box<dyn std::error::Error>> {
        let mut f = Fixture::make(Shape::new(1, 5120, 4), Part::Gated, Fill::Random, 0x367)?;
        for bytes in f.inputs.iter_mut() {
            bytes.fill(0);
        }
        for j in 0..f.inputs[0].len() / 2 {
            set_u16(&mut f.inputs[0], j, contract::to_bf16(1.0));
        }
        for i in 0..f.inputs[1].len() / 2 {
            set_u16(
                &mut f.inputs[1],
                i,
                contract::to_bf16(if i % 5120 < 201 { 1.0 } else { -1.0 }),
            );
        }
        for bytes in &mut f.inputs[2..5] {
            for j in 0..bytes.len() / 4 {
                set_f32(bytes, j, 1.0);
            }
        }
        let mut want = vec![0f64; f.want.len()];
        let mut errors = vec![0f64; f.want.len()];
        f.compute(Accum::None, Order::Sequential, &mut want, &mut errors)?;
        f.want = want;
        f.error_bound = errors;
        Ok(f)
    }

    fn value(&self, input: usize, at: usize) -> Value {
        Value::exact(contract::read(
            if input < 2 || input == 6 {
                contract::Elem::Bf16
            } else {
                contract::Elem::F32
            },
            &self.inputs[input],
            at,
        ))
    }

    fn norm(
        x: &[Value],
        scale: &[Value],
        eps: f32,
        acc: Accum,
        order: Order,
    ) -> Vec<Value> {
        let squares: Vec<Value> = x.iter().map(|v| *v * *v).collect();
        let inv = (sum(&squares, acc, order) / Value::exact(x.len() as f64))
            .add(Value::exact(eps), Accum::None)
            .rsqrt();
        x.iter()
            .zip(scale)
            .map(|(v, s)| (*v * inv * *s).bf())
            .collect()
    }

    /// The reference outputs and their envelopes, the sums in `acc`/`order`
    /// (upstream ple_reference.zig:69 compute).
    pub fn compute(
        &self,
        acc: Accum,
        order: Order,
        out: &mut [f64],
        errors: &mut [f64],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let p = self.p;
        let w = p.hidden * p.streams;
        let tail_rows = (p.taps - 1) * p.dilation;
        let mut gated = vec![Value::exact(0.0); p.rows * w];
        let mut normed = vec![Value::exact(0.0); p.rows * w];
        let mut hidden = vec![Value::exact(0.0); p.rows * w];
        let mut scale = vec![Value::exact(0.0); w * 3];
        for i in 0..3 {
            for (d, v) in scale[i * w..][..w].iter_mut().enumerate() {
                *v = self.value(i + 2, d);
            }
        }
        for r in 0..p.rows {
            for s in 0..p.streams {
                let mut key: Vec<Value> = Vec::with_capacity(p.hidden);
                let mut query: Vec<Value> = Vec::with_capacity(p.hidden);
                for d in 0..p.hidden {
                    key.push(self.value(0, r * (w + p.hidden) + s * p.hidden + d));
                    query.push(self.value(1, r * w + s * p.hidden + d));
                }
                let kn = Self::norm(
                    &key,
                    &scale[s * p.hidden..][..p.hidden],
                    p.eps,
                    acc,
                    order,
                );
                let qn = Self::norm(
                    &query,
                    &scale[w + s * p.hidden..][..p.hidden],
                    p.eps,
                    acc,
                    order,
                );
                let products: Vec<Value> = kn.iter().zip(&qn).map(|(k, q)| (*k * *q).bf()).collect();
                let dot = (sum(&products, acc, order).bf() / Value::exact((p.hidden as f64).sqrt()))
                    .bf();
                let gate = signed_root(dot).bf().sig().bf();
                let at = r * w + s * p.hidden;
                for (d, v) in gated[at..][..p.hidden].iter_mut().enumerate() {
                    *v = (gate * self.value(0, r * (w + p.hidden) + w + d)).bf();
                }
                let gated_at: Vec<Value> = gated[at..][..p.hidden].to_vec();
                let normalized = Self::norm(
                    &gated_at,
                    &scale[2 * w + s * p.hidden..][..p.hidden],
                    p.eps,
                    acc,
                    order,
                );
                normed[at..][..p.hidden].copy_from_slice(&normalized);
            }
        }
        for r in 0..p.rows {
            for d in 0..w {
                let mut terms = vec![Value::exact(0.0); p.taps];
                for (t, v) in terms.iter_mut().enumerate() {
                    let at = r + t * p.dilation;
                    let input = if at < tail_rows {
                        self.value(6, at * w + d)
                    } else {
                        normed[(at - tail_rows) * w + d]
                    };
                    *v = input * self.value(5, d * p.taps + t);
                }
                let act = sum(&terms, acc, order).bf().silu().bf();
                hidden[r * w + d] = self
                    .value(1, r * w + d)
                    .add(gated[r * w + d].add(act, Accum::None).bf(), Accum::None)
                    .bf();
            }
        }
        if self.part == Part::Tail {
            for r in 0..p.rows {
                for t in 0..tail_rows {
                    for d in 0..w {
                        let at = r + t + 1;
                        let v = if at < tail_rows {
                            self.value(6, at * w + d)
                        } else {
                            normed[(at - tail_rows) * w + d]
                        };
                        let i = (r * tail_rows + t) * w + d;
                        out[i] = v.v;
                        errors[i] = v.e;
                    }
                }
            }
        } else {
            let selected: &[Value] = match self.part {
                Part::Gated => &gated,
                Part::Normed => &normed,
                Part::Output => &hidden,
                Part::Tail => unreachable!("handled above"),
            };
            for (v, (o, e)) in selected.iter().zip(out.iter_mut().zip(errors.iter_mut())) {
                *o = v.v;
                *e = v.e;
            }
        }
        Ok(())
    }
}

/// The signed root at its floor: NaN passes, zero stays zero, else
/// copysign(sqrt(max(|x|, 1e-6))) (upstream ple_reference.zig:129 root).
fn root(x: f64) -> f64 {
    if x.is_nan() {
        x
    } else if x == 0.0 {
        0.0
    } else {
        x.abs().max(1e-6).sqrt().copysign(x)
    }
}

fn signed_root(x: Value) -> Value {
    let v = root(x.v);
    Value {
        v,
        e: (root(x.v - x.e) - v).abs().max((root(x.v + x.e) - v).abs())
            + 4.0 * 2f64.powi(-24) * v.abs(),
    }
}

fn sum(terms: &[Value], acc: Accum, order: Order) -> Value {
    let mut raw = vec![0f64; terms.len()];
    let mut error_before: f64 = 0.0;
    let mut mag: f64 = 0.0;
    for (v, x) in terms.iter().zip(raw.iter_mut()) {
        *x = v.v;
        error_before += v.e;
        mag += v.v.abs() + v.e;
    }
    let v = rows::sum_in(acc, order, &raw);
    Value {
        v,
        e: if v.is_finite() {
            error_before + contract::gamma(terms.len() as f64, contract::unit(Accum::F32)) * mag
                + f64::from_bits(1)
        } else {
            0.0
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reference_walks_fill_their_outputs_and_envelopes() {
        // upstream carries no test in the file; the walks pin each part's
        // count and the envelope's non-negativity
        let p = Shape::new(2, 8, 2);
        for part in [Part::Gated, Part::Normed, Part::Output] {
            let f = Fixture::make(p, part, Fill::Random, 3).unwrap();
            assert_eq!(f.want.len(), p.rows * p.hidden * p.streams);
            assert_eq!(f.error_bound.len(), f.want.len());
            assert!(f.error_bound.iter().all(|e| *e >= 0.0 && e.is_finite()));
        }
        let f = Fixture::make(p, Part::Tail, Fill::Random, 3).unwrap();
        let tail = (p.taps - 1) * p.dilation;
        assert_eq!(f.want.len(), p.rows * p.hidden * p.streams * tail);
        // the negative-silu and denominator fixtures compute
        let f = Fixture::negative_silu().unwrap();
        assert!(f.want.iter().all(|w| w.is_finite()));
        let f = Fixture::denominator().unwrap();
        assert!(f.error_bound.iter().all(|e| *e >= 0.0));
    }
}

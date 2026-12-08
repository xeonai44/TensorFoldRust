//! Independent binary64 QSA RMS and rotary nodes use the exact stored F32
//! frequency table.
//!
//! Port of `zig/src/families/qwen4/qsa_norm_reference.zig` (130 lines): the
//! per-head RMS normalization and rotary application of the QSA projection
//! (query, key, index and the pooled block), in float64 with [`Value`]
//! envelopes over the contract's accumulator orders.

use crate::cuda_attention::Geometry;
use crate::rounding_bound::Value;
use tensorfold_core::contract::rows::{self, Order};
use tensorfold_core::contract::{self, Accum};

/// Which QSA node the fixture walks (upstream qsa_norm_reference.zig:7
/// Part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Query,
    Key,
    Index,
    Pool,
}

/// The fixture's fixed geometry (upstream qsa_norm_reference.zig:8
/// geometry).
pub const GEOMETRY: Geometry = Geometry {
    heads: 24,
    kv: 4,
    index_heads: 4,
    index_dim: 128,
    rotary: 64,
    ratio: 8,
    top: 128,
};

/// The QSA norm reference fixture.
pub struct Fixture {
    pub part: Part,
    pub rows: usize,
    pub inputs: [Vec<u8>; 6],
    pub count: usize,
    pub want: Vec<f64>,
    pub errors: Vec<f64>,
}

fn set_u16(b: &mut [u8], i: usize, v: u16) {
    b[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
}

fn set_f32(b: &mut [u8], i: usize, v: f32) {
    b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

fn set_i32(b: &mut [u8], i: usize, v: i32) {
    b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

impl Fixture {
    /// The inputs filled as asked and the reference computed (upstream
    /// qsa_norm_reference.zig:16 make).
    pub fn make(
        part: Part,
        rows: usize,
        fill: rows::Fill,
        seed: u64,
    ) -> Result<Fixture, Box<dyn std::error::Error>> {
        let g = GEOMETRY;
        let pool = part == Part::Pool;
        let heads = match part {
            Part::Query => g.heads,
            Part::Key => g.kv,
            Part::Index => g.index_heads,
            Part::Pool => 1,
        };
        let width: usize = if part == Part::Index || pool { 128 } else { 256 };
        let count = if pool { 4 } else { 6 };
        let mut f = Fixture {
            part,
            rows,
            inputs: std::array::from_fn(|_| Vec::new()),
            count,
            want: vec![0f64; rows * heads * width],
            errors: vec![0f64; rows * heads * width],
        };
        let lengths: Vec<usize> = if pool {
            vec![(rows + 3) * g.ratio * 128 * 2, 128 * 4, 4, (3 + 32) * 4]
        } else {
            vec![
                rows * g.projection_width() * 2,
                256 * 4,
                256 * 4,
                128 * 4,
                rows * 4,
                (3 + 32) * 4,
            ]
        };
        let mut rng = tensorfold_core::test_rng::Rng::new(seed);
        for (i, n) in lengths.iter().enumerate() {
            let bytes = &mut f.inputs[i];
            *bytes = vec![0u8; *n];
            if i == 0 {
                for d in 0..*n / 2 {
                    let v = if fill == rows::Fill::Stress {
                        (64 + d % 32) as f32
                    } else {
                        rng.float32() * 2.0 - 1.0
                    };
                    set_u16(bytes, d, contract::to_bf16(v));
                }
            } else if (pool && i == 1) || (!pool && i < 4) {
                for j in 0..*n / 4 {
                    set_f32(bytes, j, 1.0);
                }
            }
        }
        let rope_at = if pool { 3 } else { 5 };
        set_f32(&mut f.inputs[rope_at], 1, 1.0);
        set_f32(&mut f.inputs[rope_at], 2, 1.0);
        for i in 0..(f.inputs[rope_at].len() / 4 - 3) {
            set_f32(
                &mut f.inputs[rope_at],
                3 + i,
                10000f64.powf(-(i as f64) / 32.0) as f32,
            );
        }
        if pool {
            set_i32(&mut f.inputs[2], 0, 3);
        } else {
            for i in 0..f.inputs[4].len() / 4 {
                set_i32(&mut f.inputs[4], i, (3 + i) as i32);
            }
        }
        if fill == rows::Fill::Nonfinite {
            let start = if pool {
                3 * g.ratio * 128
            } else {
                (rows - 1) * g.projection_width()
            };
            let at = start
                + match part {
                    Part::Query | Part::Pool => 0,
                    Part::Key => 2 * g.heads * 256,
                    Part::Index => 2 * (g.heads + g.kv) * 256,
                };
            for (i, v) in [0x7fc0u16, 0x7f80, 0xff80].into_iter().enumerate() {
                set_u16(&mut f.inputs[0], at + i, v);
            }
        }
        let mut want = vec![0f64; f.want.len()];
        let mut errors = vec![0f64; f.errors.len()];
        f.compute(Accum::None, Order::Sequential, &mut want, &mut errors)?;
        f.want = want;
        f.errors = errors;
        Ok(f)
    }

    /// The reference outputs and their envelopes, the sums in `acc`/`order`
    /// (upstream qsa_norm_reference.zig:56 compute).
    pub fn compute(
        &self,
        acc: Accum,
        order: Order,
        out: &mut [f64],
        errors: &mut [f64],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let g = GEOMETRY;
        let pool = self.part == Part::Pool;
        let width: usize = if self.part == Part::Index || pool { 128 } else { 256 };
        let heads = match self.part {
            Part::Query => g.heads,
            Part::Key => g.kv,
            Part::Index => g.index_heads,
            Part::Pool => 1,
        };
        let scale_i = if pool {
            1
        } else {
            match self.part {
                Part::Query => 1,
                Part::Key => 2,
                Part::Index => 3,
                Part::Pool => unreachable!(),
            }
        };
        let rope_i = if pool { 3 } else { 5 };
        let scale = &self.inputs[scale_i];
        let rope = &self.inputs[rope_i];
        for r in 0..self.rows {
            for head in 0..heads {
                let mut x = [Value::exact(0.0); 256];
                let mut squares = [Value::exact(0.0); 256];
                let mut normed = [Value::exact(0.0); 256];
                for d in 0..width {
                    x[d] = if pool {
                        let mut terms = [Value::exact(0.0); 8];
                        for (j, t) in terms.iter_mut().enumerate() {
                            *t = Value::exact(contract::read(
                                contract::Elem::Bf16,
                                &self.inputs[0],
                                ((r + 3) * g.ratio + j) * 128 + d,
                            ));
                        }
                        (sum(&terms, acc, order) / Value::exact(8.0f64)).bf()
                    } else {
                        let base = r * g.projection_width()
                            + match self.part {
                                Part::Query => head * 512,
                                Part::Key => 2 * g.heads * 256 + head * 256,
                                Part::Index => 2 * (g.heads + g.kv) * 256 + head * 128,
                                Part::Pool => unreachable!(),
                            };
                        Value::exact(contract::read(
                            contract::Elem::Bf16,
                            &self.inputs[0],
                            base + d,
                        ))
                    };
                    squares[d] = x[d] * x[d];
                }
                let inv = (sum(&squares[..width], acc, order) / Value::exact(width as f64))
                    .add(Value::exact(1e-6f32), Accum::None)
                    .rsqrt();
                for d in 0..width {
                    normed[d] = (x[d] * inv * Value::exact(contract::read(contract::Elem::F32, scale, d))).bf();
                }
                let position: f64 = if pool {
                    ((r + 3) * g.ratio) as f64
                } else {
                    i32::from_le_bytes(self.inputs[4][r * 4..][..4].try_into().expect("4 bytes")) as f64
                };
                for d in 0..width {
                    let mut y = normed[d];
                    if d < 64 {
                        let i = d % 32;
                        let angle = Value::exact(position)
                            * Value::exact(contract::read(contract::Elem::F32, rope, 3 + i));
                        let co = trig(angle, false);
                        let si = trig(angle, true);
                        y = if d < 32 {
                            (normed[d] * co).add(-(normed[d + 32] * si), Accum::None)
                        } else {
                            (normed[d - 32] * si).add(normed[d] * co, Accum::None)
                        };
                    }
                    y = y.bf();
                    let at = (r * heads + head) * width + d;
                    out[at] = y.v;
                    errors[at] = y.e;
                }
            }
        }
        Ok(())
    }
}

fn trig(x: Value, sine: bool) -> Value {
    let v = if sine { x.v.sin() } else { x.v.cos() };
    Value {
        v,
        e: x.e + 4.0 * 2f64.powi(-24) + f64::from_bits(1),
    }
}

fn sum(terms: &[Value], acc: Accum, order: Order) -> Value {
    let mut raw = [0f64; 256];
    let mut e: f64 = 0.0;
    let mut mag: f64 = 0.0;
    for (v, x) in terms.iter().zip(raw.iter_mut()) {
        *x = v.v;
        e += v.e;
        mag += v.v.abs() + v.e;
    }
    let value = rows::sum_in(acc, order, &raw[..terms.len()]);
    Value {
        v: value,
        e: if value.is_finite() {
            e + contract::gamma(terms.len() as f64, contract::unit(Accum::F32)) * mag + f64::from_bits(1)
        } else {
            0.0
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_part_builds_its_outputs_and_envelopes() {
        // upstream carries no test in the file; the walk pins each part's
        // shape and the envelope's non-negativity
        for part in [Part::Query, Part::Key, Part::Index, Part::Pool] {
            let f = Fixture::make(part, 2, rows::Fill::Random, 3).unwrap();
            let g = GEOMETRY;
            let heads = match part {
                Part::Query => g.heads,
                Part::Key => g.kv,
                Part::Index => g.index_heads,
                Part::Pool => 1,
            };
            let width = if part == Part::Index || part == Part::Pool { 128 } else { 256 };
            assert_eq!(f.want.len(), 2 * heads * width);
            assert!(f.errors.iter().all(|e| *e >= 0.0));
            // the pool averages eight pooled rows
            if part == Part::Pool {
                assert!(f.want.iter().all(|w| w.is_finite()));
            }
        }
        // the projection width is the geometry's own
        assert_eq!(GEOMETRY.projection_width(), 2 * (24 + 4) * 256 + 5 * 128);
    }
}

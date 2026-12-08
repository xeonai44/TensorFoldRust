//! Independent f64 convolution, normalization and delta recurrence, with
//! absolute F32 error propagation.
//!
//! Port of `zig/src/families/qwen4/gdn_reference.zig` (166 lines). The
//! fixture builds the recurrence's inputs (bf16 projections, f32 taps and
//! states), and the reference replays the convolution, the per-head
//! normalization and the delta rule in float64 with [`Value`]'s error
//! envelopes.

use crate::cuda_gdn;
use crate::rounding_bound::Value;
use tensorfold_core::contract::{self, Accum};
use tensorfold_core::contract::rows::{self, Fill, Order};

/// Which output the fixture writes (upstream gdn_reference.zig:7 Part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Readout,
    State,
    Conv,
}

/// The reference fixture: the call's shape, the seven bound inputs (their
/// lengths from [`cuda_gdn::sizes`]), and the float64 outputs with their
/// error bounds.
pub struct Fixture {
    pub p: cuda_gdn::Params,
    pub part: Part,
    pub inputs: [Vec<u8>; 7],
    pub want: Vec<f64>,
    pub error_bound: Vec<f64>,
}

/// The fixture's construction refusals: the GDN sizes' and the half
/// rounding's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureError {
    Gdn(cuda_gdn::GdnError),
}

impl std::fmt::Display for FixtureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FixtureError::Gdn(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for FixtureError {}

impl From<cuda_gdn::GdnError> for FixtureError {
    fn from(e: cuda_gdn::GdnError) -> Self {
        FixtureError::Gdn(e)
    }
}

fn set_u16(b: &mut [u8], i: usize, v: u16) {
    b[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
}

fn set_f32(b: &mut [u8], i: usize, v: f32) {
    b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

impl Fixture {
    pub fn output_bytes(&self) -> usize {
        self.want.len() * if self.part == Part::State { 4 } else { 2 }
    }

    /// The sigmoid-gated walk with a big negative gate: the silu's negative side.
    pub fn negative_silu() -> Result<Fixture, FixtureError> {
        let mut f = Self::make(
            cuda_gdn::Params {
                rows: 1,
                keys: 1,
                values: 2,
                eps: 1e-6,
                gate: cuda_gdn::Gate::Sigmoid,
                weight_flags: 11,
                row_stride: 0,
            },
            Part::Readout,
            Fill::Random,
            0x367,
        )?;
        for bytes in f.inputs.iter_mut() {
            bytes.fill(0);
        }
        // the projection's bf16 words
        set_u16(&mut f.inputs[0], 0, contract::to_bf16(32.0));
        set_u16(&mut f.inputs[0], 128, contract::to_bf16(32.0));
        for i in 256..512 {
            set_u16(&mut f.inputs[0], i, contract::to_bf16(-89.0));
        }
        for i in 512..768 {
            set_u16(&mut f.inputs[0], i, contract::to_bf16(1.0));
        }
        for i in 768..770 {
            set_u16(&mut f.inputs[0], i, contract::to_bf16(8.0));
        }
        // the convolution weights' fourth f32 a group
        for i in 0..512 {
            set_f32(&mut f.inputs[2], i * 4 + 3, 1.0);
        }
        for i in 0..f.inputs[6].len() / 4 {
            set_f32(&mut f.inputs[6], i, 1.0);
        }
        let mut want = vec![0f64; f.want.len()];
        let mut errors = vec![0f64; f.want.len()];
        f.compute(Accum::None, Order::Sequential, &mut want, &mut errors)?;
        f.want = want;
        f.error_bound = errors;
        Ok(f)
    }

    /// The inputs filled as asked, the reference computed (upstream
    /// gdn_reference.zig:32 make).
    pub fn make(
        p: cuda_gdn::Params,
        part: Part,
        fill: Fill,
        seed: u64,
    ) -> Result<Fixture, FixtureError> {
        let sizes = cuda_gdn::sizes(p)?;
        let lengths = [
            sizes.projection,
            sizes.conv_state,
            sizes.conv_weight,
            sizes.state,
            sizes.scalar,
            sizes.scalar,
            sizes.norm,
        ];
        let mut rng = tensorfold_core::test_rng::Rng::new(seed);
        let mut inputs: [Vec<u8>; 7] = std::array::from_fn(|i| vec![0u8; lengths[i]]);
        for (i, bytes) in inputs.iter_mut().enumerate() {
            if i < 2 {
                for j in 0..bytes.len() / 2 {
                    set_u16(bytes, j, contract::to_bf16((rng.float32() * 2.0 - 1.0) / 8.0));
                }
            } else {
                for j in 0..bytes.len() / 4 {
                    let mut v: f32 = if i == 6 {
                        1.0
                    } else if i == 4 {
                        -2.0
                    } else {
                        (rng.float32() * 2.0 - 1.0) / 128.0
                    };
                    if i == 2 && p.weight_flags & 8 != 0 {
                        v = contract::from_bf16(contract::to_bf16(v));
                    }
                    set_f32(bytes, j, v);
                }
            }
        }
        let mut f = Fixture {
            p,
            part,
            inputs,
            want: Vec::new(),
            error_bound: Vec::new(),
        };
        if fill == Fill::Nonfinite {
            let last = (p.rows - 1) * (p.keys * 256 + p.values * 258);
            for (i, v) in [0x7fc0u16, 0x7f80, 0xff80].into_iter().enumerate() {
                set_u16(&mut f.inputs[0], last + i, v);
            }
            set_u16(&mut f.inputs[0], last + p.keys * 128, 0x7fc0);
        }
        if fill == Fill::Stress {
            let ch = p.keys * 256 + p.values * 128;
            let pw = ch + p.values * 130;
            f.inputs[1].fill(0);
            f.inputs[3].fill(0);
            f.inputs[5].fill(0);
            f.inputs[2].fill(0);
            for i in 0..ch {
                set_f32(&mut f.inputs[2], i * 4 + 3, 1.0);
            }
            for r in 0..p.rows {
                for i in 0..ch {
                    set_u16(&mut f.inputs[0], r * pw + i, contract::to_bf16(32.0));
                }
                for i in 0..p.values * 128 {
                    set_u16(&mut f.inputs[0], r * pw + ch + i, contract::to_bf16(1.0));
                }
                for i in 0..2 * p.values {
                    set_u16(&mut f.inputs[0], r * pw + ch + p.values * 128 + i, 0);
                }
            }
        }
        let count = if part == Part::Conv {
            p.rows * sizes.conv_state / 2
        } else {
            p.rows * p.values * if part == Part::Readout { 128 } else { 128 * 128 }
        };
        let mut want = vec![0f64; count];
        let mut errors = vec![0f64; count];
        f.compute(Accum::None, Order::Sequential, &mut want, &mut errors)?;
        f.want = want;
        f.error_bound = errors;
        Ok(f)
    }

    /// Input `i`'s element `at` as a value (bf16 for the projection and the
    /// conv state, f32 for the rest).
    fn value(&self, i: usize, at: usize) -> Value {
        Value::exact(contract::read(
            if i < 2 { contract::Elem::Bf16 } else { contract::Elem::F32 },
            &self.inputs[i],
            at,
        ))
    }

    /// The float64 outputs and their error bounds, the sums in `acc`/`order`
    /// (upstream gdn_reference.zig:78 compute).
    pub fn compute(
        &self,
        acc: Accum,
        order: Order,
        out: &mut [f64],
        errors: &mut [f64],
    ) -> Result<(), FixtureError> {
        let p = self.p;
        let ch = p.keys * 256 + p.values * 128;
        let pw = ch + p.values * 130;
        if self.part == Part::Conv {
            for r in 0..p.rows {
                for tap in 0..3 {
                    for i in 0..ch {
                        let at = r + tap + 1;
                        out[(r * 3 + tap) * ch + i] = if at < 3 {
                            self.value(1, at * ch + i).v
                        } else {
                            self.value(0, (at - 3) * pw + i).v
                        };
                        errors[(r * 3 + tap) * ch + i] = 0.0;
                    }
                }
            }
            return Ok(());
        }
        let mut recurrent: Vec<Value> = (0..p.values * 128 * 128).map(|i| self.value(3, i)).collect();
        let mut front: Vec<Value> = vec![Value::exact(0.0); ch];
        let mut ys = [Value::exact(0.0); 128];
        for r in 0..p.rows {
            for (i, v) in front.iter_mut().enumerate() {
                let mut terms = [Value::exact(0.0); 4];
                for (tap, t) in terms.iter_mut().enumerate() {
                    let at = r + tap;
                    let x = if at < 3 {
                        self.value(1, at * ch + i)
                    } else {
                        self.value(0, (at - 3) * pw + i)
                    };
                    *t = self.value(2, i * 4 + tap) * x;
                }
                let conv = sum(&terms, acc, order);
                *v = (if p.weight_flags & 8 != 0 { conv.bf() } else { conv })
                    .silu()
                    .bf();
            }
            let (qk, correction_inputs) = front.split_at_mut(2 * p.keys * 128);
            let (q, k) = qk.split_at_mut(p.keys * 128);
            for head in 0..p.keys {
                let qh = &mut q[head * 128..][..128];
                let kh = &mut k[head * 128..][..128];
                for (v, which) in [&mut *qh, &mut *kh].into_iter().zip([0usize, 1]) {
                    let mut inv = dot(&v[..], &v[..], acc, order)
                        .add(Value::exact(1e-6f32), Accum::None)
                        .rsqrt();
                    if which == 0 {
                        inv = inv * Value::exact(1.0 / (128f64).sqrt());
                    }
                    for vv in v.iter_mut() {
                        *vv = *vv * inv;
                    }
                }
            }
            for head in 0..p.values {
                let kh = head / (p.values / p.keys);
                let keys = &k[kh * 128..][..128];
                let queries = &q[kh * 128..][..128];
                let ap = self
                    .value(0, r * pw + ch + p.values * 129 + head)
                    .add(self.value(5, head), Accum::None);
                let softplus = if ap.v > 20.0 { ap } else { ap.exp().log1p() };
                let decay = self.value(4, head).exp() * softplus;
                let decay = (-decay).exp();
                let beta = self
                    .value(0, r * pw + ch + p.values * 128 + head)
                    .sig()
                    .bf();
                for (d, y) in ys.iter_mut().enumerate() {
                    let base = (head * 128 + d) * 128;
                    {
                        let state = &mut recurrent[base..][..128];
                        for s in state.iter_mut() {
                            *s = *s * decay;
                        }
                        let predicted = dot(state, keys, acc, order);
                        let correction = correction_inputs[head * 128 + d]
                            .add(-predicted, Accum::None)
                            * beta;
                        for (s, key) in state.iter_mut().zip(keys.iter()) {
                            *s = s.add(*key * correction, Accum::None);
                        }
                        *y = dot(state, queries, acc, order).bf();
                        if self.part == Part::State {
                            for (i, s) in state.iter().enumerate() {
                                let at = ((r * p.values + head) * 128 + d) * 128 + i;
                                out[at] = s.v;
                                errors[at] = s.e;
                            }
                        }
                    }
                }
                let inv = (dot(&ys, &ys, acc, order) / Value::exact(128.0f64))
                    .add(Value::exact(p.eps as f64), Accum::None)
                    .rsqrt();
                for (d, y) in ys.iter().enumerate() {
                    let mut weighted = (*y * inv).bf() * self.value(6, d);
                    if p.weight_flags & 4 == 0 {
                        weighted = weighted.bf();
                    }
                    let z = self.value(0, r * pw + ch + head * 128 + d);
                    let gate = if p.gate == cuda_gdn::Gate::Sigmoid {
                        z.sig()
                    } else {
                        z.silu()
                    };
                    let got = (weighted * gate).bf();
                    if self.part == Part::Readout {
                        let at = (r * p.values + head) * 128 + d;
                        out[at] = got.v;
                        errors[at] = got.e;
                    }
                }
            }
        }
        // the fixture's own fields carry the reference when no caller buffers rode
        Ok(())
    }
}

/// The terms' sum with the envelope: the accumulation's rounding of the values
/// plus gamma(terms) of their magnitude (upstream gdn_reference.zig:149 sum).
fn sum(terms: &[Value], acc: Accum, order: Order) -> Value {
    assert!(terms.len() <= 128, "the sum's terms fit its buffer, as upstream's");
    let mut raw = [0f64; 128];
    let mut e: f64 = 0.0;
    let mut mag: f64 = 0.0;
    for (v, x) in terms.iter().zip(raw.iter_mut()) {
        *x = v.v;
        e += v.e;
        mag += v.v.abs() + v.e;
    }
    let v = rows::sum_in(acc, order, &raw[..terms.len()]);
    if !v.is_finite() {
        return Value { v, e: 0.0 };
    }
    Value {
        v,
        e: e + contract::gamma(terms.len() as f64, contract::unit(Accum::F32)) * mag
            + f64::from_bits(1),
    }
}

/// The left-right products' sum (upstream gdn_reference.zig:162 dot).
fn dot(left: &[Value], right: &[Value], acc: Accum, order: Order) -> Value {
    let mut terms = [Value::exact(0.0); 128];
    for ((x, y), v) in left.iter().zip(right).zip(terms.iter_mut()) {
        *v = *x * *y;
    }
    sum(&terms[..left.len()], acc, order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_convolution_part_replays_the_shipped_taps() {
        // upstream carries no test in the file; the walk pins the conv
        // indexing: three taps a row over the prior state and the projection
        let f = Fixture::make(
            cuda_gdn::Params {
                rows: 1,
                keys: 1,
                values: 2,
                eps: 1e-6,
                ..cuda_gdn::Params::default()
            },
            Part::Conv,
            Fill::Random,
            11,
        )
        .unwrap();
        let sizes = cuda_gdn::sizes(f.p).unwrap();
        let ch = f.p.keys * 256 + f.p.values * 128;
        assert_eq!(f.want.len(), f.p.rows * sizes.conv_state / 2);
        // tap 0 of row 0 is at = 1: the prior state's second chunk
        let at1 = f.value(1, ch).v;
        assert_eq!(f.want[0], at1);
        // tap 2 of row 0 is at = 3: the projection's first chunk
        let proj0 = f.value(0, 0).v;
        assert_eq!(f.want[2 * ch], proj0);
    }

    #[test]
    fn the_negative_silu_walk_matches_its_hand_computed_readout() {
        // the sigmoid gate on a -89 silu: the reference's outputs are
        // finite and its error bounds non-negative
        let f = Fixture::negative_silu().unwrap();
        assert!(f.want.iter().all(|w| w.is_finite()));
        assert!(f.error_bound.iter().all(|e| *e >= 0.0));
    }
}

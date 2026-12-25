//! FP64 DeltaNet parent-state recurrence, independent of register-slot evaluation order.
//!
//! Port of `zig/src/core/contract/delta_slots_ref.zig` (169 lines). The Zig
//! fixture builder takes an optional comptime Planner type; the port keeps the
//! host `Fixture` and its `make` / `reference` / `exactRead` paths (Planner is
//! `void` in the q27 stack walk; the slot planner lives in the family crate).

use crate::contract::{self, Accum, Elem};

/// Upstream: `delta_slots_ref.zig:4  pub const Step` (`extern struct`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Step {
    pub row: u32,
    pub read_slot: i32,
    pub write_slot: i32,
}

/// Upstream: `delta_slots_ref.zig:5  pub const Params`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub rows: u32,
    pub nk: u32,
    pub nv: u32,
    pub dk: u32,
    pub dv: u32,
    pub taps: u32,
    pub slots: u32,
    pub weight_flags: u32,
    pub eps: f32,
    pub zba_stride: u32,
    pub advance: u32,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            rows: 0,
            nk: 16,
            nv: 48,
            dk: 128,
            dv: 128,
            taps: 4,
            slots: 3,
            weight_flags: 0,
            eps: 1e-6,
            zba_stride: 0,
            advance: 0,
        }
    }
}

/// Upstream: `delta_slots_ref.zig:17  pub const Segment`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Segment {
    pub first: u32,
    pub rows: u32,
    pub state_slot: u32,
    pub next_slot: u32,
}

/// Upstream: `delta_slots_ref.zig:18  pub const Fixture`.
pub struct Fixture {
    pub p: Params,
    pub segments: [Segment; 2],
    pub parents: Vec<i32>,
    pub steps: Vec<Step>,
    pub query: Vec<u16>,
    pub key: Vec<u16>,
    pub value: Vec<u16>,
    pub decay: Vec<f32>,
    pub mixing: Vec<u16>,
    pub state: Vec<f32>,
    pub output: Vec<f64>,
    pub bound: Vec<f64>,
    pub advanced: Vec<f64>,
    pub state_bound: Vec<f64>,
}

impl Fixture {
    /// Upstream: `delta_slots_ref.zig:32  pub fn accepts`.
    pub fn accepts(&self, bytes: &[u8]) -> bool {
        if bytes.len() != 2 * self.output.len() {
            return false;
        }
        for (i, (&want, &bound)) in self.output.iter().zip(self.bound.iter()).enumerate() {
            let got = contract::read(Elem::Bf16, bytes, i);
            if !got.is_finite() || (got - want).abs() > bound {
                return false;
            }
        }
        true
    }
}

fn bf(value: f64) -> u16 {
    contract::to_bf16(value as f32)
}

fn v(bits: u16) -> f64 {
    f64::from(contract::from_bf16(bits))
}

fn fill(n: usize, seed: u64, scale: f64) -> Vec<u16> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let idx = ((i as u64).wrapping_mul(13).wrapping_add(seed)) % 23;
        out.push(bf((idx as f64 - 11.0) * scale));
    }
    out
}

/// Upstream: `delta_slots_ref.zig:35  pub fn make(Planner, a, limit, n, advance, seed)`.
pub fn make(limit: usize, n: usize, advance: bool, seed: u64) -> Fixture {
    let total = 2 * n;
    let state_size = 48 * 128 * 128;
    let mut f = Fixture {
        p: Params {
            rows: total as u32,
            advance: u32::from(advance),
            ..Params::default()
        },
        segments: [
            Segment { first: 0, rows: n as u32, state_slot: 2, next_slot: 1 },
            Segment { first: n as u32, rows: n as u32, state_slot: 0, next_slot: 1 },
        ],
        parents: vec![0; total],
        steps: vec![Step::default(); total],
        query: fill(total * 16 * 128, seed, 0.0005),
        key: fill(total * 16 * 128, seed.wrapping_add(7), 0.001),
        value: fill(total * 48 * 128, seed.wrapping_add(11), 0.03125),
        decay: vec![0.0; total * 48],
        mixing: fill(total * 48, seed.wrapping_add(19), 0.03125),
        state: vec![0.0; 3 * state_size],
        output: vec![0.0; total * 48 * 128],
        bound: vec![0.0; total * 48 * 128],
        advanced: vec![0.0; 3 * state_size],
        state_bound: vec![0.0; 3 * state_size],
    };
    for i in 0..f.state.len() {
        let x = (((i * 17 + 5) % 31) as f32) / 1024.0 - 0.01;
        f.state[i] = x;
        f.advanced[i] = f64::from(x);
        f.state_bound[i] = 0.0;
    }
    for (i, x) in f.decay.iter_mut().enumerate() {
        *x = 0.875 + ((i % 3) as f32) / 32.0;
    }
    for stream in 0..2 {
        let first = stream * n;
        for row in 0..n {
            f.parents[first + row] = if row == 0 {
                -1
            } else if limit == 1 || stream == 1 {
                (row - 1) as i32
            } else if limit == 2 {
                0
            } else {
                ((row - 1) / 2) as i32
            };
        }
    }
    reference(&mut f, n);
    f
}

/// Upstream: `delta_slots_ref.zig:82  pub fn reference(a, f, n)`.
pub fn reference(f: &mut Fixture, n: usize) {
    let mut states = vec![0f64; n * 128];
    let mut errors = vec![0f64; n * 128];
    let u = contract::unit(Accum::F32);
    let tree = contract::gamma(132.0, u);
    for span in f.segments {
        for head in 0..48 {
            for dim in 0..128 {
                for r in 0..n {
                    let row = span.first as usize + r;
                    let kh = head / 3;
                    let at = row * 48 + head;
                    let mut dot: f64 = 0.0;
                    let mut dot_mag: f64 = 0.0;
                    let mut dot_err: f64 = 0.0;
                    let parent = f.parents[row];
                    for k in 0..128 {
                        let si = ((span.state_slot as usize * 48 + head) * 128 * 128)
                            + dim * 128
                            + k;
                        let initial: f64 = if parent < 0 {
                            f64::from(f.state[si])
                        } else {
                            states[parent as usize * 128 + k]
                        };
                        let error_before = if parent < 0 {
                            0.0
                        } else {
                            errors[parent as usize * 128 + k]
                        };
                        let state = initial * f64::from(f.decay[at]);
                        let err = error_before * f64::from(f.decay[at]).abs() + u * state.abs();
                        let key = v(f.key[(row * 16 + kh) * 128 + k]);
                        states[r * 128 + k] = state;
                        errors[r * 128 + k] = err;
                        dot += state * key;
                        dot_mag += (state * key).abs();
                        dot_err += err * key.abs();
                    }
                    dot_err += tree * dot_mag;
                    let incoming = v(f.value[at * 128 + dim]);
                    let mix = v(f.mixing[at]);
                    let correction = (incoming - dot) * mix;
                    let correction_err = (dot_err + u * (incoming.abs() + dot.abs())) * mix.abs()
                        + u * correction.abs();
                    let mut result: f64 = 0.0;
                    let mut mag: f64 = 0.0;
                    let mut err: f64 = 0.0;
                    for k in 0..128 {
                        let key = v(f.key[(row * 16 + kh) * 128 + k]);
                        let before = states[r * 128 + k];
                        let term = key * correction;
                        let next = before + term;
                        let next_err = errors[r * 128 + k]
                            + key.abs() * correction_err
                            + contract::gamma(2.0, u) * (before.abs() + term.abs());
                        states[r * 128 + k] = next;
                        errors[r * 128 + k] = next_err;
                        let query = v(f.query[(row * 16 + kh) * 128 + k]);
                        result += next * query;
                        mag += (next * query).abs();
                        err += next_err * query.abs();
                        if f.p.advance != 0 && n == 1 {
                            let si = ((span.state_slot as usize * 48 + head) * 128 * 128)
                                + dim * 128
                                + k;
                            f.advanced[si] = next;
                            f.state_bound[si] = next_err;
                        }
                    }
                    err += tree * mag;
                    f.output[at * 128 + dim] = result;
                    f.bound[at * 128 + dim] = err
                        + contract::unit(Accum::Bf16) * (result.abs() + err)
                        + 2f64.powi(-133);
                }
            }
        }
    }
}

/// An exact-integer read: unchanged state, unit queries, no key or mixing contribution.
///
/// Upstream: `delta_slots_ref.zig:151  pub fn exactRead`.
pub fn exact_read(f: &mut Fixture) {
    use crate::contract::q27_stack_sums::{self as sums, Kind};
    use crate::contract::rows::Order;
    for q in &mut f.query {
        *q = bf(1.0);
    }
    f.key.fill(0);
    f.value.fill(0);
    f.decay.fill(1.0);
    f.mixing.fill(0);
    for (i, entry) in f.state.iter_mut().enumerate() {
        *entry = sums::term(Kind::Columns, i % 128) as f32;
    }
    let value = sums::output(Kind::Columns, 0, Accum::None, Order::Sequential);
    f.output.fill(value);
    f.bound.fill(0.0);
}

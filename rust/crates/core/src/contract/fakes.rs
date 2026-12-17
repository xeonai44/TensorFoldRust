//! CPU kernels for the contract's own tests: correct row operations and one
//! planted fault for each gate.
//!
//! Port of `zig/src/core/contract/fakes.zig` (236 lines). Upstream's
//! `anyopaque` context and function-pointer vtable become a raw-pointer
//! [`Hooks`] impl (the test keeps the fake alive for its kernel, as upstream
//! does), the allocator is gone (the fake owns its buffers), and the fp16
//! fault accumulates in the stream's own bf16 rounding because Rust's `f16`
//! is unstable.

use crate::bf16_round;
use crate::contract::gates::{self, Hooks, Kernel};
use crate::contract::rows::{Fill, Op, Order, Rows};
use crate::contract::{self as c, Accum, Elem, Gate, Shape, Spec, Tile};

/// What a CPU kernel gets wrong: nothing, max dropping NaN, order by run, a
/// lost tail, fp16 sums, a write to its input.
///
/// Upstream: `fakes.zig:8  pub const Fault`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    Fmax,
    Unordered,
    Tail,
    Fp16,
    WritesInput,
}

/// A CPU kernel with one planted fault.
///
/// Upstream: `fakes.zig:10  pub const Fake`.
pub struct Fake {
    pub op: Op,
    pub fault: Fault,
    pub r: Option<Rows>,
    pub out: Vec<u8>,
    pub seen: Vec<u8>,
    pub runs: usize,
}

impl Fake {
    /// A correct kernel for `op`.
    pub fn new(op: Op) -> Fake {
        Fake {
            op,
            fault: Fault::None,
            r: None,
            out: Vec::new(),
            seen: Vec::new(),
            runs: 0,
        }
    }

    /// Drop the prepared buffers.
    ///
    /// Upstream: `fakes.zig:19  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.r = None;
        self.out.clear();
        self.seen.clear();
    }

    /// Prepare rows for a shape and poison the output.
    ///
    /// Upstream: `fakes.zig:32  fn prepare`.
    fn prepare(&mut self, shape: Shape, fill: Fill, seed: u64) -> Result<bool, gates::Fail> {
        self.deinit();
        let mut r = Rows::init(self.op, shape);
        r.fill(fill, seed);
        let outputs = r.outputs();
        self.r = Some(r);
        self.out = vec![0xff; 4 * outputs];
        let r = self.r.as_ref().unwrap();
        self.seen = vec![0; 2 * (r.x.len() + r.w.len())];
        Ok(true)
    }

    /// One launch over the prepared rows.
    ///
    /// Upstream: `fakes.zig:43  fn run`.
    fn run(&mut self) -> Result<(), gates::Fail> {
        let r = self.r.as_ref().unwrap();
        let k = r.shape.k;
        self.runs += 1;
        for row in 0..r.shape.rows {
            let x = &r.x[row * k..][..k];
            let mut y: f32 = 0.0;
            if r.op == Op::Max {
                y = f32::NEG_INFINITY;
                for h in x {
                    let v = c::from_bf16(*h);
                    y = if self.fault == Fault::Fmax {
                        fmax(y, v)
                    } else if v.is_nan() || y.is_nan() {
                        f32::NAN
                    } else {
                        y.max(v)
                    };
                }
            } else {
                // upstream accumulates the fp16 fault in f16; the port uses the
                // stream's own bf16 rounding (Rust's `f16` is unstable)
                let mut h16: f32 = 0.0;
                let end = if self.fault == Fault::Tail && k % 32 != 0 {
                    k - 1
                } else {
                    k
                };
                for j in 0..end {
                    let i = if self.fault == Fault::Unordered {
                        (j + self.runs * 7) % end
                    } else {
                        j
                    };
                    let t = c::from_bf16(x[i])
                        * if r.op == Op::Dot {
                            c::from_bf16(r.w[i])
                        } else {
                            1.0
                        };
                    y += t;
                    h16 = bf16_round::round32(h16 + t);
                }
                if self.fault == Fault::Fp16 {
                    y = h16;
                }
            }
            self.out[4 * row..][..4].copy_from_slice(&y.to_bits().to_le_bytes());
        }
        if self.fault == Fault::WritesInput {
            self.r.as_mut().unwrap().x[0] = 0;
        }
        Ok(())
    }
}

/// IEEE maxNum, as C's fmax and Metal's max: a NaN operand loses to a number.
///
/// Upstream: `fakes.zig:113  fn fmax`.
fn fmax(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    a.max(b)
}

/// The reduction depth of the fake's spec.
///
/// Upstream: `fakes.zig:119  fn chain`.
fn chain(s: Shape) -> usize {
    s.k
}

/// The shapes the fakes are served at.
const SERVED: [Shape; 2] = [
    Shape {
        rows: 8,
        n: 1,
        k: 4096,
    },
    Shape {
        rows: 3,
        n: 1,
        k: 640,
    },
];

/// The fake's registration.
///
/// Upstream: `fakes.zig:123  fn spec`.
fn spec(name: &str, op: Op) -> Spec<'static> {
    Spec {
        accum: if op == Op::Max {
            Accum::None
        } else {
            Accum::F32
        },
        tiles: [
            Tile {
                size: 16,
                ..Tile::default()
            },
            Tile::default(),
            Tile {
                size: 32,
                ..Tile::default()
            },
        ],
        ..Spec::new(name.to_string(), Accum::F32, chain, Elem::F32, &SERVED)
    }
}

/// The kernel's hooks: a pointer back to the fake the test owns, as
/// upstream's vtable context is.
struct HooksOf(*mut Fake);

impl Hooks for HooksOf {
    fn prepare(&mut self, shape: Shape, fill: Fill, seed: u64) -> Result<bool, gates::Fail> {
        // Safety: the fake outlives its kernel (the test keeps it alive).
        unsafe { (*self.0).prepare(shape, fill, seed) }
    }

    fn run(&mut self) -> Result<(), gates::Fail> {
        // Safety: as above.
        unsafe { (*self.0).run() }
    }

    fn output(&mut self) -> Result<&[u8], gates::Fail> {
        // Safety: as above.
        Ok(unsafe { &(*self.0).out })
    }

    fn inputs(&mut self) -> Result<&[u8], gates::Fail> {
        // Safety: as above.
        let Fake { r, seen, .. } = unsafe { &mut *self.0 };
        let r = r.as_ref().unwrap();
        let n = r.x.len();
        for (i, v) in r.x.iter().enumerate() {
            seen[2 * i..][..2].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in r.w.iter().enumerate() {
            seen[2 * n + 2 * i..][..2].copy_from_slice(&v.to_le_bytes());
        }
        Ok(seen)
    }

    fn intact(&mut self) -> Result<bool, gates::Fail> {
        Ok(true)
    }

    fn overlap(&mut self) -> bool {
        false
    }

    fn count(&mut self) -> usize {
        // Safety: as above.
        unsafe { (*self.0).r.as_ref().unwrap().outputs() }
    }

    fn reference(&mut self, want: &mut [f64], mag: &mut [f64]) -> Result<(), gates::Fail> {
        // Safety: as above.
        unsafe { (*self.0).r.as_ref().unwrap().reference(want, mag) };
        Ok(())
    }

    fn has_simulate(&self) -> bool {
        true
    }

    fn simulate(&mut self, acc: Accum, order: Order, out: &mut [f64]) -> Result<(), gates::Fail> {
        // Safety: as above.
        unsafe { (*self.0).r.as_ref().unwrap().simulate(acc, order, out) }
            .map_err(|e| Box::new(e) as gates::Fail)
    }
}

impl Fake {
    /// The kernel this fake drives.
    ///
    /// Upstream: `fakes.zig:107  pub fn kernel`.
    pub fn kernel(f: &mut Fake, name: &'static str, control: Option<Gate>) -> Kernel<'static> {
        Kernel {
            spec: spec(name, f.op),
            hooks: Box::new(HooksOf(f as *mut Fake)),
            control,
            input_group: None,
            init_error: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::gates::Tally;
    use std::sync::atomic::Ordering;

    fn op_name(op: Op) -> &'static str {
        match op {
            Op::Sum => "sum",
            Op::Dot => "dot",
            Op::Max => "max",
            _ => "other",
        }
    }

    fn fault_name(fault: Fault) -> &'static str {
        match fault {
            Fault::None => "none",
            Fault::Fmax => "fmax",
            Fault::Unordered => "unordered",
            Fault::Tail => "tail",
            Fault::Fp16 => "fp16",
            Fault::WritesInput => "writes_input",
        }
    }

    /// Upstream: `fakes.zig:134  test "correct CPU kernels pass gates 1-4 and
    /// every planted fault goes red at its gate"`.
    #[test]
    fn correct_cpu_kernels_pass_gates_1_4_and_every_planted_fault_goes_red_at_its_gate() {
        let mut good = [Fake::new(Op::Sum), Fake::new(Op::Dot), Fake::new(Op::Max)];
        let mut bad = [
            Fake {
                fault: Fault::Fmax,
                ..Fake::new(Op::Max)
            },
            Fake {
                fault: Fault::Unordered,
                ..Fake::new(Op::Sum)
            },
            Fake {
                fault: Fault::WritesInput,
                ..Fake::new(Op::Sum)
            },
            Fake {
                fault: Fault::Tail,
                ..Fake::new(Op::Sum)
            },
            Fake {
                fault: Fault::Fp16,
                ..Fake::new(Op::Dot)
            },
        ];
        let want = [
            Gate::Nonfinite,
            Gate::Repeat,
            Gate::Repeat,
            Gate::Shapes,
            Gate::Sums,
        ];
        let mut ks: Vec<Kernel<'static>> = Vec::new();
        for f in good.iter_mut() {
            let name = op_name(f.op);
            ks.push(Fake::kernel(f, name, None));
        }
        for (f, gate) in bad.iter_mut().zip(want) {
            let name = fault_name(f.fault);
            ks.push(Fake::kernel(f, name, Some(gate)));
        }
        let mut t = Tally::default();
        gates::QUIET.store(true, Ordering::Relaxed);
        let result = gates::run_all(&mut ks, 0x5eed, &mut t);
        gates::QUIET.store(false, Ordering::Relaxed);
        result.unwrap();
        assert_eq!(t.passed, 3);
        assert_eq!(t.caught, 5);
        assert_eq!(t.problems(), 0);
    }

    /// Upstream: `fakes.zig:159  test "initialization failures are tallied
    /// and later kernels and controls still run"`.
    #[test]
    fn initialization_failures_are_tallied_and_later_kernels_and_controls_still_run() {
        let mut f1 = Fake::new(Op::Sum);
        let mut f2 = Fake::new(Op::Sum);
        let mut f3 = Fake::new(Op::Sum);
        let mut k1 = Fake::kernel(&mut f1, "missing library", None);
        k1.init_error = Some("NoFunction".to_string());
        let mut k2 = Fake::kernel(&mut f2, "missing control library", Some(Gate::Shapes));
        k2.init_error = Some("NoFunction".to_string());
        let mut ks = [k1, k2, Fake::kernel(&mut f3, "after missing library", None)];
        gates::QUIET.store(true, Ordering::Relaxed);
        let result = gates::run_all(&mut ks, 0x5eed, &mut Tally::default());
        gates::QUIET.store(false, Ordering::Relaxed);
        result.unwrap();
        // run_all's tally is not handed back above, so wrap it properly
        let mut t = Tally::default();
        gates::QUIET.store(true, Ordering::Relaxed);
        let result = gates::run_all(&mut ks, 0x5eed, &mut t);
        gates::QUIET.store(false, Ordering::Relaxed);
        result.unwrap();
        assert_eq!(t.kernels, 2);
        assert_eq!(t.failed, 1);
        assert_eq!(t.passed, 1);
        assert_eq!(t.controls, 1);
        assert_eq!(t.missed, 1);
        assert_eq!(t.problems(), 2);
        assert!(f3.runs > 0);
    }

    /// Upstream: `fakes.zig:178  test "a tail fault passes at whole tiles:
    /// the edges are what catch it"`.
    #[test]
    fn a_tail_fault_passes_at_whole_tiles_the_edges_are_what_catch_it() {
        let mut f = Fake {
            fault: Fault::Tail,
            ..Fake::new(Op::Sum)
        };
        let mut k = Fake::kernel(&mut f, "tail at tiles only", None);
        k.spec.tiles = [Tile::default(); 3];
        k.spec.served = &[Shape {
            rows: 4,
            n: 1,
            k: 4096,
        }];
        gates::QUIET.store(true, Ordering::Relaxed);
        let v = gates::shapes(&mut k, 1);
        gates::QUIET.store(false, Ordering::Relaxed);
        assert_eq!(v.unwrap(), gates::Verdict::Pass);
    }
}

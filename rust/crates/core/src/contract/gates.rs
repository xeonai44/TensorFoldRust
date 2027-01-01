//! Gates 1-4 over a registered kernel's hooks (gate 5, the limits, is
//! limits.zig): each prints one line a kernel.
//!
//! Port of `zig/src/core/contract/gates.zig` (410 lines). Upstream's
//! function-pointer vtable is the [`Hooks`] trait (its optional slots are
//! defaulted methods that refuse), the `Kernel` record owns the spec and
//! the hooks, and the comptime `hooks(T)` bridge becomes one trait impl per
//! test fixture.

use crate::contract::{self, Accum, Class, Gate, Shape, Spec};
use crate::contract::rows::{Fill, Order};
use std::sync::atomic::{AtomicBool, Ordering};

pub mod hc_activation_cases;
pub mod hc_pointwise_cases;
pub mod weight_only_cases;

/// Host tests of the gates themselves set this, so a planted fault's FAIL
/// line never reads as a real one (upstream gates.zig:12 quiet).
pub static QUIET: AtomicBool = AtomicBool::new(false);

/// A gate's outcome (upstream gates.zig:14 Verdict).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Pass,
    Fail,
    Na,
}

/// The hooks' failure: any error, as upstream's `anyerror`.
pub type Fail = Box<dyn std::error::Error>;

/// A derived bound that is not finite or not ordered (upstream's
/// `error.InvalidErrorBound`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidErrorBound;

impl std::fmt::Display for InvalidErrorBound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidErrorBound")
    }
}

impl std::error::Error for InvalidErrorBound {}

/// The hooks a kernel's test gives the harness; the harness owns no device
/// memory (upstream gates.zig:29 VTable). The optional hooks' defaults
/// stand for upstream's null pointers: the harness treats a hook that
/// answers `Err` as absent.
pub trait Hooks {
    /// Inputs for a shape filled as asked (seeded), outputs poisoned and
    /// guarded; false when the shape is refused.
    fn prepare(&mut self, shape: Shape, fill: Fill, seed: u64) -> Result<bool, Fail>;
    /// One launch on the prepared buffers, waited for.
    fn run(&mut self) -> Result<(), Fail>;
    /// The bytes the last run wrote, on the host.
    fn output(&mut self) -> Result<&[u8], Fail>;
    /// Every input's bytes now, on the host: a run must leave them as
    /// prepared.
    fn inputs(&mut self) -> Result<&[u8], Fail>;
    /// The guard bytes around every output still hold their pattern.
    fn intact(&mut self) -> Result<bool, Fail>;
    /// Some output range overlaps some input range in the call as bound.
    fn overlap(&mut self) -> bool;
    /// Output elements of the prepared call.
    fn count(&mut self) -> usize;
    /// Float64 outputs of the prepared inputs, and each one's sums' term
    /// magnitude (the bound's mag).
    fn reference(&mut self, want: &mut [f64], mag: &mut [f64]) -> Result<(), Fail>;

    /// A derived absolute error allowance for every output; `Err` keeps
    /// the registered generic formula.
    fn bounds(&mut self, _want: &[f64], _mag: &[f64], _allow: &mut [f64]) -> Result<(), Fail> {
        Err(Box::new(Absent))
    }
    /// Signed pointwise endpoints, checked in addition to the
    /// reference-distance allowance.
    fn intervals(&mut self, _low: &mut [f64], _high: &mut [f64]) -> Result<(), Fail> {
        Err(Box::new(Absent))
    }
    /// The outputs if every sum ran in an accumulator, in an order (gate
    /// 4); `Err` means no sums to simulate.
    fn simulate(&mut self, _acc: Accum, _order: Order, _out: &mut [f64]) -> Result<(), Fail> {
        Err(Box::new(Absent))
    }
    /// A raw output or a stated NaN rule checks itself at a gate: None
    /// when it holds, else what failed.
    fn check(&mut self, _at: Gate) -> Result<Option<String>, Fail> {
        Ok(None)
    }
    /// A replacement's baseline: the replaced kernel's bytes on the
    /// prepared inputs.
    fn replaced(&mut self) -> Result<&[u8], Fail> {
        Err(Box::new(Absent))
    }
    /// Frees the device buffers and host copies the last `prepare` left;
    /// called once a kernel's gates are done.
    fn release(&mut self) {}

    // The port's presence flags for upstream's optional pointers: a
    // fixture that overrides a hook also answers true here, so the
    // harness can tell an absent hook from a hook that failed.

    /// Upstream's optional `check` pointer is present (a kernel that checks
    /// itself replaces gates 1 and 3's float64 comparison with its own check;
    /// gates.zig:125, :153, :232).
    fn has_check(&self) -> bool {
        false
    }

    fn has_bounds(&self) -> bool {
        false
    }

    fn has_intervals(&self) -> bool {
        false
    }

    fn has_simulate(&self) -> bool {
        false
    }

    fn has_replaced(&self) -> bool {
        false
    }
}

/// The optional hooks' absent marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Absent;

impl std::fmt::Display for Absent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("absent")
    }
}

impl std::error::Error for Absent {}

/// A registered kernel: its spec, its test's hooks over the buffers it
/// owns, and (a planted control) the gate it fails (upstream gates.zig:17
/// Kernel).
pub struct Kernel<'a> {
    pub spec: Spec<'a>,
    pub hooks: Box<dyn Hooks>,
    pub control: Option<Gate>,
    /// Related diagnostic arms share fixture inputs while keeping
    /// separate names and verdicts.
    pub input_group: Option<&'a str>,
    /// An initialization error to tally without reading the hooks.
    pub init_error: Option<String>,
}

fn say(v: Verdict, at: Gate, name: &str, text: &str) -> Verdict {
    if !QUIET.load(Ordering::Relaxed) {
        let word = match v {
            Verdict::Pass => "PASS",
            Verdict::Fail => "FAIL",
            Verdict::Na => "N/A ",
        };
        eprintln!("{word} {at:?} {name}: {text}");
    }
    v
}

/// A shape for the single-shape gates: the first served one with `lo` to
/// `hi` rows (upstream gates.zig:142 small).
fn small(s: &Spec<'_>, lo: usize, hi: usize) -> Shape {
    let mut x = s.served[0];
    x.rows = x.rows.clamp(lo, hi);
    x
}

/// Gate 1: NaN and both infinities at known inputs; every output's class
/// equals the float64 reference's (upstream gates.zig:149 nonfinite).
pub fn nonfinite(k: &mut Kernel<'_>, seed: u64) -> Result<Verdict, Fail> {
    let name = k.spec.name.clone();
    let shape = small(&k.spec, 5, 8);
    if !k.hooks.prepare(shape, Fill::Nonfinite, seed)? {
        return Ok(say(Verdict::Fail, Gate::Nonfinite, &name, "refused a served shape"));
    }
    k.hooks.run()?;
    if let Some(why) = k.hooks.check(Gate::Nonfinite)? {
        return Ok(say(Verdict::Fail, Gate::Nonfinite, &name, &why));
    }
    if k.hooks.has_check() {
        let rule = match k.spec.nan {
            contract::Nan::Stated(text) => text,
            contract::Nan::Propagate => "outputs equal the float64 reference's bytes",
        };
        return Ok(say(Verdict::Pass, Gate::Nonfinite, &name, &format!("the stated rule holds: {rule}")));
    }
    let n = k.hooks.count();
    let mut want = vec![0f64; n];
    let mut mag = vec![0f64; n];
    k.hooks.reference(&mut want, &mut mag)?;
    let mut planted = 0usize;
    let mut differ = 0usize;
    let mut first = n;
    {
        let out = k.hooks.output()?;
        let out_elem = k.spec.out;
        for (i, w) in want.iter().enumerate() {
            if contract::class_of(*w) != Class::Finite {
                planted += 1;
            }
            if contract::class_of(contract::read(out_elem, out, i)) != contract::class_of(*w) {
                differ += 1;
                if first == n {
                    first = i;
                }
            }
        }
        if planted == 0 || planted == n {
            return Ok(say(Verdict::Fail, Gate::Nonfinite, &name, &format!("the planted values make {planted} of {n} reference outputs non-finite: no proof")));
        }
        if differ > 0 {
            return Ok(say(Verdict::Fail, Gate::Nonfinite, &name, &format!("{differ} of {n} outputs differ in class; first at {first}: {:?} where float64 gives {:?}", contract::class_of(contract::read(out_elem, out, first)), contract::class_of(want[first]))));
        }
    }
    Ok(say(Verdict::Pass, Gate::Nonfinite, &name, &format!("{planted} non-finite and {} finite outputs match the float64 classes", n - planted)))
}

/// Gate 2: five runs give the same bytes, leave the inputs and guards as
/// they were, and bind no output over an input (upstream gates.zig:184
/// repeat).
pub fn repeat(k: &mut Kernel<'_>, seed: u64) -> Result<Verdict, Fail> {
    let name = k.spec.name.clone();
    let shape = small(&k.spec, 1, 64);
    if !k.hooks.prepare(shape, Fill::Random, seed)? {
        return Ok(say(Verdict::Fail, Gate::Repeat, &name, "refused a served shape"));
    }
    let before = k.hooks.inputs()?.to_vec();
    k.hooks.run()?;
    let first = k.hooks.output()?.to_vec();
    let mut differ = 0usize;
    let mut at = 0usize;
    for _ in 1..5 {
        k.hooks.run()?;
        let got = k.hooks.output()?;
        if first != got {
            if differ == 0 {
                at = first.iter().zip(got).position(|(a, b)| a != b).unwrap_or(0);
            }
            differ += 1;
        }
    }
    if differ > 0 {
        return Ok(say(Verdict::Fail, Gate::Repeat, &name, &format!("{differ} of 4 repeats differ from the first run's bytes, first at byte {at}")));
    }
    if before != k.hooks.inputs()? {
        return Ok(say(Verdict::Fail, Gate::Repeat, &name, "a run changed its inputs"));
    }
    if !k.hooks.intact()? {
        return Ok(say(Verdict::Fail, Gate::Repeat, &name, "a run wrote outside its outputs"));
    }
    if k.hooks.overlap() && !k.spec.in_place {
        return Ok(say(Verdict::Fail, Gate::Repeat, &name, "an output overlaps an input and the spec does not declare in place"));
    }
    Ok(say(Verdict::Pass, Gate::Repeat, &name, &format!("five runs byte-identical ({} bytes), inputs and guards untouched, no overlap", first.len())))
}

/// Gate 3: the served shapes and their edges against float64 within the
/// declared bound, or a replaced kernel's bits (upstream gates.zig:210
/// shapes).
pub fn shapes(k: &mut Kernel<'_>, seed: u64) -> Result<Verdict, Fail> {
    let name = k.spec.name.clone();
    let list = contract::shapes(&k.spec);
    let mut worst: f64 = 0.0;
    let mut ran = 0usize;
    let mut refused = 0usize;
    for (si, shape) in list.iter().enumerate() {
        if !k.hooks.prepare(*shape, Fill::Random, seed.wrapping_add(si as u64))? {
            if si < k.spec.served.len() {
                return Ok(say(Verdict::Fail, Gate::Shapes, &name, &format!("refused served shape {}x{}x{}", shape.rows, shape.n, shape.k)));
            }
            refused += 1;
            continue;
        }
        k.hooks.run()?;
        ran += 1;
        if let Some(what) = k.spec.replaces {
            let out = k.hooks.output()?.to_vec();
            if !k.hooks.has_replaced() {
                return Ok(say(Verdict::Fail, Gate::Shapes, &name, &format!("replaces {what} but its test gives no baseline")));
            }
            let want = k.hooks.replaced()?.to_vec();
            if out != want {
                let at = out.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
                return Ok(say(Verdict::Fail, Gate::Shapes, &name, &format!("at {}x{}x{} its bytes differ from {what}'s from byte {at}", shape.rows, shape.n, shape.k)));
            }
            continue;
        }
        if let Some(why) = k.hooks.check(Gate::Shapes)? {
            return Ok(say(Verdict::Fail, Gate::Shapes, &name, &format!("at {}x{}x{}: {why}", shape.rows, shape.n, shape.k)));
        }
        if k.hooks.has_check() {
            continue;
        }
        let n = k.hooks.count();
        let mut want = vec![0f64; n];
        let mut mag = vec![0f64; n];
        k.hooks.reference(&mut want, &mut mag)?;
        let mut allow = vec![0f64; n];
        allowances(k, *shape, &want, &mag, &mut allow, false)?;
        let out = k.hooks.output()?.to_vec();
        if !in_intervals(k, &out)? {
            return Ok(say(Verdict::Fail, Gate::Shapes, &name, "output leaves its signed pointwise interval"));
        }
        for (i, (w, limit)) in want.iter().zip(&allow).enumerate() {
            let got = contract::read(k.spec.out, &out, i);
            let q = if got == *w { 0.0 } else { (got - w).abs() / limit };
            if q.is_nan() || q > 1.0 {
                return Ok(say(Verdict::Fail, Gate::Shapes, &name, &format!("at {}x{}x{} output {i} is {got:e} where float64 gives {w:e}: {q:.2} of its bound", shape.rows, shape.n, shape.k)));
            }
            worst = worst.max(q);
        }
    }
    let how = if k.spec.replaces.is_some() {
        "bit-equal to the kernel it replaces"
    } else if k.hooks.has_check() {
        "exact by its own check"
    } else {
        "within the float64 bound"
    };
    Ok(say(Verdict::Pass, Gate::Shapes, &name, &format!("{ran} shapes {how} (worst {worst:.3} of the bound), {refused} edges refused by the kernel")))
}

fn allowances(
    k: &mut Kernel<'_>,
    shape: Shape,
    want: &[f64],
    mag: &[f64],
    allow: &mut [f64],
    exact: bool,
) -> Result<(), Fail> {
    for (l, (w, m)) in allow.iter_mut().zip(want.iter().zip(mag)) {
        *l = if exact {
            contract::bound_exact(&k.spec, *w)
        } else {
            contract::bound(&k.spec, shape, *w, *m)
        };
    }
    if k.hooks.has_bounds() {
        k.hooks.bounds(want, mag, allow)?;
        for l in allow.iter() {
            if !l.is_finite() || *l < 0.0 {
                return Err(Box::new(InvalidErrorBound));
            }
        }
    }
    Ok(())
}

fn in_intervals(k: &mut Kernel<'_>, out: &[u8]) -> Result<bool, Fail> {
    if !k.hooks.has_intervals() {
        return Ok(true);
    }
    let n = k.hooks.count();
    let mut limits = vec![0f64; 2 * n];
    let (low, high) = limits.split_at_mut(n);
    k.hooks.intervals(low, high)?;
    for i in 0..n {
        let (l, h) = (low[i], high[i]);
        if !l.is_finite() || !h.is_finite() || l > h {
            return Err(Box::new(InvalidErrorBound));
        }
        let got = contract::read(k.spec.out, out, i);
        if got.is_nan() || got < l || got > h {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The worst |got - want| / allow over a row of outputs; a non-finite where
/// float64 is finite counts as infinite (upstream gates.zig:282 misses).
fn misses(got: &[f64], want: &[f64], allow: &[f64]) -> f64 {
    let mut most: f64 = 0.0;
    for ((g, w), l) in got.iter().zip(want).zip(allow) {
        most = most.max(if g == w {
            0.0
        } else if g.is_finite() || !w.is_finite() {
            (g - w).abs() / l
        } else {
            f64::INFINITY
        });
    }
    most
}

/// Gate 4: sums built so fp32 is exact in any order; fp16 and bf16 sums
/// proven to miss first, then the kernel run (upstream gates.zig:289 sums).
pub fn sums(k: &mut Kernel<'_>, seed: u64) -> Result<Verdict, Fail> {
    let s = &k.spec;
    let name = s.name.clone();
    let accum = s.accum;
    if accum != Accum::F32 {
        return Ok(say(Verdict::Na, Gate::Sums, &name, &format!("declares {accum:?} sums")));
    }
    let mut shape = s.served[0];
    for x in s.served {
        if x.k > shape.k {
            shape = *x;
        }
    }
    shape.rows = shape.rows.min(4);
    let exact = s.sums.exact;
    let need = [s.sums.f16, s.sums.bf16];
    let why = s.sums.why;
    if !k.hooks.prepare(shape, Fill::Stress, seed)? {
        return Ok(say(Verdict::Fail, Gate::Sums, &name, "refused a served shape"));
    }
    if !k.hooks.has_simulate() {
        return Ok(say(Verdict::Fail, Gate::Sums, &name, "declares fp32 sums but its test simulates none"));
    }
    let n = k.hooks.count();
    let mut buf = vec![0f64; 4 * n];
    let (want, rest) = buf.split_at_mut(n);
    let (allow, rest) = rest.split_at_mut(n);
    let (got, mag) = rest.split_at_mut(n);
    k.hooks.reference(want, mag)?;
    allowances(k, shape, want, mag, allow, exact)?;
    let mut margin = [f64::INFINITY, f64::INFINITY];
    for o in [Order::Sequential, Order::Pairwise, Order::Strided] {
        k.hooks.simulate(Accum::F32, o, got)?;
        if misses(got, want, allow).is_nan() || misses(got, want, allow) > 1.0 {
            return Ok(say(Verdict::Fail, Gate::Sums, &name, &format!("fp32 sums of its stress inputs leave the bound ({o:?} order)")));
        }
        for (acc, m) in [Accum::F16, Accum::Bf16].into_iter().zip(margin.iter_mut()) {
            k.hooks.simulate(acc, o, got)?;
            *m = m.min(misses(got, want, allow));
        }
    }
    for ((m, r), what) in margin.into_iter().zip(need).zip(["fp16", "bf16"]) {
        if m < r {
            return Ok(say(Verdict::Fail, Gate::Sums, &name, &format!("its stress inputs make {what} sums miss by only {m:.1}x (needs {r:.0}x)")));
        }
    }
    k.hooks.run()?;
    let out = k.hooks.output()?.to_vec();
    if !in_intervals(k, &out)? {
        return Ok(say(Verdict::Fail, Gate::Sums, &name, "output leaves its signed pointwise interval"));
    }
    for (i, g) in got.iter_mut().enumerate() {
        *g = contract::read(k.spec.out, &out, i);
    }
    let q = misses(got, want, allow);
    if q.is_nan() || q > 1.0 {
        return Ok(say(Verdict::Fail, Gate::Sums, &name, &format!("{q:.1}x over its exact-sum bound at k {}: not fp32 sums (fp16 would miss {:.0}x, bf16 {:.0}x)", shape.k, margin[0], margin[1])));
    }
    if need[1] == 0.0 || need[0] == 0.0 {
        return Ok(say(Verdict::Pass, Gate::Sums, &name, &format!("within its bound at k {}; fp16 sums would miss {:.0}x, bf16 {:.1}x ({why})", shape.k, margin[0], margin[1])));
    }
    Ok(say(Verdict::Pass, Gate::Sums, &name, &format!("{} at k {}, where fp16 sums would miss by {:.0}x and bf16 by {:.0}x", if exact { "exact sums" } else { "FP32 sums within their derived bound" }, shape.k, margin[0], margin[1])))
}

/// A kernel's or control's gates 1-4; a control must fail its own gate and
/// passes when it does (upstream gates.zig:331 Tally).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub kernels: usize,
    pub passed: usize,
    pub failed: usize,
    pub controls: usize,
    pub caught: usize,
    pub missed: usize,
    pub known: usize,
}

impl Tally {
    pub fn problems(&self) -> usize {
        self.failed + self.missed
    }
}

/// One gate by name (upstream gates.zig:345 one; the limits gate is
/// limits.zig's, answered N/A here).
pub fn one(which: Gate, k: &mut Kernel<'_>, seed: u64) -> Result<Verdict, Fail> {
    match which {
        Gate::Nonfinite => nonfinite(k, seed),
        Gate::Repeat => repeat(k, seed),
        Gate::Shapes => shapes(k, seed),
        Gate::Sums => sums(k, seed),
        Gate::Limits => Ok(Verdict::Na),
    }
}

/// By default names select independent fixtures; a group gives related
/// diagnostic arms identical inputs (upstream gates.zig:356 inputSeed).
pub fn input_seed(seed: u64, name: &str, group: Option<&str>) -> u64 {
    crate::wyhash::Wyhash::hash(seed, group.unwrap_or(name).as_bytes())
}

/// Gates 1-4 on each kernel, and each control at its own gate (which must
/// fail) (upstream gates.zig:361 runAll).
pub fn run_all(kernels: &mut [Kernel<'_>], seed: u64, t: &mut Tally) -> Result<(), Fail> {
    let quiet = || QUIET.load(Ordering::Relaxed);
    for k in kernels.iter_mut() {
        if let Some(err) = &k.init_error {
            if let Some(gate) = k.control {
                t.controls += 1;
                t.missed += 1;
                if !quiet() {
                    eprintln!("CONTROL ERROR {}: {err} at {gate:?}, so it proves nothing", k.spec.name);
                }
            } else {
                t.kernels += 1;
                t.failed += 1;
                if !quiet() {
                    eprintln!("FAIL init {}: {err}", k.spec.name);
                }
            }
            continue;
        }
        let s = input_seed(seed, &k.spec.name, k.input_group);
        if let Some(g) = k.control {
            t.controls += 1;
            let v = match one(g, k, s) {
                Ok(v) => v,
                Err(err) => {
                    if !quiet() {
                        eprintln!("CONTROL ERROR {}: {err} at {g:?}, so it proves nothing", k.spec.name);
                    }
                    Verdict::Na
                }
            };
            if v == Verdict::Fail {
                t.caught += 1;
                if !quiet() {
                    eprintln!("CONTROL {}: red at {g:?}, as planted", k.spec.name);
                }
            } else {
                t.missed += 1;
                if !quiet() {
                    eprintln!("CONTROL MISSED {}: {g:?} did not go red", k.spec.name);
                }
            }
            k.hooks.release();
            continue;
        }
        t.kernels += 1;
        let mut bad = false;
        for g in [Gate::Nonfinite, Gate::Repeat, Gate::Shapes, Gate::Sums] {
            let v = match one(g, k, s) {
                Ok(v) => v,
                Err(err) => {
                    if !quiet() {
                        eprintln!("FAIL {g:?} {}: {err}", k.spec.name);
                    }
                    Verdict::Fail
                }
            };
            let known = k.spec.known.is_some_and(|kn| kn.gate == g);
            if known && v == Verdict::Fail {
                t.known += 1;
                if !quiet() {
                    eprintln!("KNOWN {g:?} {}: {}", k.spec.name, k.spec.known.expect("known").finding);
                }
            } else if known {
                bad = true;
                if !quiet() {
                    eprintln!("FAIL {g:?} {}: passes now; drop its known finding", k.spec.name);
                }
            } else if v == Verdict::Fail {
                bad = true;
            }
        }
        if bad {
            t.failed += 1;
        } else {
            t.passed += 1;
        }
        k.hooks.release();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::Elem;

    /// A tiny fixture: a 4-element bf16 output that writes its inputs back,
    /// with an in-place flag and a stable reference.
    struct Fixture {
        shape: Shape,
        prepared: bool,
        inputs: Vec<u8>,
        output: Vec<u8>,
        in_place: bool,
    }

    impl Fixture {
        fn new() -> Fixture {
            Fixture {
                shape: Shape { rows: 1, n: 1, k: 4 },
                prepared: false,
                inputs: vec![0; 8],
                output: vec![0; 8],
                in_place: false,
            }
        }
    }

    impl Hooks for Fixture {
        fn prepare(&mut self, shape: Shape, fill: Fill, _seed: u64) -> Result<bool, Fail> {
            self.shape = shape;
            self.prepared = true;
            self.inputs = (0..shape.k * 2).map(|i| i as u8).collect();
            if fill == Fill::Nonfinite {
                // a NaN and an infinity among the bf16 inputs (the gates'
                // planted values, as upstream's fixtures plant them)
                self.inputs[0..2].copy_from_slice(&0x7FC0u16.to_le_bytes());
                self.inputs[2..4].copy_from_slice(&0x7F80u16.to_le_bytes());
            }
            Ok(true)
        }
        fn run(&mut self) -> Result<(), Fail> {
            // the identity kernel: the output reads the inputs
            self.output = self.inputs.clone();
            Ok(())
        }
        fn output(&mut self) -> Result<&[u8], Fail> {
            Ok(&self.output)
        }
        fn inputs(&mut self) -> Result<&[u8], Fail> {
            Ok(&self.inputs)
        }
        fn intact(&mut self) -> Result<bool, Fail> {
            Ok(true)
        }
        fn overlap(&mut self) -> bool {
            self.in_place
        }
        fn count(&mut self) -> usize {
            self.shape.k
        }
        fn reference(&mut self, want: &mut [f64], mag: &mut [f64]) -> Result<(), Fail> {
            for (i, (w, m)) in want.iter_mut().zip(mag.iter_mut()).enumerate() {
                *w = contract::read(Elem::Bf16, &self.inputs, i);
                *m = w.abs();
            }
            Ok(())
        }
    }

    fn fixture_kernel<'a>(spec: Spec<'a>, control: Option<Gate>) -> Kernel<'a> {
        Kernel {
            spec,
            hooks: Box::new(Fixture::new()),
            control,
            input_group: None,
            init_error: None,
        }
    }

    fn spec() -> Spec<'static> {
        Spec::new(
            "identity",
            Accum::F32,
            |_| 1,
            Elem::Bf16,
            &[Shape { rows: 1, n: 1, k: 4 }],
        )
    }

    #[test]
    fn the_identity_kernels_gates_pass_and_a_planted_control_goes_red() {
        QUIET.store(true, Ordering::Relaxed);
        let mut k = fixture_kernel(spec(), None);
        // gate 1: the nonfinite fill is the fixture's identity, so its
        // classes match the reference exactly
        assert_eq!(nonfinite(&mut k, 1).unwrap(), Verdict::Pass);
        assert_eq!(repeat(&mut k, 1).unwrap(), Verdict::Pass);
        assert_eq!(shapes(&mut k, 1).unwrap(), Verdict::Pass);
        // the sums gate: no simulate hook, so it refuses
        assert_eq!(sums(&mut k, 1).unwrap(), Verdict::Fail);
        // a control at the repeat gate: the fixture never fails repeat, so
        // the control is missed
        let mut tally = Tally::default();
        let control = fixture_kernel(spec(), Some(Gate::Repeat));
        run_all(&mut [control], 1, &mut tally).unwrap();
        assert_eq!(tally.missed, 1);
        assert_eq!(tally.problems(), 1);
        // an init error on a control is missed, on a kernel failed
        let mut tally = Tally::default();
        let mut bad = fixture_kernel(spec(), None);
        bad.init_error = Some("no device".into());
        run_all(&mut [bad], 1, &mut tally).unwrap();
        assert_eq!(tally.failed, 1);
        QUIET.store(false, Ordering::Relaxed);
    }

    #[test]
    fn the_seed_groups_by_name_or_group() {
        assert_eq!(input_seed(7, "a", None), input_seed(7, "a", None));
        assert_ne!(input_seed(7, "a", None), input_seed(7, "b", None));
        assert_eq!(input_seed(7, "a", Some("g")), input_seed(7, "b", Some("g")));
    }
}

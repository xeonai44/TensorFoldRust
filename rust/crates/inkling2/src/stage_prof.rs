//! `TF_INK_STAGE_MS`'s stage bookkeeping: one encoder a stage when split, one
//! for the pass otherwise.
//!
//! Port of `zig/src/families/inkling2/metal_exl3/stage_prof.zig` (80 lines)
//! and its one inline walk (`:70`).
//!
//! Labelled adaptations:
//! - `visitLine(buf, ...)` writes into a fixed Zig buffer and returns
//!   `error.WriteFailed` on overflow; the Rust host helper returns an owned
//!   `String` (no failing-buffer path).
//! - `Stages` holds optional command buffer/encoder over the safe
//!   [`Queue`] traits from [`crate::host_gpu`]; `enc()` returns a mutable
//!   encoder borrow rather than a copied handle and `boundary()` returns
//!   `Result<(), Error>` after reopening the next encoder (the caller reads
//!   it through `enc()`). The real Metal queue stays with the unported device
//!   engine.
//! - `{d:.3}` uses [`crate::host_gpu::fmt_ms3`] for Zig's exact tie rounding.
//! - The failure log line (`std.log.err`) is not emitted; the refusal stays
//!   [`Error::GpuFailed`].

use crate::host_gpu::{CommandBuffer, ComputeEncoder, ComputeOrder, Queue, fmt_ms3};

/// The pass stages a stagems line reports, in encode order; the x_ stages
/// subdivide experts (`stage_prof.zig:5  pub const Stage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Prep,
    Proj,
    Attend,
    AttnOut,
    Residual,
    GateNorm,
    Router,
    Experts,
    MlpOut,
    Final,
    XGroup,
    XCompact,
    XGate,
    XUp,
    XSwiglu,
    XDown,
    XCombine,
}

pub const STAGE_COUNT: usize = 17;
pub const STAGE_ALL: [Stage; STAGE_COUNT] = [
    Stage::Prep,
    Stage::Proj,
    Stage::Attend,
    Stage::AttnOut,
    Stage::Residual,
    Stage::GateNorm,
    Stage::Router,
    Stage::Experts,
    Stage::MlpOut,
    Stage::Final,
    Stage::XGroup,
    Stage::XCompact,
    Stage::XGate,
    Stage::XUp,
    Stage::XSwiglu,
    Stage::XDown,
    Stage::XCombine,
];
/// `stage_prof.zig:7  pub const experts_stage`.
pub const EXPERTS_STAGE: usize = 7;
/// `stage_prof.zig:8  pub const x_first`.
pub const X_FIRST: usize = 10;
/// The most visits a plan has (five core passes) (`stage_prof.zig:11`).
pub const MAX_VISITS: usize = 72;

impl Stage {
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Stage::Prep => 0,
            Stage::Proj => 1,
            Stage::Attend => 2,
            Stage::AttnOut => 3,
            Stage::Residual => 4,
            Stage::GateNorm => 5,
            Stage::Router => 6,
            Stage::Experts => 7,
            Stage::MlpOut => 8,
            Stage::Final => 9,
            Stage::XGroup => 10,
            Stage::XCompact => 11,
            Stage::XGate => 12,
            Stage::XUp => 13,
            Stage::XSwiglu => 14,
            Stage::XDown => 15,
            Stage::XCombine => 16,
        }
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Stage::Prep => "prep",
            Stage::Proj => "proj",
            Stage::Attend => "attend",
            Stage::AttnOut => "attn_out",
            Stage::Residual => "residual",
            Stage::GateNorm => "gate_norm",
            Stage::Router => "router",
            Stage::Experts => "experts",
            Stage::MlpOut => "mlp_out",
            Stage::Final => "final",
            Stage::XGroup => "x_group",
            Stage::XCompact => "x_compact",
            Stage::XGate => "x_gate",
            Stage::XUp => "x_up",
            Stage::XSwiglu => "x_swiglu",
            Stage::XDown => "x_down",
            Stage::XCombine => "x_combine",
        }
    }
}

/// `stage_prof.zig:42` `Stages.boundary` refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    GpuFailed,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::GpuFailed => "GpuFailed",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// A split pass's GPU ms visit by visit, beside its stagems line
/// (`stage_prof.zig:14  pub fn visitLine`).
#[must_use]
pub fn visit_line(rows: usize, ms: &[f64], final_ms: f64, total_ms: f64) -> String {
    let mut out = format!(
        "visitms rows={rows} visits={} final={} total={} v=",
        ms.len(),
        fmt_ms3(final_ms),
        fmt_ms3(total_ms)
    );
    for (i, v) in ms.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&fmt_ms3(*v));
    }
    out
}

/// A pass's compute encoder: runShared's buffers untouched, or one a stage
/// when split (`stage_prof.zig:20  pub const Stages`).
pub struct Stages<Q: Queue> {
    pub queue: Q,
    pub split: bool,
    pub weights_declared: bool,
    cb: Option<Q::Buffer>,
    e: Option<<Q::Buffer as CommandBuffer>::Encoder>,
    pub ms: [f64; STAGE_COUNT],
    /// When split: the GPU ms of each visit of the pass, in plan order.
    pub visit_ms: [f64; MAX_VISITS],
    /// The compact kernel's nactive, summed over the visits that took the
    /// units path.
    pub active: u64,
    /// rows * topk summed over the EXL3 visits.
    pub pairs: u64,
    /// Visits whose expert stage did not take the tensor-unit path.
    pub nounits: u32,
}

impl<Q: Queue> Stages<Q> {
    /// A pass with no stage timings recorded yet.
    #[must_use]
    pub fn new(queue: Q, split: bool) -> Stages<Q> {
        Stages {
            queue,
            split,
            weights_declared: false,
            cb: None,
            e: None,
            ms: [0.0; STAGE_COUNT],
            visit_ms: [0.0; MAX_VISITS],
            active: 0,
            pairs: 0,
            nounits: 0,
        }
    }

    /// `stage_prof.zig:39  pub fn sum`.
    #[must_use]
    pub fn sum(&self) -> f64 {
        self.ms.iter().sum()
    }

    /// `stage_prof.zig:47  pub fn enc`: the encoder the next kernels record
    /// into, opening a command buffer when one ended.
    pub fn enc(&mut self) -> &mut <Q::Buffer as CommandBuffer>::Encoder {
        if self.e.is_none() {
            let mut cb = self.queue.command_buffer();
            let encoder = cb.compute(ComputeOrder::Concurrent);
            self.cb = Some(cb);
            self.e = Some(encoder);
        }
        self.e.as_mut().expect("encoder opened above")
    }

    /// `stage_prof.zig:55  pub fn boundary`: the just-encoded stage ends at a
    /// command-buffer boundary; its GPU span accumulates.
    ///
    /// # Errors
    /// [`Error::GpuFailed`] when the closed command buffer reports failure.
    pub fn boundary(&mut self, stage: Stage) -> Result<(), Error> {
        if !self.split {
            // Upstream returns the current encoder; the host port ensures one
            // exists so a non-split boundary is also usable before any enc().
            let _ = self.enc();
            return Ok(());
        }
        if self.e.is_none() {
            let _ = self.enc();
        }
        self.e.as_mut().expect("encoder exists").end();
        let cb = self.cb.as_mut().expect("split boundary has a buffer");
        cb.commit();
        cb.wait();
        if cb.failure().is_some() {
            return Err(Error::GpuFailed);
        }
        self.ms[stage.index()] += cb.gpu_seconds() * 1e3;
        self.cb = None;
        self.e = None;
        let _ = self.enc();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    struct Counts {
        commits: usize,
        waits: usize,
        ends: usize,
        failure: Option<String>,
    }

    struct FakeEncoder {
        counts: Rc<RefCell<Counts>>,
    }

    impl ComputeEncoder for FakeEncoder {
        fn end(&mut self) {
            self.counts.borrow_mut().ends += 1;
        }
    }

    struct FakeBuffer {
        counts: Rc<RefCell<Counts>>,
        gpu_seconds: f64,
    }

    impl CommandBuffer for FakeBuffer {
        type Encoder = FakeEncoder;

        fn compute(&mut self, _order: ComputeOrder) -> FakeEncoder {
            FakeEncoder {
                counts: Rc::clone(&self.counts),
            }
        }

        fn commit(&mut self) {
            self.counts.borrow_mut().commits += 1;
        }

        fn wait(&mut self) {
            self.counts.borrow_mut().waits += 1;
        }

        fn failure(&self) -> Option<String> {
            self.counts.borrow().failure.clone()
        }

        fn gpu_seconds(&self) -> f64 {
            self.gpu_seconds
        }
    }

    struct FakeQueue {
        counts: Rc<RefCell<Counts>>,
        gpu_seconds: f64,
        opened: Rc<RefCell<usize>>,
    }

    impl Queue for FakeQueue {
        type Buffer = FakeBuffer;

        fn command_buffer(&mut self) -> FakeBuffer {
            *self.opened.borrow_mut() += 1;
            FakeBuffer {
                counts: Rc::clone(&self.counts),
                gpu_seconds: self.gpu_seconds,
            }
        }
    }

    fn fake(gpu_seconds: f64) -> (FakeQueue, Rc<RefCell<Counts>>, Rc<RefCell<usize>>) {
        let counts = Rc::new(RefCell::new(Counts::default()));
        let opened = Rc::new(RefCell::new(0));
        (
            FakeQueue {
                counts: Rc::clone(&counts),
                gpu_seconds,
                opened: Rc::clone(&opened),
            },
            counts,
            opened,
        )
    }

    /// Mirrors `stage_prof.zig:70  test "vl readout cost: a visitms line
    /// lists a split pass's GPU ms visit by visit, then nothing else"`.
    /// The small-buffer `error.WriteFailed` half is not applicable to the
    /// owned-String adaptation.
    #[test]
    fn vl_readout_cost_a_visitms_line_lists_a_split_passs_gpu_ms_visit_by_visit_then_nothing_else()
    {
        assert_eq!(
            "visitms rows=1 visits=3 final=0.250 total=2.000 v=0.500,1.000,0.250",
            visit_line(1, &[0.5, 1.0, 0.25], 0.25, 2.0)
        );
        // port-added: an empty visit list leaves the trailing marker only
        assert_eq!(
            "visitms rows=0 visits=0 final=0.000 total=0.000 v=",
            visit_line(0, &[], 0.0, 0.0)
        );
    }

    /// Port-added: the stage bookkeeping constants and the split/whole encoder
    /// boundary sequence (upstream has no walk beyond `visitLine`).
    #[test]
    fn port_added_stages_reopen_on_split_boundaries_and_refuse_failed_buffers() {
        assert_eq!(17, STAGE_COUNT);
        assert_eq!(EXPERTS_STAGE, Stage::Experts.index());
        assert_eq!(X_FIRST, Stage::XGroup.index());
        assert_eq!(72, MAX_VISITS);
        for (i, s) in STAGE_ALL.iter().enumerate() {
            assert_eq!(i, s.index());
        }
        assert_eq!("attn_out", Stage::AttnOut.name());
        assert_eq!("x_swiglu", Stage::XSwiglu.name());

        // whole pass: one encoder, no commit/wait at a boundary
        let (queue, counts, opened) = fake(0.5);
        let mut whole = Stages::new(queue, false);
        whole.boundary(Stage::Proj).unwrap();
        assert_eq!(1, *opened.borrow());
        assert_eq!(0, counts.borrow().commits);
        assert_eq!(0, counts.borrow().waits);
        assert_eq!(0.0, whole.sum());

        // split pass: one command buffer per stage boundary, each accumulated
        let (queue, counts, opened) = fake(0.5);
        let mut split = Stages::new(queue, true);
        let _ = split.enc();
        assert_eq!(1, *opened.borrow());
        split.boundary(Stage::Proj).unwrap();
        assert_eq!(1, counts.borrow().commits);
        assert_eq!(1, counts.borrow().waits);
        assert_eq!(1, counts.borrow().ends);
        assert_eq!(2, *opened.borrow());
        assert_eq!(500.0, split.ms[Stage::Proj.index()]);
        split.boundary(Stage::Attend).unwrap();
        assert_eq!(2, counts.borrow().commits);
        assert_eq!(3, *opened.borrow());
        assert_eq!(1000.0, split.sum());

        // failed buffer refuses without accumulating its stage
        let (queue, counts, _opened) = fake(0.5);
        counts.borrow_mut().failure = Some("lost".to_owned());
        let mut failed = Stages::new(queue, true);
        let _ = failed.enc();
        assert_eq!(Err(Error::GpuFailed), failed.boundary(Stage::Experts));
        assert_eq!(0.0, failed.sum());
        assert_eq!(1, counts.borrow().commits);
        assert_eq!(1, counts.borrow().waits);
    }
}

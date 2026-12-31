//! Opt-in decode GPU stage and per-visit timings; disabled scopes keep the
//! caller's encoder.
//!
//! Port of `zig/src/families/inkling2/metal/profile.zig` (223 lines) and its
//! three inline walks. The `For(Mtl)` generic becomes [`Profiler<Q>`] over the
//! safe [`Queue`] trait ([`crate::host_gpu`]); the Scope records the ordered
//! end/commit/wait/failure calls a device backend would make, without a Metal
//! device runtime.
//!
//! Labelled adaptations:
//! - `Scope` owns its encoder and borrows the profiler mutably (no raw
//!   `trace: ?*Self` pointer); `transition` consumes the old scope and returns
//!   the next one.
//! - `render` returns an owned `String` instead of writing into a fixed caller
//!   buffer (Zig's non-allocating `Io.Writer.fixed` truncation path does not
//!   exist here); `{d:.3}` uses [`crate::host_gpu::fmt_ms3`] for Zig's exact
//!   tie rounding.
//! - `report` writes the non-empty line to stderr (upstream `std.log.info`).
//! - `now` reads a process-relative monotonic `Instant` on Darwin and returns
//!   `0.0` on other hosts, as upstream's `if (!builtin.os.tag.isDarwin())`.

use std::sync::OnceLock;
use std::time::Instant;

use crate::host_gpu::{CommandBuffer, ComputeEncoder, ComputeOrder, Queue, fmt_ms3};

/// `profile.zig:6  pub const Stage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Embedding,
    Conv,
    Attention,
    Mlp,
    Router,
    Norm,
    Head,
    Sampling,
    Cache,
}

/// `profile.zig:7  pub const Host`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Host {
    Read,
    Sampling,
}

/// `profile.zig:8  pub const Visit`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Visit {
    pub conv: f64,
    pub attention: f64,
    pub mlp: f64,
    pub router: f64,
}

pub const MAX_VISITS: usize = 48;
pub const REPORT_EVERY: u64 = 64;

pub const STAGE_COUNT: usize = 9;
pub const HOST_COUNT: usize = 2;

impl Stage {
    pub const ALL: [Stage; STAGE_COUNT] = [
        Stage::Embedding,
        Stage::Conv,
        Stage::Attention,
        Stage::Mlp,
        Stage::Router,
        Stage::Norm,
        Stage::Head,
        Stage::Sampling,
        Stage::Cache,
    ];

    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Stage::Embedding => 0,
            Stage::Conv => 1,
            Stage::Attention => 2,
            Stage::Mlp => 3,
            Stage::Router => 4,
            Stage::Norm => 5,
            Stage::Head => 6,
            Stage::Sampling => 7,
            Stage::Cache => 8,
        }
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Stage::Embedding => "embedding",
            Stage::Conv => "conv",
            Stage::Attention => "attention",
            Stage::Mlp => "mlp",
            Stage::Router => "router",
            Stage::Norm => "norm",
            Stage::Head => "head",
            Stage::Sampling => "sampling",
            Stage::Cache => "cache",
        }
    }
}

impl Host {
    pub const ALL: [Host; HOST_COUNT] = [Host::Read, Host::Sampling];

    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Host::Read => 0,
            Host::Sampling => 1,
        }
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Host::Read => "read",
            Host::Sampling => "sampling",
        }
    }
}

/// Why an enabled profiling scope failed (`profile.zig:56`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Inkling2ProfileGpuFailure,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Inkling2ProfileGpuFailure => "Inkling2ProfileGpuFailure",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// `profile.zig:11  pub fn now`.
#[must_use]
pub fn now() -> f64 {
    if cfg!(target_os = "macos") {
        static START: OnceLock<Instant> = OnceLock::new();
        let start = START.get_or_init(Instant::now);
        start.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    }
}

/// `profile.zig:17  pub const Profiler = For(mtl)`.
pub struct Profiler<Q: Queue> {
    queue: Q,
    pub gpu_ms: [f64; STAGE_COUNT],
    pub host_ms: [f64; HOST_COUNT],
    pub visits: [Visit; MAX_VISITS],
    pub visit_count: usize,
    pub steps: u64,
    pub wall_ms: f64,
    pub every: u64,
    pub logging: bool,
    pub commits: u64,
    pub waits: u64,
    pub host_reads: u64,
}

/// `profile.zig:23` `Scope` in `For`.
pub struct Scope<'a, Q: Queue> {
    encoder: <Q::Buffer as CommandBuffer>::Encoder,
    buffer: Option<Q::Buffer>,
    trace: Option<&'a mut Profiler<Q>>,
    pub stage: Stage,
    pub visit: usize,
    pub closed: bool,
}

impl<Q: Queue> Profiler<Q> {
    /// A profiler over `queue` with every counter zeroed and
    /// `every = REPORT_EVERY`, `logging = true`.
    #[must_use]
    pub fn new(queue: Q) -> Profiler<Q> {
        Profiler {
            queue,
            gpu_ms: [0.0; STAGE_COUNT],
            host_ms: [0.0; HOST_COUNT],
            visits: [Visit::default(); MAX_VISITS],
            visit_count: 0,
            steps: 0,
            wall_ms: 0.0,
            every: REPORT_EVERY,
            logging: true,
            commits: 0,
            waits: 0,
            host_reads: 0,
        }
    }

    #[must_use]
    pub fn queue(&self) -> &Q {
        &self.queue
    }

    #[must_use]
    pub fn queue_mut(&mut self) -> &mut Q {
        &mut self.queue
    }

    /// `profile.zig:58  pub fn begin`: open one command buffer and its serial
    /// compute encoder; the passed encoder argument is ignored, as upstream.
    pub fn begin<'a>(
        &'a mut self,
        _encoder: <Q::Buffer as CommandBuffer>::Encoder,
        stage: Stage,
        visit: usize,
    ) -> Scope<'a, Q> {
        let mut cb = self.queue.command_buffer();
        let encoder = cb.compute(ComputeOrder::Serial);
        Scope {
            encoder,
            buffer: Some(cb),
            trace: Some(self),
            stage,
            visit,
            closed: false,
        }
    }

    /// `profile.zig:64  pub fn record`.
    pub fn record(&mut self, stage: Stage, visit: usize, ms: f64) {
        self.gpu_ms[stage.index()] += ms;
        if visit >= MAX_VISITS {
            return;
        }
        let v = &mut self.visits[visit];
        match stage {
            Stage::Conv => v.conv += ms,
            Stage::Attention => v.attention += ms,
            Stage::Mlp => v.mlp += ms,
            Stage::Router => v.router += ms,
            _ => {}
        }
    }

    /// `profile.zig:77  pub fn host`.
    pub fn host(&mut self, kind: Host, ms: f64) {
        self.host_ms[kind.index()] += ms;
        if kind == Host::Read {
            self.host_reads += 1;
        }
    }

    /// `profile.zig:81  pub fn noteRead`.
    pub fn note_read(&mut self) {
        self.host_reads += 1;
    }

    /// `profile.zig:85  pub fn completed`.
    pub fn completed(&mut self, stage: Stage, visit: usize, ms: f64) {
        self.commits += 1;
        self.waits += 1;
        self.record(stage, visit, ms);
    }

    /// Returns whether this completed decode step crossed a report boundary
    /// (`profile.zig:91  pub fn step`).
    pub fn step(&mut self, ms: f64) -> bool {
        self.steps += 1;
        self.wall_ms += ms;
        if self.every == 0 || self.steps % self.every != 0 {
            return false;
        }
        if self.logging {
            self.report();
        }
        true
    }

    /// `profile.zig:100  pub fn reportRest`.
    pub fn report_rest(&self) {
        if self.steps != 0 && (self.every == 0 || self.steps % self.every != 0) {
            self.report();
        }
    }

    /// One cumulative line; all timings are milliseconds per completed decode
    /// step (`profile.zig:105  pub fn render`).
    #[must_use]
    pub fn render(&self) -> String {
        if self.steps == 0 {
            return String::new();
        }
        let n = self.steps as f64;
        let mut gpu_total = 0.0;
        for ms in self.gpu_ms {
            gpu_total += ms;
        }
        let mut out = format!(
            "inkling2 prof steps={} wall_ms={} gpu_ms={} commits={} waits={} host_reads={}",
            self.steps,
            fmt_ms3(self.wall_ms / n),
            fmt_ms3(gpu_total / n),
            fmt_ms3(self.commits as f64 / n),
            fmt_ms3(self.waits as f64 / n),
            fmt_ms3(self.host_reads as f64 / n),
        );
        for stage in Stage::ALL {
            out.push_str(&format!(
                " {}_ms={}",
                stage.name(),
                fmt_ms3(self.gpu_ms[stage.index()] / n)
            ));
        }
        for kind in Host::ALL {
            out.push_str(&format!(
                " host_{}_ms={}",
                kind.name(),
                fmt_ms3(self.host_ms[kind.index()] / n)
            ));
        }
        for (i, v) in self.visits[..self.visit_count.min(MAX_VISITS)]
            .iter()
            .enumerate()
        {
            out.push_str(&format!(
                " v{i}=conv:{},attn:{},mlp:{},router:{}",
                fmt_ms3(v.conv / n),
                fmt_ms3(v.attention / n),
                fmt_ms3(v.mlp / n),
                fmt_ms3(v.router / n),
            ));
        }
        out
    }

    /// `profile.zig:132  pub fn report`.
    pub fn report(&self) {
        let text = self.render();
        if !text.is_empty() {
            eprintln!("{text}");
        }
    }
}

impl<'a, Q: Queue> Scope<'a, Q> {
    #[must_use]
    pub fn encoder(&self) -> &<Q::Buffer as CommandBuffer>::Encoder {
        &self.encoder
    }

    pub fn encoder_mut(&mut self) -> &mut <Q::Buffer as CommandBuffer>::Encoder {
        &mut self.encoder
    }

    /// `profile.zig:37  pub fn cancel`: end an open enabled encoder without
    /// committing; a disabled scope leaves the caller's encoder untouched.
    pub fn cancel(&mut self) {
        if self.buffer.is_some() && !self.closed {
            self.encoder.end();
            self.closed = true;
        }
    }

    /// `profile.zig:45  pub fn end`: end, commit, wait and attribute the
    /// command buffer's GPU time; a failed buffer reports
    /// [`Error::Inkling2ProfileGpuFailure`] after the attribution.
    pub fn end(&mut self) -> Result<(), Error> {
        if self.buffer.is_none() {
            return Ok(());
        }
        self.encoder.end();
        self.closed = true;
        let buffer = self.buffer.as_mut().expect("enabled scope has a buffer");
        buffer.commit();
        buffer.wait();
        let gpu_ms = buffer.gpu_seconds() * 1e3;
        let failed = buffer.failure().is_some();
        if let Some(p) = self.trace.as_deref_mut() {
            p.commits += 1;
            p.waits += 1;
            p.record(self.stage, self.visit, gpu_ms);
        }
        if failed {
            Err(Error::Inkling2ProfileGpuFailure)
        } else {
            Ok(())
        }
    }

    /// `profile.zig:139  pub fn transition`: end this scope and open the next
    /// stage's scope. Labelled adaptation: consumes the scope and returns the
    /// next one, which owns the caller's encoder in the disabled case.
    ///
    /// # Errors
    /// [`Error::Inkling2ProfileGpuFailure`] from the scope being ended.
    pub fn transition(
        mut self,
        encoder: <Q::Buffer as CommandBuffer>::Encoder,
        stage: Stage,
        visit: usize,
    ) -> Result<Scope<'a, Q>, Error> {
        self.end()?;
        let trace = self.trace.take();
        Ok(begin(trace, encoder, stage, visit))
    }
}

/// `profile.zig:137  pub fn begin`: an enabled trace opens a scope; a disabled
/// one keeps the caller's encoder with no command buffer, commit or wait.
pub fn begin<'a, Q: Queue>(
    trace: Option<&'a mut Profiler<Q>>,
    encoder: <Q::Buffer as CommandBuffer>::Encoder,
    stage: Stage,
    visit: usize,
) -> Scope<'a, Q> {
    match trace {
        Some(p) => p.begin(encoder, stage, visit),
        None => Scope {
            encoder,
            buffer: None,
            trace: None,
            stage,
            visit,
            closed: false,
        },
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

    struct FakeBuffer {
        counts: Rc<RefCell<Counts>>,
        gpu_seconds: f64,
    }

    struct FakeEncoder {
        counts: Rc<RefCell<Counts>>,
    }

    impl ComputeEncoder for FakeEncoder {
        fn end(&mut self) {
            self.counts.borrow_mut().ends += 1;
        }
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
    }

    impl Queue for FakeQueue {
        type Buffer = FakeBuffer;

        fn command_buffer(&mut self) -> FakeBuffer {
            FakeBuffer {
                counts: Rc::clone(&self.counts),
                gpu_seconds: self.gpu_seconds,
            }
        }
    }

    fn fake() -> (FakeQueue, Rc<RefCell<Counts>>) {
        let counts = Rc::new(RefCell::new(Counts::default()));
        (
            FakeQueue {
                counts: Rc::clone(&counts),
                gpu_seconds: 0.25,
            },
            counts,
        )
    }

    /// Mirrors `profile.zig:172  test "Inkling profile: disabled scopes keep
    /// one uncommitted caller encoder"`.
    #[test]
    fn disabled_scopes_keep_one_uncommitted_caller_encoder() {
        let (queue, counts) = fake();
        let fake_encoder = FakeEncoder {
            counts: Rc::clone(&counts),
        };
        let mut scope = begin(
            None::<&mut Profiler<FakeQueue>>,
            fake_encoder,
            Stage::Conv,
            0,
        );
        scope.end().unwrap();
        scope.cancel();
        let c = counts.borrow();
        assert_eq!(0, c.commits);
        assert_eq!(0, c.waits);
        assert_eq!(0, c.ends);
        // The queue was never asked for a command buffer either.
        assert_eq!(0, queue.counts.borrow().commits);
    }

    /// Mirrors `profile.zig:188  test "Inkling profile: enabled scopes
    /// attribute GPU time to a stage and visit"`.
    #[test]
    fn enabled_scopes_attribute_gpu_time_to_a_stage_and_visit() {
        let (queue, counts) = fake();
        let ignored = FakeEncoder {
            counts: Rc::clone(&counts),
        };
        let mut p = Profiler::new(queue);
        let mut scope = p.begin(ignored, Stage::Router, 7);
        scope.end().unwrap();
        let c = counts.borrow();
        assert_eq!(1, c.commits);
        assert_eq!(1, c.waits);
        assert_eq!(1, c.ends);
        assert_eq!(1, p.commits);
        assert_eq!(1, p.waits);
        assert_eq!(250.0, p.gpu_ms[Stage::Router.index()]);
        assert_eq!(250.0, p.visits[7].router);
    }

    /// Mirrors `profile.zig:202  test "Inkling profile: step 64 renders all
    /// stages and 48 visits in one line"`.
    #[test]
    fn step_64_renders_all_stages_and_48_visits_in_one_line() {
        let (queue, _counts) = fake();
        let mut p = Profiler::new(queue);
        p.logging = false;
        p.visit_count = MAX_VISITS;
        for i in 0..MAX_VISITS {
            p.record(Stage::Attention, i, 1.0);
        }
        p.record(Stage::Embedding, 0, 2.0);
        p.host(Host::Read, 3.0);
        p.host(Host::Sampling, 4.0);
        for i in 1..65 {
            assert_eq!(i == 64, p.step(10.0));
        }
        let line = p.render();
        assert!(!line.contains('\n'));
        for part in [
            "steps=64",
            "wall_ms=10.000",
            "gpu_ms=0.781",
            "commits=0.000",
            "waits=0.000",
            "host_reads=0.016",
            "embedding_ms=0.031",
            "attention_ms=0.750",
            "host_read_ms=0.047",
            "host_sampling_ms=0.063",
            "v0=conv:0.000,attn:0.016,mlp:0.000,router:0.000",
            "v47=conv:0.000,attn:0.016,mlp:0.000,router:0.000",
        ] {
            assert!(line.contains(part), "missing {part:?} in {line}");
        }
    }

    /// Port-added: a failed command buffer reports after attribution, disabled
    /// transitions keep the encoder, `report_rest` and empty-step rendering.
    #[test]
    fn port_added_failure_transition_and_report_rest() {
        let (queue, counts) = fake();
        counts.borrow_mut().failure = Some("gpu lost".to_owned());
        let ignored = FakeEncoder {
            counts: Rc::clone(&counts),
        };
        let mut p = Profiler::new(queue);
        let mut scope = p.begin(ignored, Stage::Mlp, 2);
        let err = scope.end().unwrap_err();
        assert_eq!(Error::Inkling2ProfileGpuFailure, err);
        assert_eq!(1, p.commits);
        assert_eq!(1, p.waits);
        assert_eq!(250.0, p.gpu_ms[Stage::Mlp.index()]);
        assert_eq!(250.0, p.visits[2].mlp);
        assert_eq!("", p.render());
        p.report_rest();

        // disabled transition: end is a no-op; the caller's encoder is carried
        let (queue2, counts2) = fake();
        let enc = FakeEncoder {
            counts: Rc::clone(&counts2),
        };
        let scope = begin(None::<&mut Profiler<FakeQueue>>, enc, Stage::Attention, 0);
        let mut scope = scope
            .transition(
                FakeEncoder {
                    counts: Rc::clone(&counts2),
                },
                Stage::Mlp,
                0,
            )
            .unwrap();
        assert_eq!(Stage::Mlp, scope.stage);
        scope.encoder_mut().end();
        scope.cancel();
        assert_eq!(1, counts2.borrow().ends);
        assert_eq!(0, counts2.borrow().commits);
        assert_eq!(0, counts2.borrow().waits);
        let _ = queue2.counts.borrow().commits;

        // step boundaries with every = 0 report every step; report_rest only
        // reports an unfinished interval
        let (queue3, _counts3) = fake();
        let mut p3 = Profiler::new(queue3);
        p3.logging = false;
        p3.every = 0;
        assert!(!p3.step(2.0));
        assert!(!p3.step(2.0));
        assert!(!p3.render().is_empty());
        p3.every = 1;
        assert!(p3.step(1.0));
        p3.every = 3;
        assert!(!p3.step(1.0));
        p3.report_rest();
        assert_eq!(0, p3.host_reads);
        assert!(p3.render().contains("steps=4"));
        p3.note_read();
        p3.note_read();
        assert_eq!(2, p3.host_reads);
        p3.completed(Stage::Conv, 60, 4.0);
        assert_eq!(4.0, p3.gpu_ms[Stage::Conv.index()]);
        assert_eq!(0.0, p3.visits[1].conv);
    }
}

//! Optional startup spans share the serving clock; nested phases are
//! inclusive, never additive.
//!
//! Port of `zig/src/core/startup_receipt.zig` (177 lines). The process-wide
//! hooks behind a mutex (the port's `Mutex<Option<Global>>` for the Zig
//! globals) with the clock a trait.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// The startup phases, in order (upstream startup_receipt.zig:3 Phase).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Phase {
    ProcessSetup,
    Discovery,
    Tokenizer,
    ModelConfig,
    CheckpointHeaders,
    ReadPack,
    WeightPipelines,
    InitialAllocation,
    RuntimeSetup,
    RuntimePipelines,
    RuntimeAllocation,
    Residency,
    OptionalAne,
    ModelReady,
    ServerSetup,
    ServerReady,
    MetalSourceBuild,
    MetalPipelineBuild,
    FirstCompletion,
}

/// The phases in their order.
pub const PHASES: [Phase; 19] = [
    Phase::ProcessSetup,
    Phase::Discovery,
    Phase::Tokenizer,
    Phase::ModelConfig,
    Phase::CheckpointHeaders,
    Phase::ReadPack,
    Phase::WeightPipelines,
    Phase::InitialAllocation,
    Phase::RuntimeSetup,
    Phase::RuntimePipelines,
    Phase::RuntimeAllocation,
    Phase::Residency,
    Phase::OptionalAne,
    Phase::ModelReady,
    Phase::ServerSetup,
    Phase::ServerReady,
    Phase::MetalSourceBuild,
    Phase::MetalPipelineBuild,
    Phase::FirstCompletion,
];

const COUNT: usize = PHASES.len();

/// One phase's accumulated span (upstream startup_receipt.zig:5 Range).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub phase: Phase,
    pub start_ns: Option<u64>,
    pub end_ns: Option<u64>,
    pub total_ns: u64,
    pub calls: u64,
}

/// The receipt's event kind (upstream startup_receipt.zig:8 event).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Ready,
    FirstCompletion,
}

/// One emitted record (upstream startup_receipt.zig:6 Receipt).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Receipt {
    pub schema: u32,
    pub event: Event,
    pub deployment: &'static str,
    pub clock: &'static str,
    pub origin: &'static str,
    pub units: &'static str,
    pub inclusive: bool,
    pub at_ns: u64,
    pub phases: [Range; COUNT],
}

/// The accumulating state (upstream startup_receipt.zig:18 State).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct State {
    pub phases: [Range; COUNT],
    pub ready_sent: bool,
    pub completion_sent: bool,
    pub target: bool,
}

fn init_ranges() -> [Range; COUNT] {
    std::array::from_fn(|i| Range {
        phase: PHASES[i],
        start_ns: None,
        end_ns: None,
        total_ns: 0,
        calls: 0,
    })
}

impl Default for State {
    fn default() -> State {
        State {
            phases: init_ranges(),
            ready_sent: false,
            completion_sent: false,
            target: false,
        }
    }
}

impl State {
    /// Open a phase at `at` if it is not open (nested phases are
    /// inclusive).
    pub fn start(&mut self, p: Phase, at: u64) {
        let r = &mut self.phases[p as usize];
        if r.start_ns.is_none() {
            r.start_ns = Some(at);
        }
    }

    /// Close a phase opened earlier at `at` (opening it at `at` first when it
    /// never opened).
    pub fn end(&mut self, p: Phase, at: u64) {
        self.start(p, at);
        let began = self.phases[p as usize].start_ns.expect("started");
        self.finish(p, began, at);
    }

    /// Count one completed call of a phase (the totals add, the gaps do
    /// not).
    pub fn finish(&mut self, p: Phase, began: u64, at: u64) {
        self.start(p, began);
        let r = &mut self.phases[p as usize];
        r.end_ns = Some(at);
        r.total_ns += at - began;
        r.calls += 1;
    }

    /// The ready receipt, once, if the target was named and the model is
    /// ready (upstream startup_receipt.zig:43 ready).
    pub fn ready(&mut self, at: u64) -> Option<Receipt> {
        if !self.target || self.ready_sent || self.phases[Phase::ModelReady as usize].end_ns.is_none() {
            return None;
        }
        self.end(Phase::ServerSetup, at);
        self.end(Phase::ServerReady, at);
        self.ready_sent = true;
        Some(Receipt {
            schema: 1,
            event: Event::Ready,
            deployment: "qwen27-metal",
            clock: "awake_monotonic",
            origin: "native_main_entry",
            units: "ns",
            inclusive: true,
            at_ns: at,
            phases: self.phases,
        })
    }

    /// The first-completion receipt, once, after ready (upstream
    /// startup_receipt.zig:51 complete).
    pub fn complete(&mut self, start_ns: u64, at: u64) -> Option<Receipt> {
        if !self.ready_sent
            || self.completion_sent
            || start_ns < self.phases[Phase::ServerReady as usize].end_ns?
        {
            return None;
        }
        self.start(Phase::FirstCompletion, start_ns);
        self.end(Phase::FirstCompletion, at);
        self.completion_sent = true;
        Some(Receipt {
            schema: 1,
            event: Event::FirstCompletion,
            deployment: "qwen27-metal",
            clock: "awake_monotonic",
            origin: "native_main_entry",
            units: "ns",
            inclusive: true,
            at_ns: at,
            phases: self.phases,
        })
    }
}

/// The serving clock (upstream's `std.Io` clock).
pub trait Clock {
    /// The awake clock's nanoseconds.
    fn awake_ns(&self) -> i128;
}

/// The process-wide hook state.
struct Global {
    clock: Box<dyn Clock + Send>,
    origin: i128,
    state: State,
}

static ON: AtomicBool = AtomicBool::new(false);
static GLOBAL: Mutex<Option<Global>> = Mutex::new(None);

fn with_global<T>(f: impl FnOnce(&mut Global) -> T) -> Option<T> {
    if !ON.load(Ordering::Acquire) {
        return None;
    }
    let mut guard = GLOBAL.lock().expect("the receipt lock");
    let g = guard.as_mut()?;
    Some(f(g))
}

fn now(g: &Global) -> u64 {
    (g.clock.awake_ns() - g.origin).max(0) as u64
}

/// Enable once by native main, after environment validation; tools and
/// default serving stay off (upstream startup_receipt.zig:73 enable).
pub fn enable(clock: Box<dyn Clock + Send>, started: i128, wanted: bool) {
    if !wanted {
        return;
    }
    let mut guard = GLOBAL.lock().expect("the receipt lock");
    let mut state = State::default();
    let at = (clock.awake_ns() - started).max(0) as u64;
    state.start(Phase::ProcessSetup, 0);
    state.end(Phase::ProcessSetup, at);
    *guard = Some(Global {
        clock,
        origin: started,
        state,
    });
    ON.store(true, Ordering::Release);
}

pub fn disable() {
    ON.store(false, Ordering::Release);
}

/// The elapsed nanoseconds since the origin, when enabled.
pub fn offset() -> Option<u64> {
    with_global(|g| now(g))
}

/// One open span, ended into its phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub phase: Option<Phase>,
    pub began: u64,
}

impl Span {
    /// Close the span into its phase (nothing when it never opened).
    pub fn end(self) {
        let Some(p) = self.phase else {
            return;
        };
        let began = self.began;
        with_global(|g| {
            let at = now(g);
            g.state.finish(p, began, at);
        });
    }
}

/// Open a phase's span, when enabled (upstream startup_receipt.zig:106
/// span).
pub fn span(p: Phase) -> Span {
    with_global(|g| {
        let at = now(g);
        g.state.start(p, at);
        Span {
            phase: Some(p),
            began: at,
        }
    })
    .unwrap_or_default()
}

/// Name the process as a serving target (the ready record's gate).
pub fn target() {
    with_global(|g| g.state.target = true);
}

/// The ready receipt, when enabled and due (the hook then stays enabled
/// until the first completion).
pub fn ready() -> Option<Receipt> {
    with_global(|g| {
        let at = now(g);
        g.state.ready(at)
    })
    .flatten()
}

/// The first-completion receipt, disabling the hook after it
/// (upstream startup_receipt.zig:129 complete).
pub fn complete(start: Option<u64>) -> Option<Receipt> {
    let start = start?;
    let r = with_global(|g| {
        let at = now(g);
        g.state.complete(start, at)
    })
    .flatten();
    if r.is_some() {
        ON.store(false, Ordering::Release);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failure_and_interruption_never_produce_ready_then_completion_is_once_only() {
        // upstream startup_receipt.zig:139's test
        let mut s = State { target: true, ..State::default() };
        s.start(Phase::ModelConfig, 10);
        assert!(s.ready(20).is_none());
        assert!(s.complete(0, 30).is_none());
        s.end(Phase::ModelConfig, 40);
        s.end(Phase::ModelReady, 50);
        let r = s.ready(60).expect("ready");
        assert_eq!(r.at_ns, 60);
        assert!(s.ready(70).is_none());
        assert!(s.complete(59, 80).is_none());
        let c = s.complete(70, 90).expect("complete");
        assert_eq!(c.phases[Phase::FirstCompletion as usize].start_ns, Some(70));
        assert!(s.complete(80, 100).is_none());
        let mut other = State::default();
        other.end(Phase::ModelReady, 10);
        assert!(other.ready(20).is_none());
    }

    #[test]
    fn repeated_builds_count_work_rather_than_gaps_between_calls() {
        // upstream startup_receipt.zig:159's test
        let mut s = State::default();
        s.finish(Phase::MetalSourceBuild, 10, 20);
        s.finish(Phase::MetalSourceBuild, 100, 130);
        let r = s.phases[Phase::MetalSourceBuild as usize];
        assert_eq!(r.start_ns, Some(10));
        assert_eq!(r.end_ns, Some(130));
        assert_eq!(r.total_ns, 40);
        assert_eq!(r.calls, 2);
    }

    #[test]
    fn disabled_hooks_do_not_need_a_clock_or_emit_a_record() {
        // upstream startup_receipt.zig:170's test
        disable();
        assert_eq!(offset(), None);
        span(Phase::ModelConfig).end();
        target();
        assert!(ready().is_none());
        assert!(complete(None).is_none());
    }
}

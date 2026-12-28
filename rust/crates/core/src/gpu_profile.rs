//! Diagnostic class timings split command buffers, wait for each span and
//! keep ordinary encoders when disabled.
//!
//! Host subset of `zig/src/core/gpu_profile.zig` (212 lines): `Class`/`Shape`
//! records, trace state over a shared `Rc<RefCell<_>>` (so `Hold` and `Pause`
//! can safely keep the trace without raw pointers), `record`/`round`/report
//! lines, span accounting (`record_span` mirroring Scope end's counters and
//! shape table), holds, pauses, and `every` parsing of TF_Q27_PROFILE.
//! `Trace.begin`/`Scope` command-buffer splitting and `mtl.ComputeEncoder`
//! spans stay device gaps.

use std::cell::RefCell;
use std::rc::Rc;

/// `gpu_profile.zig:4  pub const Class`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Class {
    Dense = 0,
    Norm = 1,
    Xsum = 2,
    Embedding = 3,
    Copy = 4,
    Activation = 5,
    GdnPrepare = 6,
    GdnScan = 7,
    GdnGate = 8,
    StatePublish = 9,
    AttentionPrepare = 10,
    Attention = 11,
    Drafter = 12,
    Route = 13,
    Experts = 14,
}

impl Class {
    pub const COUNT: usize = 15;
    pub const ALL: [Class; Class::COUNT] = [
        Class::Dense,
        Class::Norm,
        Class::Xsum,
        Class::Embedding,
        Class::Copy,
        Class::Activation,
        Class::GdnPrepare,
        Class::GdnScan,
        Class::GdnGate,
        Class::StatePublish,
        Class::AttentionPrepare,
        Class::Attention,
        Class::Drafter,
        Class::Route,
        Class::Experts,
    ];

    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Upstream `@tagName(kind)` (`gpu_profile.zig:52`).
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Class::Dense => "dense",
            Class::Norm => "norm",
            Class::Xsum => "xsum",
            Class::Embedding => "embedding",
            Class::Copy => "copy",
            Class::Activation => "activation",
            Class::GdnPrepare => "gdn_prepare",
            Class::GdnScan => "gdn_scan",
            Class::GdnGate => "gdn_gate",
            Class::StatePublish => "state_publish",
            Class::AttentionPrepare => "attention_prepare",
            Class::Attention => "attention",
            Class::Drafter => "drafter",
            Class::Route => "route",
            Class::Experts => "experts",
        }
    }
}

/// `gpu_profile.zig:5  pub const Shape`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Shape {
    pub n: usize,
    pub k: usize,
    pub sk: usize,
    pub bits: u8,
    pub calls: u64,
    pub gpu_seconds: f64,
}

/// The rounds between reports that TF_Q27_PROFILE=1 asks for
/// (`gpu_profile.zig:7  pub const default_every`).
pub const DEFAULT_EVERY: u64 = 64;

#[derive(Debug)]
struct State {
    enabled: bool,
    shapes: [Shape; 32],
    shape_count: usize,
    shapes_overflow: bool,
    calls: [u64; Class::COUNT],
    seconds: [f64; Class::COUNT],
    /// The spans' own command buffers' GPU seconds (a `record` is not a span).
    spanned: f64,
    /// Forward passes run while enabled.
    rounds: u64,
    /// The class totals go to the log every this many rounds (0: only at close).
    report_every: u64,
    /// Open draft frames: a span keeps the frame's encoder, so the frame's
    /// pending ops stay in order.
    holds: u32,
}

/// `gpu_profile.zig:8  pub const Trace` (host state; shared handle so
/// `Hold`/`Pause` can refer to it safely).
#[derive(Clone)]
pub struct Trace {
    state: Rc<RefCell<State>>,
}

impl Default for Trace {
    fn default() -> Trace {
        Trace::new()
    }
}

impl Trace {
    /// A disabled trace reporting every `DEFAULT_EVERY` rounds.
    #[must_use]
    pub fn new() -> Trace {
        Trace {
            state: Rc::new(RefCell::new(State {
                enabled: false,
                shapes: [Shape::default(); 32],
                shape_count: 0,
                shapes_overflow: false,
                calls: [0; Class::COUNT],
                seconds: [0.0; Class::COUNT],
                spanned: 0.0,
                rounds: 0,
                report_every: DEFAULT_EVERY,
                holds: 0,
            })),
        }
    }

    /// Test/telemetry trace with an explicit `report_every` (upstream
    /// `Trace{ .enabled = ..., .report_every = ... }` literals).
    #[must_use]
    pub fn with_report_every(enabled: bool, report_every: u64) -> Trace {
        let trace = Trace::new();
        {
            let mut st = trace.state.borrow_mut();
            st.enabled = enabled;
            st.report_every = report_every;
        }
        trace
    }

    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.state.borrow().enabled
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.state.borrow_mut().enabled = enabled;
    }

    #[must_use]
    pub fn holds(&self) -> u32 {
        self.state.borrow().holds
    }

    #[must_use]
    pub fn rounds(&self) -> u64 {
        self.state.borrow().rounds
    }

    #[must_use]
    pub fn report_every(&self) -> u64 {
        self.state.borrow().report_every
    }

    #[must_use]
    pub fn spanned(&self) -> f64 {
        self.state.borrow().spanned
    }

    #[must_use]
    pub fn calls(&self, kind: Class) -> u64 {
        self.state.borrow().calls[kind.index()]
    }

    #[must_use]
    pub fn seconds(&self, kind: Class) -> f64 {
        self.state.borrow().seconds[kind.index()]
    }

    #[must_use]
    pub fn shapes(&self) -> Vec<Shape> {
        let st = self.state.borrow();
        st.shapes[..st.shape_count].to_vec()
    }

    #[must_use]
    pub fn shapes_overflow(&self) -> bool {
        self.state.borrow().shapes_overflow
    }

    /// Whether a new span would create its own command buffer
    /// (`gpu_profile.zig:20  pub fn begin` host guard: enabled and unheld).
    #[must_use]
    pub fn begins_span(&self) -> bool {
        let st = self.state.borrow();
        st.enabled && st.holds == 0
    }

    /// GPU seconds timed outside a span join `kind`'s totals
    /// (`gpu_profile.zig:26  pub fn record`).
    pub fn record(&self, kind: Class, gpu_seconds: f64) {
        let mut st = self.state.borrow_mut();
        if !st.enabled {
            return;
        }
        st.calls[kind.index()] += 1;
        st.seconds[kind.index()] += gpu_seconds;
    }

    /// Host mirror of `Scope.end` accounting once a span's command buffer
    /// completes (`gpu_profile.zig:121  pub fn end`): counts the span, adds
    /// its GPU seconds and updates the matching shape row.
    pub fn record_span(&self, kind: Class, gpu_seconds: f64, shape: Option<Shape>) {
        let mut st = self.state.borrow_mut();
        if !st.enabled || st.holds != 0 {
            return;
        }
        let idx = kind.index();
        st.calls[idx] += 1;
        st.seconds[idx] += gpu_seconds;
        st.spanned += gpu_seconds;
        if let Some(shape) = shape {
            let mut found = None;
            for (j, e) in st.shapes[..st.shape_count].iter().enumerate() {
                if e.n == shape.n && e.k == shape.k && e.sk == shape.sk && e.bits == shape.bits {
                    found = Some(j);
                    break;
                }
            }
            let j = if let Some(j) = found {
                Some(j)
            } else if st.shape_count < st.shapes.len() {
                let count = st.shape_count;
                st.shapes[count] = Shape {
                    calls: 0,
                    gpu_seconds: 0.0,
                    ..shape
                };
                st.shape_count = count + 1;
                Some(count)
            } else {
                st.shapes_overflow = true;
                None
            };
            if let Some(j) = j {
                st.shapes[j].calls += 1;
                st.shapes[j].gpu_seconds += gpu_seconds;
            }
        }
    }

    /// A forward pass completed; every `report_every` of them the class
    /// totals would go to the log (`gpu_profile.zig:32  pub fn round`). The
    /// host exposes the text through `report_lines`.
    pub fn round(&self) {
        let mut st = self.state.borrow_mut();
        if !st.enabled {
            return;
        }
        st.rounds += 1;
        if st.report_every > 0 && st.rounds % st.report_every == 0 {
            let _ = Trace::report_lines_from(&st);
        }
    }

    /// The class totals since the trace began, one line each
    /// (`gpu_profile.zig:38  pub fn report`).
    #[must_use]
    pub fn report_lines(&self) -> Vec<String> {
        Trace::report_lines_from(&self.state.borrow())
    }

    fn report_lines_from(st: &State) -> Vec<String> {
        if st.rounds == 0 {
            return Vec::new();
        }
        let total: f64 = st.seconds.iter().sum();
        let mut out = vec![format!(
            "gpu profile: {} rounds, {:.1} ms",
            st.rounds,
            total * 1e3
        )];
        for kind in Class::ALL {
            let i = kind.index();
            if st.calls[i] == 0 {
                continue;
            }
            let ms = st.seconds[i] * 1e3;
            out.push(format!(
                "gpu profile: {:<18} {:>6} calls {:>9.2} ms {:>8.3} ms/round",
                kind.tag(),
                st.calls[i],
                ms,
                ms / st.rounds as f64
            ));
        }
        out
    }

    /// At close: the totals, unless the last round just logged them
    /// (`gpu_profile.zig:49  pub fn reportRest`).
    #[must_use]
    pub fn report_rest_lines(&self) -> Vec<String> {
        let st = self.state.borrow();
        if st.report_every == 0 || st.rounds % st.report_every != 0 {
            Trace::report_lines_from(&st)
        } else {
            Vec::new()
        }
    }
}

/// A draft frame's hold on its trace from begin to release: the trace it took
/// is the one it gives back (`gpu_profile.zig:54  pub const Hold`).
#[derive(Default)]
pub struct Hold {
    trace: Option<Trace>,
}

impl Hold {
    /// `gpu_profile.zig:56  pub fn take`.
    pub fn take(&mut self, trace: Option<&Trace>) {
        assert!(self.trace.is_none());
        let Some(t) = trace else { return };
        t.state.borrow_mut().holds += 1;
        self.trace = Some(t.clone());
    }

    /// `gpu_profile.zig:62  pub fn release`.
    pub fn release(&mut self) {
        let Some(t) = self.trace.take() else { return };
        let mut st = t.state.borrow_mut();
        assert!(st.holds > 0);
        st.holds -= 1;
    }
}

/// A stretch outside the profile (a served prompt pass): spans stay unsplit
/// and nothing counts until `end` (`gpu_profile.zig:70  pub const Pause`).
pub struct Pause {
    trace: Option<Trace>,
}

impl Pause {
    /// `gpu_profile.zig:72  pub fn end`.
    pub fn end(self) {
        if let Some(t) = self.trace {
            t.state.borrow_mut().enabled = true;
        }
    }
}

/// `gpu_profile.zig:76  pub fn pause`.
pub fn pause(trace: Option<&Trace>) -> Pause {
    let Some(t) = trace else {
        return Pause { trace: None };
    };
    let was_enabled = t.state.borrow().enabled;
    if !was_enabled {
        return Pause { trace: None };
    }
    t.state.borrow_mut().enabled = false;
    Pause {
        trace: Some(t.clone()),
    }
}

/// TF_Q27_PROFILE's rounds between reports: unset, empty or 0 is off, 1 is
/// every 64, N is every N; else invalid (`gpu_profile.zig:83  pub fn every`).
pub fn every(value: Option<&str>) -> Result<Option<u64>, ProfileError> {
    let Some(v) = value else { return Ok(None) };
    if v.is_empty() {
        return Ok(None);
    }
    if !v.bytes().all(|c| c.is_ascii_digit()) {
        return Err(ProfileError::InvalidProfile);
    }
    let n: u64 = v.parse().map_err(|_| ProfileError::InvalidProfile)?;
    Ok(match n {
        0 => None,
        1 => Some(DEFAULT_EVERY),
        _ => Some(n),
    })
}

/// `gpu_profile.zig:83  error{InvalidProfile}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileError {
    InvalidProfile,
}

impl std::fmt::Display for ProfileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("invalid profile")
    }
}

impl std::error::Error for ProfileError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `gpu_profile.zig:141` test "disabled profiling keeps the caller
    /// encoder and records no spans" (host span guard stands in for the
    /// encoder identity).
    #[test]
    fn disabled_profiling_keeps_caller_encoder_and_records_no_spans() {
        let trace = Trace::new();
        assert!(!trace.begins_span());
        trace.record_span(Class::Dense, 0.001, None);
        assert!(!trace.begins_span());
        assert_eq!(0, trace.calls(Class::Dense));
        assert_eq!(0.0, trace.spanned());
    }

    /// Mirrors `gpu_profile.zig:151` test "rounds and records count only while
    /// enabled; a record is not a span".
    #[test]
    fn rounds_and_records_count_only_while_enabled() {
        let trace = Trace::with_report_every(false, 0);
        trace.round();
        trace.record(Class::Drafter, 0.5);
        assert_eq!(0, trace.rounds());
        assert_eq!(0, trace.calls(Class::Drafter));
        trace.set_enabled(true);
        trace.record(Class::Drafter, 0.5);
        trace.round();
        trace.round();
        assert_eq!(2, trace.rounds());
        assert_eq!(1, trace.calls(Class::Drafter));
        assert_eq!(0.5, trace.seconds(Class::Drafter));
        assert_eq!(0.0, trace.spanned());
    }

    /// Mirrors `gpu_profile.zig:166` test "a held trace keeps the frame's
    /// encoder, and each hold gives back the trace it took".
    #[test]
    fn held_trace_keeps_frame_encoder_and_holds_balance() {
        let trace = Trace::with_report_every(true, DEFAULT_EVERY);
        let mut first = Hold::default();
        let mut second = Hold::default();
        first.take(Some(&trace));
        second.take(Some(&trace));
        assert!(!trace.begins_span());
        trace.record_span(Class::Dense, 0.001, None);
        assert_eq!(0, trace.calls(Class::Dense));
        first.release();
        assert_eq!(1, trace.holds());
        second.release();
        second.release();
        assert_eq!(0, trace.holds());
        first.take(None);
        first.release();
    }

    /// Mirrors `gpu_profile.zig:184` test "a paused trace splits and counts
    /// nothing, then runs as before".
    #[test]
    fn paused_trace_splits_and_counts_nothing_then_resumes() {
        let trace = Trace::with_report_every(true, 0);
        let paused = pause(Some(&trace));
        assert!(!trace.begins_span());
        trace.record_span(Class::Attention, 0.002, None);
        trace.round();
        trace.record(Class::Drafter, 1.0);
        assert_eq!(0, trace.rounds());
        assert_eq!(0, trace.calls(Class::Drafter));
        assert_eq!(0, trace.calls(Class::Attention));
        paused.end();
        assert!(trace.is_enabled());
        trace.round();
        assert_eq!(1, trace.rounds());
        let off = Trace::new();
        pause(Some(&off)).end();
        assert!(!off.is_enabled());
        pause(None).end();
    }

    /// Mirrors `gpu_profile.zig:203` test "TF_Q27_PROFILE is off unless 1
    /// (every 64 rounds) or a round count".
    #[test]
    fn tf_q27_profile_parses_round_cadence() {
        assert_eq!(Ok(None), every(None));
        assert_eq!(Ok(None), every(Some("")));
        assert_eq!(Ok(None), every(Some("0")));
        assert_eq!(Ok(None), every(Some("000")));
        assert_eq!(Ok(Some(DEFAULT_EVERY)), every(Some("1")));
        assert_eq!(Ok(Some(16)), every(Some("16")));
        for v in [
            "on",
            "true",
            "-1",
            "+2",
            " 1",
            "1 ",
            "1_0",
            "0x10",
            "1.5",
            "99999999999999999999",
        ] {
            assert_eq!(Err(ProfileError::InvalidProfile), every(Some(v)));
        }
    }

    /// Port-added: span shape aggregation, overflow table, report lines and
    /// rest cadence.
    #[test]
    fn span_shapes_reports_and_rest_cadence() {
        let trace = Trace::with_report_every(true, 2);
        let shape = Shape {
            n: 10240,
            k: 5120,
            sk: 2,
            bits: 4,
            ..Shape::default()
        };
        trace.record_span(Class::Dense, 0.020, Some(shape));
        trace.record_span(Class::Dense, 0.010, Some(shape));
        trace.record_span(Class::Norm, 0.005, None);
        assert_eq!(2, trace.calls(Class::Dense));
        assert_eq!(0.030, trace.seconds(Class::Dense));
        assert!((trace.spanned() - 0.035).abs() < 1e-12);
        let shapes = trace.shapes();
        assert_eq!(1, shapes.len());
        assert_eq!(2, shapes[0].calls);
        assert_eq!(0.030, shapes[0].gpu_seconds);
        assert!(!trace.shapes_overflow());

        for i in 0..40u32 {
            let s = Shape {
                n: 100 + i as usize,
                k: 32,
                ..Shape::default()
            };
            trace.record_span(Class::Copy, 0.0001, Some(s));
        }
        assert!(trace.shapes_overflow());
        assert_eq!(32, trace.shapes().len());

        trace.round();
        let lines = trace.report_lines();
        assert!(lines[0].contains("1 rounds"));
        assert!(lines.iter().any(|l| l.contains("gpu profile: dense")));
        assert!(!trace.report_rest_lines().is_empty());
        trace.round();
        trace.round();
        assert_eq!(3, trace.rounds());
        assert_eq!(3 % 2, 1);
        assert!(!trace.report_rest_lines().is_empty());
        trace.round();
        assert_eq!(0, trace.rounds() % trace.report_every());
        assert!(trace.report_rest_lines().is_empty());

        let empty = Trace::with_report_every(true, 0);
        assert!(empty.report_lines().is_empty());
    }
}

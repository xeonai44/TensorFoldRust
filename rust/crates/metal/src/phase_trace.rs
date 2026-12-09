//! Bounded timestamp receipts from existing command-buffer waits; no
//! handlers, extra waits or retained buffers.
//!
//! Port of `zig/src/metal/phase_trace.zig` (255 lines). The command buffer's
//! trace reads are the [`TracedCommand`] trait; the thread-local current
//! trace is the port's erased-pointer pattern, bracketed by begin/end.

use std::cell::{Cell, RefCell};

/// The command kinds the trace marks (upstream phase_trace.zig:3 Kind).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Other,
    Target,
    Argmax,
}

/// The commands a round records at most.
pub const MAX_COMMANDS: usize = 128;

/// The round's request metadata (upstream phase_trace.zig:5 Meta).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Meta {
    pub streams: usize,
    pub rows: usize,
    pub eligible: bool,
    pub keys: [usize; 128],
    pub turns: [u64; 128],
    pub grants: [u32; 128],
    pub growth: usize,
}

impl Default for Meta {
    fn default() -> Meta {
        Meta {
            streams: 0,
            rows: 0,
            eligible: false,
            keys: [0; 128],
            turns: [0; 128],
            grants: [0; 128],
            growth: 0,
        }
    }
}

/// One recorded command (upstream phase_trace.zig:14 Command).
#[derive(Clone, Copy, Debug)]
struct Command {
    key: usize,
    use_: u32,
    kind: Kind,
    submit: f64,
    observed: f64,
    gpu: Option<[f64; 2]>,
}

/// One round's receipt (upstream phase_trace.zig:22 Round).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Round {
    pub id: u64,
    pub meta: Meta,
    pub host: f64,
    pub target_start: f64,
    pub target_end: f64,
    pub target_submit: f64,
    pub target_observed: f64,
    pub arg_start: f64,
    pub arg_end: f64,
    pub submit: f64,
    pub observed: f64,
    pub covered_ms: f64,
    pub boundary: bool,
    pub valid: bool,
}

thread_local! {
    /// The trace a submission records into, bracketed by `begin`/`end`.
    static CURRENT: Cell<Option<*mut Trace>> = const { Cell::new(None) };
}

/// The running trace (upstream phase_trace.zig:39 Trace).
pub struct Trace {
    pub queue: usize,
    pub verify_queue: usize,
    pub now: fn() -> f64,
    pub kind: Kind,
    commands: [Option<Command>; MAX_COMMANDS],
    pub n: usize,
    pub overflow: bool,
    pub round: Round,
    pub previous: Option<Round>,
    pub serial: u64,
}

impl Trace {
    /// A trace over one queue and its clock; the verify queue defaults to 0.
    pub fn new(queue: usize, now: fn() -> f64) -> Trace {
        Trace {
            queue,
            verify_queue: 0,
            now,
            kind: Kind::Other,
            commands: [None; MAX_COMMANDS],
            n: 0,
            overflow: false,
            round: Round::default(),
            previous: None,
            serial: 0,
        }
    }

    /// Open a round (no other may be open on this thread) (upstream
    /// phase_trace.zig:51 begin).
    pub fn begin(&mut self, meta: Meta) {
        assert!(
            CURRENT.with(|c| c.get().is_none()),
            "one trace a thread"
        );
        self.n = 0;
        self.overflow = false;
        self.kind = Kind::Other;
        self.serial += 1;
        self.round = Round {
            id: self.serial,
            meta,
            host: (self.now)(),
            ..Round::default()
        };
        let ptr: *mut Trace = self;
        CURRENT.with(|c| c.set(Some(ptr)));
    }

    /// Close the round and emit the previous one beside it (upstream
    /// phase_trace.zig:60 end).
    pub fn end(&mut self, complete: bool) {
        CURRENT.with(|c| c.set(None));
        let r = self.finish(complete);
        if let Some(p) = self.previous {
            emit(&p, &r);
        }
        self.previous = Some(r);
    }

    /// Emit the pending round and clear it (upstream phase_trace.zig:66
    /// flush).
    pub fn flush(&mut self) {
        if let Some(p) = self.previous {
            emit(&p, &Round::default());
        }
        self.previous = None;
    }

    /// Settle the round: the target and argmax spans, the validity rules,
    /// and the covered work union (upstream phase_trace.zig:70 finish).
    pub fn finish(&self, complete: bool) -> Round {
        let mut r = self.round;
        r.valid = complete && !self.overflow && self.n > 0;
        let mut arg_count: usize = 0;
        for c in self.commands[..self.n].iter().flatten() {
            if c.kind == Kind::Target {
                r.target_submit = if r.target_submit == 0.0 {
                    c.submit
                } else {
                    r.target_submit.min(c.submit)
                };
                r.target_observed = r.target_observed.max(c.observed);
            } else if c.kind == Kind::Argmax {
                arg_count += 1;
                r.submit = c.submit;
                r.observed = c.observed;
            }
            let Some(gpu) = c.gpu else {
                if c.kind != Kind::Other {
                    r.valid = false;
                }
                continue;
            };
            if !(gpu[0] > 0.0 && gpu[1] >= gpu[0] && gpu[1].is_finite()) {
                r.valid = false;
                continue;
            }
            if c.kind == Kind::Target {
                r.target_start = if r.target_start == 0.0 {
                    gpu[0]
                } else {
                    r.target_start.min(gpu[0])
                };
                r.target_end = r.target_end.max(gpu[1]);
            } else if c.kind == Kind::Argmax {
                r.arg_start = gpu[0];
                r.arg_end = gpu[1];
            }
        }
        r.boundary = arg_count == 1;
        r.valid = r.valid
            && r.target_start > 0.0
            && (arg_count == 0 || (arg_count == 1 && r.arg_start >= r.target_end));
        if r.boundary {
            let mut spans: Vec<[f64; 2]> = Vec::new();
            for c in self.commands[..self.n].iter().flatten() {
                if c.kind != Kind::Other {
                    continue;
                }
                let Some(gpu) = c.gpu else {
                    if c.submit < r.submit {
                        r.valid = false;
                    }
                    continue;
                };
                let lo = r.target_end.max(gpu[0]);
                let hi = r.arg_start.min(gpu[1]);
                if hi > lo {
                    spans.push([lo, hi]);
                }
            }
            spans.sort_by(|x, y| x[0].partial_cmp(&y[0]).expect("finite spans"));
            let mut covered_end = r.target_end;
            for s in spans {
                r.covered_ms += 0f64.max(s[1] - covered_end.max(s[0])) * 1000.0;
                covered_end = covered_end.max(s[1]);
            }
        }
        r
    }
}

/// What the trace reads of a command buffer (upstream's `cb` with its
/// three methods and `use` field).
pub trait TracedCommand {
    fn trace_queue(&self) -> usize;
    fn trace_key(&self) -> usize;
    fn use_(&self) -> u32;
    fn gpu_times(&self) -> Option<[f64; 2]>;
}

/// The current trace, if any.
///
/// # Safety
///
/// The pointer is live only between a trace's `begin` and `end` on this
/// thread, which bracket every read.
fn with_current<T>(f: impl FnOnce(&mut Trace) -> T) -> Option<T> {
    let ptr = CURRENT.with(|c| c.get())?;
    // SAFETY: begin/end bracket the pointer's validity on this thread.
    Some(f(unsafe { &mut *ptr }))
}

/// Record a submitted command on the trace's own queues (upstream
/// phase_trace.zig:131 submitted).
pub fn submitted(cb: &impl TracedCommand) {
    with_current(|t| {
        let queue = cb.trace_queue();
        if queue != t.queue && queue != t.verify_queue {
            return;
        }
        if t.n == MAX_COMMANDS {
            t.overflow = true;
            return;
        }
        t.commands[t.n] = Some(Command {
            key: cb.trace_key(),
            use_: cb.use_(),
            kind: t.kind,
            submit: (t.now)(),
            observed: 0.0,
            gpu: None,
        });
        t.n += 1;
    });
}

/// Fill in the waited command's times, matched by key and use from the end
/// (upstream phase_trace.zig:142 waited).
pub fn waited(cb: &impl TracedCommand) {
    with_current(|t| {
        let mut i = t.n;
        while i > 0 {
            i -= 1;
            if let Some(c) = t.commands[i].as_mut() {
                if c.key == cb.trace_key() && c.use_ == cb.use_() {
                    c.gpu = cb.gpu_times();
                    c.observed = (t.now)();
                    return;
                }
            }
        }
    });
}

/// Whether `b` is the next request of `a`'s streams (each turn one on, two at
/// least) (upstream phase_trace.zig:155 same).
pub fn same(a: Meta, b: Meta) -> bool {
    if a.streams == 0
        || a.streams > a.keys.len()
        || a.streams != b.streams
        || a.growth != b.growth
    {
        return false;
    }
    (0..a.streams).all(|i| {
        !(a.keys[i] != b.keys[i] || b.turns[i] != a.turns[i] + 1 || a.turns[i] < 2)
    })
}

fn emit(p: &Round, next: &Round) {
    let mut labels = String::new();
    for (i, grant) in p.meta.grants[..p.meta.streams.min(p.meta.grants.len())]
        .iter()
        .enumerate()
    {
        if i > 0 {
            labels.push('/');
        }
        labels.push_str(&grant.to_string());
    }
    eprintln!(
        "q27_phase v=1 id={} streams={} rows={} grants={} next_rows={} same={} eligible={} gpu={} boundary={} target_start={:.9} target_end={:.9} arg_start={:.9} arg_end={:.9} next_start={:.9} host={:.9} next_host={:.9} target_submit={:.9} target_observed={:.9} submit={:.9} observed={:.9} covered_ms={:.9}",
        p.id,
        p.meta.streams,
        p.meta.rows,
        labels,
        next.meta.rows,
        u8::from(same(p.meta, next.meta)),
        u8::from(p.meta.eligible && next.meta.eligible),
        u8::from(p.valid && next.valid),
        u8::from(p.boundary),
        p.target_start,
        p.target_end,
        p.arg_start,
        p.arg_end,
        next.target_start,
        p.host,
        next.host,
        p.target_submit,
        p.target_observed,
        p.submit,
        p.observed,
        p.covered_ms
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        static READS: Cell<usize> = const { Cell::new(0) };
    }

    fn count_read() -> usize {
        READS.with(|r| {
            r.set(r.get() + 1);
            r.get()
        })
    }

    fn test_clock() -> f64 {
        count_read();
        10.0
    }

    fn reads() -> usize {
        READS.with(Cell::get)
    }

    fn reset() {
        READS.with(|r| r.set(0));
        CURRENT.with(|c| c.set(None));
    }

    #[derive(Clone, Copy)]
    struct Fake {
        use_: u32,
        queue: usize,
        id: usize,
        gpu: Option<[f64; 2]>,
    }

    impl Default for Fake {
        fn default() -> Fake {
            Fake {
                use_: 1,
                queue: 7,
                id: 1,
                gpu: Some([1.0, 2.0]),
            }
        }
    }

    impl TracedCommand for Fake {
        fn trace_queue(&self) -> usize {
            count_read();
            self.queue
        }
        fn trace_key(&self) -> usize {
            count_read();
            self.id
        }
        fn use_(&self) -> u32 {
            self.use_
        }
        fn gpu_times(&self) -> Option<[f64; 2]> {
            count_read();
            self.gpu
        }
    }

    #[test]
    fn off_never_reads_clocks_buffers_or_installs_a_handler() {
        // upstream phase_trace.zig:193's test
        reset();
        submitted(&Fake::default());
        waited(&Fake::default());
        assert_eq!(reads(), 0);
    }

    #[test]
    fn metal_3_and_metal_4_verify_queues_both_record() {
        // upstream phase_trace.zig:200's test
        reset();
        let mut t = Trace {
            verify_queue: 8,
            ..Trace::new(7, test_clock)
        };
        t.begin(Meta::default());
        t.kind = Kind::Target;
        submitted(&Fake { id: 1, ..Fake::default() });
        submitted(&Fake {
            id: 2,
            queue: 8,
            ..Fake::default()
        });
        submitted(&Fake {
            id: 3,
            queue: 9,
            ..Fake::default()
        });
        assert_eq!(t.n, 2);
        waited(&Fake {
            id: 2,
            queue: 8,
            ..Fake::default()
        });
        assert!(t.commands[1].expect("recorded").gpu.is_some());
        CURRENT.with(|c| c.set(None));
    }

    #[test]
    fn completed_times_exclude_argmax_runtime_and_union_covered_work() {
        // upstream phase_trace.zig:214's test
        let mut t = Trace::new(7, test_clock);
        t.begin(Meta::default());
        t.kind = Kind::Target;
        submitted(&Fake { id: 1, ..Fake::default() });
        waited(&Fake {
            id: 1,
            gpu: Some([1.0, 2.0]),
            ..Fake::default()
        });
        t.kind = Kind::Other;
        submitted(&Fake { id: 2, ..Fake::default() });
        waited(&Fake {
            id: 2,
            gpu: Some([2.1, 2.3]),
            ..Fake::default()
        });
        submitted(&Fake { id: 3, ..Fake::default() });
        waited(&Fake {
            id: 3,
            gpu: Some([2.2, 2.4]),
            ..Fake::default()
        });
        t.kind = Kind::Argmax;
        submitted(&Fake { id: 4, ..Fake::default() });
        waited(&Fake {
            id: 4,
            gpu: Some([2.5, 4.0]),
            ..Fake::default()
        });
        let r = t.finish(true);
        assert!(r.valid && r.boundary);
        assert!((r.covered_ms - 300.0).abs() <= 1e-9);
        assert!(((r.arg_start - r.target_end) * 1000.0 - r.covered_ms - 200.0).abs() <= 1e-9);
        CURRENT.with(|c| c.set(None));
    }

    #[test]
    fn missing_feedback_overflow_and_request_transitions_are_invalid() {
        // upstream phase_trace.zig:234's test
        let mut t = Trace::new(7, test_clock);
        t.begin(Meta::default());
        t.kind = Kind::Target;
        submitted(&Fake::default());
        waited(&Fake { gpu: None, ..Fake::default() });
        assert!(!t.finish(true).valid);
        assert_eq!(t.finish(true).target_observed, 10.0);
        waited(&Fake::default());
        assert!(t.finish(true).valid);
        for _ in 0..MAX_COMMANDS {
            submitted(&Fake::default());
        }
        assert!(t.overflow);
        let mut a = Meta {
            streams: 1,
            ..Meta::default()
        };
        a.keys[0] = 1;
        a.turns[0] = 2;
        let mut b = a;
        b.turns[0] += 1;
        assert!(same(a, b));
        b.keys[0] = 2;
        assert!(!same(a, b));
        CURRENT.with(|c| c.set(None));
    }
}

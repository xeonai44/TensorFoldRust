//! The Sliding/Living Weights learner contract.
//!
//! Port of the `Example`, `LearnRequest`, `LearnEvent`, `LearnSink`, `Learner` and
//! `LearnError` declarations of `zig/src/core/engine_api.zig` (lines 225-266). No engine
//! implements these yet (Phase 3); the contract is ported now so the server's
//! translation layer can be built against the final shape.

/// Upstream: `engine_api.zig:223  pub const LearnError = error{ Closed, Busy, Unsupported };`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LearnError {
    Closed,
    Busy,
    Unsupported,
}

/// A worked example for the learner: token ids whose answer starts at `start` (rows from
/// start - 1 on predict it).
///
/// Upstream: `engine_api.zig:225  pub const Example = struct { ids, start }`.
#[derive(Clone, Copy, Debug)]
pub struct Example<'a> {
    pub ids: &'a [u32],
    pub start: u32,
}

/// One fact's lesson (Sliding Weights): answers, held-out answers, near misses, and
/// prompts that must not move.
///
/// Upstream: `engine_api.zig:228  pub const LearnRequest = struct { ... }`. The upstream
/// default `steps` is 60.
#[derive(Clone, Copy, Debug)]
pub struct LearnRequest<'a> {
    pub train: &'a [Example<'a>],
    pub held: &'a [Example<'a>],
    pub near: &'a [Example<'a>],
    /// Answers of every kind this lesson's change must leave as they are.
    pub keep: &'a [Example<'a>],
    /// Instead take the last lesson's change back, as if it never ran.
    pub undo: bool,
    /// Bounded steps this time at most.
    pub steps: u32,
    /// More steps on the last lesson's rows, which are not captured again.
    pub more: bool,
    /// The last lesson made a plain change of the model's weights, then checked.
    pub commit: bool,
    /// Every lesson's weight change written into the model's own shards.
    pub save: bool,
}

impl<'a> Default for LearnRequest<'a> {
    /// Mirrors the Zig defaults at `engine_api.zig:229` (`steps = 60`).
    fn default() -> Self {
        LearnRequest {
            train: &[],
            held: &[],
            near: &[],
            keep: &[],
            undo: false,
            steps: 60,
            more: false,
            commit: false,
            save: false,
        }
    }
}

/// A lesson's outcome in order, ending with `done` (a message says why it failed); slices
/// live only during the call.
///
/// Upstream: `engine_api.zig:241  pub const LearnEvent = union(enum) { learned, done }`.
#[derive(Clone, Copy, Debug)]
pub enum LearnEvent<'a> {
    Learned {
        recalled: bool,
        steps: u32,
        loss: f32,
    },
    Done {
        message: &'a str,
    },
}

/// Where a learn request's events go; called on the engine's thread, so it must return at
/// once.
///
/// Upstream: `engine_api.zig:248  pub const LearnSink = struct { ctx, event }`.
pub trait LearnSink {
    fn event(&mut self, event: LearnEvent<'_>);
}

/// A family's learner, which the lane host steps one bounded unit at a time while no
/// stream decodes.
///
/// Upstream: `engine_api.zig:255  pub const Learner = struct { ctx, begin, step, abort }`.
/// The ctx pointer disappears: the lane host holds a boxed implementor and feeds it
/// owned lessons; the events a step reports ride `LearnerStep.report`, which the
/// host maps onto the request's sink (upstream's adapter emits them itself).
pub trait Learner: Send {
    /// Start a job; the host owns the request's sink from here on.
    fn begin(&mut self, lesson: &OwnedLesson) -> Result<(), String>;
    /// One bounded unit of the job: `changed` when weights moved (kept prompt
    /// states are then dropped), `done` when it ended, and the round's report.
    fn step(&mut self) -> LearnerStep;
    /// End the open job now; the host still sends `done`, with the reason.
    fn abort(&mut self);
}

/// The round's outcome, as the adapter's events carry it (upstream
/// slide.zig:26 Report through the adapter's emit).
#[derive(Clone, Debug, PartialEq)]
pub enum LearnReport {
    Learned { recalled: bool, steps: u32, loss: f32 },
    Failed(String),
}

#[derive(Clone, Debug)]
pub struct LearnerStep {
    pub done: bool,
    pub changed: bool,
    pub report: Option<LearnReport>,
}

/// The lesson's example in owned form (upstream `api.Example` — the
/// queue's copy outlives the request's borrows).
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedExample {
    pub ids: Vec<u32>,
    pub start: u32,
}

/// The learn request in owned form: what the lane host's lesson queue
/// holds while the caller's borrows end (upstream keeps the request
/// pointer valid until done — the caller's frame outlives the wait; the
/// port copies, so the contract is ownership instead).
#[derive(Clone, Debug, Default)]
pub struct OwnedLesson {
    pub train: Vec<OwnedExample>,
    pub held: Vec<OwnedExample>,
    pub near: Vec<OwnedExample>,
    pub keep: Vec<OwnedExample>,
    pub undo: bool,
    pub steps: u32,
    pub more: bool,
    pub commit: bool,
    pub save: bool,
}

impl OwnedLesson {
    /// The request copied off the engine's borrowed shape (the lane
    /// host's learn queue; upstream keeps the caller's pointer valid
    /// until done — the port copies, so the contract is ownership).
    pub fn from_borrowed(request: &LearnRequest<'_>) -> OwnedLesson {
        let copy = |xs: &[Example<'_>]| {
            xs.iter()
                .map(|e| OwnedExample {
                    ids: e.ids.to_vec(),
                    start: e.start,
                })
                .collect::<Vec<OwnedExample>>()
        };
        OwnedLesson {
            train: copy(request.train),
            held: copy(request.held),
            near: copy(request.near),
            keep: copy(request.keep),
            undo: request.undo,
            steps: request.steps,
            more: request.more,
            commit: request.commit,
            save: request.save,
        }
    }
}

/// The caller's sink as the engine thread sees it: an erased pointer
/// the host emits through (upstream's copied `{ctx, event}` sink value;
/// the erased-pointer pattern the trainer's encoders ride).
#[derive(Clone, Copy)]
pub struct SinkRef(pub *mut dyn LearnSink);

// SAFETY: the sink lives in the caller's frame, which waits on the
// host's done before it returns (upstream's run() loop holds the same
// frame); the host emits from its engine thread only.
unsafe impl Send for SinkRef {}
unsafe impl Sync for SinkRef {}

/// One learn request copied off the caller's borrows (upstream
/// lane_host.zig:118's Lesson queue entry — the request copied, the
/// sink the caller's, valid until done).
pub struct QueuedLesson {
    pub lesson: OwnedLesson,
    pub sink: SinkRef,
}

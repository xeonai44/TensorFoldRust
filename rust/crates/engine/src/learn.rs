//! The Sliding/Living Weights learner contract.
//!
//! Port of `learning_api.zig` and the learner-facing declarations of
//! `zig/src/core/engine_api.zig` (`Example`, `LearnError`). The Zig interface
//! keeps the caller's request pointer valid until `done`; the port's lane-host
//! seam copies it into [`OwnedLesson`] when queueing, and [`Learner`] keeps the
//! copied-step shape so the learner can run on the engine thread safely.

use crate::pocket_audit::{OwnedAudit, Request as AuditRequest};

/// Upstream: `engine_api.zig:273  pub const LearnError = error{ Closed, Busy, Unsupported };`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LearnError {
    Closed,
    Busy,
    Unsupported,
}

impl std::fmt::Display for LearnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LearnError::Closed => "Closed",
            LearnError::Busy => "Busy",
            LearnError::Unsupported => "Unsupported",
        })
    }
}

impl std::error::Error for LearnError {}

/// A worked example for the learner: token ids, the answer from `start`;
/// `decide`: its assistant header's last row; `subject`: the row of its last
/// token; `value`: the row before its answer's value (0: none); `context`: the
/// rows of a conversation before its own turn, which other examples share
/// (0: none).
///
/// Upstream: `engine_api.zig:285  pub const Example`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Example<'a> {
    pub ids: &'a [u32],
    pub start: u32,
    pub decide: u32,
    pub subject: u32,
    pub value: u32,
    pub context: u32,
}

/// A neuron a pocket lesson placed (Sliding Weights): its layer, its index in
/// that layer's pocket, the row it keys on.
///
/// Upstream: `learning_api.zig:30  pub const Neuron`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Neuron {
    pub layer: u16,
    pub neuron: u16,
    pub key: NeuronKey,
}

/// Which row of an example a neuron keys on.
///
/// Upstream: `learning_api.zig:31  pub const NeuronKey = enum { reply, subject, value };`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NeuronKey {
    #[default]
    Reply,
    Subject,
    Value,
}

impl NeuronKey {
    /// The tag name, as Zig's `@tagName` prints it.
    pub fn name(self) -> &'static str {
        match self {
            NeuronKey::Reply => "reply",
            NeuronKey::Subject => "subject",
            NeuronKey::Value => "value",
        }
    }

    /// Parse the tag name, else None.
    pub fn parse(name: &str) -> Option<NeuronKey> {
        match name {
            "reply" => Some(NeuronKey::Reply),
            "subject" => Some(NeuronKey::Subject),
            "value" => Some(NeuronKey::Value),
            _ => None,
        }
    }
}

/// One trial removal, resolved by the server's checks.
///
/// Upstream: `learning_api.zig:20  shrink: enum { none, next, keep, restore } = .none`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Shrink {
    #[default]
    None,
    Next,
    Keep,
    Restore,
}

impl Shrink {
    /// The tag name, as Zig's `@tagName` prints it.
    pub fn name(self) -> &'static str {
        match self {
            Shrink::None => "none",
            Shrink::Next => "next",
            Shrink::Keep => "keep",
            Shrink::Restore => "restore",
        }
    }

    /// Parse the tag name, else None.
    pub fn parse(name: &str) -> Option<Shrink> {
        match name {
            "none" => Some(Shrink::None),
            "next" => Some(Shrink::Next),
            "keep" => Some(Shrink::Keep),
            "restore" => Some(Shrink::Restore),
            _ => None,
        }
    }
}

/// A pocket lesson's stage, as it runs: its rows read, its neurons fitted,
/// their outputs, its held-out answers judged.
///
/// Upstream: `learning_api.zig:34  pub const LearnPhase = enum { reading, fitting, values, checking };`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LearnPhase {
    #[default]
    Reading,
    Fitting,
    Values,
    Checking,
}

impl LearnPhase {
    /// The tag name, as Zig's `@tagName` prints it.
    pub fn name(self) -> &'static str {
        match self {
            LearnPhase::Reading => "reading",
            LearnPhase::Fitting => "fitting",
            LearnPhase::Values => "values",
            LearnPhase::Checking => "checking",
        }
    }

    /// Parse the tag name, else None.
    pub fn parse(name: &str) -> Option<LearnPhase> {
        match name {
            "reading" => Some(LearnPhase::Reading),
            "fitting" => Some(LearnPhase::Fitting),
            "values" => Some(LearnPhase::Values),
            "checking" => Some(LearnPhase::Checking),
            _ => None,
        }
    }
}

/// Where a pocket lesson stands: its unit `at` of `of` (0: unknown), its
/// outputs' loss, its neurons once placed.
///
/// Upstream: `learning_api.zig:37  pub const LearnProgress`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LearnProgress<'a> {
    pub phase: LearnPhase,
    pub at: u32,
    pub of: u32,
    pub loss: f32,
    pub neurons: &'a [Neuron],
}

/// One fact's lesson (Sliding Weights): answers, held-out answers, near
/// misses, and prompts that must not move.
///
/// Upstream: `learning_api.zig:2  pub const LearnRequest`. The upstream
/// default `steps` is 60. The legacy `commit` field from the earlier port
/// revision is kept default-false for the existing Rust learner surface.
#[derive(Clone, Copy, Debug)]
pub struct LearnRequest<'a> {
    /// Explicit read-only forward probe; None for a normal lesson.
    pub audit: Option<&'a AuditRequest<'a>>,
    pub train: &'a [Example<'a>],
    /// Opt-in capacity policy may reuse silent, unowned interior neurons.
    pub reuse_deleted: bool,
    /// A correction's old answers, cancelled by new subject neurons only.
    pub against: &'a [Example<'a>],
    /// The facts' answers with thinking on, learned beside `train` (one of
    /// each a step).
    pub think: &'a [Example<'a>],
    pub held: &'a [Example<'a>],
    pub near: &'a [Example<'a>],
    /// Answers of every kind this lesson's change must leave as they are.
    pub keep: &'a [Example<'a>],
    /// More wordings of the fact's questions, for its router (prompts only).
    pub asked: &'a [Example<'a>],
    /// Questions it must not answer, for its router (prompts only).
    pub unasked: &'a [Example<'a>],
    /// Questions the last lesson took, with the answers they had (a reroute's).
    pub kept: &'a [Example<'a>],
    /// Instead take the last lesson's change back, as if it never ran.
    pub undo: bool,
    /// Bounded steps this time at most.
    pub steps: u32,
    /// More steps on the last lesson's rows, which are not captured again.
    pub more: bool,
    /// The last lesson's router fitted again with `unasked` among what it must
    /// not take.
    pub reroute: bool,
    /// The last lesson taken out whole.
    pub drop: bool,
    /// Every kept lesson written beside the model's shards, each with its
    /// router.
    pub save: bool,
    /// One trial removal, resolved by the server's checks.
    pub shrink: Shrink,
    /// Instead zero these neurons of facts a newer fact replaces.
    pub retire: &'a [Neuron],
    /// Instead put back the neurons the last retire zeroed (the newer fact was
    /// not learned).
    pub unretire: bool,
    /// Instead zero these neurons' input weights (a fact deleted on request),
    /// kept to put back.
    pub forget: &'a [Neuron],
    /// Instead put back, bit for bit, what the last forget changed (a kept fact
    /// did not come back).
    pub unforget: bool,
    /// Legacy port-only flag from the earlier lesson revision; retained for the
    /// existing `slide`/`nemotron` callers.
    pub commit: bool,
}

impl<'a> Default for LearnRequest<'a> {
    /// Mirrors the Zig defaults (`steps = 60`, every flag false, empty slices).
    fn default() -> Self {
        LearnRequest {
            audit: None,
            train: &[],
            reuse_deleted: false,
            against: &[],
            think: &[],
            held: &[],
            near: &[],
            keep: &[],
            asked: &[],
            unasked: &[],
            kept: &[],
            undo: false,
            steps: 60,
            more: false,
            reroute: false,
            drop: false,
            save: false,
            shrink: Shrink::None,
            retire: &[],
            unretire: false,
            forget: &[],
            unforget: false,
            commit: false,
        }
    }
}

/// A lesson's outcome in order, ending with `done` (a message says why it
/// failed); slices live only during the call.
///
/// Upstream: `learning_api.zig:40  pub const LearnEvent = union(enum) { learned, progress, done }`.
#[derive(Clone, Copy, Debug)]
pub enum LearnEvent<'a> {
    Learned {
        recalled: bool,
        steps: u32,
        loss: f32,
        /// A pocket lesson's neurons.
        neurons: &'a [Neuron],
        candidate: bool,
    },
    Progress(LearnProgress<'a>),
    Done {
        message: &'a str,
        before_begin: bool,
    },
}

/// Where a learn request's events go; called on the engine's thread, so it must
/// return at once.
///
/// Upstream: `learning_api.zig:47  pub const LearnSink = struct { ctx, event }`.
pub trait LearnSink {
    fn event(&mut self, event: LearnEvent<'_>);
}

/// A family's learner, which the lane host steps one bounded unit at a time
/// while no stream decodes.
///
/// Upstream: `learning_api.zig:55  pub const Learner = struct { ctx,
/// read_only_audit, begin, step, abort, Step }`. The ctx pointer disappears:
/// the lane host holds a boxed implementor and feeds it owned lessons; the
/// events a step reports ride `LearnerStep.report`, which the host maps onto
/// the request's sink (upstream's adapter emits them itself). `read_only_audit`
/// is the upstream field as an accessor; `LearnerStep.stale` carries upstream's
/// `Step.stale` put-back flag.
pub trait Learner: Send {
    /// Whether this learner accepts read-only audit requests.
    fn read_only_audit(&self) -> bool {
        false
    }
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

/// Upstream: `learning_api.zig:66  Learner.Step` (plus the port's report
/// channel). `stale` means the device lacks a put-back the learner holds, so
/// replies are refused until a later step clears it.
#[derive(Clone, Debug, Default)]
pub struct LearnerStep {
    pub done: bool,
    pub changed: bool,
    pub stale: bool,
    pub report: Option<LearnReport>,
}

/// The upstream name of a learner's step result (`Learner.Step`).
pub type Step = LearnerStep;

/// The lesson's example in owned form (upstream `api.Example` — the
/// queue's copy outlives the request's borrows).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OwnedExample {
    pub ids: Vec<u32>,
    pub start: u32,
    pub decide: u32,
    pub subject: u32,
    pub value: u32,
    pub context: u32,
}

impl OwnedExample {
    fn from_borrowed(e: &Example<'_>) -> OwnedExample {
        OwnedExample {
            ids: e.ids.to_vec(),
            start: e.start,
            decide: e.decide,
            subject: e.subject,
            value: e.value,
            context: e.context,
        }
    }
}

/// The learn request in owned form: what the lane host's lesson queue
/// holds while the caller's borrows end (upstream keeps the request
/// pointer valid until done — the caller's frame outlives the wait; the
/// port copies, so the contract is ownership instead).
#[derive(Clone, Debug, Default)]
pub struct OwnedLesson {
    /// An explicit read-only forward probe; its shared completion flag and
    /// peaks stay the caller's until done (upstream keeps the request
    /// pointer valid until done; the port copies the owned audit while its
    /// shared handles still point at the caller's outputs).
    pub audit: Option<OwnedAudit>,
    pub train: Vec<OwnedExample>,
    pub reuse_deleted: bool,
    pub against: Vec<OwnedExample>,
    pub think: Vec<OwnedExample>,
    pub held: Vec<OwnedExample>,
    pub near: Vec<OwnedExample>,
    pub keep: Vec<OwnedExample>,
    pub asked: Vec<OwnedExample>,
    pub unasked: Vec<OwnedExample>,
    pub kept: Vec<OwnedExample>,
    pub undo: bool,
    pub steps: u32,
    pub more: bool,
    pub reroute: bool,
    pub drop: bool,
    pub save: bool,
    pub shrink: Shrink,
    pub retire: Vec<Neuron>,
    pub unretire: bool,
    pub forget: Vec<Neuron>,
    pub unforget: bool,
    /// Legacy port-only flag from the earlier lesson revision.
    pub commit: bool,
}

impl OwnedLesson {
    /// The request copied off the engine's borrowed shape (the lane
    /// host's learn queue; upstream keeps the caller's pointer valid
    /// until done — the port copies, so the contract is ownership).
    pub fn from_borrowed(request: &LearnRequest<'_>) -> OwnedLesson {
        let copy = |xs: &[Example<'_>]| xs.iter().map(OwnedExample::from_borrowed).collect();
        OwnedLesson {
            audit: request.audit.map(OwnedAudit::from_borrowed),
            train: copy(request.train),
            reuse_deleted: request.reuse_deleted,
            against: copy(request.against),
            think: copy(request.think),
            held: copy(request.held),
            near: copy(request.near),
            keep: copy(request.keep),
            asked: copy(request.asked),
            unasked: copy(request.unasked),
            kept: copy(request.kept),
            undo: request.undo,
            steps: request.steps,
            more: request.more,
            reroute: request.reroute,
            drop: request.drop,
            save: request.save,
            shrink: request.shrink,
            retire: request.retire.to_vec(),
            unretire: request.unretire,
            forget: request.forget.to_vec(),
            unforget: request.unforget,
            commit: request.commit,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pocket_audit::{Peaks, Probe};
    use std::sync::Arc;

    /// Port-added: the newer learning_api shape's defaults, tag names and
    /// owned copy.
    #[test]
    fn learn_request_defaults_and_owned_copy_mirror_learning_api() {
        let r = LearnRequest::default();
        assert_eq!(r.steps, 60);
        assert!(!r.reuse_deleted && !r.undo && !r.more && !r.reroute && !r.drop && !r.save);
        assert!(!r.unretire && !r.unforget && !r.commit);
        assert_eq!(r.shrink, Shrink::None);
        assert!(r.audit.is_none());
        assert!(r.train.is_empty() && r.against.is_empty() && r.think.is_empty());
        assert!(r.asked.is_empty() && r.unasked.is_empty() && r.kept.is_empty());
        assert!(r.retire.is_empty() && r.forget.is_empty());

        assert_eq!(NeuronKey::Reply.name(), "reply");
        assert_eq!(NeuronKey::parse("subject"), Some(NeuronKey::Subject));
        assert_eq!(NeuronKey::parse("x"), None);
        for phase in [
            LearnPhase::Reading,
            LearnPhase::Fitting,
            LearnPhase::Values,
            LearnPhase::Checking,
        ] {
            assert_eq!(LearnPhase::parse(phase.name()), Some(phase));
        }
        for shrink in [Shrink::None, Shrink::Next, Shrink::Keep, Shrink::Restore] {
            assert_eq!(Shrink::parse(shrink.name()), Some(shrink));
        }

        let ids = [1u32, 2, 3];
        let train = [Example {
            ids: &ids,
            start: 2,
            decide: 1,
            subject: 0,
            value: 0,
            context: 0,
        }];
        let neuron = Neuron {
            layer: 4,
            neuron: 5,
            key: NeuronKey::Value,
        };
        let audit_probe_ids = [1u32, 2];
        let audit_probes = [Probe {
            ids: &audit_probe_ids,
        }];
        let audit_peaks = Peaks::zeros(1);
        let audit_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let audit = AuditRequest {
            completed: Some(&audit_done),
            neurons: &[neuron],
            probes: &audit_probes,
            peaks: &audit_peaks,
            ..AuditRequest::default()
        };
        let borrowed = LearnRequest {
            audit: Some(&audit),
            train: &train,
            reuse_deleted: true,
            against: &train,
            think: &train,
            asked: &train,
            unasked: &train,
            kept: &train,
            reroute: true,
            drop: true,
            shrink: Shrink::Keep,
            retire: &[neuron],
            unretire: true,
            forget: &[neuron],
            unforget: true,
            steps: 12,
            ..LearnRequest::default()
        };
        let owned = OwnedLesson::from_borrowed(&borrowed);
        let owned_audit = owned.audit.as_ref().expect("owned audit");
        assert_eq!(owned_audit.neurons, vec![neuron]);
        assert_eq!(owned_audit.probes, vec![vec![1, 2]]);
        owned_audit.set_peak(0, 0, crate::pocket_audit::Peak {
            activation: 0.5,
            row: 4,
        });
        assert_eq!(audit_peaks.snapshot()[0].row, 4);
        if let Some(done) = &owned_audit.completed {
            done.store(true, std::sync::atomic::Ordering::Release);
        }
        assert!(audit_done.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(owned.train.len(), 1);
        assert_eq!(owned.train[0].decide, 1);
        assert_eq!(owned.train[0].ids, vec![1, 2, 3]);
        assert!(owned.reuse_deleted);
        assert_eq!(owned.against.len(), 1);
        assert_eq!(owned.think.len(), 1);
        assert_eq!(owned.asked.len(), 1);
        assert_eq!(owned.unasked.len(), 1);
        assert_eq!(owned.kept.len(), 1);
        assert!(owned.reroute && owned.drop);
        assert_eq!(owned.shrink, Shrink::Keep);
        assert_eq!(owned.retire, vec![neuron]);
        assert!(owned.unretire);
        assert_eq!(owned.forget, vec![neuron]);
        assert!(owned.unforget);
        assert_eq!(owned.steps, 12);

        let learned = LearnEvent::Learned {
            recalled: true,
            steps: 3,
            loss: 0.5,
            neurons: &[neuron],
            candidate: true,
        };
        match learned {
            LearnEvent::Learned {
                recalled,
                neurons,
                candidate,
                ..
            } => {
                assert!(recalled && candidate);
                assert_eq!(neurons.len(), 1);
            }
            _ => panic!("wrong variant"),
        }
        let progress = LearnProgress {
            phase: LearnPhase::Fitting,
            at: 2,
            of: 10,
            loss: 0.25,
            neurons: &[neuron],
        };
        match LearnEvent::Progress(progress) {
            LearnEvent::Progress(p) => assert_eq!((p.phase, p.at, p.of), (LearnPhase::Fitting, 2, 10)),
            _ => panic!("wrong variant"),
        }
        let done = LearnEvent::Done {
            message: "why",
            before_begin: true,
        };
        match done {
            LearnEvent::Done {
                message,
                before_begin,
            } => {
                assert_eq!(message, "why");
                assert!(before_begin);
            }
            _ => panic!("wrong variant"),
        }
        let step = LearnerStep {
            stale: true,
            ..LearnerStep::default()
        };
        assert!(step.stale && !step.done && !step.changed && step.report.is_none());
    }
}

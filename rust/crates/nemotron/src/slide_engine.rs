//! Nemotron's Sliding Weights learner behind the lane host's learn hook:
//! lessons in, learn events out.
//!
//! Port of `zig/src/native/nemotron_slide.zig` (60 lines). Upstream's
//! Adapter stores the sink its begin receives and emits each step's
//! report through it; the port's Learner contract reports the events in
//! the step instead, so the adapter is the `slide::Learner` itself under
//! the erased backend pointer — the trainer's encoder pattern.

use crate::backend::Metal;
use crate::slide::{Learner as SlideLearner, Report};
use tensorfold_engine::learn::{
    Learner, LearnerStep, LearnReport, OwnedExample, OwnedLesson,
};

/// The erased backend pointer the learner rides (upstream's Adapter
/// holds `*tf.nemotron.backend.Metal`; the port's lifetime erasure is
/// the established `cast::<…<'static>>` pattern).
pub struct SlideAdapter {
    learner: SlideLearner<'static>,
}

impl SlideAdapter {
    /// Upstream `Adapter.init` — the learner over the backend's pointer,
    /// erased to 'static (the pointer outlives the host; the lane host's
    /// stop runs before the backend's queue goes away).
    ///
    /// SAFETY: `b` must live as long as the lane host that owns this
    /// adapter (the serve path's leaked backend satisfies it).
    pub fn new(b: &mut Metal<'_>) -> SlideAdapter {
        let b: *mut Metal<'static> = std::ptr::from_mut(b).cast::<Metal<'static>>();
        SlideAdapter {
            learner: SlideLearner::new(b),
        }
    }
}

// SAFETY: the adapter's uses are the lane host's learn steps, which run
// one at a time on the engine thread (upstream's Adapter rides the same
// single-threaded host); the backend pointer is the serve path's leaked
// backend, outliving the host.
unsafe impl Send for SlideAdapter {}

impl Learner for SlideAdapter {
    /// Upstream `begin` — the request's owned examples as the slide
    /// learner's lesson.
    fn begin(&mut self, lesson: &OwnedLesson) -> Result<(), String> {
        let map = |xs: &[OwnedExample]| {
            xs.iter()
                .map(|e| crate::slide::Example {
                    ids: e.ids.clone(),
                    start: e.start,
                })
                .collect::<Vec<crate::slide::Example>>()
        };
        let l = crate::slide::Lesson {
            train: map(&lesson.train),
            held: map(&lesson.held),
            near: map(&lesson.near),
            keep: map(&lesson.keep),
            undo: lesson.undo,
            steps: lesson.steps,
            more: lesson.more,
            commit: lesson.commit,
            save: lesson.save,
        };
        self.learner.begin(l).map_err(|e| e.to_string())
    }

    /// Upstream `step` — one bounded unit; the report rides back as the
    /// events the lane host emits.
    fn step(&mut self) -> LearnerStep {
        let s = self.learner.step();
        let report = s.report.map(|r| match r {
            Report::Learned { recalled, steps, loss } => LearnReport::Learned {
                recalled,
                steps,
                loss,
            },
            Report::Failed(message) => LearnReport::Failed(message),
        });
        LearnerStep {
            done: s.done,
            changed: s.changed,
            stale: false,
            report,
        }
    }

    /// Upstream `abort` — the open job ends; the host sends the close's
    /// done.
    fn abort(&mut self) {
        self.learner.abort();
    }
}

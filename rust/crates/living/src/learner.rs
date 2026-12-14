//! Living Weights' lessons: one learner for every family and backend.
//!
//! Partial port of `zig/src/living/learner.zig` (582 lines): the lesson phase,
//! step result and report types. The `Learner` state itself follows with its
//! trainer and host seams.

/// A lesson's phases.
///
/// Upstream: `learner.zig:46  const Phase`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Idle,
    Build,
    Steps,
    Undo,
    Reroute,
    Drop,
    Save,
    Edit,
    Again,
    Probe,
    Pocket,
    Retire,
    Shrink,
}

/// What a finished lesson reports.
///
/// Upstream: `learner.zig:41  pub const Report`.
#[derive(Clone, Debug, PartialEq)]
pub enum Report {
    /// The lesson was learned (or its neurons fitted).
    Learned {
        recalled: bool,
        steps: u32,
        loss: f32,
        candidate: bool,
    },
    /// Why it did not.
    Failed(String),
}

/// One learner step.
///
/// Upstream: `learner.zig:43  pub const Step`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Step {
    pub done: bool,
    pub changed: bool,
    pub report: Option<Report>,
    /// The put-back is in memory but not on the device (see the API).
    pub stale: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the defaults and the report.
    #[test]
    fn the_step_defaults_and_reports() {
        let idle = Step::default();
        assert!(!idle.done && !idle.changed && idle.report.is_none() && !idle.stale);
        assert_eq!(Phase::default(), Phase::Idle);
        let learned = Report::Learned {
            recalled: true,
            steps: 3,
            loss: 0.25,
            candidate: false,
        };
        let step = Step {
            done: true,
            report: Some(learned.clone()),
            ..Step::default()
        };
        assert_eq!(step.report, Some(learned));
        assert_eq!(
            Report::Failed("no key".to_string()),
            Report::Failed("no key".to_string())
        );
    }
}

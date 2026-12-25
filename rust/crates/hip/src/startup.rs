//! A group's startup in steps every rank takes over the link: one rank's
//! refusal reaches all before any moves on.
//!
//! Port of `zig/src/hip/startup.zig` (host protocol and its three witnesses).

use crate::collective::{How, Link, Step, Verdict};

/// Upstream: `startup.zig:6  pub const Error` plus `Refused`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    PeerRefused,
    LinkFailed,
    Refused,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::PeerRefused => "PeerRefused",
            Error::LinkFailed => "LinkFailed",
            Error::Refused => "Refused",
        })
    }
}

impl std::error::Error for Error {}

/// `problem` set to the reason (`text`).
///
/// Upstream: `startup.zig:12  pub fn refusal`.
pub fn refusal(problem: &mut String, text: impl Into<String>) -> Error {
    *problem = text.into();
    Error::Refused
}

/// One rank's steps; a lone rank (no link) takes them alone. Between two
/// steps a rank runs no collective.
///
/// Upstream: `startup.zig:21  pub const Startup`.
#[derive(Default)]
pub struct Startup<'a> {
    pub link: Option<&'a dyn Link>,
    /// The verdict that stopped this rank: the first rank that refused and
    /// why (None while every rank goes on).
    pub stopped: Option<Verdict>,
}

impl<'a> Startup<'a> {
    /// This rank went through the step: the step's values on every rank, or
    /// `PeerRefused` when a rank did not.
    ///
    /// Upstream: `startup.zig:29  pub fn done`.
    pub fn done(&mut self, values: [u64; 2], how: How) -> Result<[u64; 2], Error> {
        let Some(l) = self.link else {
            return Ok(values);
        };
        let v = match l.agree(Step::ok(values), how) {
            Ok(v) => v,
            Err(_) => return Err(Error::LinkFailed),
        };
        if v.refused != 0 {
            self.stopped = Some(v);
            return Err(Error::PeerRefused);
        }
        Ok(v.values)
    }

    /// This rank cannot go on: every rank hears `why` at the step it is on,
    /// and this rank stops there too.
    ///
    /// Upstream: `startup.zig:38  pub fn refuse`.
    pub fn refuse(&mut self, why: &str) {
        let Some(l) = self.link else {
            return;
        };
        if self.stopped.is_some() {
            return;
        }
        if let Ok(v) = l.agree(Step::refuse(why.as_bytes()), How::First) {
            self.stopped = Some(v);
        }
    }

    /// This rank failed with `err` between steps: the others hear its name (a
    /// step's own failure was heard already).
    ///
    /// Upstream: `startup.zig:47  pub fn failed`.
    pub fn failed(&mut self, err: &str) {
        if err != "PeerRefused" && err != "LinkFailed" {
            self.refuse(err);
        }
    }

    /// This rank's refusal: every rank hears it at the step it is on.
    ///
    /// Upstream: `startup.zig:52  pub fn refuseAll`.
    pub fn refuse_all(&mut self, problem: &mut String, text: impl Into<String>) -> Error {
        let err = refusal(problem, text);
        self.refuse(problem);
        err
    }

    /// A step every rank takes: its values on every rank, or the refusal of
    /// the first rank that could not go on.
    ///
    /// Upstream: `startup.zig:67  pub fn together`.
    pub fn together(
        &mut self,
        values: [u64; 2],
        how: How,
        problem: &mut String,
    ) -> Result<[u64; 2], Error> {
        match self.done(values, how) {
            Ok(v) => Ok(v),
            Err(_) => Err(self.stopped_by(problem)),
        }
    }

    /// Why this rank stopped: another rank refused (named, with its reason),
    /// or the ranks' link failed.
    ///
    /// Upstream: `startup.zig:80  pub fn stoppedBy`.
    pub fn stopped_by(&self, problem: &mut String) -> Error {
        let Some(v) = self.stopped else {
            *problem = "the ranks' link failed during startup".into();
            return Error::Refused;
        };
        let why = String::from_utf8_lossy(v.reason()).into_owned();
        *problem = format!("rank {} of the group refused: {why}", v.rank);
        Error::Refused
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agree::combine;
    use crate::collective::LinkError;
    use std::cell::Cell;

    /// Upstream: `startup.zig:77  test "a lone rank's steps pass its own values; a refusal without a link is its alone"`.
    #[test]
    fn a_lone_ranks_steps_pass_its_own_values_a_refusal_without_a_link_is_its_alone() {
        let mut s = Startup::default();
        assert_eq!(Ok([3, 4]), s.done([3, 4], How::Least));
        s.refuse("no memory");
        assert!(s.stopped.is_none());
    }

    /// A link whose other rank refuses every step with "rank 1 has no memory";
    /// `steps` counts the steps taken.
    struct Refusing {
        steps: Cell<usize>,
    }

    impl Link for Refusing {
        fn send(&self, _: &[u32]) -> Result<(), LinkError> {
            Ok(())
        }
        fn recv(&self, _: &mut Vec<u32>) -> Result<(), LinkError> {
            Ok(())
        }
        fn agree(&self, mine: Step, how: How) -> Result<Verdict, LinkError> {
            self.steps.set(self.steps.get() + 1);
            let steps = [mine, Step::refuse(b"rank 1 has no memory")];
            Ok(combine(&steps, how))
        }
    }

    /// Upstream: `startup.zig:102  test "a step another rank refused stops this rank with that rank's reason"`.
    #[test]
    fn a_step_another_rank_refused_stops_this_rank_with_that_ranks_reason() {
        let f = Refusing {
            steps: Cell::new(0),
        };
        let mut s = Startup {
            link: Some(&f),
            stopped: None,
        };
        assert_eq!(Err(Error::PeerRefused), s.done([1, 1], How::Least));
        assert_eq!(1, s.stopped.unwrap().rank);
        assert_eq!(b"rank 1 has no memory", s.stopped.unwrap().reason());
    }

    /// Upstream: `startup.zig:110  test "a family's refusals: another rank's named with its reason, this rank's heard once, a lone rank's link"`.
    #[test]
    fn a_familys_refusals_another_ranks_named_with_its_reason_this_ranks_heard_once_a_lone_ranks_link() {
        let mut problem = String::new();
        let f = Refusing {
            steps: Cell::new(0),
        };
        let mut s = Startup {
            link: Some(&f),
            stopped: None,
        };
        assert_eq!(Err(Error::Refused), s.together([2, 0], How::Least, &mut problem));
        assert_eq!("rank 1 of the group refused: rank 1 has no memory", problem);
        // a rank already stopped sends nothing more: its refusal and a step's own failure take no step
        s.failed("OutOfMemory");
        assert_eq!(
            Error::Refused,
            s.refuse_all(&mut problem, "--parallel 4 does not fit")
        );
        assert_eq!("--parallel 4 does not fit", problem);
        assert_eq!(1, f.steps.get());
        let g = Refusing {
            steps: Cell::new(0),
        };
        let mut t = Startup {
            link: Some(&g),
            stopped: None,
        };
        t.failed("PeerRefused");
        t.failed("LinkFailed");
        assert_eq!(0, g.steps.get());
        t.failed("OutOfDeviceMemory");
        assert_eq!(1, g.steps.get());
        let lone = Startup::default();
        assert_eq!(Error::Refused, lone.stopped_by(&mut problem));
        assert_eq!("the ranks' link failed during startup", problem);
    }
}

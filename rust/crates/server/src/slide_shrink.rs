//! Shrinking reuses the complete lesson gate and prior-fact recheck; only
//! a passing candidate is kept.
//!
//! Port of `zig/src/server/slide_shrink.zig` (63 lines). The generic
//! driver and its interrupted-verdict test are pure; `run` rides the
//! slide route's lesson rounds.

/// Stage, judge and resolve every candidate. Any interrupted judgment
/// restores before its error escapes (upstream `slide_shrink.zig:13
/// drive`).
pub fn drive<C: ShrinkContext>(ctx: &mut C) -> Result<(), C::Error> {
    while ctx.next()? {
        let mut resolved = false;
        let outcome = (|| -> Result<(), C::Error> {
            if ctx.passes()? {
                ctx.keep()?;
            } else {
                ctx.restore()?;
            }
            Ok(())
        })();
        if outcome.is_ok() {
            resolved = true;
        }
        if !resolved {
            let _ = ctx.restore();
        }
        outcome?;
    }
    Ok(())
}

/// The full shrink session over the lesson's plan and the learner
/// (upstream `slide_shrink.zig:22 run`). macOS-gated with the live slide
/// surface.
#[cfg(target_os = "macos")]
pub fn run(
    state: &crate::state::AppState,
    plan: &crate::slide_lesson::Plan,
    out: &crate::slide::Out,
    id: u32,
) -> Result<(), crate::errors::Refused> {
    use crate::slide::{self, Outcome};
    use crate::slide_lesson::OwnedRequest;
    use tensorfold_engine::learn::Shrink;
    struct Context<'a> {
        state: &'a crate::state::AppState,
        plan: &'a crate::slide_lesson::Plan,
        out: &'a crate::slide::Out,
        id: u32,
        before: Vec<crate::slide_graph::Earlier>,
    }
    impl<'a> ShrinkContext for Context<'a> {
        type Error = crate::errors::Refused;
        fn next(&mut self) -> Result<bool, Self::Error> {
            self.before = self.state.slide.earlier(self.id);
            Ok(match slide::run_reported(
                self.state,
                &OwnedRequest {
                    shrink: Shrink::Next,
                    ..OwnedRequest::default()
                },
                0,
                None,
            ) {
                Outcome::Learned { candidate, .. } => candidate,
                Outcome::None => false,
                _ => {
                    return Err(crate::errors::Refused::other("ShrinkFailed"));
                }
            })
        }
        fn passes(&mut self) -> Result<bool, Self::Error> {
            let v = crate::slide_verify::verify(self.state, self.plan, true)?;
            if v.damage.is_some()
                || v.took.is_some()
                || !v.recalled.iter().all(|r| *r)
            {
                return Ok(false);
            }
            let results = crate::slide_recheck::check(
                self.state,
                self.id,
                crate::slide_recheck::Which::All,
                &self.before,
            )?;
            Ok(crate::slide_recheck::forgotten(&results).is_empty())
        }
        fn keep(&mut self) -> Result<(), Self::Error> {
            match slide::run_reported(
                self.state,
                &OwnedRequest {
                    shrink: Shrink::Keep,
                    ..OwnedRequest::default()
                },
                self.id,
                Some(self.out),
            ) {
                Outcome::Learned { .. } => {
                    self.out.event(
                        "shrink",
                        serde_json::json!({
                            "id": self.id,
                            "message": "one neuron removed; every lesson and earlier-fact check still passes",
                        }),
                    );
                    Ok(())
                }
                _ => Err(crate::errors::Refused::other("ShrinkFailed")),
            }
        }
        fn restore(&mut self) -> Result<(), Self::Error> {
            match slide::run_reported(
                self.state,
                &OwnedRequest {
                    shrink: Shrink::Restore,
                    ..OwnedRequest::default()
                },
                0,
                Some(self.out),
            ) {
                Outcome::Learned { .. } => {
                    self.state.slide.restore_checks(&self.before);
                    Ok(())
                }
                _ => Err(crate::errors::Refused::other("ShrinkFailed")),
            }
        }
    }
    let mut ctx = Context {
        state,
        plan,
        out,
        id,
        before: Vec::new(),
    };
    drive(&mut ctx)
}

/// One shrink session over the learner (upstream's anonymous `ctx`).
pub trait ShrinkContext {
    type Error;
    fn next(&mut self) -> Result<bool, Self::Error>;
    fn passes(&mut self) -> Result<bool, Self::Error>;
    fn keep(&mut self) -> Result<(), Self::Error>;
    fn restore(&mut self) -> Result<(), Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_shrink_test.zig` "an interrupted shrink verdict
    /// restores its candidate".
    #[test]
    fn an_interrupted_shrink_verdict_restores_its_candidate() {
        struct Failing {
            pending: bool,
        }
        impl ShrinkContext for Failing {
            type Error = &'static str;
            fn next(&mut self) -> Result<bool, Self::Error> {
                self.pending = true;
                Ok(true)
            }
            fn passes(&mut self) -> Result<bool, Self::Error> {
                Err("Interrupted")
            }
            fn keep(&mut self) -> Result<(), Self::Error> {
                Err("MustNotKeep")
            }
            fn restore(&mut self) -> Result<(), Self::Error> {
                self.pending = false;
                Ok(())
            }
        }
        let mut c = Failing { pending: false };
        assert_eq!(drive(&mut c), Err("Interrupted"));
        assert!(!c.pending);
    }

    /// Port-added: a passing candidate is kept and a failing one restored
    /// in order until `next` ends.
    #[test]
    fn candidates_keep_or_restore_and_stop_when_next_is_false() {
        #[derive(Default)]
        struct Seq {
            i: usize,
            events: Vec<&'static str>,
        }
        impl ShrinkContext for Seq {
            type Error = ();
            fn next(&mut self) -> Result<bool, Self::Error> {
                self.i += 1;
                Ok(self.i <= 3)
            }
            fn passes(&mut self) -> Result<bool, Self::Error> {
                self.events.push(if self.i == 1 { "pass1" } else { "pass" });
                Ok(self.i == 1)
            }
            fn keep(&mut self) -> Result<(), Self::Error> {
                self.events.push("keep");
                Ok(())
            }
            fn restore(&mut self) -> Result<(), Self::Error> {
                self.events.push("restore");
                Ok(())
            }
        }
        let mut c = Seq::default();
        drive(&mut c).unwrap();
        assert_eq!(
            c.events,
            vec!["pass1", "keep", "pass", "restore", "pass", "restore"]
        );
    }
}

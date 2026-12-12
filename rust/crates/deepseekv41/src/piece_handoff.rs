//! Prompt-piece completion shared by the target and its host ordering control.
//!
//! Port of `zig/src/families/deepseek_v41/piece_handoff.zig` (5 lines).

/// The end of a prompt piece: the target and its host ordering control both
/// complete through it.
///
/// Upstream takes `end` as `anytype` and calls these two methods on it; the
/// trait is the port's spelling of that duck type.
pub trait End {
    /// The error a handoff or a snapshot reports.
    type Error;

    /// Hands the piece off to the target.
    ///
    /// # Errors
    /// Whatever the target's own handoff fails with.
    fn handoff(&mut self) -> Result<(), Self::Error>;

    /// Saves the piece's snapshot.
    ///
    /// # Errors
    /// Whatever the session's snapshot fails with.
    fn snapshot(&mut self) -> Result<(), Self::Error>;
}

/// Completes a prompt piece: hands off when `full`, snapshots when `save`.
///
/// Upstream: `piece_handoff.zig:2  pub fn finish`.
///
/// # Errors
/// The first of the handoff's or the snapshot's errors; a failed handoff
/// stops the snapshot from running.
pub fn finish<E: End>(end: &mut E, full: bool, save: bool) -> Result<(), E::Error> {
    if full {
        end.handoff()?;
    }
    if save {
        end.snapshot()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Recorder {
        calls: Vec<&'static str>,
        fail_handoff: bool,
    }

    impl End for Recorder {
        type Error = &'static str;

        fn handoff(&mut self) -> Result<(), Self::Error> {
            self.calls.push("handoff");
            if self.fail_handoff {
                Err("handoff")
            } else {
                Ok(())
            }
        }

        fn snapshot(&mut self) -> Result<(), Self::Error> {
            self.calls.push("snapshot");
            Ok(())
        }
    }

    /// Mirrors review_handoff_test.zig:41: a full-mode piece hands off before
    /// taking its snapshot. Also pins the flags and the error's short-circuit.
    #[test]
    fn completion_honours_both_flags_and_hands_off_before_snapshotting() {
        let mut end = Recorder::default();
        finish(&mut end, false, false).expect("nothing to do");
        assert!(end.calls.is_empty(), "{:?}", end.calls);

        finish(&mut end, true, false).expect("handoff");
        assert_eq!(end.calls, ["handoff"]);

        end.calls.clear();
        finish(&mut end, false, true).expect("snapshot");
        assert_eq!(end.calls, ["snapshot"]);

        end.calls.clear();
        finish(&mut end, true, true).expect("both");
        assert_eq!(end.calls, ["handoff", "snapshot"]);

        end.calls.clear();
        end.fail_handoff = true;
        assert_eq!(finish(&mut end, true, true), Err("handoff"));
        assert_eq!(end.calls, ["handoff"]);
    }
}

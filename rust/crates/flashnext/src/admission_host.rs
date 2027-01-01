//! Host admission wording and pre-load option refusals added after the first
//! `load_admission.zig` port.
//!
//! Port of the host-only constants and `openRefusal` of
//! `zig/src/families/flashnext/load_admission.zig` (109 lines):
//! `stored_problem` `:12`, `speed_up_problem` `:13`, `scale_problem` `:14`,
//! `shape_problem` `:15`, `runtime_shape_problem` `:16`, `openRefusal` `:94`.
//! The older `load_admission::PROBLEM`/`problem_for` port keeps its original
//! wording; wiring these constants into the native open and the runtime
//! `problemFor` table remains a gap (the port's `Error` enums do not carry
//! every upstream name).

use crate::load_admission::Admitted;
use crate::shape::Id;

/// Upstream: `load_admission.zig:12  pub const stored_problem`.
pub const STORED_PROBLEM: &str = "the checkpoint's stored weights contradict the widths its config declares, or a layout one kernel reads at one width differs; the log names the first one";
/// Upstream: `load_admission.zig:13  pub const speed_up_problem`.
pub const SPEED_UP_PROBLEM: &str = "speed-up mode (two Macs) splits the 6-bit group-32 kernels only; serve this checkpoint on one Mac";
/// Upstream: `load_admission.zig:14  pub const scale_problem`.
pub const SCALE_PROBLEM: &str =
    "an n-gram table scale must be one finite, nonzero value; the log names it";
/// Upstream: `load_admission.zig:15  pub const shape_problem`.
pub const SHAPE_PROBLEM: &str = "Flash Next Metal supports the 125B and Qwen4-35B-A3B checkpoint shapes only; the log names the first mismatched field";
/// Upstream: `load_admission.zig:16  pub const runtime_shape_problem`.
pub const RUNTIME_SHAPE_PROBLEM: &str =
    "Qwen4-35B-A3B geometry is recognized and budgeted, but Metal execution is not enabled yet";
/// Upstream: `load_admission.zig:101` no-MTP refusal words.
pub const NO_MTP_PROBLEM: &str = "this Flash Next checkpoint has no MTP draft head; serve without --mtp-drafts or --mtp-confidence";
/// Upstream: `load_admission.zig:96` 35B vision refusal words.
pub const QWEN4_35B_VISION_PROBLEM: &str =
    "--vision is not supported for Qwen4-35B-A3B on Metal yet; serve plain text without --vision";
/// Upstream: `load_admission.zig:97` 35B paired refusal words.
pub const QWEN4_35B_PAIRED_PROBLEM: &str =
    "--speed-up (two Macs) is not supported for Qwen4-35B-A3B on Metal; serve on one Mac";
/// Upstream: `load_admission.zig:98` 35B learning refusal words.
pub const QWEN4_35B_LEARN_PROBLEM: &str = "--learn is not supported for Qwen4-35B-A3B on Metal yet; serve without --learn or --learn-conversations";

/// Pre-load option refusals for an admitted checkpoint shape before opening
/// any weight shard or device (`load_admission.zig:94  pub fn openRefusal`).
///
/// Labelled adaptation: the Zig `Admitted` is the existing
/// [`crate::load_admission::Admitted`] record; the shape id comparison is
/// `shape::Id::Qwen4_35b`.
#[must_use]
pub fn open_refusal(
    admitted: &Admitted,
    has_vision: bool,
    paired: bool,
    has_learn: bool,
    mtp_drafts: Option<u32>,
    mtp_confidence: Option<f64>,
) -> Option<&'static str> {
    if admitted.shape.id == Id::Qwen4_35b {
        if has_vision {
            return Some(QWEN4_35B_VISION_PROBLEM);
        }
        if paired {
            return Some(QWEN4_35B_PAIRED_PROBLEM);
        }
        if has_learn {
            return Some(QWEN4_35B_LEARN_PROBLEM);
        }
    }
    if !admitted.has_mtp && (mtp_drafts.unwrap_or(0) > 0 || mtp_confidence.is_some()) {
        return Some(NO_MTP_PROBLEM);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_admission::Admitted;
    use crate::shape;

    fn admitted(id: Id, has_mtp: bool) -> Admitted {
        Admitted {
            shape: shape::of(id),
            has_mtp,
            bare_text: false,
            widths: Default::default(),
        }
    }

    /// Mirrors `load_admission_test.zig:324` (host half): openRefusal rejects
    /// unsupported 35B modes and missing MTP options before load.
    #[test]
    fn open_refusal_rejects_unsupported_35b_modes_and_missing_mtp_options_before_load() {
        let s35 = admitted(Id::Qwen4_35b, false);
        assert_eq!(None, open_refusal(&s35, false, false, false, None, None));
        assert_eq!(None, open_refusal(&s35, false, false, false, Some(0), None));
        assert_eq!(
            Some(QWEN4_35B_VISION_PROBLEM),
            open_refusal(&s35, true, false, false, None, None)
        );
        assert_eq!(
            Some(QWEN4_35B_PAIRED_PROBLEM),
            open_refusal(&s35, false, true, false, None, None)
        );
        assert_eq!(
            Some(QWEN4_35B_LEARN_PROBLEM),
            open_refusal(&s35, false, false, true, None, None)
        );
        assert_eq!(
            Some(NO_MTP_PROBLEM),
            open_refusal(&s35, false, false, false, Some(2), None)
        );
        assert_eq!(
            Some(NO_MTP_PROBLEM),
            open_refusal(&s35, false, false, false, None, Some(0.5))
        );
        let s125 = admitted(Id::Flashnext125b, true);
        assert_eq!(
            None,
            open_refusal(&s125, true, true, true, Some(2), Some(0.5))
        );
    }

    /// Port-added: the wording constants are the exact upstream sentences, and
    /// a no-MTP 125B still refuses draft flags.
    #[test]
    fn port_added_problem_constants_match_upstream_and_a_no_mtp_125b_refuses_drafts() {
        assert!(STORED_PROBLEM.contains("stored weights contradict the widths"));
        assert!(SPEED_UP_PROBLEM.contains("6-bit group-32 kernels only"));
        assert!(SCALE_PROBLEM.contains("one finite, nonzero value"));
        assert!(SHAPE_PROBLEM.contains("125B and Qwen4-35B-A3B checkpoint shapes only"));
        assert!(RUNTIME_SHAPE_PROBLEM.contains("execution is not enabled yet"));
        assert_eq!(
            Some(NO_MTP_PROBLEM),
            open_refusal(
                &admitted(Id::Flashnext125b, false),
                false,
                false,
                false,
                Some(1),
                None
            )
        );
        assert_eq!(
            None,
            open_refusal(
                &admitted(Id::Flashnext125b, false),
                true,
                true,
                true,
                None,
                None
            )
        );
    }
}

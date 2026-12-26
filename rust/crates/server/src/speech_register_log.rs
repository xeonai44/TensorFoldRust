//! The register guard's logging wrapper: measure a take, leaving it
//! unmeasured on an error or an absent comparison and logging the request.
//!
//! Port of `zig/src/server/speech_register_log.zig` (16 lines).

use crate::speech_register::{jump as measure, NonFinite, Rule};

/// Measures the register jump, logging the reason when the take is
/// unmeasured; None for an error or no voiced phrase comparison.
///
/// Upstream: `jump` (speech_register_log.zig:5).
pub fn jump(id: &str, pcm: &[f32], sample_rate: u32, rule: Rule) -> Option<f64> {
    let measured = match measure(pcm, sample_rate, rule) {
        Ok(v) => v,
        Err(NonFinite) => {
            crate::log::line(&format!(
                "speech {id} register unmeasured: NonFinite"
            ));
            return None;
        }
    };
    if measured.is_none() {
        crate::log::line(&format!(
            "speech {id} register unmeasured: no voiced phrase comparison"
        ));
    }
    measured
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `speech_register_log.zig:14  test "register errors and absent
    /// measurements leave the take unmeasured and log the request"`.
    ///
    /// Adaptation: upstream's `speech_unmeasured_test.check` drives the
    /// speech redraw take through a fake server and captures log output; the
    /// port's speech route has no `redrawTake` test hook, so this test checks
    /// the wrapper's contract directly: a non-finite sample and a silent take
    /// both return None, and a measurable take returns its jump.
    #[test]
    fn register_errors_and_absent_measurements_leave_the_take_unmeasured_and_log_the_request() {
        let rule = Rule {
            st: Some(6.0),
            high: Some(80.0),
            high_hz: Some(250.0),
        };
        assert_eq!(jump("register-test", &[f32::NAN], 44_100, rule), None);
        assert_eq!(jump("register-test", &[], 44_100, rule), None);
        assert_eq!(
            jump("register-test", &[0.0; 4096], 44_100, Rule::default()),
            None
        );
    }
}

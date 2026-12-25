//! Opt-in redraws of whole speech replies that the silence or register guard
//! tripped, or that stopped short.
//!
//! Port of `zig/src/server/speech_redraw.zig` (136 lines). The Zig error union
//! becomes [`Error`]; nanosecond timestamps are `i128` (the port's clock unit).

use crate::clock;
use crate::drama_allow;
use crate::speech_register;
use tensorfold_core::speech_guard;
use tensorfold_engine::event::Reason;

/// Upstream: `Policy` (speech_redraw.zig:7).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Policy {
    /// `--silence-redraws` as given; None when omitted, so an explicit 0 still
    /// names a speech-only flag.
    pub max: Option<u8>,
    /// Seconds from receipt that every redraw must fit; None leaves only the
    /// client's X-Deadline-S.
    pub budget_s: Option<f64>,
    /// None keeps the input; an empty list makes it plain; nonempty lists use
    /// the delivery allowlist.
    pub controls: Option<drama_allow::Policy>,
    /// A stop with less audio than this share of the input's expected length
    /// is redrawn; needs `short_chars_per_s`.
    pub short_ratio: Option<f64>,
    /// Input characters per second of audio in complete replies of the served
    /// voice; the expected length's rate.
    pub short_chars_per_s: Option<f64>,
    /// The register guard's thresholds: off unless all are set.
    pub register: speech_register::Rule,
}

/// Why the redraw policy refused.
///
/// Upstream: the error tags `validate` returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadRedrawBudget,
    BadShortReplyRatio,
    BadShortReplyRate,
    MissingShortReplyRate,
    MissingShortReplyRatio,
    MissingRedrawCount,
    MissingSilenceGuard,
    Register(speech_register::RuleError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadRedrawBudget => "BadRedrawBudget",
            Error::BadShortReplyRatio => "BadShortReplyRatio",
            Error::BadShortReplyRate => "BadShortReplyRate",
            Error::MissingShortReplyRate => "MissingShortReplyRate",
            Error::MissingShortReplyRatio => "MissingShortReplyRatio",
            Error::MissingRedrawCount => "MissingRedrawCount",
            Error::MissingSilenceGuard => "MissingSilenceGuard",
            Error::Register(e) => match e {
                speech_register::RuleError::MissingThreshold => "MissingRegisterThreshold",
                speech_register::RuleError::BadThreshold => "BadRegisterThreshold",
            },
        })
    }
}

impl std::error::Error for Error {}

impl From<speech_register::RuleError> for Error {
    fn from(e: speech_register::RuleError) -> Error {
        Error::Register(e)
    }
}

impl Policy {
    /// Upstream: `count` (speech_redraw.zig:28).
    pub fn count(&self) -> u8 {
        self.max.unwrap_or(0)
    }

    /// Upstream: `validate` (speech_redraw.zig:32).
    pub fn validate(&self, silence: &speech_guard::Config) -> Result<(), Error> {
        if let Some(s) = self.budget_s {
            if !s.is_finite() || s <= 0.0 {
                return Err(Error::BadRedrawBudget);
            }
        }
        if let Some(r) = self.short_ratio {
            if !(r > 0.0 && r < 1.0) {
                return Err(Error::BadShortReplyRatio);
            }
        }
        if let Some(c) = self.short_chars_per_s {
            if !c.is_finite() || c <= 0.0 {
                return Err(Error::BadShortReplyRate);
            }
        }
        if self.short_ratio.is_some() && self.short_chars_per_s.is_none() {
            return Err(Error::MissingShortReplyRate);
        }
        if self.short_chars_per_s.is_some() && self.short_ratio.is_none() {
            return Err(Error::MissingShortReplyRatio);
        }
        self.register.validate()?;
        if self.count() == 0
            && (self.controls.is_some()
                || self.short_ratio.is_some()
                || (self.budget_s.is_some() && !self.register.on()))
        {
            return Err(Error::MissingRedrawCount);
        }
        if self.count() > 0 && !silence.enabled() {
            return Err(Error::MissingSilenceGuard);
        }
        Ok(())
    }

    /// Upstream: `refusal` (speech_redraw.zig:44).
    pub fn refusal(&self, model_type: &str) -> Option<&'static str> {
        if (self.max.is_some() || self.register.on()) && model_type != "fish_omni" {
            return Some(
                "--silence-redraws, the register flags and their options are for Drama speech: serve without them",
            );
        }
        None
    }

    /// Whether a take of `input` that ended `reason` with `samples` at `rate`
    /// is redrawn: silenced, or a short stop.
    ///
    /// Upstream: `trips` (speech_redraw.zig:52).
    pub fn trips(&self, reason: Reason, samples: usize, rate: u32, input: &str) -> bool {
        if reason == Reason::Silence {
            return true;
        }
        let Some(ratio) = self.short_ratio else {
            return false;
        };
        // bytes bound code points from above, so a short input is never counted
        if reason != Reason::Stop || input.len() < SHORT_MIN_CHARS {
            return false;
        }
        // Rust str is valid UTF-8
        let chars = input.chars().count();
        if chars < SHORT_MIN_CHARS {
            return false;
        }
        let seconds = samples as f64 / f64::from(rate);
        seconds < ratio * chars as f64 / self.short_chars_per_s.expect("validated")
    }
}

/// Inputs of fewer characters are never judged short: a fixed lead-in and
/// tail dominate their duration.
///
/// Upstream: `short_min_chars` (speech_redraw.zig:65).
pub const SHORT_MIN_CHARS: usize = 200;

/// A malformed X-Deadline-S.
///
/// Upstream: `error{BadDeadline}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadDeadline;

impl std::fmt::Display for BadDeadline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadDeadline")
    }
}

impl std::error::Error for BadDeadline {}

/// The lower of the server budget and a request's X-Deadline-S, a positive
/// finite number of seconds.
///
/// Upstream: `budget` (speech_redraw.zig:69).
pub fn budget(server_s: Option<f64>, header: Option<&str>) -> Result<Option<f64>, BadDeadline> {
    let Some(header) = header else {
        return Ok(server_s);
    };
    let text = header.trim_matches(|c| c == ' ' || c == '\t');
    let s: f64 = text.parse().map_err(|_| BadDeadline)?;
    if !s.is_finite() || s <= 0.0 {
        return Err(BadDeadline);
    }
    Ok(Some(server_s.map_or(s, |server| s.min(server))))
}

/// Whether t + d fits `budget_s`: t runs from `received` to `now`, d is the
/// last take's run from `started` to `now`.
///
/// Upstream: `fits` (speech_redraw.zig:78).
pub fn fits(budget_s: Option<f64>, received: i128, started: i128, now: i128) -> bool {
    let Some(limit) = budget_s else {
        return true;
    };
    clock::seconds(now - received) + clock::seconds(now - started) <= limit
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `speech_redraw.zig:84  test "redraw policy is off by
    /// default; redraws need the guard, a budget redraws or the register
    /// guard"`.
    #[test]
    fn redraw_policy_is_off_by_default_redraws_need_the_guard_or_register_guard() {
        let guard = speech_guard::Config {
            floor_dbfs: Some(-60.0),
            seconds: Some(1.0),
            ..speech_guard::Config::default()
        };
        let register = speech_register::Rule {
            st: Some(6.0),
            high: Some(50.0),
            high_hz: Some(300.0),
        };
        assert_eq!(Policy::default().validate(&speech_guard::Config::default()), Ok(()));
        assert_eq!(
            Policy {
                max: Some(2),
                budget_s: Some(30.0),
                controls: Some(drama_allow::Policy::default()),
                short_ratio: Some(0.25),
                short_chars_per_s: Some(10.0),
                register: speech_register::Rule::default(),
            }
            .validate(&guard),
            Ok(())
        );
        assert_eq!(
            Policy {
                budget_s: Some(30.0),
                register,
                ..Policy::default()
            }
            .validate(&speech_guard::Config::default()),
            Ok(())
        );
        assert_eq!(
            Policy {
                max: Some(1),
                ..Policy::default()
            }
            .validate(&speech_guard::Config::default()),
            Err(Error::MissingSilenceGuard)
        );
        assert_eq!(
            Policy {
                budget_s: Some(30.0),
                ..Policy::default()
            }
            .validate(&guard),
            Err(Error::MissingRedrawCount)
        );
        assert_eq!(
            Policy {
                controls: Some(drama_allow::Policy::default()),
                ..Policy::default()
            }
            .validate(&guard),
            Err(Error::MissingRedrawCount)
        );
        assert_eq!(
            Policy {
                controls: Some(drama_allow::Policy::default()),
                register,
                ..Policy::default()
            }
            .validate(&guard),
            Err(Error::MissingRedrawCount)
        );
        assert_eq!(
            Policy {
                short_ratio: Some(0.25),
                short_chars_per_s: Some(10.0),
                ..Policy::default()
            }
            .validate(&guard),
            Err(Error::MissingRedrawCount)
        );
        assert_eq!(
            Policy {
                max: Some(1),
                short_ratio: Some(0.25),
                ..Policy::default()
            }
            .validate(&guard),
            Err(Error::MissingShortReplyRate)
        );
        assert_eq!(
            Policy {
                max: Some(1),
                short_chars_per_s: Some(10.0),
                ..Policy::default()
            }
            .validate(&guard),
            Err(Error::MissingShortReplyRatio)
        );
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                Policy {
                    max: Some(1),
                    budget_s: Some(bad),
                    ..Policy::default()
                }
                .validate(&guard),
                Err(Error::BadRedrawBudget)
            );
            assert_eq!(
                Policy {
                    max: Some(1),
                    short_ratio: Some(bad),
                    short_chars_per_s: Some(10.0),
                    ..Policy::default()
                }
                .validate(&guard),
                Err(Error::BadShortReplyRatio)
            );
            assert_eq!(
                Policy {
                    max: Some(1),
                    short_ratio: Some(0.25),
                    short_chars_per_s: Some(bad),
                    ..Policy::default()
                }
                .validate(&guard),
                Err(Error::BadShortReplyRate)
            );
        }
        assert_eq!(
            Policy {
                max: Some(1),
                short_ratio: Some(1.0),
                short_chars_per_s: Some(10.0),
                ..Policy::default()
            }
            .validate(&guard),
            Err(Error::BadShortReplyRatio)
        );
    }

    /// Upstream: `speech_redraw.zig:100  test "a stop of enough characters
    /// trips only under the ratio of its expected length; silence always trips"`.
    #[test]
    fn a_stop_trips_only_under_the_ratio_of_its_expected_length_silence_always_trips() {
        let p = Policy {
            max: Some(1),
            short_ratio: Some(0.25),
            short_chars_per_s: Some(10.0),
            ..Policy::default()
        };
        let letters = [b'a'; 200];
        let input = std::str::from_utf8(&letters).unwrap();
        assert!(p.trips(Reason::Stop, 4_999, 1000, input));
        assert!(!p.trips(Reason::Stop, 5_000, 1000, input));
        assert!(!p.trips(Reason::Length, 1, 1000, input));
        assert!(p.trips(Reason::Silence, 60_000, 1000, input));
        assert!(!p.trips(Reason::Stop, 1, 1000, &input[1..]));
        let accents = "é".repeat(200);
        assert!(!p.trips(Reason::Stop, 1, 1000, &accents["é".len()..]));
        assert!(p.trips(Reason::Stop, 1, 1000, &accents));
        let off = Policy {
            max: Some(1),
            ..Policy::default()
        };
        assert!(!off.trips(Reason::Stop, 1, 1000, input));
        assert!(off.trips(Reason::Silence, 1, 1000, input));
    }

    /// Upstream: `speech_redraw.zig:113  test "an explicit redraw count, even
    /// 0, or the register guard is refused on text and accepted on Drama speech"`.
    #[test]
    fn explicit_redraw_count_or_register_guard_is_refused_on_text() {
        let register = speech_register::Rule {
            st: Some(6.0),
            high: Some(50.0),
            high_hz: Some(300.0),
        };
        for p in [
            Policy {
                max: Some(0),
                ..Policy::default()
            },
            Policy {
                max: Some(2),
                ..Policy::default()
            },
            Policy {
                register,
                ..Policy::default()
            },
        ] {
            assert!(p.refusal("nemotron_h").is_some());
            assert!(p.refusal("fish_omni").is_none());
        }
        assert!(Policy::default().refusal("nemotron_h").is_none());
    }

    /// Upstream: `speech_redraw.zig:120  test "the budget is the lower of the
    /// server's and a well-formed X-Deadline-S"`.
    #[test]
    fn the_budget_is_the_lower_of_the_servers_and_a_well_formed_deadline() {
        assert_eq!(budget(None, None), Ok(None));
        assert_eq!(budget(Some(120.0), None), Ok(Some(120.0)));
        assert_eq!(budget(None, Some(" 2.5 ")), Ok(Some(2.5)));
        assert_eq!(budget(Some(120.0), Some("30")), Ok(Some(30.0)));
        assert_eq!(budget(Some(120.0), Some("600")), Ok(Some(120.0)));
        for bad in ["", "0", "-3", "nan", "inf", "soon"] {
            assert_eq!(budget(Some(120.0), Some(bad)), Err(BadDeadline), "{bad}");
        }
    }

    /// Upstream: `speech_redraw.zig:129  test "a redraw fits when elapsed time
    /// plus the last take's duration is within the budget"`.
    #[test]
    fn a_redraw_fits_when_elapsed_plus_the_last_take_is_within_budget() {
        let s: i128 = 1_000_000_000;
        assert!(fits(None, 0, 0, 1000 * s));
        assert!(fits(Some(34.0), 0, 16 * s, 25 * s));
        assert!(!fits(Some(34.0), 0, 9 * s, 25 * s));
        assert!(fits(Some(34.0), 0, 0, 17 * s));
        assert!(!fits(Some(34.0), 0, 0, 17 * s + 1));
    }
}

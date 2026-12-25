//! Opt-in redraws of whole speech replies that the silence or register guard
//! tripped, or that stopped short.
//!
//! Port of `zig/src/server/speech_redraw.zig` (136 lines). The control
//! allowlist's `drama_allow.Policy` is only its list text here until that
//! module is ported; `Option<String>` keeps the same owned shape.

use crate::speech_register::Rule;
use tensorfold_core::speech_guard::Config;
use tensorfold_engine::Reason;

/// Inputs of fewer characters are never judged short: a fixed lead-in and
/// tail dominate their duration.
///
/// Upstream: `speech_redraw.zig:56  pub const short_min_chars`.
pub const SHORT_MIN_CHARS: usize = 200;

/// The redraw validation refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RedrawError {
    BadRedrawBudget,
    BadShortReplyRatio,
    BadShortReplyRate,
    MissingShortReplyRate,
    MissingShortReplyRatio,
    MissingThreshold,
    BadThreshold,
    MissingRedrawCount,
    MissingSilenceGuard,
    BadDeadline,
}

impl std::fmt::Display for RedrawError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RedrawError::BadRedrawBudget => "BadRedrawBudget",
            RedrawError::BadShortReplyRatio => "BadShortReplyRatio",
            RedrawError::BadShortReplyRate => "BadShortReplyRate",
            RedrawError::MissingShortReplyRate => "MissingShortReplyRate",
            RedrawError::MissingShortReplyRatio => "MissingShortReplyRatio",
            RedrawError::MissingThreshold => "MissingThreshold",
            RedrawError::BadThreshold => "BadThreshold",
            RedrawError::MissingRedrawCount => "MissingRedrawCount",
            RedrawError::MissingSilenceGuard => "MissingSilenceGuard",
            RedrawError::BadDeadline => "BadDeadline",
        })
    }
}

impl std::error::Error for RedrawError {}

impl From<crate::speech_register::RuleError> for RedrawError {
    fn from(e: crate::speech_register::RuleError) -> RedrawError {
        match e {
            crate::speech_register::RuleError::MissingThreshold => {
                RedrawError::MissingThreshold
            }
            crate::speech_register::RuleError::BadThreshold => RedrawError::BadThreshold,
        }
    }
}

/// The redraw policy flags.
///
/// Upstream: `speech_redraw.zig:7  pub const Policy`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Policy {
    /// --silence-redraws as given; `None` when omitted, so an explicit 0
    /// still names a speech-only flag.
    pub max: Option<u8>,
    /// Seconds from receipt that every redraw must fit; `None` leaves only
    /// the client's X-Deadline-S.
    pub budget_s: Option<f64>,
    /// `None` keeps the input; an empty list makes it plain; nonempty lists
    /// use the delivery allowlist.
    pub controls: Option<String>,
    /// A stop with less audio than this share of the input's expected
    /// length is redrawn; needs `short_chars_per_s`.
    pub short_ratio: Option<f64>,
    /// Input characters per second of audio in complete replies of the
    /// served voice; the expected length's rate.
    pub short_chars_per_s: Option<f64>,
    /// The register guard's thresholds: off unless all are set.
    pub register: Rule,
}

impl Policy {
    /// Upstream: `speech_redraw.zig:21  pub fn count`.
    pub fn count(&self) -> u8 {
        self.max.unwrap_or(0)
    }

    /// Upstream: `speech_redraw.zig:25  pub fn validate`.
    pub fn validate(&self, silence: &Config) -> Result<(), RedrawError> {
        if let Some(s) = self.budget_s {
            if !s.is_finite() || s <= 0.0 {
                return Err(RedrawError::BadRedrawBudget);
            }
        }
        if let Some(r) = self.short_ratio {
            if !(r > 0.0 && r < 1.0) {
                return Err(RedrawError::BadShortReplyRatio);
            }
        }
        if let Some(c) = self.short_chars_per_s {
            if !c.is_finite() || c <= 0.0 {
                return Err(RedrawError::BadShortReplyRate);
            }
        }
        if self.short_ratio.is_some() && self.short_chars_per_s.is_none() {
            return Err(RedrawError::MissingShortReplyRate);
        }
        if self.short_chars_per_s.is_some() && self.short_ratio.is_none() {
            return Err(RedrawError::MissingShortReplyRatio);
        }
        self.register.validate()?;
        if self.count() == 0
            && (self.controls.is_some()
                || self.short_ratio.is_some()
                || (self.budget_s.is_some() && !self.register.on()))
        {
            return Err(RedrawError::MissingRedrawCount);
        }
        if self.count() > 0 && !silence.enabled() {
            return Err(RedrawError::MissingSilenceGuard);
        }
        Ok(())
    }

    /// Upstream: `speech_redraw.zig:36  pub fn refusal`.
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
    /// Upstream: `speech_redraw.zig:43  pub fn trips`.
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
        let chars = input.chars().count();
        if chars < SHORT_MIN_CHARS {
            return false;
        }
        let seconds = samples as f64 / f64::from(rate);
        seconds < ratio * chars as f64 / self.short_chars_per_s.expect("validated ratio pair")
    }
}

/// The lower of the server budget and a request's X-Deadline-S, a positive
/// finite number of seconds.
///
/// Upstream: `speech_redraw.zig:59  pub fn budget`.
pub fn budget(
    server_s: Option<f64>,
    header: Option<&str>,
) -> Result<Option<f64>, RedrawError> {
    let Some(header) = header else {
        return Ok(server_s);
    };
    let text = header.trim_matches([' ', '\t']);
    let s = text.parse::<f64>().map_err(|_| RedrawError::BadDeadline)?;
    if !s.is_finite() || s <= 0.0 {
        return Err(RedrawError::BadDeadline);
    }
    Ok(Some(s.min(server_s.unwrap_or(s))))
}

/// Whether t + d fits `budget_s`: t runs from `received` to `now`, d is the
/// last take's run from `started` to `now`.
///
/// Upstream: `speech_redraw.zig:67  pub fn fits`.
pub fn fits(budget_s: Option<f64>, received: i128, started: i128, now: i128) -> bool {
    let Some(limit) = budget_s else {
        return true;
    };
    crate::clock::seconds(now - received) + crate::clock::seconds(now - started) <= limit
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `speech_redraw.zig:72`.
    #[test]
    fn redraw_policy_is_off_by_default_redraws_need_the_guard_a_budget_redraws_or_the_register_guard()
    {
        let guard = Config {
            floor_dbfs: Some(-60.0),
            seconds: Some(1.0),
            ..Config::default()
        };
        let register = Rule {
            st: Some(6.0),
            high: Some(50.0),
            high_hz: Some(300.0),
        };
        assert_eq!(Policy::default().validate(&Config::default()), Ok(()));
        assert_eq!(
            Policy {
                max: Some(2),
                budget_s: Some(30.0),
                controls: Some(String::new()),
                short_ratio: Some(0.25),
                short_chars_per_s: Some(10.0),
                register: Rule::default(),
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
            .validate(&Config::default()),
            Ok(())
        );
        assert_eq!(
            Policy {
                max: Some(1),
                ..Policy::default()
            }
            .validate(&Config::default()),
            Err(RedrawError::MissingSilenceGuard)
        );
        assert_eq!(
            Policy {
                budget_s: Some(30.0),
                ..Policy::default()
            }
            .validate(&guard),
            Err(RedrawError::MissingRedrawCount)
        );
        assert_eq!(
            Policy {
                controls: Some(String::new()),
                ..Policy::default()
            }
            .validate(&guard),
            Err(RedrawError::MissingRedrawCount)
        );
        assert_eq!(
            Policy {
                controls: Some(String::new()),
                register,
                ..Policy::default()
            }
            .validate(&guard),
            Err(RedrawError::MissingRedrawCount)
        );
        assert_eq!(
            Policy {
                short_ratio: Some(0.25),
                short_chars_per_s: Some(10.0),
                ..Policy::default()
            }
            .validate(&guard),
            Err(RedrawError::MissingRedrawCount)
        );
        assert_eq!(
            Policy {
                max: Some(1),
                short_ratio: Some(0.25),
                ..Policy::default()
            }
            .validate(&guard),
            Err(RedrawError::MissingShortReplyRate)
        );
        assert_eq!(
            Policy {
                max: Some(1),
                short_chars_per_s: Some(10.0),
                ..Policy::default()
            }
            .validate(&guard),
            Err(RedrawError::MissingShortReplyRatio)
        );
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                Policy {
                    max: Some(1),
                    budget_s: Some(bad),
                    ..Policy::default()
                }
                .validate(&guard),
                Err(RedrawError::BadRedrawBudget)
            );
            assert_eq!(
                Policy {
                    max: Some(1),
                    short_ratio: Some(bad),
                    short_chars_per_s: Some(10.0),
                    ..Policy::default()
                }
                .validate(&guard),
                Err(RedrawError::BadShortReplyRatio)
            );
            assert_eq!(
                Policy {
                    max: Some(1),
                    short_ratio: Some(0.25),
                    short_chars_per_s: Some(bad),
                    ..Policy::default()
                }
                .validate(&guard),
                Err(RedrawError::BadShortReplyRate)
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
            Err(RedrawError::BadShortReplyRatio)
        );
    }

    /// Mirrors `speech_redraw.zig:93`.
    #[test]
    fn a_stop_of_enough_characters_trips_only_under_the_ratio_of_its_expected_length_silence_always_trips()
    {
        let p = Policy {
            max: Some(1),
            short_ratio: Some(0.25),
            short_chars_per_s: Some(10.0),
            ..Policy::default()
        };
        let input = "a".repeat(200);
        assert!(p.trips(Reason::Stop, 4_999, 1000, &input));
        assert!(!p.trips(Reason::Stop, 5_000, 1000, &input));
        assert!(!p.trips(Reason::Length, 1, 1000, &input));
        assert!(p.trips(Reason::Silence, 60_000, 1000, &input));
        assert!(!p.trips(Reason::Stop, 1, 1000, &input[1..]));
        // characters are code points: 199 of two bytes each are too few, 200 are enough
        let accents = "é".repeat(200);
        assert!(!p.trips(Reason::Stop, 1, 1000, &accents[2..]));
        assert!(p.trips(Reason::Stop, 1, 1000, &accents));
        let off = Policy {
            max: Some(1),
            ..Policy::default()
        };
        assert!(!off.trips(Reason::Stop, 1, 1000, &input));
        assert!(off.trips(Reason::Silence, 1, 1000, &input));
    }

    /// Mirrors `speech_redraw.zig:111`.
    #[test]
    fn an_explicit_redraw_count_even_0_or_the_register_guard_is_refused_on_text_and_accepted_on_drama_speech()
    {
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
                register: Rule {
                    st: Some(6.0),
                    high: Some(50.0),
                    high_hz: Some(300.0),
                },
                ..Policy::default()
            },
        ] {
            assert!(p.refusal("nemotron_h").is_some());
            assert!(p.refusal("fish_omni").is_none());
        }
        assert!(Policy::default().refusal("nemotron_h").is_none());
    }

    /// Mirrors `speech_redraw.zig:122`.
    #[test]
    fn the_budget_is_the_lower_of_the_servers_and_a_well_formed_x_deadline_s() {
        assert_eq!(budget(None, None), Ok(None));
        assert_eq!(budget(Some(120.0), None), Ok(Some(120.0)));
        assert_eq!(budget(None, Some(" 2.5 ")), Ok(Some(2.5)));
        assert_eq!(budget(Some(120.0), Some("30")), Ok(Some(30.0)));
        assert_eq!(budget(Some(120.0), Some("600")), Ok(Some(120.0)));
        for bad in ["", "0", "-3", "nan", "inf", "soon"] {
            assert_eq!(budget(Some(120.0), Some(bad)), Err(RedrawError::BadDeadline));
        }
    }

    /// Mirrors `speech_redraw.zig:133`.
    #[test]
    fn a_redraw_fits_when_elapsed_time_plus_the_last_takes_duration_is_within_the_budget() {
        let s: i128 = 1_000_000_000;
        assert!(fits(None, 0, 0, 1000 * s));
        assert!(fits(Some(34.0), 0, 16 * s, 25 * s));
        assert!(!fits(Some(34.0), 0, 9 * s, 25 * s));
        assert!(fits(Some(34.0), 0, 0, 17 * s));
        assert!(!fits(Some(34.0), 0, 0, 17 * s + 1));
    }
}

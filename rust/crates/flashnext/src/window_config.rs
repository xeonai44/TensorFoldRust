//! One load owns its capacity and rotary policy; planning a later load
//! changes no live engine.
//!
//! Port of `zig/src/families/flashnext/window_config.zig` (89 lines).
//! The module's `trained` is the memory module's (the 125B shape's
//! 262,144, `prompt_memory.zig:4`), `minimum` the prompt's PMAX, and
//! `maximum` four times trained plus the 64-row slack.

use crate::prompt::PMAX as minimum;
use crate::shape::Shape;

/// The trained window of the default memory shape (upstream
/// window_config.zig:4 `flashnext_memory.trained` = prompt_memory's
/// 262,144, the 125B shape's own).
pub const TRAINED: usize = crate::shape::FLASHNEXT_125B.trained; // upstream's `trained`
pub const MAXIMUM: usize = 4 * TRAINED + 64; // upstream's `maximum`

/// The load's capacity and rotary policy (upstream window_config.zig:6
/// Settings).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub capacity: usize,
    pub factor: f64,
    pub startup_extra: u64,
    pub ssd_experts: Option<u64>,
    pub ple_on_ssd: bool,
    pub fsr_trace: Option<&'static str>,
}

impl Default for Settings {
    /// Upstream's field defaults: the trained capacity, no factor, no
    /// extras (a derived Default would open at capacity 0, which never
    /// validates).
    fn default() -> Settings {
        Settings {
            capacity: TRAINED,
            factor: 0.0,
            startup_extra: 0,
            ssd_experts: None,
            ple_on_ssd: false,
            fsr_trace: None,
        }
    }
}

impl Settings {
    /// No SSD or trace option: the plain load (upstream staggered).
    pub fn staggered(&self) -> bool {
        self.ssd_experts.is_none() && !self.ple_on_ssd && self.fsr_trace.is_none()
    }

    /// The plain load, or any load on the pair (upstream sibling).
    pub fn sibling(&self, paired: bool) -> bool {
        self.staggered() || paired
    }

    /// The load's own rules (upstream window_config.zig:20 validate): the
    /// SSD and trace options are one Mac's, the capacity's range and
    /// four-alignment, the rotary policy by capacity, and the pair's
    /// long-window refusal.
    pub fn validate(&self, paired: bool) -> Result<(), WindowError> {
        if paired && (self.ssd_experts.is_some() || self.ple_on_ssd || self.fsr_trace.is_some()) {
            return Err(WindowError::FsrNeedsSingleMetalDevice);
        }
        if self.capacity < minimum || self.capacity > MAXIMUM || self.capacity % 4 != 0 {
            return Err(WindowError::ContextTooLong);
        }
        if self.factor == 0.0 {
            if self.capacity > TRAINED + 64 {
                return Err(WindowError::BadRotaryPolicy);
            }
        } else if self.factor != 4.0 || self.capacity <= TRAINED {
            return Err(WindowError::BadRotaryPolicy);
        }
        if paired && self.factor > 0.0 {
            return Err(WindowError::LongWindowPairUnsupported);
        }
        Ok(())
    }
}

/// The load's refusals (upstream's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowError {
    FsrNeedsSingleMetalDevice,
    ContextTooLong,
    BadRotaryPolicy,
    LongWindowPairUnsupported,
}

impl std::fmt::Display for WindowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            WindowError::FsrNeedsSingleMetalDevice => "FsrNeedsSingleMetalDevice",
            WindowError::ContextTooLong => "ContextTooLong",
            WindowError::BadRotaryPolicy => "BadRotaryPolicy",
            WindowError::LongWindowPairUnsupported => "LongWindowPairUnsupported",
        })
    }
}

impl std::error::Error for WindowError {}

/// A planned load: the settings, or the refusal's words (upstream
/// window_config.zig:31 Choice).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Choice {
    pub settings: Settings,
    pub refusal: Option<&'static str>,
}

/// The fixed-window plan (upstream window_config.zig:32 plan): negative
/// inputs refuse, the default and native windows are the defaults, a pair
/// past the trained window refuses with its words, and the capacity
/// aligns to four from the requested window plus the margin.
pub fn plan(window: i64, native: i64, margin: i64, paired: bool) -> Result<Choice, WindowError> {
    if window < 0 || margin < 0 {
        return Err(WindowError::ContextTooLong);
    }
    if native <= 0 || window == 0 || window == native {
        return Ok(Choice::default());
    }
    if paired && window > native {
        return Ok(Choice {
            settings: Settings::default(),
            refusal: Some("--context past the trained window is served on one Mac; the --speed-up pair reads up to it"),
        });
    }
    let n = usize::try_from(window).map_err(|_| WindowError::ContextTooLong)?;
    let extra = usize::try_from(margin).map_err(|_| WindowError::ContextTooLong)?;
    let requested = n.checked_add(extra).ok_or(WindowError::ContextTooLong)?;
    if requested > MAXIMUM {
        return Err(WindowError::ContextTooLong);
    }
    let cap = requested.max(minimum).div_ceil(4) * 4;
    let settings = Settings {
        capacity: cap,
        factor: if window > native { 4.0 } else { 0.0 },
        ..Settings::default()
    };
    settings.validate(false)?;
    Ok(Choice {
        settings,
        refusal: None,
    })
}

/// The plan or the refusal's words (upstream window_config.zig:47
/// request).
pub fn request(
    window: i64,
    native: i64,
    margin: i64,
    paired: bool,
    why: &mut &'static str,
) -> Result<Settings, WindowError> {
    let choice = plan(window, native, margin, paired)?;
    if let Some(text) = choice.refusal {
        *why = text;
        return Err(WindowError::LongWindowPairUnsupported);
    }
    Ok(choice.settings)
}

/// Capacity and rotary policy of shape `s`: unscaled up to its trained
/// window, YaRN only where the shape allows it (upstream
/// window_config.zig:54 validateForShape).
pub fn validate_for_shape(s: Shape, settings: Settings, paired: bool) -> Result<(), WindowError> {
    if paired && (settings.ssd_experts.is_some() || settings.ple_on_ssd || settings.fsr_trace.is_some()) {
        return Err(WindowError::FsrNeedsSingleMetalDevice);
    }
    if settings.capacity < minimum || settings.capacity > s.max_context() || settings.capacity % 4 != 0 {
        return Err(WindowError::ContextTooLong);
    }
    if settings.factor == 0.0 {
        if settings.capacity > s.trained + 64 {
            return Err(WindowError::BadRotaryPolicy);
        }
    } else if !s.allows_yarn()
        || settings.factor != s.yarn_factor as f64
        || settings.capacity <= s.trained
    {
        return Err(WindowError::BadRotaryPolicy);
    }
    if paired && settings.factor > 0.0 {
        return Err(WindowError::LongWindowPairUnsupported);
    }
    Ok(())
}

/// The load settings for a `--context` window on shape `s`; a window of 0
/// opens the shape's default capacity (upstream window_config.zig:64
/// planForShape).
pub fn plan_for_shape(s: Shape, window: i64, margin: i64, paired: bool) -> Result<Choice, WindowError> {
    if window < 0 || margin < 0 {
        return Err(WindowError::ContextTooLong);
    }
    if window == 0 {
        return Ok(Choice {
            settings: Settings {
                capacity: s.default_capacity,
                ..Settings::default()
            },
            refusal: None,
        });
    }
    if window == s.trained as i64 && !s.allows_yarn() {
        let extra = usize::try_from(margin).map_err(|_| WindowError::ContextTooLong)?;
        let requested = s
            .trained
            .checked_add(extra)
            .ok_or(WindowError::ContextTooLong)?;
        if requested > s.max_context() {
            return Err(WindowError::ContextTooLong);
        }
        let cap = requested.max(minimum).div_ceil(4) * 4;
        let settings = Settings {
            capacity: cap,
            factor: 0.0,
            ..Settings::default()
        };
        validate_for_shape(s, settings, paired)?;
        return Ok(Choice {
            settings,
            refusal: None,
        });
    }
    if window == s.trained as i64 {
        return Ok(Choice {
            settings: Settings {
                capacity: s.trained,
                ..Settings::default()
            },
            refusal: None,
        });
    }
    if window > s.trained as i64 && !s.allows_yarn() {
        return Err(WindowError::ContextTooLong);
    }
    if paired && window > s.trained as i64 {
        return Ok(Choice {
            settings: Settings::default(),
            refusal: Some("--context past the trained window is served on one Mac; the --speed-up pair reads up to it"),
        });
    }
    let n = usize::try_from(window).map_err(|_| WindowError::ContextTooLong)?;
    let extra = usize::try_from(margin).map_err(|_| WindowError::ContextTooLong)?;
    let requested = n.checked_add(extra).ok_or(WindowError::ContextTooLong)?;
    if requested > s.max_context() {
        return Err(WindowError::ContextTooLong);
    }
    let cap = requested.max(minimum).div_ceil(4) * 4;
    let settings = Settings {
        capacity: cap,
        factor: if window > s.trained as i64 {
            s.yarn_factor as f64
        } else {
            0.0
        },
        ..Settings::default()
    };
    validate_for_shape(s, settings, paired)?;
    Ok(Choice {
        settings,
        refusal: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{FLASHNEXT_125B, QWEN4_35B};

    #[test]
    fn the_settings_validate_the_capacity_rotary_and_pair_rules() {
        // upstream window_config.zig:20's rules, walked directly
        // (upstream carries no test in the file)
        let base = Settings {
            capacity: TRAINED,
            ..Settings::default()
        };
        assert!(base.validate(false).is_ok());
        assert!(base.staggered());
        // the SSD and trace options are one Mac's
        let ssd = Settings {
            ssd_experts: Some(1 << 30),
            ..base
        };
        assert_eq!(ssd.validate(true), Err(WindowError::FsrNeedsSingleMetalDevice));
        assert!(ssd.validate(false).is_ok());
        assert!(!ssd.staggered());
        assert!(ssd.sibling(true));
        // the capacity's range and alignment
        assert_eq!(
            Settings { capacity: minimum - 4, ..base }.validate(false),
            Err(WindowError::ContextTooLong)
        );
        assert_eq!(
            Settings { capacity: TRAINED + 2, ..base }.validate(false),
            Err(WindowError::ContextTooLong)
        );
        // the rotary policy: a factor without the long window, or a long
        // window without the factor
        assert_eq!(
            Settings { factor: 4.0, ..base }.validate(false),
            Err(WindowError::BadRotaryPolicy)
        );
        assert_eq!(
            Settings { capacity: TRAINED + 68, ..base }.validate(false),
            Err(WindowError::BadRotaryPolicy)
        );
        let long = Settings {
            capacity: 2 * TRAINED,
            factor: 4.0,
            ..Settings::default()
        };
        assert!(long.validate(false).is_ok());
        assert_eq!(
            long.validate(true),
            Err(WindowError::LongWindowPairUnsupported)
        );
    }

    #[test]
    fn the_plan_aligns_capacity_and_refuses_the_pairs_long_window_with_its_words() {
        // the default and native windows plan the trained capacity
        // (upstream's Settings default; a capacity-0 default would be the
        // bug this asserts against)
        assert_eq!(Settings::default().capacity, TRAINED);
        assert_eq!(plan(0, TRAINED as i64, 0, false).unwrap().settings.capacity, TRAINED);
        assert_eq!(
            plan(TRAINED as i64, TRAINED as i64, 0, false).unwrap().settings.capacity,
            TRAINED
        );
        // a short window aligns its request to four
        let c = plan(9000, TRAINED as i64, 100, false).unwrap();
        assert_eq!(c.settings.capacity, 9100);
        assert_eq!(c.settings.factor, 0.0);
        // a pair past the trained window gets the refusal's words
        let c = plan((TRAINED + 4) as i64, TRAINED as i64, 0, true).unwrap();
        assert!(c.refusal.is_some());
        let mut why = "";
        assert_eq!(
            request((TRAINED + 4) as i64, TRAINED as i64, 0, true, &mut why),
            Err(WindowError::LongWindowPairUnsupported)
        );
        assert!(why.contains("--speed-up pair"));
        // negatives refuse
        assert_eq!(plan(-1, TRAINED as i64, 0, false), Err(WindowError::ContextTooLong));
    }

    #[test]
    fn the_shape_plan_reads_the_shapes_own_window_and_yarn_rules() {
        // the 125B shape: YaRN allowed, so a long window plans its factor
        let c = plan_for_shape(FLASHNEXT_125B, (TRAINED + 4) as i64, 0, false).unwrap();
        assert_eq!(c.settings.factor, FLASHNEXT_125B.yarn_factor as f64);
        // the pair refuses the same long window with its words
        let c = plan_for_shape(FLASHNEXT_125B, (TRAINED + 4) as i64, 0, true).unwrap();
        assert!(c.refusal.is_some());
        // the default window opens the shape's default capacity
        assert_eq!(
            plan_for_shape(QWEN4_35B, 0, 0, false).unwrap().settings.capacity,
            QWEN4_35B.default_capacity
        );
        // past the shape's max context refuses
        assert_eq!(
            plan_for_shape(FLASHNEXT_125B, (FLASHNEXT_125B.max_context() + 4) as i64, 0, false),
            Err(WindowError::ContextTooLong)
        );
    }
}

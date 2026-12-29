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
    // Upstream `window_config_test.zig` (327 lines, 16 walks): ten
    // host-portable walks are mirrored below (two adapted), and six remain
    // blocked on unported device/source-identity surfaces:
    //   :35  live runs' rotary buffers — needs `replay::Run`'s
    //        `rotary_buffer`/`ropeBuf` and Metal `Buffer`s;
    //   :78  changed-rotary resource records — no Metal contract registry
    //        (`contract.registry.all_metal`) or recorded m1/m2 table here;
    //   :150 snapshot restore guard — Rust `snapshot::State` owns a Metal
    //        `Buffer`, `restore` takes a device `Engine`, and the port has
    //        no `SnapshotSize` guard or `Model.cap` field yet;
    //   :173 session growth headroom — `Session::moveTo` is unported;
    //   :186 physical-cap disk identity — the `native/variant_identity.zig`
    //        port lives in the cli crate (which depends on flashnext), so
    //        the source-identity walk stays there;
    //   :195 growth KV strides and MTP/recurrence metadata — unported Session
    //        and Metal growth copies.

    use super::*;
    use crate::batch_meta;
    use crate::engine::chunk_call;
    use crate::session;
    use crate::shape::{FLASHNEXT_125B, QWEN4_35B};
    use crate::snapshot;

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

    /// Mirrors `window_config_test.zig:9`: a long load's settings are its
    /// own, so a following ordinary open restores the trained unscaled
    /// settings while the long plan's values stay unchanged.
    #[test]
    fn flash_next_context_long_then_ordinary_open_restores_the_trained_unscaled_setting() {
        let long = plan(600_000, TRAINED as i64, 32, false).unwrap();
        assert!(long.settings.capacity > TRAINED);
        assert_eq!(4.0, long.settings.factor);
        let ordinary = plan(0, TRAINED as i64, 32, false).unwrap();
        assert_eq!(TRAINED, ordinary.settings.capacity);
        assert_eq!(0.0, ordinary.settings.factor);
        assert_eq!(4.0, long.settings.factor);
    }

    /// Mirrors `window_config_test.zig:18`: a failed long load leaves no
    /// shared state behind, so a later ordinary open is still unscaled.
    #[test]
    fn flash_next_context_a_failed_long_load_cannot_contaminate_an_ordinary_open() {
        #[derive(Debug, PartialEq, Eq)]
        enum LoadOutcome {
            LoadFailed,
        }
        fn failed_load() -> Result<(), LoadOutcome> {
            let _ = plan(600_000, TRAINED as i64, 32, false)
                .map_err(|_| LoadOutcome::LoadFailed)?;
            Err(LoadOutcome::LoadFailed)
        }
        assert_eq!(Err(LoadOutcome::LoadFailed), failed_load());
        let ordinary = plan(TRAINED as i64, TRAINED as i64, 32, false).unwrap();
        assert_eq!(TRAINED, ordinary.settings.capacity);
        assert_eq!(0.0, ordinary.settings.factor);
    }

    /// Mirrors `window_config_test.zig:25`: invalid capacities, a factor
    /// without the long window, a long pair and an unpaired long policy
    /// refuse with their named errors.
    #[test]
    fn flash_next_context_immutable_settings_reject_invalid_capacities_and_long_pairs() {
        let paired = plan(600_000, TRAINED as i64, 32, true).unwrap();
        assert!(paired.refusal.is_some());
        assert_eq!(
            Err(WindowError::ContextTooLong),
            plan(i64::MAX, TRAINED as i64, 32, false)
        );
        assert_eq!(
            Err(WindowError::ContextTooLong),
            plan(-1, TRAINED as i64, 32, false)
        );
        assert_eq!(
            Err(WindowError::ContextTooLong),
            Settings {
                capacity: TRAINED + 1,
                ..Settings::default()
            }
            .validate(false)
        );
        assert_eq!(
            Err(WindowError::BadRotaryPolicy),
            Settings {
                capacity: 600_032,
                factor: 0.0,
                ..Settings::default()
            }
            .validate(false)
        );
        assert_eq!(
            Err(WindowError::LongWindowPairUnsupported),
            Settings {
                capacity: 600_032,
                factor: 4.0,
                ..Settings::default()
            }
            .validate(true)
        );
    }

    /// Mirrors `window_config_test.zig:56` with the port's `forBackend`
    /// adaptation (`batch_meta.rs:195` takes the window capacity directly
    /// instead of an Engine/Backend view): metadata follows each live
    /// engine's capacity after an ordinary open.
    #[test]
    fn flash_next_context_shared_metadata_uses_each_live_engines_capacity_after_an_ordinary_open() {
        let long = plan(600_000, TRAINED as i64, 32, false).unwrap();
        let ordinary = plan(0, TRAINED as i64, 32, false).unwrap();
        let rows = [batch_meta::Window {
            slot: 0,
            pos: TRAINED as u32 + 2,
            rows: 2,
        }];
        let long_cap = long.settings.capacity as u32;
        let ordinary_cap = ordinary.settings.capacity as u32;
        assert_eq!(
            2,
            batch_meta::for_backend(long_cap, &rows).unwrap().total
        );
        assert_eq!(
            Err(batch_meta::BatchMetaError::ContextFull),
            batch_meta::for_backend(ordinary_cap, &rows)
        );
        assert_eq!(
            2,
            batch_meta::for_backend(long_cap, &rows).unwrap().total
        );
    }

    /// Mirrors `window_config_test.zig:90`: an explicit smaller capacity
    /// keeps unscaled rotary, aligns the margin to four, and the batch plan
    /// refuses a row at that capacity.
    #[test]
    fn flash_next_context_explicit_smaller_capacity_keeps_unscaled_rotary_and_refuses_a_request_past_it()
    {
        let choice = plan(65_536, TRAINED as i64, 32, false).unwrap();
        assert_eq!(65_568, choice.settings.capacity);
        assert_eq!(0.0, choice.settings.factor);
        assert!(choice.settings.validate(false).is_ok());
        assert_eq!(
            8_192,
            plan(1, TRAINED as i64, 32, false)
                .unwrap()
                .settings
                .capacity
        );
        let edge = plan(TRAINED as i64 - 1, TRAINED as i64, 32, false).unwrap();
        assert_eq!(0.0, edge.settings.factor);
        let cap = choice.settings.capacity as u32;
        assert_eq!(
            Err(batch_meta::BatchMetaError::ContextFull),
            batch_meta::Plan::init(
                &[batch_meta::Window {
                    slot: 0,
                    pos: cap,
                    rows: 1,
                }],
                cap
            )
        );
    }

    /// Mirrors `window_config_test.zig:102` (adapted): `chunk_call` pins
    /// one serial chunk without segments and two staggered parts with them,
    /// and the settings' sibling/validate rules keep one-plane defaults
    /// unscaled. Upstream's raw `e.pr2 = e.pr` alias defensive check has no
    /// safe Rust analogue because `Engine` holds exclusive `&mut` prompt
    /// references and `chunk_call` takes the step/segments directly.
    #[test]
    fn flash_next_context_one_plane_aliases_stay_valid_and_two_part_calls_retain_independent_workspaces() {
        let one = chunk_call(false, 8_192, 16_000);
        assert_eq!((8_192, 1), one);
        let two = chunk_call(true, 8_192, 16_000);
        assert_eq!((16_000, 2), two);

        let s = Settings {
            ssd_experts: Some(8 << 30),
            ..Settings::default()
        };
        assert!(!s.staggered() && !s.sibling(false));
        assert!(Settings::default().sibling(false));
        assert!(s.sibling(true));
        assert_eq!(
            Err(WindowError::FsrNeedsSingleMetalDevice),
            s.validate(true)
        );
        assert!(
            !Settings {
                ple_on_ssd: true,
                ..Settings::default()
            }
            .sibling(false)
        );
        assert!(
            !Settings {
                fsr_trace: Some("trace.jsonl"),
                ..Settings::default()
            }
            .sibling(false)
        );
        assert!(Settings::default().sibling(true));
    }

    /// Mirrors `window_config_test.zig:135`: every edge window keeps the
    /// logical request inside a four-aligned physical capacity, at least the
    /// minimum, and keeps trained rotary unscaled; past trained plans 4x.
    #[test]
    fn flash_next_context_edge_windows_preserve_logical_requests_physical_padding_and_trained_rotary()
    {
        for logical in [1i64, 8_159, 8_160, 8_161, 65_535, 65_536, TRAINED as i64 - 1] {
            let choice = plan(logical, TRAINED as i64, 32, false).unwrap();
            assert!(choice.settings.capacity >= logical as usize + 32);
            assert!(choice.settings.capacity >= minimum);
            assert_eq!(0, choice.settings.capacity % 4);
            assert_eq!(0.0, choice.settings.factor);
            assert!(plan(logical, TRAINED as i64, 32, true)
                .unwrap()
                .settings
                .validate(true)
                .is_ok());
        }
        assert_eq!(
            TRAINED,
            plan(0, TRAINED as i64, 32, false)
                .unwrap()
                .settings
                .capacity
        );
        assert_eq!(
            TRAINED,
            plan(TRAINED as i64, TRAINED as i64, 32, false)
                .unwrap()
                .settings
                .capacity
        );
        assert_eq!(
            4.0,
            plan(TRAINED as i64 + 1, TRAINED as i64, 32, false)
                .unwrap()
                .settings
                .factor
        );
        assert_eq!(
            Err(WindowError::ContextTooLong),
            Settings {
                capacity: minimum - 4,
                ..Settings::default()
            }
            .validate(false)
        );
    }

    /// Mirrors `window_config_test.zig:280`: the 35B shape serves its native
    /// 1M window unscaled (no YaRN) up to its max context and refuses past
    /// it, including a scaled policy.
    #[test]
    fn flash_next_context_the_35b_shape_serves_its_native_1m_window_without_yarn_and_refuses_past_it()
    {
        let small = QWEN4_35B;
        let default = plan_for_shape(small, 0, 32, false).unwrap();
        assert_eq!(262_144, default.settings.capacity);
        assert_eq!(0.0, default.settings.factor);

        let half = plan_for_shape(small, 524_288, 32, false).unwrap();
        assert_eq!(524_320, half.settings.capacity);
        assert_eq!(0.0, half.settings.factor);
        assert!(validate_for_shape(small, half.settings, false).is_ok());

        let full = plan_for_shape(small, 1_048_576, 32, false).unwrap();
        assert_eq!(1_048_608, full.settings.capacity);
        assert_eq!(0.0, full.settings.factor);

        assert_eq!(
            Err(WindowError::ContextTooLong),
            plan_for_shape(small, 1_048_577, 32, false)
        );
        assert_eq!(
            Err(WindowError::BadRotaryPolicy),
            validate_for_shape(
                small,
                Settings {
                    capacity: 524_320,
                    factor: 4.0,
                    ..Settings::default()
                },
                false
            )
        );
    }

    /// Mirrors `window_config_test.zig:297`: the 125B shape plans exactly as
    /// the unparameterized policy, including the pair refusal and default.
    #[test]
    fn flash_next_context_the_125b_shape_plans_exactly_as_the_unparameterized_policy() {
        let flash = FLASHNEXT_125B;
        let old = plan(600_000, TRAINED as i64, 32, false).unwrap();
        let now = plan_for_shape(flash, 600_000, 32, false).unwrap();
        assert_eq!(old.settings.capacity, now.settings.capacity);
        assert_eq!(old.settings.factor, now.settings.factor);
        assert!(now.refusal.is_none());
        assert!(plan_for_shape(flash, 600_000, 32, true)
            .unwrap()
            .refusal
            .is_some());
        assert_eq!(
            TRAINED,
            plan_for_shape(flash, 0, 32, false)
                .unwrap()
                .settings
                .capacity
        );
    }

    /// Mirrors `window_config_test.zig:308`: session and snapshot sizes
    /// follow the shape's layer/row geometry and the 125B form keeps its
    /// existing byte totals. Uses the ported pure sizing subset of
    /// `session.zig` (`session.rs`) and `snapshot.zig` (`snapshot.rs`).
    #[test]
    fn flash_next_context_session_and_snapshot_sizes_follow_the_shape_and_keep_the_125b_bytes()
    {
        assert_eq!(
            session::bytes(65_568),
            session::bytes_for(FLASHNEXT_125B, true, 65_568)
        );
        assert!(session::bytes_for(QWEN4_35B, false, 65_568) < session::bytes(65_568));
        assert_eq!(
            session::overhead(65_568),
            session::overhead_for(FLASHNEXT_125B, true, 65_568)
        );
        assert_eq!(
            snapshot::bytes(1024),
            snapshot::bytes_for(FLASHNEXT_125B, true, 1024)
        );
        assert!(snapshot::bytes_for(QWEN4_35B, false, 1024) < snapshot::bytes(1024));
        let layout = snapshot::shape_for(FLASHNEXT_125B, true);
        assert_eq!(36 * (61_440 + 3_145_728), layout.deltanet);
        assert_eq!(13, layout.layers);
        assert_eq!(512, layout.key_row);
        assert_eq!(256, layout.raw_row);
        assert_eq!(184_320, layout.tail);
        let small_layout = snapshot::shape_for(QWEN4_35B, false);
        assert_eq!(30 * (49_152 + 2_097_152), small_layout.deltanet);
        assert_eq!(10, small_layout.layers);
        assert_eq!(147_456, small_layout.tail);
    }
}

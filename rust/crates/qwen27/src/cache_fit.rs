//! The prompt cache's budget from memory: what 70% of RAM leaves past the
//! server's footprint once loaded, less a margin.
//!
//! Port of `zig/src/native/cache_fit.zig` (99 lines) — the budget fit, the
//! macOS memory readings, and the plan's log lines. Host math; the
//! readings are macOS-only.

/// The GiB (upstream cache_fit.zig:7).
pub const GIB: u64 = 1 << 30;
/// The share of RAM a served model may hold: the rest stays with macOS and
/// other processes (upstream cache_fit.zig:8).
pub const SHARE_PERCENT: u64 = 70;
/// Kept back from the cache for buffers that grow with long prompts
/// (upstream cache_fit.zig:9).
pub const MARGIN: u64 = 2 * GIB;
/// The automatic budget's floor when room permits; an explicit
/// `--prompt-cache-gib` takes precedence (upstream `cache_fit.zig:11
/// DEFAULT_MINIMUM`).
pub const DEFAULT_MINIMUM: u64 = 16 * GIB;

/// Why a budget refused (upstream cache_fit.zig's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    CacheOverCap,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CacheOverCap")
    }
}

impl std::error::Error for Error {}

/// The cache's budget, what fits under the cap, and the cap itself (bytes)
/// (upstream cache_fit.zig:12  Fit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fit {
    pub budget: u64,
    pub room: u64,
    pub cap: u64,
}

/// The budget for `total` bytes of RAM and a footprint of `ready` bytes
/// once loaded: `gib` when given and it fits (or `over`), else all that
/// fits; a given budget past the room is refused (upstream cache_fit.zig
/// :16  fit).
pub fn fit(total: u64, ready: u64, gib: Option<f64>, over: bool) -> Result<Fit, Error> {
    let cap = total / 100 * SHARE_PERCENT;
    let room = cap.saturating_sub(ready).saturating_sub(MARGIN);
    // no `gib`: the whole room (upstream's `else room`); gib <= 0: 0
    let want = match gib {
        Some(g) if g > 0.0 => (g * GIB as f64) as u64,
        Some(_) => 0,
        None => room,
    };
    if want > room && !over {
        return Err(Error::CacheOverCap);
    }
    Ok(Fit {
        budget: want,
        room,
        cap,
    })
}

/// Half the room, at least 16 GiB when available, and never beyond the room.
///
/// Upstream: `cache_fit.zig:30  pub fn defaultBudget`.
#[must_use]
pub fn default_budget(room: u64) -> u64 {
    room.min(DEFAULT_MINIMUM.max(room / 2))
}

/// Fit under `cap` with either a fixed family default or half the room after
/// the margin (upstream `cache_fit.zig:109  fitUnderDefault`).
///
/// # Errors
/// [`Error::CacheOverCap`] when an explicit budget exceeds the room and
/// `over` is false.
pub fn fit_under_default(
    cap: u64,
    ready: u64,
    gib: Option<f64>,
    over: bool,
    fixed: Option<u64>,
) -> Result<Fit, Error> {
    let room = cap.saturating_sub(ready).saturating_sub(MARGIN);
    let ceiling = fixed.unwrap_or_else(|| default_budget(room));
    let want = match gib {
        Some(g) if g > 0.0 => (g * GIB as f64) as u64,
        Some(_) => 0,
        None => room.min(ceiling),
    };
    if want > room && !over {
        return Err(Error::CacheOverCap);
    }
    Ok(Fit {
        budget: want,
        room,
        cap,
    })
}

/// The startup cache plan under one ceiling, counting stream memory allocated
/// after load (`later`) as in use. Readings are injected so the policy stays
/// pure host math; [`budget_beside`] reads the OS and logs.
///
/// Upstream: `cache_fit.zig:89  pub fn budgetBeside` and `:114
/// budgetUnderBeside` (fixed ceiling None for `budgetBeside`).
///
/// # Errors
/// The refusal text when an explicit budget would pass the 70% cap (or the
/// load limit) without `over`.
#[allow(clippy::too_many_arguments)] // upstream's readings/gib/over/spare/later/rank signature
pub fn budget_beside_with(
    total: u64,
    loaded: u64,
    limit: Option<u64>,
    gib: Option<f64>,
    over: bool,
    spare: u64,
    later: u64,
    rank: &str,
) -> Result<tensorfold_engine::PromptCachePlan, String> {
    use tensorfold_engine::{PromptCachePlan, PromptCacheSource};
    if total == 0 || loaded == 0 {
        let proposed = match gib {
            Some(g) if g > 0.0 => (g * GIB as f64) as u64,
            Some(_) => 0,
            None => spare.min(DEFAULT_MINIMUM),
        };
        return Ok(PromptCachePlan {
            source: if gib.is_some() {
                PromptCacheSource::Explicit
            } else {
                PromptCacheSource::MetalWorkingSet
            },
            budget_bytes: proposed,
            explicit_budget: gib.is_some(),
            ..PromptCachePlan::default()
        });
    }
    let ready = loaded.saturating_add(later);
    let cap = limit.unwrap_or(total / 100 * SHARE_PERCENT);
    let f = fit_under_default(cap, ready, gib, over, None).map_err(|_| {
        let left = fit_under_default(cap, ready, None, false, None)
            .map(|f| f.room)
            .unwrap_or(0);
        let streams = if later > 0 {
            format!(" and {} GiB reserved outside that reading", gibs(later))
        } else {
            String::new()
        };
        if limit.is_some() {
            format!(
                "--prompt-cache-gib {} would take this server past its load limit: it holds {} GiB once loaded{streams}, the limit is {} GiB, and {} GiB stays free for prompt buffers, so {} GiB is left for kept prompt states. Pass a smaller one, raise the limit, leave --prompt-cache-gib out for the default {} GiB, or add --prompt-cache-over-cap to keep {} GiB anyway.",
                gib.unwrap_or_default(),
                gibs(loaded),
                gibs(cap),
                MARGIN >> 30,
                gibs(left),
                gibs(default_budget(left)),
                gib.unwrap_or_default(),
            )
        } else {
            format!(
                "--prompt-cache-gib {} would take this server past 70% of this Mac's memory: it holds {} GiB once loaded{streams}, 70% of {} GiB is {} GiB, and {} GiB stays free for prompt buffers, so {} GiB is left for kept prompt states. Pass a smaller one{}, leave --prompt-cache-gib out for the default {} GiB, or add --prompt-cache-over-cap to keep {} GiB anyway.",
                gib.unwrap_or_default(),
                gibs(loaded),
                gibs(total),
                gibs(total / 100 * SHARE_PERCENT),
                MARGIN >> 30,
                gibs(left),
                if later > 0 {
                    ", serve a smaller --parallel"
                } else {
                    ""
                },
                gibs(default_budget(left)),
                gib.unwrap_or_default(),
            )
        }
    })?;
    let default_note = if gib.is_some() {
        ""
    } else {
        "; default: half the room, at least 16 GiB when available; --prompt-cache-gib overrides it"
    };
    eprintln!(
        "prompt cache: {} GiB from {} GiB free under the {} ({} GiB in use once loaded, {} GiB of RAM, {} GiB kept for prompt buffers){}{}{}{}",
        gibs(f.budget),
        gibs(f.room),
        if limit.is_some() {
            "load limit"
        } else {
            "70% cap"
        },
        gibs(loaded),
        gibs(total),
        MARGIN >> 30,
        if f.budget > f.room {
            ", past the cap by --prompt-cache-over-cap"
        } else {
            ""
        },
        rank,
        default_note,
        if later > 0 {
            format!(" and {} GiB reserved outside that reading", gibs(later))
        } else {
            String::new()
        },
    );
    Ok(PromptCachePlan {
        source: PromptCacheSource::PhysicalFootprint,
        budget_bytes: f.budget,
        explicit_budget: gib.is_some(),
        over_cap: Some(f.budget > f.room),
        ram_bytes: Some(total),
        ready_footprint_bytes: Some(loaded),
        cap_bytes: Some(f.cap),
        room_bytes: Some(f.room),
        margin_bytes: Some(MARGIN),
    })
}

/// `budget_beside_with` over this process's OS readings.
///
/// Upstream: `cache_fit.zig:89  pub fn budgetBeside`.
///
/// # Errors
/// The refusal text when an explicit budget would pass the 70% cap without
/// `over`.
pub fn budget_beside(
    gib: Option<f64>,
    over: bool,
    spare: u64,
    later: u64,
    rank: &str,
) -> Result<tensorfold_engine::PromptCachePlan, String> {
    budget_beside_with(
        ram().unwrap_or(0),
        footprint().unwrap_or(0),
        None,
        gib,
        over,
        spare,
        later,
        rank,
    )
}

/// This machine's RAM (0 where the OS does not say) (upstream cache_fit.zig
/// :22  ram).
pub fn ram() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        // Safety: sysctlbyname("hw.memsize").
        unsafe {
            let mut value: u64 = 0;
            let mut size = std::mem::size_of::<u64>();
            let name = b"hw.memsize\0";
            let rc = sysctlbyname(
                name.as_ptr() as *const core::ffi::c_char,
                &mut value as *mut u64 as *mut core::ffi::c_void,
                &mut size,
                std::ptr::null_mut(),
                0,
            );
            if rc == 0 && value > 0 {
                Some(value)
            } else {
                None
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

// Safety: the OS's own accounting calls.
#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn sysctlbyname(
        name: *const core::ffi::c_char,
        oldp: *mut core::ffi::c_void,
        oldlenp: *mut usize,
        newp: *mut core::ffi::c_void,
        newlen: usize,
    ) -> i32;
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut core::ffi::c_void) -> i32;
    fn getpid() -> i32;
}

/// This process's physical footprint as macOS counts it, Metal buffers
/// included (rusage_info_v4; None elsewhere) (upstream cache_fit.zig:29
/// footprint).
pub fn footprint() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        // Safety: rusage_info_v4's 43 u64 words; word 9 is the physical
        // footprint.
        unsafe {
            let mut info = [0u64; 43];
            if proc_pid_rusage(getpid(), 4, info.as_mut_ptr() as *mut core::ffi::c_void) != 0 {
                return None;
            }
            Some(info[9])
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// GiB with one decimal, for log lines and messages (upstream cache_fit.zig
/// :74  gibs).
pub fn gibs(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default budget is what 70% of RAM leaves past the footprint at
    /// ready and the margin (upstream cache_fit.zig's first test).
    #[test]
    fn the_default_budget_is_what_70_percent_leaves() {
        let ram256: u64 = 256 * GIB;
        let f = fit(ram256, 172 * GIB, None, false).unwrap();
        assert_eq!(ram256 / 100 * 70, f.cap);
        assert_eq!(f.cap - 174 * GIB, f.budget);
        assert!(gibs(f.budget) > 5.0 && gibs(f.budget) < 5.3);
        assert_eq!(0u64, fit(ram256, 179 * GIB, None, false).unwrap().budget);
        assert_eq!(0u64, fit(192 * GIB, 172 * GIB, None, false).unwrap().budget);
    }

    /// A given budget that fits is kept, a larger one is refused unless the
    /// override is set (upstream cache_fit.zig's second test).
    #[test]
    fn a_given_budget_that_fits_is_kept() {
        let ram256: u64 = 256 * GIB;
        assert_eq!(
            4 * GIB,
            fit(ram256, 172 * GIB, Some(4.0), false).unwrap().budget
        );
        assert_eq!(
            0u64,
            fit(ram256, 172 * GIB, Some(0.0), false).unwrap().budget
        );
        assert_eq!(
            Err(Error::CacheOverCap),
            fit(ram256, 172 * GIB, Some(8.0), false)
        );
        assert_eq!(
            Err(Error::CacheOverCap),
            fit(ram256, 172 * GIB, Some(16.0), false)
        );
        assert_eq!(
            16 * GIB,
            fit(ram256, 172 * GIB, Some(16.0), true).unwrap().budget
        );
        assert_eq!(
            64 * GIB,
            fit(512 * GIB, 172 * GIB, Some(64.0), false).unwrap().budget
        );
    }

    /// The OS readings: RAM and this process's footprint (upstream
    /// cache_fit.zig's third test; macOS-only).
    #[test]
    fn the_os_readings_answer() {
        let Some(r) = ram() else {
            eprintln!("skipping: no RAM reading on this OS");
            return;
        };
        let Some(p) = footprint() else {
            eprintln!("skipping: no footprint reading on this OS");
            return;
        };
        assert!(r >= 8 * GIB && p > 0 && p < r);
    }

    /// Mirrors `zig/src/native/cache_fit.zig:161` "the default takes half the
    /// room above 16 GiB, an explicit budget wins, and zero turns the cache
    /// off". The stale `fit` above keeps its prior whole-room default for
    /// callers that still use it; the qwen27/qwen35 hosts plan through
    /// `fit_under_default` as current upstream does.
    #[test]
    fn the_default_takes_half_the_room_above_16_gib_an_explicit_budget_wins_and_zero_turns_the_cache_off()
     {
        let ram128: u64 = 128 * GIB;
        let ready: u64 = 18 * GIB + 3 * GIB / 4;
        let f = fit_under_default(ram128 / 100 * SHARE_PERCENT, ready, None, false, None).unwrap();
        assert_eq!(f.room / 2, f.budget);
        assert!(gibs(f.room) > 68.8 && gibs(f.room) < 68.9);
        assert_eq!(
            Ok(40 * GIB),
            fit_under_default(ram128 / 100 * SHARE_PERCENT, ready, Some(40.0), false, None)
                .map(|f| f.budget)
        );
        assert_eq!(
            Ok(68 * GIB),
            fit_under_default(ram128 / 100 * SHARE_PERCENT, ready, Some(68.0), false, None)
                .map(|f| f.budget)
        );
        assert_eq!(
            Err(Error::CacheOverCap),
            fit_under_default(ram128 / 100 * SHARE_PERCENT, ready, Some(69.0), false, None)
        );
        assert_eq!(
            Ok(0),
            fit_under_default(ram128 / 100 * SHARE_PERCENT, ready, Some(0.0), false, None)
                .map(|f| f.budget)
        );
        assert_eq!(0, default_budget(0));
        assert_eq!(12 * GIB, default_budget(12 * GIB));
        assert_eq!(16 * GIB, default_budget(20 * GIB));
        assert_eq!(17 * GIB, default_budget(34 * GIB));
    }

    /// Mirrors `zig/src/native/cache_fit.zig:224` "under a load limit the
    /// automatic cache gets what the limit leaves, and a given one is held to
    /// the same limit".
    #[test]
    fn under_a_load_limit_the_automatic_cache_gets_what_the_limit_leaves_and_a_given_one_is_held_to_it()
     {
        let cap: u64 = 60 * GIB;
        let ready: u64 = 50 * GIB;
        let auto = fit_under_default(cap, ready, None, false, None).unwrap();
        assert_eq!(8 * GIB, auto.budget);
        assert!(ready + MARGIN + auto.budget <= cap);
        // fit under 70% of 100 GiB past 50 GiB is 18 GiB, capped at the 16 GiB default floor
        assert_eq!(
            DEFAULT_MINIMUM,
            fit_under_default(100 * GIB / 100 * SHARE_PERCENT, ready, None, false, None)
                .unwrap()
                .budget
        );
        assert_eq!(
            8 * GIB,
            fit_under_default(cap, ready, Some(8.0), false, None)
                .unwrap()
                .budget
        );
        assert_eq!(
            Err(Error::CacheOverCap),
            fit_under_default(cap, ready, Some(16.0), false, None)
        );
        assert_eq!(
            16 * GIB,
            fit_under_default(cap, ready, Some(16.0), true, None)
                .unwrap()
                .budget
        );
        let raised: u64 = 80 * GIB;
        assert_eq!(
            24 * GIB,
            fit_under_default(raised, ready, Some(24.0), false, None)
                .unwrap()
                .budget
        );
        assert_eq!(
            Err(Error::CacheOverCap),
            fit_under_default(
                100 * GIB / 100 * SHARE_PERCENT,
                ready,
                Some(24.0),
                false,
                None
            )
        );
        assert_eq!(
            Err(Error::CacheOverCap),
            fit_under_default(
                100 * GIB / 100 * SHARE_PERCENT,
                60 * GIB,
                Some(16.0),
                false,
                None
            )
        );
        assert_eq!(
            DEFAULT_MINIMUM,
            fit_under_default(raised, 60 * GIB, None, false, None)
                .unwrap()
                .budget
        );
    }

    /// Port-added: `budgetBeside`'s plan fields, later-stream accounting and
    /// no-reading fallback (upstream `cache_fit.zig:89`/`:114`/`:312`).
    #[test]
    fn budget_beside_reports_plan_fields_counts_later_streams_and_caps_missing_readings() {
        use tensorfold_engine::PromptCacheSource;
        let total = 256 * GIB;
        let loaded = 172 * GIB;
        let later = 4 * GIB;
        let plan = budget_beside_with(total, loaded, None, None, false, 0, later, "").unwrap();
        assert_eq!(plan.source, PromptCacheSource::PhysicalFootprint);
        assert_eq!(plan.ready_footprint_bytes, Some(loaded));
        assert_eq!(plan.ram_bytes, Some(total));
        let cap = total / 100 * SHARE_PERCENT;
        let room = cap - (loaded + later) - MARGIN;
        assert_eq!(plan.room_bytes, Some(room));
        assert_eq!(plan.budget_bytes, default_budget(room));
        assert_eq!(plan.over_cap, Some(false));
        assert!(!plan.explicit_budget);

        let explicit =
            budget_beside_with(total, loaded, None, Some(1.0), false, 0, later, "").unwrap();
        assert_eq!(explicit.budget_bytes, GIB);
        assert!(explicit.explicit_budget);
        assert_eq!(explicit.source, PromptCacheSource::PhysicalFootprint);
        let refused = budget_beside_with(total, loaded, None, Some(8.0), false, 0, later, "")
            .expect_err("past cap");
        assert!(refused.contains("--prompt-cache-gib 8"));
        assert!(refused.contains("4 GiB reserved outside that reading"));
        assert!(refused.contains("--prompt-cache-over-cap"));
        let over = budget_beside_with(total, loaded, None, Some(8.0), true, 0, later, "").unwrap();
        assert_eq!(over.budget_bytes, 8 * GIB);
        assert_eq!(over.over_cap, Some(true));

        let limited = budget_beside_with(
            100 * GIB,
            50 * GIB,
            Some(60 * GIB),
            Some(16.0),
            false,
            0,
            0,
            "",
        )
        .expect_err("past limit");
        assert!(limited.contains("past its load limit"));
        assert!(limited.contains("raise the limit"));

        // Missing readings retain the explicit budget, the capped automatic
        // fallback and zero (upstream `:312`; the maximum clamp is unused
        // here).
        let automatic = budget_beside_with(0, 0, None, None, false, 20 * GIB, 0, "").unwrap();
        assert_eq!(automatic.budget_bytes, DEFAULT_MINIMUM);
        assert_eq!(automatic.source, PromptCacheSource::MetalWorkingSet);
        let explicit = budget_beside_with(0, 0, None, Some(8.0), true, 20 * GIB, 0, "").unwrap();
        assert_eq!(explicit.budget_bytes, 8 * GIB);
        assert_eq!(explicit.source, PromptCacheSource::Explicit);
        assert!(explicit.explicit_budget);
        let off = budget_beside_with(0, 0, None, Some(0.0), false, 20 * GIB, 0, "").unwrap();
        assert_eq!(off.budget_bytes, 0);
    }
}

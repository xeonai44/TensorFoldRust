//! The Qwen3.5 host's `--prompt-cache-gib` arm: the cache budget beside the
//! streams' caches, the planner's Info plan, and the store rules.
//!
//! Port of `zig/src/native/qwen35.zig:184-204` (the `prompt_cache_gib`
//! block), over `state.zig:27`/`:206` byte sizing and `cache_fit.zig:89`
//! `budgetBeside` (host math lives in `tensorfold_qwen27::cache_fit`, the
//! crate this family already depends on). No device allocation or store
//! creation happens here: [`CacheArm`] carries the plan and rules the serve
//! path hands to the lane host and its snapshots bridge.

use tensorfold_engine::{PromptCachePlan, PromptCacheSource};
use tensorfold_lanes::prompt_cache::Rules;

/// What `--prompt-cache-gib` arms for Qwen3.5: the startup plan and the
/// store rules (`planned`, `grid`/`chunk` at the prefill step, `warm_usable`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CacheArm {
    pub plan: PromptCachePlan,
    pub rules: Rules,
}

/// The later bytes the streams take beside the cache: every served stream's
/// cache at the window (or the paged layout's fixed bytes), matching
/// `qwen35.zig:186-189`.
#[must_use]
pub fn later_bytes(streams: u32, window: usize, paged: bool) -> u64 {
    u64::from(streams)
        * if paged {
            crate::state::paged_fixed_bytes()
        } else {
            crate::state::cache_bytes(window)
        }
}

/// Plan the Qwen3.5 prompt-cache arm with injected memory readings.
///
/// Upstream: `qwen35.zig:184-196`. Only a provided `--prompt-cache-gib`
/// arms a cache (the arm is absent without the flag); the plan is returned
/// even when its budget is zero, while only a positive budget attaches a
/// store (`qwen35.zig:196`). `spare` is zero as upstream passes it
/// (`qwen35.zig:190`), so missing readings fall back to the 16 GiB floor.
///
/// # Errors
/// The budget refusal text when an explicit budget would pass the 70% cap.
#[allow(clippy::too_many_arguments)] // upstream arm's readings/gib/over/streams/window/paged/chunk signature
pub fn arm_plan_with(
    total_ram: u64,
    loaded: u64,
    limit: Option<u64>,
    gib: Option<f64>,
    over_cap: bool,
    streams: u32,
    window: usize,
    paged: bool,
    chunk: u32,
) -> Result<Option<CacheArm>, String> {
    if gib.is_none() {
        return Ok(None);
    }
    let later = later_bytes(streams, window, paged);
    let plan = tensorfold_qwen27::cache_fit::budget_beside_with(
        total_ram, loaded, limit, gib, over_cap, 0, later, "",
    )?;
    Ok(Some(CacheArm {
        plan,
        rules: Rules {
            planned: true,
            grid: chunk,
            chunk,
            warm_usable: true,
            ..Rules::default()
        },
    }))
}

/// `arm_plan_with` over this process's OS readings, the production arm for
/// the Qwen3.5 serve path.
///
/// # Errors
/// The budget refusal text when an explicit budget would pass the 70% cap.
pub fn arm_plan(
    gib: Option<f64>,
    over_cap: bool,
    streams: u32,
    window: usize,
    paged: bool,
    chunk: u32,
) -> Result<Option<CacheArm>, String> {
    arm_plan_with(
        tensorfold_qwen27::cache_fit::ram().unwrap_or(0),
        tensorfold_qwen27::cache_fit::footprint().unwrap_or(0),
        None,
        gib,
        over_cap,
        streams,
        window,
        paged,
        chunk,
    )
}

/// Whether the plan attaches a prompt-cache store: a provided arm whose
/// budget is positive (`qwen35.zig:196`).
#[must_use]
pub fn store_armed(arm: Option<&CacheArm>) -> bool {
    arm.is_some_and(|a| a.plan.budget_bytes > 0)
}

/// Apply the plan to the engine `Info` the serve path builds
/// (`qwen35.zig:194`): the plan is reported whenever the flag was given,
/// including a zero-budget plan. `prompt_cache`, `warm_turns` and the
/// dynamic `cache_salt` follow the attached store through
/// `LaneHost::advertise_cache` / `LaneHost::info`
/// (`lane_host.zig:162`, `:204-205`).
pub fn apply_plan(info: &mut tensorfold_engine::Info, arm: Option<&CacheArm>) {
    info.prompt_cache_plan = arm.map(|a| a.plan);
}

/// The store rules' shadow copy for tests and callers that need the planner
/// source without an arm.
#[must_use]
pub fn source_name(plan: PromptCachePlan) -> &'static str {
    match plan.source {
        PromptCacheSource::PhysicalFootprint => "PhysicalFootprint",
        PromptCacheSource::Explicit => "Explicit",
        PromptCacheSource::MetalWorkingSet => "MetalWorkingSet",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{cache_bytes, paged_fixed_bytes};

    const GIB: u64 = 1 << 30;

    /// Port-added: `qwen35.zig:184` arms only when `--prompt-cache-gib` is
    /// given, sizes `later` from each served stream's cache (`:186-189`),
    /// and reports the planned/warm-usable rules with the prefill-step chunk
    /// (`:197-200`).
    #[test]
    fn the_cache_arm_needs_the_flag_and_plans_beside_each_stream() {
        let total = 256 * GIB;
        let loaded = 172 * GIB;
        assert_eq!(
            arm_plan_with(total, loaded, None, None, false, 4, 8192, false, 128).unwrap(),
            None
        );
        let unarmed_info = {
            let mut info = tensorfold_engine::Info::default();
            apply_plan(&mut info, None);
            info
        };
        assert_eq!(unarmed_info.prompt_cache_plan, None);
        assert!(!unarmed_info.prompt_cache);
        assert!(!unarmed_info.cache_salt);

        let arm = arm_plan_with(total, loaded, None, Some(4.0), false, 4, 8192, false, 128)
            .unwrap()
            .expect("explicit arm");
        assert_eq!(arm.plan.budget_bytes, 4 * GIB);
        assert!(arm.plan.explicit_budget);
        assert_eq!(arm.plan.source, PromptCacheSource::PhysicalFootprint);
        assert_eq!(arm.plan.ready_footprint_bytes, Some(loaded));
        let later = 4 * cache_bytes(8192);
        assert_eq!(later_bytes(4, 8192, false), later);
        assert!(arm.rules.planned);
        assert_eq!(arm.rules.grid, 128);
        assert_eq!(arm.rules.chunk, 128);
        assert!(arm.rules.warm_usable);
        assert!(store_armed(Some(&arm)));
        let mut info = tensorfold_engine::Info::default();
        apply_plan(&mut info, Some(&arm));
        assert_eq!(info.prompt_cache_plan, Some(arm.plan));

        // Paged streams count the fixed state bytes instead of the full cache.
        assert_eq!(later_bytes(3, 8192, true), 3 * paged_fixed_bytes());
        // A zero budget plans but attaches no store (`qwen35.zig:196`).
        let off = arm_plan_with(total, loaded, None, Some(0.0), false, 4, 8192, false, 128)
            .unwrap()
            .expect("zero-budget flag still reports a plan");
        assert_eq!(off.plan.budget_bytes, 0);
        assert!(!store_armed(Some(&off)));
        let later_plan = arm_plan_with(total, loaded, None, Some(4.0), false, 4, 8192, false, 128)
            .unwrap()
            .unwrap();
        assert_eq!(
            later_plan.plan.room_bytes,
            Some(total / 100 * 70 - (loaded + later) - 2 * GIB)
        );
    }

    /// Port-added: the refusal and override paths of `qwen35.zig:190-192`
    /// propagate `budgetBeside`'s cap check, and missing readings keep the
    /// 16 GiB automatic floor beside zero `spare`.
    #[test]
    fn the_cache_arm_refuses_past_the_cap_and_overrides_it() {
        let total = 256 * GIB;
        let loaded = 172 * GIB;
        let refused = arm_plan_with(total, loaded, None, Some(8.0), false, 4, 8192, false, 128)
            .expect_err("past 70% cap");
        assert!(refused.contains("--prompt-cache-gib 8"));
        assert!(refused.contains("reserved outside that reading"));
        let over = arm_plan_with(total, loaded, None, Some(8.0), true, 4, 8192, false, 128)
            .unwrap()
            .unwrap();
        assert_eq!(over.plan.budget_bytes, 8 * GIB);
        assert_eq!(over.plan.over_cap, Some(true));
        let limited = arm_plan_with(
            total,
            loaded,
            Some(180 * GIB),
            Some(8.0),
            false,
            4,
            8192,
            false,
            128,
        )
        .expect_err("past load limit");
        assert!(limited.contains("past its load limit"));

        // No memory readings: qwen35 passes spare 0, so automatic arms zero
        // while an explicit budget still takes its bytes from later only
        // (`budgetBeside`'s no-reading fallback).
        let auto = arm_plan_with(0, 0, None, None, false, 4, 8192, false, 128).unwrap();
        assert_eq!(auto, None);
        let explicit = arm_plan_with(0, 0, None, Some(8.0), false, 4, 8192, false, 128)
            .unwrap()
            .unwrap();
        assert_eq!(explicit.plan.budget_bytes, 8 * GIB);
        assert_eq!(explicit.plan.source, PromptCacheSource::Explicit);
        assert_eq!(source_name(explicit.plan), "Explicit");
    }
}

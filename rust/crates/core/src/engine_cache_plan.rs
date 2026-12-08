//! Startup cache capacity and policy metadata shared by native engines
//! and discovery.
//!
//! Port of `zig/src/core/engine_cache_plan.zig` (14 lines).

/// The cache's budget and least state (upstream engine_cache_plan.zig:2
/// PromptCacheCapacity).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptCacheCapacity {
    pub budget_bytes: u64,
    pub minimum_state_bytes: u64,
}

/// Where the cache's budget came from (upstream engine_cache_plan.zig:6
/// source).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanSource {
    PhysicalFootprint,
    Explicit,
    MetalWorkingSet,
}

/// The startup cache plan (upstream engine_cache_plan.zig:4
/// PromptCachePlan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptCachePlan {
    pub source: PlanSource,
    pub budget_bytes: u64,
    pub explicit_budget: bool,
    pub over_cap: Option<bool>,
    pub ram_bytes: Option<u64>,
    pub ready_footprint_bytes: Option<u64>,
    pub cap_bytes: Option<u64>,
    pub room_bytes: Option<u64>,
    pub margin_bytes: Option<u64>,
}

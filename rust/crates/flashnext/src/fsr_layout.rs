//! Whole-path residency prices computed before device buffers or checkpoint
//! payloads are loaded.
//!
//! Port of `zig/src/families/flashnext/fsr_layout.zig:1-113`: the FSR expert
//! pool and PLE staging plan over a shape, the `fitForShape` shrink walk, and
//! the inline 125B/35B layout test. `plan` is the core's `fsr_plan`, `memory`
//! is `load_memory` and `prompt` is `prompt_memory` (the upstream
//! `flashnext_memory` module).

use crate::load_memory;
use crate::load_weights::Inventory;
use crate::prompt_memory::PMAX;
use crate::shape::{Shape, FLASHNEXT_125B};
use crate::window_config::Settings;
use tensorfold_core::fsr_plan::{self as plan, PlanError, Pool};

/// The plan's refusals (upstream's inferred error set over `fsr_layout.zig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidPoolShape,
    InvalidExpertStride,
    ExpertPoolTooSmall,
    InvalidPoolCapacity,
    BadExpertBudget,
    InvalidPleRecipe,
    Overflow,
    ExpertMetadataTooLarge,
    Memory(load_memory::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidPoolShape => f.write_str("InvalidPoolShape"),
            Error::InvalidExpertStride => f.write_str("InvalidExpertStride"),
            Error::ExpertPoolTooSmall => f.write_str("ExpertPoolTooSmall"),
            Error::InvalidPoolCapacity => f.write_str("InvalidPoolCapacity"),
            Error::BadExpertBudget => f.write_str("BadExpertBudget"),
            Error::InvalidPleRecipe => f.write_str("InvalidPleRecipe"),
            Error::Overflow => f.write_str("Overflow"),
            Error::ExpertMetadataTooLarge => f.write_str("ExpertMetadataTooLarge"),
            Error::Memory(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

fn map_plan(e: PlanError) -> Error {
    match e {
        PlanError::InvalidPoolShape => Error::InvalidPoolShape,
        PlanError::InvalidExpertStride => Error::InvalidExpertStride,
        PlanError::ExpertPoolTooSmall => Error::ExpertPoolTooSmall,
        PlanError::InvalidPoolCapacity => Error::InvalidPoolCapacity,
        PlanError::Overflow => Error::Overflow,
        PlanError::BadExpertBudget => Error::BadExpertBudget,
        PlanError::InvalidPleRecipe => Error::InvalidPleRecipe,
    }
}

fn map_memory(e: load_memory::Error) -> Error {
    match e {
        load_memory::Error::Overflow => Error::Overflow,
        other => Error::Memory(other),
    }
}

/// The whole-path plan (fsr_layout.zig:6 Plan).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub pool: Option<Pool>,
    pub ple: Option<u64>,
    pub raw: u64,
    pub extra: u64,
    pub forecast: u64,
}

/// The 125B shape with MTP and paired prompt (fsr_layout.zig:8 of).
///
/// # Errors
/// As [`of_for_shape`].
pub fn of(inventory: &Inventory, settings: &Settings) -> Result<Plan, Error> {
    of_for_shape(FLASHNEXT_125B, true, inventory, settings)
}

/// Upstream: `fsr_layout.zig:12  pub fn ofForShape`.
///
/// # Errors
/// [`Error::ExpertPoolTooSmall`] when the expert pool cannot hold one layer's
/// union, [`Error::ExpertMetadataTooLarge`] when the forecast exceeds the
/// reserved allowance, [`Error::InvalidPleRecipe`] for a bad PLE row recipe,
/// and [`Error::Overflow`] on unchecked arithmetic.
pub fn of_for_shape(
    s: Shape,
    has_mtp: bool,
    inventory: &Inventory,
    settings: &Settings,
) -> Result<Plan, Error> {
    let mut p = Plan {
        raw: inventory.raw,
        extra: if settings.ssd_experts.is_some()
            || settings.ple_on_ssd
            || settings.fsr_trace.is_some()
        {
            1024 * 1024
        } else {
            0
        },
        ..Plan::default()
    };
    if let Some(bytes) = settings.ssd_experts {
        // One full layer's union fits at every admitted prompt and concurrent
        // window width.
        let pool = plan::pool(
            bytes,
            inventory.expert_parts,
            s.total_expert_layers(has_mtp) * s.experts,
            s.experts,
        )
        .map_err(map_plan)?;
        // Bounded demand IDs, forecast logits/routes and metadata for the
        // source descriptor owner.
        p.extra = 1024 * 1024;
        p.forecast = plan::forecast_jobs::<9>(pool.slots).map_err(map_plan)?; // a subset of the prepaid owner allowance
        if p.forecast > p.extra {
            return Err(Error::ExpertMetadataTooLarge);
        }
        p.pool = Some(pool);
    }
    if settings.ple_on_ssd {
        let maximum = (PMAX as usize)
            .checked_mul(s.ngram_total_heads())
            .ok_or(Error::Overflow)?;
        let rows = plan::ple_rows(maximum, s.ngram_row_dim(), 8, 32).map_err(map_plan)?;
        let padding = (s.ngram_shards as u64)
            .checked_mul(3 * 32)
            .ok_or(Error::Overflow)?;
        p.ple = Some(rows.checked_add(padding).ok_or(Error::Overflow)?);
    }
    p.raw = plan::resident(
        inventory.raw,
        inventory.routed,
        inventory.ple,
        p.pool,
        p.ple,
    )
    .map_err(map_plan)?;
    Ok(p)
}

/// The fit walk's context (fsr_layout.zig:34's `context`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FitContext {
    pub paired: bool,
    pub limit: u64,
    pub existing: u64,
    pub extra: u64,
    pub needs_build: bool,
    pub rotary_growth: u64,
}

/// Upstream: `fsr_layout.zig:30  pub fn fit`.
///
/// # Errors
/// As [`fit_for_shape`].
pub fn fit(
    inventory: &Inventory,
    settings: &Settings,
    context: &FitContext,
) -> Result<Settings, Error> {
    fit_for_shape(FLASHNEXT_125B, true, inventory, settings, context)
}

/// Only a refused maximum shrinks; every admitted setting and every impossible
/// fit keeps its original policy (fsr_layout.zig:34 fitForShape).
///
/// # Errors
/// As [`of_for_shape`] and [`load_memory::budget_live_for_shape`].
pub fn fit_for_shape(
    s: Shape,
    has_mtp: bool,
    inventory: &Inventory,
    settings: &Settings,
    context: &FitContext,
) -> Result<Settings, Error> {
    if context.paired || settings.ssd_experts.is_none() {
        return Ok(*settings);
    }
    let current = of_for_shape(s, has_mtp, inventory, settings)?;
    if budget(s, has_mtp, inventory, settings, context)?.for_phase(context.needs_build)
        <= context.limit
    {
        return Ok(*settings);
    }
    let pool = current.pool.ok_or(Error::ExpertPoolTooSmall)?;
    let mut next = *settings;
    next.ssd_experts = Some(
        (s.experts as u64)
            .checked_mul(pool.stride)
            .ok_or(Error::Overflow)?,
    );
    let mut growth: u64 = context.rotary_growth;
    if !fits(s, has_mtp, inventory, &next, context, growth)? {
        if !fits(s, has_mtp, inventory, &next, context, 0)? {
            return Ok(*settings);
        }
        growth = 0; // the complete-demand minimum still admits when the optional cache cannot fit
    }
    let mut lo: usize = s.experts;
    let mut hi = pool.slots;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        next.ssd_experts = Some(
            (mid as u64)
                .checked_mul(pool.stride)
                .ok_or(Error::Overflow)?,
        );
        if fits(s, has_mtp, inventory, &next, context, growth)? {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    next.ssd_experts = Some(
        (lo as u64)
            .checked_mul(pool.stride)
            .ok_or(Error::Overflow)?,
    );
    Ok(next)
}

fn budget(
    s: Shape,
    has_mtp: bool,
    inventory: &Inventory,
    settings: &Settings,
    context: &FitContext,
) -> Result<load_memory::Budget, Error> {
    let p = of_for_shape(s, has_mtp, inventory, settings)?;
    let mut resident = *inventory;
    resident.raw = p.raw;
    let extra = context
        .extra
        .checked_add(context.existing)
        .and_then(|v| v.checked_add(p.extra))
        .ok_or(Error::Overflow)?;
    load_memory::budget_live_for_shape(
        s,
        has_mtp,
        0,
        settings.capacity,
        resident,
        extra,
        context.existing,
        settings.sibling(context.paired),
    )
    .map_err(map_memory)
}

fn fits(
    s: Shape,
    has_mtp: bool,
    inventory: &Inventory,
    settings: &Settings,
    context: &FitContext,
    growth: u64,
) -> Result<bool, Error> {
    let mut b = budget(s, has_mtp, inventory, settings, context)?;
    b.steady = b.steady.checked_add(growth).ok_or(Error::Overflow)?;
    Ok(b.for_phase(context.needs_build) <= context.limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{FLASHNEXT_125B as flash, QWEN4_35B as small};

    fn test_settings(capacity: usize, ssd_experts: Option<u64>, ple_on_ssd: bool) -> Settings {
        Settings {
            capacity,
            ssd_experts,
            ple_on_ssd,
            ..Settings::default()
        }
    }

    /// Mirrors fsr_layout.zig:81.
    #[test]
    fn fsr_layout_expert_pool_and_ple_staging_follow_the_shape_while_125b_stays_identical() {
        let stride: u64 = 9 * 256 * 1024;
        let parts: [u64; 9] = [256 * 1024; 9];
        let inventory = Inventory {
            raw: 110 << 30,
            routed: 80 << 30,
            ple: 24 << 30,
            expert_parts: parts,
            ..Inventory::default()
        };
        let settings = test_settings(65_568, Some(100 << 30), true);

        // Every admitted slot is a distinct key, so the cap is layers times
        // experts for each shape.
        let p35 = of_for_shape(small, false, &inventory, &settings).unwrap();
        assert_eq!(40 * 256, p35.pool.unwrap().slots);
        let rows35 =
            plan::ple_rows((PMAX as usize) * small.ngram_total_heads(), 128, 8, 32).unwrap();
        assert_eq!(
            Some(rows35 + small.ngram_shards as u64 * 3 * 32),
            p35.ple
        );
        let with_mtp = of_for_shape(small, true, &inventory, &settings).unwrap();
        assert_eq!(41 * 256, with_mtp.pool.unwrap().slots);

        // One complete layer union is 256 experts on 35B, so 255 slots refuse
        // and 256 admit.
        let mut tight = settings;
        tight.ssd_experts = Some(255 * stride);
        assert_eq!(
            Err(Error::ExpertPoolTooSmall),
            of_for_shape(small, false, &inventory, &tight)
        );
        tight.ssd_experts = Some(256 * stride);
        assert_eq!(
            256,
            of_for_shape(small, false, &inventory, &tight)
                .unwrap()
                .pool
                .unwrap()
                .slots
        );
        assert_eq!(
            Err(Error::ExpertPoolTooSmall),
            of_for_shape(flash, true, &inventory, &tight)
        );

        let old = of(&inventory, &settings).unwrap();
        let same = of_for_shape(flash, true, &inventory, &settings).unwrap();
        assert_eq!(49 * 512, same.pool.unwrap().slots);
        assert_eq!(old.ple, same.ple);
        assert_eq!(old.raw, same.raw);
        assert_eq!(old.pool.unwrap().slots, same.pool.unwrap().slots);
        assert_eq!(old.pool.unwrap().stride, same.pool.unwrap().stride);
        assert_eq!(old.extra, same.extra);
    }
}

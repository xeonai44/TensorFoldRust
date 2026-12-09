//! Byte accounting for one physical expert cache, its persistent map and
//! bounded PLE row staging.
//!
//! Port of `zig/src/core/fsr/plan.zig` (101 lines). Every product and sum is
//! checked, as upstream's `std.math` calls are; a refusal is a [`PlanError`].

use crate::fsr_arena::{Job, WORKER_STACK_BYTES};
use crate::fsr_cache::Slot;
use crate::fsr_reader::Span;
use std::mem::size_of;

/// One gibibyte, the budget's unit.
pub const GIB: u64 = 1 << 30;

/// The plan's refusals (upstream's inferred error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanError {
    InvalidPoolShape,
    InvalidExpertStride,
    ExpertPoolTooSmall,
    InvalidPoolCapacity,
    Overflow,
    BadExpertBudget,
    InvalidPleRecipe,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PlanError::InvalidPoolShape => "InvalidPoolShape",
            PlanError::InvalidExpertStride => "InvalidExpertStride",
            PlanError::ExpertPoolTooSmall => "ExpertPoolTooSmall",
            PlanError::InvalidPoolCapacity => "InvalidPoolCapacity",
            PlanError::Overflow => "Overflow",
            PlanError::BadExpertBudget => "BadExpertBudget",
            PlanError::InvalidPleRecipe => "InvalidPleRecipe",
        })
    }
}

impl std::error::Error for PlanError {}

/// One physical cache's sizing (upstream plan.zig:7 Pool).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pool {
    pub requested: u64,
    pub slots: usize,
    pub stride: u64,
    pub slabs: u64,
    pub metadata: u64,
    pub unused: u64,
}

impl Pool {
    /// The bytes the pool charges: its slabs and metadata (upstream
    /// plan.zig:14 charged).
    ///
    /// # Errors
    /// [`PlanError::Overflow`] when the charge does not fit a `u64`.
    pub fn charged(&self) -> Result<u64, PlanError> {
        self.slabs
            .checked_add(self.metadata)
            .ok_or(PlanError::Overflow)
    }
}

/// A gibibyte budget as bytes, refusing a non-finite, sub-byte or
/// unrepresentable value (upstream plan.zig:19 bytes).
///
/// # Errors
/// [`PlanError::BadExpertBudget`] outside `1 .. 2^63`.
pub fn bytes(gib: f64) -> Result<u64, PlanError> {
    let value = gib * GIB as f64;
    if !value.is_finite() || value < 1.0 || value >= (1u64 << 63) as f64 {
        return Err(PlanError::BadExpertBudget);
    }
    Ok(value as u64)
}

/// The cache plan for the nine stored components (upstream plan.zig:26 pool).
///
/// # Errors
/// As [`pool_of`].
pub fn pool(
    requested: u64,
    parts: [u64; 9],
    keys: usize,
    max_union: usize,
) -> Result<Pool, PlanError> {
    pool_of(requested, parts, keys, max_union)
}

/// Every component uses its largest admitted expert stride, preserving mixed
/// stored widths without conversion (upstream plan.zig:31 poolOf).
///
/// # Errors
/// A zero key or union count (or a union wider than the keys) is
/// [`PlanError::InvalidPoolShape`]; a zero, over-`u32` or misaligned
/// component is [`PlanError::InvalidExpertStride`]; fewer slots than the
/// union needs is [`PlanError::ExpertPoolTooSmall`]; more than `i32::MAX`
/// slots is [`PlanError::InvalidPoolCapacity`]; and any unchecked product or
/// sum is [`PlanError::Overflow`].
pub fn pool_of<const N: usize>(
    requested: u64,
    parts: [u64; N],
    keys: usize,
    max_union: usize,
) -> Result<Pool, PlanError> {
    // upstream plan.zig:32 refuses at compile time
    const {
        assert!(N > 0, "an expert needs at least one stored component");
    }
    if keys == 0 || max_union == 0 || max_union > keys {
        return Err(PlanError::InvalidPoolShape);
    }
    let mut stride: u64 = 0;
    for (i, n) in parts.into_iter().enumerate() {
        let divisor = if i % 3 == 0 { 4 } else { 2 };
        // Catalogs validate stored-view alignment; the nine-component entry
        // retains its affine stride checks (plan.zig:36).
        if n == 0 || n > u64::from(u32::MAX) || (N == 9 && n % divisor != 0) {
            return Err(PlanError::InvalidExpertStride);
        }
        stride = stride.checked_add(n).ok_or(PlanError::Overflow)?;
    }
    let slots = (requested / stride).min(keys as u64);
    if slots < max_union as u64 {
        return Err(PlanError::ExpertPoolTooSmall);
    }
    if slots > i32::MAX as u64 {
        return Err(PlanError::InvalidPoolCapacity);
    }
    let slabs = slots.checked_mul(stride).ok_or(PlanError::Overflow)?;
    // CPU CLOCK slots and read tickets, the persistent CPU/GPU map, demand
    // bits and owner bookkeeping (plan.zig:43-47).
    let per_slot = (size_of::<Slot>() + size_of::<Job>() + size_of::<usize>()) as u64;
    let per_key = (N * (size_of::<Span>() + size_of::<u64>())
        + 2 * size_of::<i32>()
        + size_of::<bool>()
        + size_of::<u64>()) as u64;
    let descriptors = (keys as u64)
        .checked_mul(per_key)
        .ok_or(PlanError::Overflow)?;
    let metadata = slots
        .checked_mul(per_slot)
        .and_then(|n| n.checked_add(descriptors))
        .and_then(|n| n.checked_add(WORKER_STACK_BYTES as u64 + 4096))
        .ok_or(PlanError::Overflow)?;
    Ok(Pool {
        requested,
        slots: slots as usize,
        stride,
        slabs,
        metadata,
        unused: requested - slabs,
    })
}

/// The staged PLE rows' bytes (upstream plan.zig:51 pleRows).
///
/// # Errors
/// [`PlanError::InvalidPleRecipe`] for an empty count or width, bits outside
/// `2 ..= 8` (but 7), a zero group, a width not a whole number of groups, or
/// code bits not a multiple of 32; [`PlanError::Overflow`] on a checked
/// failure.
pub fn ple_rows(maximum: usize, width: usize, bits: usize, group: usize) -> Result<u64, PlanError> {
    if maximum == 0
        || width == 0
        || !(2..=8).contains(&bits)
        || bits == 7
        || group == 0
        || width % group != 0
    {
        return Err(PlanError::InvalidPleRecipe);
    }
    let code_bits = (width as u64)
        .checked_mul(bits as u64)
        .ok_or(PlanError::Overflow)?;
    if code_bits % 32 != 0 {
        return Err(PlanError::InvalidPleRecipe);
    }
    let scales = ((width / group) as u64)
        .checked_mul(4)
        .ok_or(PlanError::Overflow)?;
    let row = (code_bits / 8)
        .checked_add(scales)
        .ok_or(PlanError::Overflow)?;
    // Three raw component slabs, dedup IDs, inverse indices and the immutable
    // GPU lookup IDs (plan.zig:57).
    (maximum as u64)
        .checked_mul(row.checked_add(12).ok_or(PlanError::Overflow)?)
        .ok_or(PlanError::Overflow)
}

/// Cold components leave the resident charge only when their loader path is
/// replaced by bounded storage (upstream plan.zig:62 resident).
///
/// # Errors
/// [`PlanError::Overflow`] when a subtraction underflows or a sum does not
/// fit.
pub fn resident(
    raw: u64,
    routed: u64,
    ple: u64,
    expert: Option<Pool>,
    ple_stage: Option<u64>,
) -> Result<u64, PlanError> {
    let mut out = raw;
    if let Some(pool) = expert {
        out = out.checked_sub(routed).ok_or(PlanError::Overflow)?;
        out = out
            .checked_add(pool.charged()?)
            .ok_or(PlanError::Overflow)?;
    }
    if let Some(stage) = ple_stage {
        out = out.checked_sub(ple).ok_or(PlanError::Overflow)?;
        out = out.checked_add(stage).ok_or(PlanError::Overflow)?;
    }
    Ok(out)
}

/// Forecast tickets itemized within the caller's reserved owner allowance,
/// outside the legacy plan receipt (upstream plan.zig:99 forecastJobs).
///
/// # Errors
/// [`PlanError::Overflow`] when the product does not fit.
pub fn forecast_jobs<const N: usize>(slots: usize) -> Result<u64, PlanError> {
    // N is upstream's ArenaOf component count; the port's Job is not
    // parameterized by it.
    (slots as u64)
        .checked_mul(size_of::<Job>() as u64)
        .ok_or(PlanError::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk (plan.zig:75).
    #[test]
    fn the_plan_spends_available_slots_and_charges_the_native_storage_path() {
        let parts: [u64; 9] = [4; 9];
        let p = pool(4 * 36 + 7, parts, 16, 4).unwrap();
        assert_eq!(p.slots, 4);
        assert_eq!(p.slabs, 144);
        assert_eq!(p.unused, 7);
        assert!(p.metadata >= 16 * (9 * size_of::<Span>() as u64 + 5));
        let mut unaligned = parts;
        unaligned[0] = 6;
        assert_eq!(
            pool(1024, unaligned, 16, 4),
            Err(PlanError::InvalidExpertStride)
        );
        let q = pool(8 * 36, parts, 16, 4).unwrap();
        assert_eq!(q.slots, 8);
        assert_eq!(
            pool(3 * 36, parts, 16, 4),
            Err(PlanError::ExpertPoolTooSmall)
        );
        assert_eq!(resident(1000, 800, 100, None, None).unwrap(), 1000);
        assert_eq!(
            resident(1000, 800, 100, Some(p), Some(64)).unwrap(),
            100 + p.charged().unwrap() + 64
        );
        assert_eq!(resident(10, 20, 0, Some(p), None), Err(PlanError::Overflow));
        assert_eq!(bytes(f64::NAN), Err(PlanError::BadExpertBudget));
        assert_eq!(bytes(0.0), Err(PlanError::BadExpertBudget));
        assert_eq!(bytes(0.5).unwrap(), GIB / 2);
        assert_eq!(ple_rows(1, 160, 6, 32).unwrap(), 152);
        assert_eq!(ple_rows(1, 160, 7, 32), Err(PlanError::InvalidPleRecipe));
        assert_eq!(forecast_jobs::<9>(4).unwrap(), 4 * size_of::<Job>() as u64);
    }
}

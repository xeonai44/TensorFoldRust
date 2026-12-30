//! DeepSeek V4.1 Metal's bounded SSD routed-expert residency budget: exact
//! routed-expert byte strides and the unified-memory admission plan.
//!
//! Port of the host half of `zig/src/families/deepseek_v41/metal/fsr.zig`
//! (`components` `:14`, `Budget` `:16`, `expertStrides` `:37`, `planBudget`
//! `:48` and the inline walk `:329`). The pool accounting reuses core's
//! ported `fsr_plan::pool_of`; `Source`, `Arena`, `Pool` and its Metal
//! buffers/forecasts stay device/file-bound gaps.

use tensorfold_core::fsr_plan::{self, PlanError, Pool};

use crate::config::Config;

/// Six stored MXFP4 tensors per routed expert: w1p, w1s, w3p, w3s, w2p, w2s.
///
/// Upstream: `metal/fsr.zig:14  pub const components`.
pub const COMPONENTS: usize = 6;

/// The budget plan's refusals (upstream's inferred error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    Overflow,
    ExpertPoolTooSmall,
    MemoryCeilingExceeded,
    Plan(PlanError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadConfig => f.write_str("BadConfig"),
            Error::Overflow => f.write_str("Overflow"),
            Error::ExpertPoolTooSmall => f.write_str("ExpertPoolTooSmall"),
            Error::MemoryCeilingExceeded => f.write_str("MemoryCeilingExceeded"),
            Error::Plan(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<PlanError> for Error {
    fn from(e: PlanError) -> Self {
        match e {
            PlanError::ExpertPoolTooSmall => Error::ExpertPoolTooSmall,
            PlanError::Overflow => Error::Overflow,
            other => Error::Plan(other),
        }
    }
}

fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}

fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

/// The unified-memory admission plan.
///
/// Upstream: `metal/fsr.zig:16  pub const Budget`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Budget {
    pub routed_bytes: u64,
    pub resident_base_bytes: u64,
    pub engram_bytes: u64,
    pub kv_bytes: u64,
    pub scratch_bytes: u64,
    pub pool: Pool,
    pub total_bytes: u64,
}

/// Exact byte sizes of one routed MXFP4 expert's six tensors (w1p, w1s, w3p,
/// w3s, w2p, w2s).
///
/// Upstream: `metal/fsr.zig:37  pub fn expertStrides`.
#[must_use]
pub fn expert_strides(c: &Config) -> [u64; COMPONENTS] {
    let h = u64::from(c.hidden);
    let w = u64::from(c.expert_width);
    let w_code = w * (h / 2);
    let w_scale = w * (h / 32);
    let d_code = h * (w / 2);
    let d_scale = h * (w / 32);
    [w_code, w_scale, w_code, w_scale, d_code, d_scale]
}

/// Computes exact unified-memory admission for DeepSeek V4.1 Metal under a
/// hard memory ceiling.
///
/// Upstream: `metal/fsr.zig:48  pub fn planBudget`.
///
/// # Errors
/// [`Error::BadConfig`] for a zero/misaligned routed shape, [`Error::Overflow`]
/// on an unchecked product or sum, [`Error::ExpertPoolTooSmall`] when the SSD
/// pool cannot hold the union, and [`Error::MemoryCeilingExceeded`] when the
/// total passes `ceiling_bytes`.
pub fn plan_budget(
    c: &Config,
    ssd_experts_bytes: u64,
    context_tokens: u64,
    engram_on_ssd: bool,
    ceiling_bytes: u64,
    max_union: u32,
) -> Result<Budget, Error> {
    if c.layers == 0 || c.experts == 0 || c.hidden == 0 || c.expert_width == 0 {
        return Err(Error::BadConfig);
    }
    if c.hidden % 32 != 0 || c.expert_width % 32 != 0 {
        return Err(Error::BadConfig);
    }
    let strides = expert_strides(c);
    let mut per_expert: u64 = 0;
    for s in strides {
        per_expert = add(per_expert, s)?;
    }
    let total_keys_u64 = mul(u64::from(c.layers), u64::from(c.experts))?;
    let total_keys = usize::try_from(total_keys_u64).map_err(|_| Error::Overflow)?;
    let routed_bytes = mul(total_keys_u64, per_expert)?;
    let pool = fsr_plan::pool_of::<COMPONENTS>(
        ssd_experts_bytes,
        strides,
        total_keys,
        max_union as usize,
    )?;

    // Non-routed resident weights: FP8 attention, FP8 shared expert, BF16 embed/head and norms.
    let h = u64::from(c.hidden);
    let w = u64::from(c.expert_width);
    let q_dim = mul(u64::from(c.heads), u64::from(c.head_dim))?;
    let o_dim = mul(u64::from(c.o_groups), u64::from(c.o_lora))?;
    let per_layer_fp8 = add(
        add(
            add(
                add(
                    add(mul(h, u64::from(c.q_lora))?, mul(h, u64::from(c.head_dim))?)?,
                    mul(u64::from(c.q_lora), q_dim)?,
                )?,
                mul(q_dim / u64::from(c.o_groups), o_dim)?,
            )?,
            mul(o_dim, h)?,
        )?,
        mul(3, mul(h, w)?)?,
    )?;
    let per_layer_resident = add(
        add(per_layer_fp8, per_layer_fp8 / 1024)?,
        mul(8, mul(h, 2)?)?,
    )?;
    let top_bytes = mul(2, mul(u64::from(c.vocab), mul(h, 2)?)?)?;
    let resident_base = add(top_bytes, mul(u64::from(c.layers), per_layer_resident)?)?;

    // Engram tables on SSD keep only bounded per-batch staging (~32 MiB); resident holds full FP8 tables.
    let mut engram_bytes: u64 = 0;
    if engram_on_ssd {
        engram_bytes = 32 << 20;
    } else {
        for &rows in c.engram_rows.items() {
            engram_bytes = add(engram_bytes, mul(rows, u64::from(c.engram_head_dim))?)?;
        }
    }

    // KV cache (4 KV sources + 8 index sources + sliding window) + fixed Metal scratch (~512 MiB).
    let kv_sources = u64::from(c.kv_sources.len() as u32).max(1);
    let idx_sources = c.index_sources.len() as u64;
    let kv_per_tok = add(
        mul(kv_sources, mul(u64::from(c.head_dim), 2)?)?,
        mul(idx_sources, mul(u64::from(c.index_dim), 2)?)?,
    )?;
    let kv_bytes = mul(context_tokens, kv_per_tok)?;
    let scratch_bytes: u64 = 512 << 20;

    let pool_bytes = pool.charged()?;
    let total = add(
        add(resident_base, pool_bytes)?,
        add(engram_bytes, add(kv_bytes, scratch_bytes)?)?,
    )?;
    if total > ceiling_bytes {
        return Err(Error::MemoryCeilingExceeded);
    }
    Ok(Budget {
        routed_bytes,
        resident_base_bytes: resident_base,
        engram_bytes,
        kv_bytes,
        scratch_bytes,
        pool,
        total_bytes: total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Format;

    /// Mirrors `metal/fsr.zig:329` "dsv41 metal fsr: 32 GiB unified-memory
    /// budget fits SSD experts and enforces hard caps".
    #[test]
    fn metal_fsr_32gib_unified_memory_budget_fits_ssd_experts_and_enforces_hard_caps() {
        let gib: u64 = 1 << 30;
        let c = Config {
            format: Format::ReleaseFp8,
            ..Config::default()
        };
        let strides = expert_strides(&c);
        assert_eq!(strides[0], 2304 * 2560);
        assert_eq!(strides[1], 2304 * 160);
        assert_eq!(strides[4], 5120 * 1152);
        assert_eq!(strides[5], 5120 * 72);

        // 32 GiB Mac Metal ceiling (~22.4 GiB): 4 GiB SSD pool + Engram on SSD fits cleanly at 64K context.
        let ceiling: u64 = (224 * gib) / 10;
        let b = plan_budget(&c, 4 * gib, 65536, true, ceiling, 96).expect("budget");
        assert!(b.routed_bytes > 200 * gib);
        assert!(b.pool.slots >= 96);
        assert!(b.total_bytes <= ceiling);

        // Enforces caps at load: undersized pool refuses, and keeping Engram resident refuses 32 GiB ceiling.
        assert_eq!(
            plan_budget(&c, 64 << 20, 65536, true, ceiling, 96).unwrap_err(),
            Error::ExpertPoolTooSmall
        );
        assert_eq!(
            plan_budget(&c, 4 * gib, 65536, false, ceiling, 96).unwrap_err(),
            Error::MemoryCeilingExceeded
        );
        assert_eq!(
            plan_budget(&c, 16 * gib, 65536, true, ceiling, 96).unwrap_err(),
            Error::MemoryCeilingExceeded
        );
    }
}

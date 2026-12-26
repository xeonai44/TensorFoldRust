//! The published Qwen4 35B's 16-key/32-value GDN with one recorded state
//! snapshot per token.
//!
//! Port of `zig/src/families/qwen4/vulkan_gdn.zig` (207 lines) — the host
//! constants, geometry gate, push-constant layout and views. The Vulkan
//! pipelines, scratch allocation and per-row launches stay with the Vulkan
//! device tranche.

use crate::config::{Config, Gate};
use crate::cuda_gdn;

/// Upstream vulkan_gdn.zig:12-19 constants.
pub const KEYS: usize = 16;
pub const VALUES: usize = 32;
pub const DIM: usize = 128;
pub const WIDTH: usize = VALUES * DIM;
pub const CONV_WIDTH: usize = (KEYS * 2 + VALUES) * DIM;
pub const PROJECTION_WIDTH: usize = CONV_WIDTH + VALUES * (DIM + 2);
pub const SCRATCH_BYTES: [usize; 3] = [3 * WIDTH * 4, 2 * VALUES * 4, WIDTH * 2];
pub const DEVICE_BYTES: usize =
    SCRATCH_BYTES[0] + SCRATCH_BYTES[1] + SCRATCH_BYTES[2];

/// The three compiled shader images (upstream vulkan_gdn.zig:21 Shaders).
pub struct Shaders<'a> {
    pub prepare: &'a [u8],
    pub recurrence: &'a [u8],
    pub output: &'a [u8],
}

/// The GDN refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VulkanGdnError {
    Qwen4VulkanGdnGeometry,
    Qwen4VulkanGdnBudget,
    Qwen4GdnBuffer,
    Qwen4GdnShape,
    Qwen4LayerKind,
    Qwen4NormNotPrepared,
    BadWorkgroup,
}

impl std::fmt::Display for VulkanGdnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VulkanGdnError::Qwen4VulkanGdnGeometry => "Qwen4VulkanGdnGeometry",
            VulkanGdnError::Qwen4VulkanGdnBudget => "Qwen4VulkanGdnBudget",
            VulkanGdnError::Qwen4GdnBuffer => "Qwen4GdnBuffer",
            VulkanGdnError::Qwen4GdnShape => "Qwen4GdnShape",
            VulkanGdnError::Qwen4LayerKind => "Qwen4LayerKind",
            VulkanGdnError::Qwen4NormNotPrepared => "Qwen4NormNotPrepared",
            VulkanGdnError::BadWorkgroup => "BadWorkgroup",
        })
    }
}

impl std::error::Error for VulkanGdnError {}

/// The GDN push constants (upstream vulkan_gdn.zig:27 Push).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Push {
    pub row: u32,
    pub flags: u32,
    pub eps: f32,
    pub at: [u32; 7],
}

impl Default for Push {
    fn default() -> Push {
        Push {
            row: 0,
            flags: 0,
            eps: 0.0,
            at: [0; 7],
        }
    }
}

impl Push {
    /// upstream vulkan_gdn.zig:33 init.
    pub fn init(c: &Config, conv_bf16: bool, norm_mid_bf16: bool) -> Push {
        Push {
            flags: u32::from(conv_bf16)
                | (u32::from(norm_mid_bf16) << 1)
                | (u32::from(c.gate == Gate::Sigmoid) << 2),
            eps: c.eps,
            ..Push::default()
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<Push>() == 40);
    assert!(std::mem::offset_of!(Push, at) == 12);
};

/// The published 16/32/128/conv-4 geometry (upstream vulkan_gdn.zig:43
/// geometry).
pub fn geometry(c: &Config) -> Result<(), VulkanGdnError> {
    if c.key_heads != KEYS
        || c.value_heads != VALUES
        || c.key_dim != DIM
        || c.value_dim != DIM
        || c.conv != 4
    {
        return Err(VulkanGdnError::Qwen4VulkanGdnGeometry);
    }
    Ok(())
}

/// The once-per-call plan: geometry, budget, and the three scratch windows
/// (upstream vulkan_gdn.zig:81 init's host checks).
pub fn plan(c: &Config, budget: u64) -> Result<[usize; 3], VulkanGdnError> {
    geometry(c)?;
    if budget < DEVICE_BYTES as u64 {
        return Err(VulkanGdnError::Qwen4VulkanGdnBudget);
    }
    Ok(SCRATCH_BYTES)
}

/// The per-call push and recurrence sizes for the admitted geometry
/// (upstream vulkan_gdn.zig:127 delta's host checks).
pub fn call_params(
    c: &Config,
    rows: usize,
    row_stride: usize,
    conv_bf16: bool,
    norm_mid_bf16: bool,
) -> Result<(Push, cuda_gdn::Params, cuda_gdn::Sizes), VulkanGdnError> {
    geometry(c)?;
    let push = Push::init(c, conv_bf16, norm_mid_bf16);
    let p = cuda_gdn::Params {
        rows,
        keys: KEYS,
        values: VALUES,
        eps: push.eps,
        gate: if c.gate == Gate::Sigmoid {
            cuda_gdn::Gate::Sigmoid
        } else {
            cuda_gdn::Gate::Silu
        },
        weight_flags: cuda_gdn::weight_flags(conv_bf16, norm_mid_bf16),
        row_stride,
    };
    let z = cuda_gdn::sizes(p).map_err(|_| VulkanGdnError::Qwen4GdnShape)?;
    Ok((push, p, z))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fields::Problem;

    fn config() -> Config {
        let mut c = crate::config::parse(
            include_bytes!("../tests/fixtures/tiny-dense.json"),
            &mut Problem::new(),
        )
        .expect("the tiny fixture admits");
        c.key_heads = 16;
        c.value_heads = 32;
        c.key_dim = 128;
        c.value_dim = 128;
        c.conv = 4;
        c.gate = Gate::Sigmoid;
        c.eps = 1e-6;
        c
    }

    /// upstream vulkan_gdn.zig:187's test.
    #[test]
    fn qwen4_ultra_vulkan_gdn_uses_the_packed_16_32_projections_and_independently_bounded_frames() {
        let mut c = config();
        geometry(&c).expect("published geometry admits");
        let p = Push::init(&c, true, true);
        assert_eq!(p.flags, 7);
        assert_eq!(std::mem::size_of::<Push>(), 40);
        assert_eq!(std::mem::offset_of!(Push, at), 12);
        let plan = cuda_gdn::sizes(cuda_gdn::Params {
            rows: 8,
            keys: KEYS,
            values: VALUES,
            eps: c.eps,
            row_stride: 32 * 1024 * 1024,
            ..cuda_gdn::Params::default()
        })
        .expect("sizes");
        assert_eq!(plan.projection, 12352 * 2 * 8);
        assert_eq!(plan.state, 2 * 1024 * 1024);
        assert_eq!(plan.snapshots, (7 * 32 + 2) * 1024 * 1024);
        c.value_heads = 16;
        assert_eq!(
            geometry(&c),
            Err(VulkanGdnError::Qwen4VulkanGdnGeometry)
        );
    }

    /// Port-added: the budget gate and the GDN launch's parameters.
    #[test]
    fn the_budget_gate_and_call_params_match_the_geometry() {
        let c = config();
        assert_eq!(plan(&c, DEVICE_BYTES as u64 - 1), Err(VulkanGdnError::Qwen4VulkanGdnBudget));
        assert_eq!(plan(&c, DEVICE_BYTES as u64), Ok(SCRATCH_BYTES));
        let (push, params, sizes) = call_params(&c, 8, 0, true, true).expect("params");
        assert_eq!(push.flags, 7);
        assert_eq!(params.keys, 16);
        assert_eq!(params.values, 32);
        assert_eq!(sizes.output, 8 * 32 * 256);
    }
}

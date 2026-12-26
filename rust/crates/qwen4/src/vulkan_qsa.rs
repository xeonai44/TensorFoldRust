//! Indexed attention for the published Qwen4 35B text geometry and
//! token-major prefix state.
//!
//! Port of `zig/src/families/qwen4/vulkan_qsa.zig` (200 lines) — the host
//! geometry, op descriptions, push layout and call plan. The Vulkan pipelines
//! and dispatches stay with the Vulkan device tranche.

use crate::attention_plan::Plan;
use crate::config::Config;
use crate::cuda_attention::{AttentionError, Call, Geometry};
use crate::fields::{Problem, UnsupportedQwen4};

/// The published text geometry (upstream vulkan_qsa.zig:14).
pub const GEOMETRY: Geometry = Geometry {
    heads: 16,
    kv: 2,
    index_heads: 4,
    index_dim: 128,
    rotary: 64,
    ratio: 4,
    top: 512,
};

/// Upstream vulkan_qsa.zig:15-19 constants.
pub const PARTS: usize = 16;
pub const HEAD_DIM: usize = 256;
pub const HIDDEN: usize = GEOMETRY.heads * HEAD_DIM;
pub const IDS_WIDTH: usize = GEOMETRY.top * GEOMETRY.ratio + GEOMETRY.ratio;
pub const ROPE_BYTES: usize = GEOMETRY.rotary * 2;

/// The six indexed-attention stages (upstream vulkan_qsa.zig:21 Op).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Prepare,
    Pool,
    Score,
    Select,
    Parts,
    Merge,
}

impl Op {
    pub const ALL: [Op; 6] = [
        Op::Prepare,
        Op::Pool,
        Op::Score,
        Op::Select,
        Op::Parts,
        Op::Merge,
    ];

    pub fn index(self) -> usize {
        match self {
            Op::Prepare => 0,
            Op::Pool => 1,
            Op::Score => 2,
            Op::Select => 3,
            Op::Parts => 4,
            Op::Merge => 5,
        }
    }
}

/// A stage's descriptor: workgroup size, binding count, write mask
/// (upstream vulkan_qsa.zig:24 descriptions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Description {
    pub local_size: u32,
    pub bindings: u32,
    pub writes: u32,
}

pub const DESCRIPTIONS: [Description; 6] = [
    Description {
        local_size: 256,
        bindings: 10,
        writes: 0b1111100000,
    },
    Description {
        local_size: 128,
        bindings: 4,
        writes: 0b1000,
    },
    Description {
        local_size: 256,
        bindings: 3,
        writes: 0b100,
    },
    Description {
        local_size: 256,
        bindings: 2,
        writes: 0b10,
    },
    Description {
        local_size: 256,
        bindings: 6,
        writes: 0b110000,
    },
    Description {
        local_size: 256,
        bindings: 4,
        writes: 0b1000,
    },
];

/// The six compiled shader images (upstream vulkan_qsa.zig:22 Shaders).
pub struct Shaders<'a> {
    pub prepare: &'a [u8],
    pub pool: &'a [u8],
    pub score: &'a [u8],
    pub select: &'a [u8],
    pub parts: &'a [u8],
    pub merge: &'a [u8],
}

/// The QSA refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VulkanQsaError {
    Attention(AttentionError),
    Qwen4AttentionBuffer,
    Qwen4LayerKind,
    Qwen4NormNotPrepared,
    Qwen4AttentionShape,
    MissingFeature,
    BadWorkgroup,
}

impl std::fmt::Display for VulkanQsaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VulkanQsaError::Attention(e) => write!(f, "{e}"),
            VulkanQsaError::Qwen4AttentionBuffer => f.write_str("Qwen4AttentionBuffer"),
            VulkanQsaError::Qwen4LayerKind => f.write_str("Qwen4LayerKind"),
            VulkanQsaError::Qwen4NormNotPrepared => f.write_str("Qwen4NormNotPrepared"),
            VulkanQsaError::Qwen4AttentionShape => f.write_str("Qwen4AttentionShape"),
            VulkanQsaError::MissingFeature => f.write_str("MissingFeature"),
            VulkanQsaError::BadWorkgroup => f.write_str("BadWorkgroup"),
        }
    }
}

impl std::error::Error for VulkanQsaError {}

/// The QSA push constants (upstream vulkan_qsa.zig:33 Push).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Push {
    pub start: u32,
    pub flags: u32,
    pub score_stride: u32,
    pub eps: f32,
    pub at: [u32; 10],
}

impl Default for Push {
    fn default() -> Push {
        Push {
            start: 0,
            flags: 0,
            score_stride: 0,
            eps: 0.0,
            at: [0; 10],
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<Push>() == 56);
    assert!(std::mem::offset_of!(Push, at) == 16);
};

/// The published geometry gate (upstream vulkan_qsa.zig:41 geometry).
pub fn geometry(c: &Config, p: &mut Problem) -> Result<(), UnsupportedQwen4> {
    let actual = Geometry::of(c, p)?;
    if actual != GEOMETRY {
        return Err(p.reject("Vulkan Qwen4 indexed attention geometry"));
    }
    Ok(())
}

/// The push constants derived from a row plan (upstream vulkan_qsa.zig:126
/// indexed's host setup).
pub fn call_push(
    g: Geometry,
    plan: &Plan,
    round_gate: bool,
    eps: f32,
) -> Result<Push, VulkanQsaError> {
    if g.top == 0 || plan.rows == 0 || plan.rows > 128 {
        return Err(VulkanQsaError::Qwen4AttentionShape);
    }
    let end = plan.ends[plan.rows - 1] as usize;
    let complete = end / g.ratio;
    let start = u32::try_from(plan.start)
        .map_err(|_| VulkanQsaError::Qwen4AttentionShape)?;
    let score_stride = u32::try_from(complete.max(1))
        .map_err(|_| VulkanQsaError::Qwen4AttentionShape)?;
    Ok(Push {
        start,
        flags: u32::from(round_gate),
        score_stride,
        eps,
        at: [0; 10],
    })
}

/// The plan for one indexed call over the published geometry (host half of
/// upstream vulkan_qsa.zig:126).
pub fn plan_call(start: usize, rows: usize, capacity: usize, eps: f32) -> Result<Plan, VulkanQsaError> {
    Plan::init(
        GEOMETRY,
        Call {
            rows,
            start,
            capacity,
            eps,
            gate: false,
        },
    )
    .map_err(VulkanQsaError::Attention)
}

/// The op's workgroups for a call: `rows`, `complete` and whether the
/// selector runs (upstream vulkan_qsa.zig:159-186).
pub fn dispatch_groups(
    plan: &Plan,
    rows: usize,
    complete: usize,
) -> Result<[(Op, [u32; 3]); 6], VulkanQsaError> {
    let rows_u32 = u32::try_from(rows).map_err(|_| VulkanQsaError::Qwen4AttentionShape)?;
    let pool = u32::try_from(plan.pool_count)
        .map_err(|_| VulkanQsaError::Qwen4AttentionShape)?;
    let stride = u32::try_from(complete.max(1))
        .map_err(|_| VulkanQsaError::Qwen4AttentionShape)?;
    Ok([
        (
            Op::Prepare,
            [
                (GEOMETRY.heads + GEOMETRY.kv + GEOMETRY.index_heads + 1) as u32,
                rows_u32,
                1,
            ],
        ),
        (Op::Pool, [pool, 1, 1]),
        (Op::Score, [stride.div_ceil(8), rows_u32, 1]),
        (Op::Select, [1, rows_u32, 1]),
        (Op::Parts, [GEOMETRY.heads as u32, rows_u32, PARTS as u32]),
        (Op::Merge, [GEOMETRY.heads as u32, rows_u32, 1]),
    ])
}

/// Whether the selector runs for a completed block count (upstream
/// vulkan_qsa.zig:179).
pub fn select_runs(complete: usize) -> bool {
    complete > GEOMETRY.top
}

/// The scratch element counts for a call's rows (upstream
/// vulkan_qsa.zig:145-149).
pub fn scratch_dimensions(rows: usize) -> Result<[usize; 5], VulkanQsaError> {
    if rows == 0 || rows > 128 {
        return Err(VulkanQsaError::Qwen4AttentionShape);
    }
    Ok([
        rows * HIDDEN,
        rows * GEOMETRY.index_heads * GEOMETRY.index_dim,
        rows * IDS_WIDTH,
        rows * GEOMETRY.heads * HEAD_DIM * PARTS,
        rows * GEOMETRY.heads * PARTS * 2,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// upstream vulkan_qsa.zig:190's test.
    #[test]
    fn qwen4_ultra_vulkan_qsa_respects_the_first_sparse_row_and_the_incomplete_block_tail() {
        let plan = Plan::init(
            GEOMETRY,
            Call {
                rows: 7,
                start: 2047,
                capacity: 8192,
                eps: 1e-6,
                gate: true,
            },
        )
        .expect("plan");
        assert_eq!(plan.first_pool, 511);
        assert_eq!(plan.pool_count, 2);
        assert_eq!(&plan.sparse[..7], &[0, 0, 0, 0, 1, 1, 1]);
        assert_eq!(&plan.keys[..7], &[2048, 2049, 2050, 2051, 2048, 2049, 2050]);
        assert_eq!(GEOMETRY.projection_width(), 9856);
        assert_eq!(std::mem::size_of::<Push>(), 56);
        assert_eq!(std::mem::offset_of!(Push, at), 16);
    }

    /// Port-added: the push, groups and scratch sizes from the same plan.
    #[test]
    fn the_plan_derives_push_groups_and_scratch_sizes() {
        let plan = plan_call(2047, 7, 8192, 1e-6).unwrap();
        let push = call_push(GEOMETRY, &plan, true, 1e-6).unwrap();
        assert_eq!(push.start, 2047);
        assert_eq!(push.flags, 1);
        assert_eq!(push.score_stride, 513);
        assert!(!select_runs(513 / GEOMETRY.ratio));
        let groups = dispatch_groups(&plan, 7, 513).unwrap();
        assert_eq!(groups[0], (Op::Prepare, [23, 7, 1]));
        assert_eq!(groups[1], (Op::Pool, [2, 1, 1]));
        assert_eq!(groups[4], (Op::Parts, [16, 7, 16]));
        assert_eq!(scratch_dimensions(7).unwrap()[0], 7 * 4096);
        assert_eq!(DESCRIPTIONS[Op::Prepare.index()].bindings, 10);
    }
}

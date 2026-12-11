//! Host-only launch plans, ABI structs and helpers for fused DFlash2 Q4
//! linears and ops.
//!
//! Port of `zig/src/families/inkling2/dflash2_fuse_plan.zig` (242 lines).

pub const MAX_BATCH_ROWS: u32 = 64;
pub const MAX_ABSORB_SEGS: usize = 16;
pub const MAX_LAYERS: usize = 8;
pub const MAX_HIDDEN: u32 = 2304;
pub const MAX_KG: u32 = 144;
pub const TILE_COLS: u32 = 32;
pub const HEAD_NSG: u32 = 4;
pub const GROUP_SIZE: u32 = 64;

// The ABI structs: their field order and padding are the kernels'.

/// Upstream: `dflash2_fuse_plan.zig:13  pub const Q4WideArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q4WideArgs {
    pub rows: u32,
    pub stride: u32,
    pub n: u32,
    pub k: u32,
    pub kg: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:21  pub const Q4XsumArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q4XsumArgs {
    pub rows: u32,
    pub stride: u32,
    pub k: u32,
    pub kg: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:27  pub const EmbedNormArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EmbedNormArgs {
    pub rows: u32,
    pub width: u32,
    pub eps_emb: f32,
    pub eps_norm: f32,
}

/// Upstream: `dflash2_fuse_plan.zig:34  pub const EmbedFp8NormArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EmbedFp8NormArgs {
    pub rows: u32,
    pub width: u32,
    pub eps_emb: f32,
    pub eps_norm: f32,
    pub scale_stride: u32,
    pub scale_dtype: u32,
    pub scale_row_div: u32,
    pub pad: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:45  pub const Conv0XsumArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Conv0XsumArgs {
    pub rows: u32,
    pub width: u32,
    pub block: u32,
    pub groups: u32,
    pub xs_stride: u32,
    pub pad: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:53  pub const Conv1NormArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Conv1NormArgs {
    pub rows: u32,
    pub width: u32,
    pub block: u32,
    pub groups: u32,
    pub eps: f32,
    pub xs_stride: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:62  pub const SiluXsumArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SiluXsumArgs {
    pub rows: u32,
    pub width: u32,
    pub xs_stride: u32,
    pub pad: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:69  pub const MvecXsumArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MvecXsumArgs {
    pub rows: u32,
    pub heads: u32,
    pub topk: u32,
    pub xs_stride: u32,
    pub xs_row0: u32,
    pub pad: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:77  pub const MvecBatchXsumArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MvecBatchXsumArgs {
    pub rows: u32,
    pub heads: u32,
    pub max_blocks: u32,
    pub n_blocks: u32,
    pub xs_stride: u32,
    pub pad: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:85  pub const WalkSlot`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkSlot {
    pub row_base: u32,
    pub slots: u32,
    pub seq_off: u32,
    pub pad: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:92  pub const WalkBatchArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkBatchArgs {
    pub n_blocks: u32,
    pub rank: u32,
    pub top: u32,
    pub vocab: u32,
    pub ustride: u32,
    pub pad: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:100  pub const WalkSampleSlot`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WalkSampleSlot {
    pub row_base: u32,
    pub slots: u32,
    pub seq_off: u32,
    pub pos0: u32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub top_k: u32,
    pub flags: u32,
    pub inv_t: f32,
    pub top_p: f32,
    pub min_log: f32,
    pub alpha: f32,
}

/// Upstream: `dflash2_fuse_plan.zig:115  pub const WalkBatchSampleArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WalkBatchSampleArgs {
    pub n_blocks: u32,
    pub rank: u32,
    pub top: u32,
    pub vocab: u32,
    pub ustride: u32,
    pub softcap: f32,
}

/// Upstream: `dflash2_fuse_plan.zig:124  pub const AbsorbSeg`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AbsorbSeg {
    pub src_ptr: u64,
    pub row0: u32,
    pub rows: u32,
    pub pos0: u32,
    pub seg_idx: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:131  pub const GatherXsumArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GatherXsumArgs {
    pub rows: u32,
    pub width: u32,
    pub xs_stride: u32,
    pub n_segs: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:137  pub const Norm16XsumArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Norm16XsumArgs {
    pub rows: u32,
    pub width: u32,
    pub eps: f32,
    pub xs_stride: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:143  pub const CtxRow`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CtxRow {
    pub seg_idx: u32,
    pub pos: u32,
}

/// Upstream: `dflash2_fuse_plan.zig:148  pub const PrepCtxBatchArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PrepCtxBatchArgs {
    pub rows: u32,
    pub layers: u32,
    pub kv_heads: u32,
    pub stride: u32,
    pub ring: u32,
    pub pad: u32,
    pub eps: f32,
    pub theta: f32,
}

/// The Q4 linear kernel variants.
///
/// Upstream: `dflash2_fuse_plan.zig:157  pub const Q4LinearKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4LinearKind {
    Sk4R16,
    Sk4R32,
    Sk4R64,
    Sk8R16,
    Sk8R32,
    Sk8_8kbR16,
    Sk8_8kbR32,
    Sk8_8kbR64,
}

/// The Q4 head kernel variants.
///
/// Upstream: `dflash2_fuse_plan.zig:158  pub const Q4HeadKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4HeadKind {
    R16,
    R32,
    R64,
}

/// A chosen Q4 linear launch.
///
/// Upstream: `dflash2_fuse_plan.zig:160  pub const Q4Launch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4Launch {
    pub kind: Q4LinearKind,
    pub grid_x: u32,
    pub grid_y: u32,
    pub threads: u32,
}

/// A chosen Q4 head launch.
///
/// Upstream: `dflash2_fuse_plan.zig:161  pub const HeadLaunch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadLaunch {
    pub kind: Q4HeadKind,
    pub grid_x: u32,
    pub grid_y: u32,
    pub threads: u32,
}

/// Chooses the multi-row Q4 linear variant balancing weight reuse with 80-core
/// grid saturation.
///
/// Upstream: `dflash2_fuse_plan.zig:184  pub fn planLinear`.
pub fn plan_linear(n: u32, sk: u32, rows: u32) -> Option<Q4Launch> {
    plan_linear_with(n, sk, rows, false)
}

/// Chooses the multi-row Q4 linear variant; `q4_8kb` keeps SK=8 strictly
/// <= 8KB TG and adds single-read r64.
///
/// Upstream: `dflash2_fuse_plan.zig:189  pub fn planLinearWith`.
pub fn plan_linear_with(n: u32, sk: u32, rows: u32, q4_8kb: bool) -> Option<Q4Launch> {
    if rows == 0 || n == 0 || n % TILE_COLS != 0 {
        return None;
    }
    let tiles = n / TILE_COLS;
    if sk == 4 {
        if rows <= 16 {
            return Some(Q4Launch {
                kind: Q4LinearKind::Sk4R16,
                grid_x: tiles,
                grid_y: 1,
                threads: 128,
            });
        }
        if rows <= 32 || n < 4096 {
            return Some(Q4Launch {
                kind: Q4LinearKind::Sk4R32,
                grid_x: tiles,
                grid_y: rows.div_ceil(32),
                threads: 128,
            });
        }
        return Some(Q4Launch {
            kind: Q4LinearKind::Sk4R64,
            grid_x: tiles,
            grid_y: rows.div_ceil(64),
            threads: 128,
        });
    }
    if sk == 8 {
        if q4_8kb {
            if rows <= 16 {
                return Some(Q4Launch {
                    kind: Q4LinearKind::Sk8_8kbR16,
                    grid_x: tiles,
                    grid_y: 1,
                    threads: 256,
                });
            }
            if rows <= 32 {
                return Some(Q4Launch {
                    kind: Q4LinearKind::Sk8_8kbR32,
                    grid_x: tiles,
                    grid_y: 1,
                    threads: 256,
                });
            }
            return Some(Q4Launch {
                kind: Q4LinearKind::Sk8_8kbR64,
                grid_x: tiles,
                grid_y: rows.div_ceil(64),
                threads: 256,
            });
        }
        if rows <= 16 {
            return Some(Q4Launch {
                kind: Q4LinearKind::Sk8R16,
                grid_x: tiles,
                grid_y: 1,
                threads: 256,
            });
        }
        return Some(Q4Launch {
            kind: Q4LinearKind::Sk8R32,
            grid_x: tiles,
            grid_y: rows.div_ceil(32),
            threads: 256,
        });
    }
    None
}

/// Chooses the 4-SG zero-TG Q4 draft head variant for `rows` (1..64).
///
/// Upstream: `dflash2_fuse_plan.zig:210  pub fn planHead`.
pub fn plan_head(n_pad: u32, rows: u32) -> Option<HeadLaunch> {
    if rows == 0 || n_pad == 0 || n_pad % TILE_COLS != 0 {
        return None;
    }
    let groups = (n_pad / TILE_COLS).div_ceil(HEAD_NSG);
    if rows <= 16 {
        return Some(HeadLaunch {
            kind: Q4HeadKind::R16,
            grid_x: groups,
            grid_y: 1,
            threads: 128,
        });
    }
    if rows <= 32 {
        return Some(HeadLaunch {
            kind: Q4HeadKind::R32,
            grid_x: groups,
            grid_y: 1,
            threads: 128,
        });
    }
    Some(HeadLaunch {
        kind: Q4HeadKind::R64,
        grid_x: groups,
        grid_y: rows.div_ceil(64),
        threads: 128,
    })
}

/// The cross-stream scratch stride: rows aligned to 16.
///
/// Upstream: `dflash2_fuse_plan.zig:218  pub fn xsStride`.
pub fn xs_stride(rows: u32) -> u32 {
    debug_assert!(rows > 0 && rows <= MAX_BATCH_ROWS);
    rows.next_multiple_of(16)
}

/// The cross-stream scratch bytes.
///
/// Upstream: `dflash2_fuse_plan.zig:223  pub fn xsBufferBytes`.
pub fn xs_buffer_bytes() -> usize {
    MAX_KG as usize * MAX_BATCH_ROWS as usize * std::mem::size_of::<f32>()
}

/// Whether a hidden width is one this plan serves.
///
/// Upstream: `dflash2_fuse_plan.zig:227  pub fn supportedHidden`.
pub fn supported_hidden(hidden: u32) -> bool {
    hidden > 0 && hidden <= MAX_HIDDEN && hidden % GROUP_SIZE == 0
}

// The ABI sizes the kernels read; a layout change is a compile error
// (upstream's comptime block, dflash2_fuse_plan.zig:229).
const _: () = assert!(
    std::mem::size_of::<Q4WideArgs>() == 20 && std::mem::size_of::<Q4XsumArgs>() == 16,
    "DFlash2 Q4 wide ABI drift"
);
const _: () = assert!(
    std::mem::size_of::<EmbedNormArgs>() == 16 && std::mem::size_of::<EmbedFp8NormArgs>() == 32,
    "DFlash2 embed_norm ABI drift"
);
const _: () = assert!(
    std::mem::size_of::<Conv0XsumArgs>() == 24 && std::mem::size_of::<Conv1NormArgs>() == 24,
    "DFlash2 conv fuse ABI drift"
);
const _: () = assert!(
    std::mem::size_of::<SiluXsumArgs>() == 16
        && std::mem::size_of::<MvecXsumArgs>() == 24
        && std::mem::size_of::<MvecBatchXsumArgs>() == 24,
    "DFlash2 silu/mvec fuse ABI drift"
);
const _: () = assert!(
    std::mem::size_of::<WalkSlot>() == 16 && std::mem::size_of::<WalkBatchArgs>() == 24,
    "DFlash2 walk_batch ABI drift"
);
const _: () = assert!(
    std::mem::size_of::<WalkSampleSlot>() == 48 && std::mem::size_of::<WalkBatchSampleArgs>() == 24,
    "DFlash2 walk_batch_sample ABI drift"
);
const _: () = assert!(
    std::mem::size_of::<AbsorbSeg>() == 24
        && std::mem::size_of::<GatherXsumArgs>() == 16
        && std::mem::size_of::<Norm16XsumArgs>() == 16,
    "DFlash2 absorb fuse ABI drift"
);
const _: () = assert!(
    std::mem::size_of::<CtxRow>() == 8 && std::mem::size_of::<PrepCtxBatchArgs>() == 32,
    "DFlash2 prep_ctx ABI drift"
);

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for the planner; this one pins each variant's
    /// boundary and the refusals.
    #[test]
    fn the_linear_plan_picks_each_variant_at_its_boundary() {
        let plan = |n, sk, rows| plan_linear(n, sk, rows).expect("a plan");
        assert_eq!(plan(4096, 4, 16).kind, Q4LinearKind::Sk4R16);
        assert_eq!(plan(4096, 4, 16).grid_x, 128);
        assert_eq!(plan(4096, 4, 17).kind, Q4LinearKind::Sk4R32);
        assert_eq!(plan(2048, 4, 64).kind, Q4LinearKind::Sk4R32); // n < 4096 keeps r32
        let wide = plan(4096, 4, 64);
        assert_eq!(wide.kind, Q4LinearKind::Sk4R64);
        assert_eq!(wide.grid_y, 1);
        assert_eq!(plan(4096, 4, 65).grid_y, 2);
        assert_eq!(plan(4096, 8, 16).kind, Q4LinearKind::Sk8R16);
        assert_eq!(plan(4096, 8, 16).threads, 256);
        assert_eq!(plan(4096, 8, 17).kind, Q4LinearKind::Sk8R32);
        assert_eq!(plan(4096, 8, 33).grid_y, 2);
        assert_eq!(
            plan_linear_with(4096, 8, 16, true).expect("a plan").kind,
            Q4LinearKind::Sk8_8kbR16
        );
        assert_eq!(
            plan_linear_with(4096, 8, 32, true).expect("a plan").kind,
            Q4LinearKind::Sk8_8kbR32
        );
        assert_eq!(
            plan_linear_with(4096, 8, 33, true).expect("a plan").kind,
            Q4LinearKind::Sk8_8kbR64
        );
        for (n, sk, rows) in [(0, 4, 8), (4096, 4, 0), (4097, 4, 8), (4096, 5, 8)] {
            assert_eq!(plan_linear(n, sk, rows), None, "n={n} sk={sk} rows={rows}");
        }
    }

    /// Upstream has no walk for the head planner; this one pins the group math
    /// and the variants.
    #[test]
    fn the_head_plan_groups_by_four_and_picks_by_rows() {
        let h = plan_head(4096, 8).expect("a head");
        assert_eq!(h.kind, Q4HeadKind::R16);
        assert_eq!(h.grid_x, 32); // (128 tiles) / 4 simdgroups
        assert_eq!(h.threads, 128);
        assert_eq!(plan_head(4096, 17).expect("a head").kind, Q4HeadKind::R32);
        let r64 = plan_head(4096, 40).expect("a head");
        assert_eq!(r64.kind, Q4HeadKind::R64);
        assert_eq!(r64.grid_y, 1);
        assert_eq!(plan_head(4096, 65).expect("a head").grid_y, 2);
        assert_eq!(plan_head(0, 8), None);
        assert_eq!(plan_head(4096, 0), None);
        assert_eq!(plan_head(4095, 8), None);
    }

    /// Upstream has no walk for the helpers; this one pins the alignment,
    /// scratch size and hidden gate.
    #[test]
    fn the_helpers_align_scratch_and_gate_hidden() {
        assert_eq!(xs_stride(1), 16);
        assert_eq!(xs_stride(16), 16);
        assert_eq!(xs_stride(17), 32);
        assert_eq!(xs_stride(64), 64);
        assert_eq!(xs_buffer_bytes(), 144 * 64 * 4);
        assert!(supported_hidden(2304));
        assert!(!supported_hidden(2305));
        assert!(!supported_hidden(0));
        assert!(!supported_hidden(63));
    }
}

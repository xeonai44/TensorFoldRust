//! Host planning for the GB10 affine-4 grouped launches and the opt-in Qwen
//! prompt two-stage tile: selection, refusal gates, launch geometry, packed
//! arguments and the prompt kernel source checks.
//!
//! Host-safe port of `zig/src/cuda/affine4_kernels.zig` (`gemvMany`,
//! `verifyMany`, `wideMany`, `prompt`, `promptHalf`, `promptThreeStage`,
//! `promptStages2`, `promptTile`, `enablePromptStages2`,
//! `promptStages2Shape`), its recorded-driver walks
//! `zig/src/cuda/gemv_many_host_test.zig` (95 lines) and
//! `zig/src/cuda/prompt_stages2_host_test.zig` (147 lines). No driver is
//! opened: a plan returns the kernel choice, `Config` and packed `Args`, and
//! `dispatch` hands it to a caller-supplied launch closure. The loaded
//! `Function` handles, module resolution, occupancy queries through the real
//! driver and the actual `cuLaunchKernel`/`cuLaunchKernelEx` calls stay device
//! gaps.

use crate::Dim3;
use crate::launch::{Args, Config};
use crate::qlinear::{Affine4, GROUP_SMEM, GemvPart, PREFILL_SMEM, Part, Parts, split_k};

/// `verifyRows()`'s shared sizes. Upstream: `qlinear.zig:278`-`:280`.
pub const VERIFY_SMEM: u32 = 32640;
pub const VERIFY64_SMEM: u32 = 43008;
pub const VERIFY128_SMEM: u32 = 57600;
/// Upstream: `qlinear.zig:281`-`:282`.
pub const PREFILL22_SMEM: u32 = 41984;
pub const PREFILL2_SMEM: u32 = 41984;

/// The opt-in prompt symbols. Upstream: `qlinear.zig:238`-`:239`.
pub const PREFILL22_SYMBOL: &str = "_ZN14tf_qmm_prefill14prefill_kernelILi64ELi128ELi128ELi2ELi2ELi2ELb0EEEvPK13__nv_bfloat16PKjS3_S3_Pviiiiii";
pub const PREFILL2_SYMBOL: &str = "_ZN14tf_qmm_prefill14prefill_kernelILi64ELi128ELi128ELi2ELi4ELi2ELb0EEEvPK13__nv_bfloat16PKjS3_S3_Pviiiiii";

/// One projection of a shared input and its output. Upstream: `Out`
/// (affine4_kernels.zig:32).
#[derive(Clone, Copy)]
pub struct Out {
    pub q: Affine4,
    pub out: u64,
}

/// GB10 member-local persistent grids. Upstream: `GemvManyPart`/
/// `GemvManyParts` (qlinear.zig:260-261).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemvManyPart {
    pub p: GemvPart,
    pub first: std::ffi::c_int,
    pub blocks: std::ffi::c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemvManyParts {
    pub p: [GemvManyPart; 4],
    pub count: std::ffi::c_int,
}

const _: () = assert!(std::mem::size_of::<GemvManyPart>() == 56);
const _: () = assert!(std::mem::size_of::<GemvManyParts>() == 232);

const ZERO_GEMV_PART: GemvPart = GemvPart {
    w: 0,
    scales: 0,
    biases: 0,
    out: 0,
    n: 0,
    npad: 0,
    sk: 0,
    tiles: 0,
};

const ZERO_MANY_PART: GemvManyPart = GemvManyPart {
    p: ZERO_GEMV_PART,
    first: 0,
    blocks: 0,
};

const ZERO_PART: Part = Part {
    w: 0,
    scales: 0,
    biases: 0,
    out: 0,
    n: 0,
    npad: 0,
    sk: 0,
    tiles: 0,
    first: 0,
};

/// Why a host plan was refused before any launch. These are the upstream
/// error names (`WindowTooWide`, `TooManyParts`, `InputMismatch`,
/// `UnsupportedPromptStages2`, `PromptStages2RequiresGb10`,
/// `PromptStages2Occupancy`) plus `UnsupportedPath` for the non-PDL/segmented
/// paths this host slice does not plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostError {
    WindowTooWide,
    TooManyParts,
    InputMismatch,
    UnsupportedPromptStages2,
    PromptStages2RequiresGb10,
    PromptStages2Occupancy,
    UnsupportedPath,
}

impl std::fmt::Display for HostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HostError::WindowTooWide => "the window is too wide",
            HostError::TooManyParts => "too many parts",
            HostError::InputMismatch => "the inputs do not match",
            HostError::UnsupportedPromptStages2 => "unsupported prompt stages2",
            HostError::PromptStages2RequiresGb10 => "prompt stages2 requires GB10",
            HostError::PromptStages2Occupancy => "prompt stages2 occupancy",
            HostError::UnsupportedPath => "the host slice does not plan this path",
        })
    }
}

impl std::error::Error for HostError {}

/// The kernel a host plan selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanKernel {
    GemvMany,
    Verify,
    Verify64,
    Verify128,
    Prefill,
    Prefill22,
    Prefill2,
}

/// A host launch plan: the kernel choice, its configuration and packed
/// arguments, ready for `dispatch`.
pub struct LaunchPlan {
    pub kernel: PlanKernel,
    pub config: Config,
    pub args: Args,
}

impl LaunchPlan {
    /// Hand the plan to a caller-supplied launch closure. The closure stands
    /// for the driver launch; returning `NotReady` mirrors the injected
    /// failure.
    pub fn dispatch<F>(&self, launch: F) -> Result<(), crate::driver::Error>
    where
        F: FnOnce(&LaunchPlan) -> Result<(), crate::driver::Error>,
    {
        launch(self)
    }
}

/// The tile width and grid checks shared by the grouped plans.
fn check_out(o: &Out, first_k: usize, previous: &[Out]) -> Result<(), HostError> {
    if o.q.k == 0
        || o.q.k % 64 != 0
        || o.q.k != first_k
        || o.q.n == 0
        || o.q.npad < o.q.n
        || o.q.npad % 64 != 0
    {
        return Err(HostError::InputMismatch);
    }
    for prev in previous {
        if prev.out == o.out {
            return Err(HostError::InputMismatch);
        }
    }
    Ok(())
}

/// Upstream: `gemvMany` (affine4_kernels.zig:219) — one decode-sized PDL grid
/// over independent persistent member grids.
pub fn gemv_many_plan(
    pdl: bool,
    gemv_blocks: usize,
    x: u64,
    xs: u64,
    outs: &[Out],
    rows: usize,
) -> Result<LaunchPlan, HostError> {
    if !pdl || rows == 0 || rows > 16 {
        return Err(HostError::WindowTooWide);
    }
    if outs.len() < 2 || outs.len() > 4 {
        return Err(HostError::TooManyParts);
    }
    let mut parts = GemvManyParts {
        p: [ZERO_MANY_PART; 4],
        count: outs.len() as std::ffi::c_int,
    };
    let mut blocks: usize = 0;
    for (i, o) in outs.iter().enumerate() {
        check_out(o, outs[0].q.k, &outs[..i])?;
        let tiles = o.q.n.div_ceil(64);
        let local = tiles.min(gemv_blocks);
        if local == 0 {
            return Err(HostError::InputMismatch);
        }
        parts.p[i] = GemvManyPart {
            p: GemvPart {
                w: o.q.w,
                scales: o.q.s,
                biases: o.q.b,
                out: o.out,
                n: o.q.n as std::ffi::c_int,
                npad: o.q.npad as std::ffi::c_int,
                sk: split_k(o.q.n, o.q.k) as std::ffi::c_int,
                tiles: tiles as std::ffi::c_int,
            },
            first: blocks as std::ffi::c_int,
            blocks: local as std::ffi::c_int,
        };
        blocks += local;
    }
    let mut args = Args::new();
    args.add(x);
    args.add(xs);
    args.add(parts);
    for v in [rows, outs[0].q.k, outs[0].q.k] {
        args.add(v as std::ffi::c_int);
    }
    Ok(LaunchPlan {
        kernel: PlanKernel::GemvMany,
        config: Config {
            grid: Dim3 {
                x: blocks as u32,
                y: 1,
                z: 1,
            },
            block: Dim3 { x: 128, y: 1, z: 1 },
            shared: GROUP_SMEM,
            cluster: None,
            cluster_spread: false,
            pdl: true,
            cooperative: false,
        },
        args,
    })
}

/// Upstream: `wideMany` (affine4_kernels.zig:171) — the existing wide tile
/// with member-local splits within one common cluster width.
pub fn wide_many_plan(
    pdl: bool,
    verify_rows: usize,
    x: u64,
    xs: u64,
    outs: &[Out],
    rows: usize,
) -> Result<LaunchPlan, HostError> {
    if !pdl || rows <= 16 || rows > verify_rows {
        return Err(HostError::WindowTooWide);
    }
    if outs.len() < 2 || outs.len() > 4 {
        return Err(HostError::TooManyParts);
    }
    let mut width: usize = 1;
    for (i, o) in outs.iter().enumerate() {
        check_out(o, outs[0].q.k, &outs[..i])?;
        width = width.max(split_k(o.q.n, o.q.k));
    }
    let mut parts = Parts {
        p: [ZERO_PART; 4],
        count: outs.len() as std::ffi::c_int,
    };
    let mut clusters: usize = 0;
    for (i, o) in outs.iter().enumerate() {
        let sk = split_k(o.q.n, o.q.k);
        let tiles = o.q.n.div_ceil(64);
        let per = width / sk;
        parts.p[i] = Part {
            w: o.q.w,
            scales: o.q.s,
            biases: o.q.b,
            out: o.out,
            n: o.q.n as std::ffi::c_int,
            npad: o.q.npad as std::ffi::c_int,
            sk: sk as std::ffi::c_int,
            tiles: tiles as std::ffi::c_int,
            first: clusters as std::ffi::c_int,
        };
        clusters += tiles.div_ceil(per);
    }
    let mut args = Args::new();
    args.add(x);
    args.add(xs);
    args.add(parts);
    for v in [rows, outs[0].q.k, outs[0].q.k, 1, width] {
        args.add(v as std::ffi::c_int);
    }
    let (kernel, shared) = if rows <= 32 {
        (PlanKernel::Verify, VERIFY_SMEM)
    } else if rows <= 64 {
        (PlanKernel::Verify64, VERIFY64_SMEM)
    } else {
        (PlanKernel::Verify128, VERIFY128_SMEM)
    };
    Ok(LaunchPlan {
        kernel,
        config: Config {
            grid: Dim3 {
                x: (clusters * width) as u32,
                y: 1,
                z: 1,
            },
            block: Dim3 { x: 128, y: 1, z: 1 },
            shared,
            cluster: if width > 1 {
                Some(Dim3 {
                    x: width as u32,
                    y: 1,
                    z: 1,
                })
            } else {
                None
            },
            cluster_spread: false,
            pdl: true,
            cooperative: false,
        },
        args,
    })
}

/// Upstream: `decodeMany`'s GB10 path (affine4_kernels.zig:153).
pub fn decode_many_plan(
    pdl: bool,
    gemv_blocks: usize,
    x: u64,
    xs: u64,
    outs: &[Out],
    rows: usize,
) -> Result<Option<LaunchPlan>, HostError> {
    if rows > 16 {
        return Err(HostError::WindowTooWide);
    }
    if pdl && outs.len() > 1 {
        return gemv_many_plan(pdl, gemv_blocks, x, xs, outs, rows).map(Some);
    }
    Err(HostError::UnsupportedPath)
}

/// Upstream: `verifyMany` (affine4_kernels.zig:161) — the PDL wide path;
/// the non-PDL identity loop is the unported single-projection device walk.
pub fn verify_many_plan(
    pdl: bool,
    wide_verify: bool,
    gemv_blocks: usize,
    x: u64,
    xs: u64,
    outs: &[Out],
    rows: usize,
) -> Result<Option<LaunchPlan>, HostError> {
    let verify_rows = if pdl {
        128
    } else if wide_verify {
        32
    } else {
        16
    };
    if rows == 0 || rows > verify_rows {
        return Err(HostError::WindowTooWide);
    }
    if rows <= 16 {
        return decode_many_plan(pdl, gemv_blocks, x, xs, outs, rows);
    }
    if pdl && outs.len() > 1 {
        return wide_many_plan(pdl, verify_rows, x, xs, outs, rows).map(Some);
    }
    Err(HostError::UnsupportedPath)
}

/// Upstream: `promptStages2Shape` (affine4_kernels.zig:436) — only the two
/// ordinary Qwen prompt projections from the GB10 profile use this tile.
pub fn prompt_stages2_shape(n: usize, k: usize, rows: usize) -> bool {
    rows > 16 && rows <= 8192 && n == 5120 && (k == 17408 || k == 6144)
}

/// The host-side prompt kernel state: whether the opt-in stages2 function
/// was admitted, and whether prompts take the 2x2-warp half tile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptState {
    pub prefill2: bool,
    pub half_prompt: bool,
}

/// The module calls `enablePromptStages2` makes: symbol lookup, the two
/// function attributes, occupancy and (on refusal) the diagnostic reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attribute {
    MaxDynamicSharedSizeBytes,
    PreferredSharedMemoryCarveout,
    NumRegs,
    SharedSizeBytes,
}

pub trait Stage2Module {
    fn function(&mut self, name: &str) -> Result<(), HostError>;
    fn allow_dynamic_shared(&mut self, bytes: u32) -> Result<(), HostError>;
    fn set_carveout(&mut self, percent: i32) -> Result<(), HostError>;
    fn occupancy(&mut self, threads: i32, bytes: u32) -> Result<i32, HostError>;
    fn attribute(&mut self, which: Attribute) -> Result<i32, HostError>;
}

/// Upstream: `enablePromptStages2` (affine4_kernels.zig:110) — configure only
/// the opt-in function; a carve-out of 64 KiB cannot hold two 42 KiB blocks.
pub fn enable_prompt_stages2(
    pdl: bool,
    state: &mut PromptState,
    module: &mut impl Stage2Module,
) -> Result<(), HostError> {
    if !pdl {
        return Err(HostError::PromptStages2RequiresGb10);
    }
    module.function(PREFILL2_SYMBOL)?;
    module.allow_dynamic_shared(PREFILL2_SMEM)?;
    module.set_carveout(100)?;
    let blocks = module.occupancy(256, PREFILL2_SMEM)?;
    if blocks < 2 {
        let _regs = module.attribute(Attribute::NumRegs)?;
        let _static = module.attribute(Attribute::SharedSizeBytes)?;
        return Err(HostError::PromptStages2Occupancy);
    }
    state.prefill2 = true;
    Ok(())
}

/// Upstream: `prompt` (affine4_kernels.zig:364) — the ordinary dispatch with
/// the stages2 opt-in and the half tile's precedence.
pub fn prompt_plan(
    state: &PromptState,
    x: u64,
    q: Affine4,
    out: u64,
    rows: usize,
) -> Result<LaunchPlan, HostError> {
    let stages2 = state.prefill2 && prompt_stages2_shape(q.n, q.k, rows) && !state.half_prompt;
    prompt_tile(x, q, out, rows, state.half_prompt, stages2)
}

/// Upstream: `promptHalf` (affine4_kernels.zig:370).
pub fn prompt_half_plan(
    x: u64,
    q: Affine4,
    out: u64,
    rows: usize,
) -> Result<LaunchPlan, HostError> {
    prompt_tile(x, q, out, rows, true, false)
}

/// Upstream: `promptThreeStage` (affine4_kernels.zig:375).
pub fn prompt_three_stage_plan(
    x: u64,
    q: Affine4,
    out: u64,
    rows: usize,
) -> Result<LaunchPlan, HostError> {
    prompt_tile(x, q, out, rows, false, false)
}

/// Upstream: `promptStages2` (affine4_kernels.zig:380) — explicit two-stage
/// tile, including small rows for contract gates.
pub fn prompt_stages2_plan(
    state: &PromptState,
    x: u64,
    q: Affine4,
    out: u64,
    rows: usize,
) -> Result<LaunchPlan, HostError> {
    if !state.prefill2 || rows == 0 || rows > 8192 || q.n != 5120 || (q.k != 17408 && q.k != 6144) {
        return Err(HostError::UnsupportedPromptStages2);
    }
    prompt_tile(x, q, out, rows, false, true)
}

/// Upstream: `promptTile` (affine4_kernels.zig:386).
fn prompt_tile(
    x: u64,
    q: Affine4,
    out: u64,
    rows: usize,
    half: bool,
    stages2: bool,
) -> Result<LaunchPlan, HostError> {
    let rows_t = rows.div_ceil(128);
    let k = q.k.max(1);
    let band = (12usize << 20) / (128 * k * 2);
    let group = rows_t.min(band).max(1);
    let mut g = Args::new();
    for v in [x, q.w, q.s, q.b, out] {
        g.add(v);
    }
    for v in [rows, q.n, q.k, q.npad, q.k, group] {
        g.add(v as std::ffi::c_int);
    }
    let grid = rows_t * q.n.div_ceil(128);
    let (kernel, threads, shared) = if half {
        (PlanKernel::Prefill22, 128u32, PREFILL22_SMEM)
    } else if stages2 {
        (PlanKernel::Prefill2, 256u32, PREFILL2_SMEM)
    } else {
        (PlanKernel::Prefill, 256u32, PREFILL_SMEM)
    };
    Ok(LaunchPlan {
        kernel,
        config: Config {
            grid: Dim3 {
                x: grid as u32,
                y: 1,
                z: 1,
            },
            block: Dim3 {
                x: threads,
                y: 1,
                z: 1,
            },
            shared,
            cluster: None,
            cluster_spread: false,
            pdl: false,
            cooperative: false,
        },
        args: g,
    })
}

/// The `kernelText` helper of `prompt_stages2_host_test.zig:119`.
pub fn kernel_text<'a>(source: &'a str, marker: &str) -> Result<(&'a str, &'a str), &'static str> {
    let start = source.find(marker).ok_or("MissingKernelDeclaration")?;
    let left = source[start..]
        .find('{')
        .map(|i| start + i)
        .ok_or("MissingKernelBody")?;
    let mut depth: usize = 0;
    for (i, c) in source[left..].char_indices() {
        if c == '{' {
            depth += 1;
        }
        if c == '}' {
            depth -= 1;
            if depth == 0 {
                let end = left + i + 1;
                return Ok((&source[start..end], &source[left + 1..end - 1]));
            }
        }
    }
    Err("UnclosedKernelBody")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arg_u64(args: &Args, i: usize) -> u64 {
        args.integer(i).expect("8-byte argument")
    }

    fn arg_i32(args: &Args, i: usize) -> i32 {
        let bytes = args.bytes(i).expect("argument");
        i32::from_le_bytes(bytes.try_into().expect("4-byte integer"))
    }

    fn read_u64(bytes: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
    }

    fn read_i32(bytes: &[u8], at: usize) -> i32 {
        i32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    fn read_parts(bytes: &[u8]) -> ([Part; 4], i32) {
        let mut p = [ZERO_PART; 4];
        for (i, slot) in p.iter_mut().enumerate() {
            let at = i * 56;
            *slot = Part {
                w: read_u64(bytes, at),
                scales: read_u64(bytes, at + 8),
                biases: read_u64(bytes, at + 16),
                out: read_u64(bytes, at + 24),
                n: read_i32(bytes, at + 32),
                npad: read_i32(bytes, at + 36),
                sk: read_i32(bytes, at + 40),
                tiles: read_i32(bytes, at + 44),
                first: read_i32(bytes, at + 48),
            };
        }
        (p, read_i32(bytes, 224))
    }

    fn read_many_parts(bytes: &[u8]) -> ([GemvManyPart; 4], i32) {
        let mut p = [ZERO_MANY_PART; 4];
        for (i, slot) in p.iter_mut().enumerate() {
            let at = i * 56;
            *slot = GemvManyPart {
                p: GemvPart {
                    w: read_u64(bytes, at),
                    scales: read_u64(bytes, at + 8),
                    biases: read_u64(bytes, at + 16),
                    out: read_u64(bytes, at + 24),
                    n: read_i32(bytes, at + 32),
                    npad: read_i32(bytes, at + 36),
                    sk: read_i32(bytes, at + 40),
                    tiles: read_i32(bytes, at + 44),
                },
                first: read_i32(bytes, at + 48),
                blocks: read_i32(bytes, at + 52),
            };
        }
        (p, read_i32(bytes, 224))
    }

    /// Mirrors `gemv_many_host_test.zig:60` "GB10 grouping: every row count
    /// keeps PDL, independent splits and local persistent grids".
    #[test]
    fn gb10_grouping_every_row_count_keeps_pdl_independent_splits_and_local_grids() {
        let mut calls = 0usize;
        for wide in [false, true] {
            let ns = [
                if wide { 17408usize } else { 10240 },
                if wide { 12288 } else { 6144 },
                48,
                48,
            ];
            let mut outs = [Out {
                q: Affine4 {
                    w: 0,
                    s: 0,
                    b: 0,
                    n: 0,
                    k: 0,
                    npad: 0,
                },
                out: 0,
            }; 4];
            for (i, n) in ns.into_iter().enumerate() {
                outs[i] = Out {
                    q: Affine4 {
                        w: 100 + i as u64 * 10,
                        s: 101 + i as u64 * 10,
                        b: 102 + i as u64 * 10,
                        n,
                        npad: n.div_ceil(64) * 64,
                        k: 5120,
                    },
                    out: 200 + i as u64 * 10,
                };
            }
            for rows in 1..=128usize {
                let narrow = rows <= 16;
                let plan = if narrow {
                    decode_many_plan(true, 17, 10, 20, &outs, rows)
                        .expect("decode plan")
                        .expect("plan")
                } else {
                    verify_many_plan(true, false, 17, 10, 20, &outs, rows)
                        .expect("verify plan")
                        .expect("plan")
                };
                calls += 1;
                let expected_grid = if narrow {
                    36
                } else if wide {
                    480
                } else {
                    528
                };
                assert_eq!(plan.config.grid.x, expected_grid);
                assert_eq!(plan.config.grid.y, 1);
                assert_eq!(plan.config.grid.z, 1);
                assert_eq!(plan.config.block.x, 128);
                let expected_shared = if narrow {
                    GROUP_SMEM
                } else if rows <= 32 {
                    VERIFY_SMEM
                } else if rows <= 64 {
                    VERIFY64_SMEM
                } else {
                    VERIFY128_SMEM
                };
                assert_eq!(plan.config.shared, expected_shared);
                assert!(plan.config.pdl, "every plan keeps PDL");
                if narrow {
                    assert!(plan.config.cluster.is_none());
                } else {
                    assert_eq!(plan.config.cluster, Some(Dim3 { x: 8, y: 1, z: 1 }));
                }
                assert_eq!(arg_u64(&plan.args, 0), 10);
                assert_eq!(arg_u64(&plan.args, 1), 20);
                if narrow {
                    let bytes = plan.args.bytes(2).expect("parts argument");
                    let (p, count) = read_many_parts(bytes);
                    assert_eq!(count, 4);
                    let firsts = [0, 17, 34, 35];
                    let blocks = [17, 17, 1, 1];
                    for i in 0..4 {
                        assert_eq!(p[i].first, firsts[i]);
                        assert_eq!(p[i].blocks, blocks[i]);
                        let expected_sk = if i < 2 { if wide { 1 } else { 2 } } else { 8 };
                        assert_eq!(p[i].p.sk, expected_sk);
                        assert_eq!(p[i].p.w, 100 + i as u64 * 10);
                        assert_eq!(p[i].p.out, 200 + i as u64 * 10);
                    }
                } else {
                    let bytes = plan.args.bytes(2).expect("parts argument");
                    let (p, count) = read_parts(bytes);
                    let firsts = if wide {
                        [0, 34, 58, 59]
                    } else {
                        [0, 40, 64, 65]
                    };
                    assert_eq!(count, 4);
                    for i in 0..4 {
                        assert_eq!(p[i].first, firsts[i]);
                        let expected_sk = if i < 2 { if wide { 1 } else { 2 } } else { 8 };
                        assert_eq!(p[i].sk, expected_sk);
                        assert_eq!(p[i].w, 100 + i as u64 * 10);
                        assert_eq!(p[i].out, 200 + i as u64 * 10);
                    }
                    assert_eq!(arg_i32(&plan.args, 7), 8);
                }
                assert_eq!(arg_i32(&plan.args, 3), rows as i32);
                assert_eq!(arg_i32(&plan.args, 4), 5120);
            }
        }
        assert_eq!(calls, 256);
        // Refusals: window bounds, duplicate output, mismatched K.
        let mut outs = [Out {
            q: Affine4 {
                w: 100,
                s: 101,
                b: 102,
                n: 48,
                npad: 64,
                k: 5120,
            },
            out: 200,
        }; 4];
        for (i, out) in outs.iter_mut().enumerate().skip(1) {
            *out = Out {
                q: Affine4 {
                    w: 100 + i as u64 * 10,
                    s: 101 + i as u64 * 10,
                    b: 102 + i as u64 * 10,
                    n: 48,
                    npad: 64,
                    k: 5120,
                },
                out: 200 + i as u64 * 10,
            };
        }
        assert_eq!(
            verify_many_plan(true, false, 17, 10, 20, &outs, 129).err(),
            Some(HostError::WindowTooWide)
        );
        assert_eq!(
            verify_many_plan(true, false, 17, 10, 20, &outs, 0).err(),
            Some(HostError::WindowTooWide)
        );
        outs[1].out = outs[0].out;
        assert_eq!(
            verify_many_plan(true, false, 17, 10, 20, &outs, 17).err(),
            Some(HostError::InputMismatch)
        );
        outs[1].out = 210;
        outs[1].q.k = 4096;
        assert_eq!(
            verify_many_plan(true, false, 17, 10, 20, &outs, 17).err(),
            Some(HostError::InputMismatch)
        );
        outs[1].q.k = 5120;
        let failing = verify_many_plan(true, false, 17, 10, 20, &outs, 17)
            .expect("plan")
            .expect("plan");
        let mut failure_calls = 0usize;
        let result = failing.dispatch(|_| {
            failure_calls += 1;
            Err(crate::driver::Error::NotReady)
        });
        assert!(matches!(result, Err(crate::driver::Error::NotReady)));
        assert_eq!(failure_calls, 1);
    }

    struct Mock {
        calls: usize,
        attributes: usize,
        blocks: i32,
        function: usize,
        shared: u32,
        threads: u32,
        grid: u32,
        values: [u64; 11],
    }

    impl Mock {
        fn new() -> Mock {
            Mock {
                calls: 0,
                attributes: 0,
                blocks: 2,
                function: 0,
                shared: 0,
                threads: 0,
                grid: 0,
                values: [0; 11],
            }
        }

        fn launch(&mut self, plan: &LaunchPlan) {
            assert_eq!(plan.config.grid.y, 1);
            assert_eq!(plan.config.grid.z, 1);
            assert_eq!(plan.config.block.y, 1);
            assert_eq!(plan.config.block.z, 1);
            self.function = match plan.kernel {
                PlanKernel::Prefill => 3,
                PlanKernel::Prefill2 => 2,
                PlanKernel::Prefill22 => 22,
                _ => panic!("not a prompt kernel"),
            };
            self.grid = plan.config.grid.x;
            self.threads = plan.config.block.x;
            self.shared = plan.config.shared;
            for (i, slot) in self.values.iter_mut().take(5).enumerate() {
                *slot = arg_u64(&plan.args, i);
            }
            for (j, i) in (5..11).enumerate() {
                self.values[i] = arg_i32(&plan.args, j + 5).max(0) as u64;
            }
            self.calls += 1;
        }
    }

    impl Stage2Module for Mock {
        fn function(&mut self, name: &str) -> Result<(), HostError> {
            assert_eq!(name, PREFILL2_SYMBOL);
            self.function = 2;
            Ok(())
        }

        fn allow_dynamic_shared(&mut self, bytes: u32) -> Result<(), HostError> {
            assert_eq!(self.attributes % 2, 0);
            assert_eq!(bytes, 41984);
            self.attributes += 1;
            Ok(())
        }

        fn set_carveout(&mut self, percent: i32) -> Result<(), HostError> {
            assert_eq!(self.attributes % 2, 1);
            assert_eq!(percent, 100);
            self.attributes += 1;
            Ok(())
        }

        fn occupancy(&mut self, threads: i32, bytes: u32) -> Result<i32, HostError> {
            assert_eq!(threads, 256);
            assert_eq!(bytes, 41984);
            Ok(self.blocks)
        }

        fn attribute(&mut self, which: Attribute) -> Result<i32, HostError> {
            Ok(match which {
                Attribute::NumRegs => 128,
                _ => 0,
            })
        }
    }

    /// Mirrors `prompt_stages2_host_test.zig:67` "prompt stages2: exact
    /// selection, default launch bytes and unchanged half/reference tiles".
    #[test]
    fn prompt_stages2_exact_selection_default_launch_bytes_and_unchanged_tiles() {
        let mut mock = Mock::new();
        for rows in [17usize, 127, 128, 129, 2048, 4096, 8192] {
            for k in [6144usize, 17408] {
                let q = Affine4 {
                    w: 10,
                    s: 20,
                    b: 30,
                    n: 5120,
                    k,
                    npad: 5120,
                };
                let mut state = PromptState::default();
                let baseline = prompt_plan(&state, 40, q, 50, rows).expect("baseline");
                mock.launch(&baseline);
                assert_eq!(mock.function, 3);
                assert_eq!(mock.shared, 62976);
                let baseline_values = mock.values;
                let grid = mock.grid;
                enable_prompt_stages2(true, &mut state, &mut mock).expect("enabled");
                let stages2 = prompt_plan(&state, 40, q, 50, rows).expect("stages2");
                mock.launch(&stages2);
                assert_eq!(mock.function, 2);
                assert_eq!(mock.shared, 41984);
                assert_eq!(mock.threads, 256);
                assert_eq!(grid, mock.grid);
                assert_eq!(baseline_values, mock.values);
                let three = prompt_three_stage_plan(40, q, 50, rows).expect("three-stage");
                mock.launch(&three);
                assert_eq!(mock.function, 3);
                let half = prompt_half_plan(40, q, 50, rows).expect("half");
                mock.launch(&half);
                assert_eq!(mock.function, 22);
                assert_eq!(mock.threads, 128);
            }
        }
        assert_eq!(mock.attributes, 28);
        // Non-profile shapes stay on the reference tile; the explicit tile
        // still accepts the 16-row contract gate.
        let state = PromptState {
            prefill2: true,
            half_prompt: false,
        };
        for (n, k, rows) in [
            (5120usize, 17408usize, 16usize),
            (17408, 5120, 4096),
            (5120, 5120, 4096),
            (5119, 6144, 4096),
            (5120, 6144, 8193),
        ] {
            let q = Affine4 {
                w: 10,
                s: 20,
                b: 30,
                n,
                k,
                npad: 5120,
            };
            let plan = prompt_plan(&state, 40, q, 50, rows).expect("reference prompt");
            mock.launch(&plan);
            assert_eq!(mock.function, 3);
            if rows == 16 {
                let plan = prompt_stages2_plan(&state, 40, q, 50, rows).expect("contract gate");
                mock.launch(&plan);
                assert_eq!(mock.function, 2);
            } else {
                assert_eq!(
                    prompt_stages2_plan(&state, 40, q, 50, rows).err(),
                    Some(HostError::UnsupportedPromptStages2)
                );
            }
        }
        // Occupancy refusal leaves the opt-in unset.
        let mut state = PromptState::default();
        mock.blocks = 1;
        assert_eq!(
            enable_prompt_stages2(true, &mut state, &mut mock).err(),
            Some(HostError::PromptStages2Occupancy)
        );
        assert!(!state.prefill2);
        // Non-GB10 refuses before any attribute call.
        let before = mock.attributes;
        assert_eq!(
            enable_prompt_stages2(false, &mut state, &mut mock).err(),
            Some(HostError::PromptStages2RequiresGb10)
        );
        assert_eq!(before, mock.attributes);
        assert_eq!(mock.calls, 56 + 6);
    }

    /// Mirrors `prompt_stages2_host_test.zig:132` "prompt stages2: only the
    /// exact specialization has a minimum; the generic definition matches main".
    #[test]
    fn prompt_stages2_only_the_exact_specialization_has_a_minimum() {
        let source = include_str!("../../../../zig/kernels/cuda/qmm_prefill.cu");
        let marker = "template <int GS, int BM, int BN, int WM, int WN, int STAGES, bool F32>\n__global__ void __launch_bounds__(WM * WN * 32) prefill_kernel(";
        let (generic_def, generic_body) = kernel_text(source, marker).expect("generic kernel");
        let mut hash = tensorfold_core::runtime_sha256::Hash::init(
            tensorfold_core::runtime_sha256::Backend::Software,
        );
        hash.update(generic_def.as_bytes());
        let digest = hash.final_result();
        let mut hex = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(hex, "{byte:02x}");
        }
        assert_eq!(
            hex,
            "d93840e642e0c28d4a8b5d8ff731612c162625ff78551680bdb44ec2582c2626"
        );
        let selected_marker = "template <>\n__global__ void __launch_bounds__(256, 2) tf_qmm_prefill::prefill_kernel<64, 128, 128, 2, 4, 2, false>(";
        let (_selected_def, selected_body) =
            kernel_text(source, selected_marker).expect("selected kernel");
        let constants = "\n    constexpr int GS = 64, BM = 128, BN = 128, WM = 2, WN = 4, STAGES = 2;\n    constexpr bool F32 = false;";
        assert!(selected_body.starts_with(constants));
        assert_eq!(generic_body, &selected_body[constants.len()..]);
        assert_eq!(source.matches("__launch_bounds__(256, 2)").count(), 1);
        assert_eq!(source.matches("__launch_bounds__").count(), 3);
        assert_eq!(source.matches("template <>").count(), 1);
        assert_eq!(
            source
                .matches("template __global__ void tf_qmm_prefill::prefill_kernel<64, 128, 128, 2, 4, 2, false>")
                .count(),
            0
        );
    }
}

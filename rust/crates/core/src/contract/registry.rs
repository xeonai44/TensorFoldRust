//! The registered launches gate 5 checks: each one's threads and memory, and
//! the limits its compiles recorded.
//!
//! Partial port of `zig/src/core/contract/registry.zig` (529 lines): the
//! release selection, the usage-override lookup, the per-record check and the
//! planted controls.

use super::limits::{self, MetalLaunch, Nvcc, Usage};
use super::registry_shared_attention::{CudaRecord, NONE, Override};
use super::registry_target::{TargetDecision, target_decision};

/// The nvcc release `cuda`'s usage records come from: the compiler that
/// builds the release fatbins.
///
/// Upstream: `registry.zig:211  pub const cuda_release`.
pub const CUDA_RELEASE: Nvcc = Nvcc {
    major: 13,
    minor: 0,
};

/// A later nvcc's records: the launches it compiles differently from the
/// release before it.
///
/// Upstream: `registry.zig:215  pub const CudaSet`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaSet<'a> {
    pub release: Nvcc,
    pub usage: &'a [Override],
}

/// Whether `x` is a later release than `y`.
///
/// Upstream: `registry.zig:218  pub fn newer`.
pub fn newer(x: Nvcc, y: Nvcc) -> bool {
    x.major > y.major || (x.major == y.major && x.minor > y.minor)
}

/// The release whose records a compiler's images are checked against: the
/// newest set at or below it, else cuda's.
///
/// Upstream: `registry.zig:222  pub fn setFor`.
pub fn set_for(release: Option<Nvcc>) -> Nvcc {
    set_for_in(release, super::registry_cuda_sets::cuda_sets())
}

/// `set_for` over an explicit list of sets.
fn set_for_in(release: Option<Nvcc>, sets: &[CudaSet<'_>]) -> Nvcc {
    let mut at = CUDA_RELEASE;
    let Some(rel) = release else {
        return at;
    };
    for s in sets {
        if newer(s.release, rel) {
            break;
        }
        at = s.release;
    }
    at
}

/// A record's usage on every SM for images built by `release` (None: an
/// image that names no compiler, cuda's).
///
/// Upstream: `registry.zig:232  pub fn usageFor`.
pub fn usage_for(r: &CudaRecord, release: Option<Nvcc>) -> [Usage; limits::SMS.len()] {
    usage_for_in(r, release, super::registry_cuda_sets::cuda_sets())
}

/// `usage_for` over an explicit list of sets.
fn usage_for_in(
    r: &CudaRecord,
    release: Option<Nvcc>,
    sets: &[CudaSet<'_>],
) -> [Usage; limits::SMS.len()] {
    if super::registry_prompt::exl3_prompt_owns(r.launch.name) {
        return NONE;
    }
    if let Some(v) = release {
        if v.major == 13 && v.minor == 0 {
            if let Some(u) = super::measurements::main_130::lookup(r.launch.name) {
                return u;
            }
        }
    }
    let mut u = r.usage;
    let Some(rel) = release else {
        return u;
    };
    if r.later_pending
        && !newer(
            Nvcc {
                major: 13,
                minor: 2,
            },
            rel,
        )
    {
        u = NONE;
    }
    if u.iter().all(|v| v.regs == 0) {
        match super::measurements::pending_132::lookup(r.launch.name, rel) {
            Some(pending) => u = pending,
            None => return u,
        }
    }
    for s in sets {
        if newer(s.release, rel) {
            break;
        }
        for o in s.usage {
            if o.name == r.launch.name {
                u = o.usage;
            }
        }
    }
    u
}

/// Gate 5's planted CUDA controls: a launch past its `__launch_bounds__`, one
/// needing more registers than a block has.
///
/// Upstream: `registry.zig:252  pub const cuda_controls`.
pub fn cuda_controls() -> [CudaRecord; 2] {
    [
        CudaRecord {
            launch: limits::CudaLaunch {
                name: "control: past its bounds",
                symbol: "tf_ctl_bounded",
                image: "contract_controls",
                threads: 512,
                ..limits::CudaLaunch::default()
            },
            usage: [
                limits::Usage {
                    regs: 10,
                    bound: 256,
                    ..limits::Usage::default()
                },
                limits::Usage {
                    regs: 10,
                    bound: 256,
                    ..limits::Usage::default()
                },
                limits::Usage {
                    regs: 10,
                    bound: 256,
                    ..limits::Usage::default()
                },
                limits::Usage {
                    regs: 10,
                    bound: 256,
                    ..limits::Usage::default()
                },
                limits::Usage {
                    regs: 10,
                    bound: 256,
                    ..limits::Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: limits::CudaLaunch {
                name: "control: heavy at 1,024 threads",
                symbol: "tf_ctl_heavy",
                image: "contract_controls",
                threads: 1024,
                ..limits::CudaLaunch::default()
            },
            usage: [
                limits::Usage {
                    regs: 168,
                    ..limits::Usage::default()
                },
                limits::Usage {
                    regs: 166,
                    ..limits::Usage::default()
                },
                limits::Usage {
                    regs: 166,
                    ..limits::Usage::default()
                },
                limits::Usage {
                    regs: 166,
                    ..limits::Usage::default()
                },
                limits::Usage {
                    regs: 166,
                    ..limits::Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
    ]
}

/// Every CUDA record's problems on the five pinned SMs, printed; returns how
/// many (a missing record is one).
///
/// Upstream: `registry.zig:257  pub fn checkCuda`.
pub fn check_cuda(list: &[CudaRecord], quiet: bool) -> usize {
    let mut out = String::new();
    let mut n: usize = 0;
    for r in list {
        for (t, u) in limits::SMS.iter().zip(&r.usage) {
            let decision = target_decision(r, t, u);
            if decision != TargetDecision::Applicable {
                if decision == TargetDecision::OptionalSharedLimit {
                    out.push_str(&format!(
                        "N/A {} on sm_{}: optional shared-memory limit\n",
                        r.launch.name, t.sm
                    ));
                }
                continue;
            }
            if r.geometry_pending {
                out.push_str(&format!(
                    "{} on sm_{}: exact launch geometry pending\n",
                    r.launch.name, t.sm
                ));
                n += 1;
            } else if u.regs == 0 {
                out.push_str(&format!(
                    "{} on sm_{}: no compiled usage recorded\n",
                    r.launch.name, t.sm
                ));
                n += 1;
            } else {
                n += limits::cuda(&r.launch, u, t, &mut out);
            }
        }
    }
    if !quiet && !out.is_empty() {
        eprint!("{out}");
    }
    n
}

/// The Metal kernels as launched, after the joins that precede them.
///
/// Upstream: `registry.zig:279  pub const metal`.
pub fn metal() -> Vec<MetalLaunch> {
    let mut out = super::registry_joins::metal_before().to_vec();
    out.extend_from_slice(&[
        MetalLaunch {
            name: "qwen3 heads q3_head_norm",
            threads: 128,
            tg_memory: 16,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "contract masked values tf_masked_control",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "softmax tf_softmax_bf16",
            threads: 1024,
            tg_memory: 256,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "rms tf_rms_norm_bf16",
            threads: 1024,
            tg_memory: 144,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "top-k tf_bf16_topk",
            threads: 256,
            tg_memory: 4096,
            m1: 768,
            m2: 768,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "top-k tf_bf16_topk_max",
            threads: 256,
            tg_memory: 4112,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "top-k tf_bf16_topk_span",
            threads: 256,
            tg_memory: 4096,
            m1: 704,
            m2: 704,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "top-k tf_bf16_topk_merge",
            threads: 256,
            tg_memory: 4096,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "row projection q4 g64 tf_row_projection_q4_f32",
            threads: 64,
            tg_memory: 0,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "row projection q6 g32 tf_row_projection_q6_f32",
            threads: 64,
            tg_memory: 0,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "row projection q8 g64 tf_row_projection_q8_f32",
            threads: 64,
            tg_memory: 0,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "row projection q3 g32 tf_row_projection_q3_f32",
            threads: 64,
            tg_memory: 0,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "affine_mm q4 g64 tf_affine_row_sums",
            threads: 64,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "affine_mm q4 g64 tf_affine_mm",
            threads: 128,
            tg_memory: 9728,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "affine_mm q8 g32 tf_affine_mm",
            threads: 128,
            tg_memory: 10240,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "simd_qmm tf_sq_mma_16_4_1",
            threads: 512,
            tg_memory: 16384,
            m1: 576,
            m2: 576,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "simd_qmm tf_sq_mma_16_2_2",
            threads: 512,
            tg_memory: 16384,
            m1: 448,
            m2: 448,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "simd_qmm tf_sq_mma_8_4_1",
            threads: 256,
            tg_memory: 8192,
            m1: 576,
            m2: 576,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "simd_qmm tf_sq_mma_8_4_2",
            threads: 256,
            tg_memory: 16384,
            m1: 576,
            m2: 576,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "simd_qmm_bits tf_sqw_mma_q3_16_4_1",
            threads: 512,
            tg_memory: 16384,
            m1: 512,
            m2: 512,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "simd_qmm_bits tf_sqw_mma_q6_16_4_1",
            threads: 512,
            tg_memory: 16384,
            m1: 512,
            m2: 512,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "simd_qmm_bits tf_sqw_mma_q8_16_4_1",
            threads: 512,
            tg_memory: 16384,
            m1: 224,
            m2: 224,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "lane order q5 tf_lane_order_q5",
            threads: 256,
            tg_memory: 1280,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "lane order q6 tf_lane_order_q6",
            threads: 256,
            tg_memory: 1536,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "lane order q8 tf_lane_order_q8",
            threads: 256,
            tg_memory: 2048,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "lane projection q6 g32 sk1 tf_lane",
            threads: 32,
            tg_memory: 3072,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "lane projection q6 g32 sk4 tf_lane",
            threads: 128,
            tg_memory: 10240,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "lane projection q5 g64 reg sk1 tf_lane_reg",
            threads: 32,
            tg_memory: 0,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "lane projection q5 g64 reg sk8 tf_lane_reg",
            threads: 256,
            tg_memory: 14336,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "lane projection q6 g64 reg sk1 tf_lane_reg",
            threads: 32,
            tg_memory: 0,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "lane projection q6 g64 reg sk8 tf_lane_reg",
            threads: 256,
            tg_memory: 14336,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "lane projection q8 g64 reg sk1 tf_lane_reg",
            threads: 32,
            tg_memory: 0,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "lane projection q8 g64 reg sk8 tf_lane_reg",
            threads: 256,
            tg_memory: 14336,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm q4 tf_tile_qmm_q4",
            threads: 128,
            tg_memory: 11008,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm grouped q4 tf_tile_qmm_grouped_q4",
            threads: 128,
            tg_memory: 11008,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm grouped glu q4 tf_tile_qmm_grouped_glu_q4",
            threads: 128,
            tg_memory: 11008,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin q4 tf_tile_qmv_q4",
            threads: 64,
            tg_memory: 0,
            dynamic: 10240,
            m1: 448,
            m2: 448,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin indexed q4 tf_tile_qmv_indexed_q4",
            threads: 64,
            tg_memory: 0,
            dynamic: 10240,
            m1: 576,
            m2: 576,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin glu q4 tf_tile_qmv_glu_q4",
            threads: 64,
            tg_memory: 0,
            dynamic: 10240,
            m1: 576,
            m2: 576,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin few q4 tf_tile_qmv_few_q4",
            threads: 64,
            tg_memory: 16,
            dynamic: 10240,
            m1: 576,
            m2: 576,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm window rows q4 tf_tile_qmv_rows_q4",
            threads: 64,
            tg_memory: 4096,
            m1: 640,
            m2: 640,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin by expert q4 tf_tile_qmv_grouped_q4",
            threads: 64,
            tg_memory: 32,
            dynamic: 5120,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin by expert glu q4 tf_tile_qmv_grouped_glu_q4",
            threads: 64,
            tg_memory: 32,
            dynamic: 5120,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm q6 tf_tile_qmm_q6",
            threads: 128,
            tg_memory: 11008,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm grouped q6 tf_tile_qmm_grouped_q6",
            threads: 128,
            tg_memory: 11008,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm grouped glu q6 tf_tile_qmm_grouped_glu_q6",
            threads: 128,
            tg_memory: 11008,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin q6 tf_tile_qmv_q6",
            threads: 64,
            tg_memory: 0,
            dynamic: 10240,
            m1: 640,
            m2: 640,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin indexed q6 tf_tile_qmv_indexed_q6",
            threads: 64,
            tg_memory: 0,
            dynamic: 10240,
            m1: 640,
            m2: 640,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin glu q6 tf_tile_qmv_glu_q6",
            threads: 64,
            tg_memory: 0,
            dynamic: 10240,
            m1: 640,
            m2: 640,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin few q6 tf_tile_qmv_few_q6",
            threads: 64,
            tg_memory: 16,
            dynamic: 10240,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm window rows q6 tf_tile_qmv_rows_q6",
            threads: 64,
            tg_memory: 4096,
            m1: 576,
            m2: 576,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin by expert q6 tf_tile_qmv_grouped_q6",
            threads: 64,
            tg_memory: 32,
            dynamic: 5120,
            m1: 448,
            m2: 448,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin by expert glu q6 tf_tile_qmv_grouped_glu_q6",
            threads: 64,
            tg_memory: 32,
            dynamic: 5120,
            m1: 384,
            m2: 384,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm q8 tf_tile_qmm_q8",
            threads: 128,
            tg_memory: 11008,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm grouped q8 tf_tile_qmm_grouped_q8",
            threads: 128,
            tg_memory: 11008,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm grouped glu q8 tf_tile_qmm_grouped_glu_q8",
            threads: 128,
            tg_memory: 11008,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin q8 tf_tile_qmv_q8",
            threads: 64,
            tg_memory: 0,
            dynamic: 10240,
            m1: 896,
            m2: 896,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin indexed q8 tf_tile_qmv_indexed_q8",
            threads: 64,
            tg_memory: 0,
            dynamic: 10240,
            m1: 896,
            m2: 896,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin glu q8 tf_tile_qmv_glu_q8",
            threads: 64,
            tg_memory: 0,
            dynamic: 10240,
            m1: 832,
            m2: 832,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin few q8 tf_tile_qmv_few_q8",
            threads: 64,
            tg_memory: 16,
            dynamic: 10240,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm window rows q8 tf_tile_qmv_rows_q8",
            threads: 64,
            tg_memory: 4096,
            m1: 576,
            m2: 576,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin by expert q8 tf_tile_qmv_grouped_q8",
            threads: 64,
            tg_memory: 32,
            dynamic: 5120,
            m1: 448,
            m2: 448,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin by expert glu q8 tf_tile_qmv_grouped_glu_q8",
            threads: 64,
            tg_memory: 32,
            dynamic: 5120,
            m1: 384,
            m2: 384,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm work list tf_tile_qmm_work",
            threads: 1,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm twin picks by expert tf_tile_qmv_group",
            threads: 128,
            tg_memory: 1024,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "tile_qmm group sums tf_tile_xsum",
            threads: 256,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "glm hc_expand_10 custom_kernel_tf_glm5_fused_hc_expand_cc77af98f2__4096_1_0_0_0_bfloat16_t_bfloat16_t_float_float_floatc_bfloat16_t_float_float",
            threads: 1024,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "glm gather glm_gather_glu",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "glm gather glm_gather_down",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "glm gather glm_rows_bf16_nax",
            threads: 256,
            tg_memory: 5120,
            m1: 1024,
            m2: 1024,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 rows in h3_rows_in",
            threads: 1024,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 modulated norm h3_norm",
            threads: 32,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 gated add h3_gate_add",
            threads: 32,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 pooled branch mix h3_gate_mix",
            threads: 256,
            tg_memory: 0,
            m1: 928,
            m2: 928,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 SwiGLU h3_swiglu",
            threads: 256,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 final norm h3_final_norm",
            threads: 32,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 rows out h3_rows_out",
            threads: 32,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 head layout h3_heads",
            threads: 32,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 tile means h3_pool",
            threads: 32,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 tile scores h3_tile_scores",
            threads: 256,
            tg_memory: 0,
            m1: 928,
            m2: 928,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 tile top-k h3_topk",
            threads: 32,
            tg_memory: 288,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 pooled branch h3_coarse",
            threads: 32,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 AdaLN tables h3_modulation",
            threads: 256,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 routed attention h3_attention",
            threads: 256,
            tg_memory: 25856,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 gemm whole custom_kernel_tf_gemm_nax_bf16_n_t_t_t_n_64_128_256_2_4_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 gemm ragged custom_kernel_tf_gemm_nax_bf16_n_t_n_t_n_64_128_256_2_4_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 product 32x64 h3_gemm_32x64",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 product 32x64 ragged h3_gemm_32x64_ragged",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 product swiglu h3_gemm_32x32_swiglu",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "h3 product swiglu ragged h3_gemm_32x32_swiglu_ragged",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_gemm_bf16_nt_00",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_gemm_bf16_nt_01",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_gemm_bf16_nt_10",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_gemm_bf16_nt_11",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_gemm_f32_nt_00",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_gemm_f32_nt_01",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_gemm_f32_nt_10",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_gemm_f32_nt_11",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_gemm_f32_nn_00",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_gemm_f32_nn_01",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_gemm_f32_nn_10",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_gemm_f32_nn_11",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_embed",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_layer_norm",
            threads: 256,
            tg_memory: 144,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_qkv",
            threads: 216,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_softmax",
            threads: 256,
            tg_memory: 144,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_heads",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_bias_gelu",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_residual",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen vision qwv_bias",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_mod_norm",
            threads: 256,
            tg_memory: 144,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_text_norm",
            threads: 256,
            tg_memory: 144,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_gelu",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_qk",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_prefix",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_gate_add",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_swiglu",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_attention_full_00",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_attention_full_01",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_attention_full_10",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_attention_full_11",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_attention_causal_00",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_attention_causal_01",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_attention_causal_10",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen image qi_attention_causal_11",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 copy q27_take",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 dense d3_rows_r1",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 dense d3_rows_r8",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 dense d3_rmsnorm",
            threads: 256,
            tg_memory: 128,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 dense d3_add_rmsnorm",
            threads: 256,
            tg_memory: 128,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 dense d3_embed_backbone",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 dense d3_swiglu",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 dense d3_moe_combine",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 dense d3_tower_mix",
            threads: 256,
            tg_memory: 8320,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 gdn d3_conv_silu",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 gdn d3_gdn",
            threads: 128,
            tg_memory: 1536,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 gdn d3_gated_norm",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 attn d3_qk_rope",
            threads: 256,
            tg_memory: 1152,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 attn d3_attn",
            threads: 256,
            tg_memory: 8256,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 moe d3_router",
            threads: 256,
            tg_memory: 256,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 moe d3_act_quant",
            threads: 128,
            tg_memory: 128,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 moe d3_plan",
            threads: 1024,
            tg_memory: 1024,
            reserved: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 moe d3_expert_up",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 moe d3_expert_down",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 nvfp4 d3_nvfp4_up",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 nvfp4 d3_nvfp4_down",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 nvfp4 d3_router_compact",
            threads: 256,
            tg_memory: 256,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 nvfp4 d3_nvfp4_combine",
            threads: 256,
            tg_memory: 128,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 guidance d3_cfg_mix",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 sample d3_argmax",
            threads: 1024,
            tg_memory: 256,
            reserved: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 sample d3_sample_main",
            threads: 256,
            tg_memory: 3632,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 sample d3_sample_code",
            threads: 256,
            tg_memory: 3632,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 sample d3_finish_frame",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 sample d3_next_input",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 sample d3_copy_i32",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_gemm",
            threads: 256,
            tg_memory: 8192,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_vq_gather",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_vq_encode",
            threads: 256,
            tg_memory: 400,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_rmsnorm",
            threads: 256,
            tg_memory: 128,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_layernorm",
            threads: 256,
            tg_memory: 128,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_rope_kv",
            threads: 512,
            tg_memory: 0,
            reserved: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_attn",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_add_gamma",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_silu_mul",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_gelu",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_bias",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_snake",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_dwconv7",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "drama3 codec c_copy",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
    ]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::limits::Usage;

    /// A record every SM admits.
    fn good() -> CudaRecord {
        CudaRecord {
            launch: limits::CudaLaunch {
                name: "k",
                symbol: "k",
                image: "k",
                threads: 256,
                ..limits::CudaLaunch::default()
            },
            usage: [Usage {
                regs: 64,
                bound: 256,
                ..Usage::default()
            }; limits::SMS.len()],
            ..CudaRecord::default()
        }
    }

    /// Upstream's registry tests are unported; this one pins the check's
    /// three named refusals and the optional-shared N/A.
    #[test]
    fn the_check_names_each_problem() {
        assert_eq!(check_cuda(&[good()], true), 0);

        let mut past = good();
        past.launch.threads = 512;
        assert!(check_cuda(&[past], true) >= 1);

        let mut pending = good();
        pending.geometry_pending = true;
        assert_eq!(check_cuda(&[pending], true), limits::SMS.len());

        let mut missing = good();
        missing.usage = [Usage::default(); limits::SMS.len()];
        assert_eq!(check_cuda(&[missing], true), limits::SMS.len());

        let mut shared = good();
        shared.launch.dynamic = limits::THOR.smem_optin;
        shared.optional_shared = true;
        assert_eq!(check_cuda(&[shared], true), 0);

        // Each control fails on every one of the five SMs.
        assert_eq!(check_cuda(&cuda_controls(), true), 2 * limits::SMS.len());
    }

    /// Upstream's usage walks need the full record join; this one pins the
    /// pending and override rules over the ported tables.
    #[test]
    fn the_usage_follows_releases_and_overrides() {
        let pending = CudaRecord {
            launch: limits::CudaLaunch {
                name: "tf_gdn_norm_back",
                symbol: "tf_gdn_norm_back",
                image: "gdn_train",
                threads: 128,
                ..limits::CudaLaunch::default()
            },
            later_pending: true,
            ..CudaRecord::default()
        };
        let at_131 = limits::Nvcc {
            major: 13,
            minor: 1,
        };
        assert_eq!(usage_for_in(&pending, Some(at_131), &[]), NONE);
        let at_132 = limits::Nvcc {
            major: 13,
            minor: 2,
        };
        assert_eq!(
            usage_for_in(&pending, Some(at_132), &[]),
            super::super::measurements::pending_132::lookup("tf_gdn_norm_back", at_132)
                .unwrap_or(NONE)
        );

        let exl3 = CudaRecord {
            launch: limits::CudaLaunch {
                name: "exl3_experts tf_exl3_prompt_gu",
                symbol: "tf_exl3_prompt_gu",
                image: "exl3_experts",
                threads: 256,
                ..limits::CudaLaunch::default()
            },
            ..CudaRecord::default()
        };
        assert_eq!(usage_for_in(&exl3, Some(at_132), &[]), NONE);

        let main = CudaRecord {
            launch: limits::CudaLaunch {
                name: "qwen35_loop sum",
                symbol: "qwen35_loop_sum",
                image: "qwen35_loop",
                threads: 256,
                ..limits::CudaLaunch::default()
            },
            ..CudaRecord::default()
        };
        let at_130 = limits::Nvcc {
            major: 13,
            minor: 0,
        };
        assert_eq!(
            usage_for_in(&main, Some(at_130), &[])[0],
            super::super::measurements::main_130::lookup("qwen35_loop sum").expect("a receipt")[0]
        );

        let plain = good();
        let set = CudaSet {
            release: at_132,
            usage: &[Override {
                name: "k",
                usage: NONE,
            }],
        };
        assert_eq!(usage_for_in(&plain, Some(at_132), &[set]), NONE);
        assert_eq!(usage_for_in(&plain, Some(at_131), &[set]), plain.usage);
    }

    /// Upstream has no walk for the release selection; this one pins it.
    #[test]
    fn the_release_selection_takes_the_newest_set_at_or_below() {
        let sets = [
            CudaSet {
                release: limits::Nvcc {
                    major: 13,
                    minor: 2,
                },
                usage: &[],
            },
            CudaSet {
                release: limits::Nvcc {
                    major: 13,
                    minor: 3,
                },
                usage: &[],
            },
        ];
        assert_eq!(set_for_in(None, &sets), CUDA_RELEASE);
        assert_eq!(
            set_for_in(
                Some(limits::Nvcc {
                    major: 13,
                    minor: 1
                }),
                &sets
            ),
            CUDA_RELEASE
        );
        assert_eq!(
            set_for_in(
                Some(limits::Nvcc {
                    major: 13,
                    minor: 2
                }),
                &sets
            ),
            limits::Nvcc {
                major: 13,
                minor: 2
            }
        );
        assert_eq!(
            set_for_in(
                Some(limits::Nvcc {
                    major: 14,
                    minor: 0
                }),
                &sets
            ),
            limits::Nvcc {
                major: 13,
                minor: 3
            }
        );
        assert!(newer(
            limits::Nvcc {
                major: 13,
                minor: 2
            },
            CUDA_RELEASE
        ));
        assert!(!newer(CUDA_RELEASE, CUDA_RELEASE));
        assert!(!newer(
            limits::Nvcc {
                major: 12,
                minor: 9
            },
            CUDA_RELEASE
        ));
    }
}

#[cfg(test)]
mod metal_tests {
    use super::*;

    /// Upstream's checkMetal walk is unported; this pins the count.
    #[test]
    fn the_registered_metal_table_is_whole() {
        assert_eq!(
            metal().len(),
            crate::contract::registry_joins::metal_before().len() + 169
        );
    }
}

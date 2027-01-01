//! The registered launches gate 5 checks: each one's threads and memory, and
//! the limits its compiles recorded.
//!
//! Partial port of `zig/src/core/contract/registry.zig` (529 lines): the
//! release selection, the usage-override lookup, the per-record check and the
//! planted controls.

use super::limits::{self, CudaLaunch, MetalLaunch, Nvcc, SMS, Usage};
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

/// The planted Metal controls: a row projection past its recorded M1/M2
/// registers at 1024 threads, and a 36 KiB threadgroup over the default.
///
/// Upstream: `registry.zig:451  pub const metal_controls`.
pub fn metal_controls() -> [MetalLaunch; 2] {
    [
        MetalLaunch {
            name: "control: row projection q4 g64 at 1024 threads tf_row_projection_q4_f32",
            threads: 1024,
            tg_memory: 0,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "control: 36 KiB tf_ctl_big_tg",
            threads: 256,
            tg_memory: 36 * 1024,
            ..MetalLaunch::default()
        },
    ]
}

/// Every Metal launch's problems on every family we serve, printed; returns
/// how many.
///
/// Upstream: `registry.zig:456  pub fn checkMetal`.
pub fn check_metal(list: &[MetalLaunch], quiet: bool) -> usize {
    let mut out = String::new();
    let mut n = 0;
    for l in list {
        for f in &limits::APPLE {
            n += limits::metal(l, f, &mut out);
        }
    }
    if !quiet && !out.is_empty() {
        eprint!("{out}");
    }
    n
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

/// Living Weights' pending gradient records.
///
/// Upstream: `registry.zig:477  pub const gradient_pending`.
pub fn gradient_pending() -> [CudaRecord; 96] {
    super::registry_learning::gradient_pending()
}

/// Qwen's pending learning records.
///
/// Upstream: `registry.zig:478  pub const qwen_learning_pending`.
pub fn qwen_learning_pending() -> [CudaRecord; 34] {
    super::registry_learning::qwen_learning_pending()
}

/// GLM's sampling launches, flattened from upstream's `glm_pending.sampling`.
///
/// Upstream: `registry.zig:479  pub const glm_pending`.
pub fn glm_pending_sampling() -> [CudaRecord; 5] {
    super::registry_glm::glm_sampling_pending::sampling()
}

/// The CUDA kernels as launched, after the FlashNext records that precede them.
///
/// Upstream: `registry.zig:29  pub const cuda`.
#[allow(clippy::needless_update)] // generated rows spell every field
pub fn cuda() -> Vec<CudaRecord> {
    let mut out = super::registry_family_records::flashnext_cuda_records::cuda().to_vec();
    out.extend_from_slice(&[
    CudaRecord {
        launch: CudaLaunch {
            name: "embed_rows tf_embed_rows_bf16_copies",
            symbol: "tf_embed_rows_bf16_copies",
            image: "embed_rows",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "norms tf_rms_rows_sums",
            symbol: "tf_rms_rows_sums",
            image: "norms",
            threads: 1024,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 31,
                static_: 132,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 37,
                static_: 132,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 37,
                static_: 132,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 34,
                static_: 132,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 34,
                static_: 132,
                bound: 1024,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "route_rows tf_route_logits",
            symbol: "tf_route_logits",
            image: "route_rows",
            threads: 128,
            dynamic: 26112,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 39,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 39,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 35,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "route_rows tf_route_logits_few",
            symbol: "tf_route_logits_few",
            image: "route_rows",
            threads: 128,
            dynamic: 76032,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 31,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 35,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 37,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "route_rows tf_route_topk",
            symbol: "tf_route_topk",
            image: "route_rows",
            threads: 128,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 39,
                static_: 64,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 39,
                static_: 64,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 39,
                static_: 64,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 36,
                static_: 64,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 36,
                static_: 64,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "norms tf_rms_rows_bf16",
            symbol: "tf_rms_rows_bf16",
            image: "norms",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 79,
                static_: 32,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 79,
                static_: 32,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 79,
                static_: 32,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 80,
                static_: 32,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 80,
                static_: 32,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "norms tf_rms_rows",
            symbol: "tf_rms_rows",
            image: "norms",
            threads: 1024,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 132,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 46,
                static_: 132,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 46,
                static_: 132,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 45,
                static_: 132,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 45,
                static_: 132,
                bound: 1024,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "router tf_nemo_router",
            symbol: "tf_nemo_router",
            image: "nemotron_route",
            threads: 256,
            dynamic: 28800,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "latent tf_super_topk_few",
            symbol: "tf_super_topk_few",
            image: "nemotron_latent",
            threads: 1024,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 4352,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 38,
                static_: 4352,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 38,
                static_: 4352,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 30,
                static_: 4352,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 30,
                static_: 4352,
                bound: 1024,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmm_group cluster of 8",
            image: "qmm_group",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 35328,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 54,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 54,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 54,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmm_group one CTA a tile",
            image: "qmm_group",
            threads: 128,
            dynamic: 35328,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 54,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 54,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 54,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmm_prefill many bit-exact BF16 launch fusion",
            symbol: "tf_qmm_prefill_many",
            image: "qmm_prefill",
            threads: 256,
            min_sm: 121,
            dynamic: 62976,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 171,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 171,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 171,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 1024,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 130,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        later_pending: true,
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmm_prefill 2x2 bit-exact BF16 GB10 large tile",
            symbol: "_ZN14tf_qmm_prefill14prefill_kernelILi64ELi128ELi128ELi2ELi2ELi2ELb0EEEvPK13__nv_bfloat16PKjS3_S3_Pviiiiii",
            image: "qmm_prefill",
            threads: 128,
            dynamic: 41984,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 214,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 214,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        later_pending: true,
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "lane_gemv",
            image: "lane_gemv",
            threads: 128,
            dynamic: 35328,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 57,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 57,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "lane_gemv split-K",
            symbol: "tf_lane_gemv_split",
            image: "lane_gemv",
            threads: 128,
            dynamic: 17664,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 62,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 44,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 44,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "lane_gemv segmented split-K",
            symbol: "tf_lane_gemv_seg",
            image: "lane_gemv",
            threads: 128,
            dynamic: 17664,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 62,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 54,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 54,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "prompt16 FP4",
            symbol: "_ZN11tf_prompt1613prompt_kernelILi0ELi128ELi128ELi2ELi2ELi2ELb0EEEvPK13__nv_bfloat16PKhS5_fPviiiiii",
            image: "prompt16",
            threads: 128,
            dynamic: 41984,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 212,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 212,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "prompt16 FP8",
            symbol: "_ZN11tf_prompt1613prompt_kernelILi1ELi128ELi128ELi2ELi2ELi2ELb0EEEvPK13__nv_bfloat16PKhS5_fPviiiiii",
            image: "prompt16",
            threads: 128,
            dynamic: 49152,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 243,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 243,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 243,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 218,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 218,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "prompt16 FP4 fp32 out",
            symbol: "_ZN11tf_prompt1613prompt_kernelILi0ELi128ELi128ELi2ELi2ELi2ELb1EEEvPK13__nv_bfloat16PKhS5_fPviiiiii",
            image: "prompt16",
            threads: 128,
            dynamic: 41984,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 212,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 212,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "prompt16 FP4 lean",
            symbol: "_ZN11tf_prompt1611prompt_leanILi0ELi128ELi256ELi1ELi8ELi3ELi0EEEvPK13__nv_bfloat16PKhS5_fPviiiiiiS5_S5_fPKi",
            image: "prompt16",
            threads: 256,
            dynamic: 76848,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 253,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 253,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "prompt16 FP4 lean fp32 out",
            symbol: "_ZN11tf_prompt1611prompt_leanILi0ELi128ELi256ELi1ELi8ELi3ELi1EEEvPK13__nv_bfloat16PKhS5_fPviiiiiiS5_S5_fPKi",
            image: "prompt16",
            threads: 256,
            dynamic: 76848,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 251,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 251,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "prompt16 FP4 lean SwiGLU pair",
            symbol: "_ZN11tf_prompt1611prompt_leanILi0ELi128ELi256ELi1ELi8ELi3ELi2EEEvPK13__nv_bfloat16PKhS5_fPviiiiiiS5_S5_fPKi",
            image: "prompt16",
            threads: 256,
            dynamic: 76848,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 247,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 247,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP4 fp32 out 16-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi16ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 17408,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 88,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 88,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 94,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP4 fp32 out 16-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 17408,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 50,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 50,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP4 fp32 out 32-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi32ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 25600,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 106,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 106,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP4 fp32 out 32-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 25600,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 63,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 63,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP4 fp32 out 64-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 41984,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 148,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 148,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 180,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP4 fp32 out 64-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi64ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 41984,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP4 fp32 out fused slices",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 41984,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 182,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 182,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 228,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 16-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 25088,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 94,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 94,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 94,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 60,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 60,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 16-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 25088,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 69,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 69,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 69,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 58,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 58,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 32-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi32ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 33280,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 57,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 57,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 32-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi32ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 33280,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 64-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 49664,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 108,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 108,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 64-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi64ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 49664,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 103,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 103,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 64-row tile, fused slices",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 49664,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 229,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 229,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 229,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 159,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 159,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf reduce_kernel<false>",
            symbol: "_ZN7tf_qmmf13reduce_kernelILb0EEEvPKfPvxif",
            image: "qmmf",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8 fp32 out 16-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi16ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 24576,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 90,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 90,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 90,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 50,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 50,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8 fp32 out 16-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 24576,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8 fp32 out 32-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi32ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 92,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 92,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 92,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8 fp32 out 32-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8 fp32 out 64-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 49152,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 126,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8 fp32 out 64-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi64ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 49152,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8 fp32 out 64-row tile, fused slices",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 49152,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 179,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 179,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 179,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 141,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 141,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 fp32 out 16-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 25088,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 94,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 94,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 94,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 60,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 60,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 fp32 out 16-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 25088,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 69,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 69,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 69,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 58,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 58,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 fp32 out 32-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi32ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 33280,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 57,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 57,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 fp32 out 32-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 33280,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 fp32 out 64-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 49664,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 108,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 108,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 fp32 out 64-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi64ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 49664,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 103,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 103,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf MXFP8 fp32 out 64-row tile, fused slices",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 49664,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 229,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 229,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 229,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 159,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 159,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8G fp32 out 16-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 25600,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 92,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 92,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 92,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8G fp32 out 16-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 25600,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8G fp32 out 32-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi3ELi32ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 33792,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 116,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 116,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 116,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8G fp32 out 32-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi3ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 33792,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8G fp32 out 64-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi3ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 50176,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 164,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 108,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 108,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8G fp32 out 64-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi3ELi64ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 50176,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 122,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 122,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf FP8G fp32 out 64-row tile, fused slices",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi3ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 50176,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 196,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 196,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 196,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 157,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 157,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 fp32 out 16-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 40960,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 fp32 out 16-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 40960,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 fp32 out 32-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 49152,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 93,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 93,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 93,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 47,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 47,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 fp32 out 32-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 49152,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 fp32 out 64-row tile",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 65536,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 124,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 124,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 124,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 fp32 out 64-row tile, cluster of 8",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            cluster: 8,
            min_sm: 90,
            dynamic: 65536,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf BF16 fp32 out 64-row tile, fused slices",
            symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
            image: "qmmf",
            threads: 128,
            dynamic: 65536,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 180,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 180,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 180,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 143,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 143,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qmmf reduce_kernel<true>",
            symbol: "_ZN7tf_qmmf13reduce_kernelILb1EEEvPKfPvxif",
            image: "qmmf",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ck tf_ck4_up_relu2_few",
            symbol: "tf_ck4_up_relu2_few",
            image: "ck_experts",
            threads: 128,
            min_sm: 120,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 19,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 19,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 19,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 125,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 125,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ck tf_ck4_down_f32_few",
            symbol: "tf_ck4_down_f32_few",
            image: "ck_experts",
            threads: 128,
            min_sm: 120,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 24,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "mamba tf_nemo_scan",
            symbol: "tf_nemo_scan",
            image: "nemotron_mamba",
            threads: 128,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 138,
                static_: 41088,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 144,
                static_: 41088,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 144,
                static_: 41088,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 116,
                static_: 41088,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 116,
                static_: 41088,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "rank_sum tf_rank_sum",
            symbol: "tf_rank_sum",
            image: "rank_sum",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "vit vision_kernel<80, 8> (RADIO)",
            image: "prefill_attention",
            threads: 256,
            dynamic: 45056,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 143,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 143,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 143,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 122,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 122,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "vit full_kernel<72> (SigLIP2)",
            image: "prefill_attention",
            threads: 256,
            dynamic: 65536,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 158,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 158,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 158,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 169,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 169,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "vit tf_vit_layer_norm",
            symbol: "tf_vit_layer_norm",
            image: "vit",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 38,
                static_: 32,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 38,
                static_: 32,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 38,
                static_: 32,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 32,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 32,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "vit tf_vit_pointwise",
            symbol: "tf_vit_pointwise",
            image: "vit",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 14,
                static_: 0,
                bound: 256,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "vit tf_vit_bias",
            symbol: "tf_vit_bias",
            image: "vit",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 12,
                static_: 0,
                bound: 256,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "vit tf_vit_unshuffle",
            symbol: "tf_vit_unshuffle",
            image: "vit",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 29,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 32,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 32,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen_vision tf_qv_embed",
            symbol: "tf_qv_embed",
            image: "qwen_vision",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 33,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 33,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen_vision tf_qv_layernorm",
            symbol: "tf_qv_layernorm",
            image: "qwen_vision",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 23,
                static_: 132,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 26,
                static_: 132,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 26,
                static_: 132,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 23,
                static_: 132,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 23,
                static_: 132,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen_vision tf_qv_qkv_rope",
            symbol: "tf_qv_qkv_rope",
            image: "qwen_vision",
            threads: 128,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen_vision tf_qv_attention72",
            symbol: "tf_qv_attention72",
            image: "qwen_vision",
            threads: 64,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 180,
                static_: 18432,
                bound: 64,
                ..Usage::default()
            },
            Usage {
                regs: 180,
                static_: 18432,
                bound: 64,
                ..Usage::default()
            },
            Usage {
                regs: 180,
                static_: 18432,
                bound: 64,
                ..Usage::default()
            },
            Usage {
                regs: 186,
                static_: 18432,
                bound: 64,
                ..Usage::default()
            },
            Usage {
                regs: 186,
                static_: 18432,
                bound: 64,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen_vision tf_qv_attention64",
            symbol: "tf_qv_attention64",
            image: "qwen_vision",
            threads: 64,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 164,
                static_: 16384,
                bound: 64,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 16384,
                bound: 64,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 16384,
                bound: 64,
                ..Usage::default()
            },
            Usage {
                regs: 167,
                static_: 16384,
                bound: 64,
                ..Usage::default()
            },
            Usage {
                regs: 167,
                static_: 16384,
                bound: 64,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen_vision tf_qv_bias_gelu",
            symbol: "tf_qv_bias_gelu",
            image: "qwen_vision",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen_vision tf_qv_bias_residual",
            symbol: "tf_qv_bias_residual",
            image: "qwen_vision",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 12,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen_vision tf_qv_bias_cast",
            symbol: "tf_qv_bias_cast",
            image: "qwen_vision",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 12,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen_vision tf_qv_splice",
            symbol: "tf_qv_splice",
            image: "qwen_vision",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 13,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 13,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 13,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_attn_prep_media",
            symbol: "fn_attn_prep_media",
            image: "flashnext_attn",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 34,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 34,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 30,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 30,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_qsa_pool_media",
            symbol: "fn_qsa_pool_media",
            image: "flashnext_attn",
            threads: 128,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 1152,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 1152,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 1152,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 39,
                static_: 1152,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 39,
                static_: 1152,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_rot_in",
            symbol: "tf_exl3_rot_in",
            image: "exl3_linear",
            threads: 128,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 19,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_2_2_4",
            symbol: "tf_exl3_linear_2_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 152,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 152,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_4_2_4",
            symbol: "tf_exl3_linear_4_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 152,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 152,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_6_2_4",
            symbol: "tf_exl3_linear_6_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 155,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 155,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_8_2_4",
            symbol: "tf_exl3_linear_8_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 154,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 154,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_10_2_4",
            symbol: "tf_exl3_linear_10_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_12_2_4",
            symbol: "tf_exl3_linear_12_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_14_2_4",
            symbol: "tf_exl3_linear_14_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_16_2_4",
            symbol: "tf_exl3_linear_16_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 125,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 125,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_3_2_4",
            symbol: "tf_exl3_linear_3_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 153,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 153,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_5_2_4",
            symbol: "tf_exl3_linear_5_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 155,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 155,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_7_2_4",
            symbol: "tf_exl3_linear_7_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_9_2_4",
            symbol: "tf_exl3_linear_9_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_11_2_4",
            symbol: "tf_exl3_linear_11_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_13_2_4",
            symbol: "tf_exl3_linear_13_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_2_1_4",
            symbol: "tf_exl3_linear_2_1_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 153,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 153,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_4_1_4",
            symbol: "tf_exl3_linear_4_1_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 153,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 153,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_6_1_4",
            symbol: "tf_exl3_linear_6_1_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 154,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 154,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_8_1_4",
            symbol: "tf_exl3_linear_8_1_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 150,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 150,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_10_1_4",
            symbol: "tf_exl3_linear_10_1_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_12_1_4",
            symbol: "tf_exl3_linear_12_1_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_14_1_4",
            symbol: "tf_exl3_linear_14_1_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 166,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 166,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_16_1_4",
            symbol: "tf_exl3_linear_16_1_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 123,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 123,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_2_0_4",
            symbol: "tf_exl3_linear_2_0_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 151,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 151,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_4_0_4",
            symbol: "tf_exl3_linear_4_0_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 151,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 151,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_6_0_4",
            symbol: "tf_exl3_linear_6_0_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 158,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 158,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_8_0_4",
            symbol: "tf_exl3_linear_8_0_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 159,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 159,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_10_0_4",
            symbol: "tf_exl3_linear_10_0_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_12_0_4",
            symbol: "tf_exl3_linear_12_0_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_14_0_4",
            symbol: "tf_exl3_linear_14_0_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_16_0_4",
            symbol: "tf_exl3_linear_16_0_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_2_2_8",
            symbol: "tf_exl3_linear_2_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 196,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 196,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 196,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_4_2_8",
            symbol: "tf_exl3_linear_4_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 196,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 196,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 196,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_6_2_8",
            symbol: "tf_exl3_linear_6_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 159,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 161,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 161,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_8_2_8",
            symbol: "tf_exl3_linear_8_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 202,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 202,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 202,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_10_2_8",
            symbol: "tf_exl3_linear_10_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 178,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 178,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 178,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 223,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 223,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_12_2_8",
            symbol: "tf_exl3_linear_12_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 181,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 181,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 181,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 222,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 222,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_14_2_8",
            symbol: "tf_exl3_linear_14_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 225,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 225,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 225,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_16_2_8",
            symbol: "tf_exl3_linear_16_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 214,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 214,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 214,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 124,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 124,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_3_2_8",
            symbol: "tf_exl3_linear_3_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 159,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 161,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 161,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_5_2_8",
            symbol: "tf_exl3_linear_5_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 160,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 161,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 161,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_7_2_8",
            symbol: "tf_exl3_linear_7_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 179,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 179,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 179,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 232,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 232,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_9_2_8",
            symbol: "tf_exl3_linear_9_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 176,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 177,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 177,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 220,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 220,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_11_2_8",
            symbol: "tf_exl3_linear_11_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 181,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 181,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 181,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 222,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 222,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_13_2_8",
            symbol: "tf_exl3_linear_13_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 216,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 216,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 216,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_2_1_8",
            symbol: "tf_exl3_linear_2_1_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 224,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 224,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 224,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_4_1_8",
            symbol: "tf_exl3_linear_4_1_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 224,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 224,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 224,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_6_1_8",
            symbol: "tf_exl3_linear_6_1_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 160,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 161,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 161,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_8_1_8",
            symbol: "tf_exl3_linear_8_1_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 225,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 225,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 225,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_10_1_8",
            symbol: "tf_exl3_linear_10_1_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 203,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 203,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 203,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 224,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 224,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_12_1_8",
            symbol: "tf_exl3_linear_12_1_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 200,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 200,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 200,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 220,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 220,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_14_1_8",
            symbol: "tf_exl3_linear_14_1_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 227,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 227,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 227,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_16_1_8",
            symbol: "tf_exl3_linear_16_1_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 218,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 218,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 218,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 122,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 122,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_2_0_8",
            symbol: "tf_exl3_linear_2_0_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 222,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 222,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 222,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_4_0_8",
            symbol: "tf_exl3_linear_4_0_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 222,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 222,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 222,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_6_0_8",
            symbol: "tf_exl3_linear_6_0_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 159,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 161,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 161,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_8_0_8",
            symbol: "tf_exl3_linear_8_0_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 228,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 228,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 228,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_10_0_8",
            symbol: "tf_exl3_linear_10_0_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 196,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 196,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 196,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 223,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 223,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_12_0_8",
            symbol: "tf_exl3_linear_12_0_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 198,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 198,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 198,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 226,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 226,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_14_0_8",
            symbol: "tf_exl3_linear_14_0_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 225,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 225,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 225,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_16_0_8",
            symbol: "tf_exl3_linear_16_0_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 220,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 220,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 220,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 125,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 125,
                static_: 128,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_experts tf_exl3_group",
            symbol: "tf_exl3_group",
            image: "exl3_experts",
            threads: 1024,
            dynamic: 49152,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 128,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 42,
                static_: 128,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 42,
                static_: 128,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 42,
                static_: 128,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 42,
                static_: 128,
                bound: 1024,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_experts tf_exl3_experts_rot_in",
            symbol: "tf_exl3_experts_rot_in",
            image: "exl3_experts",
            threads: 32,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 19,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 19,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_experts tf_exl3_grouped_0",
            symbol: "tf_exl3_grouped_0",
            image: "exl3_experts",
            threads: 128,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 128,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 149,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 149,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
        ],
        later_pending: true,
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_experts tf_exl3_grouped_1",
            symbol: "tf_exl3_grouped_1",
            image: "exl3_experts",
            threads: 128,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 128,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 127,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 127,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 157,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 157,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
        ],
        later_pending: true,
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_experts tf_exl3_grouped_2",
            symbol: "tf_exl3_grouped_2",
            image: "exl3_experts",
            threads: 128,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 128,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 145,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 145,
                static_: 32832,
                bound: 0,
                ..Usage::default()
            },
        ],
        later_pending: true,
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_experts tf_exl3_gateup_epilogue",
            symbol: "tf_exl3_gateup_epilogue",
            image: "exl3_experts",
            threads: 32,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_experts tf_exl3_down_combine",
            symbol: "tf_exl3_down_combine",
            image: "exl3_experts",
            threads: 1024,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 16384,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 16384,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 40,
                static_: 16384,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 44,
                static_: 16384,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 44,
                static_: 16384,
                bound: 0,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_experts tf_exl3_plan_rotate",
            symbol: "tf_exl3_plan_rotate",
            image: "exl3_experts",
            threads: 32,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 33,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 33,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 31,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 31,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_experts tf_exl3_plan_finish",
            symbol: "tf_exl3_plan_finish",
            image: "exl3_experts",
            threads: 32,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_experts tf_exl3_prompt_rotate",
            symbol: "tf_exl3_prompt_rotate",
            image: "exl3_experts",
            threads: 32,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_candidate tf_exl3_tc_0",
            symbol: "tf_exl3_tc_0",
            image: "exl3_candidate",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 128,
                static_: 8196,
                bound: 256,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_candidate tf_exl3_tc_1",
            symbol: "tf_exl3_tc_1",
            image: "exl3_candidate",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 128,
                static_: 8196,
                bound: 256,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_candidate tf_exl3_tc_2",
            symbol: "tf_exl3_tc_2",
            image: "exl3_candidate",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 128,
                static_: 8196,
                bound: 256,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_candidate tf_exl3_prompt_0",
            symbol: "tf_exl3_prompt_0",
            image: "exl3_candidate",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 80,
                static_: 32768,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 80,
                static_: 32768,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 80,
                static_: 32768,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 75,
                static_: 32768,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 75,
                static_: 32768,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_candidate tf_exl3_prompt_1",
            symbol: "tf_exl3_prompt_1",
            image: "exl3_candidate",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 80,
                static_: 32768,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 80,
                static_: 32768,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 80,
                static_: 32768,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 76,
                static_: 32768,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 76,
                static_: 32768,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_candidate tf_exl3_prompt_2",
            symbol: "tf_exl3_prompt_2",
            image: "exl3_candidate",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 80,
                static_: 32768,
                bound: 256,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_candidate tf_exl3_rotate_f",
            symbol: "tf_exl3_rotate_f",
            image: "exl3_candidate",
            threads: 32,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 28,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_candidate tf_exl3_rotate_h",
            symbol: "tf_exl3_rotate_h",
            image: "exl3_candidate",
            threads: 32,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 26,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_candidate tf_exl3_codebook",
            symbol: "tf_exl3_codebook",
            image: "exl3_candidate",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 6,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 6,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 6,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 8,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 8,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_candidate tf_exl3_unpack",
            symbol: "tf_exl3_unpack",
            image: "exl3_candidate",
            threads: 32,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 31,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
            Usage {
                regs: 31,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
            Usage {
                regs: 31,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
            Usage {
                regs: 21,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
            Usage {
                regs: 21,
                static_: 0,
                bound: 32,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "experts3 decode pair",
            symbol: "_ZN11tf_experts313expert_kernelILi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i",
            image: "experts3",
            threads: 128,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::default()
            };
            SMS.len()
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "experts3 decode down",
            symbol: "_ZN11tf_experts313expert_kernelILi1ELi0ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i",
            image: "experts3",
            threads: 128,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 196,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 197,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 197,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 190,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 190,
                static_: 0,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "experts3 decode split",
            symbol: "_ZN11tf_experts312split_kernelILi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i",
            image: "experts3",
            threads: 128,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 254,
                static_: 25600,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 25600,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 25600,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 25600,
                bound: 128,
                ..Usage::default()
            },
            Usage {
                regs: 255,
                static_: 25600,
                bound: 128,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "experts3_prefill pair",
            symbol: "_ZN19tf_experts3_prefill14prefill_kernelILi2ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i",
            image: "experts3_prefill",
            threads: 256,
            dynamic: 46080,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 179,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 179,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 179,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 146,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 146,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "experts3_prefill down",
            symbol: "_ZN19tf_experts3_prefill14prefill_kernelILi1ELi3ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i",
            image: "experts3_prefill",
            threads: 256,
            dynamic: 47104,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 98,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
            Usage {
                regs: 98,
                static_: 0,
                bound: 256,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "experts3 tf_experts3_widen",
            symbol: "tf_experts3_widen",
            image: "experts3",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "experts3 tf_experts3_planes",
            symbol: "tf_experts3_planes",
            image: "experts3",
            threads: 256,
            ..CudaLaunch::default()
        },
        usage: [
            Usage {
                regs: 26,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::default()
            },
        ],
        ..CudaRecord::default()
    },
    ]);
    out.extend_from_slice(&super::registry_joins::cuda_after());
    out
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
    /// Upstream: `registry.zig:465  test "the registered launches fit every
    /// Apple family and every SM, and each planted control breaks one"`.
    #[test]
    fn the_registered_launches_fit_and_each_control_breaks_one() {
        assert_eq!(check_metal(&metal(), false), 0);
        for l in metal_controls() {
            assert!(check_metal(&[l], true) > 0);
        }
        assert_eq!(check_cuda(&cuda(), false), 0);
        for r in cuda_controls() {
            assert!(check_cuda(&[r], true) > 0);
        }
    }

    #[test]
    fn the_registered_cuda_table_is_whole() {
        assert_eq!(
            cuda().len(),
            crate::contract::registry_family_records::flashnext_cuda_records::cuda().len()
                + 175
                + crate::contract::registry_joins::cuda_after().len()
        );
    }

    #[test]
    fn the_registered_metal_table_is_whole() {
        assert_eq!(
            metal().len(),
            crate::contract::registry_joins::metal_before().len() + 169
        );
    }
}

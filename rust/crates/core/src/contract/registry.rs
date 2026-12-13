//! The registered launches gate 5 checks: each one's threads and memory, and
//! the limits its compiles recorded.
//!
//! Partial port of `zig/src/core/contract/registry.zig` (529 lines): the
//! release selection, the per-record check and the planted controls. The
//! usage-override lookup (`usageFor`) follows when its pending-record tables
//! land.

use super::limits::{self, Nvcc};
use super::registry_shared_attention::{CudaRecord, Override};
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
/// Upstream: `registry.zig:222  pub fn setFor`. The global `cuda_sets` are a
/// parameter here until `registry_cuda_sets` lands.
pub fn set_for(release: Option<Nvcc>, sets: &[CudaSet<'_>]) -> Nvcc {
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
        assert_eq!(set_for(None, &sets), CUDA_RELEASE);
        assert_eq!(
            set_for(
                Some(limits::Nvcc {
                    major: 13,
                    minor: 1
                }),
                &sets
            ),
            CUDA_RELEASE
        );
        assert_eq!(
            set_for(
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
            set_for(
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

//! GLM sampling resources from nvcc 13.0 and independent later compiler sets.
//!
//! Port of `zig/src/core/contract/glm_sampling_pending.zig` (20 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

/// Shared sampling and GLM greedy launches: prompt scoring, grammar-constrained
/// draws and MTP drafts' chances.
pub const SAMPLING: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "sample tf_draw",
            symbol: "tf_draw",
            image: "sample",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 52,
                static_: 9752,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 9752,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 9752,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 9752,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 9752,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "sample tf_logprob_rows",
            symbol: "tf_logprob_rows",
            image: "sample",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 27,
                static_: 520,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 520,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 520,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 520,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 520,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "sample tf_grammar_mask",
            symbol: "tf_grammar_mask",
            image: "sample",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 28,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_top1",
            symbol: "tf_glm_top1",
            image: "glm_glue",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 29,
                static_: 8192,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 8192,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 8192,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 8192,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 8192,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_top1_sums",
            symbol: "tf_glm_top1_sums",
            image: "glm_glue",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 8192,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 8192,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 8192,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 8192,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 8192,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn glm_sampling_has_measured_13_0_resources_on_every_target() {
    use crate::contract::registry;
    for r in SAMPLING {
        for u in r.usage {
            assert!(u.regs > 0);
        }
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}

//! Hy4-flash paged MLA (`hy4_mla_paged`, `hy4_mla_attn_paged`, `hy4_mla_c2`) 5-SM launch records (`nvcc 13.0`).
//!
//! Port of `zig/src/core/contract/hy4_mla_paged_records.zig` (45 lines). `sameS`'s
//! per-SM usage tuples are expanded in place; upstream's walk also checks the
//! launch against `registry.all_cuda`, whose union is unported, so the port
//! pins the fit check.

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_paged tf_hy4_mla_absorb",
            symbol: "tf_hy4_mla_absorb",
            image: "hy4_mla_paged",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 104,
                static_: 12288,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 106,
                static_: 12288,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 106,
                static_: 12288,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 88,
                static_: 12288,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 94,
                static_: 12288,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_paged tf_hy4_mla_attn",
            symbol: "tf_hy4_mla_attn",
            image: "hy4_mla_paged",
            threads: 256,
            dynamic: 56672,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_paged tf_hy4_mla_attn_rows",
            symbol: "tf_hy4_mla_attn_rows",
            image: "hy4_mla_paged",
            threads: 256,
            dynamic: 56672,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 74,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 77,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 77,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_paged tf_hy4_mla_value",
            symbol: "tf_hy4_mla_value",
            image: "hy4_mla_paged",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 60,
                static_: 8320,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 8320,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 8320,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 8320,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 8320,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_paged tf_hy4_mla_post",
            symbol: "tf_hy4_mla_post",
            image: "hy4_mla_paged",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 40,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_attn_paged hy4_mla_dec_x16",
            symbol: "hy4_mla_dec_x16",
            image: "hy4_mla_attn_paged",
            threads: 256,
            dynamic: 81552,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 125,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 130,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 130,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_attn_paged hy4_mla_dec_x16_rows",
            symbol: "hy4_mla_dec_x16_rows",
            image: "hy4_mla_attn_paged",
            threads: 256,
            dynamic: 81552,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 127,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 132,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 132,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_attn_paged hy4_mla_dec_x16_qreg",
            symbol: "hy4_mla_dec_x16_qreg",
            image: "hy4_mla_attn_paged",
            threads: 256,
            dynamic: 48896,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_attn_paged hy4_mla_dec_x16_qreg_rows",
            symbol: "hy4_mla_dec_x16_qreg_rows",
            image: "hy4_mla_attn_paged",
            threads: 256,
            dynamic: 48896,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_attn_paged hy4_mla_fold",
            symbol: "hy4_mla_fold",
            image: "hy4_mla_attn_paged",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 64,
                static_: 16640,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 16640,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 16640,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 16640,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 16640,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_attn_paged hy4_mla_dec_x16_paged",
            symbol: "hy4_mla_dec_x16_paged",
            image: "hy4_mla_attn_paged",
            threads: 256,
            dynamic: 81552,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 125,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 132,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 132,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_attn_paged hy4_mla_dec_x16_qreg_paged",
            symbol: "hy4_mla_dec_x16_qreg_paged",
            image: "hy4_mla_attn_paged",
            threads: 256,
            dynamic: 48896,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_c2 hy4c2_absorb_d1_x",
            symbol: "hy4c2_absorb_d1_x",
            image: "hy4_mla_c2",
            threads: 128,
            dynamic: 5632,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 82,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 82,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 82,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_c2 hy4c2_absorb_d2_x",
            symbol: "hy4c2_absorb_d2_x",
            image: "hy4_mla_c2",
            threads: 128,
            dynamic: 8704,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 92,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 92,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 92,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 88,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 88,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_c2 hy4c2_absorb_p_x",
            symbol: "hy4c2_absorb_p_x",
            image: "hy4_mla_c2",
            threads: 256,
            dynamic: 33792,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 124,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_c2 hy4c2_expand_d1_f32lat",
            symbol: "hy4c2_expand_d1_f32lat",
            image: "hy4_mla_c2",
            threads: 128,
            dynamic: 27136,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 109,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 109,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 109,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 118,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 118,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_c2 hy4c2_expand_d2_f32lat",
            symbol: "hy4c2_expand_d2_f32lat",
            image: "hy4_mla_c2",
            threads: 128,
            dynamic: 51712,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 113,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 113,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 113,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_c2 hy4c2_expand_d4k64s2_f32lat",
            symbol: "hy4c2_expand_d4k64s2_f32lat",
            image: "hy4_mla_c2",
            threads: 128,
            dynamic: 27136,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 94,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 94,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 94,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_mla_c2 hy4c2_expand_p_f32lat",
            symbol: "hy4c2_expand_p_f32lat",
            image: "hy4_mla_c2",
            threads: 256,
            dynamic: 46080,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn hy4_paged_mla_cuda_every_launch_fits_every_sm() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}

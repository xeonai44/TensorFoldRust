//! Hy4-flash router (`hy4_route`), row helpers (`hy4_rows`), and DFly2 glue (`hy4_dfly2_glue`) 5-SM records.
//!
//! Port of `zig/src/core/contract/hy4_route_rows_records.zig` (52 lines).
//! `sameS`'s per-SM usage tuples are expanded in place; upstream's walk also
//! checks each launch against `registry.all_cuda`, whose base table is still
//! partial, so the port pins the fit check.

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_route tf_hy4_route_m4",
            symbol: "tf_hy4_route_m4",
            image: "hy4_route",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 56,
                static_: 6144,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 6144,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 6144,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 6144,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 6144,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_route tf_hy4_route_m4_plan1",
            symbol: "tf_hy4_route_m4_plan1",
            image: "hy4_route",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 56,
                static_: 6144,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 6144,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 6144,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 6144,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 6144,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_wide",
            symbol: "hy4_rows_wide",
            image: "hy4_rows",
            threads: 256,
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
            name: "hy4_rows hy4_rows_narrow",
            symbol: "hy4_rows_narrow",
            image: "hy4_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 54,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_argmax",
            symbol: "hy4_rows_argmax",
            image: "hy4_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 20,
                static_: 96,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 96,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 96,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 96,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 96,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_slice_bf16",
            symbol: "hy4_rows_slice_bf16",
            image: "hy4_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_interleave2_bf16",
            symbol: "hy4_rows_interleave2_bf16",
            image: "hy4_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_slice_f32",
            symbol: "hy4_rows_slice_f32",
            image: "hy4_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_comb_swiglu_bf16",
            symbol: "hy4_rows_comb_swiglu_bf16",
            image: "hy4_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 17,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 17,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 17,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 17,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 17,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_kv_write",
            symbol: "hy4_rows_kv_write",
            image: "hy4_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 25,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_q_rope",
            symbol: "hy4_rows_q_rope",
            image: "hy4_rows",
            threads: 32,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 26,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_f32_to_bf16",
            symbol: "hy4_rows_f32_to_bf16",
            image: "hy4_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 25,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_interleave_bf16",
            symbol: "hy4_rows_interleave_bf16",
            image: "hy4_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_kv_write_ex",
            symbol: "hy4_rows_kv_write_ex",
            image: "hy4_rows",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 25,
                static_: 16,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 16,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 16,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 16,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 16,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_kv_write_paged",
            symbol: "hy4_rows_kv_write_paged",
            image: "hy4_rows",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 26,
                static_: 16,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 16,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 16,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 16,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 16,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_q_rope_mrope",
            symbol: "hy4_rows_q_rope_mrope",
            image: "hy4_rows",
            threads: 32,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 27,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_splice_streams",
            symbol: "hy4_rows_splice_streams",
            image: "hy4_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_vit_qkv",
            symbol: "hy4_rows_vit_qkv",
            image: "hy4_rows",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_vit_merge_gather",
            symbol: "hy4_rows_vit_merge_gather",
            image: "hy4_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_rows hy4_rows_vit_append_newline",
            symbol: "hy4_rows_vit_append_newline",
            image: "hy4_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_dfly2_glue hy4_dfly_dual_rmsnorm_cat_s1",
            symbol: "hy4_dfly_dual_rmsnorm_cat_s1",
            image: "hy4_dfly2_glue",
            threads: 384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 29,
                static_: 48,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 48,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 48,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 48,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 48,
                bound: 384,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_dfly2_glue hy4_dfly_fusion_gated_add_s1",
            symbol: "hy4_dfly_fusion_gated_add_s1",
            image: "hy4_dfly2_glue",
            threads: 384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 40,
                static_: 48,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 48,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 48,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 48,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 48,
                bound: 384,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_dfly2_glue hy4_dfly_sublayer_boundary_s1",
            symbol: "hy4_dfly_sublayer_boundary_s1",
            image: "hy4_dfly2_glue",
            threads: 384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 40,
                static_: 96,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 96,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 96,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 96,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 96,
                bound: 384,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_dfly2_glue hy4_dfly_extend_topk_k",
            symbol: "hy4_dfly_extend_topk_k",
            image: "hy4_dfly2_glue",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_dfly2_glue hy4_dfly_pick_argmax",
            symbol: "hy4_dfly_pick_argmax",
            image: "hy4_dfly2_glue",
            threads: 64,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 12,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 14,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 14,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_dfly2_glue hy4_dfly_gather_hidden",
            symbol: "hy4_dfly_gather_hidden",
            image: "hy4_dfly2_glue",
            threads: 384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 16,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn hy4_route_rows_and_dfly2_glue_cuda_every_launch_fits_every_sm() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}

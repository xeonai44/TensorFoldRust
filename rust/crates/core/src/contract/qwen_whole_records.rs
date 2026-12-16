//! nvcc 13.0 five-SM usage for separate whole-window, paged prompt and join rows ABIs.
//!
//! Port of `zig/src/core/contract/qwen_whole_records.zig` (129 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_attn_rows8_mt2",
            symbol: "tf_q35_attn_rows8_mt2",
            image: "qwen35_kv8",
            threads: 128,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 242,
                static_: 36992,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 243,
                static_: 36992,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_attn_rows8_mt2_whole",
            symbol: "tf_q35_attn_rows8_mt2_whole",
            image: "qwen35_kv8",
            threads: 128,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 239,
                static_: 36992,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 239,
                static_: 36992,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_attn_partial_whole",
            symbol: "tf_q35_attn_partial_whole",
            image: "qwen35",
            threads: 128,
            dynamic: 65536,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 167,
                static_: 11648,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 11648,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 11648,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 11648,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 11648,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_attn_rows_whole",
            symbol: "tf_q35_attn_rows_whole",
            image: "qwen35",
            threads: 256,
            dynamic: 65536,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 254,
                static_: 6912,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 6912,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 6912,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 244,
                static_: 6912,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 244,
                static_: 6912,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_attn_partial8_whole",
            symbol: "tf_q35_attn_partial8_whole",
            image: "qwen35_kv8",
            threads: 128,
            dynamic: 0,
            opt_in: false,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 199,
                static_: 44672,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 199,
                static_: 44672,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 208,
                static_: 44672,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 197,
                static_: 44672,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 197,
                static_: 44672,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_attn_rows8_whole",
            symbol: "tf_q35_attn_rows8_whole",
            image: "qwen35_kv8",
            threads: 256,
            dynamic: 0,
            opt_in: false,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 255,
                static_: 39936,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 39936,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 39936,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 243,
                static_: 39936,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 243,
                static_: 39936,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_attn_rows_join",
            symbol: "tf_q35_attn_rows_join",
            image: "qwen35",
            threads: 256,
            dynamic: 65536,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 255,
                static_: 7168,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 7168,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 7168,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 249,
                static_: 7168,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 249,
                static_: 7168,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_attn_rows8_join",
            symbol: "tf_q35_attn_rows8_join",
            image: "qwen35_kv8",
            threads: 256,
            dynamic: 0,
            opt_in: false,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 254,
                static_: 40192,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 40192,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 40192,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 243,
                static_: 40192,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 243,
                static_: 40192,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "_ZN20tf_prefill_attention19hpattn_whole_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifi",
            symbol: "_ZN20tf_prefill_attention19hpattn_whole_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifi",
            image: "prefill_attention",
            threads: 256,
            dynamic: 98304,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 254,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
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
            name: "_ZN20tf_prefill_attention20hpattn8_whole_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifi",
            symbol: "_ZN20tf_prefill_attention20hpattn8_whole_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifi",
            image: "prefill_attention",
            threads: 256,
            dynamic: 98304,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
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
            name: "_ZN20tf_prefill_attention13hpattn_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi",
            symbol: "_ZN20tf_prefill_attention13hpattn_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi",
            image: "prefill_attention",
            threads: 256,
            dynamic: 98304,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 251,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 251,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 251,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 233,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 233,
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
            name: "_ZN20tf_prefill_attention18hpattn_p256_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi",
            symbol: "_ZN20tf_prefill_attention18hpattn_p256_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi",
            image: "prefill_attention",
            threads: 256,
            dynamic: 98304,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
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
            name: "_ZN20tf_prefill_attention22hpattn_p256_ids_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi",
            symbol: "_ZN20tf_prefill_attention22hpattn_p256_ids_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi",
            image: "prefill_attention",
            threads: 256,
            dynamic: 101376,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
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
            name: "_ZN20tf_prefill_attention14hpattn8_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi",
            symbol: "_ZN20tf_prefill_attention14hpattn8_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi",
            image: "prefill_attention",
            threads: 256,
            dynamic: 98304,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn attention_receipts_fit_their_target_sms_and_retain_compiler_specific_qualification() {
    use crate::contract::registry;
    for r in RECORDS {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}

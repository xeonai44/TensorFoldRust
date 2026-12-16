//! GLM-5.3-Flash's packed matmul, DFlash2, float32 norm weights and KV pages, with every SM's compile records.
//!
//! Port of `zig/src/core/contract/glm_cuda_records.zig` (98 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_router_tile",
            symbol: "tf_glm_router_tile",
            image: "glm_glue",
            threads: 128,
            dynamic: 27648,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 34,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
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
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_topk",
            symbol: "tf_glm_topk",
            image: "glm_glue",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 66,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 66,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 68,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 68,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_combine_tail",
            symbol: "tf_glm_combine_tail",
            image: "glm_glue",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm16_16",
            symbol: "glm_mm16_16",
            image: "glm_mm",
            threads: 128,
            dynamic: 31104,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 95,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 52,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 52,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm16_32",
            symbol: "glm_mm16_32",
            image: "glm_mm",
            threads: 128,
            dynamic: 37248,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 95,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm16_64",
            symbol: "glm_mm16_64",
            image: "glm_mm",
            threads: 256,
            dynamic: 49536,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 95,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm16_128",
            symbol: "glm_mm16_128",
            image: "glm_mm",
            threads: 256,
            dynamic: 74112,
            opt_in: true,
            min_sm: 80,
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
                regs: 100,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 100,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm_tile16",
            symbol: "glm_mm_tile16",
            image: "glm_mm",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm4_16",
            symbol: "glm_mm4_16",
            image: "glm_mm",
            threads: 128,
            dynamic: 12672,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 50,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 50,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm4_32",
            symbol: "glm_mm4_32",
            image: "glm_mm",
            threads: 128,
            dynamic: 18816,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 124,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 65,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 65,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm4_64",
            symbol: "glm_mm4_64",
            image: "glm_mm",
            threads: 256,
            dynamic: 31104,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
            Usage {
                regs: 80,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm4_128",
            symbol: "glm_mm4_128",
            image: "glm_mm",
            threads: 256,
            dynamic: 55680,
            opt_in: true,
            min_sm: 80,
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
                regs: 106,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 106,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm_tile4",
            symbol: "glm_mm_tile4",
            image: "glm_mm",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm6_16",
            symbol: "glm_mm6_16",
            image: "glm_mm",
            threads: 128,
            dynamic: 15744,
            opt_in: true,
            min_sm: 80,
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
                regs: 91,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 91,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 54,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 54,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm6_32",
            symbol: "glm_mm6_32",
            image: "glm_mm",
            threads: 128,
            dynamic: 21888,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 70,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 70,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm6_64",
            symbol: "glm_mm6_64",
            image: "glm_mm",
            threads: 256,
            dynamic: 34176,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 97,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 91,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 91,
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm6_128",
            symbol: "glm_mm6_128",
            image: "glm_mm",
            threads: 256,
            dynamic: 58752,
            opt_in: true,
            min_sm: 80,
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
                regs: 106,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 106,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm_tile6",
            symbol: "glm_mm_tile6",
            image: "glm_mm",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm8_16",
            symbol: "glm_mm8_16",
            image: "glm_mm",
            threads: 128,
            dynamic: 18816,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 93,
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
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm8_32",
            symbol: "glm_mm8_32",
            image: "glm_mm",
            threads: 128,
            dynamic: 24960,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 68,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 68,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm8_64",
            symbol: "glm_mm8_64",
            image: "glm_mm",
            threads: 256,
            dynamic: 37248,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 92,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 92,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 92,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm8_128",
            symbol: "glm_mm8_128",
            image: "glm_mm",
            threads: 256,
            dynamic: 61824,
            opt_in: true,
            min_sm: 80,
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
                regs: 106,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 106,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm_tile8",
            symbol: "glm_mm_tile8",
            image: "glm_mm",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm16_rows",
            symbol: "glm_mm16_rows",
            image: "glm_mm",
            threads: 256,
            dynamic: 74112,
            opt_in: true,
            min_sm: 80,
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
                regs: 99,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 99,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_mm_reduce",
            symbol: "glm_mm_reduce",
            image: "glm_mm",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "df_tap",
            symbol: "df_tap",
            image: "glm_dflash",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 15,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 15,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 15,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "df_block_qkv",
            symbol: "df_block_qkv",
            image: "glm_dflash",
            threads: 64,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 8,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 8,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 8,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 8,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 8,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "df_ctx_kv",
            symbol: "df_ctx_kv",
            image: "glm_dflash",
            threads: 64,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 8,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 8,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 8,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 8,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 8,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "df_conv",
            symbol: "df_conv",
            image: "glm_dflash",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 20,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "df_swiglu",
            symbol: "df_swiglu",
            image: "glm_dflash",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 22,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "df_attn_part",
            symbol: "df_attn_part",
            image: "glm_dflash",
            threads: 256,
            min_sm: 80,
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
                regs: 75,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 75,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "df_attn_merge",
            symbol: "df_attn_merge",
            image: "glm_dflash",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 39,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "df_sumn",
            symbol: "df_sumn",
            image: "glm_dflash",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "df_top16_part",
            symbol: "df_top16_part",
            image: "glm_dflash",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "df_top16_merge",
            symbol: "df_top16_merge",
            image: "glm_dflash",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 23,
                static_: 8416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 8416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 8416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 8416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 8416,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "df_gsum",
            symbol: "df_gsum",
            image: "glm_dflash",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_rmsnorm_4096_f32w",
            symbol: "tf_glm_rmsnorm_4096_f32w",
            image: "glm_glue",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 44,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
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
            name: "glm_glue tf_glm_hc_finish_f32w",
            symbol: "tf_glm_hc_finish_f32w",
            image: "glm_glue",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 80,
                static_: 48,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 48,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 48,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 48,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 48,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_lat_write",
            symbol: "tf_glm_lat_write",
            image: "glm_glue",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 13,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 13,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 13,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_pool_keys",
            symbol: "tf_glm_pool_keys",
            image: "glm_glue",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 25,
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_scores",
            symbol: "tf_glm_scores",
            image: "glm_glue",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 122,
                static_: 32768,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 131,
                static_: 32768,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 131,
                static_: 32768,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 154,
                static_: 32768,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 154,
                static_: 32768,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_index tf_glm_index_scores",
            symbol: "tf_glm_index_scores",
            image: "glm_index",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 125,
                static_: 32768,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 32768,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 32768,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 32768,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 32768,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_index tf_glm_index_pools",
            symbol: "tf_glm_index_pools",
            image: "glm_index",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 62,
                static_: 33864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 33864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 33864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 59,
                static_: 33864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 59,
                static_: 33864,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_select_rows",
            symbol: "tf_glm_select_rows",
            image: "glm_glue",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 40,
                static_: 1072,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 1072,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 1072,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 1072,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 1072,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_select_rows_wide",
            symbol: "tf_glm_select_rows_wide",
            image: "glm_glue",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 1296,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 1296,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 1296,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 54,
                static_: 1296,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 1296,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_dsel_scan",
            symbol: "tf_glm_dsel_scan",
            image: "glm_glue",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 60,
                static_: 1040,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 1040,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 1040,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 1040,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 1040,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_dsel_merge",
            symbol: "tf_glm_dsel_merge",
            image: "glm_glue",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 57,
                static_: 34064,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 34064,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 34064,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 34064,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 34064,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_chunks_16",
            symbol: "tf_glm_chunks_16",
            image: "glm_glue",
            threads: 256,
            dynamic: 83328,
            opt_in: true,
            min_sm: 80,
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
                regs: 123,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 123,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_chunks_32",
            symbol: "tf_glm_chunks_32",
            image: "glm_glue",
            threads: 256,
            dynamic: 101120,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 150,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 150,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 150,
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
            name: "glm_ops tf_glm_dsa_tokens",
            symbol: "tf_glm_dsa_tokens",
            image: "glm_ops",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 29,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_ops tf_glm_kvh_mark",
            symbol: "tf_glm_kvh_mark",
            image: "glm_ops",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 18,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_ops tf_glm_kvh_copy",
            symbol: "tf_glm_kvh_copy",
            image: "glm_ops",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 42,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_ops tf_glm_kvh_remap",
            symbol: "tf_glm_kvh_remap",
            image: "glm_ops",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_ops tf_glm_kvh_reset",
            symbol: "tf_glm_kvh_reset",
            image: "glm_ops",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 10,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_ops tf_glm_kvh_rows",
            symbol: "tf_glm_kvh_rows",
            image: "glm_ops",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 42,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_ops tf_glm_kvh_prev_mark",
            symbol: "tf_glm_kvh_prev_mark",
            image: "glm_ops",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 15,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_ops tf_glm_kvh_copy_cached",
            symbol: "tf_glm_kvh_copy_cached",
            image: "glm_ops",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 42,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_ops tf_glm_kvh_keep",
            symbol: "tf_glm_kvh_keep",
            image: "glm_ops",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_ops tf_glm_kvh_unmark",
            symbol: "tf_glm_kvh_unmark",
            image: "glm_ops",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_vision glm_vis_qk",
            symbol: "glm_vis_qk",
            image: "glm_vision",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 27,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_vision tf_ctl_glm_vis_qk_unrounded",
            symbol: "tf_ctl_glm_vis_qk_unrounded",
            image: "contract_controls",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 29,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_vision vit vision_kernel<64, 8>",
            symbol: "_ZN20tf_prefill_attention13vision_kernelILi64ELi8EEEvPK13__nv_bfloat16PS1_iif",
            image: "prefill_attention",
            threads: 256,
            dynamic: 36864,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
            Usage {
                regs: 132,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 120,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 120,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

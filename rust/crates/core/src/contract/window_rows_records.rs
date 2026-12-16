//! window_rows.cu's launches on CUDA (head dims 256 and 512) and window_pages.cu's, read by kernel-contract-limits.
//!
//! Port of `zig/src/core/contract/window_rows_records.zig` (23 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "window_rows tf_wrows_part_256",
            symbol: "tf_wrows_part_256",
            image: "window_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 96,
                static_: 46208,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 98,
                static_: 46208,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 98,
                static_: 46208,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 104,
                static_: 46208,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 104,
                static_: 46208,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_rows tf_wrows_merge_256",
            symbol: "tf_wrows_merge_256",
            image: "window_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 48,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_rows tf_wrows_prompt_256",
            symbol: "tf_wrows_prompt_256",
            image: "window_rows",
            threads: 256,
            dynamic: 81920,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 240,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 242,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 242,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_rows tf_wrows_prompt_256_p32",
            symbol: "tf_wrows_prompt_256_p32",
            image: "window_rows",
            threads: 256,
            dynamic: 81920,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 252,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 251,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 251,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_rows tf_wrows_part_512",
            symbol: "tf_wrows_part_512",
            image: "window_rows",
            threads: 256,
            dynamic: 65536,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 160,
                static_: 17536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 163,
                static_: 17536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 163,
                static_: 17536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 17536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 17536,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_rows tf_wrows_merge_512",
            symbol: "tf_wrows_merge_512",
            image: "window_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 62,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_rows tf_wrows_prompt_512",
            symbol: "tf_wrows_prompt_512",
            image: "window_rows",
            threads: 256,
            dynamic: 81920,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 241,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 242,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 242,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_rows tf_wrows_prompt_512_p32",
            symbol: "tf_wrows_prompt_512_p32",
            image: "window_rows",
            threads: 256,
            dynamic: 81920,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 249,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 251,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 251,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_pages tf_wrows_part_256_pg",
            symbol: "tf_wrows_part_256_pg",
            image: "window_pages",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 98,
                static_: 46208,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 104,
                static_: 46208,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 104,
                static_: 46208,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 108,
                static_: 46208,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 108,
                static_: 46208,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_pages tf_wrows_merge_256_pg",
            symbol: "tf_wrows_merge_256_pg",
            image: "window_pages",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 48,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_pages tf_wrows_prompt_256_pg",
            symbol: "tf_wrows_prompt_256_pg",
            image: "window_pages",
            threads: 256,
            dynamic: 81920,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 246,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 246,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 246,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_pages tf_wrows_prompt_256_p32_pg",
            symbol: "tf_wrows_prompt_256_p32_pg",
            image: "window_pages",
            threads: 256,
            dynamic: 81920,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 250,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 251,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 251,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_pages tf_wrows_part_512_pg",
            symbol: "tf_wrows_part_512_pg",
            image: "window_pages",
            threads: 256,
            dynamic: 65536,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 148,
                static_: 17536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 154,
                static_: 17536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 154,
                static_: 17536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 122,
                static_: 17536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 122,
                static_: 17536,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_pages tf_wrows_merge_512_pg",
            symbol: "tf_wrows_merge_512_pg",
            image: "window_pages",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 56,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_pages tf_wrows_prompt_512_pg",
            symbol: "tf_wrows_prompt_512_pg",
            image: "window_pages",
            threads: 256,
            dynamic: 81920,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 250,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 251,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 251,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_pages tf_wrows_prompt_512_p32_pg",
            symbol: "tf_wrows_prompt_512_p32_pg",
            image: "window_pages",
            threads: 256,
            dynamic: 81920,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window_pages tf_wrows_put",
            symbol: "tf_wrows_put",
            image: "window_pages",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

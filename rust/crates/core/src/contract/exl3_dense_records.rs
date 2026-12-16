//! EXL3 on Dense (#260): the 2-warp linears, the mid-M kernels, linear_wc, projection groups and their rotation.
//!
//! Port of `zig/src/core/contract/exl3_dense_records.zig` (85 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_2_2_2",
            symbol: "tf_exl3_linear_2_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_4_2_2",
            symbol: "tf_exl3_linear_4_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_6_2_2",
            symbol: "tf_exl3_linear_6_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 160,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_8_2_2",
            symbol: "tf_exl3_linear_8_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_10_2_2",
            symbol: "tf_exl3_linear_10_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 186,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 187,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 187,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_12_2_2",
            symbol: "tf_exl3_linear_12_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 186,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 187,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 187,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_14_2_2",
            symbol: "tf_exl3_linear_14_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 167,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_16_2_2",
            symbol: "tf_exl3_linear_16_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_3_2_2",
            symbol: "tf_exl3_linear_3_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 160,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_5_2_2",
            symbol: "tf_exl3_linear_5_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 160,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_7_2_2",
            symbol: "tf_exl3_linear_7_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_9_2_2",
            symbol: "tf_exl3_linear_9_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 186,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 187,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 187,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_11_2_2",
            symbol: "tf_exl3_linear_11_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 186,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 187,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 187,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_13_2_2",
            symbol: "tf_exl3_linear_13_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 167,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_2_1_2",
            symbol: "tf_exl3_linear_2_1_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_4_1_2",
            symbol: "tf_exl3_linear_4_1_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_6_1_2",
            symbol: "tf_exl3_linear_6_1_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 160,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_8_1_2",
            symbol: "tf_exl3_linear_8_1_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_10_1_2",
            symbol: "tf_exl3_linear_10_1_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_12_1_2",
            symbol: "tf_exl3_linear_12_1_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_14_1_2",
            symbol: "tf_exl3_linear_14_1_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 165,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 165,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 165,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_16_1_2",
            symbol: "tf_exl3_linear_16_1_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_2_0_2",
            symbol: "tf_exl3_linear_2_0_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_4_0_2",
            symbol: "tf_exl3_linear_4_0_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_6_0_2",
            symbol: "tf_exl3_linear_6_0_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 160,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_8_0_2",
            symbol: "tf_exl3_linear_8_0_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_10_0_2",
            symbol: "tf_exl3_linear_10_0_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_12_0_2",
            symbol: "tf_exl3_linear_12_0_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_14_0_2",
            symbol: "tf_exl3_linear_14_0_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 167,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_linear_16_0_2",
            symbol: "tf_exl3_linear_16_0_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_6_2_1",
            symbol: "tf_exl3_mpg_6_2_1",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 126,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 143,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 143,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_6_4_1",
            symbol: "tf_exl3_mpg_6_4_1",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_6_8_1",
            symbol: "tf_exl3_mpg_6_8_1",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_6_2_2",
            symbol: "tf_exl3_mpg_6_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 238,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 238,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 238,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 230,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 230,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_6_4_2",
            symbol: "tf_exl3_mpg_6_4_2",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 232,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 232,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 232,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 222,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 222,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_6_8_2",
            symbol: "tf_exl3_mpg_6_8_2",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 228,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 232,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 232,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 221,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 221,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_8_2_1",
            symbol: "tf_exl3_mpg_8_2_1",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_8_4_1",
            symbol: "tf_exl3_mpg_8_4_1",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_8_8_1",
            symbol: "tf_exl3_mpg_8_8_1",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_8_2_2",
            symbol: "tf_exl3_mpg_8_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 238,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 238,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 238,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 224,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 224,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_8_4_2",
            symbol: "tf_exl3_mpg_8_4_2",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 236,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 236,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 236,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 215,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 215,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_8_8_2",
            symbol: "tf_exl3_mpg_8_8_2",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 239,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 239,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 239,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 220,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 220,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_10_2_1",
            symbol: "tf_exl3_mpg_10_2_1",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 160,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 158,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 158,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_10_4_1",
            symbol: "tf_exl3_mpg_10_4_1",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 153,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 155,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 155,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_10_8_1",
            symbol: "tf_exl3_mpg_10_8_1",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 147,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 149,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 149,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 144,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 144,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_10_2_2",
            symbol: "tf_exl3_mpg_10_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 241,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 242,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 242,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_10_4_2",
            symbol: "tf_exl3_mpg_10_4_2",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 241,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 241,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 241,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_10_8_2",
            symbol: "tf_exl3_mpg_10_8_2",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 241,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 241,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 241,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_12_2_1",
            symbol: "tf_exl3_mpg_12_2_1",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 160,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 158,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 158,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 160,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 160,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_12_4_1",
            symbol: "tf_exl3_mpg_12_4_1",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 153,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 155,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 155,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 160,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 160,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_12_8_1",
            symbol: "tf_exl3_mpg_12_8_1",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 147,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 149,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 149,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 144,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 144,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_12_2_2",
            symbol: "tf_exl3_mpg_12_2_2",
            image: "exl3_linear",
            threads: 64,
            dynamic: 8192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 249,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 249,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 249,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 252,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 252,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_12_4_2",
            symbol: "tf_exl3_mpg_12_4_2",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 249,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 249,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 249,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 252,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 252,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_mpg_12_8_2",
            symbol: "tf_exl3_mpg_12_8_2",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 249,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 249,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 249,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_wc_8_2_2_0",
            symbol: "tf_exl3_wc_8_2_2_0",
            image: "exl3_linear",
            threads: 256,
            dynamic: 16384,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 98,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 98,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 98,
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
            name: "exl3_linear tf_exl3_wc_8_2_4_0",
            symbol: "tf_exl3_wc_8_2_4_0",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 97,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_wc_8_4_2_0",
            symbol: "tf_exl3_wc_8_4_2_0",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 122,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 122,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_wc_8_4_4_0",
            symbol: "tf_exl3_wc_8_4_4_0",
            image: "exl3_linear",
            threads: 256,
            dynamic: 49152,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_wc_8_2_2_1",
            symbol: "tf_exl3_wc_8_2_2_1",
            image: "exl3_linear",
            threads: 256,
            dynamic: 16384,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
            Usage {
                regs: 126,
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
            name: "exl3_linear tf_exl3_wc_8_2_4_1",
            symbol: "tf_exl3_wc_8_2_4_1",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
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
                regs: 105,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 105,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_wc_8_4_2_1",
            symbol: "tf_exl3_wc_8_4_2_1",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 206,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 206,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 206,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 179,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 179,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_wc_8_4_4_1",
            symbol: "tf_exl3_wc_8_4_4_1",
            image: "exl3_linear",
            threads: 256,
            dynamic: 49152,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 206,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 206,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 206,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 175,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 175,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_wc_12_2_2_0",
            symbol: "tf_exl3_wc_12_2_2_0",
            image: "exl3_linear",
            threads: 256,
            dynamic: 20480,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 100,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 100,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 100,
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
            name: "exl3_linear tf_exl3_wc_12_2_4_0",
            symbol: "tf_exl3_wc_12_2_4_0",
            image: "exl3_linear",
            threads: 256,
            dynamic: 40960,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 101,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 101,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 101,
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
            name: "exl3_linear tf_exl3_wc_12_4_2_0",
            symbol: "tf_exl3_wc_12_4_2_0",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 127,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_wc_12_4_4_0",
            symbol: "tf_exl3_wc_12_4_4_0",
            image: "exl3_linear",
            threads: 256,
            dynamic: 57344,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 153,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 153,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 153,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_wc_12_2_2_1",
            symbol: "tf_exl3_wc_12_2_2_1",
            image: "exl3_linear",
            threads: 256,
            dynamic: 20480,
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
                regs: 107,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 107,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_wc_12_2_4_1",
            symbol: "tf_exl3_wc_12_2_4_1",
            image: "exl3_linear",
            threads: 256,
            dynamic: 40960,
            opt_in: true,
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
                regs: 97,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 97,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_wc_12_4_2_1",
            symbol: "tf_exl3_wc_12_4_2_1",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 216,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 216,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 216,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 178,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 178,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_wc_12_4_4_1",
            symbol: "tf_exl3_wc_12_4_4_1",
            image: "exl3_linear",
            threads: 256,
            dynamic: 57344,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 215,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 215,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 215,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 182,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 182,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_group_8_2_4",
            symbol: "tf_exl3_group_8_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 201,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 201,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 201,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 163,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 163,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_group_8_2_8",
            symbol: "tf_exl3_group_8_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_rot_group",
            symbol: "tf_exl3_rot_group",
            image: "exl3_linear",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 24,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_group5_8_2_4",
            symbol: "tf_exl3_group5_8_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 201,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 201,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 201,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 163,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 163,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_group5_8_2_8",
            symbol: "tf_exl3_group5_8_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_group5_10_2_4",
            symbol: "tf_exl3_group5_10_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 194,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 196,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 196,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 181,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 181,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_group5_10_2_8",
            symbol: "tf_exl3_group5_10_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 189,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 185,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 185,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 172,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 172,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_group5_12_2_4",
            symbol: "tf_exl3_group5_12_2_4",
            image: "exl3_linear",
            threads: 128,
            dynamic: 16384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 194,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 196,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 196,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 177,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 177,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_group5_12_2_8",
            symbol: "tf_exl3_group5_12_2_8",
            image: "exl3_linear",
            threads: 256,
            dynamic: 32768,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 187,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 187,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 187,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 171,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 171,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_linear tf_exl3_rot_group5",
            symbol: "tf_exl3_rot_group5",
            image: "exl3_linear",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 24,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];

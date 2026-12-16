//! nvcc 13.3's records for launches it compiles differently (five-SM fatbins' usage); pending ones: pending_133.zig.
//!
//! Port of `zig/src/core/contract/nvcc_133_records.zig` (297 lines).

use crate::contract::limits::Usage;
use crate::contract::registry_shared_attention::Override;

pub const CUDA_133: &[Override] = &[
    Override {
        name: "qmmf FP8G fp32 out 16-row tile, cluster of 8",
        usage: [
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
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 55,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 55,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qmmf FP8G fp32 out 32-row tile, cluster of 8",
        usage: [
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "27B tf_gdn_scan_back",
        usage: [
            Usage {
                regs: 99,
                static_: 9536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 99,
                static_: 9536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 99,
                static_: 9536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 102,
                static_: 9536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 102,
                static_: 9536,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "affine4 verify128 cluster of 8",
        usage: [
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 252,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 252,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "affine4 verify128 one CTA a tile",
        usage: [
            Usage {
                regs: 242,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 242,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 242,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 252,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 252,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "affine4 verify32 cluster of 8",
        usage: [
            Usage {
                regs: 79,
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
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "affine4 verify32 one CTA a tile",
        usage: [
            Usage {
                regs: 79,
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
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "affine4 verify64 cluster of 8",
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
                regs: 122,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 122,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "affine4 verify64 one CTA a tile",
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
                regs: 122,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 122,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "block attention tf_block_attention (up to 8 query heads a key head)",
        usage: [
            Usage {
                regs: 230,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 230,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 230,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 236,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 236,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "ck tf_ck4_up_nvfp4_prompt",
        usage: [
            Usage {
                regs: 80,
                static_: 46080,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 88,
                static_: 46080,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 94,
                static_: 46080,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 115,
                static_: 46080,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 115,
                static_: 46080,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dense rows tf_dense_rows_16",
        usage: [
            Usage {
                regs: 79,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dense rows tf_dense_rows_4",
        usage: [
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "drama3 d3_act_quant",
        usage: [
            Usage {
                regs: 23,
                static_: 144,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 144,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 144,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 144,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 144,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "drama3_codec c_layernorm",
        usage: [
            Usage {
                regs: 21,
                static_: 132,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 132,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 132,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 132,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 132,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi2ELb0ELb0EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi2ELb0ELb1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi2ELb1ELb0EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi2ELb1ELb1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi4ELb0ELb0EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 111,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi4ELb0ELb1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 111,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi4ELb1ELb0EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 111,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi4ELb1ELb1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 111,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb0ELb0ELi1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 224,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb0ELb0ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb0ELb1ELi1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 224,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb0ELb1ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb1ELb0ELi1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 224,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb1ELb0ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb1ELb1ELi1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 224,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb1ELb1ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb0ELb0ELi1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 224,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb0ELb0ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb0ELb1ELi1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 224,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb0ELb1ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb1ELb0ELi1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 224,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb1ELb0ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb1ELb1ELi1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 224,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb1ELb1ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn16attn_part_kernelILi2ELb0ELb0EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 116,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn16attn_part_kernelILi2ELb0ELb1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 116,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn16attn_part_kernelILi2ELb1ELb0EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 116,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn16attn_part_kernelILi2ELb1ELb1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 116,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn16attn_part_kernelILi4ELb0ELb0EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn16attn_part_kernelILi4ELb0ELb1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn16attn_part_kernelILi4ELb1ELb0EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn16attn_part_kernelILi4ELb1ELb1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb0ELb0ELi17EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 226,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb0ELb0ELi20EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb0ELb1ELi17EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 226,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb0ELb1ELi20EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb1ELb0ELi17EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 228,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb1ELb0ELi20EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 84,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb1ELb1ELi17EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 228,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb1ELb1ELi20EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 84,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb0ELb0ELi17EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 226,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb0ELb0ELi20EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb0ELb1ELi17EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 226,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb0ELb1ELi20EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb1ELb0ELi17EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 228,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb1ELb0ELi20EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 84,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb1ELb1ELi17EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 228,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb1ELb1ELi20EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 84,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_exl3_experts _ZN8tf_exl3x14grouped_kernelILi2ELi8ELi4ELi1ELi2ELi10EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 32832,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_exl3_experts _ZN8tf_exl3x14grouped_kernelILi2ELi8ELi4ELi2ELi2ELi10EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 32832,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb1ELi2ELb1ELb0ELb1ELb0EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 21392,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb1ELi2ELb1ELb0ELb1ELb1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 21552,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb1ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 91,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi64ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 133,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 132,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_pfdense_k12 _ZN9dsv41_pfd18pfd_dequant_kernelILi12ELb1EEEvPKjxxP6__halfi",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 11264,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb1ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi8ELi8ELi1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 104,
                static_: 16388,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi1ELi1EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 89,
                static_: 10244,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_topk _ZN10dsv41_topk11topk_kernelENS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 55,
                static_: 3232,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm10gm2_kernelILi1ELi1ELi2ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
                static_: 272,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm10gm2_kernelILi2ELi2ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 252,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi4ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 240,
                static_: 528,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi8ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi10ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 158,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi10ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 158,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi3ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi4ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 242,
                static_: 528,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi4ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi5ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi5ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 174,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi6ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi6ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 174,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi7ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 182,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi8ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 528,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi8ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 238,
                static_: 528,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi4ELi2ELi2ELi10ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 16448,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi4ELi2ELi2ELi12ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 16448,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi2ELi2ELi12ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 32832,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld_epi dsv41_x3ld_epi_dn_1_2_10",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 32896,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld_epi dsv41_x3ld_epi_dn_1_2_12",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 32896,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld_epi dsv41_x3ld_epi_dn_2_2_10",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 32896,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld_epi dsv41_x3ld_epi_dn_2_2_12",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 32896,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld_epi dsv41_x3ld_epi_dnb_1_2_10",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 32896,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld_epi dsv41_x3ld_epi_dnb_1_2_12",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 32896,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld_epi dsv41_x3ld_epi_dnb_2_2_10",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 32896,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld_epi dsv41_x3ld_epi_dnb_2_2_12",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 32896,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld_epi dsv41_x3ld_epi_gu_1_2_10",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 32848,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld_epi dsv41_x3ld_epi_gu_2_2_10",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 163,
                static_: 32848,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3ld_epi dsv41_x3ld_epi_gu_2_2_12",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 32848,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "dsv41_x3pf _ZN10dsv41_x3pf9pf_kernelILi2ELi4ELi4ELi2ELi12EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 240,
                static_: 16640,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_candidate tf_exl3_prompt_2",
        usage: [
            Usage {
                regs: 80,
                static_: 32768,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 32768,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 32768,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 32768,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 32768,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_group_8_2_4",
        usage: [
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
                regs: 196,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_10_0_2",
        usage: [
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
            Usage {
                regs: 255,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_10_0_8",
        usage: [
            Usage {
                regs: 254,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_10_1_8",
        usage: [
            Usage {
                regs: 214,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 214,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 214,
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
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_10_2_8",
        usage: [
            Usage {
                regs: 178,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 178,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 178,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 228,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 228,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_11_2_8",
        usage: [
            Usage {
                regs: 181,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 181,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 181,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 226,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 226,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_12_0_2",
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_12_0_8",
        usage: [
            Usage {
                regs: 254,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_12_1_8",
        usage: [
            Usage {
                regs: 214,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 214,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 214,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 240,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 240,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_12_2_8",
        usage: [
            Usage {
                regs: 181,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 181,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 181,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 226,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 226,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_13_2_2",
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_13_2_4",
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_13_2_8",
        usage: [
            Usage {
                regs: 216,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 216,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 216,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_14_0_2",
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_14_0_4",
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_14_0_8",
        usage: [
            Usage {
                regs: 231,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_14_1_2",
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_14_1_4",
        usage: [
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_14_2_2",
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_14_2_8",
        usage: [
            Usage {
                regs: 225,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 225,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 225,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_16_0_4",
        usage: [
            Usage {
                regs: 128,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 156,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 156,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_16_0_8",
        usage: [
            Usage {
                regs: 220,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 222,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 222,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_16_1_8",
        usage: [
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
            Usage {
                regs: 220,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_16_2_2",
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_16_2_8",
        usage: [
            Usage {
                regs: 214,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 214,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 214,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_2_0_2",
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
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_2_0_4",
        usage: [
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
            Usage {
                regs: 255,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 157,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 157,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_2_0_8",
        usage: [
            Usage {
                regs: 254,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_2_1_2",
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
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_2_1_4",
        usage: [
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
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 156,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 156,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_2_1_8",
        usage: [
            Usage {
                regs: 231,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_2_2_2",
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
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_2_2_4",
        usage: [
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
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 152,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 152,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_2_2_8",
        usage: [
            Usage {
                regs: 192,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 192,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 192,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_3_2_2",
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_3_2_4",
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 156,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 156,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_4_0_2",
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
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_4_0_4",
        usage: [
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
            Usage {
                regs: 255,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 157,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 157,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_4_0_8",
        usage: [
            Usage {
                regs: 254,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_4_1_2",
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
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_4_1_4",
        usage: [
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
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 156,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 156,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_4_1_8",
        usage: [
            Usage {
                regs: 231,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_4_2_2",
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
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_4_2_4",
        usage: [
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
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 152,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 152,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_4_2_8",
        usage: [
            Usage {
                regs: 192,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 192,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 192,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_5_2_2",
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
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_5_2_4",
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 157,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 157,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_6_0_2",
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_6_0_4",
        usage: [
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
            Usage {
                regs: 168,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_6_0_8",
        usage: [
            Usage {
                regs: 174,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 174,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 174,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_6_1_2",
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_6_1_4",
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_6_2_2",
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
                regs: 159,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 159,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_6_2_4",
        usage: [
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 158,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 158,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_7_2_8",
        usage: [
            Usage {
                regs: 179,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 179,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 179,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 236,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 236,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_8_0_2",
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
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_8_0_4",
        usage: [
            Usage {
                regs: 254,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_8_0_8",
        usage: [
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
            Usage {
                regs: 255,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_8_1_2",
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
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_8_1_4",
        usage: [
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
            Usage {
                regs: 168,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_8_1_8",
        usage: [
            Usage {
                regs: 233,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 233,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 233,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_8_2_2",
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
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_8_2_4",
        usage: [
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
            Usage {
                regs: 168,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 154,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 154,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_linear_8_2_8",
        usage: [
            Usage {
                regs: 199,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 199,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 199,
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
    },
    Override {
        name: "exl3_linear tf_exl3_linear_9_2_8",
        usage: [
            Usage {
                regs: 176,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 177,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 177,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 224,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 224,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_10_2_2",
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
                regs: 253,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_10_4_2",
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
                regs: 253,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_10_8_1",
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
                regs: 145,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 145,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_12_2_1",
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
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_12_2_2",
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
                regs: 254,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_12_4_1",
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
                regs: 167,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 167,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_12_4_2",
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
                regs: 254,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_12_8_1",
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
                regs: 145,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 145,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_6_2_1",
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
                regs: 142,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 142,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_6_2_2",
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
                regs: 218,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 218,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_6_4_2",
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
                regs: 218,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 218,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_6_8_2",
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
                regs: 218,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 218,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_8_2_1",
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
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_8_2_2",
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
                regs: 209,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 209,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_8_4_1",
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
                regs: 126,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_8_4_2",
        usage: [
            Usage {
                regs: 234,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 234,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 234,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 209,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 209,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_8_8_1",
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
    },
    Override {
        name: "exl3_linear tf_exl3_mpg_8_8_2",
        usage: [
            Usage {
                regs: 229,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 229,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 229,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 209,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 209,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_wc_12_2_2_1",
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
                regs: 96,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_wc_12_4_2_1",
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
                regs: 177,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 177,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_wc_12_4_4_1",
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
                regs: 180,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 180,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_wc_8_2_2_1",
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
    },
    Override {
        name: "exl3_linear tf_exl3_wc_8_2_4_0",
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
    },
    Override {
        name: "exl3_linear tf_exl3_wc_8_2_4_1",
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
                regs: 96,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_wc_8_4_2_1",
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
                regs: 176,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 176,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "exl3_linear tf_exl3_wc_8_4_4_1",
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
                regs: 173,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 173,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "experts plan_rows",
        usage: [
            Usage {
                regs: 32,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "experts3 decode split",
        usage: [
            Usage {
                regs: 255,
                static_: 25600,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 25600,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 25600,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
                static_: 25600,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
                static_: 25600,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "flashnext_attn fn_attn_chunks_ahead_paged",
        usage: [
            Usage {
                regs: 76,
                static_: 1280,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 76,
                static_: 1280,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 76,
                static_: 1280,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 1280,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 1280,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "flashnext_attn fn_attn_merge",
        usage: [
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
        ],
    },
    Override {
        name: "flashnext_attn fn_attn_prep_media_paged",
        usage: [
            Usage {
                regs: 32,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "flashnext_attn fn_qsa_scores_paged",
        usage: [
            Usage {
                regs: 220,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 219,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 219,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 219,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 219,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "flashnext_attn qsa_tile scores",
        usage: [
            Usage {
                regs: 222,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 222,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 222,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 223,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 223,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "flashnext_batch fn_gdn_fused",
        usage: [
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "flashnext_batch fn_gdn_lanes_front",
        usage: [
            Usage {
                regs: 29,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "flashnext_batch fn_gdn_lanes_keep",
        usage: [
            Usage {
                regs: 30,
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
    },
    Override {
        name: "flashnext_batch fn_gdn_norm",
        usage: [
            Usage {
                regs: 24,
                static_: 528,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 528,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 528,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 528,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 528,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "flashnext_batch fn_qsa_select_lanes",
        usage: [
            Usage {
                regs: 48,
                static_: 1168,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 52,
                static_: 1168,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 52,
                static_: 1168,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 1168,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 1168,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "flashnext_gdn flashnext_gdn_chain",
        usage: [
            Usage {
                regs: 51,
                static_: 2060,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 2060,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 2060,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 2060,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 2060,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "flashnext_hc fn_hc_dense_mix8",
        usage: [
            Usage {
                regs: 32,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "flashnext_hc fn_hc_normalize_cols",
        usage: [
            Usage {
                regs: 32,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "gdn_train tf_gdn_scan_back threads 256",
        usage: [
            Usage {
                regs: 99,
                static_: 9536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 99,
                static_: 9536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 99,
                static_: 9536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 102,
                static_: 9536,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 102,
                static_: 9536,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "glm_glue tf_glm_hc_finish_f32w",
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
                regs: 76,
                static_: 48,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 76,
                static_: 48,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "glm_glue tf_glm_rmsnorm_4096_f32w",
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
                regs: 37,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 37,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "glm_mm16_128",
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
    },
    Override {
        name: "glm_mm16_16",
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
    },
    Override {
        name: "glm_mm16_32",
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
    },
    Override {
        name: "glm_mm16_rows",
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
    },
    Override {
        name: "glm_mm4_128",
        usage: [
            Usage {
                regs: 127,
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
    },
    Override {
        name: "glm_mm4_32",
        usage: [
            Usage {
                regs: 122,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 120,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 120,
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
    },
    Override {
        name: "glm_mm6_16",
        usage: [
            Usage {
                regs: 94,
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
    },
    Override {
        name: "glm_mm8_128",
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
    },
    Override {
        name: "glm_mm8_16",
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
                regs: 58,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "glm_mm8_32",
        usage: [
            Usage {
                regs: 126,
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
                regs: 74,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 74,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "glm_mm8_64",
        usage: [
            Usage {
                regs: 92,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 93,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 93,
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
    },
    Override {
        name: "idol tf_idol_attention",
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
    },
    Override {
        name: "idol tf_idol_norm",
        usage: [
            Usage {
                regs: 32,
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
                regs: 38,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "idol tf_idol_norm32",
        usage: [
            Usage {
                regs: 32,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "idol tf_idol_qk",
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
        ],
    },
    Override {
        name: "lane_gemv GB10 grouped decode and verify",
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 70,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "lane_gemv segmented split-K",
        usage: [
            Usage {
                regs: 64,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 128,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "mamba tf_nemo_scan",
        usage: [
            Usage {
                regs: 138,
                static_: 41088,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 144,
                static_: 41088,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 144,
                static_: 41088,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 115,
                static_: 41088,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 115,
                static_: 41088,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "moe tf_moe_topk_sigmoid_score_warp",
        usage: [
            Usage {
                regs: 192,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 192,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 192,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 219,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 219,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "moe tf_moe_topk_sigmoid_warp",
        usage: [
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
            Usage {
                regs: 63,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "norms tf_moe_add_rms_rows_bf16h",
        usage: [
            Usage {
                regs: 62,
                static_: 16416,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 16416,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 16416,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 16416,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 16416,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "nvfp4_experts tf_nvfp4_fact_down_f32",
        usage: [
            Usage {
                regs: 185,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 186,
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
                regs: 147,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 147,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "paging tf_paged_attn_merge_segs_64",
        usage: [
            Usage {
                regs: 32,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qmmf BF16 16-row half tile",
        usage: [
            Usage {
                regs: 71,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 71,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 71,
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
    },
    Override {
        name: "qmmf BF16 16-row half tile, fp32 out",
        usage: [
            Usage {
                regs: 71,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 71,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 71,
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
    },
    Override {
        name: "qmmf FP4 32-row tile, cluster of 8",
        usage: [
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
            Usage {
                regs: 80,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qmmf MXFP8 16-row half tile",
        usage: [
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
            Usage {
                regs: 70,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 47,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 47,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qmmf MXFP8 16-row half tile, fp32 out",
        usage: [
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
            Usage {
                regs: 70,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 47,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 47,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qwen35 tf_q35_conv_commit",
        usage: [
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
    },
    Override {
        name: "qwen35 tf_q35_gdn_pre",
        usage: [
            Usage {
                regs: 36,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qwen35 tf_q35_gdn_slots_1",
        usage: [
            Usage {
                regs: 80,
                static_: 4096,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 4096,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 4096,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 4096,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 4096,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qwen35 tf_q35_gdn_slots_16",
        usage: [
            Usage {
                regs: 109,
                static_: 32768,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 112,
                static_: 32768,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 112,
                static_: 32768,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 94,
                static_: 32768,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 94,
                static_: 32768,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qwen35 tf_q35_gdn_slots_2",
        usage: [
            Usage {
                regs: 80,
                static_: 8192,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 8192,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 8192,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 8192,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 8192,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qwen35 tf_q35_gdn_slots_4",
        usage: [
            Usage {
                regs: 80,
                static_: 16384,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 90,
                static_: 16384,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 90,
                static_: 16384,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 82,
                static_: 16384,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 82,
                static_: 16384,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qwen35 tf_q35_gdn_slots_8",
        usage: [
            Usage {
                regs: 72,
                static_: 16384,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 70,
                static_: 16384,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 70,
                static_: 16384,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 87,
                static_: 16384,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 87,
                static_: 16384,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qwen35 tf_q35_tap",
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
        ],
    },
    Override {
        name: "qwen35_draft tf_q35d_attn_partial",
        usage: [
            Usage {
                regs: 72,
                static_: 3616,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 3616,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 3616,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 77,
                static_: 3616,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 77,
                static_: 3616,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qwen35_keep tf_q35k_compact",
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qwen35_kv8 tf_q35k_compact8",
        usage: [
            Usage {
                regs: 30,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "router tf_nemo_router_tiles",
        usage: [
            Usage {
                regs: 181,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 184,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 184,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 183,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 183,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tf_q35_norm",
        usage: [
            Usage {
                regs: 54,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 55,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 55,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tf_topk_merge",
        usage: [
            Usage {
                regs: 24,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tree attention tf_tree_merge",
        usage: [
            Usage {
                regs: 114,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 110,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 110,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tree attention tf_tree_part_256_w1",
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tree attention tf_tree_part_w1_pg",
        usage: [
            Usage {
                regs: 196,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 196,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 196,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tree attention tf_tree_part_w1s3",
        usage: [
            Usage {
                regs: 197,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 197,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 197,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tree attention tf_tree_part_w1s3_pg",
        usage: [
            Usage {
                regs: 198,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 198,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 198,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tree attention tf_tree_paths",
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
        ],
    },
    Override {
        name: "tree attention tf_tree_shared",
        usage: [
            Usage {
                regs: 202,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 202,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 202,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 213,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 213,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tree attention tf_tree_shared_256_w1",
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 253,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tree attention tf_tree_shared_256_w1_pg",
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 244,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 244,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tree attention tf_tree_shared_256_w1s3",
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 252,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 252,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tree attention tf_tree_shared_256_w1s3_pg",
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 245,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 245,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tree attention tf_tree_shared_w1",
        usage: [
            Usage {
                regs: 193,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 193,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 193,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "tree attention tf_tree_shared_w1s3",
        usage: [
            Usage {
                regs: 190,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 190,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 190,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "window attention tf_window_decode_tc",
        usage: [
            Usage {
                regs: 176,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 176,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 176,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 182,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 182,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "window attention tf_window_merge",
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "window attention tf_window_part",
        usage: [
            Usage {
                regs: 55,
                static_: 45824,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 50,
                static_: 45824,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 50,
                static_: 45824,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 54,
                static_: 45824,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 54,
                static_: 45824,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "window attention tf_window_prompt_h4_pg",
        usage: [
            Usage {
                regs: 223,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 223,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 223,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "window attention tf_window_prompt_h8_pg",
        usage: [
            Usage {
                regs: 223,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 223,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 223,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 231,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "window attention wattn_kernel<128, 8, 4, 8>",
        usage: [
            Usage {
                regs: 223,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 223,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 223,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 218,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 218,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "window attention wattn_kernel<128, 8, 8, 8>",
        usage: [
            Usage {
                regs: 223,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 223,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 223,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 218,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 218,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "window_pages tf_wrows_merge_256_pg",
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
    },
    Override {
        name: "window_pages tf_wrows_part_256_pg",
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
                regs: 110,
                static_: 46208,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 110,
                static_: 46208,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "window_pages tf_wrows_prompt_512_p32_pg",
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
    },
    Override {
        name: "window_pages tf_wrows_prompt_512_pg",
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
                regs: 252,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 252,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "window_rows tf_wrows_part_256",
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
    },
    Override {
        name: "window_rows tf_wrows_part_512",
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
    },
    Override {
        name: "sample tf_draw",
        usage: [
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
                static_: 10776,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 10776,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "sample tf_draw_pitched",
        usage: [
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
                static_: 10776,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 10776,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "cuda sample tf_draw_ids_rows",
        usage: [
            Usage {
                regs: 64,
                static_: 19504,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 19504,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 19504,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 20528,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 20528,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
    },
];

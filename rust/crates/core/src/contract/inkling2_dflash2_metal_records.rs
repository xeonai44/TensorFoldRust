//! Mini DFlash 2 Metal launches (zig/kernels/metal/inkling2/dflash2.metal).
//!
//! Port of `zig/src/core/contract/inkling2_dflash2_metal_records.zig` (15 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "metal inkling2 dflash2 embed tf_ink2_df2_embed",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dflash2 norm tf_ink2_df2_norm",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dflash2 norm16 tf_ink2_df2_norm16",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dflash2 conv tf_ink2_df2_conv",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dflash2 ctx_kv tf_ink2_df2_ctx_kv",
        threads: 32,
        tg_memory: 512,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dflash2 block_qkv tf_ink2_df2_block_qkv",
        threads: 32,
        tg_memory: 512,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dflash2 attend tf_ink2_df2_attend",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dflash2 attend_merge tf_ink2_df2_attend_merge",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dflash2 silu_mul tf_ink2_df2_silu_mul",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dflash2 topk16 tf_ink2_df2_topk16",
        threads: 512,
        tg_memory: 10080,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dflash2 walk tf_ink2_df2_walk",
        threads: 256,
        tg_memory: 528,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];

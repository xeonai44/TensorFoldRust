//! GLM-5.3-Flash's DFlash2 drafter: attention (a row's heads of a KV head over a key chunk, then the merge) and top-k.
//!
//! Port of `zig/src/core/contract/glm_dflash_records.zig` (17 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "glm dflash2 attention glm_draft_attend",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm dflash2 attention glm_draft_attend_merge",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm dflash2 topk glm_draft_topk",
        threads: 512,
        tg_memory: 10080,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm dflash2 accept glm_draft_accept",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm dflash2 follow glm_draft_follow",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm dflash2 opt glm_dflash_kv_append",
        threads: 32,
        tg_memory: 256,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm dflash2 opt glm_dflash_qkv_prep",
        threads: 32,
        tg_memory: 256,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm dflash2 opt glm_dflash_conv_norm",
        threads: 1024,
        tg_memory: 256,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_glm_drafter_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}

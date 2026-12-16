//! Inkling 2 Mini Metal tree-verify convolution and path-compaction launches.
//!
//! Port of `zig/src/core/contract/inkling2_tree_metal_records.zig` (14 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "metal inkling2 tree conv_static tf_ink2_conv_static_tree",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 tree conv_dynamic tf_ink2_conv_dynamic_tree",
        threads: 256,
        tg_memory: 128,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 tree keep_kv tf_ink2_keep_kv",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 tree keep_conv tf_ink2_keep_conv",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn inkling_2_metal_tree_launches_respect_their_resource_declarations() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}

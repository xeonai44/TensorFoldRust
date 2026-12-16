//! Flash Next's grouped expert launches (gx.zig): the thread counts fn_gx.metal reserves, and its threadgroup arrays.
//!
//! Port of `zig/src/core/contract/grouped_records.zig` (9 lines).

use crate::contract::limits::MetalLaunch;

pub const METAL: &[MetalLaunch] = &[
    MetalLaunch {
        name: "flashnext grouped gx_pick",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext grouped gx_list",
        threads: 512,
        tg_memory: 7488,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext grouped gx_gateup",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext grouped gx_down_one",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext grouped gx_down_tile",
        threads: 64,
        tg_memory: 1280,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
];

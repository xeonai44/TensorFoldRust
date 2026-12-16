//! The indexed prompt gathers: the 128-thread groups the patched text
//! reserves, and the gathers' dequantized tiles.
//!
//! Port of `zig/src/core/contract/prompt_index_records.zig` (15 lines). The
//! tile size is `fsr_records.gather_memory`, as upstream imports it.

use crate::contract::fsr_records::GATHER_MEMORY;
use crate::contract::limits::MetalLaunch;

pub const METAL: &[MetalLaunch] = &[
    MetalLaunch {
        name: "flashnext prompt index tf_gather_qmmw_nax_32",
        threads: 128,
        tg_memory: GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext prompt index tf_gather_qmmw_nax_64",
        threads: 128,
        tg_memory: GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext prompt index tf_gather_qmmw_nax_128",
        threads: 128,
        tg_memory: GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext prompt index tf_gather_guw_nax_32",
        threads: 128,
        tg_memory: 2 * GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext prompt index tf_gather_guw_nax_64",
        threads: 128,
        tg_memory: 2 * GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext grouped index gx_pick",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext grouped index gx_list",
        threads: 512,
        tg_memory: 7488,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext grouped index gx_gateup",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext grouped index gx_down_one",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext grouped index gx_down_tile",
        threads: 64,
        tg_memory: 1280,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn indexed_prompt_gathers_reserve_their_groups_and_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(METAL, true), 0);
}

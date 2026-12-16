//! Nemotron's paged K/V twins (kernels/metal/nemotron/paged.zig) as the 3b
//! encoders will launch them, main's shapes.
//!
//! Port of `zig/src/core/contract/nemotron_pages_records.zig` (25 lines).
//! Upstream builds the sixteen decode partials in a comptime loop (32 threads
//! and 2 KiB of scores a tile; past eight tiles they need 288 to 512 threads,
//! so they are unbuildable on M1/M2); the port writes the expanded table.

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "nemotron paged write nemotron_kv_write_paged",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged compact nemotron_kv_compact_paged",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged put nemotron_kv_put_paged",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_1",
        threads: 32,
        tg_memory: 2048,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_2",
        threads: 64,
        tg_memory: 4096,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_3",
        threads: 96,
        tg_memory: 6144,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_4",
        threads: 128,
        tg_memory: 8192,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_5",
        threads: 160,
        tg_memory: 10240,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_6",
        threads: 192,
        tg_memory: 12288,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_7",
        threads: 224,
        tg_memory: 14336,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_8",
        threads: 256,
        tg_memory: 16384,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_9",
        threads: 288,
        tg_memory: 18432,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_10",
        threads: 320,
        tg_memory: 20480,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_11",
        threads: 352,
        tg_memory: 22528,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_12",
        threads: 384,
        tg_memory: 24576,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_13",
        threads: 416,
        tg_memory: 26624,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_14",
        threads: 448,
        tg_memory: 28672,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_15",
        threads: 480,
        tg_memory: 30720,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged partial nemotron_attn_partial_paged_16",
        threads: 512,
        tg_memory: 32768,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged tail nemotron_tree_tail_paged",
        threads: 32,
        tg_memory: 18432,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged prompt nemotron_attention_paged_n_n",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged prompt nemotron_attention_paged_n_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged prompt nemotron_attention_paged_t_n",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron paged prompt nemotron_attention_paged_t_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_paged_nemotron_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}

//! Flint's Metal launches (tests/contract/metal_flint*.zig) and core moe_route's router logits at each family's width.
//!
//! Port of `zig/src/core/contract/flint_records.zig` (32 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "flint glue tap fl_tap",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue embed fl_embed",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue norm fl_norm",
        threads: 256,
        tg_memory: 128,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue swiglu fl_swiglu",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue add fl_add",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue moe_add fl_moe_add",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue sort fl_sort",
        threads: 1024,
        tg_memory: 4096,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue rows fl_rows_by_order",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue route pick fl_route_pick",
        threads: 32,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue decode partials fl_decode_vec",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue decode merge fl_merge_vec",
        threads: 1024,
        tg_memory: 4096,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue add_norm fl_add_norm",
        threads: 256,
        tg_memory: 128,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue moe_add_norm fl_moe_add_norm",
        threads: 256,
        tg_memory: 128,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue prep fl_prep",
        threads: 32,
        tg_memory: 1024,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue swiglu_gu fl_swiglu_gu",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint glue argmax fl_argmax",
        threads: 1024,
        tg_memory: 256,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint nax attention sliding fl_prompt_attention",
        threads: 64,
        tg_memory: 9472,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flint nax attention full fl_prompt_attention",
        threads: 64,
        tg_memory: 9472,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "moe_route logits flint tf_route_logits",
        threads: 256,
        tg_memory: 512,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "moe_route logits glm tf_route_logits",
        threads: 256,
        tg_memory: 512,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "moe_route logits glm igate tf_route_logits",
        threads: 256,
        tg_memory: 512,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "moe_route logits step5 tf_route_logits",
        threads: 256,
        tg_memory: 512,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn flint_s_launches_and_the_routers_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}

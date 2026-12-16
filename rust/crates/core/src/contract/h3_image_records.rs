//! MiniMax-H3-Image's launches: its edit encoder's, prompt path's and image decoder's kernels, each source-reserved.
//!
//! Port of `zig/src/core/contract/h3_image_records.zig` (33 lines).

use crate::contract::limits::MetalLaunch;

pub const ENCODER: &[MetalLaunch] = &[
    MetalLaunch {
        name: "minimax image encoder hie_conv",
        threads: 256,
        tg_memory: 16384,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "minimax image encoder hie_group_part",
        threads: 1024,
        tg_memory: 0,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "minimax image encoder hie_group_finish",
        threads: 1024,
        tg_memory: 0,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "minimax image encoder hie_norm_silu",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_minimax_h3_image_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(ENCODER, true), 0);
}

//! Hy4-flash's nax launches on Metal (tests/contract/metal_hy4_nax*.zig), as
//! mla_metal.zig's Nax encodes them.
//!
//! Port of `zig/src/core/contract/hy4_nax_records.zig` (16 lines). nax.h's
//! tensor ops keep every pipeline but the combine from an M1/M2 build ahead of
//! time: 128 threads each.

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "hy4 units mla_nax tf_hy4_absorb_nax",
        threads: 128,
        tg_memory: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units mla_nax tf_hy4_expand_gated_nax",
        threads: 128,
        tg_memory: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    // part[4][16][32] floats: each simdgroup's slice of a tile's scores
    MetalLaunch {
        name: "hy4 units mla_nax tf_hy4_attend_nax",
        threads: 128,
        tg_memory: 4 * 16 * 32 * 4,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units mla_nax tf_hy4_attend_nax_split",
        threads: 128,
        tg_memory: 4 * 16 * 32 * 4,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units mla_nax tf_hy4_attend_combine",
        threads: 128,
        tg_memory: 0,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn hy4_flashs_nax_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}

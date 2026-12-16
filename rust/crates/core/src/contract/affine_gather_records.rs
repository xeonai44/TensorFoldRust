//! core affine_mm at the widths Ornith-1.5-122B's routed block runs on tensor units: router rows and experts' gathers.
//!
//! Port of `zig/src/core/contract/affine_gather_records.zig` (19 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "affine_mm q8 g64 tf_affine_row_sums",
        threads: 64,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "affine_mm q8 g64 tf_affine_mm",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "affine_mm q4 g64 tf_affine_gather_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "affine_mm q4 g64 tf_affine_gather_64",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "affine_mm q4 g64 tf_affine_gather_scatter_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "affine_mm q4 g64 tf_affine_gather_scatter_64",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "affine_mm q8 g64 tf_affine_gather_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "affine_mm q8 g64 tf_affine_gather_64",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "affine_mm q8 g64 tf_affine_gather_scatter_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "affine_mm q8 g64 tf_affine_gather_scatter_64",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn affine_mm_s_gather_and_q8_g64_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}

//! Hy4-flash's ihc and DFly2 glue launches on Metal (tests/contract/metal_hy4_ihc.zig), M1/M2 limits from --offline.
//!
//! Port of `zig/src/core/contract/hy4_ihc_records.zig` (34 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "hy4 ihc tf_hy4_ihc_collapse_g4",
        threads: 256,
        tg_memory: 304,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_ihc_collapse_g8",
        threads: 256,
        tg_memory: 304,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_ihc_partials_g4",
        threads: 32,
        tg_memory: 0,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_ihc_partials_g8",
        threads: 32,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_ihc_finish_g4",
        threads: 256,
        tg_memory: 16,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_ihc_finish_g8",
        threads: 256,
        tg_memory: 16,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_tail_g4",
        threads: 256,
        tg_memory: 640,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_tail_g8",
        threads: 256,
        tg_memory: 640,
        m1: 832,
        m2: 832,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_head_g4",
        threads: 256,
        tg_memory: 64,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_head_g8",
        threads: 256,
        tg_memory: 64,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_seam_g4",
        threads: 256,
        tg_memory: 704,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_seam_g8",
        threads: 256,
        tg_memory: 704,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_ihc_add",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_draft_fuse",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc tf_hy4_draft_residual",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc control flush tf_hy4_ihc_collapse_g8",
        threads: 256,
        tg_memory: 304,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc control seven tf_hy4_ihc_collapse_g8",
        threads: 256,
        tg_memory: 304,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc control half tf_hy4_ihc_collapse_g8",
        threads: 256,
        tg_memory: 304,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc control slot0 tf_hy4_ihc_finish_g8",
        threads: 256,
        tg_memory: 16,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc control unweighted tf_hy4_tail_g8",
        threads: 256,
        tg_memory: 640,
        m1: 832,
        m2: 832,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc control once tf_hy4_seam_g8",
        threads: 256,
        tg_memory: 704,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc control onegate tf_hy4_ihc_add",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc control gain0 tf_hy4_draft_fuse",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 ihc control subtract tf_hy4_draft_residual",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn hy4_flash_s_ihc_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}

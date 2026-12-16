//! Hy4-flash's experts launches on Metal (tests/contract/metal_hy4_experts*.zig),
//! M1 and M2 limits from --offline.
//!
//! Port of `zig/src/core/contract/hy4_experts_records.zig` (44 lines).
//! Upstream builds the table through three comptime helpers (`portable`,
//! `units`, `dispatch`); the port writes the expanded table.

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "hy4 affine_experts tf_affine_experts_up_4",
        threads: 128,
        tg_memory: 0,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 affine_experts tf_affine_experts_down_4",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 affine_experts tf_affine_experts_up_8",
        threads: 128,
        tg_memory: 0,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 affine_experts tf_affine_experts_down_8",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 affine_experts silu-unrounded tf_affine_experts_up_4",
        threads: 128,
        tg_memory: 0,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 affine_experts weight-unrounded tf_affine_experts_down_8",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 affine_experts half-sums tf_affine_experts_down_4",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q4 tf_affine_row_sums",
        threads: 24,
        tg_memory: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q4 tf_affine_mm",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q4 tf_affine_gather_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q4 tf_affine_gather_64",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q4 tf_affine_gather_scatter_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q4 tf_affine_gather_scatter_64",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q4 tf_affine_gather_glu_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q4 tf_affine_gather_glu_64",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q8 tf_affine_row_sums",
        threads: 24,
        tg_memory: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q8 tf_affine_mm",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q8 tf_affine_gather_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q8 tf_affine_gather_64",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q8 tf_affine_gather_scatter_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q8 tf_affine_gather_scatter_64",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q8 tf_affine_gather_glu_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q8 tf_affine_gather_glu_64",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q4 map-ignored-glu tf_affine_gather_glu_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q8 mlx-sigmoid tf_affine_gather_glu_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units affine_mm q8 map-ignored-scatter tf_affine_gather_scatter_32",
        threads: 128,
        tg_memory: 9728,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units tensor_dispatch tf_hy4_qkv_split",
        threads: 128,
        tg_memory: 0,
        reserved: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units tensor_dispatch tf_hy4_active_experts",
        threads: 256,
        tg_memory: 32,
        reserved: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units tensor_dispatch tf_hy4_group_pairs",
        threads: 1024,
        tg_memory: 20608,
        reserved: 1024,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units tensor_dispatch kv-short tf_hy4_qkv_split",
        threads: 128,
        tg_memory: 0,
        reserved: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units tensor_dispatch pair0-dropped tf_hy4_active_experts",
        threads: 256,
        tg_memory: 32,
        reserved: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 units tensor_dispatch own-row tf_hy4_group_pairs",
        threads: 1024,
        tg_memory: 20608,
        reserved: 1024,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];

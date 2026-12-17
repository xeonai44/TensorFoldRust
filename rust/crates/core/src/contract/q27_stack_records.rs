//! Qwen27 stack launches: source reservations for flat glue; tensor-op qk
//! stays at at most 256 threads.
//!
//! Port of `zig/src/core/contract/q27_stack_records.zig` (35 lines). The
//! nested comptime loop over the sk values and row blocks (dropping tiles over
//! 32 KiB of scores) is expanded by hand -- 45 qk launches plus the three flat
//! ones, the 48 upstream asserts. Upstream's walk also checks each launch
//! against `registry.all_metal`, whose base table is still partial, so the
//! port pins the fit check.

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "q27 stack qk sk1 rows8 tf_qk",
        threads: 32,
        tg_memory: 0,
        dynamic: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk1 rows16 tf_qk",
        threads: 32,
        tg_memory: 0,
        dynamic: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk1 rows24 tf_qk",
        threads: 32,
        tg_memory: 0,
        dynamic: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk1 rows32 tf_qk",
        threads: 32,
        tg_memory: 0,
        dynamic: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk1 rows40 tf_qk",
        threads: 32,
        tg_memory: 0,
        dynamic: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk1 rows48 tf_qk",
        threads: 32,
        tg_memory: 0,
        dynamic: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk2 rows8 tf_qk",
        threads: 64,
        tg_memory: 0,
        dynamic: 1024,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk2 rows16 tf_qk",
        threads: 64,
        tg_memory: 0,
        dynamic: 2048,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk2 rows24 tf_qk",
        threads: 64,
        tg_memory: 0,
        dynamic: 3072,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk2 rows32 tf_qk",
        threads: 64,
        tg_memory: 0,
        dynamic: 4096,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk2 rows40 tf_qk",
        threads: 64,
        tg_memory: 0,
        dynamic: 5120,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk2 rows48 tf_qk",
        threads: 64,
        tg_memory: 0,
        dynamic: 6144,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk3 rows8 tf_qk",
        threads: 96,
        tg_memory: 0,
        dynamic: 2048,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk3 rows16 tf_qk",
        threads: 96,
        tg_memory: 0,
        dynamic: 4096,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk3 rows24 tf_qk",
        threads: 96,
        tg_memory: 0,
        dynamic: 6144,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk3 rows32 tf_qk",
        threads: 96,
        tg_memory: 0,
        dynamic: 8192,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk3 rows40 tf_qk",
        threads: 96,
        tg_memory: 0,
        dynamic: 10240,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk3 rows48 tf_qk",
        threads: 96,
        tg_memory: 0,
        dynamic: 12288,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk4 rows8 tf_qk",
        threads: 128,
        tg_memory: 0,
        dynamic: 3072,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk4 rows16 tf_qk",
        threads: 128,
        tg_memory: 0,
        dynamic: 6144,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk4 rows24 tf_qk",
        threads: 128,
        tg_memory: 0,
        dynamic: 9216,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk4 rows32 tf_qk",
        threads: 128,
        tg_memory: 0,
        dynamic: 12288,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk4 rows40 tf_qk",
        threads: 128,
        tg_memory: 0,
        dynamic: 15360,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk4 rows48 tf_qk",
        threads: 128,
        tg_memory: 0,
        dynamic: 18432,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk5 rows8 tf_qk",
        threads: 160,
        tg_memory: 0,
        dynamic: 4096,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk5 rows16 tf_qk",
        threads: 160,
        tg_memory: 0,
        dynamic: 8192,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk5 rows24 tf_qk",
        threads: 160,
        tg_memory: 0,
        dynamic: 12288,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk5 rows32 tf_qk",
        threads: 160,
        tg_memory: 0,
        dynamic: 16384,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk5 rows40 tf_qk",
        threads: 160,
        tg_memory: 0,
        dynamic: 20480,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk5 rows48 tf_qk",
        threads: 160,
        tg_memory: 0,
        dynamic: 24576,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk6 rows8 tf_qk",
        threads: 192,
        tg_memory: 0,
        dynamic: 5120,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk6 rows16 tf_qk",
        threads: 192,
        tg_memory: 0,
        dynamic: 10240,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk6 rows24 tf_qk",
        threads: 192,
        tg_memory: 0,
        dynamic: 15360,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk6 rows32 tf_qk",
        threads: 192,
        tg_memory: 0,
        dynamic: 20480,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk6 rows40 tf_qk",
        threads: 192,
        tg_memory: 0,
        dynamic: 25600,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk6 rows48 tf_qk",
        threads: 192,
        tg_memory: 0,
        dynamic: 30720,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk7 rows8 tf_qk",
        threads: 224,
        tg_memory: 0,
        dynamic: 6144,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk7 rows16 tf_qk",
        threads: 224,
        tg_memory: 0,
        dynamic: 12288,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk7 rows24 tf_qk",
        threads: 224,
        tg_memory: 0,
        dynamic: 18432,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk7 rows32 tf_qk",
        threads: 224,
        tg_memory: 0,
        dynamic: 24576,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk7 rows40 tf_qk",
        threads: 224,
        tg_memory: 0,
        dynamic: 30720,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk8 rows8 tf_qk",
        threads: 256,
        tg_memory: 0,
        dynamic: 7168,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk8 rows16 tf_qk",
        threads: 256,
        tg_memory: 0,
        dynamic: 14336,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk8 rows24 tf_qk",
        threads: 256,
        tg_memory: 0,
        dynamic: 21504,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack qk sk8 rows32 tf_qk",
        threads: 256,
        tg_memory: 0,
        dynamic: 28672,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "core deltanet tf_delta_gdn_pre_vectors",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack mlp xs0 q27_mlp_rows",
        threads: 256,
        tg_memory: 2048,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 stack mlp xs1 q27_mlp_rows",
        threads: 256,
        tg_memory: 2048,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn q27_stack_launches_fit_source_declared_limits() {
    use crate::contract::registry;
    assert_eq!(RECORDS.len(), 48);
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}

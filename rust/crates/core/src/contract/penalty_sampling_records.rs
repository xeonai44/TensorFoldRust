//! tf_penalize_rows' resources: nvcc 13.0.88 (the baseline), 13.2 and 13.3
//! compile it the same on all five targets.
//!
//! Port of `zig/src/core/contract/penalty_sampling_records.zig` (27 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[CudaRecord {
    launch: CudaLaunch {
        name: "sample tf_penalize_rows",
        symbol: "tf_penalize_rows",
        image: "sample",
        threads: 256,
        ..CudaLaunch::DEFAULT
    },
    usage: [
        Usage {
            regs: 14,
            static_: 0,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 14,
            static_: 0,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 14,
            static_: 0,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 16,
            static_: 0,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 16,
            static_: 0,
            bound: 256,
            ..Usage::DEFAULT
        },
    ],
    ..CudaRecord::DEFAULT
}];

/// Upstream: `penalty_sampling_records.zig:10  test "penalty receipt: the
/// 13.0 measurement fits every target, and the later releases read the same"`.
#[test]
fn the_13_0_measurement_fits_every_target_and_the_later_releases_read_the_same() {
    use crate::contract::limits::Nvcc;
    use crate::contract::registry;
    assert_eq!(registry::check_cuda(RECORDS, true), 0);
    for (u, regs) in RECORDS[0].usage.iter().zip([14u32, 14, 14, 16, 16]) {
        assert_eq!(
            *u,
            Usage {
                regs,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            }
        );
    }
    for rel in [
        None,
        Some(Nvcc {
            major: 13,
            minor: 0,
        }),
        Some(Nvcc {
            major: 13,
            minor: 2,
        }),
        Some(Nvcc {
            major: 13,
            minor: 3,
        }),
    ] {
        assert_eq!(registry::usage_for(&RECORDS[0], rel), RECORDS[0].usage);
    }
}

/// Upstream: `penalty_sampling_records.zig:18  test "penalty receipt: the
/// landed and full unions hold the measured entry once"`. The `all_cuda`
/// union's base table is still partial, so only the landed union is checked.
#[test]
fn the_landed_union_holds_the_measured_entry_once() {
    let list = crate::contract::registry_joins::landed_cuda();
    let mut found = 0;
    for record in &list {
        if record.launch.image == "sample" && record.launch.symbol == "tf_penalize_rows" {
            found += 1;
            assert_eq!(*record, RECORDS[0]);
        }
    }
    assert_eq!(found, 1);
}

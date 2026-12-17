//! Pitched-draw resources measured at stack 181 with nvcc 13.0.88 for the five
//! SM targets.
//!
//! Port of `zig/src/core/contract/proposal_sampling_records.zig` (58 lines).
//! Upstream's union walks need `registry.all_cuda`, whose base table is still
//! partial, so the port pins the receipt and the landed-union half.

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

// The GB10 kernel-contract-limits run measured the shared buffer; nvcc 13.3
// has a separate receipt.
pub const RECORDS: &[CudaRecord] = &[CudaRecord {
    launch: CudaLaunch {
        name: "sample tf_draw_pitched",
        symbol: "tf_draw_pitched",
        image: "sample",
        threads: 1024,
        ..CudaLaunch::DEFAULT
    },
    usage: [
        Usage {
            regs: 57,
            static_: 9752,
            bound: 1024,
            local: 0,
        },
        Usage {
            regs: 64,
            static_: 9752,
            bound: 1024,
            local: 0,
        },
        Usage {
            regs: 64,
            static_: 9752,
            bound: 1024,
            local: 0,
        },
        Usage {
            regs: 64,
            static_: 9752,
            bound: 1024,
            local: 0,
        },
        Usage {
            regs: 64,
            static_: 9752,
            bound: 1024,
            local: 0,
        },
    ],
    ..CudaRecord::DEFAULT
}];

/// Upstream: `proposal_sampling_records.zig:9  test "pitched resource receipt:
/// nvcc 13.0 at stack 181 fits every recorded target"`.
#[test]
fn pitched_resource_receipt_nvcc_13_0_at_stack_181_fits_every_recorded_target() {
    use crate::contract::limits::{Nvcc, SMS};
    use crate::contract::registry;
    let record = RECORDS[0];
    assert_eq!(registry::check_cuda(RECORDS, true), 0);
    for (i, target) in SMS.iter().enumerate() {
        assert_eq!(target.sm, [80u32, 86, 89, 120, 121][i]);
        assert_eq!(
            record.usage[i],
            Usage {
                regs: [57u32, 64, 64, 64, 64][i],
                static_: 9752,
                bound: 1024,
                local: 0,
            }
        );
    }
    assert_eq!(registry::usage_for(&record, None), record.usage);
    assert_eq!(
        registry::usage_for(
            &record,
            Some(Nvcc {
                major: 13,
                minor: 0
            })
        ),
        record.usage
    );
}

/// Upstream: `proposal_sampling_records.zig:14  test "pitched resource
/// receipt: unions retain the base and select the 13.3 receipt"`. Only the
/// landed union is checked.
#[test]
fn the_landed_union_retains_the_base_receipt() {
    let list = crate::contract::registry_joins::landed_cuda();
    let mut found = 0;
    for record in &list {
        if record.launch.image == "sample" && record.launch.symbol == "tf_draw_pitched" {
            found += 1;
            assert_eq!(*record, RECORDS[0]);
        }
    }
    assert_eq!(found, 1);
}

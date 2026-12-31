//! Five-SM 13.0 resource receipts leave unmeasured compilers and old one-SM
//! fallback records separate.
//!
//! Port of `zig/src/core/contract/qwen4_cuda_receipts_test.zig` (42 lines):
//! the single host walk over every `qwen4_` record in `registry.all_cuda`.

use crate::contract::limits::{self, Nvcc, Usage};
use crate::contract::registry;
use crate::contract::registry_joins::all_cuda;
use crate::contract::registry_shared_attention::NONE;

/// Mirrors `qwen4_cuda_receipts_test.zig:5  test "Qwen4 CUDA receipts: fresh 13.0 resources fit five SMs without qualifying another compiler"`.
#[test]
fn qwen4_cuda_receipts_fresh_13_0_resources_fit_five_sms_without_qualifying_another_compiler() {
    let mut count: usize = 0;
    for record in all_cuda() {
        if !record.launch.image.starts_with("qwen4_") {
            continue;
        }
        if record.launch.symbol == "q4_exlr8_jobs" {
            assert_eq!(
                registry::usage_for(
                    &record,
                    Some(Nvcc {
                        major: 13,
                        minor: 0
                    })
                ),
                NONE
            );
            assert_eq!(record.launch.threads, 32);
            continue;
        }
        count += 1;
        let measured = registry::usage_for(
            &record,
            Some(Nvcc {
                major: 13,
                minor: 0,
            }),
        );
        assert!(measured[4].regs > 0);
        assert!(record.later_pending);
        assert_eq!(registry::usage_for(&record, None), record.usage);
        assert_eq!(
            registry::usage_for(
                &record,
                Some(Nvcc {
                    major: 13,
                    minor: 1
                })
            ),
            record.usage
        );
        let routed = record.launch.symbol.starts_with("q4_");
        if routed {
            assert_eq!(record.usage, NONE);
        }
        for missing in record.usage[0..4].iter() {
            assert_eq!(*missing, Usage::default());
        }
        let expected_missing = if routed { 5 } else { 4 };
        assert_eq!(
            registry::check_cuda(std::slice::from_ref(&record), true),
            expected_missing
        );
        let mut fresh = record;
        fresh.usage = measured;
        assert_eq!(registry::check_cuda(std::slice::from_ref(&fresh), true), 0);
        let mut text = String::new();
        assert_eq!(
            limits::cuda(&record.launch, &measured[4], &limits::SMS[4], &mut text),
            0
        );
        assert_eq!(record.launch.dynamic, 0);
        let bound = if record.launch.symbol.starts_with("q4_route") {
            32
        } else {
            record.launch.threads
        };
        assert_eq!(measured[4].bound, bound);
        for version in [
            Nvcc {
                major: 13,
                minor: 2,
            },
            Nvcc {
                major: 13,
                minor: 3,
            },
            Nvcc {
                major: 14,
                minor: 0,
            },
        ] {
            assert_eq!(registry::usage_for(&record, Some(version)), NONE);
        }
        let mut absent = record;
        absent.usage = NONE;
        assert_eq!(registry::check_cuda(std::slice::from_ref(&absent), true), 5);
    }
    assert_eq!(count, 42);
}

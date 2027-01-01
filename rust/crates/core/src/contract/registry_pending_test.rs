//! Missing 13.0 resources still refuse qualification after measured rows are
//! restored.
//!
//! Port of `zig/src/core/contract/registry_pending_test.zig` (83 lines): all
//! five host walks. Upstream's trailing import-only `test` block pulls in the
//! per-table walks (`flashnext_heads_records`, `moetile_records`,
//! `qmmf_prompt_records`), which already live in their Rust modules.

use crate::contract::limits::{self, CudaLaunch, Nvcc, Usage};
use crate::contract::registry;
use crate::contract::registry_joins::{cuda_pending, dsv41_pending};
use crate::contract::registry_shared_attention::{CudaRecord, NONE};
use crate::contract::registry_target::{TargetDecision, target_decision};

/// Mirrors `registry_pending_test.zig:15  test "CUDA lane resources distinguish recorded launches from missing receipts"`.
#[test]
fn cuda_lane_resources_distinguish_recorded_launches_from_missing_receipts() {
    for r in cuda_pending() {
        assert!(r.launch.threads > 0);
        let mut missing: usize = 0;
        for (sm, usage) in limits::SMS.iter().zip(r.usage.iter()) {
            if target_decision(&r, sm, usage) != TargetDecision::Applicable {
                continue;
            }
            if usage.regs == 0 {
                missing += 1;
            } else {
                let mut text = String::new();
                assert_eq!(limits::cuda(&r.launch, usage, sm, &mut text), 0);
            }
        }
        assert_eq!(
            missing,
            registry::check_cuda(std::slice::from_ref(&r), true)
        );
        for measured in registry::cuda() {
            assert_ne!(r.launch.symbol, measured.launch.symbol);
        }
    }
}

/// Mirrors `registry_pending_test.zig:32  test "DeepSeek recorded resources fit and missing applicable receipts still refuse"`.
#[test]
fn deepseek_recorded_resources_fit_and_missing_applicable_receipts_still_refuse() {
    for record in dsv41_pending() {
        let applicable = target_decision(&record, &limits::SMS[4], &record.usage[4])
            == TargetDecision::Applicable;
        let missing = record.usage == NONE;
        assert_eq!(
            applicable && missing,
            registry::check_cuda(std::slice::from_ref(&record), true) > 0
        );
    }
}

/// Mirrors `registry_pending_test.zig:40  test "optional shared-memory variants are N/A while supported variants still require measured usage"`.
#[test]
fn optional_shared_memory_variants_are_na_while_supported_variants_require_measured_usage() {
    let t = &limits::SMS[4];
    let mut oversized: usize = 0;
    for r in dsv41_pending() {
        if r.launch.dynamic > t.smem_optin {
            assert_eq!(
                target_decision(&r, t, &r.usage[4]),
                TargetDecision::OptionalSharedLimit
            );
            assert_eq!(registry::check_cuda(std::slice::from_ref(&r), true), 0);
            oversized += 1;
        }
    }
    assert_eq!(oversized, 7);
    let supported = dsv41_pending()[0];
    assert_eq!(
        target_decision(&supported, t, &supported.usage[4]),
        TargetDecision::Applicable
    );
    assert_eq!(
        registry::check_cuda(std::slice::from_ref(&supported), true),
        0
    );
    let mut unmeasured = supported;
    unmeasured.usage = NONE;
    assert!(registry::check_cuda(std::slice::from_ref(&unmeasured), true) > 0);
}

/// Mirrors `registry_pending_test.zig:58  test "Dory resources qualify all five measured SMs and preserve pending later compilers"`.
#[test]
fn dory_resources_qualify_all_five_measured_sms_and_preserve_pending_later_compilers() {
    for r in crate::contract::dory_cuda_records::CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
        assert_eq!(
            registry::usage_for(
                r,
                Some(Nvcc {
                    major: 13,
                    minor: 0
                })
            ),
            r.usage
        );
        for version in [
            Nvcc {
                major: 13,
                minor: 2,
            },
            Nvcc {
                major: 14,
                minor: 0,
            },
        ] {
            assert_eq!(registry::usage_for(r, Some(version)), NONE);
        }
    }
}

/// Mirrors `registry_pending_test.zig:67  test "targeted CUDA launches still refuse every missing applicable receipt"`.
#[test]
fn targeted_cuda_launches_still_refuse_every_missing_applicable_receipt() {
    let mut record = CudaRecord {
        launch: CudaLaunch {
            name: "targeted fixture",
            symbol: "tf_targeted_fixture",
            image: "fixture",
            threads: 128,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    };
    assert_eq!(registry::check_cuda(std::slice::from_ref(&record), true), 2);
    record.usage[3] = Usage {
        regs: 32,
        static_: 0,
        bound: 128,
        ..Usage::DEFAULT
    };
    assert_eq!(registry::check_cuda(std::slice::from_ref(&record), true), 1);
    record.usage[4] = record.usage[3];
    assert_eq!(registry::check_cuda(std::slice::from_ref(&record), true), 0);
}

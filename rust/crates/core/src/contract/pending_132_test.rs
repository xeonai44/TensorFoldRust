//! Explicit compiler selection keeps newly recorded 13.0 resources separate
//! from later receipts.
//!
//! Port of `zig/src/core/contract/pending_132_test.zig` (108 lines): all four
//! host walks over the joined CUDA registry and its nvcc 13.x receipts.

use crate::contract::limits::{self, Nvcc, Usage};
use crate::contract::measurements::{main_130, pending_133, qwen_lanes_133};
use crate::contract::registry;
use crate::contract::registry_joins::all_cuda;
use crate::contract::registry_shared_attention::NONE;

fn receipt_133(name: &str) -> Option<[Usage; limits::SMS.len()]> {
    pending_133::RECORDS
        .iter()
        .find(|r| r.name == name)
        .map(|r| r.usage)
}

fn find_by_name(name: &str) -> Option<crate::contract::registry_shared_attention::CudaRecord> {
    all_cuda().into_iter().find(|r| r.launch.name == name)
}

/// Mirrors `pending_132_test.zig:11  test "compiler receipts: new 13.0 records preserve independent 13.2 selection"`.
#[test]
fn compiler_receipts_new_13_0_records_preserve_independent_13_2_selection() {
    let r = find_by_name("tf_topk_slices").expect("missing pending record");
    let want = [
        Usage {
            regs: 24,
            static_: 16448,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 20,
            static_: 16448,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 20,
            static_: 16448,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 28,
            static_: 16448,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 28,
            static_: 16448,
            bound: 256,
            ..Usage::DEFAULT
        },
    ];
    for version in [
        None,
        Some(Nvcc {
            major: 13,
            minor: 0,
        }),
        Some(Nvcc {
            major: 13,
            minor: 1,
        }),
    ] {
        assert_eq!(registry::usage_for(&r, version), want);
    }
    assert_eq!(
        registry::usage_for(
            &r,
            Some(Nvcc {
                major: 13,
                minor: 2
            })
        ),
        want
    );
    assert_eq!(
        registry::usage_for(
            &r,
            Some(Nvcc {
                major: 13,
                minor: 3
            })
        ),
        want
    );
    let mut unseen = r;
    unseen.launch.name = "an unmeasured future launch";
    assert_eq!(
        registry::usage_for(
            &unseen,
            Some(Nvcc {
                major: 13,
                minor: 2
            })
        ),
        NONE
    );
}

/// Mirrors `pending_132_test.zig:36  test "prompt int8: five-SM receipts remain independent of later releases, 13.3's receipts belong to exactly 13.3"`.
#[test]
fn prompt_int8_five_sm_receipts_remain_independent_of_later_releases() {
    for name in [
        "w4a8_prefill tf_w4a8_quantize",
        "w4a8_prefill tf_w4a8_prefill",
    ] {
        let row = find_by_name(name).expect("missing int8 record");
        let want: [Usage; limits::SMS.len()] = if name == "w4a8_prefill tf_w4a8_prefill" {
            [
                Usage {
                    regs: 216,
                    static_: 0,
                    bound: 256,
                    ..Usage::DEFAULT
                },
                Usage {
                    regs: 216,
                    static_: 0,
                    bound: 256,
                    ..Usage::DEFAULT
                },
                Usage {
                    regs: 216,
                    static_: 0,
                    bound: 256,
                    ..Usage::DEFAULT
                },
                Usage {
                    regs: 165,
                    static_: 0,
                    bound: 256,
                    ..Usage::DEFAULT
                },
                Usage {
                    regs: 165,
                    static_: 0,
                    bound: 256,
                    ..Usage::DEFAULT
                },
            ]
        } else {
            [Usage {
                regs: 27,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            }; limits::SMS.len()]
        };
        assert_eq!(
            registry::usage_for(
                &row,
                Some(Nvcc {
                    major: 13,
                    minor: 0
                })
            ),
            want
        );
        for version in [
            Some(Nvcc {
                major: 13,
                minor: 2,
            }),
            Some(Nvcc {
                major: 14,
                minor: 0,
            }),
        ] {
            assert_eq!(registry::usage_for(&row, version), NONE);
        }
        assert_eq!(
            registry::usage_for(
                &row,
                Some(Nvcc {
                    major: 13,
                    minor: 3
                })
            ),
            receipt_133(name).expect("13.3 receipt")
        );
    }
    for receipt in qwen_lanes_133::RECORDS {
        let row = find_by_name(receipt.name).expect("missing decode record");
        assert_eq!(
            registry::usage_for(
                &row,
                Some(Nvcc {
                    major: 13,
                    minor: 0
                })
            ),
            main_130::lookup(row.launch.name).unwrap_or(row.usage)
        );
        for version in [
            Some(Nvcc {
                major: 13,
                minor: 2,
            }),
            Some(Nvcc {
                major: 13,
                minor: 4,
            }),
            Some(Nvcc {
                major: 14,
                minor: 0,
            }),
        ] {
            assert_eq!(registry::usage_for(&row, version), NONE);
        }
        assert_eq!(
            registry::usage_for(
                &row,
                Some(Nvcc {
                    major: 13,
                    minor: 3
                })
            ),
            receipt.usage
        );
    }
    // the pending launches' 13.3 receipts: each names a registered launch, keeps
    // 13.0's record there, and is 13.3's
    for receipt in pending_133::RECORDS {
        let row = find_by_name(receipt.name)
            .unwrap_or_else(|| panic!("missing pending record: {}", receipt.name));
        assert_eq!(
            registry::usage_for(
                &row,
                Some(Nvcc {
                    major: 13,
                    minor: 0
                })
            ),
            main_130::lookup(row.launch.name).unwrap_or(row.usage)
        );
        assert_eq!(
            registry::usage_for(
                &row,
                Some(Nvcc {
                    major: 13,
                    minor: 3
                })
            ),
            receipt.usage
        );
    }
}

/// Mirrors `pending_132_test.zig:69  test "compiler receipts: 13.0 additions cannot replace a different later measurement"`.
#[test]
fn compiler_receipts_13_0_additions_cannot_replace_a_different_later_measurement() {
    let row = find_by_name("qwen35 tf_q35_gdn_slots_1").expect("missing lane record");
    let old = registry::usage_for(
        &row,
        Some(Nvcc {
            major: 13,
            minor: 0,
        }),
    );
    let later = registry::usage_for(
        &row,
        Some(Nvcc {
            major: 13,
            minor: 2,
        }),
    );
    assert_eq!(old[4].static_, 4096);
    assert_eq!(old[4].regs, 72);
    assert_eq!(later[4].static_, 5120);
    assert_eq!(later[4].regs, 40);
    let mut absent = row;
    absent.launch.name = "a launch with only a 13.0 receipt";
    assert_eq!(
        registry::usage_for(
            &absent,
            Some(Nvcc {
                major: 13,
                minor: 1
            })
        ),
        old
    );
    for version in [
        Some(Nvcc {
            major: 13,
            minor: 2,
        }),
        Some(Nvcc {
            major: 13,
            minor: 3,
        }),
        Some(Nvcc {
            major: 14,
            minor: 0,
        }),
    ] {
        assert_eq!(registry::usage_for(&absent, version), NONE);
    }
}

/// Mirrors `pending_132_test.zig:86  test "compiler receipts: Qwen BF16 rows keep measured 13.0 usage, 13.3's receipt, and pending other later releases"`.
#[test]
fn compiler_receipts_qwen_bf16_rows_keep_measured_13_0_usage_and_pending_later_releases() {
    let names = ["tf_q35_embed_bf16", "tf_q35_dense_bf16"];
    let regs = [[16u32, 16, 16, 40, 40], [34, 40, 40, 42, 42]];
    for (i, symbol) in names.iter().enumerate() {
        let row = all_cuda()
            .into_iter()
            .find(|r| r.launch.symbol == *symbol)
            .expect("missing bf16 record");
        assert_eq!(row.launch.image, "qwen35_bf16_rows");
        assert_eq!(row.launch.threads, 256);
        let mut want = [Usage::DEFAULT; limits::SMS.len()];
        for (u, &count) in want.iter_mut().zip(&regs[i]) {
            u.regs = count;
            u.static_ = if i == 0 { 0 } else { 32 };
            u.bound = 256;
        }
        for version in [
            None,
            Some(Nvcc {
                major: 13,
                minor: 0,
            }),
            Some(Nvcc {
                major: 13,
                minor: 1,
            }),
        ] {
            assert_eq!(registry::usage_for(&row, version), want);
        }
        for (sm, usage) in limits::SMS.iter().zip(want.iter()) {
            let mut problems = String::new();
            assert_eq!(limits::cuda(&row.launch, usage, sm, &mut problems), 0);
        }
        for version in [
            Some(Nvcc {
                major: 13,
                minor: 2,
            }),
            Some(Nvcc {
                major: 14,
                minor: 0,
            }),
        ] {
            assert_eq!(registry::usage_for(&row, version), NONE);
        }
        assert_eq!(
            registry::usage_for(
                &row,
                Some(Nvcc {
                    major: 13,
                    minor: 3
                })
            ),
            receipt_133(row.launch.name).expect("13.3 receipt")
        );
    }
}

//! Mirrors the six inline walks of `zig/src/families/flashnext/batch_meta_test.zig`
//! over the already-ported [`crate::batch_meta`] host surface. Test-only:
//! the production port lives in `batch_meta.rs`.

use crate::batch_meta::{Plan, Round, Window, fit, refusal, shared};

/// Mirrors `batch_meta_test.zig:4` "packed windows keep unequal session
/// positions and contiguous scratch rows".
#[test]
fn packed_windows_keep_unequal_session_positions_and_contiguous_scratch_rows() {
    let p = Plan::init(
        &[
            Window {
                slot: 3,
                pos: 19,
                rows: 3,
            },
            Window {
                slot: 0,
                pos: 2047,
                rows: 2,
            },
            Window {
                slot: 5,
                pos: 9000,
                rows: 1,
            },
        ],
        10_000,
    )
    .expect("plan");
    assert_eq!(6, p.total);
    assert_eq!(&[19, 20, 21, 2047, 2048, 9000], &p.positions[..p.total]);
    assert_eq!(&[20, 21, 22, 2048, 2049, 9001], &p.keys[..p.total]);
    assert_eq!(&[0, 3, 5], &p.starts[..3]);
}

/// Mirrors `batch_meta_test.zig:16` "invalid batches fail before any session
/// state is changed".
#[test]
fn invalid_batches_fail_before_any_session_state_is_changed() {
    use crate::batch_meta::BatchMetaError as E;
    assert_eq!(Plan::init(&[], 32), Err(E::EmptyBatch));
    assert_eq!(
        Plan::init(
            &[Window {
                slot: 0,
                pos: 0,
                rows: 0
            }],
            32
        ),
        Err(E::EmptyWindow)
    );
    assert_eq!(
        Plan::init(
            &[
                Window {
                    slot: 1,
                    pos: 0,
                    rows: 1
                },
                Window {
                    slot: 1,
                    pos: 8,
                    rows: 1
                },
            ],
            32
        ),
        Err(E::DuplicateSlot)
    );
    assert_eq!(
        Plan::init(
            &[
                Window {
                    slot: 0,
                    pos: 0,
                    rows: 9
                },
                Window {
                    slot: 1,
                    pos: 0,
                    rows: 8
                },
            ],
            32
        ),
        Err(E::TooManyRows)
    );
    assert_eq!(
        Plan::init(
            &[Window {
                slot: 0,
                pos: u32::MAX,
                rows: 1
            }],
            32
        ),
        Err(E::ContextFull)
    );
    let p = Plan::init(
        &[Window {
            slot: 0,
            pos: 31,
            rows: 1,
        }],
        32,
    )
    .expect("edge plan");
    assert_eq!(32, p.keys[0]);
}

/// Mirrors `batch_meta_test.zig:34` "slot admission reserves all caches before
/// admitting a fixed request count".
#[test]
fn slot_admission_reserves_all_caches_before_admitting_a_fixed_request_count() {
    use crate::batch_meta::BatchMetaError as E;
    assert_eq!(3, fit(8, false, 20, 8).expect("fit"));
    assert_eq!(Err(E::OverMemoryLimit), fit(4, true, 20, 8));
    assert_eq!(1, fit(8, false, 0, 8).expect("one floor"));
    assert_eq!(Err(E::BadSlotBudget), fit(2, false, 20, 0));
    assert_eq!(16, fit(16, true, u64::MAX, 1).expect("sixteen"));
    assert_eq!(Err(E::OverMemoryLimit), fit(17, true, u64::MAX, 1));
}

/// Mirrors `batch_meta_test.zig:43` "shared draft before keep and lone draft
/// after rejection use the same forward provenance".
#[test]
fn shared_draft_before_keep_and_lone_draft_after_rejection_use_the_same_forward_provenance() {
    use crate::batch_meta::BatchMetaError as E;
    let mut shared_r = Round::default();
    let mut lone = Round::default();
    shared_r.begin(2047, 4).expect("shared begin");
    lone.begin(9000, 3).expect("lone begin");
    shared_r.draft(2047, &[0, 1], 2).expect("shared draft");
    shared_r.keep(2).expect("shared keep");
    lone.keep(1).expect("lone keep");
    lone.draft(9000, &[0], 1).expect("lone draft");
    assert_eq!(Err(E::KeepOutOfStep), lone.keep(1));
    assert_eq!(Err(E::DraftOutOfStep), lone.draft(9001, &[0], 1));
    assert_eq!(
        Err(E::TreeDraftsUnsupported),
        shared_r.draft(2047, &[0, 2], 2)
    );
    assert_eq!(Err(E::DraftOutOfStep), shared_r.draft(2047, &[0, 1], 1));
    assert_eq!(
        Err(E::DraftOutOfStep),
        shared_r.draft(2047, &[0, 1, 2, 3, 4], 5)
    );
    shared_r.begin(2049, 1).expect("second begin");
    shared_r.keep(1).expect("second keep");
    shared_r.draft(2049, &[0], 1).expect("second draft");
    lone = Round::default();
    assert_eq!(Err(E::DraftOutOfStep), lone.draft(9000, &[0], 1));
    lone.begin(0, 1).expect("lone begin");
    assert_eq!(Err(E::WindowOutOfStep), lone.begin(1, 1));
}

/// Mirrors `batch_meta_test.zig:66` "an explicit count above one selects
/// shared sessions while auto, one, learning and pairs keep their host".
#[test]
fn an_explicit_count_above_one_selects_shared_sessions_while_auto_one_learning_and_pairs_keep_their_host()
 {
    use crate::batch_meta::BatchMetaError as E;
    assert!(!shared(false, 8, false, false)); // auto: the single host, lone decode as 1.0.12's
    assert!(shared(true, 4, false, false));
    assert!(!shared(true, 1, false, false));
    assert!(!shared(false, 8, true, false));
    assert!(!shared(false, 8, false, true));
    assert!(!shared(true, 4, false, true));
    assert_eq!(1, fit(16, false, 0, 1024).expect("auto floor"));
    assert_eq!(3, fit(16, false, 2048, 1024).expect("three slots"));
    assert_eq!(Err(E::OverMemoryLimit), fit(4, true, 2048, 1024));
}

/// Mirrors `batch_meta_test.zig:78` "an explicit --parallel above one refuses
/// pairs and learning alike, auto and one never refuse".
#[test]
fn an_explicit_parallel_above_one_refuses_pairs_and_learning_alike_auto_and_one_never_refuse() {
    assert!(refusal(false, 16, true, true).is_none());
    assert!(refusal(true, 1, true, true).is_none());
    assert!(refusal(true, 4, false, false).is_none());
    assert!(
        refusal(true, 4, true, false)
            .unwrap()
            .contains("--speed-up")
    );
    assert!(refusal(true, 4, true, true).unwrap().contains("--speed-up"));
    let learn = refusal(true, 4, false, true).unwrap();
    assert!(learn.contains("--learn"));
    assert!(learn.contains("--spill-gib"));
}

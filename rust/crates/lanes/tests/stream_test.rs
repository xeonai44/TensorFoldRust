//! The stream's commit, loop guard and answer limits.
//!
//! Port of `zig/src/core/lanes/stream_test.zig` (43 lines).

use tensorfold_lanes::stream::{Reason, Spec, Stream};

/// Upstream: `stream_test.zig:9  test "commit stops at eos and length"`.
#[test]
fn commit_stops_at_eos_and_length() {
    let mut s = Stream::init(Spec {
        eos: &[9],
        ..Spec::new("a", &[1, 2], 3)
    });
    assert_eq!(s.commit(&[5, 9, 7], &[]).unwrap(), 2);
    assert_eq!(s.emitted(), &[5, 9]);
    assert!(s.finished && s.reason == Reason::Stop);
}

/// Upstream: `stream_test.zig:18  test "a logprob stream lands a row with
/// each token it lands, and refuses tokens without rows"`.
#[test]
fn a_logprob_stream_lands_a_row_with_each_token_it_lands() {
    use tensorfold_engine::LogprobRow;
    let mut s = Stream::init(Spec {
        eos: &[9],
        logprobs: Some(0),
        ..Spec::new("a", &[1, 2], 3)
    });
    assert!(s.commit(&[5], &[]).is_err());
    let rows = [
        LogprobRow {
            token: 5,
            logprob: -0.5,
            ..LogprobRow::default()
        },
        LogprobRow {
            token: 9,
            logprob: -1.0,
            ..LogprobRow::default()
        },
        LogprobRow {
            token: 7,
            logprob: -2.0,
            ..LogprobRow::default()
        },
    ];
    assert_eq!(s.commit(&[5, 9, 7], &rows).unwrap(), 2);
    assert_eq!(s.rows.len(), 2);
    assert_eq!(s.rows[1].token, 9);
}

/// Upstream: `stream_test.zig:29  test "answer_max limits the reply after the
/// think block, not the reasoning"`.
#[test]
fn answer_max_limits_the_reply_after_the_think_block_not_the_reasoning() {
    let mut s = Stream::init(Spec {
        think_end: 91,
        answer_max: 2,
        ..Spec::new("answer", &[1], 12)
    });
    assert_eq!(s.commit(&[5, 6, 7, 8, 91], &[]).unwrap(), 5);
    assert!(!s.finished);
    assert_eq!(s.budget_left(), 2);
    assert_eq!(s.commit(&[10, 11, 12], &[]).unwrap(), 2);
    assert!(s.finished);
    assert_eq!(s.reason, Reason::Length);
    let mut long = Stream::init(Spec {
        think_end: 91,
        answer_max: 2,
        ..Spec::new("long", &[1], 4)
    });
    assert_eq!(long.commit(&[5, 6, 7, 8, 9], &[]).unwrap(), 4);
    assert_eq!(long.reason, Reason::Length);
}

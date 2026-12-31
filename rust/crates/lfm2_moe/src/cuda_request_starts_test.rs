//! Mirrors the four host walks of `zig/src/families/lfm2_moe/cuda_request_starts_test.zig`
//! (91 lines; tests at `:36`, `:46`, `:56`, `:68`) over the host planning module.

use tensorfold_lanes::Spec;

use crate::cuda_request_starts::{MAX_TAPS, cut, cut_points, tap_rows_at, unkept_starts, walk};

/// Upstream: `cuda_request_starts_test.zig:36  test "LFM helper: plans a keep at every named start, grid-aligned or not"`.
#[test]
fn plans_a_keep_at_every_named_start_grid_aligned_or_not() {
    let len = 9000;
    let starts = [700u32, 1024, 2100, 4096, 5700, 8192];
    let w = walk(0, len, &[], &starts);
    for &s in &starts {
        assert!(w.kept.contains(&(s as usize)));
    }
    // the grid alone keeps nothing
    assert_eq!(starts.len(), w.kept.len());
    assert!(unkept_starts(&starts, &w).is_empty());
}

/// Upstream: `cuda_request_starts_test.zig:46  test "message starts past the tap limit end their chunk so each still keeps a state"`.
#[test]
fn message_starts_past_the_tap_limit_end_their_chunk_so_each_still_keeps_a_state() {
    let len = 3000;
    let starts = [100u32, 200, 300, 400, 500, 600];
    let w = walk(0, len, &[], &starts);
    for &s in &starts {
        assert!(w.kept.contains(&(s as usize)));
    }
    assert_eq!(starts.len(), w.kept.len());
    assert!(unkept_starts(&starts, &w).is_empty());
    // 100..400 are tapped, 500 ends the first chunk (the fifth start); 600 is
    // then tapped and the remaining grid reaches 1024, 2048 then 3000.
    assert_eq!(w.ends, vec![500, 1024, 2048, 3000]);
}

/// Upstream: `cuda_request_starts_test.zig:56  test "only a hook asks forward for tap snapshots; the cut plan is unchanged either way"`.
#[test]
fn only_a_hook_asks_forward_for_tap_snapshots_the_cut_plan_is_unchanged_either_way() {
    let len = 2500;
    let few = [100u32, 200, 300, 400, 500];
    let c = cut(0, len, &[], &few);
    let mut rows = [0usize; MAX_TAPS];
    let hooked = tap_rows_at(0, &c, true, &mut rows);
    assert_eq!(hooked, &[99, 199, 299, 399]); // tap row = t - at - 1
    let cache_off = tap_rows_at(0, &c, false, &mut rows);
    assert_eq!(cache_off.len(), 0); // no hook, no capture work
    assert_eq!(c.end, 500); // the fifth start still ends the chunk
}

/// Upstream: `cuda_request_starts_test.zig:68  test "lfm: cold and reused passes both bound chunks by the shared cut points"`.
#[test]
fn lfm_cold_and_reused_passes_both_bound_chunks_by_the_shared_cut_points() {
    let prompt: Vec<u32> = (0..2000u32).collect();
    let local_starts = [
        1u32, 2, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129,
    ];
    let s = tensorfold_lanes::Stream::init(Spec {
        id: "cold-and-reused",
        prompt: &prompt,
        max_new: 1,
        drafts: false,
        chunks: &local_starts,
        ..Spec::default()
    });
    let points = cut_points(&s);
    assert_eq!(points, &local_starts);
    let cold = walk(0, prompt.len(), &[], points);
    for &at in &local_starts {
        assert!(cold.kept.contains(&(at as usize)));
    }
    // A state kept at 128 resumes there; later starts remain taps or chunk ends.
    let reused = walk(128, prompt.len(), &[], points);
    for &at in &local_starts {
        if at > 128 {
            assert!(reused.kept.contains(&(at as usize)));
        }
    }
}

/// Port-added: the validation helper reports a named start that the plan does
/// not keep (a mark past the tap limit before a later grid end drops nothing,
/// but a start past `len` is never planned).
#[test]
fn port_added_unkept_starts_reports_starts_outside_the_pass() {
    let starts = [100u32, 200, 300, 400, 500];
    let w = walk(0, 450, &[], &starts);
    assert_eq!(unkept_starts(&starts, &w), vec![500]);
    assert_eq!(w.kept, vec![100, 200, 300, 400]);
    assert_eq!(w.ends, vec![450]);
}

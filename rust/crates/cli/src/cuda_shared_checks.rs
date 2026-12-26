//! Host-testable slice of `zig/src/cli/cuda_shared_checks.zig` (84 lines):
//! the stream gates, the shared-window row planner, the wrong-draft rule and
//! the report lines. The live `widths` loop drives a Nemotron CUDA engine
//! (prefill/step/verifyShared/sharedTokens/commit), which stays with the CUDA
//! host; those pure decisions are ported here.

use std::fmt::Write as _;

/// A verify window's rows at most (`nemotron.state.max_rows`).
///
/// Upstream: `cuda_shared_checks.zig:9` (`max_rows`).
pub const MAX_ROWS: usize = 128;

/// Streams a narrow shared round holds.
///
/// Upstream: `cuda_shared_checks.zig:8` and `cuda_wide.zig:5 narrow_streams`.
pub const NARROW_STREAMS: usize = 8;

/// Streams a wide shared round holds (`TF_NEMOTRON_WIDE_ROUNDS`).
///
/// Upstream: `cuda_shared_checks.zig:13` reachable `wide.streams`, `cuda_wide.zig:6 wide_streams`.
pub const WIDE_STREAMS: usize = 16;

/// A shared round's stream ceiling: 8 by default, 16 with the switch.
///
/// Upstream: `cuda_wide.zig:53 streams`.
#[must_use]
pub fn max_streams(wide_rounds: bool) -> usize {
    if wide_rounds {
        WIDE_STREAMS
    } else {
        NARROW_STREAMS
    }
}

/// `streams` is allowed for the engine: 2 through the round's stream ceiling.
///
/// Upstream: `cuda_shared_checks.zig:13 widths` (`streams < 2 or streams > ...`).
#[must_use]
pub fn valid_streams(streams: usize, wide_rounds: bool) -> bool {
    (2..=max_streams(wide_rounds)).contains(&streams)
}

/// The shared check's rows for stream `k`: uneven splits, within the round's
/// room and the stream's own window.
///
/// Upstream: `cuda_shared_checks.zig:49 widths` calling `cuda_wide.zig:42 checkRows`.
#[must_use]
pub fn check_rows(round: usize, k: usize, room: usize, waiting: usize, window: usize, left: usize) -> usize {
    let cap = room.saturating_sub(waiting).min(window);
    if cap == 0 {
        return 0;
    }
    (1 + (round * 7 + k * 5 + round / 3) % cap).min(left)
}

/// A wrong draft is planted on every third (round, stream) with more than two rows.
///
/// Upstream: `cuda_shared_checks.zig:52 widths`.
#[must_use]
pub fn should_wrong_draft(round: usize, k: usize, rows: usize) -> bool {
    (round + k) % 3 == 2 && rows > 2
}

/// One stream's part in a shared round.
///
/// Upstream: `cuda_shared_checks.zig:41-59 widths`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundPart {
    pub stream: usize,
    pub rows: usize,
    pub keep: usize,
    pub corrupt: bool,
}

/// Plans one shared round's streams from the room, window and each stream's
/// remaining tokens (`at[k] + 1 < refs[k].items.len()`).
///
/// Upstream: `cuda_shared_checks.zig:40-60 widths`.
#[must_use]
pub fn plan_round(
    round: usize,
    streams: usize,
    mut room: usize,
    window: usize,
    remaining: &[usize],
) -> Vec<RoundPart> {
    let active = streams.min(remaining.len());
    let mut waiting = remaining[..active].iter().filter(|left| **left > 0).count();
    let mut parts = Vec::with_capacity(active);
    for (k, left) in remaining.iter().enumerate().take(active) {
        if *left == 0 {
            continue;
        }
        waiting -= 1;
        let rows = check_rows(round, k, room, waiting, window, *left);
        if rows == 0 {
            continue;
        }
        let corrupt = should_wrong_draft(round, k, rows);
        let keep = if corrupt { rows / 2 } else { rows };
        parts.push(RoundPart {
            stream: k,
            rows,
            keep,
            corrupt,
        });
        room -= rows;
    }
    parts
}

/// Applies the wrong-draft bump to `ids[keep]`: the rows from it on read a
/// token serial never fed. Returns the kept row count.
///
/// Upstream: `cuda_shared_checks.zig:52-54 widths`.
#[must_use]
pub fn apply_wrong_draft(ids: &mut [u32], rows: usize, vocab: u32) -> usize {
    let keep = rows / 2;
    if ids.len() > keep && vocab > 0 {
        ids[keep] = (ids[keep] + 1) % vocab;
    }
    keep
}

/// A single width's report line, printed when that width was seen.
///
/// Upstream: `cuda_shared_checks.zig:80 widths`.
#[must_use]
pub fn row_line(width: usize, seen: usize, bad: usize) -> String {
    format!("rows {width} a stream: {seen} kept rows, {bad} differ\n")
}

/// The shared widths summary and per-width report.
///
/// Upstream: `cuda_shared_checks.zig:75-82 widths`.
#[must_use]
pub fn report(seen: &[usize], bad: &[usize], streams: usize, count: usize, windows: usize) -> String {
    let mut out = String::new();
    let mut total_bad = 0usize;
    let mut total = 0usize;
    for width in 1..seen.len().min(bad.len()) {
        total_bad += bad[width];
        total += seen[width];
        if seen[width] > 0 {
            let _ = out.write_str(&row_line(width, seen[width], bad[width]));
        }
    }
    let status = if total_bad == 0 { "PASS" } else { "FAIL" };
    let _ = writeln!(
        out,
        "{status} shared widths, {streams} streams: {} of {total} kept rows equal serial ({count} tokens a stream, {windows} shared windows)",
        total.saturating_sub(total_bad)
    );
    out
}

/// The check's exit code: 0 when no kept row differed.
///
/// Upstream: `cuda_shared_checks.zig:83 widths`.
#[must_use]
pub fn exit_code(total_bad: usize) -> u8 {
    if total_bad == 0 { 0 } else { 1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the stream ceiling follows `wide_rounds`, and valid streams
    /// are 2 through the ceiling (upstream `cuda_shared_checks.zig:13`).
    #[test]
    fn valid_streams_are_two_through_the_ceiling() {
        assert_eq!(max_streams(false), 8);
        assert_eq!(max_streams(true), 16);
        assert!(!valid_streams(0, false));
        assert!(!valid_streams(1, false));
        assert!(valid_streams(2, false));
        assert!(valid_streams(8, false));
        assert!(!valid_streams(9, false));
        assert!(valid_streams(16, true));
        assert!(!valid_streams(17, true));
    }

    /// Port-added: `check_rows` uses upstream's uneven split formula and
    /// clamps to `left` (upstream `cuda_wide.zig:42`, called at
    /// `cuda_shared_checks.zig:49`).
    #[test]
    fn check_rows_matches_the_uneven_split_formula() {
        // round 0, k 0: 1 + (0+0+0) % min(room-waiting, window) = 1
        assert_eq!(check_rows(0, 0, 16, 0, 16, 100), 1);
        // round 1, k 1: cap = min(16 - 2, 16) = 14; 1 + (7 + 5 + 0) % 14 = 13
        assert_eq!(check_rows(1, 1, 16, 2, 16, 100), 13);
        // clamped by `left`
        assert_eq!(check_rows(0, 0, 16, 0, 16, 3), 1);
        assert_eq!(check_rows(5, 2, 16, 1, 16, 2), 2);
        // cap is min(room - waiting, window): window 2 caps the modulo
        assert_eq!(check_rows(2, 1, 16, 0, 2, 100), 2);
        // zero room refuses to divide by zero
        assert_eq!(check_rows(0, 0, 1, 1, 16, 100), 0);
    }

    /// Port-added: a round's parts reserve room in stream order and plant a
    /// wrong draft every third (round, stream) with more than two rows
    /// (upstream `cuda_shared_checks.zig:44-60`).
    #[test]
    fn plan_round_splits_room_and_marks_wrong_drafts() {
        let parts = plan_round(0, 3, 16, 16, &[10, 10, 0]);
        assert_eq!(
            parts,
            vec![
                RoundPart {
                    stream: 0,
                    rows: 1,
                    keep: 1,
                    corrupt: false
                },
                RoundPart {
                    stream: 1,
                    rows: 6,
                    keep: 6,
                    corrupt: false
                },
            ]
        );
        // round 2, k 0: (2+0)%3 == 2 -> wrong draft keeps half
        let parts = plan_round(2, 2, 32, 32, &[16, 16]);
        assert!(parts[0].corrupt);
        assert_eq!(parts[0].keep, parts[0].rows / 2);
        assert!(!parts[1].corrupt);
        assert!(should_wrong_draft(2, 0, 3));
        assert!(!should_wrong_draft(2, 0, 2));
        assert!(!should_wrong_draft(0, 0, 4));
        let mut ids = [10u32; 8];
        let keep = apply_wrong_draft(&mut ids, 4, 100);
        assert_eq!(keep, 2);
        assert_eq!(ids[2], 11);
        let mut wrap = [99u32; 4];
        assert_eq!(apply_wrong_draft(&mut wrap, 4, 100), 2);
        assert_eq!(wrap[2], 0);
    }

    /// Port-added: per-width and summary lines match upstream's exact
    /// formatting and exit code (upstream `cuda_shared_checks.zig:75-83`).
    #[test]
    fn report_lines_match_upstream() {
        assert_eq!(row_line(4, 12, 1), "rows 4 a stream: 12 kept rows, 1 differ\n");
        let mut seen = [0usize; MAX_ROWS + 1];
        let mut bad = [0usize; MAX_ROWS + 1];
        seen[4] = 12;
        bad[4] = 1;
        seen[9] = 5;
        let text = report(&seen, &bad, 4, 20, 3);
        assert_eq!(
            text,
            "rows 4 a stream: 12 kept rows, 1 differ\nrows 9 a stream: 5 kept rows, 0 differ\nFAIL shared widths, 4 streams: 16 of 17 kept rows equal serial (20 tokens a stream, 3 shared windows)\n"
        );
        let empty = [0usize; MAX_ROWS + 1];
        assert_eq!(
            report(&empty, &empty, 2, 8, 0),
            "PASS shared widths, 2 streams: 0 of 0 kept rows equal serial (8 tokens a stream, 0 shared windows)\n"
        );
        assert_eq!(exit_code(0), 0);
        assert_eq!(exit_code(1), 1);
    }
}

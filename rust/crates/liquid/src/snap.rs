//! Liquid's kept states in pages: the page run planner over consecutive page ids.
//!
//! Port of the host-testable portion of `zig/src/families/liquid/cuda_snap.zig`
//! (`page`, `pageRuns`). Device allocation, the copy driver's stream side and
//! `States` over a Live `Model` need CUDA and a family model; they are not part of
//! this slice.

/// A snapshot page: the unit the budget is cut into.
pub const PAGE: usize = 2 << 20;

/// Region bytes `[off, off + len)` over a state's pages: calls `f(held_offset,
/// done, n)` once a run of consecutive page ids, splitting where the ids jump.
///
/// Upstream: `cuda_snap.zig:97  fn pageRuns`.
pub fn page_runs(
    ids: &[u32],
    off: usize,
    len: usize,
    mut f: impl FnMut(u64, usize, usize),
) {
    let mut done: usize = 0;
    while done < len {
        let at = off + done;
        let mut q = at / PAGE;
        let mut n = (len - done).min(PAGE - at % PAGE);
        while done + n < len && ids[q + 1] == ids[q] + 1 {
            q += 1;
            n = (len - done).min(n + PAGE);
        }
        f(u64::from(ids[at / PAGE]) * PAGE as u64 + (at % PAGE) as u64, done, n);
        done += n;
    }
}

/// Bytes a state at `at` holds in whole snapshot pages: `fixed_bytes` plus `at`
/// rows of `page_bytes / rows_page` each.
///
/// Upstream: `cuda_snap.zig:125  States.bytes`.
#[must_use]
pub fn state_bytes(fixed_bytes: u64, at: usize, page_bytes: usize, rows_page: usize) -> u64 {
    let n = fixed_bytes + at as u64 * (page_bytes / rows_page) as u64;
    n.div_ceil(PAGE as u64) * PAGE as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_snap.zig:205  test "a region over snapshot pages: one copy a run of consecutive ids, split where the ids jump"`.
    #[test]
    fn a_region_over_snapshot_pages_one_copy_a_run_of_consecutive_ids_split_where_the_ids_jump() {
        let ids = [4u32, 5, 9, 10, 11, 2];
        let mut out: Vec<[usize; 3]> = Vec::new();
        // bytes [page / 2, 5 page + 10): pages 4-5 (from mid-page), 9-11, then 2
        page_runs(&ids, PAGE / 2, 4 * PAGE + PAGE / 2 + 10, |held, done, n| {
            out.push([held as usize, done, n]);
        });
        assert_eq!(out.len(), 3);
        assert_eq!(out[0], [4 * PAGE + PAGE / 2, 0, PAGE + PAGE / 2]);
        assert_eq!(out[1], [9 * PAGE, PAGE + PAGE / 2, 3 * PAGE]);
        assert_eq!(out[2], [2 * PAGE, 4 * PAGE + PAGE / 2, 10]);
        out.clear();
        page_runs(&ids, 3 * PAGE + 7, 100, |held, done, n| {
            out.push([held as usize, done, n]);
        });
        assert_eq!(out[0], [10 * PAGE + 7, 0, 100]);
    }

    /// Port-added: state bytes round up to whole snapshot pages.
    #[test]
    fn port_added_state_bytes_whole_snapshot_pages() {
        assert_eq!(state_bytes(0, 0, 2 << 20, 512), 0);
        assert_eq!(state_bytes(1, 0, 2 << 20, 512), PAGE as u64);
        assert_eq!(state_bytes(0, 512, 2 << 20, 512), PAGE as u64);
        assert_eq!(state_bytes(0, 513, 2 << 20, 512), 2 * PAGE as u64);
    }
}

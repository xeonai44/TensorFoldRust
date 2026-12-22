//! A query's reuse identity (C6, #2444): the key's length, the request's chunk
//! schedule, and where a pass may cut.
//!
//! Port of `zig/src/core/prompt_radix_query.zig` (65 lines).

use crate::prompt_cache::Rules;
use crate::prompt_cuts;

/// What the schedule rules read of a query: its key's words, the prompt's
/// length, and the request's own chunk starts.
///
/// Upstream: `prompt_radix_query.zig:7  pub fn Schedule(comptime Query: type)`
/// (the fields its functions read).
pub trait Query {
    fn key(&self) -> &[u32];
    fn prompt_len(&self) -> u32;
    fn starts(&self) -> &[u32];
}

/// Whether the key names the prompt's rows one word each: otherwise nothing is
/// reused or kept.
///
/// Upstream: `prompt_radix_query.zig:10  pub fn keyed`.
pub fn keyed<Q: Query>(q: &Q) -> bool {
    q.key().len() == q.prompt_len() as usize
}

/// The chunk start at or before `w`: a planned store's request starts if
/// given, else its grid; unplanned, `w`.
///
/// Upstream: `prompt_radix_query.zig:15  pub fn startAt`.
pub fn start_at<Q: Query>(r: Rules, q: &Q, w: u32) -> u32 {
    if !r.planned {
        return w;
    }
    if !q.starts().is_empty() {
        return prompt_cuts::floor_start(q.starts(), w);
    }
    w - w % r.grid
}

/// Whether a pass may cut and resume at `at`: a page edge on the request's
/// chunk schedule.
///
/// Upstream: `prompt_radix_query.zig:22  pub fn usable`.
pub fn usable<Q: Query>(r: Rules, q: &Q, at: u32) -> bool {
    at > 0 && at % r.page == 0 && start_at(r, q, at) == at
}

/// The mark a wanted position `w` gives: its chunk start on a page edge, or
/// none when that is no start.
///
/// Upstream: `prompt_radix_query.zig:27  pub fn markAt`.
pub fn mark_at<Q: Query>(r: Rules, q: &Q, w: u32) -> Option<u32> {
    let start = start_at(r, q, w);
    let m = start - start % r.page;
    if m > 0 && usable(r, q, m) { Some(m) } else { None }
}

/// The predicate the tree's walks take: whether a position is a resume point
/// for `q`.
///
/// Upstream: `prompt_radix_query.zig:34  pub const Resumable`.
pub struct Resumable<Q: Query> {
    pub r: Rules,
    pub q: Q,
}

impl<Q: Query> Resumable<Q> {
    pub fn ok(&self, at: u32) -> bool {
        usable(self.r, &self.q, at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's test query (`prompt_radix_query.zig:45`).
    struct Q<'a> {
        key: &'a [u32],
        prompt_len: u32,
        starts: &'a [u32],
    }

    impl Query for Q<'_> {
        fn key(&self) -> &[u32] {
            self.key
        }
        fn prompt_len(&self) -> u32 {
            self.prompt_len
        }
        fn starts(&self) -> &[u32] {
            self.starts
        }
    }

    /// Mirrors `prompt_radix_query.zig:48`: a planned store cuts on its grid, or
    /// on a request's own starts in place of it; an unplanned one anywhere.
    #[test]
    fn a_planned_store_cuts_on_its_grid_or_on_a_requests_own_starts() {
        let grid = Rules { page: 4, planned: true, grid: 8, ..Rules::default() };
        let none = Q { key: &[], prompt_len: 0, starts: &[] };
        assert_eq!(mark_at(grid, &none, 21), Some(16));
        assert!(usable(grid, &none, 16) && !usable(grid, &none, 12));
        let own = Q { key: &[], prompt_len: 0, starts: &[12, 6, 20] };
        // a page-aligned start off the grid
        assert_eq!(mark_at(grid, &own, 15), Some(12));
        // a grid point inside its chunk is not
        assert!(usable(grid, &own, 12) && !usable(grid, &own, 16));
        // the start at 6 floors to 4, inside its chunk
        assert_eq!(mark_at(grid, &own, 7), None);
        let pages = Rules { page: 4, ..Rules::default() };
        // unplanned: starts do not bind
        assert_eq!(mark_at(pages, &own, 23), Some(20));
        assert_eq!(mark_at(pages, &none, 3), None);
    }

    /// Mirrors `prompt_radix_query.zig:62`: a key of another length than the
    /// prompt is not keyed.
    #[test]
    fn a_key_of_another_length_than_the_prompt_is_not_keyed() {
        assert!(keyed(&Q { key: &[1, 2], prompt_len: 2, starts: &[] }));
        assert!(!keyed(&Q { key: &[1, 2, 3], prompt_len: 2, starts: &[] }));
    }
}

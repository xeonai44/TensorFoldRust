//! The lane backend's host side of a round: verify rows, kept paths, draft
//! entries and held drafts.
//!
//! Port of the pure host half of `zig/src/families/muse_spark/rounds.zig`
//! (`Lane`, `Map`, `verifyRows`, `allGreedy`, `verifiedDrafts`, `checkPaths`,
//! `fed`, `Entry`, `draftEntry`, `hold`). Owned stream/window/draft shapes mirror
//! the `lanes.backend` fields these rules read, so no lane stream pointers or
//! unsafe code are needed. The `CudaEngine` graph cache lives in the live backend.

use std::collections::HashMap;

/// A stream's cache slot, the drafts the backend holds for it, and how far its
/// prompt pass stands.
///
/// Upstream: `rounds.zig:9  pub const Lane`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lane {
    pub slot: u32,
    pub held: [u32; 16],
    pub nheld: u32,
    pub filled: u32,
}

/// The minimal stream facts the round rules read (`sampling.temperature`).
#[derive(Clone, Debug, PartialEq)]
pub struct Stream {
    pub temperature: Option<f64>,
}

impl Stream {
    #[must_use]
    pub fn greedy() -> Stream {
        Stream { temperature: None }
    }

    #[must_use]
    pub fn sampling(temperature: f64) -> Stream {
        Stream {
            temperature: Some(temperature),
        }
    }
}

pub type Map = HashMap<*const Stream, Lane>;

/// A token to feed: one the backend holds (handle into the drawn ring), or a
/// host value.
///
/// Upstream: `lanes.backend.zig:25  pub enum Feed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    Handle(u64),
    Value(u32),
}

/// One stream's verify window.
///
/// Upstream: `lanes.backend.zig:36  pub struct Window`.
#[derive(Clone, Copy, Debug)]
pub struct Window<'a> {
    pub stream: *const Stream,
    pub pending: u32,
    pub held: u32,
    pub tokens: &'a [u32],
    pub parents: Option<&'a [i32]>,
    pub positions: &'a [u64],
}

impl Window<'_> {
    #[must_use]
    pub fn rows(&self) -> usize {
        1 + self.held as usize + self.tokens.len()
    }
}

/// A token fed by value, or by its handle into the ring of drawn tokens.
///
/// Upstream: `rounds.zig:57  pub fn fed`.
#[must_use]
pub fn fed(drawn: &[u32], feed: Feed) -> u32 {
    match feed {
        Feed::Handle(h) => drawn[(h as usize) % drawn.len()],
        Feed::Value(v) => v,
    }
}

/// Every window's rows in order: its pending token, then its held drafts or
/// host tokens, each at its position - 1.
///
/// Upstream: `rounds.zig:14  pub fn verifyRows`.
///
/// # Errors
/// TreesNotBuilt, UnknownStream, WindowTooWide or NoHeldDrafts.
pub fn verify_rows(
    map: &mut Map,
    windows: &[Window<'_>],
    rows: &mut [[u32; 3]],
) -> Result<usize, RoundError> {
    let mut n: usize = 0;
    for w in windows {
        if w.parents.is_some() {
            return Err(RoundError::TreesNotBuilt);
        }
        let lane = map
            .get_mut(&w.stream)
            .ok_or(RoundError::UnknownStream)?;
        if n + w.rows() > rows.len() {
            return Err(RoundError::WindowTooWide);
        }
        if w.held > lane.nheld {
            return Err(RoundError::NoHeldDrafts);
        }
        lane.filled = 0; // decoding: no prompt mark stands
        for r in 0..w.rows() {
            let tok = if r == 0 {
                w.pending
            } else if w.held > 0 {
                lane.held[r - 1]
            } else {
                w.tokens[r - 1]
            };
            rows[n] = [lane.slot, (w.positions[r] - 1) as u32, tok];
            n += 1;
        }
    }
    Ok(n)
}

/// Whether every window's stream decodes greedily (the forward then returns
/// ids, not logits).
///
/// Upstream: `rounds.zig:33  pub fn allGreedy` (over the windows' streams).
#[must_use]
pub fn all_greedy(streams: &[&Stream]) -> bool {
    streams
        .iter()
        .all(|s| s.temperature.unwrap_or(0.0) <= 0.0)
}

/// The drafts a window's forward verified: the ones the backend held, else the
/// host's.
///
/// Upstream: `rounds.zig:39  pub fn verifiedDrafts`.
pub fn verified_drafts(lane: &Lane, w: &Window<'_>, out: &mut [u32]) {
    if w.held > 0 {
        out[..w.held as usize].copy_from_slice(&lane.held[..w.held as usize]);
    } else {
        out[..w.tokens.len()].copy_from_slice(w.tokens);
    }
}

/// Kept paths are chains from row 0: the backend builds no trees.
///
/// Upstream: `rounds.zig:45  pub fn checkPaths`.
///
/// # Errors
/// EmptyPath or TreesNotBuilt.
pub fn check_paths(paths: &[&[u32]]) -> Result<(), RoundError> {
    for path in paths {
        if path.is_empty() {
            return Err(RoundError::EmptyPath);
        }
        for (i, &r) in path.iter().enumerate() {
            if r as usize != i {
                return Err(RoundError::TreesNotBuilt);
            }
        }
    }
    Ok(())
}

/// One stream's place in a draft pass.
///
/// Upstream: `rounds.zig:63  pub const Entry`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub token: i64,
    pub pos0: u32,
    pub slot: u32,
    pub depth: u32,
    pub stream: *const Stream,
}

/// A request's entry (None: it wants none), its held drafts cleared either way;
/// `block`: the drafter's, None for none.
///
/// Upstream: `rounds.zig:66  pub fn draftEntry`.
///
/// # Errors
/// UnknownStream, NoDraftHead or NoFirstToken.
#[allow(clippy::too_many_arguments)]
pub fn draft_entry(
    map: &mut Map,
    stream: *const Stream,
    follow: &[u32],
    first: Option<Feed>,
    position: u64,
    depth: u32,
    block: Option<usize>,
    drawn: &[u32],
) -> Result<Option<Entry>, RoundError> {
    let lane = map
        .get_mut(&stream)
        .ok_or(RoundError::UnknownStream)?;
    lane.nheld = 0;
    if depth == 0 {
        return Ok(None);
    }
    let Some(b) = block else {
        return Err(RoundError::NoDraftHead);
    };
    let token = if let Some(&t) = follow.last() {
        i64::from(t)
    } else {
        i64::from(fed(drawn, first.ok_or(RoundError::NoFirstToken)?))
    };
    Ok(Some(Entry {
        token,
        pos0: (position - 1) as u32,
        slot: lane.slot,
        depth: depth.min(b.saturating_sub(1) as u32),
        stream,
    }))
}

/// A draft pass's output (`per` tokens a stream, in pass order) into each
/// stream's held drafts, `depth` of them.
///
/// Upstream: `rounds.zig:88  pub fn hold`.
pub fn hold(map: &mut Map, entries: &[Entry], out: &[i32], per: usize) {
    for (i, e) in entries.iter().enumerate() {
        if let Some(lane) = map.get_mut(&e.stream) {
            for j in 0..e.depth as usize {
                lane.held[j] = out[i * per + j] as u32;
            }
            lane.nheld = e.depth;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundError {
    TreesNotBuilt,
    UnknownStream,
    WindowTooWide,
    NoHeldDrafts,
    EmptyPath,
    NoDraftHead,
    NoFirstToken,
}

impl std::fmt::Display for RoundError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RoundError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `rounds.zig:83  test "verify rows: pending then held or host drafts, a row a position, each stream on its slot"`.
    #[test]
    fn verify_rows_pending_then_held_or_host_drafts_a_row_a_position_each_stream_on_its_slot() {
        let a = Stream::greedy();
        let b = Stream::greedy();
        let pa = &a as *const Stream;
        let pb = &b as *const Stream;
        let mut map = Map::new();
        let mut la = Lane {
            slot: 3,
            nheld: 2,
            filled: 40,
            ..Lane::default()
        };
        la.held[0..2].copy_from_slice(&[71, 72]);
        map.insert(pa, la);
        map.insert(
            pb,
            Lane {
                slot: 1,
                ..Lane::default()
            },
        );
        let windows = [
            Window {
                stream: pa,
                pending: 70,
                held: 2,
                tokens: &[],
                parents: None,
                positions: &[41, 42, 43],
            },
            Window {
                stream: pb,
                pending: 90,
                held: 0,
                tokens: &[91],
                parents: None,
                positions: &[8, 9],
            },
        ];
        let mut rows = [[0u32; 3]; 128];
        let n = verify_rows(&mut map, &windows, &mut rows).unwrap();
        assert_eq!(n, 5);
        let want = [
            [3, 40, 70],
            [3, 41, 71],
            [3, 42, 72],
            [1, 7, 90],
            [1, 8, 91],
        ];
        assert_eq!(&rows[..n], &want);
        assert_eq!(map.get(&pa).unwrap().filled, 0);
        let mut drafts = [0u32; 2];
        verified_drafts(map.get(&pa).unwrap(), &windows[0], &mut drafts);
        assert_eq!(drafts, [71, 72]);
        verified_drafts(map.get(&pb).unwrap(), &windows[1], &mut drafts[..1]);
        assert_eq!(drafts[0], 91);
    }

    /// Upstream: `rounds.zig:112  test "verify refuses trees, unknown streams, windows past the rows and drafts it does not hold"`.
    #[test]
    fn verify_refuses_trees_unknown_streams_windows_past_the_rows_and_drafts_it_does_not_hold() {
        let a = Stream::greedy();
        let other = Stream::greedy();
        let pa = &a as *const Stream;
        let po = &other as *const Stream;
        let mut map = Map::new();
        map.insert(
            pa,
            Lane {
                slot: 0,
                nheld: 1,
                ..Lane::default()
            },
        );
        let mut rows = [[0u32; 3]; 4];
        let pos = [1u64, 2, 3, 4, 5];
        let tree = [Window {
            stream: pa,
            pending: 1,
            held: 0,
            tokens: &[2],
            parents: Some(&[-1, 0]),
            positions: &pos[..2],
        }];
        assert_eq!(
            verify_rows(&mut map, &tree, &mut rows),
            Err(RoundError::TreesNotBuilt)
        );
        let unknown = [Window {
            stream: po,
            pending: 1,
            held: 0,
            tokens: &[],
            parents: None,
            positions: &pos[..1],
        }];
        assert_eq!(
            verify_rows(&mut map, &unknown, &mut rows),
            Err(RoundError::UnknownStream)
        );
        let wide = [Window {
            stream: pa,
            pending: 1,
            held: 0,
            tokens: &[2, 3, 4, 5],
            parents: None,
            positions: &pos,
        }];
        assert_eq!(
            verify_rows(&mut map, &wide, &mut rows),
            Err(RoundError::WindowTooWide)
        );
        let unheld = [Window {
            stream: pa,
            pending: 1,
            held: 2,
            tokens: &[],
            parents: None,
            positions: &pos[..3],
        }];
        assert_eq!(
            verify_rows(&mut map, &unheld, &mut rows),
            Err(RoundError::NoHeldDrafts)
        );
    }

    /// Upstream: `rounds.zig:131  test "greedy rounds only when no window's stream samples above temperature 0"`.
    #[test]
    fn greedy_rounds_only_when_no_windows_stream_samples_above_temperature_0() {
        let g = Stream::greedy();
        let cold = Stream::sampling(0.0);
        let hot = Stream::sampling(0.7);
        assert!(all_greedy(&[&g, &cold]));
        assert!(!all_greedy(&[&g, &hot]));
    }

    /// Upstream: `rounds.zig:144  test "keep takes chains from row 0 only"`.
    #[test]
    fn keep_takes_chains_from_row_0_only() {
        check_paths(&[&[0], &[0, 1, 2]]).unwrap();
        assert_eq!(check_paths(&[&[]]), Err(RoundError::EmptyPath));
        assert_eq!(check_paths(&[&[0, 2]]), Err(RoundError::TreesNotBuilt));
        assert_eq!(check_paths(&[&[1]]), Err(RoundError::TreesNotBuilt));
    }

    /// Upstream: `rounds.zig:151  test "draft entries: the last follow token or the fed first, at position - 1, depth capped by the block"`.
    #[test]
    fn draft_entries_the_last_follow_token_or_the_fed_first_at_position_minus_1_depth_capped_by_the_block()
    {
        let a = Stream::greedy();
        let b = Stream::greedy();
        let pa = &a as *const Stream;
        let pb = &b as *const Stream;
        let mut map = Map::new();
        map.insert(
            pa,
            Lane {
                slot: 2,
                nheld: 5,
                ..Lane::default()
            },
        );
        map.insert(
            pb,
            Lane {
                slot: 6,
                nheld: 3,
                ..Lane::default()
            },
        );
        let drawn = [10u32, 11, 12, 13];
        let ea = draft_entry(&mut map, pa, &[5, 6, 7], None, 101, 12, Some(8), &drawn)
            .unwrap()
            .unwrap();
        assert_eq!(ea.token, 7);
        assert_eq!(ea.pos0, 100);
        assert_eq!(ea.slot, 2);
        assert_eq!(ea.depth, 7);
        assert_eq!(map.get(&pa).unwrap().nheld, 0);
        let eb = draft_entry(
            &mut map,
            pb,
            &[],
            Some(Feed::Handle(6)),
            9,
            3,
            Some(8),
            &drawn,
        )
        .unwrap()
        .unwrap();
        assert_eq!(eb.token, 12); // handle 6 in a ring of 4
        assert_eq!(eb.depth, 3);
        assert_eq!(
            draft_entry(&mut map, pa, &[1], None, 2, 0, None, &drawn),
            Ok(None)
        );
        assert_eq!(
            draft_entry(&mut map, pa, &[1], None, 2, 1, None, &drawn),
            Err(RoundError::NoDraftHead)
        );
        assert_eq!(
            draft_entry(&mut map, pa, &[], None, 2, 1, Some(8), &drawn),
            Err(RoundError::NoFirstToken)
        );
        let c = Stream::greedy();
        let pc = &c as *const Stream;
        assert_eq!(
            draft_entry(&mut map, pc, &[1], None, 2, 1, Some(8), &drawn),
            Err(RoundError::UnknownStream)
        );
        let out = [31, 32, 33, 34, 35, 36, 37, 41, 42, 43, 44, 45, 46, 47];
        hold(&mut map, &[ea, eb], &out, 7);
        assert_eq!(map.get(&pa).unwrap().held[..7], [31, 32, 33, 34, 35, 36, 37]);
        assert_eq!(map.get(&pb).unwrap().held[..3], [41, 42, 43]);
    }
}

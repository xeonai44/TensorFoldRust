//! Kolibri 1.1's indexed layers past the capacity: the row split planner.
//!
//! Port of the pure `Split`/`Range`/`mode` and `wanted`/`scores` helpers of
//! `zig/src/families/kolibri1/indexed.zig`. Device kernels, scoring lists and
//! the `Indexed` buffer plan need CUDA and are not part of this slice.

use tensorfold_core::sparse_topology::Entry;

use crate::config::Config;
use crate::sparse;

/// Query rows a scoring or attention launch takes: a prompt chunk goes through
/// in tiles of these.
pub const TILE_ROWS: usize = 512;

/// Rows a decode round takes at most (`fwd.round_rows`).
pub const ROUND_ROWS: usize = 64;

/// Whether a model of `context` positions needs selection: past the capacity
/// some row attends fewer than all keys.
///
/// Upstream: `indexed.zig:14  pub fn wanted`.
#[must_use]
pub fn wanted(c: &Config, context: usize) -> bool {
    c.v11 && context > sparse::capacity(c)
}

/// Whether layer i scores and picks: an indexer, or a reindexer rescoring its
/// indexer's pool (pool reuse).
///
/// Upstream: `indexed.zig:56  pub fn scores`.
#[must_use]
pub fn scores(e: &Entry, i: usize) -> bool {
    e.select_owner
        .is_some_and(|owner| owner as usize == i || e.pool_owner.is_some())
}

/// Batch rows `[from, to)` whose positions see more keys than the capacity:
/// they attend their owner's list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub from: usize,
    pub to: usize,
}

/// One stream's rows in a round: its slot, the positions' start and row count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chain {
    pub slot: usize,
    pub p0: usize,
    pub tokens: usize,
}

/// A call's rows: `dense` when a row sees at most the capacity (slice A's
/// every-key attention); the rows past it.
///
/// Upstream: `indexed.zig:25  pub const Split`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    pub dense: bool,
    pub past: Vec<Range>,
}

/// A graph replays one split: every row under the capacity, every row past it,
/// or (mixed) no graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Dense,
    Past,
    Mixed,
}

impl Default for Split {
    fn default() -> Split {
        Split {
            dense: true,
            past: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitError {
    TooManyStreams,
}

impl std::fmt::Display for SplitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TooManyStreams")
    }
}

impl std::error::Error for SplitError {}

impl Split {
    /// Upstream: `indexed.zig:34  pub fn mode`.
    #[must_use]
    pub fn mode(&self) -> Mode {
        if self.past.is_empty() {
            return Mode::Dense;
        }
        if self.dense {
            Mode::Mixed
        } else {
            Mode::Past
        }
    }

    /// One row, as a step graph holds it: under the capacity or past it.
    ///
    /// Upstream: `indexed.zig:40  pub fn lone`.
    #[must_use]
    pub fn lone(past: bool) -> Split {
        let mut p = Split {
            dense: !past,
            past: Vec::new(),
        };
        if past {
            p.add(0, 1);
        }
        p
    }

    fn add(&mut self, from: usize, to: usize) {
        if let Some(last) = self.past.last_mut() {
            if last.to == from {
                // one range when every row is past: a graph's shape
                last.to = to;
                return;
            }
        }
        self.past.push(Range { from, to });
    }

    /// Row j of a chain sits at p0 + j and sees p0 + j + 1 keys: past the
    /// capacity from j = cap - p0 on.
    ///
    /// Upstream: `indexed.zig:50  pub fn of`.
    ///
    /// # Errors
    /// [`SplitError::TooManyStreams`] past the round's row limit.
    pub fn of(cap: usize, chains: &[Chain]) -> Result<Split, SplitError> {
        if chains.len() > ROUND_ROWS {
            return Err(SplitError::TooManyStreams);
        }
        let mut p = Split {
            dense: false,
            past: Vec::new(),
        };
        let mut at = 0usize;
        for ch in chains {
            let n = ch.tokens;
            let under = if cap > ch.p0 {
                (cap - ch.p0).min(n)
            } else {
                0
            };
            if under > 0 {
                p.dense = true;
            }
            if under < n {
                p.add(at + under, at + n);
            }
            at += n;
        }
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};

    /// Upstream: `indexed.zig:236  test "kolibri1_1 split: rows under 2,184 keys attend every key, rows past it their lists, by position"`.
    #[test]
    fn kolibri1_1_split_rows_under_2184_keys_attend_every_key_rows_past_it_their_lists_by_position() {
        let cap = 2184;
        let straddle = Split::of(
            cap,
            &[Chain {
                slot: 0,
                p0: 2000,
                tokens: 300,
            }],
        )
        .unwrap();
        assert!(straddle.dense && straddle.past.len() == 1 && straddle.mode() == Mode::Mixed);
        assert_eq!(
            straddle.past[0],
            Range { from: 184, to: 300 }
        ); // row 184 sits at 2,184: 2,185 keys
        let under = Split::of(
            cap,
            &[Chain {
                slot: 0,
                p0: 0,
                tokens: cap,
            }],
        )
        .unwrap(); // the last row sees 2,184
        assert_eq!(under.mode(), Mode::Dense);
        let round = Split::of(
            cap,
            &[
                Chain {
                    slot: 0,
                    p0: 0,
                    tokens: 5,
                },
                Chain {
                    slot: 1,
                    p0: 3000,
                    tokens: 2,
                },
                Chain {
                    slot: 2,
                    p0: 2183,
                    tokens: 3,
                },
            ],
        )
        .unwrap();
        assert_eq!(round.mode(), Mode::Mixed);
        assert_eq!(round.past.len(), 2);
        assert_eq!(round.past[0], Range { from: 5, to: 7 });
        assert_eq!(round.past[1], Range { from: 8, to: 10 });
        let past = Split::of(
            cap,
            &[
                Chain {
                    slot: 0,
                    p0: 3000,
                    tokens: 2,
                },
                Chain {
                    slot: 1,
                    p0: cap,
                    tokens: 3,
                },
            ],
        )
        .unwrap();
        assert_eq!(past.mode(), Mode::Past);
        assert_eq!(past.past.len(), 1);
        assert_eq!(past.past[0], Range { from: 0, to: 5 });
        assert_eq!(Split::lone(true).mode(), Mode::Past);
        assert_eq!(Split::lone(false).mode(), Mode::Dense);
        assert_eq!(
            Split::of(cap, &vec![Chain { slot: 0, p0: 0, tokens: 1 }; 65]),
            Err(SplitError::TooManyStreams)
        );
    }

    /// Port-added: `wanted` depends on 1.1 and the capacity, and `scores` follows the role table.
    #[test]
    fn port_added_wanted_and_scores_helpers() {
        let mut why = Why::default();
        let v = config::parse(crate::config_v11::PINNED, &mut why).unwrap();
        assert!(wanted(&v, 2185));
        assert!(!wanted(&v, 2184));
        let roles = crate::sparse::roles(&v).unwrap();
        assert!(scores(&roles[14], 14));
        assert!(scores(&roles[24], 24));
        assert!(!scores(&roles[5], 5));
    }
}

//! A ring relay's plan for a row-split exchange: whose blocks each rank
//! passes on at each step, and where they wait.
//!
//! Host-only port of `zig/src/cuda/relay_plan.zig` (131 lines, 2 inline
//! walks). `Relay::rows` uses the host `crate::rank_scatter::share` port.
//! The relaying network send/recv and device buffers that would execute this
//! plan remain unported CUDA/RoCE gaps.

/// One piece's relay: each owner gets every rank's block in split's slot, so
/// it sums split's bytes in split's order.
///
/// Upstream: `Relay` (`relay_plan.zig:6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Relay {
    pub world: usize,
    pub rank: usize,
    /// The piece's rows.
    pub n: usize,
}

impl Relay {
    /// Upstream: `next` (`relay_plan.zig:11`).
    #[must_use]
    pub fn next(self) -> usize {
        (self.rank + 1) % self.world
    }

    /// Upstream: `prev` (`relay_plan.zig:14`).
    #[must_use]
    pub fn prev(self) -> usize {
        (self.rank + self.world - 1) % self.world
    }

    /// Whose blocks this rank sends at step s (its own at step 1).
    ///
    /// Upstream: `sentFrom` (`relay_plan.zig:18`).
    #[must_use]
    pub fn sent_from(self, s: usize) -> usize {
        (self.rank + self.world + 1 - s) % self.world
    }

    /// Whose blocks this rank takes at step s.
    ///
    /// Upstream: `takenFrom` (`relay_plan.zig:22`).
    #[must_use]
    pub fn taken_from(self, s: usize) -> usize {
        (self.rank + self.world - s) % self.world
    }

    /// The i-th owner after this rank: step s sends owners 0 .. world - s, and
    /// keeps 0 .. world - s - 1 to send on.
    ///
    /// Upstream: `owner` (`relay_plan.zig:26`).
    #[must_use]
    pub fn owner(self, i: usize) -> usize {
        (self.rank + 1 + i) % self.world
    }

    /// Owner p's rows of the piece (split's shares).
    ///
    /// Upstream: `rows` (`relay_plan.zig:30`).
    #[must_use]
    pub fn rows(self, p: usize) -> [usize; 2] {
        crate::rank_scatter::share(self.n, self.world, p)
    }

    /// Rows into a transit where owner(i)'s block begins.
    ///
    /// Upstream: `at` (`relay_plan.zig:34`).
    #[must_use]
    pub fn at(self, i: usize) -> usize {
        let mut o: usize = 0;
        for k in 0..i {
            let r = self.rows(self.owner(k));
            o += r[1] - r[0];
        }
        o
    }

    /// Rows into a piece's room where transit t (by step parity) begins: past
    /// every slot split fills.
    ///
    /// Upstream: `transit` (`relay_plan.zig:43`).
    #[must_use]
    pub fn transit(self, t: usize) -> usize {
        let most = self.n.div_ceil(self.world);
        self.world * most + t * (self.world - 2) * most
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `relay_plan.zig:49`: each owner's slot q holds rank q's block
    /// of its rows, as split's direct sends leave it; the transits fit.
    #[test]
    fn relay_each_owners_slot_q_holds_rank_qs_block_of_its_rows_as_splits_direct_sends_leave_it_the_transits_fit()
     {
        for w in 2..7usize {
            for extra in [0usize, 1, w - 1, 2 * w + 1, 683] {
                let n = w + extra; // a split piece has a row for every rank
                // rank q's partial of piece row j is q << 16 | j (one value a
                // row); every rank's room is the piece's [w * n].
                let mut part = vec![0u32; w * n];
                let mut rooms = vec![u32::MAX; w * w * n];
                for q in 0..w {
                    for j in 0..n {
                        part[q * n + j] = ((q << 16) | j) as u32;
                    }
                }
                let mut wire: Vec<u32> = Vec::new(); // what each rank sent its next one this step, rank after rank
                let mut cut = [0usize; 8];
                for s in 1..w {
                    wire.clear();
                    for r in 0..w {
                        // every rank's sends first: a step's receives write nothing its sends read
                        let x = Relay {
                            world: w,
                            rank: r,
                            n,
                        };
                        let room_start = r * w * n;
                        cut[r] = wire.len();
                        for i in 0..(w - s) {
                            let p = x.rows(x.owner(i));
                            let len = p[1] - p[0];
                            if s == 1 {
                                wire.extend_from_slice(&part[r * n + p[0]..r * n + p[0] + len]);
                            } else {
                                let start = room_start + x.transit((s - 1) % 2) + x.at(i);
                                wire.extend_from_slice(&rooms[start..start + len]);
                            }
                        }
                    }
                    for r in 0..w {
                        let x = Relay {
                            world: w,
                            rank: r,
                            n,
                        };
                        let room_start = r * w * n;
                        let prev = x.prev();
                        let got_start = cut[prev];
                        let got_end = if prev + 1 < w {
                            cut[prev + 1]
                        } else {
                            wire.len()
                        };
                        let mut got = &wire[got_start..got_end];
                        let mine = x.rows(r);
                        let own = mine[1] - mine[0];
                        let own_at = room_start + x.taken_from(s) * own;
                        rooms[own_at..own_at + own].copy_from_slice(&got[..own]);
                        got = &got[own..];
                        for i in 0..(w - s - 1) {
                            let p = x.rows(x.owner(i));
                            let len = p[1] - p[0];
                            let start = room_start + x.transit(s % 2) + x.at(i);
                            rooms[start..start + len].copy_from_slice(&got[..len]);
                            got = &got[len..];
                        }
                        assert_eq!(0, got.len());
                    }
                }
                for p in 0..w {
                    let x = Relay {
                        world: w,
                        rank: p,
                        n,
                    };
                    let mine = x.rows(p);
                    let own = mine[1] - mine[0];
                    let room_start = p * w * n;
                    let own_at = room_start + p * own;
                    rooms[own_at..own_at + own]
                        .copy_from_slice(&part[p * n + mine[0]..p * n + mine[0] + own]); // the own block, as split copies it
                    for q in 0..w {
                        for k in 0..own {
                            assert_eq!(
                                ((q << 16) | (mine[0] + k)) as u32,
                                rooms[room_start + q * own + k]
                            );
                        }
                    }
                    assert!(x.transit(1) + (w - 2) * n.div_ceil(w) <= w * n);
                }
            }
        }
    }

    /// Mirrors `relay_plan.zig:91`: a piece's glued rows reach every rank,
    /// each step sending what the last one brought in.
    #[test]
    #[allow(clippy::needless_range_loop)] // upstream's rank/row indices
    fn relay_a_pieces_glued_rows_reach_every_rank_each_step_sending_what_the_last_one_brought_in() {
        for w in 2..7usize {
            for extra in [0usize, 1, w - 1, 2 * w + 1] {
                let n = w + extra;
                // rank r's copy of the piece's rows: its own glued, the rest unknown
                let mut rows = [[0u32; 64]; 6];
                for r in 0..w {
                    let mine = Relay {
                        world: w,
                        rank: r,
                        n,
                    }
                    .rows(r);
                    for j in 0..n {
                        rows[r][j] = if j >= mine[0] && j < mine[1] {
                            j as u32
                        } else {
                            u32::MAX
                        };
                    }
                }
                for s in 1..w {
                    // every rank's send of step s, before any receive lands
                    let mut sent = [[0u32; 64]; 6];
                    for r in 0..w {
                        let x = Relay {
                            world: w,
                            rank: r,
                            n,
                        };
                        let out = x.rows(x.sent_from(s));
                        sent[r][out[0]..out[1]].copy_from_slice(&rows[r][out[0]..out[1]]);
                    }
                    for r in 0..w {
                        let x = Relay {
                            world: w,
                            rank: r,
                            n,
                        };
                        let y = Relay {
                            world: w,
                            rank: x.prev(),
                            n,
                        };
                        let got = x.rows(x.taken_from(s));
                        assert_eq!(y.rows(y.sent_from(s)), got); // rank - 1 sends the block this rank takes
                        let src = x.prev();
                        rows[r][got[0]..got[1]].copy_from_slice(&sent[src][got[0]..got[1]]);
                    }
                }
                for r in 0..w {
                    for j in 0..n {
                        assert_eq!(j as u32, rows[r][j]);
                    }
                }
            }
        }
    }
}

//! A kept prompt state's attention rows for any backend: which rows of which
//! key head of which visit, in packed order.
//!
//! Port of `zig/src/families/inkling2/kept_state.zig` (185 lines).

/// One visit's K and V caches, each head-major (`[key head][ring][row]`);
/// `k` and `v` are where they start (kept_state.zig:5 Visit).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Visit {
    pub k: u64,
    pub v: u64,
    pub heads: u32,
    pub ring: u64,
    pub row: u64,
    pub global: bool,
}

/// Rows a visit keeps at `at`: a global layer all of them, a sliding one the
/// `window - 1` its next token reads (kept_state.zig:8 kept).
pub fn kept(global: bool, window: u32, at: u64) -> u64 {
    if global {
        at
    } else {
        at.min(u64::from(window - 1))
    }
}

/// The packed bytes of every visit's kept rows at `at`
/// (kept_state.zig:13 bytes).
pub fn bytes(visits: &[Visit], window: u32, at: u64) -> u64 {
    visits
        .iter()
        .map(|v| 2 * u64::from(v.heads) * kept(v.global, window, at) * v.row)
        .sum()
}

/// Whether every visit's ring holds the rows it keeps at `at`
/// (kept_state.zig:20 fits).
pub fn fits(visits: &[Visit], window: u32, at: u64) -> bool {
    visits.iter().all(|v| kept(v.global, window, at) <= v.ring)
}

/// One contiguous copy: `len` bytes at `cache` and at `offset` in the packed
/// state (kept_state.zig:26 Piece).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Piece {
    pub cache: u64,
    pub offset: u64,
    pub len: u64,
}

/// Every piece of the kept rows, in packed order: visit, K then V, key head,
/// position; a ring wrap splits a head (kept_state.zig:29 Walk).
pub struct Walk<'a> {
    visits: &'a [Visit],
    window: u32,
    at: u64,
    visit: usize,
    side: u8,
    head: u32,
    pos: Option<u64>,
    offset: u64,
}

impl<'a> Walk<'a> {
    /// Bytes handed out so far (kept_state.zig:29 Walk.offset).
    pub fn offset(&self) -> u64 {
        self.offset
    }

    pub fn init(visits: &'a [Visit], window: u32, at: u64) -> Walk<'a> {
        Walk {
            visits,
            window,
            at,
            visit: 0,
            side: 0,
            head: 0,
            pos: None,
            offset: 0,
        }
    }
}

impl Iterator for Walk<'_> {
    type Item = Piece;

    /// The next piece, or none at the end (kept_state.zig:43 next).
    fn next(&mut self) -> Option<Piece> {
        while self.visit < self.visits.len() {
            let v = self.visits[self.visit];
            if self.head == v.heads {
                self.head = 0;
                if self.side == 1 {
                    self.visit += 1;
                }
                self.side ^= 1;
                continue;
            }
            let pos = self
                .pos
                .unwrap_or_else(|| self.at - kept(v.global, self.window, self.at));
            if pos == self.at {
                self.pos = None;
                self.head += 1;
                continue;
            }
            let slot = pos % v.ring;
            let n = (self.at - pos).min(v.ring - slot);
            let base =
                if self.side == 0 { v.k } else { v.v } + u64::from(self.head) * v.ring * v.row;
            let piece = Piece {
                cache: base + slot * v.row,
                offset: self.offset,
                len: n * v.row,
            };
            self.offset += piece.len;
            self.pos = Some(pos + n);
            return Some(piece);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host cache: the visits one after another, rings of `global` or
    /// `sliding` rows, each row four bytes (kept_state.zig:73 layout).
    fn layout(out: &mut [Visit], global: u64, sliding: u64) -> u64 {
        let heads = 3u32;
        let row = 4u64;
        let mut at: u64 = 0;
        for (i, v) in out.iter_mut().enumerate() {
            let g = i % 3 == 1;
            let ring = if g { global } else { sliding };
            *v = Visit {
                k: at,
                v: at + u64::from(heads) * ring * row,
                heads,
                ring,
                row,
                global: g,
            };
            at += 2 * u64::from(heads) * ring * row;
        }
        at
    }

    /// The row a fresh prompt leaves at `pos` of a visit's key head
    /// (kept_state.zig:87 rowOf).
    fn row_of(visit: usize, side: u8, head: u32, pos: u64) -> [u8; 4] {
        let x = ((visit as u64 * 2 + u64::from(side)) * 7919 + u64::from(head) * 104729 + pos * 31)
            as u32;
        x.to_ne_bytes()
    }

    /// Writes positions 0..at in order, as a prompt does: a sliding ring's
    /// later rows overwrite its earlier ones (kept_state.zig:93 fill).
    fn fill(cache: &mut [u8], visits: &[Visit], at: u64) {
        for (i, v) in visits.iter().enumerate() {
            for side in 0..2u8 {
                for h in 0..v.heads {
                    for pos in 0..at {
                        let base =
                            if side == 0 { v.k } else { v.v } + u64::from(h) * v.ring * v.row;
                        let row = row_of(i, side, h, pos);
                        let at_byte = (base + (pos % v.ring) * v.row) as usize;
                        cache[at_byte..at_byte + 4].copy_from_slice(&row);
                    }
                }
            }
        }
    }

    fn copy_all(
        cache: &mut [u8],
        state: &mut [u8],
        visits: &[Visit],
        window: u32,
        at: u64,
        out: bool,
    ) -> u64 {
        let mut w = Walk::init(visits, window, at);
        for p in w.by_ref() {
            let c = &mut cache[p.cache as usize..][..p.len as usize];
            let s = &mut state[p.offset as usize..][..p.len as usize];
            if out {
                s.copy_from_slice(c);
            } else {
                c.copy_from_slice(s);
            }
        }
        w.offset
    }

    /// Upstream's first walk (kept_state.zig:110): a state restores each
    /// head's kept rows into a cache of another capacity.
    #[test]
    fn a_state_restores_each_heads_kept_rows_into_another_capacity() {
        let window = 6;
        let mut from_v = [Visit::default(); 6];
        let mut to_v = [Visit::default(); 6];
        let from_len = layout(&mut from_v, 16, 8);
        let to_len = layout(&mut to_v, 40, 12);
        let mut from = vec![0u8; from_len as usize];
        let mut to = vec![0u8; to_len as usize];
        let mut state = vec![0u8; bytes(&from_v, window, 16) as usize];
        for at in [1u64, 4, 5, 6, 9, 13, 16] {
            assert!(fits(&from_v, window, at) && fits(&to_v, window, at));
            from.fill(0);
            fill(&mut from, &from_v, at);
            assert_eq!(
                bytes(&from_v, window, at),
                copy_all(&mut from, &mut state, &from_v, window, at, true)
            );
            to.fill(0xa5);
            assert_eq!(
                bytes(&to_v, window, at),
                copy_all(&mut to, &mut state, &to_v, window, at, false)
            );
            for (i, v) in to_v.iter().enumerate() {
                for side in 0..2u8 {
                    for h in 0..v.heads {
                        for pos in at - kept(v.global, window, at)..at {
                            let base =
                                if side == 0 { v.k } else { v.v } + u64::from(h) * v.ring * v.row;
                            let want = row_of(i, side, h, pos);
                            let at_byte = (base + (pos % v.ring) * v.row) as usize;
                            assert_eq!(&want, &to[at_byte..][..4]);
                        }
                    }
                }
            }
        }
    }

    /// Upstream's second walk (kept_state.zig:140): the walk keeps a sliding
    /// layer's window less one and splits a head where its ring wraps.
    #[test]
    fn the_walk_keeps_the_window_less_one_and_splits_a_wrapped_head() {
        let v = [Visit {
            k: 0,
            v: 1000,
            heads: 2,
            ring: 8,
            row: 10,
            global: false,
        }];
        let mut w = Walk::init(&v, 6, 11);
        // Positions 6..10 sit in slots 6, 7, then 0..2: two pieces a head,
        // K's two heads before V's.
        let want = [
            Piece {
                cache: 60,
                offset: 0,
                len: 20,
            },
            Piece {
                cache: 0,
                offset: 20,
                len: 30,
            },
            Piece {
                cache: 140,
                offset: 50,
                len: 20,
            },
            Piece {
                cache: 80,
                offset: 70,
                len: 30,
            },
            Piece {
                cache: 1060,
                offset: 100,
                len: 20,
            },
            Piece {
                cache: 1000,
                offset: 120,
                len: 30,
            },
            Piece {
                cache: 1140,
                offset: 150,
                len: 20,
            },
            Piece {
                cache: 1080,
                offset: 170,
                len: 30,
            },
        ];
        for p in want {
            assert_eq!(w.next(), Some(p));
        }
        assert_eq!(w.next(), None);
        assert_eq!(bytes(&v, 6, 11), w.offset);
        assert!(!fits(
            &[Visit {
                k: 0,
                v: 0,
                heads: 1,
                ring: 8,
                row: 1,
                global: true,
            }],
            6,
            9
        ));
    }

    /// Upstream's third walk (kept_state.zig:156): mixed visit geometries
    /// preserve every packed byte across ring wraps.
    #[test]
    fn mixed_visit_geometries_preserve_every_packed_byte() {
        let visits = [
            Visit {
                k: 0,
                v: 1000,
                heads: 2,
                ring: 7,
                row: 3,
                global: false,
            },
            Visit {
                k: 2000,
                v: 3000,
                heads: 1,
                ring: 31,
                row: 5,
                global: true,
            },
            Visit {
                k: 4000,
                v: 5000,
                heads: 3,
                ring: 9,
                row: 2,
                global: false,
            },
        ];
        for window in 1..8u32 {
            for at in 0..32u64 {
                let mut walk = Walk::init(&visits, window, at);
                let mut piece = walk.next();
                let mut within: u64 = 0;
                let mut offset: u64 = 0;
                for v in visits {
                    for base in [v.k, v.v] {
                        for head in 0..v.heads {
                            let first = if v.global {
                                0
                            } else {
                                at.saturating_sub(u64::from(window - 1))
                            };
                            for row in first..at {
                                for byte in 0..v.row {
                                    let p = piece.expect("pieces cover the bytes");
                                    assert_eq!(
                                        base + (u64::from(head) * v.ring + row % v.ring) * v.row
                                            + byte,
                                        p.cache + within
                                    );
                                    assert_eq!(offset, p.offset + within);
                                    within += 1;
                                    offset += 1;
                                    if within == p.len {
                                        piece = walk.next();
                                        within = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                assert!(piece.is_none());
                assert_eq!(offset, bytes(&visits, window, at));
            }
        }
    }
}

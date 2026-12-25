//! Kolibri-1's tapped rows for a drafter: ring row placement.
//!
//! Port of the host row-placement half of `zig/src/families/kolibri1/taps.zig`
//! (`keep`, `mirror`, `slab_rows`, `most`, `Piece`, `pieces`, `heldRows`). The
//! CUDA `Taps` device buffers and copies need a driver and are not part of this
//! slice.

/// Positions a stream's ring keeps: the last verify's rows and its prompt's
/// last, with room to spare.
pub const KEEP: usize = 256;
/// Rows a ring view hands out at most; ring rows below it are mirrored past
/// `KEEP`, so every view is contiguous.
pub const MIRROR: usize = 64;
/// Positions before its end a prefilling prompt's slab keeps: a one-layer
/// drafter's window, read after token one.
pub const SLAB_ROWS: usize = 2048;
/// Layers a drafter may tap.
pub const MOST: usize = 8;

/// A copy of `rows` rows: forward row `src` on into ring row `dst` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub src: usize,
    pub dst: usize,
    pub rows: usize,
}

/// Positions `[p0, p0 + n)`, `n <= KEEP`, into ring rows `(p % KEEP)`, each row
/// below `MIRROR` again at `KEEP + row`.
///
/// Upstream: `taps.zig:24  pub fn pieces`.
///
/// # Panics
/// When `n > KEEP`.
#[must_use]
pub fn pieces(p0: u64, n: usize, out: &mut [Piece; 4]) -> &[Piece] {
    assert!(n <= KEEP);
    let mut k = 0usize;
    let r0 = (p0 % KEEP as u64) as usize;
    let first = n.min(KEEP - r0);
    for seg in [
        Piece {
            src: 0,
            dst: r0,
            rows: first,
        },
        Piece {
            src: first,
            dst: 0,
            rows: n - first,
        },
    ] {
        if seg.rows == 0 {
            continue;
        }
        out[k] = seg;
        k += 1;
        if seg.dst < MIRROR {
            out[k] = Piece {
                src: seg.src,
                dst: KEEP + seg.dst,
                rows: seg.rows.min(MIRROR - seg.dst),
            };
            k += 1;
        }
    }
    &out[..k]
}

/// Rows `prepare` allocates: a forward's `max_rows` and a ring for each of
/// `slots`.
///
/// Upstream: `taps.zig:47  pub fn heldRows`.
#[must_use]
pub fn held_rows(max_rows: usize, slots: usize) -> usize {
    max_rows + slots * (KEEP + MIRROR) + SLAB_ROWS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `taps.zig:185  test "a chunk's rows land at their ring rows, rows below the mirror twice, and every view up to it is contiguous"`.
    #[test]
    fn a_chunks_rows_land_at_their_ring_rows_rows_below_the_mirror_twice_and_every_view_up_to_it_is_contiguous()
    {
        let mut buf = [Piece {
            src: 0,
            dst: 0,
            rows: 0,
        }; 4];
        assert_eq!(
            pieces(10, 5, &mut buf),
            &[
                Piece { src: 0, dst: 10, rows: 5 },
                Piece { src: 0, dst: KEEP + 10, rows: 5 }
            ]
        );
        assert_eq!(
            pieces(KEEP as u64 + 100, 5, &mut buf),
            &[Piece {
                src: 0,
                dst: 100,
                rows: 5
            }]
        );
        assert_eq!(
            pieces(250, 10, &mut buf),
            &[
                Piece { src: 0, dst: 250, rows: 6 },
                Piece { src: 6, dst: 0, rows: 4 },
                Piece { src: 6, dst: KEEP, rows: 4 }
            ]
        );
        // a whole lap: positions 300..555 -> rows 44..255 then 0..43; rows 44..63 and 0..43 mirrored
        let lap = pieces(300, KEEP, &mut buf).to_vec();
        assert_eq!(lap.len(), 4);
        assert_eq!(
            lap,
            [
                Piece { src: 0, dst: 44, rows: 212 },
                Piece { src: 0, dst: KEEP + 44, rows: 20 },
                Piece { src: 212, dst: 0, rows: 44 },
                Piece { src: 212, dst: KEEP, rows: 44 }
            ]
        );
        // the ring as positions: every view of up to `mirror` rows over the last
        // `keep` reads its positions in order
        let mut ring = vec![u64::MAX; KEEP + MIRROR];
        let mut p0: u64 = 0;
        for n in [37usize, 256, 1, 17, 200, 3] {
            for p in pieces(p0, n, &mut buf) {
                for i in 0..p.rows {
                    ring[p.dst + i] = p0 + p.src as u64 + i as u64;
                }
            }
            p0 += n as u64;
            let mut start = p0.saturating_sub(KEEP as u64);
            while start < p0 {
                let count = MIRROR.min((p0 - start) as usize);
                let r = (start % KEEP as u64) as usize;
                for i in 0..count {
                    assert_eq!(ring[r + i], start + i as u64);
                }
                start += 1;
            }
        }
        assert_eq!(held_rows(16, 2), 16 + 2 * (KEEP + MIRROR) + SLAB_ROWS);
    }
}

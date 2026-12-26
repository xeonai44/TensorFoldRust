//! A stream's HCA store by position: where a window key goes, the blocks a
//! chunk completes, and each row's keys.
//!
//! Port of `zig/src/families/ernie5_5/state.zig` (100 lines).

use crate::hca::{self, RATIO, WINDOW};

/// The compressed rows first, then a window key row a position, for up to
/// `positions` positions.
///
/// Upstream: `state.zig:6  pub const Store`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Store {
    pub positions: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreError {
    StoreFull,
    ListShort,
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            StoreError::StoreFull => "StoreFull",
            StoreError::ListShort => "ListShort",
        })
    }
}

impl std::error::Error for StoreError {}

impl Store {
    /// The compressed rows the store holds: one a full block.
    ///
    /// Upstream: `state.zig:10  Store.compressed`.
    #[must_use]
    pub fn compressed(self) -> u32 {
        self.positions / (RATIO as u32)
    }

    /// Upstream: `state.zig:14  Store.rows`.
    #[must_use]
    pub fn rows(self) -> u32 {
        self.compressed() + self.positions
    }

    /// The store row of position p's window key.
    ///
    /// Upstream: `state.zig:18  Store.windowRow`.
    #[must_use]
    pub fn window_row(self, p: u64) -> u64 {
        u64::from(self.compressed()) + p
    }

    /// The widest list a row of the store takes: a full window and every
    /// compressed row.
    ///
    /// Upstream: `state.zig:22  Store.width`.
    #[must_use]
    pub fn width(self) -> u32 {
        WINDOW as u32 + self.compressed()
    }

    /// Position p's keys, the window's rows then the compressed rows 0 .. as
    /// `hca.keys` counts them; the count.
    ///
    /// Upstream: `state.zig:27  Store.keys`.
    ///
    /// # Errors
    /// [`StoreError::StoreFull`] when `p` is past the store's positions;
    /// [`StoreError::ListShort`] when `list` holds fewer than the row's keys.
    pub fn keys(self, p: u64, list: &mut [i32]) -> Result<usize, StoreError> {
        if p >= u64::from(self.positions) {
            return Err(StoreError::StoreFull);
        }
        let ws = hca::window_start(p);
        let win = (p + 1 - ws) as usize;
        let n = hca::keys(p) as usize;
        if list.len() < n {
            return Err(StoreError::ListShort);
        }
        for (i, k) in list[..win].iter_mut().enumerate() {
            *k = self.window_row(ws + i as u64) as i32;
        }
        for (j, k) in list[win..n].iter_mut().enumerate() {
            *k = j as i32;
        }
        Ok(n)
    }

    /// Rows `p0 .. p0 + n - 1`'s lists, each `w` wide in `tok` (0 past its
    /// count), and their counts.
    ///
    /// Upstream: `state.zig:42  Store.lists`.
    ///
    /// # Errors
    /// [`StoreError::ListShort`] when the output slices are too small;
    /// [`StoreError::StoreFull`] when a row is past the store's positions.
    pub fn lists(
        self,
        p0: u64,
        n: usize,
        w: usize,
        tok: &mut [i32],
        cnt: &mut [i32],
    ) -> Result<(), StoreError> {
        if tok.len() < n * w || cnt.len() < n {
            return Err(StoreError::ListShort);
        }
        tok[..n * w].fill(0);
        for (i, c) in cnt[..n].iter_mut().enumerate() {
            let got = self.keys(p0 + i as u64, &mut tok[i * w..][..w])?;
            *c = got as i32;
        }
        Ok(())
    }
}

/// The blocks whose last position falls in `p0 .. p0 + n - 1`: the compressed
/// rows a chunk adds, from `first`.
///
/// Upstream: `state.zig:53  pub fn blocks`.
#[must_use]
pub fn blocks(p0: u64, n: u64) -> (u64, u64) {
    let r = RATIO as u64;
    (p0 / r, (p0 + n) / r - p0 / r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rows_keys_its_window_from_max_0_p_minus_127_and_every_block_it_has_finished_as_hca_keys_counts_them() {
        // Mirrors state.zig:59.
        let s = Store { positions: 1000 };
        let mut list = [0i32; WINDOW as usize + 1000 / RATIO];
        assert_eq!(7, s.compressed());
        for p in 0..u64::from(s.positions) {
            let n = s.keys(p, &mut list).expect("keys");
            assert_eq!(hca::keys(p) as usize, n);
            let ws = hca::window_start(p);
            let win = (p + 1 - ws) as usize;
            for (i, k) in list[..win].iter().enumerate() {
                assert_eq!(7 + ws + i as u64, *k as u64);
            }
            for (j, k) in list[win..n].iter().enumerate() {
                assert_eq!(j as i32, *k);
            }
        }
        assert_eq!(1, s.keys(0, &mut list).expect("pos 0"));
        assert_eq!(129, s.keys(127, &mut list).expect("boundary 127"));
        assert_eq!(129, s.keys(128, &mut list).expect("boundary 128"));
        assert_eq!(Err(StoreError::StoreFull), s.keys(1000, &mut list));
        assert_eq!(Err(StoreError::ListShort), s.keys(128, &mut list[..128]));
    }

    #[test]
    fn lists_in_chunks_equal_the_lists_of_the_whole_and_the_chunks_blocks_are_each_block_once() {
        // Mirrors state.zig:80.
        let s = Store { positions: 600 };
        let w = s.width() as usize;
        let positions = s.positions as usize;
        let mut whole_tok = vec![0i32; positions * w];
        let mut whole_cnt = vec![0i32; positions];
        s.lists(0, positions, w, &mut whole_tok, &mut whole_cnt)
            .expect("whole");
        let mut tok = vec![0i32; positions * w];
        let mut cnt = vec![0i32; positions];
        for cuts in [
            vec![600usize],
            vec![1, 599],
            vec![127, 1, 128, 344],
            vec![300, 300],
        ] {
            let mut p0 = 0usize;
            let mut seen: u64 = 0;
            for n in cuts {
                s.lists(
                    p0 as u64,
                    n,
                    w,
                    &mut tok[p0 * w..],
                    &mut cnt[p0..],
                )
                .expect("chunk");
                let (first, count) = blocks(p0 as u64, n as u64);
                assert_eq!(seen, first);
                for j in first..first + count {
                    let last = j * RATIO as u64 + RATIO as u64 - 1;
                    assert!(last >= p0 as u64 && last < (p0 + n) as u64);
                }
                seen += count;
                p0 += n;
            }
            assert_eq!(u64::from(s.positions) / RATIO as u64, seen);
            assert_eq!(whole_tok, tok);
            assert_eq!(whole_cnt, cnt);
        }
    }
}

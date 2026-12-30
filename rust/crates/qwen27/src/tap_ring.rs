//! A stream's committed target taps over the drafter's window, by position
//! modulo the window.
//!
//! Port of `zig/src/families/qwen27/tap_ring.zig` (57 lines, no inline tests).
//! The Metal `mtl.Buffer` handles and `Grow`'s raw context/function pointer are
//! adapted to owned byte vectors and a boxed safe closure (`Grow`); the ring
//! arithmetic, wrap writes, `hold` buffer replacement and `carry` copy rules
//! mirror upstream. The tests are port-added host walks.

use crate::kv_grow;

/// Why a ring operation was refused.
///
/// Upstream: `tap_ring.zig:19  error.BadCommittedTaps`, `tap_ring.zig:25
/// std.math.add`'s `error.Overflow`, and the host-buffer bound checks added
/// for owned vectors (`tap_ring.zig:31`/`:56` slice bounds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadCommittedTaps,
    Overflow,
    ShortBuffer,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadCommittedTaps => "BadCommittedTaps",
            Error::Overflow => "Overflow",
            Error::ShortBuffer => "ShortBuffer",
        })
    }
}

impl std::error::Error for Error {}

/// The buffer holding at least `rows` rows; it may be a new one, the old rows
/// stay at their places.
///
/// Upstream: `tap_ring.zig:14  const Grow` (context plus function pointer).
pub type Grow<'a> = Box<dyn FnMut(u32) -> Result<Vec<u8>, Error> + 'a>;

/// A stream's tap ring.
///
/// Upstream: `tap_ring.zig:6  pub const Ring`.
pub struct Ring<'a> {
    /// The ring buffer holding the window's rows (`window * stride` bytes).
    pub buf: Vec<u8>,
    /// Taps committed so far (the stream's fed tokens).
    pub end: u64,
    pub window: u32,
    /// One row's bytes.
    pub stride: usize,
    /// A ring that holds the rows its stream reached: the buffer holding
    /// `rows`; `None` keeps the window.
    pub grow: Option<Grow<'a>>,
}

impl<'a> Ring<'a> {
    /// A zeroed ring over the window, no taps committed.
    #[must_use]
    pub fn new(window: u32, stride: usize, grow: Option<Grow<'a>>) -> Ring<'a> {
        Ring {
            buf: vec![0; window as usize * stride],
            end: 0,
            window,
            stride,
            grow,
        }
    }

    /// Rows `[off, off + rows)` of `taps` follow the committed ones.
    ///
    /// Upstream: `tap_ring.zig:17  pub fn absorb`.
    ///
    /// # Errors
    /// `BadCommittedTaps` for zero rows or an out-of-range/truncated span.
    pub fn absorb(&mut self, taps: &[u8], off: usize, rows: u32) -> Result<(), Error> {
        let size = (rows as usize)
            .checked_mul(self.stride)
            .ok_or(Error::BadCommittedTaps)?;
        if rows == 0 || off > taps.len() || size > taps.len().saturating_sub(off) {
            return Err(Error::BadCommittedTaps);
        }
        // the checked arithmetic above keeps this slice in bounds
        let data = taps[off..off + size].to_vec();
        self.absorb_bytes(&data, rows)
    }

    /// Committed rows of `data` (exactly `rows * stride` bytes) into the ring
    /// at `end mod window`, wrapping at the window's end.
    ///
    /// Upstream: `tap_ring.zig:23  pub fn absorbBytes`.
    ///
    /// # Errors
    /// `BadCommittedTaps` for zero rows or a length mismatch; `Overflow` when
    /// the committed count would exceed `u64`; `ShortBuffer` when the chosen
    /// buffer cannot hold the wrapped rows.
    pub fn absorb_bytes(&mut self, data: &[u8], rows: u32) -> Result<(), Error> {
        let expected = (rows as usize)
            .checked_mul(self.stride)
            .ok_or(Error::BadCommittedTaps)?;
        if rows == 0 || data.len() != expected {
            return Err(Error::BadCommittedTaps);
        }
        let end = self
            .end
            .checked_add(u64::from(rows))
            .ok_or(Error::Overflow)?;
        let held = u32::try_from(end.min(u64::from(self.window))).map_err(|_| Error::Overflow)?;
        let mut owned: Option<Vec<u8>> = None;
        if let Some(grow) = self.grow.as_mut() {
            owned = Some(grow(held)?);
        }
        let buf: &mut Vec<u8> = owned.as_mut().unwrap_or(&mut self.buf);
        let mut first: usize = 0;
        while first < rows as usize {
            let slot = ((self.end + first as u64) % u64::from(self.window)) as usize;
            let left = (rows as usize) - first;
            let count = left.min(self.window as usize - slot);
            let dst = slot
                .checked_mul(self.stride)
                .and_then(|at| at.checked_add(count * self.stride))
                .ok_or(Error::ShortBuffer)?;
            if dst > buf.len() {
                return Err(Error::ShortBuffer);
            }
            let src = first * self.stride;
            buf[slot * self.stride..dst].copy_from_slice(&data[src..src + count * self.stride]);
            first += count;
        }
        self.end = end;
        Ok(())
    }

    /// The ring holds a state of `rows` tokens before a blit writes it (a
    /// restore); its buffer may change.
    ///
    /// Upstream: `tap_ring.zig:38  pub fn hold`.
    ///
    /// # Errors
    /// The grow closure's refusal.
    pub fn hold(&mut self, rows: u64) -> Result<(), Error> {
        if let Some(grow) = self.grow.as_mut() {
            let held =
                u32::try_from(rows.min(u64::from(self.window))).map_err(|_| Error::Overflow)?;
            self.buf = grow(held)?;
        }
        Ok(())
    }

    /// Ring bytes a state after `at` tokens needs: slots `[0, at)` until the
    /// ring wraps, then all of it.
    ///
    /// Upstream: `tap_ring.zig:43  pub fn bytes`.
    #[must_use]
    pub fn bytes(&self, at: u64) -> usize {
        (at.min(u64::from(self.window)) as usize) * self.stride
    }
}

/// Rows a growing ring takes for `need`: the K/V growth rule, at most the
/// window.
///
/// Upstream: `tap_ring.zig:49  pub fn grownRows`.
#[must_use]
pub fn grown_rows(held: u32, need: u32, step: u32, window: u32) -> u32 {
    kv_grow::rows(held, need, step, window)
}

/// A grown ring's first `held` rows into its new buffer, at the same places
/// (the CPU writes rings).
///
/// Upstream: `tap_ring.zig:54  pub fn carry`.
///
/// # Errors
/// `ShortBuffer` when either slice is shorter than `held * stride` bytes.
pub fn carry(old: &[u8], new: &mut [u8], held: u32, stride: usize) -> Result<(), Error> {
    let n = (held as usize)
        .checked_mul(stride)
        .ok_or(Error::ShortBuffer)?;
    if old.len() < n || new.len() < n {
        return Err(Error::ShortBuffer);
    }
    new[..n].copy_from_slice(&old[..n]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Port-added host walk: rows wrap by position modulo the window, the
    /// committed count keeps growing past the window, and refusals leave the
    /// ring untouched.
    #[test]
    fn committed_taps_wrap_by_position_and_refuse_bad_spans() {
        let mut ring = Ring::new(4, 3, None);
        assert_eq!(ring.bytes(0), 0);
        assert_eq!(ring.bytes(2), 6);
        assert_eq!(ring.bytes(4), 12);
        assert_eq!(ring.bytes(99), 12);
        for row in 0..6u8 {
            let taps = [row, row, row];
            ring.absorb(&taps, 0, 1).unwrap();
        }
        assert_eq!(ring.end, 6);
        // rows 2..=5 remain, at slots 2, 3, 0, 1
        assert_eq!(ring.buf, [4, 4, 4, 5, 5, 5, 2, 2, 2, 3, 3, 3]);
        // a span from the middle of a larger taps buffer
        let taps: Vec<u8> = (0..12).map(|x| 100 + x).collect();
        ring.absorb(&taps, 3, 2).unwrap();
        assert_eq!(ring.end, 8);
        // rows 6, 7 land at slots 2, 3
        assert_eq!(ring.buf, [4, 4, 4, 5, 5, 5, 103, 104, 105, 106, 107, 108]);
        // a wrap from `end = 3` starts at slot 0 and fills only the first two slots
        let mut small = Ring::new(3, 2, None);
        small.absorb(&[1, 1, 2, 2, 3, 3], 0, 3).unwrap();
        assert_eq!(small.buf, [1, 1, 2, 2, 3, 3]);
        small.absorb(&[4, 4, 5, 5], 0, 2).unwrap();
        assert_eq!(small.buf, [4, 4, 5, 5, 3, 3]);
        assert_eq!(small.end, 5);
        // refusals
        let before = ring.buf.clone();
        assert_eq!(ring.absorb(&[0; 3], 0, 0), Err(Error::BadCommittedTaps));
        assert_eq!(ring.absorb(&[0; 3], 2, 1), Err(Error::BadCommittedTaps));
        assert_eq!(ring.absorb(&[0; 2], 0, 1), Err(Error::BadCommittedTaps));
        assert_eq!(ring.absorb_bytes(&[0; 5], 2), Err(Error::BadCommittedTaps));
        assert_eq!(ring.end, 8);
        assert_eq!(ring.buf, before);
        let mut full = Ring::new(2, 1, None);
        full.end = u64::MAX;
        assert_eq!(full.absorb_bytes(&[7], 1), Err(Error::Overflow));
        assert_eq!(full.end, u64::MAX);
    }

    /// Port-added host walk: a growing ring reports `min(end, window)` to its
    /// grow closure, writes into the returned buffer, `hold` replaces the
    /// ring buffer, and `grown_rows`/`carry` follow the K/V growth rule.
    #[test]
    fn a_growing_ring_asks_for_bounded_rows_and_carry_moves_held_rows() {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let seen = Rc::clone(&calls);
        let grow: Grow<'_> = Box::new(move |rows| {
            seen.borrow_mut().push(rows);
            Ok(vec![0; rows as usize * 2])
        });
        let mut ring = Ring::new(4, 2, Some(grow));
        ring.absorb_bytes(&[1, 1, 2, 2, 3, 3], 3).unwrap();
        assert_eq!(*calls.borrow(), vec![3]);
        assert_eq!(ring.end, 3);
        // writes went into the grown buffer; the ring's own buffer is unchanged
        assert_eq!(ring.buf, vec![0; 8]);
        ring.hold(10).unwrap();
        assert_eq!(*calls.borrow(), vec![3, 4]);
        assert_eq!(ring.buf.len(), 8);
        ring.hold(2).unwrap();
        assert_eq!(*calls.borrow(), vec![3, 4, 2]);
        assert_eq!(ring.buf.len(), 4);

        assert_eq!(grown_rows(0, 1, 16, 100), 16);
        assert_eq!(grown_rows(64, 65, 16, 1000), 80);
        assert_eq!(grown_rows(96, 97, 16, 100), 100);
        assert_eq!(grown_rows(64, 10, 16, 1000), 64);

        let mut old = [0u8; 8];
        old[..6].copy_from_slice(&[9, 8, 7, 6, 5, 4]);
        let mut new = [0u8; 12];
        carry(&old, &mut new, 3, 2).unwrap();
        assert_eq!(new, [9, 8, 7, 6, 5, 4, 0, 0, 0, 0, 0, 0]);
        assert_eq!(carry(&old, &mut new, 4, 3), Err(Error::ShortBuffer));
        assert_eq!(carry(&old[..5], &mut new, 3, 2), Err(Error::ShortBuffer));
    }
}

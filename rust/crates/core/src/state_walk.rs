//! A kept prompt state as a family's live parts in order, walked onto kept
//! bytes (a buffer or pool pages) by one hook.
//!
//! Port of `zig/src/core/state_walk.zig` (164 lines) and its three inline
//! walks. Upstream's comptime `Walk(Live, at)` becomes the [`Addr`] trait,
//! and the pool's allocator arguments are gone from [`Lease`] / [`kv_pool`].

use crate::kv_pool::{CoverError, LaneMemory, Lease, Pool};

/// The unit kept states lease from a pool of their own (GLM's, Liquid's): a
/// state holds whole pages (upstream `state_walk.zig:5 page`).
pub const PAGE: usize = 2 << 20;

/// Where kept byte `o` lies: `base` + o (no `ids`: one buffer), else
/// `base` + ids[o / size] * size + o % size (upstream `state_walk.zig:8
/// Kept`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kept<'a> {
    pub ids: &'a [u32],
    pub size: usize,
    pub base: u64,
}

impl Default for Kept<'_> {
    fn default() -> Self {
        Kept {
            ids: &[],
            size: PAGE,
            base: 0,
        }
    }
}

/// Why a state walk, a rounding or a lease refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// `rounded` would pass `usize`'s end.
    Overflow,
    /// A lease asks for zero pages or more than the pool has free.
    NoSnapshotRoom,
    /// A walk runs past the kept pages.
    PastKept,
    /// The pool's promise refused.
    LaneMemory,
    /// The pool's cover refused.
    Cover,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Overflow => "Overflow",
            Error::NoSnapshotRoom => "NoSnapshotRoom",
            Error::PastKept => "PastKept",
            Error::LaneMemory => "LaneMemory",
            Error::Cover => "Cover",
        })
    }
}

impl std::error::Error for Error {}

impl From<LaneMemory> for Error {
    fn from(_: LaneMemory) -> Self {
        Error::LaneMemory
    }
}

impl From<CoverError> for Error {
    fn from(_: CoverError) -> Self {
        Error::Cover
    }
}

/// `bytes` rounded up to whole pages (upstream `state_walk.zig:11 rounded`).
///
/// # Errors
/// [`Error::Overflow`] when adding a page's worth of slack passes `usize`.
pub fn rounded(bytes: usize) -> Result<usize, Error> {
    bytes
        .checked_add(PAGE - 1)
        .ok_or(Error::Overflow)
        .map(|v| v & !(PAGE - 1))
}

/// A lease of the whole pages `bytes` take from `pool`, each one covered
/// now: a keep or restore allocates nothing (upstream `state_walk.zig:16
/// lease`).
///
/// # Errors
/// [`Error::NoSnapshotRoom`] for zero pages or more than are free,
/// [`Error::Overflow`], or the pool's promise/cover refusal.
pub fn lease(pool: &mut Pool, bytes: usize) -> Result<Lease, Error> {
    let n = rounded(bytes)? / PAGE;
    if n == 0 || n > pool.available() {
        return Err(Error::NoSnapshotRoom);
    }
    let mut l = Lease::default();
    if let Err(e) = pool.promise(&mut l, n) {
        return Err(e.into());
    }
    if let Err(e) = pool.cover(&mut l, n, None) {
        pool.finish(&mut l);
        return Err(e.into());
    }
    Ok(l)
}

/// A live address a walk can step `n` bytes along (upstream's `at` comptime
/// function): `u64` for device pointers, a buffer-and-offset pair for
/// Metal's Ref.
pub trait Addr: Copy {
    fn at(self, by: usize) -> Self;
}

impl Addr for u64 {
    fn at(self, by: usize) -> Self {
        self + by as u64
    }
}

/// A walk of parts over live addresses of type `L` (upstream
/// `state_walk.zig:24 Walk`).
pub struct Walk<L>(std::marker::PhantomData<L>);

/// `len` bytes at `live`, or on a sequence's pages: `span` bytes a page,
/// `page` bytes apart, from byte `from` (upstream's `Walk.Part`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part<L> {
    pub live: L,
    pub len: usize,
    pub span: usize,
    pub page: u64,
    pub from: usize,
}

impl<L: Addr> Walk<L> {
    /// Where a part's bytes from `done` on lie (`ids`: the sequence's pages
    /// in row order), as many as lie in a row (upstream `state_walk.zig:27
    /// piece`).
    pub fn piece(ids: &[u32], part: &Part<L>, done: usize) -> Part<L> {
        if part.span == 0 {
            return Part {
                live: part.live.at(done),
                len: part.len - done,
                span: 0,
                page: 0,
                from: 0,
            };
        }
        let o = part.from + done;
        let off = o % part.span;
        let by = u64::from(ids[o / part.span]) * part.page + off as u64;
        let by = usize::try_from(by).expect("live byte offset fits usize");
        Part {
            live: part.live.at(by),
            len: (part.span - off).min(part.len - done),
            span: 0,
            page: 0,
            from: 0,
        }
    }

    /// The bytes `parts` hold, packed back to back (upstream `state_walk.zig:37
    /// total`).
    pub fn total(parts: &[Part<L>]) -> usize {
        parts.iter().map(|p| p.len).sum()
    }

    /// Each part in order against kept bytes from 0: `f(live, kept, n)`,
    /// split where a live or kept page ends (upstream `state_walk.zig:43
    /// each`).
    ///
    /// # Errors
    /// [`Error::PastKept`] when the walk runs past the kept pages, or the
    /// hook's own error.
    pub fn each<F>(
        parts: &[Part<L>],
        ids: &[u32],
        kept: Kept<'_>,
        mut f: F,
    ) -> Result<(), Error>
    where
        F: FnMut(L, u64, usize) -> Result<(), Error>,
    {
        let mut off: usize = 0;
        for part in parts {
            let mut done: usize = 0;
            while done < part.len {
                let o = off + done;
                let live = Self::piece(ids, part, done);
                if kept.ids.is_empty() {
                    f(live.live, kept.base + o as u64, live.len)?;
                    done += live.len;
                    continue;
                }
                if o / kept.size >= kept.ids.len() {
                    return Err(Error::PastKept);
                }
                let n = live.len.min(kept.size - o % kept.size);
                let at = kept.base
                    + u64::from(kept.ids[o / kept.size]) * kept.size as u64
                    + (o % kept.size) as u64;
                f(live.live, at, n)?;
                done += n;
            }
            off += part.len;
        }
        Ok(())
    }
}

/// Device pointers (CUDA, HIP): the hook copies between `live` and `kept`
/// as addresses (upstream `state_walk.zig:69 Device`).
pub type Device = Walk<u64>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_walk_onto_one_buffer_whole_onto_kept_pages_split_at_each_pages_end_live_pages_split_at_a_spans() {
        // upstream state_walk.zig:80
        let mut got: Vec<[u64; 3]> = Vec::new();
        let ids = [3u32, 0, 2]; // the live sequence's pages in row order
        let parts = [
            Part::<u64> {
                live: 1000,
                len: 30,
                span: 0,
                page: 0,
                from: 0,
            },
            Part::<u64> {
                live: 1 << 20,
                len: 250,
                span: 100,
                page: 4096,
                from: 20, // rows from byte 20 of its first span
            },
        ];
        assert_eq!(Device::total(&parts), 280);
        Device::each(
            &parts,
            &ids,
            Kept {
                base: 7,
                ..Kept::default()
            },
            |live, kept, n| {
                got.push([live, kept, n as u64]);
                Ok(())
            },
        )
        .unwrap();
        let flat = [
            [1000, 7, 30],
            [(1 << 20) + 3 * 4096 + 20, 37, 80],
            [1 << 20, 117, 100],
            [(1 << 20) + 2 * 4096, 217, 70],
        ];
        assert_eq!(got.as_slice(), &flat);
        got.clear();
        // kept pages of 64 bytes: ids 9, 4, 5, 1, 8 at base 1 << 30
        let kept_ids = [9u32, 4, 5, 1, 8];
        let kept = Kept {
            ids: &kept_ids,
            size: 64,
            base: 1 << 30,
        };
        Device::each(&parts, &ids, kept, |live, kept_at, n| {
            got.push([live, kept_at, n as u64]);
            Ok(())
        })
        .unwrap();
        let mut live_done: u64 = 0;
        for r in &got {
            assert!(r[2] > 0 && r[2] <= 64);
            let o = live_done;
            assert_eq!(
                (1u64 << 30) + u64::from(kept.ids[(o / 64) as usize]) * 64 + o % 64,
                r[1]
            );
            live_done += r[2];
        }
        assert_eq!(live_done, 280);
        assert_eq!(got[0], [1000, (1u64 << 30) + 9 * 64, 30]);
        assert_eq!(
            got[1],
            [(1u64 << 20) + 3 * 4096 + 20, (1u64 << 30) + 9 * 64 + 30, 34]
        );
        let short = Kept {
            ids: &kept_ids[..2],
            size: 64,
            base: 0,
        };
        assert_eq!(
            Device::each(&parts, &ids, short, |_, _, _| Ok(())),
            Err(Error::PastKept)
        );
    }

    #[test]
    fn a_walk_over_a_buffer_and_offset_address_metals_ref_resolves_the_same_pieces_as_over_pointers() {
        // upstream state_walk.zig:110
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Ref {
            buf: u8,
            off: usize,
        }
        impl Addr for Ref {
            fn at(self, by: usize) -> Self {
                Ref {
                    buf: self.buf,
                    off: self.off + by,
                }
            }
        }
        type W = Walk<Ref>;
        let parts = [
            Part::<Ref> {
                live: Ref { buf: 1, off: 0 },
                len: 8,
                span: 0,
                page: 0,
                from: 0,
            },
            Part::<Ref> {
                live: Ref { buf: 2, off: 4 },
                len: 12,
                span: 0,
                page: 0,
                from: 0,
            },
        ];
        let mut got: Vec<[u64; 4]> = Vec::new();
        W::each(
            &parts,
            &[],
            Kept {
                base: 100,
                ..Kept::default()
            },
            |live, kept, n| {
                got.push([u64::from(live.buf), live.off as u64, kept, n as u64]);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(got.as_slice(), &[[1, 0, 100, 8], [2, 4, 108, 12]]);
    }

    #[test]
    fn a_states_lease_takes_whole_pages_refuses_none_or_more_than_are_free_and_gives_them_all_back() {
        // upstream state_walk.zig:133
        let mut pool = Pool::init(3, PAGE as u64);
        assert_eq!(rounded(PAGE + 1), Ok(2 * PAGE));
        assert_eq!(rounded(usize::MAX), Err(Error::Overflow));
        let mut l = lease(&mut pool, PAGE + 1).unwrap();
        assert_eq!(l.ids.len(), 2);
        assert_eq!(pool.available(), 1);
        assert_eq!(lease(&mut pool, 2 * PAGE), Err(Error::NoSnapshotRoom));
        assert_eq!(lease(&mut pool, 0), Err(Error::NoSnapshotRoom));
        pool.finish(&mut l);
        assert_eq!(pool.available(), 3);
    }
}

//! Gemma 4's CUDA kept-state copy planning: full layers' rows from `from`,
//! sliding layers' last window - 1 rows, owning layers only.
//!
//! Port of the host planning of `zig/src/families/gemma4/cuda_snap.zig` (259
//! lines): `Saved` `:9`, `tail` `:24`, `rowBytes` `:28`, `copyBytes` `:33`,
//! `parts` `:45`, `each` `:71`, `piece` `:102`, `chunk` `:110`, `regions`
//! `:114`, `fullLayer` `:118`, `blobPages` `:128`, save/restore guards `:143`
//! and `:156`, and `bytes` `:169`, with the three inline walks `:186`, `:204`
//! and `:228` mirrored. Device buffer allocation/upload, `move`, `blank`,
//! `drop` and `save`'s device copy stay unported gaps.

use tensorfold_core::kv_prompts::Blob;
use tensorfold_core::state_walk::{self, Kept, Part, Walk};

use crate::config::{self, Geometry};
use crate::cuda_pages;

/// A kept state's host metadata: per layer K then V, full `[from, at)`,
/// sliding last positions; `[0, from)` is the store's pages. Labelled
/// adaptation: upstream's `DeviceBuffer` pair becomes `has_buf`/`has_draft`,
/// and the page ids are owned.
///
/// Upstream: `cuda_snap.zig:9  pub const Saved`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Saved {
    pub at: u32,
    pub from: u32,
    pub blob: Vec<u32>,
    pub has_buf: bool,
    pub has_draft: bool,
    pub images: bool,
}

/// The host model facts `bytes`, `parts`, `each` and `blob_pages` read.
/// Labelled adaptation: upstream `*fwd.Model`; the view carries the geometry,
/// cache sizing and device addresses without a CUDA driver.
pub struct ModelView<'a> {
    pub geo: Geometry,
    pub layers: usize,
    pub context: usize,
    pub paged: bool,
    pub prompt_most: usize,
    pub kc: &'a [u64],
    pub vc: &'a [u64],
    pub ids: &'a [u32],
}

impl ModelView<'_> {
    /// A sliding layer's ring rows: the window plus its prompt chunk
    /// (`cuda_forward.zig:96  Model.ringRows`).
    #[must_use]
    pub fn ring_rows(&self) -> usize {
        cuda_pages::ring_rows(self.prompt_most)
    }

    /// A layer's cache positions: the ring, or every position of the context
    /// on global layers (`cuda_forward.zig:89  Model.cacheLen`).
    #[must_use]
    pub fn cache_len(&self, i: usize) -> usize {
        if config::global(i) {
            self.context
        } else {
            self.ring_rows()
        }
    }
}

/// Why a host state plan refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapError {
    /// Upstream `error.KeptPagesUnpaged`.
    KeptPagesUnpaged,
    /// Upstream `error.NotAtMark`.
    NotAtMark,
    /// Upstream `error.PastContext`.
    PastContext,
    /// Labelled: the host view's cache address slice is shorter than the
    /// owning layers (upstream indexes directly).
    CacheShort,
    /// Labelled: a paged model's page table is shorter than the slot's row
    /// (upstream slices directly).
    PageTableShort,
    /// The core state walk's own refusal.
    Walk(state_walk::Error),
}

impl std::fmt::Display for SnapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SnapError::KeptPagesUnpaged => f.write_str("KeptPagesUnpaged"),
            SnapError::NotAtMark => f.write_str("NotAtMark"),
            SnapError::PastContext => f.write_str("PastContext"),
            SnapError::CacheShort => f.write_str("CacheShort"),
            SnapError::PageTableShort => f.write_str("PageTableShort"),
            SnapError::Walk(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for SnapError {}

impl From<state_walk::Error> for SnapError {
    fn from(e: state_walk::Error) -> SnapError {
        SnapError::Walk(e)
    }
}

/// Positions a sliding layer keeps at `at`: the keys the next row's window
/// reaches back to (`cuda_snap.zig:24  pub fn tail`).
#[must_use]
pub fn tail(at: usize) -> usize {
    at.min(config::WINDOW - 1)
}

/// Bytes one row of layer `i` takes (`cuda_snap.zig:28  pub fn rowBytes`).
#[must_use]
pub fn row_bytes(m: &ModelView<'_>, i: usize) -> usize {
    m.geo.kv_heads(i) * config::head_dim(i) * 2
}

/// Bytes a state at `at` copies, its full layers' positions below `from`
/// held as pages (`cuda_snap.zig:33  pub fn copyBytes`). Labelled: `at - from`
/// saturates rather than wrapping below zero.
#[must_use]
pub fn copy_bytes(m: &ModelView<'_>, at: usize, from: usize) -> u64 {
    let mut n: usize = 0;
    for i in 0..cuda_pages::own_layers(&m.geo, m.layers) {
        let rows = if config::global(i) {
            at.saturating_sub(from)
        } else {
            tail(at)
        };
        n += 2 * rows * row_bytes(m, i);
    }
    n as u64
}

/// Each layer's K then V, positions `[first, at)` of `slot` (full: from
/// `from`) as parts: paged whole, a ring a run
/// (`cuda_snap.zig:45  fn parts`). Labelled adaptation: returns an owned list
/// instead of filling upstream's fixed `max_parts` array.
///
/// # Errors
/// [`SnapError::KeptPagesUnpaged`] when `from` is not a whole paged position,
/// [`SnapError::CacheShort`] when an owning layer has no cache address.
pub fn parts(
    m: &ModelView<'_>,
    slot: usize,
    at: usize,
    from: usize,
) -> Result<Vec<Part<u64>>, SnapError> {
    if from > 0 && (!m.paged || from % cuda_pages::TOKENS != 0 || from > at) {
        return Err(SnapError::KeptPagesUnpaged);
    }
    let mut out = Vec::new();
    for i in 0..cuda_pages::own_layers(&m.geo, m.layers) {
        for cache in [m.kc, m.vc] {
            let base_addr = *cache.get(i).ok_or(SnapError::CacheShort)?;
            let rb = row_bytes(m, i);
            if config::global(i) && m.paged {
                let span = cuda_pages::TOKENS * rb;
                out.push(Part {
                    live: base_addr,
                    len: (at - from) * rb,
                    span,
                    page: span as u64,
                    from: from * rb,
                });
                continue;
            }
            let len = m.cache_len(i);
            let base = base_addr.wrapping_add((slot * len * rb) as u64);
            let mut p = if config::global(i) { 0 } else { at - tail(at) };
            while p < at {
                let row = p % len;
                let run = (at - p).min(len - row);
                out.push(Part {
                    live: base.wrapping_add((row * rb) as u64),
                    len: run * rb,
                    span: 0,
                    page: 0,
                    from: 0,
                });
                p += run;
            }
        }
    }
    Ok(out)
}

/// Each run of `slot`'s state through the core walk: `f(dev, off, len)`,
/// `off` its place in the kept bytes (`cuda_snap.zig:71  pub fn each`).
/// Labelled adaptation: the context argument becomes a plain closure.
///
/// # Errors
/// [`SnapError`] from [`parts`], a short page-table row, or the walk/hook.
pub fn each<F>(
    m: &ModelView<'_>,
    slot: usize,
    at: usize,
    from: usize,
    f: F,
) -> Result<(), SnapError>
where
    F: FnMut(u64, u64, usize) -> Result<(), state_walk::Error>,
{
    let ps = parts(m, slot, at, from)?;
    let per = cuda_pages::per_slot(m.context);
    let row: &[u32] = if m.paged {
        m.ids
            .get(slot * per..slot * per + per)
            .ok_or(SnapError::PageTableShort)?
    } else {
        &[]
    };
    Walk::<u64>::each(&ps, row, Kept::default(), f)?;
    Ok(())
}

/// One copy a run: device address, snapshot offset and length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub dev: u64,
    pub off: usize,
    pub len: usize,
}

/// The runs of `slot`'s state collected in walk order
/// (`cuda_snap.zig:71  each`).
///
/// # Errors
/// [`SnapError`] from [`each`].
pub fn runs(m: &ModelView<'_>, slot: usize, at: usize, from: usize) -> Result<Vec<Run>, SnapError> {
    let mut out = Vec::new();
    each(m, slot, at, from, |dev, off, len| {
        out.push(Run {
            dev,
            off: off as usize,
            len,
        });
        Ok(())
    })?;
    Ok(out)
}

/// The bytes a page holds in one full layer's K or V region
/// (`cuda_snap.zig:110  fn chunk`).
#[must_use]
pub fn chunk(m: &ModelView<'_>) -> u64 {
    (cuda_pages::page_elems(&m.geo) * 2) as u64
}

/// K and V regions of the global owning layers
/// (`cuda_snap.zig:114  fn regions`).
#[must_use]
pub fn regions(m: &ModelView<'_>) -> usize {
    (cuda_pages::page_bytes(&m.geo, m.layers) / chunk(m)) as usize
}

/// The `j`th global owning layer (`cuda_snap.zig:118  fn fullLayer`).
///
/// # Panics
/// When `j` is not below the global owning layer count.
#[must_use]
pub fn full_layer(m: &ModelView<'_>, j: usize) -> usize {
    let mut n: usize = 0;
    for i in 0..cuda_pages::own_layers(&m.geo, m.layers) {
        if config::global(i) {
            if n == j {
                return i;
            }
            n += 1;
        }
    }
    unreachable!("global layer index out of range");
}

/// A full-cache region's row piece: region `r` is full layer `r / 2`'s K
/// (even) or V (odd) at page id `id` (`cuda_snap.zig:102  Piece.copy`'s
/// address).
#[must_use]
pub fn piece_at(m: &ModelView<'_>, region: usize, id: u32) -> u64 {
    let i = full_layer(m, region / 2);
    let base = if region % 2 == 0 { m.kc[i] } else { m.vc[i] };
    base.wrapping_add(u64::from(id) * chunk(m))
}

/// Pages a state at `at` (full layers from `from`) takes when its copied
/// rows are kept in pool pages (`cuda_snap.zig:128  pub fn blobPages`).
#[must_use]
pub fn blob_pages(m: &ModelView<'_>, at: usize, from: usize) -> usize {
    Blob::pages_for(copy_bytes(m, at, from), chunk(m), regions(m))
}

/// Bytes a state at `at` copies (`cuda_snap.zig:169  pub fn bytes`).
#[must_use]
pub fn bytes(m: &ModelView<'_>, at: usize) -> u64 {
    copy_bytes(m, at, 0)
}

/// Validate a save's position and return the kept-state metadata with its
/// copy plan (`cuda_snap.zig:143  pub fn saveShared`'s guards and each).
///
/// # Errors
/// [`SnapError::NotAtMark`] when `at` is zero or past the context,
/// [`SnapError::KeptPagesUnpaged`] when `from` is not a whole paged mark, or
/// [`each`]'s own refusals.
pub fn save_plan(
    m: &ModelView<'_>,
    slot: usize,
    at: u32,
    from: u32,
    blob: &[u32],
) -> Result<(Saved, Vec<Run>), SnapError> {
    if at == 0 || at as usize > m.context {
        return Err(SnapError::NotAtMark);
    }
    if from > at || (from > 0 && (!m.paged || from as usize % cuda_pages::TOKENS != 0)) {
        return Err(SnapError::KeptPagesUnpaged);
    }
    let saved = Saved {
        at,
        from,
        blob: blob.to_vec(),
        has_buf: blob.is_empty(),
        has_draft: false,
        images: false,
    };
    let plan = runs(m, slot, at as usize, from as usize)?;
    Ok((saved, plan))
}

/// Make `slot`'s caches hold `k`'s state, returning the copy plan
/// (`cuda_snap.zig:156  pub fn restore`).
///
/// # Errors
/// [`SnapError::PastContext`] when the state lies past the context, or
/// [`each`]'s own refusals.
pub fn restore_plan(m: &ModelView<'_>, slot: usize, k: &Saved) -> Result<Vec<Run>, SnapError> {
    if k.at as usize > m.context {
        return Err(SnapError::PastContext);
    }
    runs(m, slot, k.at as usize, k.from as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::UNIFIED12B;

    /// Mirrors `cuda_snap.zig:186` test "a state holds global layers'
    /// positions and each sliding ring's last window - 1, wrapped runs in
    /// order".
    #[test]
    fn a_state_holds_global_layers_positions_and_each_sliding_rings_last_window_minus_one() {
        let k = [1u64 << 30, 2 << 30, 3 << 30, 4 << 30, 5 << 30, 6 << 30];
        let v = [7u64 << 30, 8 << 30, 9 << 30, 10 << 30, 11 << 30, 12 << 30];
        let m = ModelView {
            geo: UNIFIED12B,
            layers: 6,
            context: 4096,
            paged: false,
            prompt_most: 512,
            kc: &k,
            vc: &v,
            ids: &[],
        };
        let at = 2000usize;
        let sb: usize = 8 * 256 * 2;
        let gb: usize = 512 * 2;
        assert_eq!(
            5 * 2 * 1023 * sb as u64 + 2 * at as u64 * gb as u64,
            bytes(&m, at)
        );
        let mut runs: Vec<Run> = Vec::new();
        each(&m, 1, at, 0, |dev, off, len| {
            runs.push(Run {
                dev,
                off: off as usize,
                len,
            });
            Ok(())
        })
        .unwrap();
        assert_eq!(5 * 2 * 2 + 2, runs.len());
        let ring = m.ring_rows();
        assert_eq!(ring, 1536);
        let r0 = runs[0];
        assert_eq!(
            Run {
                dev: (1u64 << 30) + ((ring + 977) * sb) as u64,
                off: 0,
                len: (ring - 977) * sb
            },
            r0
        );
        assert_eq!(
            Run {
                dev: (1u64 << 30) + (ring * sb) as u64,
                off: (ring - 977) * sb,
                len: 464 * sb
            },
            runs[1]
        );
        let last = runs[runs.len() - 1];
        assert_eq!(
            Run {
                dev: (12u64 << 30) + (4096 * gb) as u64,
                off: 2 * 5 * 1023 * sb + at * gb,
                len: at * gb,
            },
            last
        );
    }

    /// Mirrors `cuda_snap.zig:204` test "a solo model's wider ring holds the
    /// same window - 1 positions, unwrapped where the grid ring wraps".
    #[test]
    fn a_solo_models_wider_ring_holds_the_same_window_minus_one_positions() {
        let k = [1u64 << 30, 2 << 30, 3 << 30, 4 << 30, 5 << 30, 6 << 30];
        let v = [7u64 << 30, 8 << 30, 9 << 30, 10 << 30, 11 << 30, 12 << 30];
        let m = ModelView {
            geo: UNIFIED12B,
            layers: 6,
            context: 4096,
            paged: false,
            prompt_most: 2048,
            kc: &k,
            vc: &v,
            ids: &[],
        };
        let at = 2000usize;
        let sb: usize = 8 * 256 * 2;
        let gb: usize = 512 * 2;
        assert_eq!(
            5 * 2 * 1023 * sb as u64 + 2 * at as u64 * gb as u64,
            bytes(&m, at)
        );
        let mut runs: Vec<Run> = Vec::new();
        each(&m, 1, at, 0, |dev, off, len| {
            runs.push(Run {
                dev,
                off: off as usize,
                len,
            });
            Ok(())
        })
        .unwrap();
        assert_eq!(5 * 2 + 2, runs.len());
        assert_eq!(m.ring_rows(), 3072);
        assert_eq!(
            Run {
                dev: (1u64 << 30) + ((3072 + 977) * sb) as u64,
                off: 0,
                len: 1023 * sb
            },
            runs[0]
        );
    }

    /// Mirrors `cuda_snap.zig:228` test "a paged state takes a global layer's
    /// positions through the slot's pages, a run a page, in position order".
    #[test]
    fn a_paged_state_takes_a_global_layers_positions_through_the_slots_pages() {
        let k = [1u64 << 30, 2 << 30, 3 << 30, 4 << 30, 5 << 30, 6 << 30];
        let v = [7u64 << 30, 8 << 30, 9 << 30, 10 << 30, 11 << 30, 12 << 30];
        let ids = [0u32, 0, 0, 0, 7, 2, 9, 0];
        let m = ModelView {
            geo: UNIFIED12B,
            layers: 6,
            context: 4 * cuda_pages::TOKENS,
            paged: true,
            prompt_most: 512,
            kc: &k,
            vc: &v,
            ids: &ids,
        };
        let at = 2 * cuda_pages::TOKENS + 10;
        let gb: usize = 512 * 2;
        let runs = runs(&m, 1, at, 0).unwrap();
        assert_eq!(5 * 2 + 2 * 3, runs.len());
        let pt = cuda_pages::TOKENS;
        let kr = &runs[runs.len() - 6..][0..3];
        assert_eq!((6u64 << 30) + (7 * pt * gb) as u64, kr[0].dev);
        assert_eq!(pt * gb, kr[0].len);
        assert_eq!((6u64 << 30) + (2 * pt * gb) as u64, kr[1].dev);
        assert_eq!(kr[0].off + pt * gb, kr[1].off);
        assert_eq!(pt * gb, kr[1].len);
        assert_eq!((6u64 << 30) + (9 * pt * gb) as u64, kr[2].dev);
        assert_eq!(kr[0].off + 2 * pt * gb, kr[2].off);
        assert_eq!(10 * gb, kr[2].len);
        let last = runs[runs.len() - 1];
        assert_eq!(bytes(&m, at), (last.off + last.len) as u64);
    }

    /// Port-added: blob page counts and save/restore positions follow the
    /// upstream guards.
    #[test]
    fn blob_pages_save_and_restore_follow_the_state_guards() {
        let k = [1u64 << 30, 2 << 30, 3 << 30, 4 << 30, 5 << 30, 6 << 30];
        let v = [7u64 << 30, 8 << 30, 9 << 30, 10 << 30, 11 << 30, 12 << 30];
        let ids = [0u32, 0, 0, 0, 7, 2, 9, 0];
        let m = ModelView {
            geo: UNIFIED12B,
            layers: 6,
            context: 4 * cuda_pages::TOKENS,
            paged: true,
            prompt_most: 512,
            kc: &k,
            vc: &v,
            ids: &ids,
        };
        let rings = copy_bytes(&m, 2000, 2000);
        assert_eq!(rings, 2 * 5 * 1023 * 8 * 256 * 2);
        let page = (cuda_pages::TOKENS * 512 * 2 * 2) as u64;
        assert_eq!(chunk(&m), (cuda_pages::TOKENS * 512 * 2) as u64);
        assert_eq!(regions(&m), 2);
        assert_eq!(chunk(&m) * regions(&m) as u64, page);
        assert_eq!(
            blob_pages(&m, 2000, 0),
            copy_bytes(&m, 2000, 0).div_ceil(page) as usize
        );
        assert_eq!(full_layer(&m, 0), 5);
        assert_eq!(piece_at(&m, 0, 7), (6u64 << 30) + 7 * chunk(&m));
        assert_eq!(piece_at(&m, 1, 7), (12u64 << 30) + 7 * chunk(&m));

        assert_eq!(
            save_plan(&m, 1, 0, 0, &[]).unwrap_err(),
            SnapError::NotAtMark
        );
        assert_eq!(
            save_plan(&m, 1, (m.context + 1) as u32, 0, &[]).unwrap_err(),
            SnapError::NotAtMark
        );
        assert_eq!(
            save_plan(&m, 1, 600, 1, &[]).unwrap_err(),
            SnapError::KeptPagesUnpaged
        );
        let (saved, plan) = save_plan(&m, 1, 600, 0, &[]).unwrap();
        assert_eq!(saved.at, 600);
        assert!(saved.has_buf && saved.blob.is_empty());
        assert_eq!(
            copy_bytes(&m, 600, 0),
            plan.iter().map(|r| r.len as u64).sum::<u64>()
        );
        let restored = restore_plan(&m, 1, &saved).unwrap();
        assert_eq!(plan, restored);
        let mut past = saved.clone();
        past.at = (m.context + 1) as u32;
        assert_eq!(
            restore_plan(&m, 1, &past).unwrap_err(),
            SnapError::PastContext
        );
    }
}

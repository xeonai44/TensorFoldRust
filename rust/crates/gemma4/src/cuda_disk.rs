//! Gemma 4's kept states for the disk store: their layout and what they are
//! read under.
//!
//! Port of the host portions of `zig/src/families/gemma4/cuda_disk.zig` (145
//! lines): `probe_seed` `:13`, `parts` `:16`, `probed` `:36`, `whole` `:41`,
//! `drafts` `:45`, `context` `:49` and `facts` `:62`, with the two inline
//! walks `:90` and `:121` mirrored. Device `buffers`, `blank`, `save`, `drop`
//! and the `lanes` save/restore hooks stay unported gaps.

use tensorfold_core::wyhash::Wyhash;

use crate::config;
use crate::cuda_pages;
use crate::cuda_snap::{self, ModelView};

/// The probe seed for kept states
/// (`cuda_disk.zig:13  pub const probe_seed`).
pub const PROBE_SEED: u64 = 0x6734;

/// One cache part of a kept state: its bytes and, for a full cache, its row
/// (`cuda_disk.zig:72  const Piece`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Piece {
    pub bytes: u64,
    pub row: u32,
}

/// The drafter context kept beside a state: its bytes at a position
/// (`cuda_backend.zig:47  Keeper.bytes`, host half). Labelled adaptation:
/// upstream's `ctx`/`keep` callback pair becomes this host trait.
pub trait Keeper {
    fn bytes(&self, at: usize) -> u64;
}

/// Every owning layer, K then V, as `snap.each` lays them: a full cache's
/// rows from position 0, a ring's tail the state's own, then the keeper's
/// bytes when present (`cuda_disk.zig:16  pub fn parts`).
///
/// Labelled adaptation: returns the list instead of appending to an
/// ArrayList; the target is the host [`ModelView`] plus optional keeper.
#[must_use]
pub fn parts(m: &ModelView<'_>, at: u32, keeper: Option<&dyn Keeper>) -> Vec<Piece> {
    let mut out = Vec::new();
    for i in 0..cuda_pages::own_layers(&m.geo, m.layers) {
        for _ in 0..2 {
            let row = cuda_snap::row_bytes(m, i);
            if config::global(i) {
                out.push(Piece {
                    bytes: u64::from(at) * row as u64,
                    row: row as u32,
                });
            } else {
                out.push(Piece {
                    bytes: cuda_snap::tail(at as usize) as u64 * row as u64,
                    row: 0,
                });
            }
        }
    }
    if let Some(k) = keeper {
        out.push(Piece {
            bytes: k.bytes(at as usize),
            row: 0,
        });
    }
    out
}

/// The target's rows are all here: not in the store's pages, no image RAM
/// alone can tell (`cuda_disk.zig:36  pub fn probed`).
#[must_use]
pub fn probed(st: &cuda_snap::Saved) -> bool {
    st.from == 0 && st.blob.is_empty() && !st.images
}

/// A state with images, or without the context a drafter keeps with it,
/// stays off disk (`cuda_disk.zig:41  pub fn whole`). Labelled adaptation:
/// whether the target has a keeper is an explicit flag.
#[must_use]
pub fn whole(st: &cuda_snap::Saved, has_keeper: bool) -> bool {
    probed(st) && (!has_keeper || st.has_draft)
}

/// The probe hashes the target's rows; a drafter's checkpoint is in the key
/// (`cuda_disk.zig:45  pub fn drafts`).
#[must_use]
pub fn drafts() -> bool {
    false
}

/// The model's context window (`cuda_disk.zig:49  pub fn context`).
#[must_use]
pub fn context(m: &ModelView<'_>) -> usize {
    m.context
}

/// The KV form past what the probe shows: the layers' rows, a ring's keys,
/// pages or whole caches, a drafter's context (`cuda_disk.zig:62  pub fn
/// facts`). Labelled adaptation: the Wyhash stream hashes the same two u64s
/// per owning layer in native byte order.
#[must_use]
pub fn facts(m: &ModelView<'_>, has_keeper: bool) -> [u64; 5] {
    let mut h = Wyhash::init(PROBE_SEED);
    let layers = cuda_pages::own_layers(&m.geo, m.layers);
    for i in 0..layers {
        let values = [
            cuda_snap::row_bytes(m, i) as u64,
            if config::global(i) { 1 } else { 0 },
        ];
        for v in values {
            h.update(&v.to_ne_bytes());
        }
    }
    [
        layers as u64,
        h.final_(),
        config::WINDOW as u64,
        u64::from(m.paged),
        u64::from(has_keeper),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::UNIFIED12B;

    fn view<'a>(
        geo: config::Geometry,
        layers: usize,
        kc: &'a [u64],
        vc: &'a [u64],
    ) -> ModelView<'a> {
        ModelView {
            geo,
            layers,
            context: 4096,
            paged: false,
            prompt_most: 512,
            kc,
            vc,
            ids: &[],
        }
    }

    /// Mirrors `cuda_disk.zig:90` test "Gemma disk: the parts are snap.each's
    /// layers in its order, and a part's bytes are its copies'".
    #[test]
    fn gemma_disk_parts_are_snap_eachs_layers_in_its_order() {
        let k = [1u64 << 30, 2 << 30, 3 << 30, 4 << 30, 5 << 30, 6 << 30];
        let v = [7u64 << 30, 8 << 30, 9 << 30, 10 << 30, 11 << 30, 12 << 30];
        let m = view(UNIFIED12B, 6, &k, &v);
        for at in [1u32, 1023, 1024, 2000, 4000] {
            let list = parts(&m, at, None);
            let mut ends: Vec<u64> = Vec::new();
            let mut end: u64 = 0;
            for r in cuda_snap::runs(&m, 0, at as usize, 0).unwrap() {
                end += r.len as u64;
                ends.push(end);
            }
            let mut off: u64 = 0;
            for p in &list {
                off += p.bytes;
                assert!(ends.contains(&off), "part ends where a copy does");
            }
            assert_eq!(cuda_snap::bytes(&m, at as usize), off);
        }
    }

    struct Draft;

    impl Keeper for Draft {
        fn bytes(&self, at: usize) -> u64 {
            (at * 64) as u64
        }
    }

    /// Mirrors `cuda_disk.zig:121` test "Gemma disk: images and a missing
    /// drafter context stay off disk; a drafter or paging is another key".
    #[test]
    fn gemma_disk_images_and_a_missing_drafter_context_stay_off_disk() {
        let k = [0u64; 6];
        let m = view(UNIFIED12B, 6, &k, &k);
        let mut st = cuda_snap::Saved {
            at: 8,
            ..cuda_snap::Saved::default()
        };
        assert!(whole(&st, false));
        st.images = true;
        assert!(!whole(&st, false));
        st.images = false;
        let base = facts(&m, false);
        let draft = Draft;
        assert!(!whole(&st, true) && probed(&st));
        let list = parts(&m, 8, Some(&draft));
        assert_eq!(8 * 64, list[list.len() - 1].bytes);
        assert_ne!(base, facts(&m, true));
        let mut paged = view(UNIFIED12B, 6, &k, &k);
        paged.paged = true;
        assert_ne!(base, facts(&paged, false));
        assert_eq!(PROBE_SEED, 0x6734);
        assert!(!drafts());
        assert_eq!(4096, context(&paged));
    }
}

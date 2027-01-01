//! TF_GLM_GRAPHS' host keys: what moves a held verify-window graph in
//! place and what takes another one.
//!
//! Port of the host key half of `zig/src/families/glm/cuda_window_graph.zig`
//! (122 lines): `max_graphs` (`:10`), `Key`/`Key.init` (`:28`), `SharedKey`/
//! `SharedKey.init` (`:42`), `pass` (`:58`) and `sequence` (`:65`), plus the
//! `keyed_graph.Hash`/`slotOf` host hash they use (`cuda/keyed_graph.zig:7`,
//! `:25`) over core's ported `Wyhash`. `Graphs`' device caches and
//! `window`/`windows`/`Body` launches stay CUDA gaps.
//!
//! Labelled adaptations:
//! - The device `Forward`/`Rank`/`State` are represented by host views
//!   ([`ForwardView`], [`RankView`], [`StateView`], [`SegView`]) carrying
//!   only the fields `pass`/`sequence` read; `Mla` reuses the ported
//!   `cuda_dsa_block::Layer` so `sparse_rows` and the indexer `Geometry` are
//!   the existing host predicates. Device pointers are `u64` values.
//! - `key`/`shared_key` return `None` instead of trapping when there is no
//!   rank, `rows`/`slots` do not fit `u32`, segments and slots differ in
//!   length, or a layer's cache is missing; `chunks_for` input saturates and
//!   `pk_rows - 2` saturates at zero.
//! - The hash is an explicit little-endian 8-byte `Wyhash` stream matching
//!   `std.hash.Wyhash`; no `unsafe`.

use tensorfold_core::wyhash::Wyhash;

use crate::cuda_dsa_block::{self, Caches, Layer as MlaLayer};
use crate::cuda_latent;
use crate::cuda_sparse;

/// Graphs a cache holds at most.
///
/// Upstream: `cuda_window_graph.zig:10  pub const max_graphs = 128`.
pub const MAX_GRAPHS: usize = 128;

/// A layer's mixer as `sequence` reads it: KDA skips, MLA hashes its cache.
#[derive(Clone, Debug, PartialEq)]
pub enum Mixer {
    Kda,
    Mla(Box<MlaLayer>),
}

/// One loaded layer's host view.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerView {
    pub mixer: Mixer,
}

/// A sequence's host state fields `sequence` hashes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateView {
    /// Identity of the sequence state (`@intFromPtr(st)` upstream).
    pub addr: u64,
    pub capacity: usize,
    pub pos: usize,
    pub pos_dev: u64,
    pub conv: u64,
    pub rec: u64,
    pub proj: u64,
    pub save_k: u64,
    pub save_v: u64,
    pub save_g: u64,
    pub save_b: u64,
    pub table: u64,
    pub base: usize,
    /// One bit per KDA state half (`[]u1` upstream; each entry 0 or 1).
    pub cur: Vec<u8>,
    pub caches: Vec<Caches>,
}

/// One stream's rows of a shared window.
#[derive(Clone, Copy, Debug)]
pub struct SegView<'a> {
    pub st: &'a StateView,
    pub row0: usize,
    pub rows: usize,
}

/// One rank of the forward host view.
#[derive(Clone, Copy, Debug)]
pub struct RankView<'a> {
    pub layers: &'a [LayerView],
    pub nch: usize,
    pub st: &'a StateView,
    pub b: u64,
    pub segs: &'a [SegView<'a>],
}

/// The forward's host fields `pass` reads.
#[derive(Clone, Copy, Debug)]
pub struct ForwardView<'a> {
    pub kda_wide: bool,
    pub split: bool,
    pub ring: bool,
    /// `@backingInt(std.meta.activeTag(exchange))`: `local` is 0, `nccl` 1.
    pub exchange_tag: u64,
    pub ranks: &'a [RankView<'a>],
}

/// A verify window's pass on one rank: `rows` rows of the stream in `slot`,
/// then the hashes of everything else.
///
/// Upstream: `cuda_window_graph.zig:28  pub const Key`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub rows: u32,
    pub slot: u32,
    pub shape: u64,
    pub moving: u64,
}

/// Several streams' windows in one pass: each segment's slot, place and rows,
/// then its sequence.
///
/// Upstream: `cuda_window_graph.zig:42  pub const SharedKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedKey {
    pub lanes: u32,
    pub rows: u32,
    pub shape: u64,
    pub moving: u64,
}

/// The two `Wyhash` streams of `cuda/keyed_graph.zig:7  pub const Hash`.
struct KeyedHash {
    shape: Wyhash,
    moving: Wyhash,
}

impl KeyedHash {
    fn new() -> KeyedHash {
        KeyedHash {
            shape: Wyhash::init(0),
            moving: Wyhash::init(0),
        }
    }

    fn fixed(&mut self, v: u64) {
        self.shape.update(&v.to_le_bytes());
    }

    fn values(&mut self, vs: &[u64]) {
        for &v in vs {
            self.moving.update(&v.to_le_bytes());
            self.fixed(u64::from(v != 0));
        }
    }
}

/// Upstream: `cuda/keyed_graph.zig:25  pub fn slotOf` for [`Key`].
#[must_use]
pub fn slot_of(key: Key) -> Key {
    Key { moving: 0, ..key }
}

/// Upstream: `cuda/keyed_graph.zig:25  pub fn slotOf` for [`SharedKey`].
#[must_use]
pub fn slot_of_shared(key: SharedKey) -> SharedKey {
    SharedKey { moving: 0, ..key }
}

/// The pass's own host values: its settings, its exchange and its buffers.
///
/// Upstream: `cuda_window_graph.zig:58  fn pass`.
fn pass(f: &ForwardView<'_>, b: u64) -> KeyedHash {
    let mut h = KeyedHash::new();
    h.fixed(u64::from(f.kda_wide));
    h.fixed(u64::from(f.split));
    h.fixed(u64::from(f.ring));
    h.fixed(f.exchange_tag);
    h.values(&[b]);
    h
}

/// A sequence's host values for `rows` rows: buffers, KDA state halves,
/// 512-key chunks, each latent layer's branches.
///
/// Upstream: `cuda_window_graph.zig:65  fn sequence`.
fn sequence(h: &mut KeyedHash, r: &RankView<'_>, st: &StateView, rows: usize) {
    h.values(&[
        st.addr,
        st.pos_dev,
        st.conv,
        st.rec,
        st.proj,
        st.save_k,
        st.save_v,
        st.save_g,
        st.save_b,
        st.table,
        st.base as u64,
        st.capacity as u64,
    ]);
    for &half in &st.cur {
        h.fixed(u64::from(half != 0));
    }
    let chunks = cuda_latent::chunks_for(st.pos.saturating_add(rows)).min(r.nch);
    h.values(&[chunks as u64]);
    let mut di: usize = 0;
    for l in r.layers {
        let Mixer::Mla(a) = &l.mixer else {
            continue;
        };
        let Some(c) = st.caches.get(di) else {
            break;
        };
        di += 1;
        h.values(&[
            c.lc,
            c.ls,
            c.ik,
            c.ig,
            c.pk,
            c.pk_rows as u64,
            c.pt,
            c.ps,
            c.pks,
        ]);
        h.fixed(u64::from(st.pos < a.dense_limit));
        let scored = cuda_dsa_block::sparse_rows(a, st.pos, rows);
        h.fixed(u64::from(scored));
        if !scored {
            continue;
        }
        let g = a.index.geom;
        let np_max = cuda_sparse::pool_bucket(st.pos, rows, c.pk_rows.saturating_sub(2), g);
        h.fixed(np_max as u64);
        let columns = cuda_sparse::score_columns(st.pos, rows, np_max, g).div_ceil(64);
        h.values(&[columns as u64]);
    }
}

/// `Key.init`: a verify window of `rows` rows in `slot` on `f`'s first rank.
///
/// Upstream: `cuda_window_graph.zig:33  Key.init`.
#[must_use]
pub fn key(f: &ForwardView<'_>, slot: u32, rows: usize) -> Option<Key> {
    let r = f.ranks.first()?;
    let rows_u32 = u32::try_from(rows).ok()?;
    let mut h = pass(f, r.b);
    sequence(&mut h, r, r.st, rows);
    Some(Key {
        rows: rows_u32,
        slot,
        shape: h.shape.final_(),
        moving: h.moving.final_(),
    })
}

/// `SharedKey.init`: several streams' windows in one pass, each segment's
/// slot, place and rows then its sequence.
///
/// Upstream: `cuda_window_graph.zig:47  SharedKey.init`.
#[must_use]
pub fn shared_key(f: &ForwardView<'_>, slots: &[u32], rows: usize) -> Option<SharedKey> {
    let r = f.ranks.first()?;
    if r.segs.len() != slots.len() {
        return None;
    }
    let lanes = u32::try_from(slots.len()).ok()?;
    let rows_u32 = u32::try_from(rows).ok()?;
    let mut h = pass(f, r.b);
    for (g, &slot) in r.segs.iter().zip(slots.iter()) {
        h.fixed(u64::from(slot));
        h.fixed(g.row0 as u64);
        h.fixed(g.rows as u64);
        sequence(&mut h, r, g.st, g.rows);
    }
    Some(SharedKey {
        lanes,
        rows: rows_u32,
        shape: h.shape.final_(),
        moving: h.moving.final_(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_sparse::{self, Geometry};

    const DENSE_LIMIT: usize = 2048;

    /// A model of one KDA layer then one latent layer, as `Key.init` reads it.
    fn model_init() -> Vec<LayerView> {
        let mla = MlaLayer {
            dense_limit: DENSE_LIMIT,
            ..MlaLayer::default()
        };
        vec![
            LayerView { mixer: Mixer::Kda },
            LayerView {
                mixer: Mixer::Mla(Box::new(mla)),
            },
        ]
    }

    /// A sequence at `pos` whose buffers start at `base` (another sequence:
    /// another base); mirrors `cuda_window_graph_test.zig:38  Seq.init`.
    fn seq_init(base: u64, pos: usize) -> StateView {
        StateView {
            addr: base,
            capacity: 32768,
            pos,
            pos_dev: base + 0x10,
            conv: base + 0x20,
            rec: base + 0x30,
            proj: base + 0x40,
            save_k: base + 0x50,
            save_v: base + 0x60,
            save_g: base + 0x70,
            save_b: base + 0x80,
            table: 0,
            base: 0,
            cur: vec![0],
            caches: vec![Caches {
                lc: base + 0x100,
                ik: base + 0x200,
                ig: base + 0x300,
                pk: base + 0x400,
                pk_rows: 16386,
                ..Caches::default()
            }],
        }
    }

    fn key_of(m: &[LayerView], s: &StateView, slot: u32, rows: usize) -> Key {
        let ranks = [RankView {
            layers: m,
            nch: 64,
            st: s,
            b: 0x1000,
            segs: &[],
        }];
        let f = ForwardView {
            kda_wide: true,
            split: true,
            ring: false,
            exchange_tag: 0,
            ranks: &ranks,
        };
        key(&f, slot, rows).unwrap()
    }

    fn shared_at(m: &[LayerView], segs: &[SegView<'_>], slots: &[u32], rows: usize) -> SharedKey {
        let ranks = [RankView {
            layers: m,
            nch: 64,
            st: segs[0].st,
            b: 0x1000,
            segs,
        }];
        let f = ForwardView {
            kda_wide: true,
            split: true,
            ring: false,
            exchange_tag: 0,
            ranks: &ranks,
        };
        shared_key(&f, slots, rows).unwrap()
    }

    fn same_slot(a: Key, b: Key) -> bool {
        slot_of(a) == slot_of(b)
    }

    /// Mirrored: `cuda_window_graph_test.zig:66` `test "GLM graphs: the next
    /// tokens replay, a chunk or score grid moves the graph in place"`.
    #[test]
    fn the_next_tokens_replay_a_chunk_or_score_grid_moves_the_graph_in_place() {
        let m = model_init();
        let mut s = seq_init(0x10000, 100);
        let at100 = key_of(&m, &s, 0, 3);
        s.pos = 101;
        assert_eq!(at100, key_of(&m, &s, 0, 3));
        s.pos = 509; // rows 509-511: one 512-key chunk
        let before = key_of(&m, &s, 0, 3);
        s.pos = 510; // rows 510-512: a second
        let past = key_of(&m, &s, 0, 3);
        assert_ne!(before, past);
        assert!(same_slot(before, past));
        s.pos = 9000;
        let sparse = key_of(&m, &s, 0, 3);
        s.pos = 9000 + 256; // another score grid size, the same kernels
        let later = key_of(&m, &s, 0, 3);
        assert_ne!(sparse, later);
        assert!(same_slot(sparse, later));
    }

    /// Mirrored: `cuda_window_graph_test.zig:88` `test "GLM graphs: a KDA
    /// half, the sparse branch, rows or a stream take another graph"`.
    #[test]
    fn a_kda_half_the_sparse_branch_rows_or_a_stream_take_another_graph() {
        let m = model_init();
        let mut s = seq_init(0x10000, 100);
        let base = key_of(&m, &s, 0, 3);
        s.cur[0] = 1;
        assert!(!same_slot(base, key_of(&m, &s, 0, 3)));
        s.cur[0] = 0;
        s.pos = DENSE_LIMIT - 2; // its last row past the dense limit
        assert!(!same_slot(base, key_of(&m, &s, 0, 3)));
        s.pos = 100;
        assert!(!same_slot(base, key_of(&m, &s, 0, 4)));
        assert!(!same_slot(base, key_of(&m, &s, 1, 3)));
        let other = seq_init(0x90000, 100);
        let next = key_of(&m, &other, 0, 3);
        assert_ne!(base, next);
        assert!(same_slot(base, next));
    }

    /// Mirrored: `cuda_window_graph_test.zig:109` `test "GLM graphs: a shared
    /// window's key follows its segments' order and rows"`.
    #[test]
    fn a_shared_windows_key_follows_its_segments_order_and_rows() {
        let m = model_init();
        let a = seq_init(0x10000, 100);
        let mut b = seq_init(0x90000, 700);
        let k = {
            let segs = [
                SegView {
                    st: &a,
                    row0: 0,
                    rows: 2,
                },
                SegView {
                    st: &b,
                    row0: 2,
                    rows: 3,
                },
            ];
            let swapped = [
                SegView {
                    st: &b,
                    row0: 0,
                    rows: 3,
                },
                SegView {
                    st: &a,
                    row0: 3,
                    rows: 2,
                },
            ];
            let k = shared_at(&m, &segs, &[0, 1], 5);
            assert_eq!(k, shared_at(&m, &segs, &[0, 1], 5));
            assert_ne!(
                slot_of_shared(k),
                slot_of_shared(shared_at(&m, &swapped, &[1, 0], 5))
            );
            k
        };
        b.pos = 1100; // the second stream past a chunk: in place
        let segs = [
            SegView {
                st: &a,
                row0: 0,
                rows: 2,
            },
            SegView {
                st: &b,
                row0: 2,
                rows: 3,
            },
        ];
        let moved = shared_at(&m, &segs, &[0, 1], 5);
        assert_ne!(k, moved);
        assert!(slot_of_shared(k) == slot_of_shared(moved));
    }

    /// Mirrored: `cuda_window_graph_test.zig:140` `test "GLM graphs: eager
    /// index geometry determines the pool bucket and score grid"`.
    #[test]
    fn eager_index_geometry_determines_the_pool_bucket_and_score_grid() {
        let mut m = model_init();
        let s = seq_init(0x10000, 5000);
        let pooled = key_of(&m, &s, 0, 3);
        let np_max = s.caches[0].pk_rows - 2;
        assert_eq!(
            2048,
            cuda_sparse::pool_bucket(5000, 3, np_max, Geometry::default())
        );
        if let Mixer::Mla(l) = &mut m[1].mixer {
            l.index.geom.pool = 1;
        }
        assert_eq!(
            8192,
            cuda_sparse::pool_bucket(
                5000,
                3,
                np_max,
                Geometry {
                    pool: 1,
                    ..Geometry::default()
                }
            )
        );
        let unpooled = key_of(&m, &s, 0, 3);
        assert!(!same_slot(pooled, unpooled));
        if let Mixer::Mla(l) = &mut m[1].mixer {
            l.index.geom = Geometry::default();
        }
        let bucket = cuda_sparse::pool_bucket(5000, 3, np_max, Geometry::default());
        assert_eq!(
            1250,
            cuda_sparse::score_columns(5000, 3, bucket, Geometry::default())
        );
        if let Mixer::Mla(l) = &mut m[1].mixer {
            l.index.geom.topk = 1536;
        }
        let topk = Geometry {
            topk: 1536,
            ..Geometry::default()
        };
        assert_eq!(bucket, cuda_sparse::pool_bucket(5000, 3, np_max, topk));
        assert_eq!(1536, cuda_sparse::score_columns(5000, 3, bucket, topk));
        let wider = key_of(&m, &s, 0, 3);
        assert!(same_slot(pooled, wider));
        assert_ne!(pooled, wider);
    }

    /// Port-added: safe refusals for an empty rank list, mismatched slots and
    /// segment lengths, and a state with no cache for its MLA layer.
    #[test]
    fn port_added_safe_refusals_and_missing_cache_do_not_trap() {
        let m = model_init();
        let s = seq_init(0x10000, 100);
        let empty: &[RankView<'_>] = &[];
        let no_ranks = ForwardView {
            kda_wide: true,
            split: true,
            ring: false,
            exchange_tag: 0,
            ranks: empty,
        };
        assert_eq!(key(&no_ranks, 0, 3), None);
        assert_eq!(shared_key(&no_ranks, &[0], 3), None);

        let segs = [SegView {
            st: &s,
            row0: 0,
            rows: 2,
        }];
        let ranks = [RankView {
            layers: &m,
            nch: 64,
            st: &s,
            b: 0x1000,
            segs: &segs,
        }];
        let f = ForwardView {
            kda_wide: true,
            split: true,
            ring: false,
            exchange_tag: 0,
            ranks: &ranks,
        };
        assert_eq!(shared_key(&f, &[], 2), None);
        assert_eq!(shared_key(&f, &[0, 1], 2), None);

        let mut missing = seq_init(0x10000, 100);
        missing.caches.clear();
        let ranks = [RankView {
            layers: &m,
            nch: 64,
            st: &missing,
            b: 0x1000,
            segs: &[],
        }];
        let f = ForwardView {
            kda_wide: true,
            split: true,
            ring: false,
            exchange_tag: 0,
            ranks: &ranks,
        };
        let k = key(&f, 0, 3).unwrap();
        assert_eq!(k.rows, 3);
        assert_eq!(k.slot, 0);

        let mut short_cache = seq_init(0x10000, 100);
        short_cache.caches[0].pk_rows = 1;
        short_cache.pos = DENSE_LIMIT + 10;
        let ranks = [RankView {
            layers: &m,
            nch: 64,
            st: &short_cache,
            b: 0x1000,
            segs: &[],
        }];
        let f = ForwardView {
            kda_wide: true,
            split: true,
            ring: false,
            exchange_tag: 0,
            ranks: &ranks,
        };
        assert!(key(&f, 0, 3).is_some());
    }
}

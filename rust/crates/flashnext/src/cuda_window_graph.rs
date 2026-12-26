//! Drafted windows' passes (one GPU), the draft head's pieces and rollback
//! replays (any rank) as CUDA graphs.
//!
//! Port of the host-side graph-key surface of
//! `zig/src/families/flashnext/cuda_window_graph.zig` (lines 1-330):
//! `Geometry`, the two-hash `Hash`, and the `HeadKey`/`HeadManyKey`/
//! `RollbackKey` key layouts with `slotOf`. The `Cache`/`Graphs` CUDA capture,
//! update, launch and destroy paths stay device-bound gaps.

use std::sync::atomic::{AtomicU64, Ordering};

use tensorfold_core::wyhash::Wyhash;

use crate::cuda_prompt_wt::{
    DENSE_KEYS, INDEX_RATIO, INDEX_TOP, LAYERS, LINEAR_N,
};

/// Graphs a cache holds at most; past it the cache starts over.
///
/// Upstream: `cuda_window_graph.zig:10  const max_graphs`.
pub const MAX_GRAPHS: usize = 128;

static GENS: AtomicU64 = AtomicU64::new(1);

/// A sequence's or a draft's own number for the keys: a freed one's graphs
/// never match a new one at its addresses.
///
/// Upstream: `cuda_window_graph.zig:15  pub fn nextGen`.
pub fn next_gen() -> u64 {
    GENS.fetch_add(1, Ordering::Relaxed)
}

/// `attnRows`' host values for rows ending at `ends` in a `cap`-token cache:
/// dense chunks, the score grid (0: none).
///
/// Upstream: `cuda_window_graph.zig:31  pub const Geometry`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Geometry {
    pub chunks: u32,
    pub score_grid: u32,
}

impl Geometry {
    /// Upstream: `cuda_window_graph.zig:35  pub fn at`.
    #[must_use]
    pub fn at(ends: usize, cap: usize) -> Geometry {
        let ratio = INDEX_RATIO;
        let nb = crate::cuda_scratch_sizes::score_stride(cap);
        let scored = ends / ratio > INDEX_TOP;
        Geometry {
            chunks: ends.min(DENSE_KEYS).div_ceil(512) as u32,
            score_grid: if scored {
                nb.min(ends.div_ceil(ratio)).div_ceil(64) as u32
            } else {
                0
            },
        }
    }
}

/// A key's two hashes: `shape` decides which kernels launch (the graph's
/// slot), `moving` holds every other host value.
///
/// Upstream: `cuda_window_graph.zig:48  const Hash`.
struct Hash {
    shape: Wyhash,
    moving: Wyhash,
}

impl Hash {
    fn new() -> Hash {
        Hash {
            shape: Wyhash::init(0),
            moving: Wyhash::init(0),
        }
    }

    fn fixed(&mut self, v: u64) {
        self.shape.update(&v.to_le_bytes());
    }

    /// Values a held graph takes in place (buffers, lengths, the sequence's
    /// number); whether each is 0 stays a shape.
    ///
    /// Upstream: `cuda_window_graph.zig:55  fn values`.
    fn values(&mut self, vs: &[u64]) {
        for &v in vs {
            self.moving.update(&v.to_le_bytes());
            self.fixed(u64::from(v != 0));
        }
    }

    /// The length's host values: the score grid on or off launches other
    /// kernels, its size and the chunks do not.
    ///
    /// Upstream: `cuda_window_graph.zig:63  fn geometry`.
    fn geometry(&mut self, g: Geometry) {
        self.values(&[u64::from(g.chunks), u64::from(g.score_grid)]);
    }

    /// Upstream: `cuda_window_graph.zig:68  fn keep`.
    fn keep(&mut self, k: Option<&Keep>) {
        let Some(kept) = k else {
            return self.fixed(0);
        };
        self.fixed(1);
        let mut words = Vec::with_capacity(LAYERS * KeepLayer::WORDS + HcKeep::WORDS);
        for layer in &kept.layers {
            layer.words(&mut words);
        }
        kept.mixer.words(&mut words);
        for v in words {
            self.values(&[v]);
        }
    }
}

/// A kept hyper-connection's five device addresses (`HcKeep`).
///
/// Upstream: `cuda_batch_state.zig:87  pub const HcKeep`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HcKeep {
    pub h: u64,
    pub normed: u64,
    pub v: u64,
    pub up: u64,
    pub inject: u64,
}

impl HcKeep {
    const WORDS: usize = 5;

    fn words(self, out: &mut Vec<u64>) {
        out.extend_from_slice(&[self.h, self.normed, self.v, self.up, self.inject]);
    }
}

/// A layer's kept tensors, row strides their own widths; 0 leaves one out.
///
/// Upstream: `cuda_batch_state.zig:90  pub const LayerKeep`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeepLayer {
    pub proj: u64,
    pub hist: u64,
    pub state_out: u64,
    pub log: u64,
    pub log_ctl: u64,
    pub attn_hc: HcKeep,
    pub mlp_hc: HcKeep,
    pub mix_branch: u64,
    pub moe_branch: u64,
    pub moe_x: u64,
    pub moe_ids: u64,
    pub moe_wts: u64,
    pub pq: u64,
    pub pk: u64,
    pub pv: u64,
    pub gated: u64,
}

impl KeepLayer {
    const WORDS: usize = 24;

    fn words(self, out: &mut Vec<u64>) {
        out.extend_from_slice(&[
            self.proj,
            self.hist,
            self.state_out,
            self.log,
            self.log_ctl,
        ]);
        self.attn_hc.words(out);
        self.mlp_hc.words(out);
        out.extend_from_slice(&[
            self.mix_branch,
            self.moe_branch,
            self.moe_x,
            self.moe_ids,
            self.moe_wts,
            self.pq,
            self.pk,
            self.pv,
            self.gated,
        ]);
    }
}

/// What a pass keeps: a drafted window's rollback or a training pass's
/// tensors with the final mixer's.
///
/// Upstream: `cuda_batch_state.zig:116  pub const Keep`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Keep {
    pub layers: [KeepLayer; LAYERS],
    pub mixer: HcKeep,
}

impl Default for Keep {
    fn default() -> Keep {
        Keep {
            layers: [KeepLayer::default(); LAYERS],
            mixer: HcKeep::default(),
        }
    }
}

/// A device address as the keys read it (`cuda.DeviceBuffer.ptr`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Buffer {
    pub ptr: u64,
}

/// A sequence's cache page table as `pieces`/keys read it
/// (`cuda_glue.zig:31  pub const Pg`, an extern struct).
///
/// Upstream: `cuda_glue.zig:31  pub const Pg`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pg {
    pub pt: u64,
    pub ps: i64,
    pub ptok: i32,
}

/// A sequence's view needed by the rollback key (`cuda_prompt.Seq`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SeqView {
    pub generation: u64,
    pub cap: usize,
    pub conv: Vec<Buffer>,
    pub state: Vec<Buffer>,
    pub kc: Vec<Buffer>,
    pub vc: Vec<Buffer>,
    pub ikc: Vec<Buffer>,
    pub pooled: Vec<Buffer>,
    pub tail: Buffer,
    pub pg: Pg,
}

/// A draft's view needed by the head and rollback keys
/// (`cuda_mtp_draft.Draft`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftView {
    pub generation: u64,
    pub len: usize,
    pub cap: usize,
    pub kc: Buffer,
    pub out: Buffer,
    pub dlogits: Buffer,
    pub saved: Buffer,
    pub keep: Keep,
}

impl Default for DraftView {
    fn default() -> DraftView {
        DraftView {
            generation: 1,
            len: 9000,
            cap: 262144,
            kc: Buffer { ptr: 0x1000_0000 },
            out: Buffer { ptr: 0x2000_0000 },
            dlogits: Buffer { ptr: 0x2100_0000 },
            saved: Buffer { ptr: 0x2200_0000 },
            keep: Keep::default(),
        }
    }
}

/// The scratch fields the keys read (`cuda_batch_state.Scratch`).
///
/// Upstream: `cuda_batch_state.zig:243  pub const Scratch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub h: u64,
    pub cap: usize,
}

/// One piece of the draft head's pass (`forwardHead`): its rows, whether it
/// is the last and scores, then its buffers.
///
/// Upstream: `cuda_window_graph.zig:143  pub const HeadKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadKey {
    pub rows: u32,
    pub last: bool,
    pub scores: bool,
    pub shape: u64,
    pub moving: u64,
}

impl HeadKey {
    /// Upstream: `cuda_window_graph.zig:148  pub fn init`.
    #[must_use]
    pub fn new(
        d: &DraftView,
        rows: usize,
        last: bool,
        scores: bool,
        input: u64,
        s: &Scratch,
        score_rows: u64,
    ) -> HeadKey {
        let mut h = Hash::new();
        h.geometry(Geometry::at(d.len + rows, d.cap));
        h.values(&[
            d.generation,
            d.cap as u64,
            d.kc.ptr,
            input,
            d.out.ptr,
            d.dlogits.ptr,
            s.h,
            s.cap as u64,
            score_rows,
        ]);
        HeadKey {
            rows: rows as u32,
            last,
            scores,
            shape: h.shape.final_(),
            moving: h.moving.final_(),
        }
    }
}

/// A group of streams' draft-head pieces in one pass (`Ops.headGroup`): each
/// lane's rows, then its buffers.
///
/// Upstream: `cuda_window_graph.zig:182  pub const HeadManyKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadManyKey {
    pub lanes: u32,
    pub rows: u32,
    pub scores: bool,
    pub shape: u64,
    pub moving: u64,
}

impl HeadManyKey {
    /// Upstream: `cuda_window_graph.zig:188  pub fn init`.
    #[must_use]
    pub fn new(
        ds: &[&DraftView],
        nexts: &[&[u32]],
        inputs: &[u64],
        total: usize,
        scores: bool,
        s: &Scratch,
        score_rows: u64,
    ) -> HeadManyKey {
        let mut h = Hash::new();
        for ((d, nx), &input) in ds.iter().zip(nexts).zip(inputs) {
            h.fixed(nx.len() as u64);
            h.geometry(Geometry::at(d.len + nx.len(), d.cap));
            h.values(&[
                d.generation,
                d.kc.ptr,
                d.cap as u64,
                input,
                d.out.ptr,
                d.dlogits.ptr,
            ]);
        }
        h.values(&[s.h, s.cap as u64, score_rows]);
        HeadManyKey {
            lanes: ds.len() as u32,
            rows: total as u32,
            scores,
            shape: h.shape.final_(),
            moving: h.moving.final_(),
        }
    }
}

/// A partial keep's replay over the DeltaNet layers (`Ops.rollback`): rows
/// kept, then every buffer it touches.
///
/// Upstream: `cuda_window_graph.zig:204  pub const RollbackKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RollbackKey {
    pub keep: u32,
    pub shape: u64,
    pub moving: u64,
}

impl RollbackKey {
    /// Upstream: `cuda_window_graph.zig:209  pub fn init`.
    #[must_use]
    pub fn new(seq: &SeqView, d: &DraftView, keep: usize, s: &Scratch) -> RollbackKey {
        let mut h = Hash::new();
        h.values(&[
            seq.generation,
            d.generation,
            seq.tail.ptr,
            d.saved.ptr,
            s.h,
            s.cap as u64,
        ]);
        for b in &seq.conv {
            h.values(&[b.ptr]);
        }
        for b in &seq.state {
            h.values(&[b.ptr]);
        }
        h.keep(Some(&d.keep));
        RollbackKey {
            keep: keep as u32,
            shape: h.shape.final_(),
            moving: h.moving.final_(),
        }
    }
}

/// A key without what moves between runs of one held graph (`moving`): the
/// graph's slot.
///
/// Upstream: `cuda_window_graph.zig:224  pub fn slotOf`.
pub trait KeySlot: Clone {
    fn without_moving(&self) -> Self;
}

impl KeySlot for HeadKey {
    fn without_moving(&self) -> HeadKey {
        HeadKey { moving: 0, ..*self }
    }
}

impl KeySlot for HeadManyKey {
    fn without_moving(&self) -> HeadManyKey {
        HeadManyKey { moving: 0, ..*self }
    }
}

impl KeySlot for RollbackKey {
    fn without_moving(&self) -> RollbackKey {
        RollbackKey { moving: 0, ..*self }
    }
}

/// The graph's slot: the key with `moving` cleared.
///
/// Upstream: `cuda_window_graph.zig:224  pub fn slotOf`.
#[must_use]
pub fn slot_of<K: KeySlot>(key: &K) -> K {
    key.without_moving()
}

// The port's `SeqView` carries the fields the key tests read; assert the
// upstream's fixed widths stay aligned with the constants they hash.
const _: () = assert!(LINEAR_N == 36 && LAYERS == 48);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_prompt_wt::LINEAR_N;

    fn scratch() -> Scratch {
        Scratch { h: 0x5000_0000, cap: 64 }
    }

    fn head_key(
        d: DraftView,
        rows: usize,
        last: bool,
        scores: bool,
        input: u64,
        s: Scratch,
        score_rows: u64,
    ) -> HeadKey {
        HeadKey::new(&d, rows, last, scores, input, &s, score_rows)
    }

    fn expect_moved<K: PartialEq + std::fmt::Debug + KeySlot>(base: &K, k: K) {
        assert_ne!(base, &k);
        assert_eq!(slot_of(base), slot_of(&k));
    }

    /// Upstream: `cuda_mtp_graphs_test.zig:255  test "rank graphs: a head piece's key holds every host value its kernels take"`.
    #[test]
    fn a_head_pieces_key_holds_every_host_value_its_kernels_take() {
        let d = DraftView::default();
        let s = scratch();
        let base = head_key(d.clone(), 3, true, true, 0x3000_0000, s, 0x6000_0000);
        let mut other_s = s;
        other_s.h += 0x100;
        let mut cap_s = s;
        cap_s.cap += 1;
        let mut gen2 = d.clone();
        gen2.generation = 2;
        let mut cap2 = d.clone();
        cap2.cap = 131072;
        let mut kc2 = d.clone();
        kc2.kc.ptr = 0x1000_0100;
        let mut out2 = d.clone();
        out2.out.ptr = 0x2000_0100;
        let mut dlogits2 = d.clone();
        dlogits2.dlogits.ptr = 0x2100_0100;
        let mut len2 = d.clone();
        len2.len = 9000 + 256;
        let moved = [
            head_key(gen2, 3, true, true, 0x3000_0000, s, 0x6000_0000),
            head_key(cap2, 3, true, true, 0x3000_0000, s, 0x6000_0000),
            head_key(kc2, 3, true, true, 0x3000_0000, s, 0x6000_0000),
            head_key(out2, 3, true, true, 0x3000_0000, s, 0x6000_0000),
            head_key(dlogits2, 3, true, true, 0x3000_0000, s, 0x6000_0000),
            head_key(d.clone(), 3, true, true, 0x3000_0100, s, 0x6000_0000),
            head_key(d.clone(), 3, true, true, 0x3000_0000, other_s, 0x6000_0000),
            head_key(d.clone(), 3, true, true, 0x3000_0000, cap_s, 0x6000_0000),
            head_key(d.clone(), 3, true, true, 0x3000_0000, s, 0x6000_0100),
            head_key(len2, 3, true, true, 0x3000_0000, s, 0x6000_0000),
        ];
        for k in moved {
            expect_moved(&base, k);
        }
        // below the scored length the dense chunks move with it
        let mut short_d = d.clone();
        short_d.len = 1000;
        let short = head_key(short_d.clone(), 3, true, true, 0x3000_0000, s, 0x6000_0000);
        let mut long_d = d.clone();
        long_d.len = 1600;
        expect_moved(
            &short,
            head_key(long_d, 3, true, true, 0x3000_0000, s, 0x6000_0000),
        );
        let slots = [
            short,
            head_key(d.clone(), 4, true, true, 0x3000_0000, s, 0x6000_0000),
            head_key(d.clone(), 3, false, true, 0x3000_0000, s, 0x6000_0000),
            head_key(d.clone(), 3, true, false, 0x3000_0000, s, 0x6000_0000),
        ];
        for k in slots {
            assert_ne!(slot_of(&base), slot_of(&k));
        }
    }

    fn many_key(
        ds: &[&DraftView],
        nexts: &[&[u32]],
        rows: &[u64],
        scores: bool,
        s: Scratch,
        score_rows: u64,
    ) -> HeadManyKey {
        let total: usize = nexts.iter().map(|nx| nx.len()).sum();
        HeadManyKey::new(ds, nexts, rows, total, scores, &s, score_rows)
    }

    /// Upstream: `cuda_mtp_graphs_test.zig:292  test "rank graphs: a head group's key holds every lane's host values"`.
    #[test]
    fn a_head_groups_key_holds_every_lanes_host_values() {
        let s = scratch();
        let a = DraftView { generation: 1, ..DraftView::default() };
        let mut b = DraftView {
            generation: 2,
            kc: Buffer { ptr: 0x1100_0000 },
            out: Buffer { ptr: 0x2300_0000 },
            dlogits: Buffer { ptr: 0x2400_0000 },
            ..DraftView::default()
        };
        b.saved.ptr = 0x2200_0000;
        let nexts: [&[u32]; 2] = [&[5, 6], &[7]];
        let rows = [0x3000_0000u64, 0x3100_0000];
        let base = many_key(&[&a, &b], &nexts, &rows, true, s, 0x6000_0000);
        assert_eq!(
            base,
            many_key(&[&a, &b], &nexts, &rows, true, s, 0x6000_0000)
        );
        let mut lane = [
            DraftView { generation: 3, ..DraftView::default() },
            DraftView { cap: 131072, ..DraftView::default() },
            DraftView { kc: Buffer { ptr: 0x1000_0100 }, ..DraftView::default() },
            DraftView { out: Buffer { ptr: 0x2000_0100 }, ..DraftView::default() },
            DraftView { dlogits: Buffer { ptr: 0x2100_0100 }, ..DraftView::default() },
            DraftView { len: 9000 + 256, ..DraftView::default() },
        ];
        for x in &mut lane {
            expect_moved(&base, many_key(&[x, &b], &nexts, &rows, true, s, 0x6000_0000));
        }
        expect_moved(
            &base,
            many_key(&[&a, &b], &nexts, &[0x3000_0000, 0x3100_0100], true, s, 0x6000_0000),
        );
        expect_moved(
            &base,
            many_key(&[&a, &b], &nexts, &rows, true, s, 0x6000_0100),
        );
        let mut other_s = s;
        other_s.h += 0x100;
        expect_moved(
            &base,
            many_key(&[&a, &b], &nexts, &rows, true, other_s, 0x6000_0000),
        );
        let slots = [
            many_key(&[&a, &b], &[&[5], &[6, 7]], &rows, true, s, 0x6000_0000),
            many_key(&[&a, &b], &nexts, &rows, false, s, 0x6000_0000),
            many_key(&[&a], &nexts[..1], &rows[..1], true, s, 0x6000_0000),
        ];
        for k in slots {
            assert_ne!(slot_of(&base), slot_of(&k));
        }
    }

    fn seq_at(base: u64) -> SeqView {
        let mut q = SeqView {
            generation: 7,
            cap: 262144,
            conv: vec![Buffer::default(); LINEAR_N],
            state: vec![Buffer::default(); LINEAR_N],
            kc: vec![Buffer::default(); 12],
            vc: vec![Buffer::default(); 12],
            ikc: vec![Buffer::default(); 12],
            pooled: vec![Buffer::default(); 12],
            tail: Buffer::default(),
            pg: Pg::default(),
        };
        let mut at = base;
        for b in q
            .conv
            .iter_mut()
            .chain(q.state.iter_mut())
            .chain(q.kc.iter_mut())
            .chain(q.vc.iter_mut())
            .chain(q.ikc.iter_mut())
            .chain(q.pooled.iter_mut())
        {
            b.ptr = at;
            at += 0x10000;
        }
        q.tail.ptr = at;
        q
    }

    fn kept(d: &DraftView, proj: u64, hist: u64) -> DraftView {
        let mut x = d.clone();
        x.keep.layers[0].proj = proj;
        x.keep.layers[0].hist = hist;
        x
    }

    /// Upstream: `cuda_mtp_graphs_test.zig:311  test "rank graphs: a rollback's key holds every buffer the replay touches and its kept rows"`.
    #[test]
    fn a_rollbacks_key_holds_every_buffer_the_replay_touches_and_its_kept_rows() {
        let s = scratch();
        let q = seq_at(0x7000_0000);
        let mut d = DraftView::default();
        d.keep.layers[0].proj = 0x8000_0000;
        d.keep.layers[0].hist = 0x8100_0000;
        let base = RollbackKey::new(&q, &d, 2, &s);
        for i in 0..LINEAR_N {
            let mut conv = q.clone();
            conv.conv[i].ptr += 0x100;
            expect_moved(&base, RollbackKey::new(&conv, &d, 2, &s));
            let mut state = q.clone();
            state.state[i].ptr += 0x100;
            expect_moved(&base, RollbackKey::new(&state, &d, 2, &s));
        }
        let mut tail = q.clone();
        tail.tail.ptr += 0x100;
        expect_moved(&base, RollbackKey::new(&tail, &d, 2, &s));
        let mut gen_seq = q.clone();
        gen_seq.generation += 1;
        expect_moved(&base, RollbackKey::new(&gen_seq, &d, 2, &s));
        let mut g2 = d.clone();
        g2.generation = 2;
        let mut saved = d.clone();
        saved.saved.ptr = 0x2200_0100;
        let drafts = [
            g2,
            saved,
            kept(&d, 0x8000_0100, 0x8100_0000),
            kept(&d, 0x8000_0000, 0x8100_0100),
        ];
        for x in &drafts {
            expect_moved(&base, RollbackKey::new(&q, x, 2, &s));
        }
        let mut other_s = s;
        other_s.h += 0x100;
        expect_moved(&base, RollbackKey::new(&q, &d, 2, &other_s));
        // kept rows: the grids
        assert_ne!(
            slot_of(&base),
            slot_of(&RollbackKey::new(&q, &d, 3, &s))
        );
    }
}

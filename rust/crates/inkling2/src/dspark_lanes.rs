//! Mini DSpark's backend-neutral host: lane geometry and bytes, each stream's
//! committed rows and held drafts.
//!
//! Port of `zig/src/families/inkling2/dspark_lanes.zig` (240 lines) and its
//! host tests `dspark_lanes_test.zig` (240 lines). The geometry, [`Book`] and
//! the backend-neutral [`Drafter`] over a [`Backend`] trait are ported. The
//! Zig test's `lanes.Stream` pointers become opaque `usize` stream keys and
//! its vtable calls become direct host methods (port adaptation, no device
//! launches).

use tensorfold_lanes::backend::{Dtype, Features, Space};

/// Fixed Mini DSpark geometry (upstream `dspark_lanes.zig:8-17`).
pub const HIDDEN: u32 = 2304;
pub const KV: u32 = 1024;
pub const HEADS: u32 = 24;
pub const BLOCK: u32 = 8;
pub const DEPTH: u32 = BLOCK - 1;
pub const ABSORB_ROWS: u32 = 64;
pub const VOCABULARY: u32 = 200_058;
pub const MAX_CONTEXT: usize = 1 << 20;
pub const TAPS: [u32; 4] = [5, 23, 41, 48];
pub const FEATURE_ROW_BYTES: usize = TAPS.len() * HIDDEN as usize * 2;
/// A global ring grows this many rows at a time
/// (upstream `dspark_lanes.zig:18`).
pub const RING_STEP: usize = 128;
pub const RING_SLACK: usize = RING_STEP - 1;
/// A sliding layer's ring: its 1024-token window and a block, on the ring step.
pub const LOCAL_RING: usize = align_forward(1024 + BLOCK as usize, RING_STEP);

const fn align_forward(n: usize, step: usize) -> usize {
    n.div_ceil(step) * step
}

/// Why a DSpark lane call was refused (upstream's `error` set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    DSparkLaneGeometry,
    DraftFeaturesUnsupported,
    DraftContextGap,
    DraftDepth,
    DraftNonfinite,
    DraftHeldFewer,
    DSparkContextActive,
    TreesNotBuilt,
    DraftStreamUnknown,
    DraftStreamOpen,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::DSparkLaneGeometry => "DSparkLaneGeometry",
            Error::DraftFeaturesUnsupported => "DraftFeaturesUnsupported",
            Error::DraftContextGap => "DraftContextGap",
            Error::DraftDepth => "DraftDepth",
            Error::DraftNonfinite => "DraftNonfinite",
            Error::DraftHeldFewer => "DraftHeldFewer",
            Error::DSparkContextActive => "DSparkContextActive",
            Error::TreesNotBuilt => "TreesNotBuilt",
            Error::DraftStreamUnknown => "DraftStreamUnknown",
            Error::DraftStreamOpen => "DraftStreamOpen",
        })
    }
}

impl std::error::Error for Error {}

/// What one token of the window costs: each stream's global K and V rows, and
/// its row of the shared score scratch (upstream `dspark_lanes.zig:23`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenBytes {
    pub lane: u64,
    pub shared: u64,
}

/// Upstream `dspark_lanes.zig:25  pub fn tokenBytes`.
#[must_use]
pub fn token_bytes() -> TokenBytes {
    TokenBytes {
        lane: u64::from(2 * KV * 2),
        shared: u64::from(BLOCK * HEADS * 4),
    }
}

/// Upstream `dspark_lanes.zig:29  pub fn globalRing`.
#[must_use]
pub fn global_ring(capacity: usize) -> usize {
    align_forward(capacity, RING_STEP)
}

/// Layers 0 and 2 slide over their window; layer 1 attends to the whole
/// committed context (upstream `dspark_lanes.zig:33  pub fn rings`).
#[must_use]
pub fn rings(capacity: usize) -> [usize; 3] {
    [LOCAL_RING, global_ring(capacity), LOCAL_RING]
}

/// The two sliding layers' K and V rings and the newest target row: a lane's
/// bytes at any window (upstream `dspark_lanes.zig:38  pub fn laneFixedBytes`).
#[must_use]
pub fn lane_fixed_bytes() -> u64 {
    2 * 2 * LOCAL_RING as u64 * u64::from(KV) * 2 + u64::from(HIDDEN) * 2
}

/// Upstream `dspark_lanes.zig:42  pub fn laneBytes`.
#[must_use]
pub fn lane_bytes(capacity: usize) -> u64 {
    lane_fixed_bytes() + global_ring(capacity) as u64 * token_bytes().lane
}

/// The attention scores the streams' holds share: a block's rows by heads, for
/// each key of the window and the block
/// (upstream `dspark_lanes.zig:47  pub fn scoreBytes`).
#[must_use]
pub fn score_bytes(capacity: usize) -> u64 {
    token_bytes().shared * (capacity as u64 + u64::from(BLOCK))
}

/// The opener's window fit: a stream costs at most `fixed + window * lane`,
/// the shared scores `shared` a token more (upstream `dspark_lanes.zig:52  pub const Fit`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fit {
    pub fixed: u64,
    pub lane: u64,
    pub shared: u64,
}

/// Upstream `dspark_lanes.zig:56  pub fn fit`.
#[must_use]
pub fn fit() -> Fit {
    let t = token_bytes();
    Fit {
        fixed: lane_bytes(0) + RING_SLACK as u64 * t.lane,
        lane: t.lane,
        shared: t.shared,
    }
}

/// One stream's committed context, target rows [from, end) in its rings, and
/// the drafts its last hold left (upstream `dspark_lanes.zig:62  pub const Book`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Book {
    pub rings: [usize; 3],
    pub from: u64,
    pub end: u64,
    pub held: [u32; DEPTH as usize],
    pub held_len: u32,
}

impl Book {
    /// Upstream `dspark_lanes.zig:68  Book.init`.
    ///
    /// # Errors
    /// [`Error::DSparkLaneGeometry`] for a zero or too-large capacity.
    pub fn init(capacity: usize) -> Result<Book, Error> {
        if capacity == 0 || capacity > MAX_CONTEXT {
            return Err(Error::DSparkLaneGeometry);
        }
        Ok(Book {
            rings: rings(capacity),
            from: 0,
            end: 0,
            held: [0; DEPTH as usize],
            held_len: 0,
        })
    }

    /// Commits rows [start, start + n): a gap past `end` starts the context
    /// anew there, a step back is refused (upstream `dspark_lanes.zig:76`).
    ///
    /// # Errors
    /// [`Error::DraftFeaturesUnsupported`] for a zero/past-context span,
    /// [`Error::DraftContextGap`] for a step back or overflow.
    pub fn absorb(&mut self, start: u64, n: u64) -> Result<(), Error> {
        if n == 0 || n > MAX_CONTEXT as u64 {
            return Err(Error::DraftFeaturesUnsupported);
        }
        let end = start.checked_add(n).ok_or(Error::DraftContextGap)?;
        if start < self.end || end > MAX_CONTEXT as u64 {
            return Err(Error::DraftContextGap);
        }
        if start > self.end {
            self.from = start;
        }
        self.end = end;
        self.held_len = 0;
        Ok(())
    }

    /// The drafts a hold at `position` makes: at most `depth`, and only once
    /// every row before its anchor is committed (upstream `dspark_lanes.zig:84`).
    ///
    /// # Errors
    /// [`Error::DraftDepth`] for zero depth or position,
    /// [`Error::DraftContextGap`] when the anchor is not `position - 1`.
    pub fn hold(&self, position: u64, want: u32) -> Result<u32, Error> {
        if want == 0 || position == 0 {
            return Err(Error::DraftDepth);
        }
        if self.end != position - 1 {
            return Err(Error::DraftContextGap);
        }
        Ok(want.min(DEPTH))
    }

    /// Keeps a hold's drafts for `take`; a draft past the vocabulary means its
    /// logits were not finite (upstream `dspark_lanes.zig:92`).
    ///
    /// # Errors
    /// [`Error::DraftNonfinite`] for a token at or past [`VOCABULARY`].
    pub fn keep(&mut self, drafts: &[u32]) -> Result<(), Error> {
        if drafts.len() > self.held.len() {
            return Err(Error::DraftDepth);
        }
        for &t in drafts {
            if t >= VOCABULARY {
                return Err(Error::DraftNonfinite);
            }
        }
        self.held[..drafts.len()].copy_from_slice(drafts);
        self.held_len = drafts.len() as u32;
        Ok(())
    }

    /// Upstream `dspark_lanes.zig:99  Book.take`.
    ///
    /// # Errors
    /// [`Error::DraftHeldFewer`] when `out` asks for more than were kept.
    pub fn take(&self, out: &mut [u32]) -> Result<(), Error> {
        if out.len() > self.held_len as usize {
            return Err(Error::DraftHeldFewer);
        }
        out.copy_from_slice(&self.held[..out.len()]);
        Ok(())
    }
}

/// What the round loop's depth rule takes from the backend
/// (upstream `dspark_lanes.zig:106  pub const Policy`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Policy {
    pub step_ms: f64,
    pub plain_guard: bool,
    pub batched: bool,
}

impl Policy {
    #[must_use]
    pub fn defaults() -> Policy {
        Policy {
            step_ms: 0.0,
            plain_guard: true,
            batched: false,
        }
    }
}

/// What [`Drafter::absorb`] takes for one stream
/// (upstream `dspark_lanes.zig:109  pub fn Absorb`).
pub struct Absorb<'a> {
    pub stream: usize,
    pub features: Features,
    pub start: u64,
    pub follow: &'a [u32],
    pub rows: Option<&'a [u32]>,
}

/// What [`Drafter::hold`] takes for one stream
/// (upstream `dspark_lanes.zig:114  pub fn Hold`).
pub struct Hold<'a> {
    pub stream: usize,
    pub pending: u32,
    pub position: u64,
    pub depth: u32,
    pub sampling: Option<Sampling>,
    pub _marker: std::marker::PhantomData<&'a ()>,
}

/// Any sampling rule (only its presence matters to the host geometry).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub seed: u64,
    pub temperature: f32,
}

/// One backend piece of an absorb
/// (upstream `dspark_lanes.zig:109  Absorb(B.Lane)`).
pub struct Piece<'a, L> {
    pub lane: &'a L,
    pub rings: [usize; 3],
    pub features: Features,
    pub offset: u64,
    pub position: u64,
    pub rows: u32,
}

/// One backend item of a hold
/// (upstream `dspark_lanes.zig:114  Hold(B.Lane)`).
pub struct HoldItem<'a, L> {
    pub lane: &'a L,
    pub rings: [usize; 3],
    pub from: u64,
    pub anchor: u64,
    pub pending: u32,
    pub position: u64,
    pub depth: u32,
    pub sampling: Option<Sampling>,
}

/// What the drafter needs from a family backend
/// (upstream `dspark_lanes.zig:119  Drafter`'s `B`).
pub trait Backend {
    type Lane;

    fn open_lane(&mut self, rings: [usize; 3]) -> Result<Self::Lane, Error>;
    fn close_lane(&mut self, lane: &mut Self::Lane);
    fn set_scores(&mut self, bytes: u64) -> Result<(), Error>;
    fn policy(&self) -> Policy;
    fn absorb(&mut self, pieces: &[Piece<'_, Self::Lane>]) -> Result<(), Error>;
    fn hold(
        &mut self,
        items: &[HoldItem<'_, Self::Lane>],
        drafts: &mut [[u32; DEPTH as usize]],
    ) -> Result<(), Error>;
}

/// The drafter's facts (upstream `dspark_lanes.zig:146  factsFn`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Facts {
    pub depth: u32,
    pub step_ms: f64,
    pub plain_guard: bool,
    pub batched: bool,
    pub stream_bytes: u64,
}

struct Entry<L> {
    stream: usize,
    book: Book,
    lane: L,
}

/// The host drafter over `B` (upstream `dspark_lanes.zig:119  pub fn Drafter`).
pub struct Drafter<'a, B: Backend> {
    backend: &'a mut B,
    capacity: usize,
    streams: Vec<Entry<B::Lane>>,
}

impl<'a, B: Backend> Drafter<'a, B> {
    pub fn init(backend: &'a mut B) -> Drafter<'a, B> {
        Drafter {
            backend,
            capacity: 1,
            streams: Vec::new(),
        }
    }

    pub fn deinit(&mut self) {
        for mut e in self.streams.drain(..) {
            self.backend.close_lane(&mut e.lane);
        }
    }

    /// The selected window fixes every new lane's global ring and the shared
    /// score scratch's size (upstream `dspark_lanes.zig:141`).
    ///
    /// # Errors
    /// [`Error::DSparkLaneGeometry`], [`Error::DSparkContextActive`], or the
    /// backend's refusal.
    pub fn set_context(&mut self, window: u32) -> Result<(), Error> {
        let capacity = window as usize;
        if capacity == 0 || capacity > MAX_CONTEXT {
            return Err(Error::DSparkLaneGeometry);
        }
        if !self.streams.is_empty() {
            return Err(Error::DSparkContextActive);
        }
        self.backend.set_scores(score_bytes(capacity))?;
        self.capacity = capacity;
        Ok(())
    }

    #[must_use]
    pub fn taps(&self) -> &[u32] {
        &TAPS
    }

    #[must_use]
    pub fn facts(&self) -> Facts {
        let p = self.backend.policy();
        Facts {
            depth: DEPTH,
            step_ms: p.step_ms,
            plain_guard: p.plain_guard,
            batched: p.batched,
            stream_bytes: lane_bytes(self.capacity),
        }
    }

    /// Upstream `dspark_lanes.zig:158  openFn`.
    ///
    /// # Errors
    /// [`Error::DraftStreamOpen`] if already open, or the backend's refusal.
    pub fn open(&mut self, stream: usize) -> Result<(), Error> {
        if self.streams.iter().any(|e| e.stream == stream) {
            return Err(Error::DraftStreamOpen);
        }
        let book = Book::init(self.capacity)?;
        let lane = self.backend.open_lane(book.rings)?;
        self.streams.push(Entry {
            stream,
            book,
            lane,
        });
        Ok(())
    }

    /// Upstream `dspark_lanes.zig:170  releaseFn`.
    pub fn release(&mut self, stream: usize) {
        if let Some(pos) = self.streams.iter().position(|e| e.stream == stream) {
            let mut e = self.streams.remove(pos);
            self.backend.close_lane(&mut e.lane);
        }
    }

    fn entry(&self, stream: usize) -> Result<&Entry<B::Lane>, Error> {
        self.streams
            .iter()
            .find(|e| e.stream == stream)
            .ok_or(Error::DraftStreamUnknown)
    }

    /// First held drafts of each stream (upstream `dspark_lanes.zig:176  heldFn`).
    ///
    /// # Errors
    /// [`Error::DraftStreamUnknown`] or [`Error::DraftHeldFewer`].
    pub fn held(&self, streams: &[usize], out: &mut [&mut [u32]]) -> Result<(), Error> {
        for (&stream, tokens) in streams.iter().zip(out.iter_mut()) {
            self.entry(stream)?.book.take(tokens)?;
        }
        Ok(())
    }

    /// Commits each stream's rows, then hands the backend every stream's pieces
    /// of `absorb_rows` rows at once (upstream `dspark_lanes.zig:186  absorbFn`).
    ///
    /// # Errors
    /// [`Error::DraftStreamUnknown`], [`Error::DraftFeaturesUnsupported`],
    /// [`Error::TreesNotBuilt`], [`Error::DraftContextGap`], or the backend's.
    pub fn absorb(&mut self, items: &[Absorb<'_>]) -> Result<(), Error> {
        struct Pending {
            idx: usize,
            features: Features,
            offset: u64,
            position: u64,
            rows: u32,
        }
        let mut pending: Vec<Pending> = Vec::new();
        for item in items {
            let idx = self
                .streams
                .iter()
                .position(|e| e.stream == item.stream)
                .ok_or(Error::DraftStreamUnknown)?;
            let f = item.features;
            if f.space != Space::Device
                || f.dtype != Dtype::Bf16
                || f.row_bytes as usize != FEATURE_ROW_BYTES
            {
                return Err(Error::DraftFeaturesUnsupported);
            }
            if item.rows.is_some() {
                return Err(Error::TreesNotBuilt);
            }
            let e = &mut self.streams[idx];
            e.book.absorb(item.start, u64::from(f.rows))?;
            let mut position = item.start;
            while position < e.book.end {
                let rows = (e.book.end - position).min(u64::from(ABSORB_ROWS)) as u32;
                let offset = f.offset + (position - item.start) * FEATURE_ROW_BYTES as u64;
                pending.push(Pending {
                    idx,
                    features: f,
                    offset,
                    position,
                    rows,
                });
                position += u64::from(rows);
            }
        }
        if pending.is_empty() {
            return Ok(());
        }
        let pieces: Vec<Piece<'_, B::Lane>> = pending
            .iter()
            .map(|p| {
                let e = &self.streams[p.idx];
                Piece {
                    lane: &e.lane,
                    rings: e.book.rings,
                    features: p.features,
                    offset: p.offset,
                    position: p.position,
                    rows: p.rows,
                }
            })
            .collect();
        self.backend.absorb(&pieces)
    }

    /// Checks every stream's hold first, then one backend call drafts them all;
    /// each stream keeps its own drafts (upstream `dspark_lanes.zig:214  holdFn`).
    ///
    /// # Errors
    /// [`Error::DraftStreamUnknown`], [`Error::TreesNotBuilt`], [`Error::DraftDepth`],
    /// [`Error::DraftContextGap`], [`Error::DraftNonfinite`], or the backend's.
    pub fn hold(&mut self, items: &[Hold<'_>]) -> Result<(), Error> {
        struct Planned {
            idx: usize,
            depth: u32,
        }
        let mut planned: Vec<Planned> = Vec::new();
        for item in items {
            let idx = self
                .streams
                .iter()
                .position(|e| e.stream == item.stream)
                .ok_or(Error::DraftStreamUnknown)?;
            let n = self.streams[idx].book.hold(item.position, item.depth)?;
            planned.push(Planned { idx, depth: n });
        }
        if planned.is_empty() {
            return Ok(());
        }
        let mut drafts = vec![[0u32; DEPTH as usize]; planned.len()];
        let holds: Vec<HoldItem<'_, B::Lane>> = items
            .iter()
            .zip(planned.iter())
            .map(|(item, p)| {
                let e = &self.streams[p.idx];
                HoldItem {
                    lane: &e.lane,
                    rings: e.book.rings,
                    from: e.book.from,
                    anchor: e.book.end,
                    pending: item.pending,
                    position: item.position,
                    depth: p.depth,
                    sampling: item.sampling,
                }
            })
            .collect();
        self.backend.hold(&holds, &mut drafts)?;
        for (p, d) in planned.iter().zip(drafts.iter()) {
            self.streams[p.idx].book.keep(&d[..p.depth as usize])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `dspark_lanes_test.zig:11  test "one tokenBytes prices shared fit, lanes and scratch; lane prices match Metal"`.
    #[test]
    fn one_token_bytes_prices_shared_fit_lanes_and_scratch() {
        let t = token_bytes();
        assert_eq!(4096, t.lane);
        assert_eq!(768, t.shared);
        assert_eq!(1152, LOCAL_RING);
        assert_eq!(9_437_184 + 4608, lane_fixed_bytes());
        assert_eq!(lane_fixed_bytes() + 128 * 4096, lane_bytes(1));
        assert_eq!(lane_fixed_bytes() + 1152 * 4096, lane_bytes(1025));
        assert_eq!(768 * 1032, score_bytes(1024));
        for n in [1usize, 127, 128, 129, 1025, 4096, 262_143, 1 << 20] {
            assert_eq!(t.shared * (n as u64 + u64::from(BLOCK)), score_bytes(n));
            let f = fit();
            let bound = f.fixed + n as u64 * f.lane;
            assert!(bound >= lane_bytes(n));
            assert!(bound - lane_bytes(n) <= RING_SLACK as u64 * f.lane);
            assert_eq!(score_bytes(0) + n as u64 * f.shared, score_bytes(n));
        }
    }

    #[derive(Clone, Debug)]
    struct FakeLane {
        id: u32,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct PieceRec {
        lane: u32,
        offset: u64,
        position: u64,
        rows: u32,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct HoldRec {
        lane: u32,
        from: u64,
        anchor: u64,
        pending: u32,
        depth: u32,
        sampled: bool,
    }

    struct Fake {
        opened: u32,
        closed: u32,
        scores: u64,
        absorb_calls: u32,
        hold_calls: u32,
        nonfinite: bool,
        pieces: Vec<PieceRec>,
        holds: Vec<HoldRec>,
    }

    impl Backend for Fake {
        type Lane = FakeLane;

        fn open_lane(&mut self, _rings: [usize; 3]) -> Result<FakeLane, Error> {
            self.opened += 1;
            Ok(FakeLane { id: self.opened })
        }

        fn close_lane(&mut self, _lane: &mut FakeLane) {
            self.closed += 1;
        }

        fn set_scores(&mut self, bytes: u64) -> Result<(), Error> {
            self.scores = bytes;
            Ok(())
        }

        fn policy(&self) -> Policy {
            Policy {
                step_ms: 0.5,
                plain_guard: false,
                batched: true,
            }
        }

        fn absorb(&mut self, pieces: &[Piece<'_, FakeLane>]) -> Result<(), Error> {
            self.absorb_calls += 1;
            self.pieces = pieces
                .iter()
                .map(|p| PieceRec {
                    lane: p.lane.id,
                    offset: p.offset,
                    position: p.position,
                    rows: p.rows,
                })
                .collect();
            Ok(())
        }

        fn hold(
            &mut self,
            items: &[HoldItem<'_, FakeLane>],
            drafts: &mut [[u32; DEPTH as usize]],
        ) -> Result<(), Error> {
            self.hold_calls += 1;
            self.holds = items
                .iter()
                .map(|h| HoldRec {
                    lane: h.lane.id,
                    from: h.from,
                    anchor: h.anchor,
                    pending: h.pending,
                    depth: h.depth,
                    sampled: h.sampling.is_some(),
                })
                .collect();
            for (h, out) in items.iter().zip(drafts.iter_mut()) {
                for (s, t) in out[..h.depth as usize].iter_mut().enumerate() {
                    *t = if self.nonfinite {
                        VOCABULARY
                    } else {
                        h.pending + 1 + s as u32
                    };
                }
            }
            Ok(())
        }
    }

    impl Fake {
        fn new() -> Fake {
            Fake {
                opened: 0,
                closed: 0,
                scores: 0,
                absorb_calls: 0,
                hold_calls: 0,
                nonfinite: false,
                pieces: Vec::new(),
                holds: Vec::new(),
            }
        }
    }

    fn features(rows: u32, offset: u64) -> Features {
        Features {
            buffer: 0x1000,
            offset,
            rows,
            row_bytes: FEATURE_ROW_BYTES as u32,
            space: Space::Device,
            dtype: Dtype::Bf16,
            device: 0,
            ready: None,
            normalized: None,
        }
    }

    fn hold(stream: usize, pending: u32, position: u64, depth: u32) -> Hold<'static> {
        Hold {
            stream,
            pending,
            position,
            depth,
            sampling: None,
            _marker: std::marker::PhantomData,
        }
    }

    /// Mirrors `dspark_lanes_test.zig:99  test "a stream's rows commit in order: chunks of 64, a gap starts the context anew, a step back is refused"`.
    #[test]
    fn a_streams_rows_commit_in_order_and_a_gap_starts_the_context_anew() {
        let mut fake = Fake::new();
        let mut host = Drafter::init(&mut fake);
        host.set_context(300).unwrap();
        assert_eq!(score_bytes(300), host.backend.scores);
        assert_eq!(lane_bytes(300), host.facts().stream_bytes);
        let f = host.facts();
        assert!(f.batched && !f.plain_guard && f.depth == 7);
        host.open(1).unwrap();
        assert_eq!(Err(Error::DraftStreamOpen), host.open(1));
        host.absorb(&[Absorb {
            stream: 1,
            features: features(130, 64),
            start: 0,
            follow: &[],
            rows: None,
        }])
        .unwrap();
        assert_eq!(3, host.backend.pieces.len());
        let row = FEATURE_ROW_BYTES as u64;
        assert_eq!(
            PieceRec {
                lane: 1,
                offset: 64 + 64 * row,
                position: 64,
                rows: 64
            },
            host.backend.pieces[1]
        );
        assert_eq!(
            PieceRec {
                lane: 1,
                offset: 64 + 128 * row,
                position: 128,
                rows: 2
            },
            host.backend.pieces[2]
        );
        host.hold(&[hold(1, 9, 131, 12)]).unwrap();
        assert_eq!(
            HoldRec {
                lane: 1,
                from: 0,
                anchor: 130,
                pending: 9,
                depth: 7,
                sampled: false
            },
            host.backend.holds[0]
        );
        let mut got = [0u32; 7];
        host.held(&[1], &mut [&mut got]).unwrap();
        assert_eq!([10, 11, 12, 13, 14, 15, 16], got);
        let mut more = [0u32; 8];
        assert_eq!(
            Err(Error::DraftHeldFewer),
            host.held(&[1], &mut [&mut more])
        );
        assert_eq!(
            Err(Error::DraftContextGap),
            host.absorb(&[Absorb {
                stream: 1,
                features: features(1, 0),
                start: 129,
                follow: &[],
                rows: None,
            }])
        );
        // A gap: the context starts at 200 and the held drafts are gone.
        host.absorb(&[Absorb {
            stream: 1,
            features: features(5, 0),
            start: 200,
            follow: &[],
            rows: None,
        }])
        .unwrap();
        assert_eq!(
            Err(Error::DraftHeldFewer),
            host.held(&[1], &mut [&mut got[..1]])
        );
        let mut sampled = hold(1, 1, 206, 3);
        sampled.sampling = Some(Sampling {
            seed: 1,
            temperature: 0.5,
        });
        host.hold(&[sampled]).unwrap();
        assert_eq!(
            HoldRec {
                lane: 1,
                from: 200,
                anchor: 205,
                pending: 1,
                depth: 3,
                sampled: true
            },
            host.backend.holds[0]
        );
        assert_eq!(
            Err(Error::DraftFeaturesUnsupported),
            host.absorb(&[Absorb {
                stream: 1,
                features: Features {
                    buffer: 1,
                    rows: 1,
                    row_bytes: FEATURE_ROW_BYTES as u32,
                    space: Space::Host,
                    dtype: Dtype::Bf16,
                    offset: 0,
                    device: 0,
                    ready: None,
                    normalized: None,
                },
                start: 205,
                follow: &[],
                rows: None,
            }])
        );
        assert_eq!(
            Err(Error::TreesNotBuilt),
            host.absorb(&[Absorb {
                stream: 1,
                features: features(1, 0),
                start: 205,
                follow: &[],
                rows: Some(&[0]),
            }])
        );
        assert_eq!(Err(Error::DSparkContextActive), host.set_context(400));
        host.release(1);
        assert_eq!(1, host.backend.closed);
        host.set_context(400).unwrap();
        assert_eq!(score_bytes(400), host.backend.scores);
    }

    /// Mirrors `dspark_lanes_test.zig:139  test "one backend call drafts every stream's hold, and a refused hold reaches no backend"`.
    #[test]
    fn one_backend_call_drafts_every_streams_hold() {
        let mut fake = Fake::new();
        let mut host = Drafter::init(&mut fake);
        host.set_context(1024).unwrap();
        host.open(1).unwrap();
        host.open(2).unwrap();
        host.absorb(&[
            Absorb {
                stream: 1,
                features: features(3, 0),
                start: 0,
                follow: &[],
                rows: None,
            },
            Absorb {
                stream: 2,
                features: features(5, 0),
                start: 0,
                follow: &[],
                rows: None,
            },
        ])
        .unwrap();
        assert_eq!(1, host.backend.absorb_calls);
        assert_eq!(2, host.backend.pieces.len());
        host.hold(&[hold(1, 100, 4, 7), hold(2, 200, 6, 2)])
            .unwrap();
        assert_eq!(1, host.backend.hold_calls);
        assert_eq!(2, host.backend.holds.len());
        let mut ga = [0u32; 7];
        let mut gb = [0u32; 2];
        host.held(&[1, 2], &mut [&mut ga, &mut gb]).unwrap();
        assert_eq!([101, 102, 103, 104, 105, 106, 107], ga);
        assert_eq!([201, 202], gb);
        assert_eq!(
            Err(Error::DraftStreamUnknown),
            host.hold(&[hold(1, 1, 4, 1), hold(3, 1, 1, 1)])
        );
        assert_eq!(
            Err(Error::DraftContextGap),
            host.hold(&[hold(1, 1, 4, 1), hold(2, 1, 5, 1)])
        );
        assert_eq!(Err(Error::DraftDepth), host.hold(&[hold(1, 1, 4, 0)]));
        assert_eq!(1, host.backend.hold_calls);
        host.backend.nonfinite = true;
        assert_eq!(
            Err(Error::DraftNonfinite),
            host.hold(&[hold(1, 1, 4, 2)])
        );
        assert_eq!(
            Err(Error::DraftStreamUnknown),
            host.held(&[3], &mut [&mut gb[..1]])
        );
        assert_eq!(2, host.backend.opened);
    }
}

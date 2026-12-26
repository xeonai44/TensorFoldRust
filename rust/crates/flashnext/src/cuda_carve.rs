//! TF_CUDA_CARVEOUT=1: a contiguous cache's first attention planes in the
//! carveout.
//!
//! Port of the host planning half of
//! `zig/src/families/flashnext/cuda_carve.zig` (193 lines): plane sizes, the
//! window fit, kept bytes, the `Plan`/`Carved` hand-out over a safe `Carve`
//! trait and `openWith`'s admission refusals. The live `cuda.Carveout` from
//! the card or daemon, zeroing on the device and the startup log line stay
//! device gaps (ADR-239).

use crate::cuda_heads::Heads;
use crate::cuda_seq_bytes::{pooled_bytes, ATTN_N, INDEX_DIM, MAX_TOKENS};

/// Carveout span alignment (`cuda.carveout.alignment`).
pub const ALIGNMENT: usize = 256;
/// The whole framebuffer row the card carveout rounds its size to.
pub const ROW_BYTES: usize = 16_384;
/// What GB10's display reservation holds with room to spare.
pub const DEFAULT_BYTES: usize = 1792 << 20;

/// Bytes in whole framebuffer rows; zero below one row (upstream
/// `cuda/carveout.zig:31  roundBytes`).
#[must_use]
pub fn round_bytes(bytes: usize) -> usize {
    bytes / ROW_BYTES * ROW_BYTES
}

/// The four contiguous cache parts.
///
/// Upstream: `cuda_pages.zig:12  pub const Part`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Part {
    #[default]
    Key,
    Value,
    Index,
    Pooled,
}

impl Part {
    /// Backing index into `Counts` and `Carved.planes`.
    #[must_use]
    pub fn index(self) -> usize {
        match self {
            Part::Key => 0,
            Part::Value => 1,
            Part::Index => 2,
            Part::Pooled => 3,
        }
    }
}

/// The parts in cache order.
///
/// Upstream: `cuda_carve.zig:10  const parts`.
pub const PARTS: [Part; 4] = [Part::Key, Part::Value, Part::Index, Part::Pooled];

/// Planes of each part a cache keeps in the carveout, by `Part`: those of its
/// first n attention layers.
///
/// Upstream: `cuda_carve.zig:17  pub const Counts`.
pub type Counts = [usize; 4];

/// Bytes one attention layer's `part` takes in a contiguous cache of `cap`
/// tokens (`Engine.newSeqOn`'s sizes).
///
/// Upstream: `cuda_carve.zig:20  pub fn planeBytes`.
#[must_use]
pub fn plane_bytes(part: Part, cap: usize, h: Heads) -> usize {
    match part {
        Part::Key | Part::Value => cap * h.kv_row(),
        Part::Index => cap * INDEX_DIM * 2,
        Part::Pooled => pooled_bytes(cap),
    }
}

fn align(n: usize) -> usize {
    n.div_ceil(ALIGNMENT) * ALIGNMENT
}

/// The planes of a `window`-token cache `room` bytes hold whole: key/value
/// pairs a layer at a time, then indexer.
///
/// Upstream: `cuda_carve.zig:29  pub fn fit`.
#[must_use]
pub fn fit(room: usize, window: usize, h: Heads) -> Counts {
    let mut n: Counts = [0; 4];
    if window == 0 {
        return n;
    }
    let mut left = room;
    let pair = align(plane_bytes(Part::Key, window, h))
        + align(plane_bytes(Part::Value, window, h));
    let pairs = ATTN_N.min(left / pair);
    n[Part::Key.index()] = pairs;
    n[Part::Value.index()] = pairs;
    left -= pairs * pair;
    for part in [Part::Index, Part::Pooled] {
        let each = align(plane_bytes(part, window, h));
        let take = ATTN_N.min(left / each);
        n[part.index()] = take;
        left -= take * each;
    }
    n
}

/// Bytes the planes `n` take at `cap` tokens: what a cache of that size
/// leaves out of device memory.
///
/// Upstream: `cuda_carve.zig:47  pub fn kept`.
#[must_use]
pub fn kept(n: Counts, cap: usize, h: Heads) -> usize {
    PARTS
        .into_iter()
        .map(|part| n[part.index()] * plane_bytes(part, cap, h))
        .sum()
}

/// Why the host carveout planning refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CarveError {
    FlashNextCarveoutUnsupported,
    InvalidEnvironment,
    NotReady,
}

impl std::fmt::Display for CarveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            CarveError::FlashNextCarveoutUnsupported => "FlashNextCarveoutUnsupported",
            CarveError::InvalidEnvironment => "InvalidEnvironment",
            CarveError::NotReady => "NotReady",
        })
    }
}

impl std::error::Error for CarveError {}

/// One span handed out of the carveout: its byte offset from the carveout's
/// device base and its length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub at: usize,
    pub len: usize,
}

/// The carveout surface the plan hands planes out of: `bytes`, `freeBytes`,
/// `take` (a zeroed span, or `None` when none fits) and `give` (upstream's
/// `cuda.Carveout`). The live card/daemon implementation is device-side.
pub trait Carve {
    fn bytes(&self) -> usize;
    fn free_bytes(&self) -> usize;
    fn take(&self, len: usize) -> Result<Option<Span>, CarveError>;
    fn give(&self, span: Span);
}

/// The carveout and the planes a contiguous cache keeps there, fitted to the
/// engine's own window at load.
///
/// Upstream: `cuda_carve.zig:58  pub const Plan`.
pub struct Plan<'a> {
    pub carve: &'a dyn Carve,
    pub n: Counts,
    /// the plane sizes follow the engine's heads
    pub heads: Heads,
}

impl<'a> Plan<'a> {
    /// The plan fitted to the carveout's whole room.
    ///
    /// Upstream: `cuda_carve.zig:63  Plan.of`.
    #[must_use]
    pub fn of(carve: &'a dyn Carve, window: usize, h: Heads) -> Plan<'a> {
        Plan {
            carve,
            n: fit(carve.bytes(), window, h),
            heads: h,
        }
    }

    /// The plan's planes for a `cap`-token cache into `into`, zeroed; another
    /// cache holding the carveout: none. (Upstream's post-take legacy-stream
    /// synchronize has no host equivalent and is a device-lifetime gap.)
    ///
    /// Upstream: `cuda_carve.zig:68  pub fn take`.
    ///
    /// # Errors
    /// The carveout's refusal while taking a span.
    pub fn take(&self, into: &mut Carved<'a>, cap: usize) -> Result<(), CarveError> {
        if self.carve.free_bytes() != self.carve.bytes() {
            return Ok(());
        }
        into.carve = Some(self.carve);
        let k = Part::Key.index();
        let v = Part::Value.index();
        for layer in 0..self.n[k] {
            let Some(span) = self
                .carve
                .take(plane_bytes(Part::Key, cap, self.heads))?
            else {
                break;
            };
            into.planes[k][layer] = span;
            into.n[k] += 1; // counted before its value, so a failed take gives it back with the rest
            match self.carve.take(plane_bytes(Part::Value, cap, self.heads))? {
                Some(value) => {
                    into.planes[v][layer] = value;
                    into.n[v] += 1;
                }
                None => {
                    into.n[k] -= 1;
                    self.carve.give(into.planes[k][layer]);
                    into.planes[k][layer] = Span::default();
                    break;
                }
            }
        }
        for part in [Part::Index, Part::Pooled] {
            let i = part.index();
            for layer in 0..self.n[i] {
                let Some(span) = self.carve.take(plane_bytes(part, cap, self.heads))? else {
                    break;
                };
                into.planes[i][layer] = span;
                into.n[i] += 1;
            }
        }
        Ok(())
    }

    /// What the startup log's line reports: the plane counts and kept/budget
    /// MiB. Returning the numbers keeps the log formatting host-side.
    ///
    /// Upstream: `cuda_carve.zig:95  Plan.log`.
    #[must_use]
    pub fn log_numbers(&self, window: usize, counted: usize) -> (Counts, f64, f64, usize, f64) {
        (
            self.n,
            mib(kept(self.n, window, self.heads)),
            mib(self.carve.bytes()),
            window,
            mib(counted),
        )
    }
}

/// Bytes as MiB (upstream `mib`, `cuda_carve.zig:100`).
#[must_use]
pub fn mib(bytes: usize) -> f64 {
    bytes as f64 / f64::from(1u32 << 20)
}

/// A cache's planes in the carveout, given back when the cache goes.
///
/// Upstream: `cuda_carve.zig:105  pub const Carved`.
pub struct Carved<'a> {
    pub carve: Option<&'a dyn Carve>,
    planes: [[Span; ATTN_N]; 4],
    pub n: Counts,
}

impl Default for Carved<'_> {
    fn default() -> Self {
        Carved {
            carve: None,
            planes: [[Span::default(); ATTN_N]; 4],
            n: [0; 4],
        }
    }
}

impl<'a> Carved<'a> {
    /// Its planes of `part`, the first layers'.
    ///
    /// Upstream: `cuda_carve.zig:111  Carved.of`.
    #[must_use]
    pub fn of(&self, part: Part) -> &[Span] {
        &self.planes[part.index()][..self.n[part.index()]]
    }

    /// Every plane back to the carveout; the cache's work must have drained.
    ///
    /// Upstream: `cuda_carve.zig:116  Carved.give`.
    pub fn give(&mut self) {
        let Some(carve) = self.carve else {
            return;
        };
        for part in PARTS {
            for span in self.of(part) {
                carve.give(*span);
            }
        }
        self.carve = None;
        self.planes = [[Span::default(); ATTN_N]; 4];
        self.n = [0; 4];
    }
}

/// The carveout settings `openWith` reads (upstream `cuda.carveout.Settings`
/// restricted to the fields the admission check reads).
///
/// Upstream: `cuda/carveout.zig:53  pub const Settings`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Settings<'a> {
    pub flag: bool,
    pub on: Option<&'a str>,
    pub mib: Option<&'a str>,
}

/// `open`'s host admission: the requested bytes (whole framebuffer rows), or
/// `None` when off. The live `carveout.zig`/`cuda.Carveout.from` open stays a
/// device gap.
///
/// Upstream: `cuda_carve.zig:129  pub fn openWith`.
///
/// # Errors
/// [`CarveError::InvalidEnvironment`] for a malformed switch or size, or
/// [`CarveError::FlashNextCarveoutUnsupported`] when a requested carveout is
/// opened on more than one rank.
pub fn open_with(settings: Settings<'_>, tp: usize) -> Result<Option<usize>, CarveError> {
    let wanted = if settings.flag {
        true
    } else {
        match settings.on {
            None | Some("0") => false,
            Some("1") => true,
            Some(_) => return Err(CarveError::InvalidEnvironment),
        }
    };
    if !wanted {
        return Ok(None);
    }
    let bytes = match settings.mib {
        None | Some("") => DEFAULT_BYTES,
        Some(text) => {
            let n: usize = text
                .parse()
                .map_err(|_| CarveError::InvalidEnvironment)?;
            let raw = n.checked_mul(1 << 20).ok_or(CarveError::InvalidEnvironment)?;
            let rounded = round_bytes(raw);
            if rounded == 0 {
                return Err(CarveError::InvalidEnvironment);
            }
            rounded
        }
    };
    if tp != 1 {
        return Err(CarveError::FlashNextCarveoutUnsupported);
    }
    Ok(Some(bytes))
}

/// `MAX_TOKENS` is the compiled window the fitted plan follows.
pub const WINDOW: usize = MAX_TOKENS;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_seq_bytes::seq_bytes;
    use std::cell::RefCell;

    /// First-fit 256-byte-aligned span placement (upstream `cuda/carveout.zig:46
    /// Spans`) for the host tests.
    struct HostSpans {
        size: usize,
        live: Vec<(usize, usize)>,
    }

    impl HostSpans {
        fn new(size: usize) -> HostSpans {
            HostSpans {
                size,
                live: Vec::new(),
            }
        }

        fn take(&mut self, len: usize) -> Option<usize> {
            if len == 0 || self.live.len() >= 64 {
                return None;
            }
            let mut at = 0usize;
            for i in 0..=self.live.len() {
                let end = if i < self.live.len() {
                    self.live[i].0
                } else {
                    self.size
                };
                if at <= end && end - at >= len {
                    self.live.insert(i, (at, len));
                    return Some(at);
                }
                if i < self.live.len() {
                    at = (self.live[i].0 + self.live[i].1).div_ceil(ALIGNMENT) * ALIGNMENT;
                }
            }
            None
        }

        fn release(&mut self, at: usize) {
            if let Some(i) = self.live.iter().position(|r| r.0 == at) {
                self.live.remove(i);
            }
        }

        fn free(&self) -> usize {
            let used: usize = self.live.iter().map(|r| r.1).sum();
            self.size - used
        }
    }

    /// A safe host carveout over `HostSpans`; it optionally fails one take to
    /// exercise rollback.
    struct MockCarve {
        size: usize,
        spans: RefCell<HostSpans>,
        fail_take: std::cell::Cell<usize>,
        takes: RefCell<usize>,
    }

    impl MockCarve {
        fn new(size: usize) -> MockCarve {
            MockCarve {
                size,
                spans: RefCell::new(HostSpans::new(size)),
                fail_take: std::cell::Cell::new(usize::MAX),
                takes: RefCell::new(0),
            }
        }
    }

    impl Carve for MockCarve {
        fn bytes(&self) -> usize {
            self.size
        }
        fn free_bytes(&self) -> usize {
            self.spans.borrow().free()
        }
        fn take(&self, len: usize) -> Result<Option<Span>, CarveError> {
            let mut n = self.takes.borrow_mut();
            let call = *n;
            *n += 1;
            if call == self.fail_take.get() {
                return Err(CarveError::NotReady);
            }
            let Some(at) = self.spans.borrow_mut().take(len) else {
                return Ok(None);
            };
            Ok(Some(Span { at, len }))
        }
        fn give(&self, span: Span) {
            self.spans.borrow_mut().release(span.at);
        }
    }

    /// Mirrors `cuda_carve.zig:143  test "the planes are newSeq's: the attention part of seqBytes"`.
    #[test]
    fn the_planes_are_new_seqs_the_attention_part_of_seq_bytes() {
        let h = Heads::FULL;
        for cap in [1usize, 5, 4096, WINDOW] {
            let mut each = 0usize;
            let mut one = 0usize;
            for part in PARTS {
                each += plane_bytes(part, cap, h);
                one += plane_bytes(part, 1, h);
            }
            assert_eq!(
                seq_bytes(cap, h) - seq_bytes(1, h),
                ATTN_N * (each - one)
            );
        }
    }

    /// Mirrors `cuda_carve.zig:156  test "a full window's plan: whole planes, keys and values first"`.
    #[test]
    fn a_full_window_s_plan_takes_whole_planes_keys_and_values_first() {
        let h = Heads::FULL;
        let lent = fit(2044 << 20, WINDOW, h);
        assert_eq!([3, 3, 7, 3], lent);
        assert_eq!(2032 << 20, kept(lent, WINDOW, h));
        assert_eq!([3, 3, 4, 0], fit(1792 << 20, WINDOW, h));
        assert_eq!([12, 12, 12, 12], fit(2044 << 20, 8192, h));
        assert_eq!([0, 0, 0, 0], fit(0, WINDOW, h));
        assert_eq!([0, 0, 7, 3], fit(511 << 20, WINDOW, h));
    }

    /// Mirrors `cuda_carve.zig:170  test "every cache up to the window takes the window's planes from an empty carveout, in order"`.
    #[test]
    fn every_cache_up_to_the_window_takes_the_window_s_planes_from_an_empty_carveout_in_order() {
        let room: usize = 2044 << 20;
        let n = fit(room, WINDOW, Heads::FULL);
        for cap in [
            1usize,
            3,
            4,
            5,
            2048,
            8191,
            131072,
            WINDOW - 1,
            WINDOW,
        ] {
            let mut s = HostSpans::new(room);
            for _ in 0..n[Part::Key.index()] {
                assert!(s.take(plane_bytes(Part::Key, cap, Heads::FULL)).is_some());
                assert!(s
                    .take(plane_bytes(Part::Value, cap, Heads::FULL))
                    .is_some());
            }
            for part in [Part::Index, Part::Pooled] {
                for _ in 0..n[part.index()] {
                    assert!(s.take(plane_bytes(part, cap, Heads::FULL)).is_some());
                }
            }
            assert_eq!(kept(n, cap, Heads::FULL), room - s.free());
            assert!(kept(n, cap, Heads::FULL) <= kept(n, WINDOW, Heads::FULL));
        }
    }

    /// Mirrors `cuda_carve.zig:185  test "a cache's carved planes, by part"`.
    #[test]
    fn a_cache_s_carved_planes_are_listed_by_part() {
        let mut c: Carved<'_> = Carved::default();
        assert_eq!(0, c.of(Part::Key).len());
        c.give(); // nothing taken: nothing to give
        c.n = [2, 2, 1, 0];
        assert_eq!(2, c.of(Part::Value).len());
        assert_eq!(1, c.of(Part::Index).len());
        assert_eq!(0, c.of(Part::Pooled).len());
    }

    /// Mirrors `cuda_seq_parts_test.zig:145  test "carveout.open refuses tp 2 before it touches the context"`.
    #[test]
    fn carveout_open_refuses_tp_2_before_it_touches_the_context() {
        assert_eq!(
            Err(CarveError::FlashNextCarveoutUnsupported),
            open_with(
                Settings {
                    on: Some("1"),
                    mib: Some("64"),
                    ..Settings::default()
                },
                2
            )
        );
        assert_eq!(
            Ok(None),
            open_with(
                Settings {
                    on: Some("0"),
                    mib: Some("64"),
                    ..Settings::default()
                },
                2
            )
        );
        assert_eq!(
            Err(CarveError::InvalidEnvironment),
            open_with(
                Settings {
                    on: Some("yes"),
                    ..Settings::default()
                },
                1
            )
        );
    }

    /// Mirrors `cuda_seq_parts_test.zig:240  test "carved planes: a carveout another cache holds hands out none"`.
    #[test]
    fn carved_planes_a_carveout_another_cache_holds_hands_out_none() {
        let carve = MockCarve::new(64 << 20);
        let plan = Plan::of(&carve, 2048, Heads::FULL);
        let mut first: Carved<'_> = Carved::default();
        plan.take(&mut first, 512).unwrap();
        assert!(first.carve.is_some() && !first.of(Part::Key).is_empty());
        let held = carve.free_bytes();
        let mut second: Carved<'_> = Carved::default();
        plan.take(&mut second, 512).unwrap();
        assert!(second.carve.is_none() && second.of(Part::Key).is_empty());
        assert_eq!(held, carve.free_bytes());
        first.give();
        assert_eq!(carve.bytes(), carve.free_bytes());
    }

    /// Mirrors `cuda_seq_parts_test.zig:259  test "carved planes: a value plane that does not fit gives its key back; the planes taken free the whole carveout"`.
    #[test]
    fn carved_planes_a_value_plane_that_does_not_fit_gives_its_key_back() {
        let key = plane_bytes(Part::Key, 512, Heads::FULL).next_multiple_of(ALIGNMENT);
        let value = plane_bytes(Part::Value, 512, Heads::FULL).next_multiple_of(ALIGNMENT);
        let room = 2 * key + value;
        let carve = MockCarve::new(room);
        let plan = Plan {
            carve: &carve,
            n: [2, 2, 0, 0],
            heads: Heads::FULL,
        };
        let mut into: Carved<'_> = Carved::default();
        plan.take(&mut into, 512).unwrap();
        assert!(into.of(Part::Key).len() == 1 && into.of(Part::Value).len() == 1);
        assert_eq!(room - key - value, carve.free_bytes());
        into.give();
        assert_eq!(carve.bytes(), carve.free_bytes());
    }

    /// Mirrors `cuda_seq_parts_test.zig:277  test "carved planes: the owner gives them back once; a second give changes nothing"`.
    #[test]
    fn carved_planes_the_owner_gives_them_back_once_and_a_second_give_changes_nothing() {
        let carve = MockCarve::new(64 << 20);
        let plan = Plan::of(&carve, 2048, Heads::FULL);
        let mut owner: Carved<'_> = Carved::default();
        plan.take(&mut owner, 512).unwrap();
        owner.give();
        assert!(owner.carve.is_none() && owner.of(Part::Key).is_empty());
        let mut next_owner: Carved<'_> = Carved::default();
        plan.take(&mut next_owner, 512).unwrap();
        let held = carve.free_bytes();
        assert!(held < carve.bytes());
        owner.give();
        assert_eq!(held, carve.free_bytes());
        next_owner.give();
        assert_eq!(carve.bytes(), carve.free_bytes());
    }

    /// Mirrors `cuda_seq_parts_test.zig:70  test "a lane stream's cache from a reused parts block takes the carveout's first planes"` at the host planning surface.
    #[test]
    fn a_lane_stream_s_cache_takes_the_carveout_s_first_planes() {
        let carve = MockCarve::new(256 << 20);
        let plan = Plan::of(&carve, 2048, Heads::FULL);
        assert!(plan.n[Part::Key.index()] > 0);
        assert_eq!(plan.n[Part::Key.index()], plan.n[Part::Value.index()]);
        let mut seq: Carved<'_> = Carved::default();
        plan.take(&mut seq, 512).unwrap();
        assert_eq!(seq.of(Part::Key).len(), plan.n[Part::Key.index()]);
        assert_eq!(seq.of(Part::Value).len(), plan.n[Part::Value.index()]);
        assert_eq!(seq.of(Part::Index).len(), plan.n[Part::Index.index()]);
        assert_eq!(seq.of(Part::Pooled).len(), plan.n[Part::Pooled.index()]);
        assert_eq!(seq.of(Part::Key)[0].at, 0);
        assert!(carve.free_bytes() < carve.bytes());
        // the second lane stream finds the carveout held: it takes nothing
        let mut seq2: Carved<'_> = Carved::default();
        plan.take(&mut seq2, 512).unwrap();
        assert!(seq2.carve.is_none());
        seq.give();
        assert_eq!(carve.bytes(), carve.free_bytes());
    }

    /// Port-added: mirrors `cuda_seq_parts_test.zig:171`'s failed-take rollback at the host planner level.
    #[test]
    fn a_failed_take_returns_every_taken_plane_on_give() {
        let first = MockCarve::new(256 << 20);
        first.fail_take.set(0);
        let plan = Plan::of(&first, 2048, Heads::FULL);
        let mut into: Carved<'_> = Carved::default();
        assert_eq!(plan.take(&mut into, 512), Err(CarveError::NotReady));
        into.give();
        assert_eq!(first.bytes(), first.free_bytes());
        let second = MockCarve::new(256 << 20);
        second.fail_take.set(4);
        let plan = Plan::of(&second, 2048, Heads::FULL);
        let mut into: Carved<'_> = Carved::default();
        assert_eq!(plan.take(&mut into, 512), Err(CarveError::NotReady));
        into.give();
        assert_eq!(second.bytes(), second.free_bytes());
    }
}

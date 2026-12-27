//! `TF_CUDA_CARVEOUT=1`: first-fit placement of a pool of any size, so a
//! largest-pool hint is checked at its own size.
//!
//! Port of `zig/src/families/deepseek_v41/kv/placement.zig` (195 lines) and
//! its five tests (`placement.zig:110`..`placement.zig:184`). The GPU
//! allocation itself is out of scope: the port keeps the pure first-fit span
//! arithmetic, mirrored from `cuda/carveout.zig:141 Spans` as safe owned Rust.

use tensorfold_core::session_pool::{Family, Layout as PoolLayout};

use crate::kv_budget::{self, Knobs, Measured};
use crate::kv_layout::KvConfig;
#[cfg(test)]
use crate::kv_layout::{Layout as KvLayout, Options};

/// First-fit placement of 256-byte aligned spans in `size` bytes; with
/// nothing given back it is a bump allocator.
///
/// Mirrors `zig/src/cuda/carveout.zig:141  pub const Spans` (also ported at
/// `rust/crates/cuda/src/carveout.rs:105`); kept local so this crate needs no
/// CUDA dependency for its pure placement tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spans {
    pub size: usize,
    /// `(offset, len)` sorted by offset.
    live: Vec<(usize, usize)>,
}

/// Upstream: `cuda/carveout.zig:146  alignment` (cuMemAlloc's own).
pub const ALIGNMENT: usize = 256;

impl Spans {
    /// Upstream: `cuda/carveout.zig:142  max`.
    pub const MAX: usize = 64;

    /// A carveout of `size` free bytes.
    ///
    /// Upstream: `cuda/carveout.zig:145` `.size`.
    #[must_use]
    pub fn new(size: usize) -> Spans {
        Spans { size, live: Vec::new() }
    }

    /// The offset of a new span of `len` bytes, or `None` when no gap (or no
    /// slot) holds it.
    ///
    /// Upstream: `cuda/carveout.zig:150  pub fn take`.
    pub fn take(&mut self, len: usize) -> Option<usize> {
        if len == 0 || self.live.len() == Spans::MAX {
            return None;
        }
        let mut at: usize = 0;
        for i in 0..=self.live.len() {
            let end = if i < self.live.len() { self.live[i].0 } else { self.size };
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

    /// Gives back the span at `at`; an offset no span starts at is ignored.
    ///
    /// Upstream: `cuda/carveout.zig:167  pub fn release`.
    pub fn release(&mut self, at: usize) {
        if let Some(i) = self.live.iter().position(|r| r.0 == at) {
            self.live.remove(i);
        }
    }

    /// Bytes no live span holds (alignment gaps count as free).
    ///
    /// Upstream: `cuda/carveout.zig:176  pub fn free`.
    #[must_use]
    pub fn free(&self) -> usize {
        let used: usize = self.live.iter().map(|r| r.1).sum();
        self.size - used
    }
}

/// One family's placement geometry without its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Spec {
    ratio: u32,
    row_bytes: u32,
    split: bool,
}

/// What `DevicePool.init` places in a carveout: the families in order
/// (unnamed), page, TP world, the free spans (a copy).
///
/// Upstream: `placement.zig:10  pub const Placement`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    fams: Vec<Spec>,
    pub page: u32,
    pub world: u32,
    pub spans: Spans,
}

impl Placement {
    /// Upstream: `placement.zig:17  pub fn of`.
    #[must_use]
    pub fn of(layout: &PoolLayout<'_>, world: u32, spans: Spans) -> Placement {
        let fams = layout
            .families
            .iter()
            .map(|f| Spec { ratio: f.ratio, row_bytes: f.row_bytes, split: f.split })
            .collect();
        Placement { fams, page: layout.page, world, spans }
    }

    /// The families, named "" (a fresh `Vec` over this placement's specs).
    fn families(&self) -> Vec<Family<'_>> {
        self.fams
            .iter()
            .map(|f| Family { name: "", ratio: f.ratio, row_bytes: f.row_bytes, split: f.split })
            .collect()
    }

    /// Bytes a `tokens` pool places in the spans (`Pool.familyTensorPages` and
    /// `DevicePool.carvedBytes`, no pool built).
    ///
    /// Upstream: `placement.zig:32  pub fn carved`.
    #[must_use]
    pub fn carved(&self, tokens: u64) -> u64 {
        let mut spans = self.spans.clone();
        let npages = tokens / u64::from(self.page);
        let mut n: u64 = 0;
        for f in &self.fams {
            let pages = if f.split && self.world > 1 {
                npages / u64::from(self.world) + 2
            } else {
                npages + 1
            };
            let page_rows = u64::from(self.page / f.ratio);
            let len = pages * page_rows * u64::from(f.row_bytes);
            if spans.take(usize::try_from(len).unwrap_or(usize::MAX)).is_some() {
                n += len;
            }
        }
        n
    }

    /// The most any pool can place: the spans' free bytes.
    ///
    /// Upstream: `placement.zig:45  pub fn cap`.
    #[must_use]
    pub fn cap(&self) -> u64 {
        self.spans.free() as u64
    }
}

/// The load-time hint: the largest whole-page pool that passes `serveCheck`
/// with its own placement (0: none).
///
/// Upstream: `placement.zig:51  pub fn largestAtLoad`.
#[must_use]
pub fn largest_at_load(k: &Knobs, m: &Measured, p: &Placement) -> u64 {
    let fams = p.families();
    let layout = PoolLayout { families: &fams, page: p.page };
    let world = p.world;
    let step = step_of(&layout, world);
    let per = kv_budget::token_bytes(&layout, world);
    // no pool past this fits even with the whole carveout carved; one more
    // step covers rounding
    let mut tokens = kv_budget::largest_pool(m.avail_gib + gib(p.cap()), m.terms, k.hard_gib, per) / step * step + step;
    while tokens > 0 {
        let mut at = *m;
        at.carved = p.carved(tokens);
        if kv_budget::serve_check(k, &at, &layout, world, tokens).ok {
            return tokens;
        }
        tokens -= step;
    }
    0
}

/// The post-boot hint: the largest whole-page pool whose device part leaves
/// the measured worst point >= hard.
///
/// Upstream: `placement.zig:67  pub fn largestAfterBoot`.
#[must_use]
pub fn largest_after_boot(worst: f64, hard: f64, device_gib: f64, p: &Placement) -> u64 {
    let fams = p.families();
    let layout = PoolLayout { families: &fams, page: p.page };
    let world = p.world;
    let step = step_of(&layout, world);
    let per = kv_budget::token_bytes(&layout, world);
    let room = (worst - hard + device_gib + gib(p.cap())).max(0.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mut tokens = (room * kv_budget::GIB / per).floor() as u64 / step * step + step;
    while tokens > 0 {
        if worst - (device_gib_of(p, tokens) - device_gib) >= hard {
            return tokens;
        }
        tokens -= step;
    }
    0
}

/// GiB of a `tokens` pool outside the carveout, as `serveCheck` charges it.
///
/// Upstream: `placement.zig:79  fn deviceGib`.
fn device_gib_of(p: &Placement, tokens: u64) -> f64 {
    let fams = p.families();
    let layout = PoolLayout { families: &fams, page: p.page };
    let bytes = kv_budget::pool_bytes(&layout, p.world, tokens);
    gib(bytes - p.carved(tokens).min(bytes))
}

/// Tokens in a whole page of every residue (`serveCheck`'s step).
///
/// Upstream: `placement.zig:85  fn stepOf`.
fn step_of(layout: &PoolLayout<'_>, world: u32) -> u64 {
    let mut split = false;
    for f in layout.families {
        split = split || (f.split && world > 1);
    }
    u64::from(layout.page) * if split { u64::from(world) } else { 1 }
}

/// Upstream: `placement.zig:91  fn gib`.
fn gib(bytes: u64) -> f64 {
    bytes as f64 / kv_budget::GIB
}

/// The three published config fields of #3592's checkpoint: 40 layers, KV
/// sources 2/8/14/20, 43 compress ratios.
///
/// Upstream: `placement.zig:96  const Pinned`.
pub struct Pinned {
    layers: u32,
}

impl Default for Pinned {
    fn default() -> Self {
        Pinned { layers: 40 }
    }
}

impl Pinned {
    const RATIOS: [u32; 43] = [
        0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 0, 0, 0,
    ];

    #[must_use]
    pub fn new() -> Pinned {
        Pinned::default()
    }
}

impl KvConfig for Pinned {
    fn layers(&self) -> u32 {
        self.layers
    }

    fn is_kv_source(&self, layer: u32) -> bool {
        layer == 2 || layer == 8 || layer == 14 || layer == 20
    }

    fn compress_ratio(&self, layer: u32) -> u32 {
        Self::RATIOS[layer as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_budget::Serve;
    use crate::kv_device::carved_bytes;
    use tensorfold_core::session_pool::Pool;

    fn pool_of(l: &KvLayout) -> (Vec<Family<'_>>, u32) {
        (l.families(), l.opts.page)
    }

    /// Mirrors `placement.zig:110`: placement at any size matches
    /// `DevicePool.carvedBytes` over the real pool.
    #[test]
    fn placement_matches_device_carved_bytes() {
        let l = KvLayout::from_config(&Pinned::new(), Options { split: true, ..Options::default() }).unwrap();
        let (fams, page) = pool_of(&l);
        let layout = KvLayout::pool_with(&fams, page);
        let spans = Spans::new(1792 << 20);
        let p = Placement::of(&layout, 2, spans.clone());
        for tokens in [512u64, 3_000_320, 9_809_408, 10_072_064] {
            let pool = Pool::init(layout, tokens, 2, 0).unwrap();
            assert_eq!(carved_bytes(&pool, Some(&spans)), p.carved(tokens), "tokens {tokens}");
        }
        assert_eq!(p.carved(3_000_320), 1_710_664_704); // 3 comp + 2 index tensors
        assert_eq!(p.carved(10_072_064), 1_470_670_848); // the first comp tensor alone
    }

    struct Stated {
        k: Knobs,
        m: Measured,
        l: KvLayout,
        p: Placement,
    }

    // the pinned fields, FP8, TP=2 split, rank 0, an empty carveout of
    // `spans_size`, 11.25 GiB available, growth 0, dip 0.9
    fn stated(spans_size: usize) -> Stated {
        let l = KvLayout::from_config(&Pinned::new(), Options { split: true, ..Options::default() }).unwrap();
        let (fams, page) = pool_of(&l);
        let layout = KvLayout::pool_with(&fams, page);
        let p = Placement::of(&layout, 2, Spans::new(spans_size));
        Stated {
            k: Knobs { hard_gib: 2.0, ..Knobs::default() },
            m: Measured { rank: 0, avail_gib: 11.25, terms: Serve { growth: 0.0, dip: 0.9 }, carved: 0 },
            l,
            p,
        }
    }

    /// The hint as #3592's head gave it: the current pool's carved bytes
    /// carried to every size.
    ///
    /// Upstream: `placement.zig:132  fn carriedHint`.
    fn carried_hint(s: &Stated, current: u64) -> u64 {
        let mut m = s.m;
        m.carved = s.p.carved(current);
        let (fams, page) = pool_of(&s.l);
        let layout = KvLayout::pool_with(&fams, page);
        kv_budget::serve_check(&s.k, &m, &layout, 2, current).largest_paged
    }

    /// `bootCheck`'s Measured: the current pool's carved bytes, which the
    /// admission decision uses.
    ///
    /// Upstream: `placement.zig:140  fn atCurrent`.
    fn at_current(s: &Stated) -> Measured {
        let mut m = s.m;
        m.carved = s.p.carved(3_000_320);
        m
    }

    /// Upstream: `placement.zig:146  fn passes`.
    fn passes(s: &Stated, tokens: u64) -> bool {
        let mut m = s.m;
        m.carved = s.p.carved(tokens);
        let (fams, page) = pool_of(&s.l);
        let layout = KvLayout::pool_with(&fams, page);
        kv_budget::serve_check(&s.k, &m, &layout, 2, tokens).ok
    }

    /// Mirrors `placement.zig:153`: the largest-pool hint recomputes placement
    /// at its own size (the 10,072,064-token case).
    #[test]
    fn largest_pool_hint_recomputes_placement() {
        let s = stated(1792 << 20);
        assert_eq!(carried_hint(&s, 3_000_320), 10_072_064); // the carried figure
        assert!(!passes(&s, 10_072_064)); // which the load-time check refuses (worst 1.78 GiB)
        let hint = largest_at_load(&s.k, &at_current(&s), &s.p);
        assert_eq!(hint, 9_809_408);
        assert!(passes(&s, hint));
        assert!(!passes(&s, hint + 512));
    }

    /// Mirrors `placement.zig:163`: a planted control: a 64 MiB carveout holds
    /// no tensor at either size, so the carried figure is right.
    #[test]
    fn planted_small_carveout_control() {
        let s = stated(64 << 20);
        assert_eq!(s.p.carved(3_000_320), 0);
        let old = carried_hint(&s, 3_000_320);
        assert_eq!(old, 8_458_240);
        assert!(passes(&s, old));
        assert_eq!(old, largest_at_load(&s.k, &at_current(&s), &s.p));
        assert!(!passes(&s, old + 512));
    }

    /// Mirrors `placement.zig:173`: a 16 GiB carveout: the carried figure
    /// passes but is not the largest at its own placement.
    #[test]
    fn large_carveout_hint_is_larger_at_own_placement() {
        let s = stated(16 << 30);
        let old = carried_hint(&s, 3_000_320);
        assert_eq!(old, 11_458_560);
        assert!(passes(&s, old));
        let hint = largest_at_load(&s.k, &at_current(&s), &s.p);
        assert_eq!(hint, 22_368_768);
        assert!(passes(&s, hint));
        assert!(!passes(&s, hint + 512));
    }

    /// Mirrors `placement.zig:184`: the post-boot hint holds the measured
    /// worst point and reprices placement at each size.
    #[test]
    fn post_boot_hint_reprices_placement() {
        let s = stated(1792 << 20);
        let (fams, page) = pool_of(&s.l);
        let layout = KvLayout::pool_with(&fams, page);
        let pool = kv_budget::pool_bytes(&layout, 2, 3_000_320);
        let device_gib = gib(pool - s.p.carved(3_000_320));
        // measured worst = the load-time prediction: the same pool is the
        // largest at its own placement
        let worst = kv_budget::worst_at(11.25, device_gib, Serve { growth: 0.0, dip: 0.9 });
        assert_eq!(largest_after_boot(worst, 2.0, device_gib, &s.p), 9_809_408);
        // the carried estimate (pool + room at the full price, the placement
        // held): its whole pages fail the check
        let carried = kv_budget::after_boot(11.25, device_gib, 11.25 - device_gib, 0.0, 0.9, 2.0, 3_000_320, 1060.0).largest;
        assert_eq!(carried, 10_072_083);
        assert!(!passes(&s, carried / 512 * 512));
    }

    /// Port-added: spans' release and free arithmetic mirrors
    /// `cuda/carveout.zig:141`.
    #[test]
    fn spans_first_fit_and_release() {
        let mut s = Spans::new(4096);
        assert_eq!(s.take(0), None);
        assert_eq!(s.take(1024), Some(0));
        assert_eq!(s.take(1024), Some(1024));
        assert_eq!(s.take(4096), None);
        assert_eq!(s.free(), 2048);
        s.release(0);
        // the freed 1024-byte hole is too small for 2048 and the live span is
        // 256-aligned, so the next fit lands after it
        assert_eq!(s.take(2048), Some(2048));
        assert_eq!(s.free(), 1024);
    }
}

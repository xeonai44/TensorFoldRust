//! Qwen3.5 CUDA prompt states for the shared cache, pinned on the host.
//!
//! Port of the host copy/layout/restore half of
//! `zig/src/families/qwen3_5/cuda_reuse.zig` (lines 1-330) over the safe host
//! device seam. Lazy saves, device-resident saves and the zero-copy host
//! cache (`cuda_keep.zig`) stay out of this slice; the contiguous/paged host
//! copies and their image are byte-for-byte.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use tensorfold_core::state_walk::{Device as WalkDevice, Kept, Part as WalkPart};

use crate::cuda_host::{
    drain_then_free, retain_pinned, synchronize_stream, Copy2D, Device, DeviceBuffer, HostBuffer,
    HostError, ReuseError,
};
use crate::cuda_sm110::{Geometry, HEAD_DIM};

/// A cache's attention rows: bf16, or e4m3 with an fp32 scale each.
///
/// Upstream: `cuda_reuse.zig:15  pub const Format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Bf16,
    Fp8,
}

/// An image a kept state's prompt holds: the row its placeholders start at,
/// its identity.
///
/// Upstream: `cuda_reuse.zig:22  pub const Seen`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seen {
    pub at: u32,
    pub id: u64,
}

/// One kept state: its bytes, the position it stands at, its rotary shift,
/// its cache format and images.
///
/// Upstream: `cuda_reuse.zig:25  pub const Copy`.
#[derive(Clone, Debug)]
pub struct Copy {
    pub host: HostBuffer,
    /// The bytes in device memory (`Target.device`); `host` is empty then.
    pub dev: Option<DeviceBuffer>,
    pub len: u64,
    pub at: usize,
    pub delta: i32,
    pub format: Format,
    pub images: Vec<Seen>,
    /// A restore's queued copies may still read `host`: a drop keeps it until
    /// they are done.
    pub reading: bool,
    /// Where `host` goes once drained: the target's spare list (`true`), else
    /// freed.
    pub pooled: bool,
}

impl Copy {
    /// The bytes the copy holds room for, where they are.
    ///
    /// Upstream: `cuda_reuse.zig:41  pub fn room`.
    #[must_use]
    pub fn room(&self) -> usize {
        match &self.dev {
            Some(b) => b.len,
            None => self.host.len,
        }
    }
}

/// The engine's host cache format; an engine without fp8 caches keeps bf16
/// rows.
///
/// Upstream: `cuda_reuse.zig:16  pub fn formatOf`.
#[must_use]
pub fn format_of(e: &Engine) -> Format {
    if e.kv8 { Format::Fp8 } else { Format::Bf16 }
}

/// The host engine's fields the kept-state slice reads.
///
/// Upstream: `cuda_engine.zig  Engine` (the host slice).
#[derive(Clone)]
pub struct Engine {
    pub device: Rc<dyn Device>,
    pub g: Geometry,
    pub kv8: bool,
}

impl Engine {
    /// `e.stream.synchronize()` through the copy-source wrapper.
    ///
    /// # Errors
    /// The stream's refusal.
    pub fn stream_synchronize(&self) -> Result<(), HostError> {
        synchronize_stream(&self.device)
    }
}

/// A stream's paged cache view.
///
/// Upstream: `cuda_cache.zig:55  pub const Paged`.
#[derive(Clone, Debug)]
pub struct Paged {
    pub base: u64,
    pub table: DeviceBuffer,
    pub ids: Vec<u32>,
    pub tokens: usize,
    pub own_ids: bool,
}

/// A stream's host cache.
///
/// Upstream: `cuda_cache.zig  Cache` (the host slice).
#[derive(Clone, Debug)]
pub struct Cache {
    pub cap: usize,
    pub len: usize,
    pub last: Option<u32>,
    pub pend: usize,
    pub delta: i32,
    pub paged: Option<Paged>,
    pub state: DeviceBuffer,
    pub kv: DeviceBuffer,
}

impl Cache {
    /// Lands the pending kept rows; the host cache keeps none pending.
    pub fn flush(&mut self, _e: &Engine) {}
}

/// The engine, the streams' caches a save copies, and their prompts' images.
///
/// Upstream: `cuda_reuse.zig:48  pub const Target`.
pub struct Target {
    pub engine: Engine,
    pub caches: HashMap<u64, Rc<RefCell<Cache>>>,
    pub seen: HashMap<u64, Vec<Seen>>,
    pub ctx: bool,
    pub device: bool,
    pub spares: crate::cuda_spares::Spares,
}

impl Target {
    #[must_use]
    pub fn new(engine: Engine) -> Target {
        Target {
            engine,
            caches: HashMap::new(),
            seen: HashMap::new(),
            ctx: false,
            device: false,
            spares: crate::cuda_spares::Spares::default(),
        }
    }

    /// Whether saves go to device memory: an integrated GPU whose states no
    /// disk tier reads on the host.
    ///
    /// Upstream: `cuda_reuse.zig:59  pub fn onDevice`.
    #[must_use]
    pub fn on_device(&self) -> bool {
        self.device && !self.ctx
    }

    /// Copy the stream's state after `at` prompt tokens.
    ///
    /// Upstream: `cuda_reuse.zig:162  pub fn save`.
    ///
    /// # Errors
    /// `NoStream`, `UnknownStream`, `NotAtMark`, or a copy refusal.
    pub fn save(&mut self, owner: u64, at: u32) -> Result<Copy, ReuseError> {
        let cache = self
            .caches
            .get(&owner)
            .cloned()
            .ok_or(ReuseError::UnknownStream)?;
        let mut cache = cache.borrow_mut();
        let seen = self.seen.get(&owner).cloned().unwrap_or_default();
        let engine = self.engine.clone();
        save_cache(
            &engine,
            &mut cache,
            at as usize,
            &seen,
            self.on_device(),
            Some(&mut self.spares),
        )
    }

    /// Make the stream's cache the kept state's.
    ///
    /// Upstream: `cuda_reuse.zig:228  pub fn restore`.
    ///
    /// # Errors
    /// `NoStream`, `UnknownStream`, or the restore's refusal.
    pub fn restore(&mut self, owner: u64, copy: &mut Copy) -> Result<(), ReuseError> {
        let cache = self
            .caches
            .get(&owner)
            .cloned()
            .ok_or(ReuseError::UnknownStream)?;
        let mut cache = cache.borrow_mut();
        let seen = self.seen.get(&owner).cloned().unwrap_or_default();
        restore_cache(&self.engine, &mut cache, copy, &seen)
    }

    /// Free a kept state's copy, returning its buffer to the spares or
    /// quarantining it while a restore may still read it.
    ///
    /// Upstream: `cuda_reuse.zig:245  pub fn drop` / `:251 dropCopy`.
    pub fn drop_copy(&mut self, mut copy: Copy) {
        let engine = self.engine.clone();
        drop_copy_pool(&engine, Some(&mut self.spares), &mut copy);
    }
}

/// One piece of a stream's state: its offset in the state or key/value
/// buffer, its length.
///
/// Upstream: `cuda_reuse.zig:64  pub const Piece`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub kv: bool,
    pub off: usize,
    pub len: usize,
}

/// A state's pieces by index, any geometry: the state, then each (layer,
/// key/value, head)'s first `at` rows.
///
/// Upstream: `cuda_reuse.zig:67  pub const Layout`.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub g: Geometry,
    pub format: Format,
    pub cap: usize,
    pub at: usize,
}

impl Layout {
    fn parts(self) -> usize {
        if self.format == Format::Fp8 { 2 } else { 1 }
    }

    /// Upstream: `cuda_reuse.zig:74  pub fn count`.
    #[must_use]
    pub fn count(self) -> usize {
        1 + self.g.attentions() * 2 * self.g.kv_heads * self.parts()
    }

    /// Piece `i`: qwen35.cu's layout, or qwen35_kv8.cu's.
    ///
    /// Upstream: `cuda_reuse.zig:78  pub fn piece`.
    #[must_use]
    pub fn piece(self, i: usize) -> Piece {
        if i == 0 {
            return Piece {
                kv: false,
                off: 0,
                len: self.g.state_bytes(),
            };
        }
        let j = (i - 1) / self.parts();
        let kvh = self.g.kv_heads;
        let block = j % (2 * kvh);
        let layer = j / (2 * kvh);
        match self.format {
            Format::Bf16 => Piece {
                kv: true,
                off: (layer * 2 * kvh + block) * self.cap * HEAD_DIM * 2,
                len: self.at * HEAD_DIM * 2,
            },
            Format::Fp8 => {
                let base = layer * 2 * kvh * self.cap * (HEAD_DIM + 4);
                if (i - 1) % 2 == 0 {
                    Piece {
                        kv: true,
                        off: base + block * self.cap * HEAD_DIM,
                        len: self.at * HEAD_DIM,
                    }
                } else {
                    Piece {
                        kv: true,
                        off: base
                            + 2 * kvh * self.cap * HEAD_DIM
                            + block * self.cap * 4,
                        len: self.at * 4,
                    }
                }
            }
        }
    }

    /// The bytes a save at `at` takes.
    ///
    /// Upstream: `cuda_reuse.zig:99  pub fn total`.
    #[must_use]
    pub fn total(self) -> u64 {
        (0..self.count())
            .map(|i| self.piece(i).len as u64)
            .sum()
    }

    /// The key/value buffer's bytes at `cap`.
    ///
    /// Upstream: `cuda_reuse.zig:106  pub fn kvBytes`.
    #[must_use]
    pub fn kv_bytes(self) -> usize {
        let row = if self.format == Format::Fp8 {
            HEAD_DIM + 4
        } else {
            HEAD_DIM * 2
        };
        self.g.attentions() * 2 * self.g.kv_heads * self.cap * row
    }
}

/// Piece `i` as a walk part: its bytes in the cache, or with a page table a
/// span a page (the copy keeps them in a row).
fn part_of(cache: &Cache, l: Layout, i: usize, p: Piece) -> WalkPart<u64> {
    let buf = if p.kv {
        cache.kv.ptr
    } else {
        cache.state.ptr
    };
    let Some(pg) = &cache.paged else {
        return WalkPart {
            live: buf + p.off as u64,
            len: p.len,
            span: 0,
            page: 0,
            from: 0,
        };
    };
    if !p.kv {
        return WalkPart {
            live: buf + p.off as u64,
            len: p.len,
            span: 0,
            page: 0,
            from: 0,
        };
    }
    let in_page = Layout {
        g: l.g,
        format: l.format,
        cap: pg.tokens,
        at: pg.tokens,
    };
    let q = in_page.piece(i);
    WalkPart {
        live: pg.base + q.off as u64,
        len: p.len,
        span: q.len,
        page: in_page.kv_bytes() as u64,
        from: 0,
    }
}

/// Pieces 0..`n` of `cache` to (`out`) or from `copy`'s bytes.
fn walk_kept(
    e: &Engine,
    cache: &Cache,
    l: Layout,
    copy: &Copy,
    n: usize,
    out: bool,
) -> Result<(), ReuseError> {
    let ids: &[u32] = match &cache.paged {
        Some(pg) => &pg.ids,
        None => &[],
    };
    let mut off = 0usize;
    for i in 0..n {
        let p = l.piece(i);
        let part = part_of(cache, l, i, p);
        let base = copy.host.ptr + off as u64;
        WalkDevice::each(
            &[part],
            ids,
            Kept {
                base,
                ..Kept::default()
            },
            |live, kept, len| {
                let res = if out {
                    e.device.copy_dtoh(kept, live, len)
                } else {
                    e.device.copy_htod(live, kept, len)
                };
                res.map_err(|_| tensorfold_core::state_walk::Error::Overflow)
            },
        )
        .map_err(|_| ReuseError::NotReady)?;
        off += p.len;
    }
    Ok(())
}

/// Whether a cache's keys and values go a page a copy: bf16 pages.
fn whole_pages(cache: &Cache, l: Layout) -> bool {
    cache.paged.is_some() && l.format == Format::Bf16 && l.at > 0
}

/// Where pages of a copy go.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    Save,
    Restore,
}

/// Every bf16 piece's rows from `at`'s pages, one 2D copy a page.
fn page_copies(
    e: &Engine,
    cache: &Cache,
    l: Layout,
    copy: &Copy,
    off: usize,
    way: Way,
) -> Result<(), ReuseError> {
    let Some(pg) = &cache.paged else {
        return Ok(());
    };
    let row = HEAD_DIM * 2;
    let page_bytes = Layout {
        g: l.g,
        format: l.format,
        cap: pg.tokens,
        at: pg.tokens,
    }
    .kv_bytes();
    let pieces = l.count() - 1;
    let mut p = 0usize;
    while p * pg.tokens < l.at {
        let rows = pg.tokens.min(l.at - p * pg.tokens);
        let dev = pg.base + pg.ids[p] as u64 * page_bytes as u64;
        let o = off + p * pg.tokens * row;
        let host = copy.host.ptr + o as u64;
        let m = match way {
            Way::Save => Copy2D {
                src: dev,
                src_pitch: pg.tokens * row,
                dst: host,
                dst_pitch: l.at * row,
                width: rows * row,
                height: pieces,
            },
            Way::Restore => Copy2D {
                src: host,
                src_pitch: l.at * row,
                dst: dev,
                dst_pitch: pg.tokens * row,
                width: rows * row,
                height: pieces,
            },
        };
        e.device
            .copy_2d(&m)
            .map_err(|_| ReuseError::NotReady)?;
        p += 1;
    }
    Ok(())
}

/// Whether a request's images match a kept state's: the same identities at
/// the same rows, for every image before `at`.
///
/// Upstream: `cuda_reuse.zig:186  pub fn sameImages`.
#[must_use]
pub fn same_images(kept: &[Seen], request: &[Seen], at: usize) -> bool {
    let mut n = 0usize;
    for r in request {
        if r.at as usize >= at {
            continue;
        }
        if n >= kept.len() || kept[n].at != r.at || kept[n].id != r.id {
            return false;
        }
        n += 1;
    }
    n == kept.len()
}

/// The pieces a host copy at `at` holds in the engine's cache format.
///
/// Upstream: `cuda_reuse.zig:198  pub fn layoutOf`.
#[must_use]
pub fn layout_of(e: &Engine, at: usize) -> Layout {
    Layout {
        g: e.g,
        format: format_of(e),
        cap: 0,
        at,
    }
}

/// Host bytes a save at `at` takes.
///
/// Upstream: `cuda_reuse.zig:204  pub fn bytes`.
#[must_use]
pub fn bytes(target: &Target, at: u32) -> u64 {
    Layout {
        g: target.engine.g,
        format: format_of(&target.engine),
        cap: 0,
        at: at as usize,
    }
    .total()
}

/// A copy of `cache` at `at` rows, on the host, naming its prompt's images.
///
/// Upstream: `cuda_reuse.zig:216  pub fn saveCache`.
///
/// # Errors
/// `NotAtMark`, `KeptOnDevice`, or a copy refusal.
pub fn save_cache(
    e: &Engine,
    cache: &mut Cache,
    at: usize,
    seen: &[Seen],
    device: bool,
    mut pool: Option<&mut crate::cuda_spares::Spares>,
) -> Result<Copy, ReuseError> {
    if cache.len != at || cache.last.is_some() || at > cache.cap {
        return Err(ReuseError::NotAtMark);
    }
    cache.flush(e);
    let l = Layout {
        g: e.g,
        format: format_of(e),
        cap: cache.cap,
        at,
    };
    if device {
        // integrated-GPU saves stay a device gap
        return Err(ReuseError::Invalid);
    }
    let images: Vec<Seen> = seen
        .iter()
        .copied()
        .filter(|im| (im.at as usize) < at)
        .collect();
    let len = l.total() as usize;
    let pooled = pool.is_some();
    let host = crate::cuda_spares::pin(pool.as_deref_mut(), e.device.as_ref(), len)?;
    let copy = Copy {
        host,
        dev: None,
        len: len as u64,
        at,
        delta: cache.delta,
        format: l.format,
        images,
        reading: false,
        pooled,
    };
    let result = (|| -> Result<(), ReuseError> {
        let whole = whole_pages(cache, l);
        walk_kept(
            e,
            cache,
            l,
            &copy,
            if whole { 1 } else { l.count() },
            true,
        )?;
        if whole {
            page_copies(e, cache, l, &copy, l.piece(0).len, Way::Save)?;
        }
        e.stream_synchronize()?;
        Ok(())
    })();
    if let Err(err) = result {
        drain_then_free(&e.device, pool, copy.host);
        return Err(err);
    }
    Ok(copy)
}

/// Whether `cache` can take the kept state.
///
/// Upstream: `cuda_reuse.zig:262  fn restorable`.
#[must_use]
pub fn restorable(e: &Engine, cache: &Cache, copy: &Copy, seen: &[Seen]) -> bool {
    if copy.format != format_of(e) || copy.at >= cache.cap {
        return false;
    }
    let l = Layout {
        g: e.g,
        format: copy.format,
        cap: cache.cap,
        at: copy.at,
    };
    copy.len == l.total()
        && copy.room() >= copy.len as usize
        && same_images(&copy.images, seen, copy.at)
}

/// Make `cache` the kept state's.
///
/// Upstream: `cuda_reuse.zig:273  pub fn restoreCache`.
///
/// # Errors
/// `KeptCacheFormat`, `BadReuse`, or a copy/sync refusal.
pub fn restore_cache(
    e: &Engine,
    cache: &mut Cache,
    copy: &mut Copy,
    seen: &[Seen],
) -> Result<(), ReuseError> {
    if copy.format != format_of(e) {
        return Err(ReuseError::KeptCacheFormat);
    }
    if !restorable(e, cache, copy, seen) {
        return Err(ReuseError::BadReuse);
    }
    let l = Layout {
        g: e.g,
        format: copy.format,
        cap: cache.cap,
        at: copy.at,
    };
    // the copies read the kept state until the stream drains: a restore that
    // fails before then leaves it marked
    copy.reading = true;
    let result = (|| -> Result<(), ReuseError> {
        let whole = whole_pages(cache, l);
        walk_kept(
            e,
            cache,
            l,
            copy,
            if whole { 1 } else { l.count() },
            false,
        )?;
        if whole {
            page_copies(e, cache, l, copy, l.piece(0).len, Way::Restore)?;
        }
        e.stream_synchronize()?;
        Ok(())
    })();
    if let Err(err) = result {
        if e.stream_synchronize().is_ok() {
            copy.reading = false;
        }
        return Err(err);
    }
    copy.reading = false;
    cache.len = copy.at;
    cache.last = None;
    cache.pend = 0;
    cache.delta = copy.delta;
    Ok(())
}

/// Frees a kept state's copy: a pool-less free or target drop.
fn drop_copy_pool(
    e: &Engine,
    pool: Option<&mut crate::cuda_spares::Spares>,
    copy: &mut Copy,
) {
    if copy.reading && e.stream_synchronize().is_ok() {
        copy.reading = false;
    }
    if copy.reading {
        retain_pinned(e.device.clone(), copy.host);
    } else if copy.pooled {
        crate::cuda_spares::release(pool, e.device.as_ref(), copy.host);
    } else {
        e.device.host_free(copy.host);
    }
}

/// Free a kept state's copy (no target spare list; direct saves).
///
/// Upstream: `cuda_reuse.zig:251  pub fn dropCopy`.
pub fn drop_copy(e: &Engine, copy: &mut Copy) {
    drop_copy_pool(e, None, copy);
}

/// A host buffer freed directly (for tests calling `blankCopy` without a
/// pool).
pub fn free_host(e: &Engine, host: HostBuffer) {
    e.device.host_free(host);
}

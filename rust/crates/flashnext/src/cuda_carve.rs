//! `TF_CUDA_CARVEOUT=1` (`cuda/carveout.zig`): a contiguous cache's first
//! attention planes in the carveout.
//!
//! Port of the host plan/placement of
//! `zig/src/families/flashnext/cuda_carve.zig` (141 lines): `Counts`, `fit`,
//! `kept`, `planeBytes`, `Plan`/`Carved`, `openWith`'s settings/rank refusals
//! and the span placement over the safe device seam. The DRM/daemon carveout
//! itself stays device-bound.

use std::cell::RefCell;
use std::rc::Rc;

use crate::cuda_heads::Heads;
use crate::cuda_host::{Device, DeviceBuf, DeviceError};
use crate::cuda_pages::Part;
use crate::cuda_prompt_wt::{ATTN_N, INDEX_DIM};

/// `cuda.carveout.alignment`.
pub const ALIGNMENT: usize = 256;
/// `cuda.carveout.default_bytes`: what GB10's display reservation holds with
/// room to spare.
pub const DEFAULT_BYTES: usize = 1792 << 20;
/// `cuda.carveout.row_bytes`: the unit a carveout's size rounds down to.
pub const ROW_BYTES: usize = 4096 * 32 / 8;

/// Planes of each part a cache keeps in the carveout, by `Part`: those of its
/// first `n` attention layers.
///
/// Upstream: `cuda_carve.zig:16  pub const Counts`.
pub type Counts = [usize; 4];

/// Bytes one attention layer's `part` takes in a contiguous cache of `cap`
/// tokens.
///
/// Upstream: `cuda_carve.zig:19  pub fn planeBytes`.
#[must_use]
pub fn plane_bytes(part: Part, cap: usize, h: Heads) -> usize {
    match part {
        Part::Key | Part::Value => cap * h.kv_row(),
        Part::Index => cap * INDEX_DIM * 2,
        Part::Pooled => cap.div_ceil(4) * INDEX_DIM * 2,
    }
}

fn al(n: usize) -> usize {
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
    let pair = al(plane_bytes(Part::Key, window, h)) + al(plane_bytes(Part::Value, window, h));
    let pairs = ATTN_N.min(left / pair);
    n[Part::Key.index()] = pairs;
    n[Part::Value.index()] = pairs;
    left -= pairs * pair;
    for part in [Part::Index, Part::Pooled] {
        let each = al(plane_bytes(part, window, h));
        n[part.index()] = ATTN_N.min(left / each);
        left -= n[part.index()] * each;
    }
    n
}

/// Bytes the planes `n` take at `cap` tokens: what a cache of that size
/// leaves out of device memory.
///
/// Upstream: `cuda_carve.zig:47  pub fn kept`.
#[must_use]
pub fn kept(n: Counts, cap: usize, h: Heads) -> usize {
    Part::ALL
        .iter()
        .map(|&part| n[part.index()] * plane_bytes(part, cap, h))
        .sum()
}

/// The carveout settings' texts.
///
/// Upstream: `cuda/carveout.zig:52  pub const Settings` (the host slice).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Settings<'a> {
    pub flag: bool,
    pub on: Option<&'a str>,
    pub mib: Option<&'a str>,
}

/// What the settings ask for as a byte count, None when off.
///
/// Upstream: `cuda/carveout.zig:78  pub fn requested`.
///
/// # Errors
/// [`CarveError::InvalidEnvironment`] for a malformed on switch, or the
/// carveout size refusals.
pub fn requested(settings: Settings<'_>) -> Result<Option<usize>, CarveError> {
    if !settings.flag {
        if let Some(on) = settings.on {
            if on != "0" && on != "1" {
                return Err(CarveError::InvalidEnvironment);
            }
        }
    }
    let wanted = settings.flag || settings.on == Some("1");
    if !wanted {
        return Ok(None);
    }
    let mut bytes = DEFAULT_BYTES;
    if let Some(mib) = settings.mib {
        if !mib.is_empty() {
            let n: usize = mib.parse().map_err(|_| CarveError::InvalidCharacter)?;
            bytes = n.checked_mul(1 << 20).ok_or(CarveError::Overflow)?;
        }
    }
    let bytes = bytes / ROW_BYTES * ROW_BYTES;
    if bytes == 0 {
        return Err(CarveError::CarveoutTooSmall);
    }
    Ok(Some(bytes))
}

/// The carveout open refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CarveError {
    InvalidEnvironment,
    InvalidCharacter,
    Overflow,
    CarveoutTooSmall,
    FlashNextCarveoutUnsupported,
}

impl std::fmt::Display for CarveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            CarveError::InvalidEnvironment => "InvalidEnvironment",
            CarveError::InvalidCharacter => "InvalidCharacter",
            CarveError::Overflow => "Overflow",
            CarveError::CarveoutTooSmall => "CarveoutTooSmall",
            CarveError::FlashNextCarveoutUnsupported => {
                "FlashNextCarveoutUnsupported"
            }
        })
    }
}

impl std::error::Error for CarveError {}

/// `openWith`'s host admission: requested bytes (None when off), refused on
/// tp != 1 before any context work.
///
/// Upstream: `cuda_carve.zig:129  pub fn openWith`.
///
/// # Errors
/// [`CarveError::FlashNextCarveoutUnsupported`] for tp != 1, or the settings
/// refusal.
pub fn open_with(
    settings: Settings<'_>,
    tp: usize,
) -> Result<Option<usize>, CarveError> {
    let Some(want) = requested(settings)? else {
        return Ok(None);
    };
    if tp != 1 {
        return Err(CarveError::FlashNextCarveoutUnsupported);
    }
    Ok(Some(want))
}

/// First-fit placement of 256-byte aligned spans in `size` bytes (upstream
/// `cuda.carveout.Spans`).
#[derive(Clone, Debug)]
pub struct Spans {
    pub size: usize,
    live: Vec<(usize, usize)>,
}

impl Spans {
    pub const MAX: usize = 64;

    #[must_use]
    pub fn new(size: usize) -> Spans {
        Spans {
            size,
            live: Vec::new(),
        }
    }

    /// The offset of a new span of `len` bytes, or None.
    pub fn take(&mut self, len: usize) -> Option<usize> {
        if len == 0 || self.live.len() >= Self::MAX {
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

    /// Gives back the span at `at`.
    pub fn release(&mut self, at: usize) {
        if let Some(i) = self.live.iter().position(|r| r.0 == at) {
            self.live.remove(i);
        }
    }

    /// Bytes no live span holds.
    #[must_use]
    pub fn free(&self) -> usize {
        let used: usize = self.live.iter().map(|r| r.1).sum();
        self.size - used
    }

    /// Live span count (`carve.spans.n` in the Zig test).
    #[must_use]
    pub fn n(&self) -> usize {
        self.live.len()
    }
}

/// A host carveout over the safe device seam: virtual device address `dev`
/// and `bytes` of span room.
pub struct Carveout<'d> {
    pub d: &'d dyn Device,
    pub dev: u64,
    bytes: usize,
    pub spans: Rc<RefCell<Spans>>,
}

impl<'d> Carveout<'d> {
    #[must_use]
    pub fn new(d: &'d dyn Device, bytes: usize, dev: u64) -> Carveout<'d> {
        Carveout {
            d,
            dev,
            bytes,
            spans: Rc::new(RefCell::new(Spans::new(bytes))),
        }
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[must_use]
    pub fn free_bytes(&self) -> usize {
        self.spans.borrow().free()
    }

    /// A zeroed span of `len` bytes, 256-byte aligned; None when it does not
    /// fit.
    ///
    /// # Errors
    /// The device's fill refusal (the span goes back).
    pub fn take(&self, len: usize) -> Result<Option<DeviceBuf>, DeviceError> {
        let Some(at) = self.spans.borrow_mut().take(len) else {
            return Ok(None);
        };
        let b = DeviceBuf {
            ptr: self.dev + at as u64,
            len,
            borrowed: true,
        };
        if let Err(e) = self.d.fill8(b.ptr, len, 0) {
            self.spans.borrow_mut().release(at);
            return Err(e);
        }
        Ok(Some(b))
    }

    /// Returns a span `take` gave out.
    pub fn give(&self, b: &DeviceBuf) {
        if b.ptr >= self.dev {
            self.spans.borrow_mut().release((b.ptr - self.dev) as usize);
        }
    }
}

/// The carveout and the planes a contiguous cache keeps there, fitted to the
/// engine's own window at load.
///
/// Upstream: `cuda_carve.zig:58  pub const Plan`.
#[derive(Clone, Copy)]
pub struct Plan<'a> {
    pub carve: &'a Carveout<'a>,
    pub n: Counts,
    pub heads: Heads,
}

impl<'a> Plan<'a> {
    /// Upstream: `cuda_carve.zig:64  pub fn of`.
    #[must_use]
    pub fn of(carve: &'a Carveout<'a>, window: usize, h: Heads) -> Plan<'a> {
        Plan {
            carve,
            n: fit(carve.bytes(), window, h),
            heads: h,
        }
    }

    /// The plan's planes for a `cap`-token cache into `into`, zeroed; another
    /// cache holding the carveout: none.
    ///
    /// Upstream: `cuda_carve.zig:68  pub fn take`.
    ///
    /// # Errors
    /// The device's fill/sync refusal.
    pub fn take(&self, into: &mut Carved<'a>, cap: usize) -> Result<(), DeviceError> {
        if self.carve.free_bytes() != self.carve.bytes() {
            return Ok(());
        }
        into.carve = Some(self.carve);
        let k = Part::Key.index();
        let v = Part::Value.index();
        for layer in 0..self.n[k] {
            let key = match self.carve.take(plane_bytes(Part::Key, cap, self.heads))? {
                Some(b) => b,
                None => break,
            };
            into.planes[k][layer] = key;
            into.n[k] += 1; // counted before its value, so a failed take gives it back
            let value = match self.carve.take(plane_bytes(Part::Value, cap, self.heads))? {
                Some(b) => b,
                None => {
                    into.n[k] -= 1;
                    self.carve.give(&key);
                    break;
                }
            };
            into.planes[v][layer] = value;
            into.n[v] += 1;
        }
        for part in [Part::Index, Part::Pooled] {
            let i = part.index();
            for layer in 0..self.n[i] {
                let Some(b) = self.carve.take(plane_bytes(part, cap, self.heads))? else {
                    break;
                };
                into.planes[i][layer] = b;
                into.n[i] += 1;
            }
        }
        // Take zeroes on the legacy stream, which the engine's non-blocking
        // stream never waits on
        self.carve.d.sync()?;
        Ok(())
    }

    /// The startup log's line (host stub: the field reads are preserved).
    pub fn log(&self, window: usize, counted: usize) {
        let _ = (window, counted, kept(self.n, window, self.heads));
    }
}

/// A cache's planes in the carveout, given back when the cache goes.
///
/// Upstream: `cuda_carve.zig:100  pub const Carved`.
#[derive(Clone, Copy)]
pub struct Carved<'a> {
    pub carve: Option<&'a Carveout<'a>>,
    pub planes: [[DeviceBuf; ATTN_N]; 4],
    pub n: Counts,
}

impl Default for Carved<'_> {
    fn default() -> Self {
        Carved {
            carve: None,
            planes: [[DeviceBuf::default(); ATTN_N]; 4],
            n: [0; 4],
        }
    }
}

impl<'a> Carved<'a> {
    /// Its planes of `part`, the first layers'.
    ///
    /// Upstream: `cuda_carve.zig:108  pub fn of`.
    #[must_use]
    pub fn of(&self, part: Part) -> &[DeviceBuf] {
        let i = part.index();
        &self.planes[i][..self.n[i]]
    }

    /// Every plane back to the carveout; the cache's work must have drained.
    ///
    /// Upstream: `cuda_carve.zig:116  pub fn give`.
    pub fn give(&mut self) {
        let Some(carve) = self.carve else {
            return;
        };
        for part in Part::ALL {
            let i = part.index();
            for b in self.planes[i].iter().take(self.n[i]) {
                carve.give(b);
            }
        }
        *self = Carved::default();
    }
}

const _: () = {
    // every plane a span of its own
    assert!(4 * ATTN_N <= Spans::MAX);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_host::Device;
    use crate::cuda_prompt_wt;
    use crate::cuda_seq_bytes as sizes;

    struct NullDevice;
    impl Device for NullDevice {
        fn alloc(&self, len: usize) -> Result<DeviceBuf, DeviceError> {
            Ok(DeviceBuf {
                ptr: 0x1000,
                len,
                borrowed: false,
            })
        }
        fn free(&self, _: &mut DeviceBuf) {}
        fn fill8(&self, _: u64, _: usize, _: u8) -> Result<(), DeviceError> {
            Ok(())
        }
        fn sync(&self) -> Result<(), DeviceError> {
            Ok(())
        }
    }

    /// Mirrors `cuda_carve.zig:150  test "the planes are newSeq's: the attention part of seqBytes"`.
    #[test]
    fn the_planes_are_newseqs_the_attention_part_of_seqbytes() {
        let h = Heads::FULL;
        let wt = cuda_prompt_wt::WINDOW;
        for cap in [1usize, 5, 4096, wt] {
            let each: usize = Part::ALL
                .iter()
                .map(|&p| plane_bytes(p, cap, h))
                .sum();
            let one: usize = Part::ALL
                .iter()
                .map(|&p| plane_bytes(p, 1, h))
                .sum();
            assert_eq!(
                sizes::seq_bytes(cap, h) - sizes::seq_bytes(1, h),
                cuda_prompt_wt::ATTN_N * (each - one)
            );
        }
    }

    /// Mirrors `cuda_carve.zig:161  test "a full window's plan: whole planes, keys and values first"`.
    #[test]
    fn a_full_windows_plan_whole_planes_keys_and_values_first() {
        let h = Heads::FULL;
        let wt = cuda_prompt_wt::WINDOW;
        let lent = fit(2044 << 20, wt, h);
        assert_eq!([3, 3, 7, 3], lent);
        assert_eq!(2032 << 20, kept(lent, wt, h));
        assert_eq!([3, 3, 4, 0], fit(1792 << 20, wt, h));
        assert_eq!([12, 12, 12, 12], fit(2044 << 20, 8192, h));
        assert_eq!([0, 0, 0, 0], fit(0, wt, h));
        assert_eq!([0, 0, 7, 3], fit(511 << 20, wt, h));
    }

    /// Mirrors `cuda_carve.zig:172  test "every cache up to the window takes the window's planes from an empty carveout, in order"`.
    #[test]
    fn every_cache_up_to_the_window_takes_the_windows_planes_from_an_empty_carveout() {
        let room: usize = 2044 << 20;
        let wt = cuda_prompt_wt::WINDOW;
        let n = fit(room, wt, Heads::FULL);
        for cap in [1usize, 3, 4, 5, 2048, 8191, 131_072, wt - 1, wt] {
            let mut s = Spans::new(room);
            for _ in 0..n[Part::Key.index()] {
                assert!(s.take(plane_bytes(Part::Key, cap, Heads::FULL)).is_some());
                assert!(s.take(plane_bytes(Part::Value, cap, Heads::FULL)).is_some());
            }
            for part in [Part::Index, Part::Pooled] {
                for _ in 0..n[part.index()] {
                    assert!(s.take(plane_bytes(part, cap, Heads::FULL)).is_some());
                }
            }
            assert_eq!(kept(n, cap, Heads::FULL), room - s.free());
            assert!(kept(n, cap, Heads::FULL) <= kept(n, wt, Heads::FULL));
        }
    }

    /// Mirrors `cuda_carve.zig:183  test "a cache's carved planes, by part"`.
    #[test]
    fn a_caches_carved_planes_by_part() {
        let mut c = Carved::default();
        assert_eq!(0, c.of(Part::Key).len());
        c.give();
        c.n = [2, 2, 1, 0];
        assert_eq!(2, c.of(Part::Value).len());
        assert_eq!(1, c.of(Part::Index).len());
        assert_eq!(0, c.of(Part::Pooled).len());
    }

    /// Port-added: settings parse, rank refusal order and alignment.
    #[test]
    fn port_added_settings_rank_refusal_and_spans() {
        assert_eq!(Ok(None), open_with(Settings { flag: false, on: Some("0"), mib: Some("64") }, 2));
        assert_eq!(
            Err(CarveError::InvalidEnvironment),
            open_with(Settings { flag: false, on: Some("yes"), mib: None }, 1)
        );
        assert_eq!(
            Err(CarveError::FlashNextCarveoutUnsupported),
            open_with(Settings { flag: false, on: Some("1"), mib: Some("64") }, 2)
        );
        assert_eq!(
            Ok(Some(64 << 20)),
            open_with(Settings { flag: false, on: Some("1"), mib: Some("64") }, 1)
        );
        let dev = NullDevice;
        let carve = Carveout::new(&dev, 4096, 0x7000_0000);
        let mut s = Spans::new(4096);
        assert_eq!(Some(0), s.take(100));
        assert_eq!(Some(256), s.take(1000));
        s.release(256);
        assert_eq!(Some(256), s.take(512));
        assert_eq!(2, s.n());
        let _ = carve;
    }
}

//! A stream's state after its first `at` prompt tokens, copied to host memory
//! and back: the prompt cache's entries.
//!
//! Host subset of `zig/src/families/flashnext/hip/snapshot.zig` (224 lines)
//! and the host-memory tests of `state_test.zig` (362 lines). Device copies
//! are abstracted as [`MemCopy`] over [`HostCaches`] memory; agreement uses
//! the ported `hip::collective` link. The cache `Pool` lease/unlease/holds
//! host behavior is ported here; engine graph choice (`CachesNotPooled`),
//! failing-allocator walks, device `window`/`cin` buffers and device
//! stream/runtime handles stay gaps.

use crate::hip_cache::Layout;
use tensorfold_hip::collective::{every_rank, Link};

/// Why a snapshot copy or restore was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotError {
    SnapshotNotAtMark,
    SnapshotTooLong,
    SnapshotMismatch,
    /// A copy or fill/sync operation failed (`snapshot.zig:12,16,23,28  hip.runtime.check`).
    HipFailed,
    /// No rank could resume and not every rank could be made fresh.
    GroupStopped,
    /// No rank resumed or one failed; every rank was made fresh and retries.
    RestoreRefused,
    /// This rank holds no saved copy for the restore (`snapshot.zig:205  error.UnknownSnapshot`).
    UnknownSnapshot,
}

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SnapshotError::SnapshotNotAtMark => "SnapshotNotAtMark",
            SnapshotError::SnapshotTooLong => "SnapshotTooLong",
            SnapshotError::SnapshotMismatch => "SnapshotMismatch",
            SnapshotError::HipFailed => "HipFailed",
            SnapshotError::GroupStopped => "GroupStopped",
            SnapshotError::RestoreRefused => "RestoreRefused",
            SnapshotError::UnknownSnapshot => "UnknownSnapshot",
        })
    }
}

impl std::error::Error for SnapshotError {}

/// The memory copies a snapshot performs: device-to-host (`down`),
/// host-to-device (`up`), a fill (`memset`) and a stream sync.
///
/// Upstream: the `hip.Runtime` API calls behind `Copy` (`snapshot.zig:8`).
/// The port keeps the copy seam host-safe so tests can inject failures and a
/// bounce buffer.
pub trait MemCopy {
    /// `dst.len` bytes from device memory.
    ///
    /// # Errors
    /// [`SnapshotError::HipFailed`] when the copy fails.
    fn down(&mut self, dst: &mut [u8], src: &[u8]) -> Result<(), SnapshotError>;

    /// `src` bytes to device memory.
    ///
    /// # Errors
    /// [`SnapshotError::HipFailed`] when the copy fails.
    fn up(&mut self, dst: &mut [u8], src: &[u8]) -> Result<(), SnapshotError>;

    /// Fills device memory with `value`.
    ///
    /// # Errors
    /// [`SnapshotError::HipFailed`] when the fill fails.
    fn memset(&mut self, dst: &mut [u8], value: u8) -> Result<(), SnapshotError>;

    /// Waits for the stream to idle.
    ///
    /// # Errors
    /// [`SnapshotError::HipFailed`] when the sync fails.
    fn sync(&mut self) -> Result<(), SnapshotError>;
}

/// One span of a cache's device memory a state at `at` holds
/// (`snapshot.zig:47  const Region`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub offset: usize,
    pub len: usize,
}

/// The spans of `l` holding the state at `at`: the sparse layers' first `at`
/// rows a kv head at a time, the rest whole (`snapshot.zig:50  fn regions`).
#[must_use]
pub fn regions(l: &Layout, at: usize, ratio: usize) -> Vec<Region> {
    let kv_heads = l.kv_heads;
    let hd_bytes = l.head_dim * l.act;
    let di_bytes = l.index_dim * l.act;
    let mut out = Vec::new();
    let mut base: usize = 0;
    for _ in 0..l.sparse {
        for kv in 0..2 {
            for h in 0..kv_heads {
                out.push(Region {
                    offset: base + kv * l.kv_bytes + h * l.cap * hd_bytes,
                    len: at * hd_bytes,
                });
            }
        }
        out.push(Region {
            offset: base + 2 * l.kv_bytes,
            len: at * di_bytes,
        });
        out.push(Region {
            offset: base + 2 * l.kv_bytes + l.raw_bytes,
            len: at / ratio * di_bytes,
        });
        base += 2 * l.kv_bytes + l.raw_bytes + l.pooled_bytes;
    }
    out.push(Region {
        offset: base,
        len: l.bytes() - base,
    });
    out
}

/// A stream's caches in host memory (`cache.zig`'s `Caches` fields the
/// snapshot code reads; the device handle is omitted).
#[derive(Debug, PartialEq, Eq)]
pub struct HostCaches {
    pub layout: Layout,
    pub mem: Vec<u8>,
    pub len: usize,
    pub pooled: usize,
    pub history: [i64; 2],
    pub id: u32,
    /// This host allocation's identity: the port's stand-in for the
    /// device-buffer base addresses the upstream pool compares in `holds`.
    pub allocation: u64,
}

impl Clone for HostCaches {
    /// Copies the cache bytes into a new host allocation with its own
    /// identity, so a cloned cache does not satisfy `Pool::holds`.
    fn clone(&self) -> HostCaches {
        let mut copy = HostCaches::new(self.layout, 0);
        copy.mem.copy_from_slice(&self.mem);
        copy.len = self.len;
        copy.pooled = self.pooled;
        copy.history = self.history;
        copy.id = self.id;
        copy
    }
}

impl HostCaches {
    /// Fresh caches: zeros, no positions, eos before any row
    /// (`state_test.zig:97  fn caches`).
    #[must_use]
    pub fn new(layout: Layout, eos: i64) -> HostCaches {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        HostCaches {
            mem: vec![0u8; layout.bytes()],
            layout,
            len: 0,
            pooled: 0,
            history: [eos, eos],
            id: 0,
            allocation: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.mem
    }

    #[must_use]
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.mem
    }

    /// Makes the caches a new stream's (`cache.zig:150  Caches.reset`):
    /// zeros, no positions, eos before any row. Stream sync happens in
    /// `Pool::lease`/`restore_fresh`, not here.
    ///
    /// # Errors
    /// [`SnapshotError::HipFailed`] when the fill fails.
    pub fn reset(&mut self, copy: &mut dyn MemCopy, eos: i64) -> Result<(), SnapshotError> {
        copy.memset(&mut self.mem, 0)?;
        self.len = 0;
        self.pooled = 0;
        self.history = [eos, eos];
        Ok(())
    }
}

/// A kept state's bytes on the host (`snapshot.zig:67  pub const Saved`).
pub struct Saved {
    pub at: u32,
    pub pooled: usize,
    pub history: [i64; 2],
    pub main: Vec<u8>,
    pub head: Vec<u8>,
    /// The slot the other ranks keep their own copy under.
    pub slot: u32,
}

impl Saved {
    #[must_use]
    pub fn bytes(&self) -> u64 {
        (self.main.len() + self.head.len()) as u64
    }
}

/// `side`: the part past the sparse layers (the last region) from a side
/// buffer instead (`snapshot.zig:82  fn copyOut`; `forward.Mark`).
fn copy_out(
    copy: &mut dyn MemCopy,
    c: &HostCaches,
    at: usize,
    ratio: usize,
    side: Option<&[u8]>,
) -> Result<Vec<u8>, SnapshotError> {
    let list = regions(&c.layout, at, ratio);
    let n: usize = list.iter().map(|r| r.len).sum();
    let mut out = vec![0u8; n];
    let mut off = 0usize;
    for (i, r) in list.iter().enumerate() {
        let last = i + 1 == list.len();
        let src = match (side, last) {
            (Some(s), true) => s,
            _ => &c.mem[r.offset..r.offset + r.len],
        };
        if src.len() < r.len {
            return Err(SnapshotError::SnapshotMismatch);
        }
        if r.len > 0 {
            copy.down(&mut out[off..off + r.len], &src[..r.len])?;
        }
        off += r.len;
    }
    Ok(out)
}

fn copy_in(
    copy: &mut dyn MemCopy,
    c: &mut HostCaches,
    at: usize,
    ratio: usize,
    bytes: &[u8],
) -> Result<(), SnapshotError> {
    let list = regions(&c.layout, at, ratio);
    let mut off = 0usize;
    for r in &list {
        if off + r.len > bytes.len() {
            return Err(SnapshotError::SnapshotMismatch);
        }
        if r.len > 0 {
            copy.up(&mut c.mem[r.offset..r.offset + r.len], &bytes[off..off + r.len])?;
        }
        off += r.len;
    }
    if off != bytes.len() {
        return Err(SnapshotError::SnapshotMismatch);
    }
    Ok(())
}

/// Saves `c` (and the head's `head`) after `at` prompt tokens; the stream is
/// idle (`snapshot.zig:120  pub fn save`).
///
/// # Errors
/// [`SnapshotError::SnapshotNotAtMark`] when `c.len != at`, or a copy/sync
/// failure.
#[allow(clippy::too_many_arguments, reason = "mirrors upstream save/saveFrom parameters")]
pub fn save(
    copy: &mut dyn MemCopy,
    c: &HostCaches,
    head: Option<&HostCaches>,
    at: usize,
    ratio: usize,
) -> Result<Saved, SnapshotError> {
    copy.sync()?;
    if c.len != at {
        return Err(SnapshotError::SnapshotNotAtMark);
    }
    save_from(copy, c, head, at, ratio, None, c.pooled, c.history)
}

/// The state at `at` inside the last prompt chunk (`forward.Mark`): rows
/// below it from the caches, the rest from `side`
/// (`snapshot.zig:135  pub fn saveMarked`).
///
/// # Errors
/// [`SnapshotError::SnapshotNotAtMark`] when `c.len <= at`, or a copy/sync
/// failure.
#[allow(clippy::too_many_arguments, reason = "mirrors upstream saveMarked's Mark arguments")]
pub fn save_marked(
    copy: &mut dyn MemCopy,
    c: &HostCaches,
    head: Option<&HostCaches>,
    at: usize,
    ratio: usize,
    side: &[u8],
    history: [i64; 2],
) -> Result<Saved, SnapshotError> {
    copy.sync()?;
    if c.len <= at {
        return Err(SnapshotError::SnapshotNotAtMark);
    }
    save_from(copy, c, head, at, ratio, Some(side), at / ratio, history)
}

#[allow(clippy::too_many_arguments, reason = "mirrors upstream saveFrom parameters")]
fn save_from(
    copy: &mut dyn MemCopy,
    c: &HostCaches,
    head: Option<&HostCaches>,
    at: usize,
    ratio: usize,
    side: Option<&[u8]>,
    pooled: usize,
    history: [i64; 2],
) -> Result<Saved, SnapshotError> {
    let main = copy_out(copy, c, at, ratio, side)?;
    let h = match head {
        Some(hc) => copy_out(copy, hc, at, ratio, None)?,
        None => Vec::new(),
    };
    Ok(Saved {
        at: at as u32,
        pooled,
        history,
        main,
        head: h,
        slot: 0,
    })
}

/// `saved` made the live state of `c` and `head`, or a failure part way
/// through that leaves either changed (`snapshot.zig:172  fn restore`).
///
/// # Errors
/// [`SnapshotError::SnapshotTooLong`], [`SnapshotError::SnapshotMismatch`] or
/// a copy/sync failure.
#[allow(clippy::too_many_arguments, reason = "mirrors upstream restore parameters")]
pub fn restore(
    copy: &mut dyn MemCopy,
    saved: &Saved,
    c: &mut HostCaches,
    mut head: Option<&mut HostCaches>,
    ratio: usize,
) -> Result<(), SnapshotError> {
    copy.sync()?;
    if saved.at as usize + 1 > c.layout.cap {
        return Err(SnapshotError::SnapshotTooLong);
    }
    let at = saved.at as usize;
    copy_in(copy, c, at, ratio, &saved.main)?;
    if let Some(h) = head.as_mut() {
        copy_in(copy, h, at, ratio, &saved.head)?;
    }
    c.len = at;
    c.pooled = saved.pooled;
    c.history = saved.history;
    if let Some(h) = head.as_mut() {
        h.len = at;
        h.pooled = at / ratio;
    }
    Ok(())
}

/// `saved` (null: no copy here) restored on every rank or none: all resume
/// from it, or all start over (`RestoreRefused`)
/// (`snapshot.zig:195  pub fn restoreAgreed`).
///
/// # Errors
/// [`SnapshotError::RestoreRefused`] or [`SnapshotError::GroupStopped`].
#[allow(clippy::too_many_arguments, reason = "mirrors upstream restoreAgreed parameters")]
pub fn restore_agreed(
    copy: &mut dyn MemCopy,
    saved: Option<&Saved>,
    c: &mut HostCaches,
    mut head: Option<&mut HostCaches>,
    ratio: usize,
    eos: i64,
    link: Option<&dyn Link>,
) -> Result<(), SnapshotError> {
    let mine = match saved {
        Some(v) => restore(copy, v, c, head.as_deref_mut(), ratio),
        None => Err(SnapshotError::UnknownSnapshot),
    };
    if every_rank(link, status_of(&mine)) {
        return Ok(());
    }
    // a part-restored rank, and every rank that restored beside one that
    // failed, starts the prompt over from zero
    let fresh_step = restore_fresh(copy, c, head, eos);
    if !every_rank(link, status_of(&fresh_step)) {
        return Err(SnapshotError::GroupStopped);
    }
    Err(SnapshotError::RestoreRefused)
}

fn status_of(r: &Result<(), SnapshotError>) -> Result<(), &'static str> {
    match r {
        Ok(()) => Ok(()),
        Err(e) => Err(match e {
            SnapshotError::SnapshotNotAtMark => "SnapshotNotAtMark",
            SnapshotError::SnapshotTooLong => "SnapshotTooLong",
            SnapshotError::SnapshotMismatch => "SnapshotMismatch",
            SnapshotError::HipFailed => "HipFailed",
            SnapshotError::GroupStopped => "GroupStopped",
            SnapshotError::RestoreRefused => "RestoreRefused",
            SnapshotError::UnknownSnapshot => "UnknownSnapshot",
        }),
    }
}

fn restore_fresh(
    copy: &mut dyn MemCopy,
    c: &mut HostCaches,
    head: Option<&mut HostCaches>,
    eos: i64,
) -> Result<(), SnapshotError> {
    copy.sync()?;
    c.reset(copy, eos)?;
    if let Some(h) = head {
        h.reset(copy, eos)?;
    }
    Ok(())
}

/// Why a cache-pool lease was refused (`cache.zig:218  Pool.lease`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolError {
    /// Stream sync or cache reset failed (`cache.zig:150  Caches.reset` / stream sync).
    HipFailed,
    /// The maker could not allocate the slot's first caches. (The host
    /// `Vec` slot-table growth is infallible; upstream also maps allocator
    /// failure there to OutOfMemory.)
    OutOfMemory,
}

impl std::fmt::Display for PoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PoolError::HipFailed => "HipFailed",
            PoolError::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for PoolError {}

/// Streams' caches by slot, made once and kept: a slot's buffers never
/// change, so the graphs naming them stay valid
/// (`cache.zig:212  pub const Pool`, host-memory port).
#[derive(Debug, Default)]
pub struct Pool {
    pub slots: Vec<Option<HostCaches>>,
    /// Each slot's allocation identity as made (0: none yet), leased or not:
    /// caches made elsewhere never take a slot's graphs.
    pub made: Vec<u64>,
}

impl Pool {
    #[must_use]
    pub fn new() -> Pool {
        Pool::default()
    }

    /// Slot `slot`'s caches made if not yet: by its first lease, or ahead of
    /// it (`cache.zig:237  pub fn make`).
    ///
    /// # Errors
    /// The maker's refusal; a failed make leaves the slot empty.
    pub fn make(
        &mut self,
        slot: u32,
        cap: usize,
        maker: &mut dyn FnMut(usize) -> Result<HostCaches, PoolError>,
    ) -> Result<(), PoolError> {
        let at = slot as usize;
        while self.slots.len() <= at {
            self.slots.push(None);
        }
        while self.made.len() <= at {
            self.made.push(0);
        }
        if self.slots[at].is_some() {
            return Ok(());
        }
        let mut c = maker(cap)?;
        c.id = slot;
        self.made[at] = c.allocation;
        self.slots[at] = Some(c);
        Ok(())
    }

    /// Slot `slot`'s caches, fresh (the maker makes them the first time); a
    /// failed reset keeps them there (`cache.zig:218  pub fn lease`).
    ///
    /// # Errors
    /// [`PoolError::OutOfMemory`] from the maker or [`PoolError::HipFailed`]
    /// from stream sync/reset.
    pub fn lease(
        &mut self,
        copy: &mut dyn MemCopy,
        slot: u32,
        eos: i64,
        cap: usize,
        maker: &mut dyn FnMut(usize) -> Result<HostCaches, PoolError>,
    ) -> Result<HostCaches, PoolError> {
        self.make(slot, cap, maker)?;
        let at = slot as usize;
        let held = self.slots[at].as_mut().expect("just made");
        copy.sync().map_err(|_| PoolError::HipFailed)?;
        held.reset(copy, eos).map_err(|_| PoolError::HipFailed)?;
        Ok(self.slots[at].take().expect("held"))
    }

    /// A finished stream's caches back to their slot
    /// (`cache.zig:248  pub fn unlease`).
    /// # Panics
    /// When `c.id` is past the pool's slots (upstream indexes `slots.items`
    /// directly); an existing slot entry is overwritten like upstream.
    pub fn unlease(&mut self, c: HostCaches) {
        let at = c.id as usize;
        self.slots[at] = Some(c);
    }

    /// Whether `c` holds the buffers its slot was made with, the ones a graph
    /// keyed by that slot names (`cache.zig:253  pub fn holds`).
    #[must_use]
    pub fn holds(&self, c: &HostCaches) -> bool {
        self.made.get(c.id as usize) == Some(&c.allocation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Gate;
    use crate::hip_model::{Act, Dims};
    use std::cell::Cell;
    use std::sync::{Arc, Condvar, Mutex};
    use tensorfold_hip::agree::{combine, How, Step, Verdict};
    use tensorfold_hip::collective::LinkError;

    const EOS: i64 = 99;
    const RATIO: usize = 4;
    const CAP: usize = 128;
    const AT: usize = 64;
    const KINDS: [bool; 3] = [false, true, false];

    fn dims() -> Dims {
        Dims {
            hidden: 8,
            streams: 2,
            low: 2,
            vocab: 16,
            layers: 3,
            eps: 1e-6,
            heads: 2,
            kv_heads: 2,
            head_dim: 4,
            rotary: 2,
            theta: 10000.0,
            key_heads: 1,
            value_heads: 1,
            key_dim: 2,
            value_dim: 2,
            conv: 3,
            index_heads: 1,
            index_dim: 4,
            index_ratio: RATIO,
            index_top: 2,
            ple_dim: 8,
            ple_taps: 2,
            ngram: 2,
            vocab_rows: 16,
            gate: Gate::Sigmoid,
        }
    }

    fn caches() -> HostCaches {
        HostCaches::new(Layout::of(dims(), &KINDS, CAP, Act::Bf16), EOS)
    }

    /// Host copy seam with upstream `state_test.zig:13  const Host`'s failure
    /// injection: copies in that go through before one fails, failed fills and
    /// failed syncs.
    #[derive(Default)]
    struct Host {
        copies_left: Option<usize>,
        fail_fill: bool,
        fail_sync: bool,
    }

    impl MemCopy for Host {
        fn down(&mut self, dst: &mut [u8], src: &[u8]) -> Result<(), SnapshotError> {
            assert_eq!(dst.len(), src.len());
            dst.copy_from_slice(src);
            Ok(())
        }

        fn up(&mut self, dst: &mut [u8], src: &[u8]) -> Result<(), SnapshotError> {
            if let Some(left) = self.copies_left.as_mut() {
                if *left == 0 {
                    return Err(SnapshotError::HipFailed);
                }
                *left -= 1;
            }
            assert_eq!(dst.len(), src.len());
            dst.copy_from_slice(src);
            Ok(())
        }

        fn memset(&mut self, dst: &mut [u8], value: u8) -> Result<(), SnapshotError> {
            if self.fail_fill {
                return Err(SnapshotError::HipFailed);
            }
            dst.fill(value);
            Ok(())
        }

        fn sync(&mut self) -> Result<(), SnapshotError> {
            if self.fail_sync {
                return Err(SnapshotError::HipFailed);
            }
            Ok(())
        }
    }

    struct SavedFixture {
        main: HostCaches,
        head: HostCaches,
        copy: Saved,
    }

    /// A stream's main caches and head with `AT` positions of patterned
    /// state, and its copy (`state_test.zig:106  const Saved`).
    fn saved_init(seed: u8) -> SavedFixture {
        let mut main = caches();
        let mut head = caches();
        for (i, b) in main.bytes_mut().iter_mut().enumerate() {
            *b = (i.wrapping_mul(7).wrapping_add(seed as usize)) as u8;
        }
        for (i, b) in head.bytes_mut().iter_mut().enumerate() {
            *b = (i.wrapping_mul(5).wrapping_add(seed as usize)) as u8;
        }
        main.len = AT;
        main.pooled = AT / RATIO;
        main.history = [5, 6];
        head.len = AT;
        let mut host = Host::default();
        let copy = save(&mut host, &main, Some(&head), AT, RATIO).unwrap();
        SavedFixture { main, head, copy }
    }

    /// Caches are a new stream's: every byte zero, no positions, eos before
    /// any row (`state_test.zig:135  fn expectFresh`).
    fn expect_fresh(c: &HostCaches) {
        assert!(c.bytes().iter().all(|&b| b == 0), "caches not zeroed");
        assert_eq!(0, c.len);
        assert_eq!(0, c.pooled);
        assert_eq!([EOS, EOS], c.history);
    }

    /// Caches resumed `from`'s state: its first `at` rows of every sparse
    /// layer and the rest whole, and its positions
    /// (`state_test.zig:143  fn expectRestored`).
    fn expect_restored(c: &HostCaches, from: &HostCaches) {
        let l = &c.layout;
        let tail = l.sparse * (2 * l.kv_bytes + l.raw_bytes + l.pooled_bytes);
        let rows = AT * l.head_dim * l.act;
        assert_eq!(&from.bytes()[tail..], &c.bytes()[tail..]);
        assert_eq!(&from.bytes()[..rows], &c.bytes()[..rows]);
        assert_eq!(AT, c.len);
    }

    /// Mirrors `state_test.zig:152` test "a lone rank's restore that fails at
    /// any copy or allocation leaves fresh caches: the prompt starts from
    /// zero" (the copy-failure sweep; the failing-allocator sweep is omitted
    /// because the host port allocates infallibly).
    #[test]
    fn lone_rank_restore_copy_failures_leave_fresh_caches() {
        let src = saved_init(3);
        let mut failures = 0usize;
        let mut k = 0usize;
        loop {
            let mut main = caches();
            let mut head = caches();
            let mut host = Host {
                copies_left: Some(k),
                ..Host::default()
            };
            match restore_agreed(
                &mut host,
                Some(&src.copy),
                &mut main,
                Some(&mut head),
                RATIO,
                EOS,
                None,
            ) {
                Err(SnapshotError::RestoreRefused) => {
                    expect_fresh(&main);
                    expect_fresh(&head);
                    failures += 1;
                    k += 1;
                    continue;
                }
                Ok(()) => {
                    expect_restored(&main, &src.main);
                    expect_restored(&head, &src.head);
                    assert_eq!([5, 6], main.history);
                    break;
                }
                Err(other) => panic!("unexpected restore error {other:?} at k={k}"),
            }
        }
        // the head's copies come after the main state's: some of these failures
        // left the main state restored
        assert!(failures > 2, "failures={failures}");
    }

    /// Mirrors `state_test.zig:199` test "a lone rank whose caches cannot be
    /// made fresh after a failed restore stops".
    #[test]
    fn lone_rank_that_cannot_reset_after_failed_restore_stops() {
        let src = saved_init(3);
        let mut main = caches();
        let mut host = Host {
            copies_left: Some(1),
            fail_fill: true,
            fail_sync: false,
        };
        let got = restore_agreed(
            &mut host,
            Some(&src.copy),
            &mut main,
            None,
            RATIO,
            EOS,
            None,
        );
        assert_eq!(Err(SnapshotError::GroupStopped), got);
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Fails {
        None,
        Copy,
        Missing,
        Fill,
    }

    /// An in-memory two-rank loopback link: each `agree` call gathers both
    /// ranks' steps for that round and combines them with `hip::agree`.
    type Rounds = Vec<Vec<Option<Step>>>;

    struct PairRendezvous {
        world: usize,
        state: Mutex<Rounds>,
        cv: Condvar,
    }

    struct SharedEnd {
        rank: usize,
        inner: Arc<PairRendezvous>,
    }

    thread_local! {
        static ROUND: Cell<usize> = const { Cell::new(0) };
    }

    impl Link for SharedEnd {
        fn send(&self, _words: &[u32]) -> Result<(), LinkError> {
            Ok(())
        }

        fn recv(&self, _out: &mut Vec<u32>) -> Result<(), LinkError> {
            Ok(())
        }

        fn agree(&self, mine: Step, how: How) -> Result<Verdict, LinkError> {
            let r = ROUND.with(|c| {
                let v = c.get();
                c.set(v + 1);
                v
            });
            let mut rounds = self.inner.state.lock().unwrap();
            while rounds.len() <= r {
                rounds.push(vec![None; self.inner.world]);
            }
            rounds[r][self.rank] = Some(mine);
            self.inner.cv.notify_all();
            while rounds[r].iter().any(Option::is_none) {
                rounds = self.inner.cv.wait(rounds).unwrap();
            }
            let steps: Vec<Step> = rounds[r].iter().map(|s| s.unwrap()).collect();
            Ok(combine(&steps, how))
        }
    }

    struct PairResult {
        got: [Result<(), SnapshotError>; 2],
        fresh: [bool; 2],
        restored: [bool; 2],
    }

    type RankOutcome = (Result<(), SnapshotError>, bool, bool);

    fn pair_rank(i: usize, link: &SharedEnd, fails: Fails) -> RankOutcome {
        let src = saved_init((i + 1) as u8);
        let mut main = caches();
        let mut head = caches();
        let mine = i == 1;
        let mut host = Host::default();
        if mine && fails == Fails::Copy {
            host.copies_left = Some(2);
        }
        if mine && fails == Fails::Fill {
            host.copies_left = Some(0);
            host.fail_fill = true;
        }
        let copy: Option<&Saved> = if mine && fails == Fails::Missing {
            None
        } else {
            Some(&src.copy)
        };
        let h: Option<&mut HostCaches> = if i == 0 { Some(&mut head) } else { None };
        let got = restore_agreed(&mut host, copy, &mut main, h, RATIO, EOS, Some(link));
        let mut fresh = false;
        let mut restored = false;
        match &got {
            Err(SnapshotError::GroupStopped) => {}
            Err(_) => {
                expect_fresh(&main);
                if i == 0 {
                    expect_fresh(&head);
                }
                fresh = true;
            }
            Ok(()) => {
                expect_restored(&main, &src.main);
                restored = true;
            }
        }
        (got, fresh, restored)
    }

    fn run_pair(fails: Fails) -> PairResult {
        let shared = Arc::new(PairRendezvous {
            world: 2,
            state: Mutex::new(Vec::new()),
            cv: Condvar::new(),
        });
        let mut out: [Option<RankOutcome>; 2] = [None, None];
        std::thread::scope(|scope| {
            let mut hs = Vec::new();
            for i in 0..2 {
                let shared = shared.clone();
                hs.push(scope.spawn(move || {
                    let link = SharedEnd { rank: i, inner: shared };
                    pair_rank(i, &link, fails)
                }));
            }
            for (i, h) in hs.into_iter().enumerate() {
                out[i] = Some(h.join().unwrap());
            }
        });
        let mut got = [Ok(()); 2];
        let mut fresh = [false; 2];
        let mut restored = [false; 2];
        for (i, o) in out.into_iter().enumerate() {
            let (g, f, r) = o.unwrap();
            got[i] = g;
            fresh[i] = f;
            restored[i] = r;
        }
        PairResult {
            got,
            fresh,
            restored,
        }
    }

    /// Mirrors `state_test.zig:259` test "two ranks restore a state together:
    /// both resume, or both start the prompt over, or both stop".
    #[test]
    fn two_ranks_restore_agreed_over_host_link() {
        let ok = run_pair(Fails::None);
        assert_eq!([Ok(()), Ok(())], ok.got);
        assert_eq!([true, true], ok.restored);
        for how in [Fails::Copy, Fails::Missing] {
            let one = run_pair(how);
            assert_eq!(
                [
                    Err(SnapshotError::RestoreRefused),
                    Err(SnapshotError::RestoreRefused)
                ],
                one.got
            );
            assert_eq!([true, true], one.fresh);
        }
        let stuck = run_pair(Fails::Fill);
        assert_eq!(
            [
                Err(SnapshotError::GroupStopped),
                Err(SnapshotError::GroupStopped)
            ],
            stuck.got
        );
    }

    /// A copy seam that moves bytes through a bounce buffer smaller than the
    /// spans (`state_test.zig:344` test's `snapshot.Copy` bounce).
    struct Bounce<'a> {
        bounce: &'a mut [u8],
    }

    impl MemCopy for Bounce<'_> {
        fn down(&mut self, dst: &mut [u8], src: &[u8]) -> Result<(), SnapshotError> {
            assert_eq!(dst.len(), src.len());
            assert!(!self.bounce.is_empty());
            let mut k = 0usize;
            while k < dst.len() {
                let n = self.bounce.len().min(dst.len() - k);
                self.bounce[..n].copy_from_slice(&src[k..k + n]);
                dst[k..k + n].copy_from_slice(&self.bounce[..n]);
                k += n;
            }
            Ok(())
        }

        fn up(&mut self, dst: &mut [u8], src: &[u8]) -> Result<(), SnapshotError> {
            assert_eq!(dst.len(), src.len());
            assert!(!self.bounce.is_empty());
            let mut k = 0usize;
            while k < dst.len() {
                let n = self.bounce.len().min(dst.len() - k);
                self.bounce[..n].copy_from_slice(&src[k..k + n]);
                dst[k..k + n].copy_from_slice(&self.bounce[..n]);
                k += n;
            }
            Ok(())
        }

        fn memset(&mut self, dst: &mut [u8], value: u8) -> Result<(), SnapshotError> {
            dst.fill(value);
            Ok(())
        }

        fn sync(&mut self) -> Result<(), SnapshotError> {
            Ok(())
        }
    }

    /// Mirrors `state_test.zig:344` test "a state copied through a bounce
    /// buffer smaller than its spans is the direct copy's bytes, and restores
    /// alike".
    #[test]
    fn bounce_buffer_copies_and_restores_equal_direct_copy() {
        let src = saved_init(9);
        let mut bounce = [0u8; 1000];
        let mut through = Bounce {
            bounce: &mut bounce,
        };
        let copy = save(&mut through, &src.main, Some(&src.head), AT, RATIO).unwrap();
        assert_eq!(src.copy.main, copy.main);
        assert_eq!(src.copy.head, copy.head);
        let mut main = caches();
        let mut head = caches();
        restore_agreed(
            &mut through,
            Some(&copy),
            &mut main,
            Some(&mut head),
            RATIO,
            EOS,
            None,
        )
        .unwrap();
        expect_restored(&main, &src.main);
        expect_restored(&head, &src.head);
    }
    /// Port-added: marked saves take the tail from `side`, record `at/ratio`
    /// pooled rows and history, and restore refuses over-long saved marks and
    /// short/trailing saved bytes.
    #[test]
    fn marked_save_side_and_restore_bounds() {
        let mut host = Host::default();
        let src = saved_init(4);
        let mut main = src.main.clone();
        main.len = AT + 3;
        let l = main.layout;
        let base = l.sparse * (2 * l.kv_bytes + l.raw_bytes + l.pooled_bytes);
        let side_len = l.bytes() - base;
        let side: Vec<u8> = (0..side_len).map(|i| (i.wrapping_mul(11) + 7) as u8).collect();
        let marked = save_marked(&mut host, &main, None, AT, RATIO, &side, [7, 8]).unwrap();
        assert_eq!(AT as u32, marked.at);
        assert_eq!(AT / RATIO, marked.pooled);
        assert_eq!([7, 8], marked.history);
        assert_eq!(side, marked.main[marked.main.len() - side_len..]);
        assert_eq!(
            SnapshotError::SnapshotNotAtMark,
            save(&mut host, &main, None, AT + 1, RATIO).err().unwrap()
        );
        assert_eq!(
            SnapshotError::SnapshotNotAtMark,
            save_marked(&mut host, &src.main, None, AT, RATIO, &side, [0, 0])
                .err()
                .unwrap()
        );
        // a cap below the saved mark is refused before any copy
        let small_layout = Layout::of(dims(), &KINDS, 32, Act::Bf16);
        let mut small = HostCaches::new(small_layout, EOS);
        assert_eq!(
            SnapshotError::SnapshotTooLong,
            restore(&mut host, &marked, &mut small, None, RATIO).err().unwrap()
        );
        // short and trailing saved bytes are both SnapshotMismatch
        let mut short = Saved {
            at: marked.at,
            pooled: marked.pooled,
            history: marked.history,
            main: marked.main.clone(),
            head: Vec::new(),
            slot: 0,
        };
        let orig_len = short.main.len();
        short.main.truncate(orig_len - 1);
        let mut fresh = caches();
        assert_eq!(
            SnapshotError::SnapshotMismatch,
            restore(&mut host, &short, &mut fresh, None, RATIO).err().unwrap()
        );
        short.main = marked.main.clone();
        short.main.push(0);
        assert_eq!(
            SnapshotError::SnapshotMismatch,
            restore(&mut host, &short, &mut fresh, None, RATIO).err().unwrap()
        );
        // a sync failure during save reports HipFailed; during restore agreement
        // it cannot reset freshly and stops the group
        let mut bad_sync = Host {
            fail_sync: true,
            ..Host::default()
        };
        assert_eq!(
            SnapshotError::HipFailed,
            save(&mut bad_sync, &src.main, None, AT, RATIO).err().unwrap()
        );
        let mut fresh = caches();
        assert_eq!(
            SnapshotError::GroupStopped,
            restore_agreed(&mut bad_sync, Some(&marked), &mut fresh, None, RATIO, EOS, None)
                .err()
                .unwrap()
        );
    }
    /// Mirrors `state_test.zig:288` test "a pooled slot whose reset fails
    /// keeps its buffers: the graphs that name them never see them freed"
    /// (allocation identity/retention in place of the host malloc free count;
    /// the foreign-caches `holds` assertion is port-added from the unported
    /// engine graph-choice test).
    #[test]
    fn pooled_slot_reset_failure_keeps_its_buffers() {
        let mut pool = Pool::new();
        let made = std::cell::Cell::new(0usize);
        let mut host = Host::default();
        let mut c = {
            let mut maker = |cap: usize| -> Result<HostCaches, PoolError> {
                made.set(made.get() + 1);
                Ok(HostCaches::new(
                    Layout::of(dims(), &KINDS, cap, Act::Bf16),
                    EOS,
                ))
            };
            pool.lease(&mut host, 0, EOS, CAP, &mut maker).unwrap()
        };
        let first = c.mem.as_ptr();
        let first_allocation = c.allocation;
        c.bytes_mut()[3] = 1;
        c.len = 9;
        assert!(pool.holds(&c));
        pool.unlease(c);

        let mut bad_sync = Host {
            fail_sync: true,
            ..Host::default()
        };
        let mut maker = |cap: usize| -> Result<HostCaches, PoolError> {
            made.set(made.get() + 1);
            Ok(HostCaches::new(
                Layout::of(dims(), &KINDS, cap, Act::Bf16),
                EOS,
            ))
        };
        assert_eq!(
            Err(PoolError::HipFailed),
            pool.lease(&mut bad_sync, 0, EOS, CAP, &mut maker)
        );
        let mut bad_fill = Host {
            fail_fill: true,
            ..Host::default()
        };
        assert_eq!(
            Err(PoolError::HipFailed),
            pool.lease(&mut bad_fill, 0, EOS, CAP, &mut maker)
        );
        // the failed reset kept the slot's buffers: same allocation, bytes and
        // metadata intact, and holds still names the slot's buffers
        let held = pool.slots[0].as_ref().expect("failed reset kept the slot");
        assert_eq!(first, held.mem.as_ptr());
        assert_eq!(first_allocation, held.allocation);
        assert_eq!(1, held.bytes()[3]);
        assert_eq!(9, held.len);
        assert!(pool.holds(held));
        assert_eq!(first_allocation, pool.made[0]);
        assert_eq!(1, made.get());
        let c = pool.lease(&mut host, 0, EOS, CAP, &mut maker).unwrap();
        assert_eq!(first, c.mem.as_ptr());
        assert_eq!(first_allocation, c.allocation);
        assert_eq!(1, made.get());
        assert_eq!(0, c.id);
        expect_fresh(&c);
        assert!(pool.holds(&c));
        // caches made elsewhere do not hold a slot's buffers
        let other = caches();
        assert!(!pool.holds(&other));
        pool.unlease(c);
        let mut failing = |_cap: usize| -> Result<HostCaches, PoolError> {
            Err(PoolError::OutOfMemory)
        };
        assert_eq!(
            Err(PoolError::OutOfMemory),
            pool.lease(&mut host, 1, EOS, CAP, &mut failing)
        );
        assert!(pool.slots[1].is_none());
    }
}

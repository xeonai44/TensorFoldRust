//! Device prompt-cache snapshots for Hy4-flash: byte geometry and the reusable buffer pool.
//!
//! Port of `zig/src/families/hy4_flash/fp8/snap.zig` (375 lines). Ported:
//! `copiedDeviceBytes`, `bytes`, `blobPages` and `Spares`' retention/reuse/trim
//! policy on host buffer descriptors. The device copy/save/restore/drop paths
//! (`each`'s pointer walk, `Copy`, `save`, `saveShare`, `restore`, `drop`) are
//! CUDA runtime and omitted; `each`'s canonical ordering is pinned indirectly by
//! `fp8_disk`'s parts geometry and `Spares` behavior is tested with fake buffers.
#![allow(non_upper_case_globals)]

use crate::fp8_cache::{index_row_bytes, mla_row_bytes_of};
use crate::fp8_config::Attention;
use crate::fp8_pages::{PageArena, index_dim, index_ratio};

/// Host geometry of a live model's snapshot state.
///
/// Upstream fields on `fwd.Model` / `Config` that the snapshot byte math reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotGeometry {
    pub kv8: bool,
    pub window: usize,
    /// Active layers in `m.layer_ids` order.
    pub layer_kinds: Vec<Attention>,
}

impl SnapshotGeometry {
    #[must_use]
    pub fn new(kv8: bool, window: usize, layer_kinds: Vec<Attention>) -> SnapshotGeometry {
        SnapshotGeometry {
            kv8,
            window,
            layer_kinds,
        }
    }

    #[must_use]
    pub fn n_indexed(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|k| **k == Attention::Indexed)
            .count()
    }

    /// Device bytes copied for `[from, at)` across indexed tail rows and sliding rings (excludes `history`).
    ///
    /// Upstream: `snap.zig:106  pub fn copiedDeviceBytes`.
    #[must_use]
    pub fn copied_device_bytes(&self, at: u32, from: u32) -> u64 {
        if at == 0 {
            return 0;
        }
        let pos = u64::from(at);
        let f0 = u64::from(from);
        let rb = mla_row_bytes_of(self.kv8) as u64;
        let groups = (pos / index_ratio as u64).saturating_sub(f0 / index_ratio as u64);
        let tail_ik = (pos % index_ratio as u64) * index_row_bytes as u64;
        let n_indexed = self.n_indexed() as u64;
        let idx_bytes = n_indexed * ((pos.saturating_sub(f0)) * rb + tail_ik + groups * index_dim as u64 * 2);
        let n_sld = self
            .layer_kinds
            .iter()
            .filter(|k| **k == Attention::Sliding)
            .count() as u64;
        let win = pos.min(self.window as u64);
        idx_bytes + n_sld * win * rb
    }

    /// Upstream: `snap.zig:122  pub fn bytes`.
    #[must_use]
    pub fn bytes(&self, at: u32) -> u64 {
        if at == 0 {
            return 16;
        }
        let hist_bytes = u64::from(at) * 4;
        (hist_bytes + self.copied_device_bytes(at, 0)).max(16)
    }

    /// Upstream: `snap.zig:128  pub fn blobPages` (with a pooled `PageArena`, or
    /// `None` for an unpaged model).
    #[must_use]
    pub fn blob_pages(&self, arena: Option<&PageArena>, at: u32, from: u32) -> usize {
        match arena {
            Some(pg) => pg.blob_pages_for(self.copied_device_bytes(at, from)),
            None => 0,
        }
    }
}

/// A host descriptor for a snapshot device buffer (pointer id + length).
///
/// Upstream: `cuda.DeviceBuffer` fields `ptr`/`len`/`borrowed` read by `Spares`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpareBuf {
    pub ptr: u64,
    pub len: usize,
    pub borrowed: bool,
}

/// Freed device snapshot buffers (up to `cap = 2`), reused in place before allocating/freeing on GB10 (#14.1).
///
/// Upstream: `snap.zig:23  pub const Spares`. Allocation/free are left to the
/// caller through [`Take`] and the evicted buffers returned by [`Spares::give`]
/// and [`Spares::trim`], so this type is safe host state with no device calls.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Spares {
    bufs: Vec<SpareBuf>,
}

/// Upstream `Spares.take` result: an exact-size reusable buffer or a fresh allocation request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Take {
    Reused(SpareBuf),
    Alloc(usize),
}

impl Spares {
    pub const cap: usize = 2;

    #[must_use]
    pub fn new() -> Spares {
        Spares { bufs: Vec::new() }
    }

    fn find(&self, len: usize) -> Option<usize> {
        let mut i = self.bufs.len();
        while i > 0 {
            i -= 1;
            if self.bufs[i].len == len {
                return Some(i);
            }
        }
        None
    }

    fn remove(&mut self, i: usize) -> SpareBuf {
        self.bufs.remove(i)
    }

    /// Upstream: `snap.zig:43  Spares.fits`.
    #[must_use]
    pub fn fits(&self, len: usize) -> bool {
        self.find(len).is_some()
    }

    /// Upstream: `snap.zig:47  Spares.take` (returns `Alloc` when no exact-size
    /// buffer is held, mirroring `DeviceBuffer.alloc(d, len)`).
    pub fn take(&mut self, len: usize) -> Take {
        match self.find(len) {
            Some(i) => Take::Reused(self.remove(i)),
            None => Take::Alloc(len),
        }
    }

    /// Upstream: `snap.zig:52  Spares.give`: keeps a non-borrowed non-empty
    /// buffer, evicting the oldest when full. Returns the evicted buffer(s).
    #[must_use]
    pub fn give(&mut self, b: SpareBuf) -> Vec<SpareBuf> {
        let mut evicted = Vec::new();
        if b.len == 0 || b.borrowed {
            return evicted;
        }
        if self.bufs.len() == Self::cap {
            evicted.push(self.remove(0));
        }
        self.bufs.push(b);
        evicted
    }

    /// Upstream: `snap.zig:61  Spares.bytes`.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bufs.iter().map(|b| b.len as u64).sum()
    }

    /// Upstream: `snap.zig:67  Spares.trim`: frees the largest held buffer until
    /// the held bytes fit in `room`. Returns the freed buffers.
    #[must_use]
    pub fn trim(&mut self, room: u64) -> Vec<SpareBuf> {
        let mut freed = Vec::new();
        while self.bytes() > room {
            let mut big = 0usize;
            for i in 1..self.bufs.len() {
                if self.bufs[i].len > self.bufs[big].len {
                    big = i;
                }
            }
            freed.push(self.remove(big));
        }
        freed
    }

    /// Upstream: `snap.zig:78  Spares.deinit`.
    #[must_use]
    pub fn deinit(&mut self) -> Vec<SpareBuf> {
        self.trim(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `snap.zig:337  test "Spares retains up to two buffers, reuses exact sizes, and trims largest first"`.
    #[test]
    fn spares_retains_up_to_two_buffers_reuses_exact_sizes_and_trims_largest_first() {
        struct Fake {
            next: u64,
            live: usize,
        }
        impl Fake {
            fn alloc(&mut self, n: usize) -> SpareBuf {
                let ptr = self.next;
                self.next += (n + 256) as u64;
                self.live += 1;
                SpareBuf {
                    ptr,
                    len: n,
                    borrowed: false,
                }
            }
            fn free(&mut self, b: SpareBuf) {
                self.live -= 1;
                let _ = b;
            }
            fn take(&mut self, sp: &mut Spares, len: usize) -> SpareBuf {
                match sp.take(len) {
                    Take::Reused(b) => b,
                    Take::Alloc(n) => self.alloc(n),
                }
            }
            fn give(&mut self, sp: &mut Spares, b: SpareBuf) {
                for old in sp.give(b) {
                    self.free(old);
                }
            }
        }
        let mut fake = Fake {
            next: 0x1000,
            live: 0,
        };
        let mut sp = Spares::new();
        let b1 = fake.take(&mut sp, 1024);
        let b2 = fake.take(&mut sp, 4096);
        let b3 = fake.take(&mut sp, 2048);
        assert_eq!(fake.live, 3);
        fake.give(&mut sp, b1);
        fake.give(&mut sp, b2);
        assert!(sp.fits(1024) && sp.fits(4096));
        assert_eq!(sp.bytes(), 5120);
        fake.give(&mut sp, b3);
        assert!(!sp.fits(1024) && sp.fits(4096) && sp.fits(2048));
        assert_eq!(fake.live, 2);
        let reused = fake.take(&mut sp, 4096);
        assert_eq!(reused.ptr, b2.ptr);
        fake.give(&mut sp, reused);
        for old in sp.trim(2048) {
            fake.free(old);
        }
        assert!(!sp.fits(4096) && sp.fits(2048));
        for old in sp.deinit() {
            fake.free(old);
        }
        assert_eq!(fake.live, 0);
    }

    /// Port-added: borrowed/empty buffers are refused by `give`, and the
    /// snapshot byte geometry follows `n_indexed*... + n_sliding*min(at,window)`.
    #[test]
    fn port_added_spare_refusals_and_snapshot_geometry() {
        let mut sp = Spares::new();
        assert!(sp.give(SpareBuf { ptr: 1, len: 0, borrowed: false }).is_empty());
        assert!(sp.give(SpareBuf { ptr: 1, len: 8, borrowed: true }).is_empty());
        assert_eq!(sp.bytes(), 0);
        assert_eq!(sp.take(8), Take::Alloc(8));

        let kinds = vec![
            Attention::Indexed,
            Attention::Sliding,
            Attention::Indexed,
            Attention::Sliding,
        ];
        let g = SnapshotGeometry::new(false, 512, kinds);
        assert_eq!(g.n_indexed(), 2);
        assert_eq!(g.bytes(0), 16);
        assert_eq!(g.copied_device_bytes(0, 0), 0);
        // at = 4: history 16 B + 2 indexed layers*(4*1152 + 0 tail + 1*256) + 2 sliding*4*1152
        let rb = 1152u64;
        let expected = 2 * (4 * rb + 256) + 2 * 4 * rb;
        assert_eq!(g.copied_device_bytes(4, 0), expected);
        assert_eq!(g.bytes(4), (16 + expected).max(16));
        // at=1: tail index key row (1*256) for each indexed layer
        assert_eq!(g.copied_device_bytes(1, 0), 2 * (rb + 256) + 2 * rb);
        // sliding window saturates at window (512)
        let big = 1000u32;
        let expected_big = 2 * (u64::from(big) * rb + (u64::from(big) / 4) * 256) + 2 * 512 * rb;
        assert_eq!(g.copied_device_bytes(big, 0), expected_big);
        // from cuts both indexed rows and pooled groups
        assert_eq!(
            g.copied_device_bytes(1000, 500),
            2 * ((1000 - 500) * rb + 125 * 256) + 2 * 512 * rb
        );
        // blob pages: page = chunk * regions = 256*1152 * 2
        let arena = PageArena {
            base: 0,
            n_indexed: 2,
            n_pages: 4,
            kv8: false,
            streams: 1,
            pt_stride: 4,
            page_bytes: 2 * (256 * 1152 + 16384) as u64,
        };
        assert_eq!(g.blob_pages(None, 4, 0), 0);
        let bytes = g.copied_device_bytes(4, 0);
        let page = 256 * 1152 * 2;
        assert_eq!(g.blob_pages(Some(&arena), 4, 0), bytes.div_ceil(page) as usize);
    }
}

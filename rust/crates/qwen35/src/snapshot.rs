//! A committed prompt state in host memory, independent of stream capacity and
//! attention page placement.
//!
//! Port of `zig/src/families/qwen3_5/snapshot.zig` (71 lines): `Snap` (`:7`),
//! `bytes` (`:9`), `save` (`:13`), `restore` (`:21`), `drop` (`:29`) and
//! `transfer` (`:35`), plus the backend's prompt-cache face
//! (`backend.zig:277  Snaps`). The device buffers are shared memory: the
//! copies run on the host between chunks, after the pass committed.
//!
//! Labelled adaptation: the port's device `state.Cache` has no paged attention
//! lane (live Metal `backend.attachPages` stays a device gap), so `save`/
//! `restore` over the device cache walk the contiguous `[kv_heads, capacity,
//! head_dim]` placement; the host paged placement (`paged::HostCache` /
//! `paged::HostServe`, `snapshot.zig:48-55`, walked at
//! `qwen35_cache_test.zig:98`) goes through [`save_host`]/[`restore_host`],
//! which dispatch the same byte image over the paged page table.
//! `snapshot.zig:82  transfer`'s `@memcpy` slices become safe slice copies
//! over `Buffer::host_bytes` / `Buffer::as_mut_ptr_bytes`; the allocator
//! becomes `Vec`.

use crate::Error;
use crate::config;
use crate::state::{CONV_BYTES, Cache, DELTA_BYTES, Mixer};
use std::sync::Arc;
use tensorfold_metal::Gpu;

/// One kept state: `at` prompt tokens in a flat host byte image
/// (`snapshot.zig:7  pub const Snap = struct { at: u32, bytes: []u8 }`).
#[derive(Debug)]
pub struct Snap {
    pub at: u32,
    pub bytes: Vec<u8>,
}

/// The bytes a state at `at` tokens takes (`snapshot.zig:9  bytes`, over
/// `state.zig:206  cacheBytes`): logits, the linear layers' recurrence and
/// conv, and every attention layer's keys and values at `at` rows.
#[must_use]
pub fn bytes(at: u32) -> u64 {
    crate::state::cache_bytes(at as usize)
}

/// Upstream: `snapshot.zig:13` — the cache must stand exactly at `at` and
/// within its capacity.
fn save_position(len: usize, capacity: usize, at: u32) -> Result<(), Error> {
    if len != at as usize || at as usize > capacity {
        return Err(Error::QwenSnapshotPosition);
    }
    Ok(())
}

/// Upstream: `snapshot.zig:22` — a fresh cache (`len == 0`), `snap.at`
/// within capacity, and the byte image exactly `bytes(snap.at)`.
fn restore_position(len: usize, capacity: usize, snap: &Snap) -> Result<(), Error> {
    if len != 0 || snap.at as usize > capacity || snap.bytes.len() as u64 != bytes(snap.at) {
        return Err(Error::QwenSnapshotPosition);
    }
    Ok(())
}

/// The byte offset inside one attention block of the contiguous placement:
/// `(head * capacity + row) * head_dim * 2` (`snapshot.zig:56`).
#[must_use]
fn attention_offset(head: usize, capacity: usize, row: usize) -> usize {
    (head * capacity + row) * config::HEAD_DIM * 2
}

/// Copy the committed cache into `out` (`snapshot.zig:35  transfer`,
/// `restoring = false`).
fn transfer_out(cache: &Cache, out: &mut [u8]) {
    let mut off = 0usize;
    let logits = cache.logits.host_bytes(0, config::VOCAB * 2);
    out[..logits.len()].copy_from_slice(logits);
    off += logits.len();
    for block in &cache.blocks {
        match block {
            Mixer::Delta(delta) => {
                let recurrence = delta.recurrence.host_bytes(0, DELTA_BYTES);
                out[off..off + DELTA_BYTES].copy_from_slice(recurrence);
                off += DELTA_BYTES;
                let conv = delta.conv.host_bytes(0, CONV_BYTES);
                out[off..off + CONV_BYTES].copy_from_slice(conv);
                off += CONV_BYTES;
            }
            Mixer::Attention(att) => {
                for buffer in [&att.keys, &att.values] {
                    for head in 0..config::KV_HEADS {
                        let start = attention_offset(head, cache.capacity, 0);
                        let size = cache.len * config::HEAD_DIM * 2;
                        let bytes = buffer.host_bytes(start, size);
                        out[off..off + size].copy_from_slice(bytes);
                        off += size;
                    }
                }
            }
        }
    }
    debug_assert_eq!(off, out.len());
}

/// Copy the saved image into the live cache (`snapshot.zig:35  transfer`,
/// `restoring = true`).
fn transfer_in(cache: &mut Cache, saved: &[u8]) {
    let at = cache.len;
    let mut off = 0usize;
    let logits_len = config::VOCAB * 2;
    cache.logits.as_mut_ptr_bytes()[..logits_len].copy_from_slice(&saved[..logits_len]);
    off += logits_len;
    let capacity = cache.capacity;
    for block in &mut cache.blocks {
        match block {
            Mixer::Delta(delta) => {
                delta.recurrence.as_mut_ptr_bytes()[..DELTA_BYTES]
                    .copy_from_slice(&saved[off..off + DELTA_BYTES]);
                off += DELTA_BYTES;
                delta.conv.as_mut_ptr_bytes()[..CONV_BYTES]
                    .copy_from_slice(&saved[off..off + CONV_BYTES]);
                off += CONV_BYTES;
            }
            Mixer::Attention(att) => {
                for buffer in [&mut att.keys, &mut att.values] {
                    for head in 0..config::KV_HEADS {
                        let start = attention_offset(head, capacity, 0);
                        let size = at * config::HEAD_DIM * 2;
                        buffer.as_mut_ptr_bytes()[start..start + size]
                            .copy_from_slice(&saved[off..off + size]);
                        off += size;
                    }
                }
            }
        }
    }
    debug_assert_eq!(off, saved.len());
}

/// The stream's state after `at` prompt tokens in a new host byte image
/// (`snapshot.zig:13  save`).
///
/// # Errors
/// [`Error::QwenSnapshotPosition`] when the cache does not stand at `at` or
/// `at` exceeds its capacity.
pub fn save(_gpu: &Arc<Gpu>, cache: &Cache, at: u32) -> Result<Snap, Error> {
    save_position(cache.len, cache.capacity, at)?;
    let mut snap = Snap {
        at,
        bytes: vec![0u8; bytes(at) as usize],
    };
    transfer_out(cache, &mut snap.bytes);
    Ok(snap)
}

/// Make the fresh live state `snap`'s, then stand at `snap.at`
/// (`snapshot.zig:21  restore`).
///
/// # Errors
/// [`Error::QwenSnapshotPosition`] when the live cache already holds rows,
/// `snap.at` exceeds capacity, or the image's length is not `bytes(snap.at)`.
pub fn restore(cache: &mut Cache, snap: &Snap) -> Result<(), Error> {
    restore_position(cache.len, cache.capacity, snap)?;
    cache.len = snap.at as usize;
    transfer_in(cache, &snap.bytes);
    cache.clear_last();
    Ok(())
}

/// Save a host cache placement (contiguous or paged, `snapshot.zig:13 save`
/// over `:35 transfer`) into a [`Snap`], including the paged page-table
/// branch (`snapshot.zig:48-55`).
///
/// # Errors
/// [`Error::QwenSnapshotPosition`] when the cache does not stand at `at`, the
/// position exceeds capacity, or the page table cannot map the rows.
pub fn save_host(cache: &mut crate::paged::HostCache, at: u32) -> Result<Snap, Error> {
    let bytes = crate::paged::save_host(cache, at)?;
    Ok(Snap { at, bytes })
}

/// Make a fresh host cache placement `snap`'s, covering paged lanes first
/// (`snapshot.zig:21 restore` over `:35 transfer`).
///
/// # Errors
/// [`Error::QwenSnapshotPosition`] when the live cache already holds rows,
/// `snap.at` exceeds capacity, the image length differs, or the page table
/// cannot cover the rows.
pub fn restore_host(cache: &mut crate::paged::HostCache, snap: &Snap) -> Result<(), Error> {
    let mut image = snap.bytes.clone();
    crate::paged::restore_host(cache, snap.at, &mut image)
}

/// The prompt cache's family face (`backend.zig:277  pub const Snaps`) over
/// the backend's cache map (`cacheOf`).
///
/// Safety: the backend pointer is the leaked static backend (the same one the
/// lane core holds); the store moves to the engine thread once, before any
/// use.
pub struct Cached {
    pub backend: *mut crate::backend::Metal,
}

// Safety: the backend pointer is the leaked static backend (the same one the
// lane core holds); the store moves to the engine thread once, before any use.
unsafe impl Send for Cached {}

// The store's CacheStore face requires the family to clone the bridge; the
// pointer is copyable and names the same leaked backend.
impl Clone for Cached {
    fn clone(&self) -> Cached {
        Cached {
            backend: self.backend,
        }
    }
}

impl tensorfold_lanes::prompt_cache::Snapshots for Cached {
    fn bytes(&self, at: u32) -> u64 {
        bytes(at)
    }

    /// Upstream: `Snaps.save` (`backend.zig:284`) — the stream's cache, its
    /// pass standing at `at`, copied into a host image.
    fn save(
        &mut self,
        owner: *mut core::ffi::c_void,
        at: u32,
    ) -> Result<tensorfold_lanes::prompt_cache::Saved, tensorfold_lanes::prompt_cache::StoreError>
    {
        use tensorfold_lanes::prompt_cache::StoreError;
        let backend = unsafe { &*self.backend };
        let key = owner as usize;
        let cache = backend.cache_of_key(key).ok_or(StoreError::NotAtMark)?;
        let snap = save(&backend.model.gpu, cache, at).map_err(|_| StoreError::NotAtMark)?;
        Ok(Box::new(snap))
    }

    /// Upstream: `Snaps.restore` (`backend.zig:289`) — `error.RestoredInPrefill`:
    /// the prompt pass restores, before its first chunk.
    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _saved: &tensorfold_lanes::prompt_cache::Saved,
    ) -> Result<(), tensorfold_lanes::prompt_cache::StoreError> {
        Err(tensorfold_lanes::prompt_cache::StoreError::CopyFailed)
    }

    fn drop_saved(&mut self, saved: tensorfold_lanes::prompt_cache::Saved) {
        drop(saved);
    }
    fn saved_ptr(saved: &tensorfold_lanes::prompt_cache::Saved) -> *mut core::ffi::c_void {
        let snap = saved.downcast_ref::<Snap>().expect("the family's state");
        snap as *const Snap as *mut core::ffi::c_void
    }
}

/// The Reuse's saved state, restored into a fresh cache before its first
/// chunk (`backend.zig:203`, upstream `prefill.zig:20`).
///
/// # Safety
///
/// The pointer is the store's own `Snap`, alive while the entry is (the
/// host's reported() discipline); the cache is the pass's fresh one.
pub unsafe fn restore_reuse(cache: &mut Cache, saved: *mut core::ffi::c_void) -> u32 {
    let snap = unsafe { &*(saved as *const Snap) };
    if restore(cache, snap).is_ok() {
        snap.at
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{ATTENTION_LAYERS, paged_fixed_bytes, paged_token_bytes};

    /// Mirrors `zig/src/families/qwen3_5/state.zig:212` and
    /// `qwen35_cache_test.zig:71`'s byte length: `bytes(at)` includes the
    /// committed logits plus every block (`snapshot.zig:9`).
    #[test]
    fn the_snapshot_bytes_are_the_cache_bytes() {
        assert_eq!(bytes(0), paged_fixed_bytes());
        assert_eq!(bytes(1) - bytes(0), paged_token_bytes());
        assert_eq!(bytes(1024), crate::state::cache_bytes(1024));
        assert_eq!(
            bytes(4096),
            paged_fixed_bytes() + 4096 * paged_token_bytes()
        );
        assert!(bytes(4096) > bytes(1024));
        assert_eq!(ATTENTION_LAYERS, 6);
    }

    /// Port-added: malformed snapshot positions and lengths refuse before
    /// touching a cache (`snapshot.zig:14`/`:22`, walked at
    /// `qwen35_cache_test.zig:160`): save must stand at `at`, restore needs a
    /// fresh cache and the exact byte length.
    #[test]
    fn malformed_positions_and_lengths_refuse() {
        assert_eq!(save_position(3, 5, 2), Err(Error::QwenSnapshotPosition));
        assert_eq!(save_position(2, 5, 2), Ok(()));
        assert_eq!(save_position(6, 5, 6), Err(Error::QwenSnapshotPosition));

        let good = Snap {
            at: 3,
            bytes: vec![0; bytes(3) as usize],
        };
        assert_eq!(restore_position(0, 5, &good), Ok(()));
        assert_eq!(
            restore_position(1, 5, &good),
            Err(Error::QwenSnapshotPosition)
        );
        assert_eq!(
            restore_position(0, 2, &good),
            Err(Error::QwenSnapshotPosition)
        );
        let short = Snap {
            at: 3,
            bytes: vec![0; bytes(3) as usize - 1],
        };
        assert_eq!(
            restore_position(0, 5, &short),
            Err(Error::QwenSnapshotPosition)
        );
    }

    /// Port-added: attention rows are head-major at the cache's own capacity
    /// stride, so equal states copied across unequal capacities line up
    /// byte-for-byte (`snapshot.zig:56`, `qwen35_cache_test.zig:71`).
    #[test]
    fn attention_rows_use_each_caches_capacity_stride() {
        let row = config::HEAD_DIM * 2;
        assert_eq!(attention_offset(0, 300, 0), 0);
        assert_eq!(attention_offset(1, 300, 0), 300 * row);
        assert_eq!(attention_offset(1, 384, 0), 384 * row);
        let mut a = vec![0u8; 303 * row];
        let mut b = vec![0u8; 387 * row];
        for (i, byte) in a.iter_mut().enumerate() {
            *byte = i as u8;
        }
        // copy head 1's three rows between two capacities via the offset
        let src = attention_offset(1, 300, 0);
        let dst = attention_offset(1, 384, 0);
        let image = a[src..src + 3 * row].to_vec();
        b[dst..dst + 3 * row].copy_from_slice(&image);
        assert_eq!(&b[dst..dst + 3 * row], &a[src..src + 3 * row]);
    }
}

//! The Metal host's bridges: the prompt cache's snapshot face over the
//! Metal backend, and the learned-state helpers the `--learn` imprint
//! reads.
//!
//! Port of `zig/src/native/metal.zig`'s snapshot vtable (the
//! `api.prompt_cache.Store.init` glue at :170-176) and its
//! `learnedStates`/`shardStamps` walks (:199-250). The vtable's
//! `*anyopaque` erasure becomes the erased backend pointer the port's
//! host glue holds.

use crate::backend::Metal;
use crate::learned_prompts;
use crate::snapshot::{self, Snap};
use std::path::Path;
use tensorfold_lanes::prompt_cache::{Saved, Snapshots, StoreError};

/// The snapshots bridge: the reuse target as the lanes store's family
/// face (upstream metal.zig:171's vtable over `snapshot.Cached` and
/// `learned_prompts`).
#[derive(Clone, Copy)]
pub struct MetalSnaps {
    /// the serve path's leaked backend (alive as long as the store the
    /// host builds over it; the store moves to the engine thread once,
    /// before any use — the CUDA bridge's `Snaps` discipline)
    pub b: *mut Metal<'static>,
}

// Safety: the backend pointer is the serve path's leaked one; the store
// moves to the engine thread once, before any use.
unsafe impl Send for MetalSnaps {}

fn store_error(e: crate::error::Error) -> StoreError {
    match e {
        crate::error::Error::NotAtMark => StoreError::NotAtMark,
        _ => StoreError::CopyFailed,
    }
}

impl Snapshots for MetalSnaps {
    fn bytes(&self, at: u32) -> u64 {
        // Safety: the leaked backend, alive for the host's life.
        unsafe { snapshot::Cached::snap_bytes(&*self.b, at) }
    }

    fn save(&mut self, owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
        // Safety: the leaked backend; the engine stands at `at` with no
        // round in flight (the lane core's keep between chunks). The
        // owner is the lane core's stream pointer, the backend's cache
        // key.
        unsafe { snapshot::Cached::snap_save(&mut *self.b, owner as usize, at) }
            .map(|saved| Box::new(saved) as Saved)
            .map_err(store_error)
    }

    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _saved: &Saved,
    ) -> Result<(), StoreError> {
        // the prompt pass restores itself (upstream's
        // `error.BackendRestores`)
        snapshot::Cached::snap_restore().map_err(store_error)
    }

    fn drop_saved(&mut self, saved: Saved) {
        let snap = saved
            .downcast::<Snap>()
            .expect("the family's own snapshot");
        // Safety: the leaked backend; the store's entry is dead.
        unsafe { snapshot::Cached::snap_drop(&mut *self.b, snap) }
    }

    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
        let snap = saved.downcast_ref::<Snap>().expect("the family's own snapshot");
        snap as *const Snap as *mut Snap as *mut core::ffi::c_void
    }

    fn write(&mut self, saved: &Saved, dir: &str, key: u64) -> Option<Result<(), StoreError>> {
        let snap = saved.downcast_ref::<Snap>().expect("the family's own snapshot");
        // Safety: the leaked backend; the store's entry, written out.
        let r = unsafe {
            learned_prompts::snap_write(&mut *self.b, Box::new(clone_snap(snap)), Path::new(dir), key)
        };
        Some(r.map_err(store_error))
    }

    fn read(&mut self, dir: &str, key: u64, at: u32) -> Option<Result<Saved, StoreError>> {
        // Safety: the leaked backend; the read rebuilds a snapshot.
        let r = unsafe {
            learned_prompts::snap_read(&mut *self.b, Path::new(dir), key, at)
        };
        Some(
            r.map(|saved| Box::new(saved) as Saved)
                .map_err(store_error),
        )
    }

    fn forget(&mut self, dir: &str, key: u64) {
        learned_prompts::snap_forget(Path::new(dir), key);
    }

    fn writes_learned(&self) -> bool {
        true
    }

    fn reads_learned(&self) -> bool {
        true
    }
}

/// A snapshot copy for the write path (the buffer clones; the store's
/// entry stays live after the write, as upstream's retained copy does).
fn clone_snap(snap: &Snap) -> Snap {
    Snap {
        at: snap.at,
        head: snap.head,
        buf: snap.buf.clone(),
        bytes: snap.bytes,
    }
}

/// The learned states' identity: config, index, each shard's stamp, the
/// MTP header, the probe bits, the chunk, the head's presence, the
/// kernels' source hash, the OS build and the chip name, folded under
/// the port's SHA-256 whose first word is the identity (upstream
/// metal.zig:199 learnedStates's Wyhash 0x6e45; the port's state-file
/// hash rule maps it — learned_prompts.rs's established deviation). A
/// `--slide` write in place moves the shard stamps, so the identity
/// moves with the weights.
pub fn learned_identity(dir: &Path, b: &mut Metal<'_>) -> Option<u64> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for name in ["config.json", "model.safetensors.index.json"] {
        let bytes = std::fs::read(dir.join(name)).ok()?;
        h.update(&bytes);
    }
    shard_stamps(dir, &mut h)?;
    if b.head.is_some() {
        let header = safetensors_header(dir, "mtp-4bit.safetensors")?;
        h.update(&header);
    }
    let probe = learned_prompts::probe(b).ok()?;
    for x in [
        b.o.chunk as u64,
        u64::from(b.head.is_some()),
        crate::kernels::source_hash(),
        probe,
    ] {
        h.update(x.to_le_bytes());
    }
    h.update(tensorfold_lanes::prompt_imprint::os_build().as_bytes());
    h.update(b.model().gpu.device().name().as_bytes());
    let d = h.finalize();
    Some(u64::from_le_bytes(d[0..8].try_into().expect("8 bytes")))
}

/// Each safetensors file's name, size, inode and change times, sorted by
/// name: a weight written in place (--slide) moves the identity
/// (upstream metal.zig:217 shardStamps).
fn shard_stamps(dir: &Path, h: &mut (impl sha2::Digest + Sized)) -> Option<()> {
    let mut names: Vec<(String, std::fs::Metadata)> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| (e.file_name().to_string_lossy().to_string(), e.metadata().ok()))
        .filter_map(|(n, m)| {
            let m = m?;
            (n.ends_with(".safetensors")).then_some((n, m))
        })
        .collect();
    names.sort_by(|a, b| a.0.cmp(&b.0));
    use std::os::unix::fs::MetadataExt;
    for (name, info) in names {
        let stamp: [u128; 4] = [
            info.len() as u128,
            info.ino() as u128,
            info.mtime() as u128,
            info.ctime() as u128,
        ];
        h.update(name.as_bytes());
        for x in stamp {
            h.update(x.to_le_bytes());
        }
    }
    Some(())
}

/// A safetensors file's header: its tensors' names, shapes and offsets
/// (upstream metal.zig:243 safetensorsHeader — the 8-byte length, then
/// the JSON).
fn safetensors_header(dir: &Path, name: &str) -> Option<Vec<u8>> {
    let mut f = std::fs::File::open(dir.join(name)).ok()?;
    use std::io::Read;
    let mut n = [0u8; 8];
    f.read_exact(&mut n).ok()?;
    let n = u64::from_le_bytes(n);
    if n > 1 << 24 {
        return None;
    }
    let mut head = vec![0u8; n as usize];
    f.read_exact(&mut head).ok()?;
    Some(head)
}

//! Nemotron's prompt states for the prompt cache: Mamba conv and SSM
//! states, the KV and head KV prefixes.
//!
//! Port of `zig/src/families/nemotron/snapshot.zig` (144 lines), over
//! the backend's submit. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::Buffer;

use crate::backend::Metal;
use crate::config::Config;
use crate::error::Error;
use crate::state::{Cache, options};

/// One kept state: `at` prompt tokens of one stream, in one buffer the
/// GPU copies on the engine's queue (upstream snapshot.zig:12 Snap —
/// the port's Box in place of the heap pointer).
pub struct Snap {
    pub at: u32,
    pub head: bool,
    pub buf: Buffer,
    pub bytes: usize,
}

fn conv_bytes(c: &Config) -> usize {
    (c.conv_kernel - 1) * c.conv_dim() * 2
}

fn ssm_bytes(c: &Config) -> usize {
    c.mamba_heads * c.mamba_head_dim * c.state * 4
}

/// One head's key (or value) rows for `at` tokens (upstream
/// snapshot.zig:23 rowBytes).
fn row_bytes(c: &Config, at: usize) -> usize {
    at * c.head_dim * 2
}

/// The bytes a state at `at` tokens takes (with the head's cache when
/// `head`) (upstream snapshot.zig:28 bytes).
pub fn bytes(c: &Config, at: usize, head: bool) -> usize {
    let kvs = c.count(crate::config::Kind::Attention) + usize::from(head);
    c.count(crate::config::Kind::Mamba) * (conv_bytes(c) + ssm_bytes(c))
        + kvs * 2 * c.kv_heads * row_bytes(c, at)
}

/// Copies between a stream's live rows (Mamba states in `slot`) and
/// `snap`, a dispatch each (`into`: live to snap) (upstream
/// snapshot.zig:34 Copies).
struct Copies<'a> {
    c: *mut Cache,
    slot: u32,
    snap: &'a Snap,
    into: bool,
}

impl Copies<'_> {
    /// (upstream snapshot.zig:40 part — every part reads and writes its
    /// own rows)
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn part(
        &self,
        kernels: &crate::kernels::Kernels,
        e: &mut crate::forward::Enc,
        off: &mut usize,
        live: &Buffer,
        live_off: usize,
        n: usize,
    ) {
        e.alongside();
        e.pipe(kernels.get("tf_copy_u32"));
        if self.into {
            e.buf(live, live_off, 0);
            e.buf(&self.snap.buf, *off, 1);
        } else {
            e.buf(&self.snap.buf, *off, 0);
            e.buf(live, live_off, 1);
        }
        e.run([n / 4, 1, 1], [256, 1, 1]);
        *off += n;
    }

    fn encode(&self, b: &mut Metal, e: &mut crate::forward::Enc) -> Result<(), Error> {
        let c = &b.model().config;
        let mut off = 0usize;
        let (layers, convs, ssms) = (b.pool.layers, b.pool.conv.clone(), b.pool.ssm.clone());
        for m in 0..layers {
            self.part(
                &b.model().kernels,
                e,
                &mut off,
                &convs[m],
                self.slot as usize * conv_bytes(c),
                conv_bytes(c),
            );
            self.part(
                &b.model().kernels,
                e,
                &mut off,
                &ssms[m],
                self.slot as usize * ssm_bytes(c),
                ssm_bytes(c),
            );
        }
        let n = row_bytes(c, self.snap.at as usize);
        // Safety: the registered Box's cache.
        let cc = unsafe { &mut *self.c };
        let mtp_kv = cc.mtp.clone();
        for i in 0..cc.attentions + usize::from(cc.mtp.is_some()) {
            let kv = if i < cc.attentions {
                cc.kv[i].clone()
            } else {
                mtp_kv.clone().expect("the head's cache")
            };
            for h in 0..c.kv_heads {
                self.part(&b.model().kernels, e, &mut off, &kv.k, row_bytes(c, h * kv.capacity), n);
                self.part(&b.model().kernels, e, &mut off, &kv.v, row_bytes(c, h * kv.capacity), n);
            }
        }
        if off != self.snap.bytes {
            return Err(Error::SnapshotSize);
        }
        Ok(())
    }
}

/// The stream's state after `at` prompt tokens (its pass stands there)
/// into a new buffer, copied on the queue (upstream snapshot.zig:71
/// save).
pub fn save(b: &mut Metal, cache: &mut Cache, at: u32) -> Result<Box<Snap>, Error> {
    let head = cache.mtp.is_some();
    if at == 0
        || cache.len != at as usize
        || cache.replay != 0
        || cache.pending.is_some()
        || (head && cache.mtp_len != at as usize)
    {
        return Err(Error::SnapshotOutOfStep);
    }
    let n = bytes(&b.model().config, at as usize, head);
    let snap = Box::new(Snap {
        at,
        head,
        buf: b.model().gpu.device().buffer_with_options(n, options()),
        bytes: n,
    });
    let slot = cache.slot;
    let c_ptr: *mut Cache = cache;
    let copies = Copies {
        c: c_ptr,
        slot,
        snap: &snap,
        into: true,
    };
    let end = b.next;
    let mut body = |b: &mut Metal, e: &mut crate::forward::Enc| -> Result<(), Error> {
        copies.encode(b, e)
    };
    b.submit(crate::timing::Kind::Prefill, end, &mut body)?;
    Ok(snap)
}

/// A fresh stream's cache becomes `snap`'s, in a new state slot,
/// copied on the queue before its first prompt chunk (upstream
/// snapshot.zig:84 restore).
pub fn restore(b: &mut Metal, cache: &mut Cache, snap: &Snap) -> Result<(), Error> {
    if cache.len != 0 || snap.head != cache.mtp.is_some() {
        return Err(Error::SnapshotLayout);
    }
    if snap.at as usize + 1 > cache.kv[0].capacity {
        return Err(Error::ContextFull);
    }
    let slot = b.pool.take().map_err(|e| Error::Lanes(e.to_string()))?;
    let c_ptr: *mut Cache = cache;
    let copies = Copies {
        c: c_ptr,
        slot,
        snap,
        into: false,
    };
    let end = b.next;
    let mut body = |b: &mut Metal, e: &mut crate::forward::Enc| -> Result<(), Error> {
        copies.encode(b, e)
    };
    let result = b.submit(crate::timing::Kind::Prefill, end, &mut body);
    if result.is_err() {
        b.pool.give(slot);
        return result;
    }
    // Safety: the registered Box's cache.
    let c = unsafe { &mut *c_ptr };
    c.advance(&mut b.pool, snap.at as usize, slot);
    if c.mtp.is_some() {
        c.mtp_len = snap.at as usize;
    }
    Ok(())
}

/// A state's buffer goes once no command buffer in flight reads it
/// (the queue holds unretained references) (upstream snapshot.zig:95
/// drop — the port's Box frees on scope; the drain is the point).
pub fn drop_snap(b: &mut Metal, snap: Box<Snap>) {
    let _ = b.drain();
    drop(snap);
}

/// The prompt cache's Snapshots functions over the Metal backend
/// (upstream snapshot.zig:102 Cached — the *anyopaque erasure belongs
/// to the serve glue; the port's fns take the backend and the stream's
/// key directly).
pub struct Cached;

impl Cached {
    /// (upstream snapshot.zig:107 snapBytes)
    pub fn snap_bytes(b: &Metal, at: u32) -> u64 {
        bytes(&b.model().config, at as usize, b.head.is_some()) as u64
    }

    /// (upstream snapshot.zig:112 snapSave — the owner key's cache)
    pub fn snap_save(b: &mut Metal, owner: usize, at: u32) -> Result<Box<Snap>, Error> {
        let c_ptr: *mut Cache = b
            .caches
            .get_mut(&owner)
            .map(|c| &mut **c as *mut Cache)
            .ok_or(Error::NoSuchToken)?;
        // Safety: the registered Box's cache, the store's entry alive
        // while it is.
        let c = unsafe { &mut *c_ptr };
        save(b, c, at)
    }

    /// (upstream snapshot.zig:118 snapRestore — the prompt pass
    /// restores, before its first chunk)
    pub fn snap_restore() -> Result<(), Error> {
        Err(Error::BackendRestores)
    }

    /// (upstream snapshot.zig:122 snapDrop)
    pub fn snap_drop(b: &mut Metal, saved: Box<Snap>) {
        drop_snap(b, saved);
    }
}

#[cfg(test)]
mod tests {
    use super::bytes;
    use crate::config::{Config, Kind};

    /// A state's bytes: fixed Mamba states, then a key and value row
    /// per KV head and attention layer a token (upstream snapshot.zig
    /// :127 — mirrored).
    #[test]
    fn the_state_bytes_walk() {
        // the walk's own config: the fields the bytes read (the
        // Lightning shape's mamba/moe/attention triple)
        let mut c = Config::new_for_tests();
        c.conv_kernel = 4;
        c.mamba_heads = 64;
        c.mamba_head_dim = 64;
        c.groups = 8;
        c.state = 128;
        c.head_dim = 128;
        c.kv_heads = 2;
        c.layers = 3;
        c.kinds = vec![Kind::Mamba, Kind::Moe, Kind::Attention];
        let fixed = 3 * 6144 * 2 + 64 * 64 * 128 * 4;
        assert_eq!(bytes(&c, 0, true), fixed);
        assert_eq!(bytes(&c, 1, true) - bytes(&c, 0, true), 2 * 2 * 2 * 128 * 2);
        assert_eq!(bytes(&c, 1, false) - bytes(&c, 0, false), 2 * 2 * 128 * 2);
    }
}

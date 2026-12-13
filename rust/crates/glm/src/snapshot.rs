//! A slot's prompt state at a chunk end: KDA states, conv windows, MLA
//! prefixes (resident: left in the slot, valid until it writes below).
//!
//! Port of `zig/src/families/glm/snapshot.zig` (95 lines).

use tensorfold_metal::{Buffer, Encoder};

use crate::config::{Config, Kind};
use crate::forward::Ctx;
use crate::state::State;
use crate::weights::Ref;

/// One kept state: `at` prompt tokens of one stream, in one buffer (an id
/// both Macs of a pair name it by).
///
/// Upstream: snapshot.zig:10  Snap.
pub struct Snap {
    pub id: u32,
    pub at: u32,
    pub buf: Buffer,
    pub bytes: usize,
    /// resident: the slot whose MLA caches hold this state's prefix
    pub home: Option<u32>,
    /// resident, and its slot has since written a row below `at`
    pub stale: bool,
}

impl Snap {
    pub fn new(id: u32, at: u32, buf: Buffer, bytes: usize) -> Snap {
        Snap { id, at, buf, bytes, home: None, stale: false }
    }

    /// The buffer (the slots' copy paths bind it beside the slot's state).
    pub fn buf_handle(&self) -> &Buffer {
        &self.buf
    }

    /// The snapshot's bytes (the caller synced first — upstream's
    /// `writeSnap` flushes before the file write, `probe` after the copy).
    pub fn bytes_view(&self) -> &[u8] {
        self.buf.bytes()
    }
}

/// Upstream: snapshot.zig:19  stBytes.
fn st_bytes(c: &Config) -> usize {
    c.kda_heads as usize * c.kda_dim as usize * c.kda_dim as usize * 4
}

/// Upstream: snapshot.zig:23  csBytes.
fn cs_bytes(c: &Config) -> usize {
    (c.conv - 1) as usize * 3 * c.kda_width() as usize * 2
}

/// Upstream: snapshot.zig:27  mlaCount.
fn mla_count(c: &Config) -> usize {
    c.count_kind(Kind::Mla) as usize + if c.mtp > 0 { 1 } else { 0 }
}

/// The pooled index blocks `at` tokens hold (a partial last block is
/// copied, never read until whole).
///
/// Upstream: snapshot.zig:32  blocks.
pub fn blocks(c: &Config, at: u32) -> usize {
    (at / c.kpool) as usize + 1
}

/// The bytes a state at `at` tokens takes (resident: the KDA states
/// alone).
///
/// Upstream: snapshot.zig:37  bytes.
pub fn bytes(c: &Config, at: u32, resident: bool) -> usize {
    let mla =
        at as usize * (c.kv_lora + 2 * c.i_dim) as usize * 2 + blocks(c, at) * c.i_dim as usize * 2;
    c.count_kind(Kind::Kda) as usize * (st_bytes(c) + cs_bytes(c))
        + if resident { 0 } else { mla_count(c) * mla }
}

/// `n` bytes (a multiple of 4) from `src` to `dst` on the GPU.
///
/// Upstream: snapshot.zig:43  words.
fn words(x: &Ctx<'_>, e: &Encoder, src: Ref<'_>, dst: Ref<'_>, n: usize) {
    e.set_pipeline(&x.k.copy_u32);
    e.set_buffer(src.buf, src.off, 0);
    e.set_buffer(dst.buf, dst.off, 1);
    let w = (n / 4) as u32;
    e.set_value(&w, 2);
    e.dispatch((n as u64 / 4, 1, 1), (256, 1, 1));
}

/// The copies between `s` and the snapshot (`into`: to it); a resident
/// state copies KDA states alone, MLA prefixes from `home` when not `s`.
///
/// Upstream: snapshot.zig:52  copy — the state's mutation (the restore's
/// slot reset and positions) is the port's `&mut State`, called between
/// encodes exactly where upstream mutates through `*State`.
pub fn copy(
    x: &Ctx<'_>,
    e: &Encoder,
    s: &State<'_>,
    snap: Ref<'_>,
    at: u32,
    into: bool,
    home: Option<&State<'_>>,
) -> Restore {
    let c = x.c;
    let mut off: usize = 0;
    for l in s.kda[..c.count_kind(Kind::Kda) as usize].iter() {
        // the state the next chunk reads: the current slot's, restored into slot 0
        let cur = l.cur as usize;
        let live = [
            if into { l.st[cur] } else { l.st[0] },
            if into { l.cs[cur] } else { l.cs[0] },
        ];
        for (r, n) in live.into_iter().zip([st_bytes(c), cs_bytes(c)]) {
            if into {
                words(x, e, r, snap.at(off), n);
            } else {
                words(x, e, snap.at(off), r, n);
            }
            off += n;
        }
    }
    for (mi, cc) in s.mla[..mla_count(c)].iter().enumerate() {
        let parts = [cc.keys, cc.ik, cc.ig, cc.pool];
        let sizes = [
            at as usize * c.kv_lora as usize * 2,
            at as usize * c.i_dim as usize * 2,
            at as usize * c.i_dim as usize * 2,
            blocks(c, at) * c.i_dim as usize * 2,
        ];
        if let Some(h) = home {
            if into || std::ptr::eq(h, s) {
                continue;
            }
            let hh = &h.mla[mi];
            for ((src, r), n) in [hh.keys, hh.ik, hh.ig, hh.pool]
                .into_iter()
                .zip(parts)
                .zip(sizes)
            {
                words(x, e, src, r, n);
            }
            continue;
        }
        for (r, n) in parts.into_iter().zip(sizes) {
            if into {
                words(x, e, r, snap.at(off), n);
            } else {
                words(x, e, snap.at(off), r, n);
            }
            off += n;
        }
    }
    assert_eq!(bytes(c, at, home.is_some()), off);
    if into {
        return Restore { at, kda: 0 };
    }
    Restore { at, kda: c.count_kind(Kind::Kda) }
}

/// A restore's host-side half: upstream mutates the state through `*State`
/// inside `copy` (the cur slot reset and the positions); the port's context
/// borrows the state immutably while it encodes, so the restoration is
/// applied to the caller's `&mut` between encodes — the GPU reads neither
/// until the next window.
#[derive(Clone, Copy)]
pub struct Restore {
    at: u32,
    kda: u32,
}

impl Restore {
    pub fn apply(self, s: &mut State<'_>) {
        if self.kda == 0 {
            return;
        }
        for l in s.kda[..self.kda as usize].iter_mut() {
            l.cur = 0;
        }
        s.pos = self.at;
        s.mtp_pos = self.at;
    }
}

/// A learned state's file for one rank of the pair: `<dir>`/`<key>`.r`<rank>`.bin.
///
/// Upstream: snapshot.zig:84  path.
pub fn path(dir: &str, key: u64, rank: u32) -> String {
    format!("{dir}/{key:016x}.r{rank}.bin")
}

/// Upstream: snapshot.zig:87  writeFile — through the half-file envelope.
pub fn write_file(snap: &Snap, file: &str) -> Result<(), crate::snapshot_file::HalfError> {
    // Safety: no GPU work in flight on the buffer (the engine syncs first).
    let b = snap.buf.bytes();
    crate::snapshot_file::write(file, snap.at, &b[..snap.bytes])
}

/// Upstream: snapshot.zig:90  readFile.
pub fn read_file(snap: &mut Snap, file: &str) -> Result<(), crate::snapshot_file::HalfError> {
    // Safety: no GPU work in flight; the read fills the whole span.
    let b = snap.buf.bytes_mut();
    crate::snapshot_file::read(file, snap.at, &mut b[..snap.bytes])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::state::{self, Arena};

    /// The pure count: the pinned shape's per-layer KDA bytes and the MLA
    /// prefixes at a given length, resident and not.
    #[test]
    fn the_state_bytes_by_residency() {
        let c = Config::default();
        // 64 heads, 128 dim, fp32 states: 4 MiB; conv - 1 taps of 3 × 8192
        // bf16: 147456 bytes; 34 layers
        assert_eq!(64 * 128 * 128 * 4, st_bytes(&c));
        assert_eq!(3 * 3 * 8192 * 2, cs_bytes(&c));
        let at = 128u32;
        let kda = c.count_kind(Kind::Kda) as usize * (st_bytes(&c) + cs_bytes(&c));
        assert_eq!(kda, bytes(&c, at, true));
        let mla = mla_count(&c)
            * (at as usize * (c.kv_lora + 2 * c.i_dim) as usize * 2 + (at / c.kpool + 1) as usize * c.i_dim as usize * 2);
        assert_eq!(kda + mla, bytes(&c, at, false));
        assert_eq!(33, blocks(&c, 128));
    }

    /// The port's own live gate: the copy round-trip — fill a state's KDA
    /// and MLA caches with a pattern, snapshot it, restore into a fresh
    /// state, and read the pattern back through the GPU's own copies.
    #[test]
    fn a_state_round_trips_through_a_snapshot() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let c = Config::default();
        let at = 128u32;
        let cap = at;
        let arena = Arena::new(&gpu);
        let (mut from, _sc) = state::init(&arena, &c, cap);
        let (mut to, _sc2) = state::init(&arena, &c, cap);
        let total = bytes(&c, at, false);
        let snap_buf = gpu.buffer_with_options(total, tensorfold_metal::Gpu::shared_untracked());
        let snap = Ref::whole(&snap_buf);

        // a pattern through every copied span: KDA states and convs, the
        // MLA keys, indexers, gates and pools
        // Safety: fresh buffers, nothing in flight.
        unsafe {
            let fill = |r: Ref<'_>, tag: u8| {
                std::slice::from_raw_parts_mut(r.addr(), 1024)
                    .iter_mut()
                    .enumerate()
                    .for_each(|(i, b)| *b = tag ^ (i % 251) as u8);
            };
            for (i, l) in from.kda[..c.count_kind(Kind::Kda) as usize].iter_mut().enumerate() {
                l.cur = if i % 2 == 0 { 0 } else { 1 }; // the live slot varies
                fill(l.st[l.cur as usize], 0x40 + i as u8);
                fill(l.cs[l.cur as usize], 0x80 + i as u8);
            }
            for (i, m) in from.mla[..mla_count(&c)].iter_mut().enumerate() {
                fill(m.keys, 0x20 + i as u8);
                fill(m.ik, 0x30 + i as u8);
                fill(m.ig, 0x50 + i as u8);
                fill(m.pool, 0x60 + i as u8);
            }
        }

        // a dry load's weights: the copy path never reads them, and dry
        // allocates nothing but the plan
        let dir = std::env::temp_dir().join(format!("glm-snapshot-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::test_checkpoint::write_checkpoint(
            &dir,
            &crate::test_checkpoint::tensors_for(&c, None, None),
        );
        let store = crate::weights::WeightsStore::new(&gpu);
        let w = crate::weights::load(&store, dir.to_str().unwrap(), &c, 1, true).unwrap();
        let k = crate::kernels::load(gpu.device()).unwrap();
        let sc = state::init(&arena, &c, cap).1;
        let restore = {
            let x = Ctx::new(&k, &c, &w, &from, &sc);
            let pass = gpu.compute_pass();
            let enc = pass.encoder();
            copy(&x, &enc, &from, snap, at, true, None);
            let restore = copy(&x, &enc, &to, snap, at, false, None);
            pass.submit().unwrap();
            restore
        };
        restore.apply(&mut to);

        // the restore lands at slot 0 and rewinds the positions
        assert_eq!(0, to.kda[0].cur);
        assert_eq!(at, to.pos);
        assert_eq!(at, to.mtp_pos);
        // Safety: the pass above waited.
        unsafe {
            for (i, l) in to.kda[..c.count_kind(Kind::Kda) as usize].iter().enumerate() {
                let want_tag = 0x40 + i as u8; // the tag is the layer's; the live slot varied
                let got = std::slice::from_raw_parts(l.st[0].addr(), 1024);
                assert!(got.iter().enumerate().all(|(j, b)| *b == want_tag ^ (j % 251) as u8));
            }
            for (i, m) in to.mla[..mla_count(&c)].iter().enumerate() {
                let got = std::slice::from_raw_parts(m.keys.addr(), 1024);
                assert!(got.iter().enumerate().all(|(j, b)| *b == (0x20 + i as u8) ^ (j % 251) as u8));
            }
        }
    }

}

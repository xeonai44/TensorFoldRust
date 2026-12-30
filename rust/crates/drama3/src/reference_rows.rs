//! A CUDA reference cache entry's layout: both recurrent blocks, then each K
//! and V cache's first rows, in that order.
//!
//! Port of `zig/src/families/drama3/cuda/reference_rows.zig` (86 lines). The
//! upstream raw `u64` addresses and `HostCopy` memcpy are kept as opaque
//! addresses with a safe [`Copier`] trait so no production code dereferences
//! pointers; the inline walk uses a flat byte memory with `copy_within`
//! (labelled adaptation). `liveOf` takes an [`EngineView`] host record of the
//! engine fields it reads instead of a generic `anytype` engine.

use crate::config;

/// One K or V cache position, every KV head's bf16 row; positions are
/// outermost, as `qk_rope` writes them.
///
/// Upstream: `reference_rows.zig:6  pub const kv_row`.
pub const KV_ROW: usize = config::KV_HEADS * config::HEAD_DIM * 2;

/// The byte `qk_rope` writes head `g`'s element `i` at position `pos` to:
/// `kc[(pos * kv_heads + g) * head_dim + i]`.
///
/// Upstream: `reference_rows.zig:9  pub fn kvOffset`.
#[must_use]
pub fn kv_offset(pos: usize, g: usize, i: usize) -> usize {
    ((pos * config::KV_HEADS + g) * config::HEAD_DIM + i) * 2
}

/// The live buffers an entry copies, in entry order.
///
/// Upstream: `reference_rows.zig:13  pub const Live`.
#[derive(Clone, Copy, Debug)]
pub struct Live<'a> {
    pub state: [u64; 2],
    pub state_bytes: [usize; 2],
    pub caches: &'a [u64],
}

/// The most K and V caches an entry copies: every backbone and tower layer's.
///
/// Upstream: `reference_rows.zig:16  pub const max_caches`.
pub const MAX_CACHES: usize = 2 * (config::LAYERS + config::TOWER_LAYERS);

/// The engine fields `liveOf` reads, as a host record.
///
/// Upstream: `reference_rows.zig:20  pub fn liveOf`'s `e` fields.
#[derive(Clone, Copy, Debug)]
pub struct EngineView {
    pub full_attention: [bool; config::LAYERS],
    pub kv_bb: [[u64; 2]; config::LAYERS],
    pub kv_tw: [[u64; 2]; config::TOWER_LAYERS],
    pub state_bufs: [u64; 2],
    pub state_bytes: [usize; 2],
}

impl Default for EngineView {
    fn default() -> EngineView {
        EngineView {
            full_attention: [false; config::LAYERS],
            kv_bb: [[0; 2]; config::LAYERS],
            kv_tw: [[0; 2]; config::TOWER_LAYERS],
            state_bufs: [0; 2],
            state_bytes: [0; 2],
        }
    }
}

/// An engine's live buffers: its recurrent blocks, then each full-attention
/// backbone layer's K and V, then the tower's.
///
/// Upstream: `reference_rows.zig:20  pub fn liveOf`.
pub fn live_of<'a>(e: &EngineView, caches: &'a mut [u64; MAX_CACHES]) -> Live<'a> {
    let mut n = 0usize;
    for li in 0..config::LAYERS {
        if e.full_attention[li] {
            for kv in e.kv_bb[li] {
                caches[n] = kv;
                n += 1;
            }
        }
    }
    for pair in e.kv_tw {
        for kv in pair {
            caches[n] = kv;
            n += 1;
        }
    }
    Live {
        state: e.state_bufs,
        state_bytes: e.state_bytes,
        caches: &caches[..n],
    }
}

/// Entry bytes for the state after `rows` prompt rows.
///
/// Upstream: `reference_rows.zig:32  pub fn bytes`.
#[must_use]
pub fn bytes(live: Live<'_>, rows: usize) -> usize {
    live.state_bytes[0] + live.state_bytes[1] + live.caches.len() * rows * KV_ROW
}

/// The row copier `move` uses (`copier.copyRow(src, dst, n)` upstream).
pub trait Copier {
    type Error;
    /// Copy `n` bytes from `src` to `dst`.
    ///
    /// # Errors
    /// The copier's own refusal.
    fn copy_row(&mut self, src: u64, dst: u64, n: usize) -> Result<(), Self::Error>;
}

/// Copies the state after `rows` rows between `live` and the entry at
/// `saved` through `copier.copy_row(src, dst, n)`.
///
/// Upstream: `reference_rows.zig:37  pub fn move`.
///
/// # Errors
/// The copier's refusal.
pub fn move_rows<C: Copier>(
    copier: &mut C,
    live: Live<'_>,
    saved: u64,
    rows: usize,
    load: bool,
) -> Result<usize, C::Error> {
    let mut at = saved;
    for (buf, n) in live.state.into_iter().zip(live.state_bytes) {
        at = move_run(copier, buf, at, n, load)?;
    }
    for &cache in live.caches {
        at = move_run(copier, cache, at, rows * KV_ROW, load)?;
    }
    Ok((at - saved) as usize)
}

fn move_run<C: Copier>(
    copier: &mut C,
    live: u64,
    saved: u64,
    n: usize,
    load: bool,
) -> Result<u64, C::Error> {
    if load {
        copier.copy_row(saved, live, n)?;
    } else {
        copier.copy_row(live, saved, n)?;
    }
    Ok(saved + n as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, Eq)]
    struct TestError;

    /// A flat host memory addressed by byte offsets; `copy_row` is a safe
    /// `copy_within` (the port's replacement for `HostCopy`'s raw memcpy).
    struct Mem {
        bytes: Vec<u8>,
    }

    impl Copier for Mem {
        type Error = TestError;

        fn copy_row(&mut self, src: u64, dst: u64, n: usize) -> Result<(), TestError> {
            let src = usize::try_from(src).map_err(|_| TestError)?;
            let dst = usize::try_from(dst).map_err(|_| TestError)?;
            let send = src.checked_add(n).ok_or(TestError)?;
            let dend = dst.checked_add(n).ok_or(TestError)?;
            if send > self.bytes.len() || dend > self.bytes.len() {
                return Err(TestError);
            }
            self.bytes.copy_within(src..send, dst);
            Ok(())
        }
    }

    /// Mirrors `reference_rows.zig:58` test "drama reference rows: a restored K
    /// or V cache holds exactly the saved positions, every head in place".
    #[test]
    fn a_restored_k_or_v_cache_holds_exactly_the_saved_positions_every_head_in_place() {
        let ctx = 8usize;
        let per_cache = ctx * KV_ROW;
        let cache0 = 64usize;
        let cache1 = cache0 + per_cache;
        let entry = (cache1 + per_cache).next_multiple_of(64);
        let total = entry
            + bytes(
                Live {
                    state: [0, 24],
                    state_bytes: [24, 24],
                    caches: &[cache0 as u64, cache1 as u64],
                },
                ctx,
            )
            + 64;
        for rows in [1usize, 5, ctx] {
            let mut mem = Mem {
                bytes: vec![0u8; total],
            };
            for (ci, base) in [cache0, cache1].into_iter().enumerate() {
                for pos in 0..ctx {
                    for g in 0..config::KV_HEADS {
                        for i in 0..config::HEAD_DIM {
                            let v = (ci * 4096 + pos * 512 + g * 256 + i) as u16;
                            let at = base + kv_offset(pos, g, i);
                            mem.bytes[at..at + 2].copy_from_slice(&v.to_ne_bytes());
                        }
                    }
                }
            }
            for si in 0..2 {
                for at in 0..24 {
                    mem.bytes[si * 24 + at] = (si * 100 + at) as u8;
                }
            }
            let want_cache = mem.bytes[cache0..cache1 + per_cache].to_vec();
            let want_state = mem.bytes[0..48].to_vec();
            let addrs = [cache0 as u64, cache1 as u64];
            let live = Live {
                state: [0, 24],
                state_bytes: [24, 24],
                caches: &addrs,
            };
            let expect_bytes = bytes(live, rows);
            let saved = entry as u64;
            assert_eq!(
                expect_bytes,
                move_rows(&mut mem, live, saved, rows, false).expect("save")
            );
            // another request's rows
            for b in &mut mem.bytes[cache0..cache1 + per_cache] {
                *b = 0xa5;
            }
            for b in &mut mem.bytes[0..48] {
                *b = 0x5a;
            }
            assert_eq!(
                expect_bytes,
                move_rows(&mut mem, live, saved, rows, true).expect("load")
            );
            assert_eq!(&want_state[..], &mem.bytes[0..48]);
            for (base, want) in [cache0, cache1]
                .into_iter()
                .zip([&want_cache[..per_cache], &want_cache[per_cache..]])
            {
                for pos in 0..ctx {
                    for g in 0..config::KV_HEADS {
                        for i in 0..config::HEAD_DIM {
                            let at = kv_offset(pos, g, i);
                            let got = u16::from_ne_bytes([
                                mem.bytes[base + at],
                                mem.bytes[base + at + 1],
                            ]);
                            let expected = if pos < rows {
                                u16::from_ne_bytes([want[at], want[at + 1]])
                            } else {
                                0xa5a5
                            };
                            assert_eq!(expected, got, "cache pos {pos} head {g} i {i}");
                        }
                    }
                }
            }
        }
    }

    /// Port-added: `live_of` copies the full-attention backbone caches in
    /// layer order, then every tower layer pair; `bytes` sums both states and
    /// each cache's `rows * kv_row`.
    #[test]
    fn live_of_orders_backbone_then_tower_caches_and_bytes_sizes_them() {
        let mut view = EngineView::default();
        view.full_attention[3] = true;
        view.full_attention[7] = true;
        view.kv_bb[0] = [101, 102];
        view.kv_bb[3] = [201, 202];
        view.kv_bb[7] = [301, 302];
        for (i, pair) in view.kv_tw.iter_mut().enumerate() {
            *pair = [1000 + 2 * i as u64, 1001 + 2 * i as u64];
        }
        view.state_bufs = [11, 12];
        view.state_bytes = [24, 40];
        let mut caches = [0u64; MAX_CACHES];
        let live = live_of(&view, &mut caches);
        assert_eq!([11, 12], live.state);
        assert_eq!([24, 40], live.state_bytes);
        assert_eq!(4 + 2 * config::TOWER_LAYERS, live.caches.len());
        assert_eq!(&[201, 202, 301, 302], &live.caches[..4]);
        assert_eq!([1000, 1001], live.caches[4..6]);
        assert_eq!(
            [
                1000 + 2 * (config::TOWER_LAYERS - 1) as u64,
                1001 + 2 * (config::TOWER_LAYERS - 1) as u64
            ],
            live.caches[live.caches.len() - 2..]
        );
        assert_eq!(3 * KV_ROW, 3 * 1024);
        assert_eq!(64 + live.caches.len() * 5 * KV_ROW, bytes(live, 5));
        assert_eq!(kv_offset(3, 1, 255), ((3 * 2 + 1) * 256 + 255) * 2);
    }
}

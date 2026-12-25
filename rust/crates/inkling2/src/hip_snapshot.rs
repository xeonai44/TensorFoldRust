//! A loop stream's kept state in snapshot order via kept_state.rs: copy pieces over loop.CacheLayout, no device.
//!
//! Port of `zig/src/families/inkling2/hip_snapshot.zig` (185 lines).

use crate::config;
use crate::kept_state;
use crate::plan::{self, Kind, Plan};
use crate::r#loop::{CacheLayout, SnapshotSlot};

/// One copy: `len` bytes at `slot` in a stream's cache and at `saved` in its snapshot, both byte offsets.
/// (hip_snapshot.zig:9 Piece).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Piece {
    pub slot: u64,
    pub saved: u64,
    pub len: u64,
}

/// Positions a visit keeps at `at`: all of them on a global layer, the window less one on a sliding layer.
///
/// Upstream: `hip_snapshot.zig:12  pub fn kept`.
pub fn kept(c: &config::Text, layer: &plan::Layer, at: u64) -> u64 {
    kept_state::kept(layer.kind == Kind::Global, c.window, at)
}

/// The positions one K (or V) head of a visit holds: its ring, as the cache layout sized it.
///
/// Upstream: `hip_snapshot.zig:17  pub fn ring`.
pub fn ring(layer: &plan::Layer, slot: SnapshotSlot) -> u64 {
    slot.kv_bytes / (2 * row_bytes(layer) * u64::from(layer.heads.kv))
}

/// One position of one head: `dim` bf16 values (the caches are head-major, [kv head][ring][dim]).
fn row_bytes(layer: &plan::Layer) -> u64 {
    u64::from(layer.heads.dim) * 2
}

/// Every visit's caches as kept_state.rs sees them: slot-relative byte offsets for K and V.
///
/// Upstream: `hip_snapshot.zig:25  pub fn visits`.
pub fn visits<'a>(
    p: &Plan,
    l: &CacheLayout,
    out: &'a mut [kept_state::Visit; config::MAX_VISITS],
) -> (usize, &'a [kept_state::Visit]) {
    let n = p.n_visits as usize;
    for (kv, visit) in out[..n].iter_mut().zip(&p.visits[..n]) {
        let layer = p.at(visit.layer);
        let slot = l.at(visit.cache_slot);
        *kv = kept_state::Visit {
            k: slot.kv_offset,
            v: slot.kv_offset + slot.kv_bytes / 2,
            heads: layer.heads.kv,
            ring: ring(layer, slot),
            row: row_bytes(layer),
            global: layer.kind == Kind::Global,
        };
    }
    (n, &out[..n])
}

/// Snapshot bytes at `at`: every visit's kept K and V rows (via kept_state.bytes) and the slot's whole conv region.
///
/// Upstream: `hip_snapshot.zig:45  pub fn bytes`.
pub fn bytes(c: &config::Text, p: &Plan, l: &CacheLayout, at: u64) -> u64 {
    let mut vs = [kept_state::Visit::default(); config::MAX_VISITS];
    let (n, visits) = visits(p, l, &mut vs);
    let _ = n;
    l.bytes - l.at(0).conv_offset + kept_state::bytes(visits, c.window, at)
}

/// The state kept at `at` to `visitor.piece`: kept_state.Walk's K/V pieces in packed order, then all conv states.
///
/// Upstream: `hip_snapshot.zig:52  pub fn walk`.
pub fn walk<E>(
    c: &config::Text,
    p: &Plan,
    l: &CacheLayout,
    at: u64,
    visitor: &mut impl FnMut(Piece) -> Result<(), E>,
) -> Result<u64, E> {
    let mut vs = [kept_state::Visit::default(); config::MAX_VISITS];
    let (_, visits) = visits(p, l, &mut vs);
    let mut w = kept_state::Walk::init(visits, c.window, at);
    for piece in w.by_ref() {
        visitor(Piece {
            slot: piece.cache,
            saved: piece.offset,
            len: piece.len,
        })?;
    }
    let conv = l.at(0).conv_offset;
    let conv_len = l.bytes - conv;
    let saved = w.offset();
    visitor(Piece {
        slot: conv,
        saved,
        len: conv_len,
    })?;
    Ok(saved + conv_len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Config, Why};
    use crate::hip_attention;
    use crate::plan::{self, Precision};
    use crate::r#loop as loop_layout;

    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    const TINY_MINI: &[u8] = include_bytes!("../tests/fixtures/tiny_mini_config.json");

    struct Shape {
        c: Config,
        p: Plan,
    }

    impl Shape {
        fn init(json: &[u8]) -> Shape {
            let mut why = Why::default();
            let c = config::parse(json, &mut why).unwrap();
            let prec = vec![Precision::Nvfp4; c.text.layers as usize];
            let p = plan::build(&c.text, &prec).unwrap();
            Shape { c, p }
        }
    }

    #[test]
    fn a_visits_ring_is_the_cache_layouts_and_hip_attentions() {
        // upstream hip_snapshot.zig:92
        for json in [MINI, TINY_MINI] {
            let s = Shape::init(json);
            for context in [8192u32, 32768, 131072, 1_048_576] {
                let l = loop_layout::CacheLayout::init(&s.c.text, &s.p, context).unwrap();
                for visit in &s.p.visits[..s.p.n_visits as usize] {
                    let layer = s.p.at(visit.layer);
                    let geometry = if layer.kind == Kind::Global {
                        hip_attention::Layer::global(context)
                    } else {
                        hip_attention::Layer::sliding(s.c.text.window, 2048.min(context))
                    };
                    let slot = l.at(visit.cache_slot);
                    assert_eq!(u64::from(geometry.ring), ring(layer, slot));
                    assert_eq!(
                        geometry.cache_bytes(layer.heads.kv as usize) as u64,
                        slot.kv_bytes / 2
                    );
                }
            }
        }
    }

    #[test]
    fn the_bytes_at_full_context_on_mini_and_tiny_inkling2_mini() {
        // upstream hip_snapshot.zig:110
        let want = [
            [439_877_632u64, 1_245_184_000, 4_466_409_472, 34_531_180_544],
            [45_562_880, 171_392_000, 674_708_480, 5_372_328_960],
        ];
        for (json, row) in [MINI, TINY_MINI].into_iter().zip(want) {
            let s = Shape::init(json);
            for (context, bytes_want) in [8192u32, 32768, 131072, 1_048_576].into_iter().zip(row) {
                let l = loop_layout::CacheLayout::init(&s.c.text, &s.p, context).unwrap();
                assert_eq!(bytes_want, bytes(&s.c.text, &s.p, &l, u64::from(context)));
                assert!(bytes(&s.c.text, &s.p, &l, u64::from(context)) < loop_layout::snapshot_bytes(&l));
            }
        }
    }

    #[test]
    fn minis_compact_snapshot_is_171_442_176_b_plus_32_768_b_a_position_once_the_window_is_full() {
        // upstream hip_snapshot.zig:121
        let s = Shape::init(MINI);
        let l = loop_layout::CacheLayout::init(&s.c.text, &s.p, 8192).unwrap();
        assert_eq!(3_833_856, l.bytes - l.at(0).conv_offset);
        assert_eq!(3_833_856, bytes(&s.c.text, &s.p, &l, 0));
        assert_eq!(
            3_833_856 + 100 * 48 * 2 * 2048,
            bytes(&s.c.text, &s.p, &l, 100)
        );
        for at in [1023u64, 1024, 5000, 8192] {
            assert_eq!(171_442_176 + at * 32_768, bytes(&s.c.text, &s.p, &l, at));
        }
    }

    #[test]
    fn tiny_inkling2_minis_pieces_split_at_the_ring_wrap_and_tile_the_snapshot() {
        // upstream hip_snapshot.zig:132
        let s = Shape::init(TINY_MINI);
        let l = loop_layout::CacheLayout::init(&s.c.text, &s.p, 8192).unwrap();
        let at: u64 = 2176 + 50; // past the sliding ring of 2,176 positions: the last 127 wrap after 77
        let mut got = Vec::new();
        let total = walk(&s.c.text, &s.p, &l, at, &mut |p| {
            got.push(p);
            Ok::<(), ()>(())
        })
        .unwrap();
        assert_eq!(bytes(&s.c.text, &s.p, &l, at), total);
        // 25 sliding visits x 2 halves x 2 heads x 2 runs, 5 global visits x 2 x 2 x 1 run, then the conv region
        assert_eq!(25 * 2 * 2 * 2 + 5 * 2 * 2 + 1, got.len());
        // visit 0 slides: K head 0 holds positions 2099..2225, rows 2099..2175 then 0..49
        let v0 = l.at(0);
        assert_eq!(
            Piece {
                slot: v0.kv_offset + 2099 * 256,
                saved: 0,
                len: 77 * 256
            },
            got[0]
        );
        assert_eq!(
            Piece {
                slot: v0.kv_offset,
                saved: 77 * 256,
                len: 50 * 256
            },
            got[1]
        );
        // K head 1 starts one ring of 2,176 rows later; V starts half the visit's bytes in
        assert_eq!(v0.kv_offset + 2176 * 256 + 2099 * 256, got[2].slot);
        assert_eq!(v0.kv_offset + v0.kv_bytes / 2 + 2099 * 256, got[4].slot);
        // visit 5 is global: one run per head from position 0, its ring the 8,192 context
        let mut global_at: usize = 0;
        for visit in &s.p.visits[..5] {
            global_at += if s.p.at(visit.layer).kind == Kind::Global {
                4
            } else {
                8
            };
        }
        assert_eq!(Kind::Global, s.p.at(s.p.visits[5].layer).kind);
        let v5 = l.at(5);
        assert_eq!(v5.kv_offset, got[global_at].slot);
        assert_eq!(at * 256, got[global_at].len);
        assert_eq!(v5.kv_offset + 8192 * 256, got[global_at + 1].slot);
        // the pieces tile the snapshot in order, no gap, no overlap; the last is every conv state
        let mut off: u64 = 0;
        for p in &got {
            assert_eq!(off, p.saved);
            off += p.len;
        }
        assert_eq!(total, off);
        let last = got[got.len() - 1];
        assert_eq!(
            Piece {
                slot: l.at(0).conv_offset,
                saved: total - 368_640,
                len: 368_640
            },
            last
        );
    }

    #[test]
    fn below_the_window_every_sliding_position_is_kept_in_one_run() {
        // upstream hip_snapshot.zig:176
        let s = Shape::init(TINY_MINI);
        let l = loop_layout::CacheLayout::init(&s.c.text, &s.p, 4096).unwrap();
        let mut got = Vec::new();
        walk(&s.c.text, &s.p, &l, 100, &mut |p| {
            got.push(p);
            Ok::<(), ()>(())
        })
        .unwrap();
        assert_eq!(30 * 2 * 2 + 1, got.len());
        assert_eq!(
            Piece {
                slot: l.at(0).kv_offset,
                saved: 0,
                len: 100 * 256
            },
            got[0]
        );
    }
}

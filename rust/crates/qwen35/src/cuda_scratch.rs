//! The engine's separate CUDA scratch allocation: mixer and dense MLP rows share
//! one region.
//!
//! Port of the host logic of `zig/src/families/qwen3_5/cuda_scratch.zig`
//! (162 lines): the alignment/slice helpers, the capacity-growth rules
//! (`growthCapacity`, `mainGrowthCeiling`, `requireCapacity`), the `scratch`
//! carve as a pure host offset plan ([`scratch_plan`] over the ported
//! `cuda_routed` scratch layout) and `ensureScratch`'s capacity decision
//! ([`ensure_capacity`]); the inline walk at `:98` is mirrored in full. Device
//! buffer replacement and graph invalidation stay with the unported CUDA
//! engine; the offsets/device pointers are the labelled host-only split.
//!
//! Upstream: `cuda_scratch.zig:15 aligned`, `:19 argmaxSlices`, `:86
//! growthCapacity`, `:93 mainGrowthCeiling`, `:100 requireCapacity` (the line
//! numbers in the port's comments follow the Zig file).

use crate::cuda_mtp_memory::MOST_VERIFY;
use crate::cuda_shapes::ROUND_MAX_ROWS;
use crate::cuda_sm110::{DK, Geometry, HEAD_DIM};
use crate::loop_weights::aligned;

/// Upstream: `cuda_scratch.zig:19  pub fn argmaxSlices`.
#[must_use]
pub fn argmax_slices(vocab: usize) -> usize {
    // `(vocab + 4095) / 4096`, the checked-free form of upstream's ceiling
    vocab.div_ceil(4096)
}

/// Upstream: `cuda_scratch.zig:15  pub fn aligned` (shared helper).
#[must_use]
pub fn align256(n: usize) -> usize {
    aligned(n)
}

/// Argument rows refusal for the scratch helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScratchError {
    InvalidScratchRows,
    ScratchCapacityExceeded,
    /// A checked size overflow (`cuda_scratch.zig`'s safe arithmetic traps).
    Overflow,
}

impl std::fmt::Display for ScratchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ScratchError::InvalidScratchRows => "InvalidScratchRows",
            ScratchError::ScratchCapacityExceeded => "ScratchCapacityExceeded",
            ScratchError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for ScratchError {}

/// A reservation for the requested rows, bounded by the ceiling: scratch_rows
/// (solo rows at most), never max_rows.
///
/// Upstream: `cuda_scratch.zig:86  pub fn growthCapacity`.
#[must_use]
pub fn growth_capacity(capacity: usize, rows: usize, ceiling: usize) -> usize {
    if capacity >= rows {
        return capacity;
    }
    if capacity == 0 {
        return rows;
    }
    rows.max(ceiling)
}

/// The main scratch also serves verify forwards, independently of the prompt
/// ceiling.
///
/// Upstream: `cuda_scratch.zig:93  fn mainGrowthCeiling`.
#[must_use]
pub fn main_growth_ceiling(prompt_rows: usize, verify_rows: usize) -> usize {
    prompt_rows.max(verify_rows)
}

/// Refuse a forward that exceeds the scratch capacity committed during startup.
///
/// Upstream: `cuda_scratch.zig:100  pub fn requireCapacity`.
///
/// # Errors
/// [`ScratchError::InvalidScratchRows`] outside `1 ..= ROUND_MAX_ROWS`,
/// [`ScratchError::ScratchCapacityExceeded`] when `rows > capacity`.
pub fn require_capacity(capacity: usize, rows: usize) -> Result<(), ScratchError> {
    if rows == 0 || rows > ROUND_MAX_ROWS {
        return Err(ScratchError::InvalidScratchRows);
    }
    if rows > capacity {
        return Err(ScratchError::ScratchCapacityExceeded);
    }
    Ok(())
}

/// The routed experts' carved offsets (upstream `cuda_routed.zig:6 Scratch`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoutedScratchPlan {
    pub logits: usize,
    pub picks: usize,
    pub wts: usize,
    pub members: usize,
    pub items: usize,
    pub counts: usize,
    pub rank: usize,
    pub hist: usize,
    pub act: usize,
    pub y: usize,
}

/// The engine scratch carve's per-field offsets and total, the pure host
/// form of the `e.*` writes in `cuda_scratch.zig:27 scratch`. Overlaps are
/// intentional (the mixer's shared start and the MLP's rewind).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScratchPlan {
    pub h: usize,
    pub x: usize,
    pub r: usize,
    pub xs: usize,
    pub mhc_streams: usize,
    pub mhc_post: usize,
    pub mhc_mix: usize,
    pub y: usize,
    pub mix: usize,
    pub z: usize,
    pub v: usize,
    pub q: usize,
    pub k: usize,
    pub qkv: usize,
    pub a: usize,
    pub b: usize,
    pub beta: usize,
    pub g: usize,
    pub qraw: usize,
    pub qn: usize,
    pub kraw: usize,
    pub vraw: usize,
    pub kn: usize,
    pub gate: usize,
    pub up: usize,
    pub act: usize,
    pub pm: usize,
    pub pl: usize,
    pub po: usize,
    pub logits: usize,
    pub routed: RoutedScratchPlan,
    pub amax: usize,
    pub picks: usize,
    pub total: usize,
}

/// One token's draw-slice scratch (`zig/src/cuda/sample.zig:84`).
pub const DRAW_ROW_SCRATCH: usize = 2 * 1024 * 4;

struct Take {
    total: usize,
}

impl Take {
    fn alloc(&mut self, bytes: usize) -> Result<usize, ScratchError> {
        let at = self.total;
        self.total = self
            .total
            .checked_add(aligned(bytes))
            .ok_or(ScratchError::Overflow)?;
        Ok(at)
    }

    fn mark(&self) -> usize {
        self.total
    }

    fn rewind(&mut self, start: usize) -> usize {
        let end = self.total;
        self.total = start;
        end
    }

    fn past(&mut self, ends: &[usize]) {
        for &end in ends {
            self.total = self.total.max(end);
        }
    }
}

fn mul(a: usize, b: usize) -> Result<usize, ScratchError> {
    a.checked_mul(b).ok_or(ScratchError::Overflow)
}

fn mul3(a: usize, b: usize, c: usize) -> Result<usize, ScratchError> {
    mul(mul(a, b)?, c)
}

/// Measure or carve row-dependent forward scratch and fixed verify buffers
/// as pure host offsets; the device carve writes these at `scratch_buf.ptr`.
///
/// Upstream: `cuda_scratch.zig:27  pub fn scratch` (the `Take` writes over
/// the engine fields; `cuda_routed.zig:20  Scratch.carve` for the routed
/// block). `mode == measure` returns zero pointers upstream; both modes share
/// the same offsets and total here.
///
/// # Errors
/// [`ScratchError::InvalidScratchRows`] outside `1 ..= ROUND_MAX_ROWS` or
/// [`ScratchError::Overflow`] on checked arithmetic.
pub fn scratch_plan(g: &Geometry, rows: usize) -> Result<ScratchPlan, ScratchError> {
    if rows == 0 || rows > ROUND_MAX_ROWS {
        return Err(ScratchError::InvalidScratchRows);
    }
    let mut t = Take { total: 0 };
    let wide = g.value_width().max(g.attn_width()).max(g.hidden);
    let mut p = ScratchPlan {
        h: t.alloc(mul3(rows, g.hidden, 2)?)?,
        x: t.alloc(mul3(rows, g.hidden, 2)?)?,
        r: t.alloc(mul3(rows, g.hidden, 2)?)?,
        xs: t.alloc(mul(rows, mul(g.intermediate.max(wide) / 64, 4)?)?)?,
        ..ScratchPlan::default()
    };
    if g.loop_.as_ref().and_then(|c| c.mhc).is_some() {
        p.mhc_streams = t.alloc(mul3(rows, 2 * g.hidden, 2)?)?;
        p.mhc_post = t.alloc(mul3(rows, 2, 4)?)?;
        p.mhc_mix = t.alloc(mul3(rows, 4, 4)?)?;
    }
    // a layer's mixer, then its MLP, pass only h, x, xs and r (outside it):
    // their rows share one start
    let shared = t.mark();
    p.y = t.alloc(mul3(rows, wide, 2)?)?;
    p.mix = t.alloc(mul3(rows, wide, 2)?)?;
    p.z = t.alloc(mul3(rows, wide, 2)?)?;
    p.v = t.alloc(mul3(rows, wide, 2)?)?;
    p.q = t.alloc(mul3(rows, mul(g.k_heads, DK)?, 2)?)?;
    p.k = t.alloc(mul3(rows, mul(g.k_heads, DK)?, 2)?)?;
    p.qkv = t.alloc(mul3(rows, g.conv_width(), 2)?)?;
    p.a = t.alloc(mul3(rows, g.v_heads, 2)?)?;
    p.b = t.alloc(mul3(rows, g.v_heads, 2)?)?;
    p.beta = t.alloc(mul3(rows, g.v_heads, 2)?)?;
    p.g = t.alloc(mul3(rows, g.v_heads, 4)?)?;
    let delta = t.rewind(shared);
    // the attention mixer's y and mix: the same rows
    p.y = t.alloc(mul3(rows, wide, 2)?)?;
    p.mix = t.alloc(mul3(rows, wide, 2)?)?;
    p.qraw = t.alloc(mul3(rows, mul(2, g.attn_width())?, 2)?)?;
    p.qn = t.alloc(mul3(rows, g.attn_width(), 2)?)?;
    let kv = mul(g.kv_heads, HEAD_DIM)?;
    p.kraw = t.alloc(mul3(rows, kv, 2)?)?;
    p.vraw = t.alloc(mul3(rows, kv, 2)?)?;
    p.kn = t.alloc(mul3(rows, kv, 2)?)?;
    let attention = t.rewind(shared);
    p.gate = t.alloc(mul3(rows, g.intermediate, 2)?)?;
    p.up = t.alloc(mul3(rows, g.intermediate, 2)?)?;
    p.act = t.alloc(mul3(rows, g.intermediate, 2)?)?;
    t.past(&[delta, attention]);
    // the decode partials: verify rows only
    let partials = mul3(MOST_VERIFY, g.q_heads, 64)?;
    p.pm = t.alloc(mul(partials, 4)?)?;
    p.pl = t.alloc(mul(partials, 4)?)?;
    p.po = t.alloc(mul3(partials, HEAD_DIM, 4)?)?;
    // a stage without the head keeps no logits
    p.logits = if g.heads {
        t.alloc(mul3(MOST_VERIFY, g.vocab, 2)?)?
    } else {
        0
    };
    if g.moe() {
        let mut r = RoutedScratchPlan::default();
        let pairs = mul(rows, g.slots())?;
        let count = g.experts + 1;
        let items = tensorfold_cuda::grouped::max_items(pairs, count, 16);
        r.logits = t.alloc(mul3(rows, count, 4)?)?;
        r.picks = t.alloc(mul(pairs, 4)?)?;
        r.wts = t.alloc(mul(pairs, 4)?)?;
        r.members = t.alloc(mul(pairs, 4)?)?;
        r.items = t.alloc(mul3(3, items, 4)?)?;
        r.counts = t.alloc(mul(2, 4)?)?;
        r.rank = t.alloc(mul(pairs, 4)?)?;
        r.hist = t.alloc(mul(mul(pairs.div_ceil(1024), count)?, 4)?)?;
        r.act = t.alloc(mul3(pairs, g.intermediate, 2)?)?;
        r.y = t.alloc(mul3(pairs, g.hidden, 4)?)?;
        p.routed = r;
    }
    p.amax = if g.heads {
        t.alloc(mul3(MOST_VERIFY, argmax_slices(g.vocab), 8)?)?
    } else {
        0
    };
    p.picks = if g.heads {
        t.alloc(mul(MOST_VERIFY, DRAW_ROW_SCRATCH)?)?
    } else {
        0
    };
    p.total = t.total;
    Ok(p)
}

/// The host part of `ensureScratch`: `Ok(None)` when the committed capacity
/// already serves `rows`, else the new capacity to allocate (and carve).
/// Device allocation, stream synchronization and graph invalidation remain
/// the engine's.
///
/// Upstream: `cuda_scratch.zig:127  pub fn ensureScratch` (the capacity
/// decision before `DeviceBuffer.alloc`).
///
/// # Errors
/// [`ScratchError::InvalidScratchRows`] outside `1 ..= ROUND_MAX_ROWS`,
/// [`ScratchError::ScratchCapacityExceeded`] for a grown loop-scratch
/// allocation.
pub fn ensure_capacity(
    scratch_capacity: usize,
    scratch_rows: usize,
    verify_rows: usize,
    rows: usize,
    has_loop: bool,
) -> Result<Option<usize>, ScratchError> {
    if rows == 0 || rows > ROUND_MAX_ROWS {
        return Err(ScratchError::InvalidScratchRows);
    }
    if rows <= scratch_capacity {
        return Ok(None);
    }
    if has_loop && scratch_capacity != 0 {
        return Err(ScratchError::ScratchCapacityExceeded);
    }
    let capacity = growth_capacity(
        scratch_capacity,
        rows,
        main_growth_ceiling(scratch_rows, verify_rows),
    );
    Ok(Some(capacity))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_mtp_memory::MOST_VERIFY;
    use crate::cuda_solo;

    /// Mirrors `cuda_scratch.zig:98  test "scratch startup capacity refuses
    /// rows beyond its reserved ceiling"` (all assertions including the
    /// `TF_QWEN35_CHUNK_SOLO` row loops).
    #[test]
    fn scratch_startup_capacity_refuses_rows_beyond_its_reserved_ceiling() {
        assert_eq!(require_capacity(128, 128), Ok(()));
        assert_eq!(
            require_capacity(128, 129),
            Err(ScratchError::ScratchCapacityExceeded)
        );
        assert_eq!(
            require_capacity(128, 0),
            Err(ScratchError::InvalidScratchRows)
        );
        assert_eq!(
            require_capacity(ROUND_MAX_ROWS + 1, ROUND_MAX_ROWS + 1),
            Err(ScratchError::InvalidScratchRows)
        );
        assert_eq!(main_growth_ceiling(64, 128), 128);
        assert_eq!(main_growth_ceiling(256, 128), 256);
        assert_eq!(growth_capacity(0, 40, 512), 40);
        assert_eq!(growth_capacity(32, 40, 512), 512);
        assert_eq!(growth_capacity(32, 40, 64), 64);
        // TF_QWEN35_CHUNK_SOLO unset, --context 8192 and more: startup reserves
        // main's 4096 rows, 8192 only when set
        for context in [8192usize, 262144] {
            for raw in [None, Some("8192")] {
                let rows =
                    cuda_solo::scratch_rows(cuda_solo::rows_of(raw, false).unwrap(), context);
                let want = if raw.is_none() { 4096 } else { 8192 };
                assert_eq!(
                    growth_capacity(
                        0,
                        rows.max(MOST_VERIFY),
                        main_growth_ceiling(rows, MOST_VERIFY)
                    ),
                    want
                );
                // the INT8 workspace's growth
                assert_eq!(growth_capacity(MOST_VERIFY, rows, rows), want);
            }
        }
    }

    /// Port-added: the host alignment and argmax slice helpers.
    #[test]
    fn scratch_alignment_and_argmax_slices() {
        assert_eq!(align256(0), 0);
        assert_eq!(align256(1), 256);
        assert_eq!(align256(256), 256);
        assert_eq!(align256(257), 512);
        assert_eq!(argmax_slices(0), 0);
        assert_eq!(argmax_slices(1), 1);
        assert_eq!(argmax_slices(4096), 1);
        assert_eq!(argmax_slices(4097), 2);
        assert_eq!(argmax_slices(248320), 248320usize.div_ceil(4096));
    }

    fn geom(moe: bool) -> Geometry {
        let mut g = Geometry {
            hidden: 256,
            intermediate: 256,
            layers: 2,
            vocab: 256,
            k_heads: 1,
            v_heads: 1,
            q_heads: 2,
            kv_heads: 1,
            eps: 1e-6,
            tied: true,
            context: 64,
            ..Geometry::default()
        };
        g.linear[0] = true;
        if moe {
            g.experts = 2;
            g.top_k = 1;
        }
        g
    }

    /// Port-added: the host carve mirrors upstream's allocation order and
    /// 256-byte alignment, with the shared mixer/MLP rewind overlap, the
    /// routed block when MoE, and the head-only tail buffers.
    #[test]
    fn scratch_plan_carves_aligned_fields_with_the_mixer_rewind_and_routed_block() {
        let g = geom(false);
        let p = scratch_plan(&g, 4).unwrap();
        assert_eq!(scratch_plan(&g, 0), Err(ScratchError::InvalidScratchRows));
        assert_eq!(
            scratch_plan(&g, ROUND_MAX_ROWS + 1),
            Err(ScratchError::InvalidScratchRows)
        );
        assert_eq!(p.h, 0);
        assert_eq!(p.x, aligned(4 * 256 * 2));
        assert_eq!(p.r, 2 * aligned(4 * 256 * 2));
        assert_eq!(p.xs, 3 * aligned(4 * 256 * 2));
        assert_eq!(p.y, p.gate);
        // the mixer's shared start carries y, mix (reused by gate/up), then z, v...
        let wide = g.value_width().max(g.attn_width()).max(g.hidden);
        assert_eq!(p.mix, p.y + aligned(4 * wide * 2));
        assert_eq!(p.z, p.mix + aligned(4 * wide * 2));
        assert_eq!(p.v, p.z + aligned(4 * wide * 2));
        assert_eq!(p.up, p.gate + aligned(4 * g.intermediate * 2));
        assert_eq!(p.act, p.up + aligned(4 * g.intermediate * 2));
        // every field offset is 256-aligned and inside total
        for off in [
            p.h, p.x, p.r, p.xs, p.y, p.mix, p.z, p.v, p.q, p.k, p.qkv, p.a, p.b, p.beta, p.g,
            p.qraw, p.qn, p.kraw, p.vraw, p.kn, p.gate, p.up, p.act, p.pm, p.pl, p.po, p.logits,
            p.amax, p.picks,
        ] {
            assert_eq!(off % 256, 0);
            assert!(off < p.total);
        }
        assert_eq!(p.logits % 256, 0);
        // head tail: verify rows of logits, amax slices and draw slices
        assert_eq!(
            p.amax + aligned(MOST_VERIFY * argmax_slices(256) * 8),
            p.picks
        );
        assert_eq!(p.picks + aligned(MOST_VERIFY * DRAW_ROW_SCRATCH), p.total);
        // no routed block or mHC without MoE/loop
        assert_eq!(p.routed, RoutedScratchPlan::default());
        assert_eq!(p.mhc_streams, 0);
        // a stage without the head keeps no logits/amax/picks
        let mut nohead = g;
        nohead.heads = false;
        let q = scratch_plan(&nohead, 4).unwrap();
        assert_eq!(q.logits, 0);
        assert_eq!(q.amax, 0);
        assert_eq!(q.picks, 0);
        assert_eq!(
            q.total,
            p.pm + aligned(MOST_VERIFY * 2 * 64 * 4) * 2
                + aligned(MOST_VERIFY * 2 * 64 * HEAD_DIM * 4)
        );
        // the routed scratch is after the logits and before the head tail
        let m = geom(true);
        let rp = scratch_plan(&m, 4).unwrap();
        assert_eq!(rp.routed.logits, rp.logits + aligned(MOST_VERIFY * 256 * 2));
        assert_eq!(
            rp.routed.items,
            rp.routed.members + aligned(4 * m.slots() * 4)
        );
        let pairs = 4 * m.slots();
        assert_eq!(rp.routed.items, scratch_plan(&m, 4).unwrap().routed.items);
        assert_eq!(
            rp.routed.counts,
            rp.routed.items
                + aligned(3 * tensorfold_cuda::grouped::max_items(pairs, m.experts + 1, 16) * 4)
        );
        let mut looped = m;
        looped.loop_ = Some(crate::loop_config::Config {
            start: 0,
            end: 1,
            count: 1,
            mhc: Some(crate::loop_config::Mhc {
                start: 0,
                end: 1,
                streams: 2,
                iterations: 1,
                fixed_identity: false,
                pre_scale: 1.0,
            }),
        });
        let lp = scratch_plan(&looped, 4).unwrap();
        assert_eq!(
            lp.mhc_streams,
            3 * aligned(4 * 256 * 2) + aligned(4 * (512 / 64) * 4)
        );
        assert_eq!(lp.mhc_post, lp.mhc_streams + aligned(4 * 2 * 256 * 2));
        assert_eq!(lp.mhc_mix, lp.mhc_post + aligned(4 * 2 * 4));
    }

    /// Port-added: `ensureScratch`'s capacity decision grows through
    /// `growth_capacity`/`main_growth_ceiling`, refuses a grown loop scratch
    /// and passes rows already covered.
    #[test]
    fn ensure_capacity_decides_growth_and_refuses_loop_growth() {
        assert_eq!(ensure_capacity(128, 64, 16, 64, false), Ok(None));
        assert_eq!(ensure_capacity(128, 64, 16, 128, false), Ok(None));
        assert_eq!(
            ensure_capacity(128, 64, 16, 129, false),
            Ok(Some(main_growth_ceiling(64, 16).max(129)))
        );
        assert_eq!(ensure_capacity(0, 64, 16, 40, false), Ok(Some(40)));
        assert_eq!(ensure_capacity(0, 0, 16, 40, true), Ok(Some(40)));
        assert_eq!(
            ensure_capacity(32, 64, 16, 40, true),
            Err(ScratchError::ScratchCapacityExceeded)
        );
        assert_eq!(
            ensure_capacity(32, 64, 16, 0, false),
            Err(ScratchError::InvalidScratchRows)
        );
        // growth is charged on the measured carve for the new capacity
        let g = geom(false);
        assert!(scratch_plan(&g, 64).unwrap().total > scratch_plan(&g, 32).unwrap().total);
    }
}

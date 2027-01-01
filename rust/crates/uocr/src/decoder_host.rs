//! Host planning of `zig/src/families/uocr/decoder.zig` and
//! `decoder_pass.zig`: cache sizes, decoder size admission, the forward
//! scratch layout, the joint projection width, gate/up row counts and the
//! check-trace layout.
//!
//! Upstream has no inline walks in these device modules; the port adds walks
//! pinning their size formulas. Metal buffers, kernels, forward passes and
//! uploads stay device gaps.

use crate::config as cfg;

const H: usize = cfg::HIDDEN;
const D: usize = cfg::ROUTER_DIM;

/// The width of a layer's joint projection: q, k and v (1280 each), then
/// the router's q and k (128 each) (`decoder_pass.zig:16 proj_width`).
pub const PROJ_WIDTH: usize = 3 * H + 2 * cfg::ROUTER_DIM;

/// The number of check-trace parts (`decoder_pass.zig:26`).
pub const TRACE_PARTS: usize = 3;

/// Decoder admission refusal (`decoder.zig:97  error.UocrDecoderSize`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoderSizeError {
    UocrDecoderSize,
}

impl std::fmt::Display for DecoderSizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UocrDecoderSize")
    }
}

impl std::error::Error for DecoderSizeError {}

/// The `cap`/`rows` admission check of `Decoder.init` (`decoder.zig:97`).
///
/// # Errors
/// [`DecoderSizeError::UocrDecoderSize`] for an empty or past-context cap,
/// or zero prefill rows.
pub fn admit_decoder_size(cap: usize, rows: usize) -> Result<(), DecoderSizeError> {
    if cap == 0 || cap > cfg::MAX_CONTEXT || rows == 0 {
        return Err(DecoderSizeError::UocrDecoderSize);
    }
    Ok(())
}

/// One layer's cache sizes in bytes (`decoder.zig:101`-`:108`):
/// bf16 keys `[cap, 1280]`, values `[cap, 1280]`, router keys `[cap, 128]`
/// and f32 block summaries `[ceil(cap / 32), 128]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheBytes {
    pub k: usize,
    pub v: usize,
    pub rk: usize,
    pub kb: usize,
}

impl CacheBytes {
    /// The four buffers for a decoder holding `cap` positions.
    #[must_use]
    pub fn of(cap: usize) -> CacheBytes {
        let blocks = cap.div_ceil(cfg::BLOCK);
        CacheBytes {
            k: cap * H * 2,
            v: cap * H * 2,
            rk: cap * D * 2,
            kb: blocks * D * 4,
        }
    }

    /// All four buffers of all layers.
    #[must_use]
    pub fn layers_total(&self) -> usize {
        cfg::LAYERS * (self.k + self.v + self.rk + self.kb)
    }
}

/// Rows of a layer's gate | up: the dense layer's 2 x 6,848, a routed
/// layer's shared expert's 2 x 1,792 (`decoder.zig:240 ffnRows`).
#[must_use]
pub fn ffn_rows(layer: usize) -> usize {
    2 * if layer == 0 {
        cfg::DENSE_FFN
    } else {
        cfg::SHARED_FFN
    }
}

/// One part of a forward pass's scratch (`decoder.zig:21 Scratch.Part`) in
/// upstream's `Part` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Part {
    X = 0,
    Y,
    Proj,
    Q,
    Att,
    O,
    Ffn,
    Act,
    Mlp,
    Shared,
    Ids,
    Wts,
    Xe,
    Ge,
    Ue,
    Ae,
    De,
    Gidx,
    Slot,
    Ident,
    Rq,
    Sel,
    Bias,
    Cos,
    Sin,
    Qmask,
    Logits,
}

/// Every decoder scratch part in upstream's enum order (`decoder.zig:21`).
pub const PARTS: [Part; 27] = [
    Part::X,
    Part::Y,
    Part::Proj,
    Part::Q,
    Part::Att,
    Part::O,
    Part::Ffn,
    Part::Act,
    Part::Mlp,
    Part::Shared,
    Part::Ids,
    Part::Wts,
    Part::Xe,
    Part::Ge,
    Part::Ue,
    Part::Ae,
    Part::De,
    Part::Gidx,
    Part::Slot,
    Part::Ident,
    Part::Rq,
    Part::Sel,
    Part::Bias,
    Part::Cos,
    Part::Sin,
    Part::Qmask,
    Part::Logits,
];

impl Part {
    /// The part's byte count for `r` rows (`decoder.zig:25 Scratch.bytes`).
    /// Checked: `None` on overflow instead of upstream's trapping multiply.
    #[must_use]
    pub fn bytes(self, r: usize) -> Option<usize> {
        match self {
            Part::X | Part::Y | Part::Q | Part::Att | Part::O | Part::Mlp | Part::Shared => {
                Some(r.checked_mul(H)?.checked_mul(2)?)
            }
            Part::Proj => Some(r.checked_mul(PROJ_WIDTH)?.checked_mul(2)?),
            Part::Ffn => Some(
                r.checked_mul(2)?
                    .checked_mul(cfg::DENSE_FFN)?
                    .checked_mul(2)?,
            ),
            Part::Act => Some(r.checked_mul(cfg::DENSE_FFN)?.checked_mul(2)?),
            Part::Ids | Part::Gidx | Part::Slot | Part::Ident | Part::Wts => {
                Some(r.checked_mul(cfg::TOP_K)?.checked_mul(4)?)
            }
            Part::Xe | Part::De => Some(r.checked_mul(cfg::TOP_K)?.checked_mul(H)?.checked_mul(2)?),
            Part::Ge | Part::Ue | Part::Ae => Some(
                r.checked_mul(cfg::TOP_K)?
                    .checked_mul(2)?
                    .checked_mul(cfg::EXPERT_FFN)?
                    .checked_mul(2)?,
            ),
            Part::Rq => Some(r.checked_mul(D)?.checked_mul(2)?),
            Part::Sel | Part::Bias => Some(r.checked_mul(cfg::READ_BLOCKS)?.checked_mul(4)?),
            Part::Cos | Part::Sin => Some(r.checked_mul(cfg::ROPE_PAIRS)?.checked_mul(2)?),
            Part::Qmask => Some(r.checked_mul(4)?),
            Part::Logits => Some(cfg::VOCAB.checked_mul(2)?),
        }
    }

    /// The part's name as upstream spells it (`decoder.zig:21`).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Part::X => "x",
            Part::Y => "y",
            Part::Proj => "proj",
            Part::Q => "q",
            Part::Att => "att",
            Part::O => "o",
            Part::Ffn => "ffn",
            Part::Act => "act",
            Part::Mlp => "mlp",
            Part::Shared => "shared",
            Part::Ids => "ids",
            Part::Wts => "wts",
            Part::Xe => "xe",
            Part::Ge => "ge",
            Part::Ue => "ue",
            Part::Ae => "ae",
            Part::De => "de",
            Part::Gidx => "gidx",
            Part::Slot => "slot",
            Part::Ident => "ident",
            Part::Rq => "rq",
            Part::Sel => "sel",
            Part::Bias => "bias",
            Part::Cos => "cos",
            Part::Sin => "sin",
            Part::Qmask => "qmask",
            Part::Logits => "logits",
        }
    }
}

/// The forward scratch buffer plan: each part 256-aligned in enum order
/// (`decoder.zig:44 Scratch.make`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchPlan {
    pub offsets: [usize; 27],
    pub total: usize,
}

impl ScratchPlan {
    /// The offsets and total bytes for `rows` forward rows, or `None` on
    /// overflow. Upstream passes `max(rows, 1)` into `Scratch.make`; the
    /// caller keeps that rule (`decoder.zig:125`).
    #[must_use]
    pub fn of(rows: usize) -> Option<ScratchPlan> {
        let mut offsets = [0usize; 27];
        let mut total = 0usize;
        for (i, part) in PARTS.into_iter().enumerate() {
            offsets[i] = total;
            let aligned = (part.bytes(rows)?.checked_add(255)?) & !255usize;
            total = total.checked_add(aligned)?;
        }
        Some(ScratchPlan { offsets, total })
    }

    /// The byte offset of `part` (`Scratch.at`).
    #[must_use]
    pub fn offset(&self, part: Part) -> usize {
        self.offsets[part as usize]
    }

    /// The buffer's total bytes.
    #[must_use]
    pub fn total(&self) -> usize {
        self.total
    }
}

/// The check-trace buffer plan (`decoder_pass.zig:26 Trace`):
/// `[attention, MLP, layer output][layer][row][1280]` bf16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TracePlan {
    pub n: usize,
}

impl TracePlan {
    /// A trace for `n` prompt rows.
    #[must_use]
    pub fn of(n: usize) -> TracePlan {
        TracePlan { n }
    }

    /// Buffer bytes (`decoder_pass.zig:32 Trace.init`).
    #[must_use]
    pub fn bytes(&self) -> Option<usize> {
        TRACE_PARTS
            .checked_mul(cfg::LAYERS)?
            .checked_mul(self.n)?
            .checked_mul(H)?
            .checked_mul(2)
    }

    /// The byte offset of `(part, layer, row)` (`decoder_pass.zig:40 Trace.at`).
    /// `None` when any index is past its bound.
    #[must_use]
    pub fn offset(&self, part: usize, layer: usize, row: usize) -> Option<usize> {
        if part >= TRACE_PARTS || layer >= cfg::LAYERS || row >= self.n {
            return None;
        }
        let index = (part * cfg::LAYERS + layer) * self.n + row;
        index.checked_mul(H)?.checked_mul(2)
    }

    /// The source offset `copyOut` reads for layer `layer`'s output rows
    /// (`decoder_pass.zig:46`: part 2 for layers, parts 0/1 for attention
    /// and MLP). Returns `(part, offset)` where `part` is the trace part.
    #[must_use]
    pub fn copy_source(&self, kind: TraceKind, layer: usize) -> Option<usize> {
        let part = match kind {
            TraceKind::Attention => 0,
            TraceKind::Mlp => 1,
            TraceKind::Layer => 2,
        };
        self.offset(part, layer, 0)
    }
}

/// Which trace rows `Trace.copyOut` keeps (`decoder_pass.zig:45`-`:47`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceKind {
    Attention,
    Mlp,
    Layer,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_size_admission_and_cache_bytes_pin_the_release_grid() {
        assert_eq!(
            admit_decoder_size(0, 1),
            Err(DecoderSizeError::UocrDecoderSize)
        );
        assert_eq!(
            admit_decoder_size(1, 0),
            Err(DecoderSizeError::UocrDecoderSize)
        );
        assert_eq!(
            admit_decoder_size(cfg::MAX_CONTEXT + 1, 1),
            Err(DecoderSizeError::UocrDecoderSize)
        );
        assert_eq!(admit_decoder_size(1, 1), Ok(()));
        assert_eq!(admit_decoder_size(cfg::MAX_CONTEXT, 2048), Ok(()));
        let cache = CacheBytes::of(4096);
        assert_eq!(cache.k, 4096 * 1280 * 2);
        assert_eq!(cache.v, 4096 * 1280 * 2);
        assert_eq!(cache.rk, 4096 * 128 * 2);
        assert_eq!(cache.kb, 128 * 128 * 4);
        assert_eq!(
            cache.layers_total(),
            12 * (cache.k + cache.v + cache.rk + cache.kb)
        );
        assert_eq!(CacheBytes::of(33).kb, 2 * 128 * 4);
    }

    #[test]
    fn ffn_rows_and_proj_width_match_the_dense_routed_layers() {
        assert_eq!(ffn_rows(0), 2 * 6848);
        assert_eq!(ffn_rows(1), 2 * 1792);
        assert_eq!(ffn_rows(11), 2 * 1792);
        assert_eq!(PROJ_WIDTH, 3 * 1280 + 2 * 128);
        assert_eq!(PROJ_WIDTH, 4096);
        assert_eq!(Part::Proj.name(), "proj");
        assert_eq!(Part::Logits.name(), "logits");
        assert_eq!(PARTS.len(), 27);
    }

    #[test]
    fn decoder_scratch_plan_matches_the_256_aligned_part_layout() {
        let one = ScratchPlan::of(1).unwrap();
        assert_eq!(one.offsets[0], 0);
        assert_eq!(one.offsets[2], 5120);
        assert_eq!(one.offsets[7], 48384);
        assert_eq!(one.offsets[26], 165376);
        assert_eq!(one.total(), 423_936);
        let r32 = ScratchPlan::of(32).unwrap();
        assert_eq!(r32.offsets[1], 81920);
        assert_eq!(r32.offsets[13], 2643456);
        assert_eq!(r32.total(), 5_479_936);
        let r2048 = ScratchPlan::of(2048).unwrap();
        assert_eq!(r2048.offsets[20], 332906496);
        assert_eq!(r2048.total(), 334_418_432);
        for (i, part) in PARTS.into_iter().enumerate() {
            assert_eq!(r32.offsets[i], r32.offset(part));
            assert_eq!(r32.offsets[i] % 256, 0);
        }
        let mirror = ScratchPlan {
            offsets: one.offsets,
            total: one.total,
        };
        assert_eq!(mirror.offset(Part::Ffn), one.offsets[6]);
        assert_eq!(Part::X.bytes(1), Some(2560));
        assert_eq!(Part::Logits.bytes(usize::MAX), Some(258_560));
        assert_eq!(Part::X.bytes(usize::MAX), None);
        assert_eq!(Part::Ffn.bytes(usize::MAX), None);
        assert_eq!(ScratchPlan::of(usize::MAX), None);
    }

    #[test]
    fn trace_plan_pins_bytes_and_copy_source_offsets() {
        let trace = TracePlan::of(4);
        assert_eq!(trace.bytes(), Some(3 * 12 * 4 * 1280 * 2));
        assert_eq!(trace.offset(0, 0, 0), Some(0));
        assert_eq!(trace.offset(2, 0, 0), Some(2 * 12 * 4 * 1280 * 2));
        assert_eq!(
            trace.offset(2, 11, 3),
            Some((2 * 12 + 11) * 4 * 1280 * 2 + 3 * 1280 * 2)
        );
        assert_eq!(trace.offset(3, 0, 0), None);
        assert_eq!(trace.offset(0, 12, 0), None);
        assert_eq!(trace.offset(0, 0, 4), None);
        assert_eq!(
            trace.copy_source(TraceKind::Attention, 5),
            Some((5 * 4) * 1280 * 2)
        );
        assert_eq!(
            trace.copy_source(TraceKind::Mlp, 5),
            Some((12 + 5) * 4 * 1280 * 2)
        );
        assert_eq!(
            trace.copy_source(TraceKind::Layer, 5),
            Some((24 + 5) * 4 * 1280 * 2)
        );
        assert_eq!(trace.copy_source(TraceKind::Layer, 12), None);
        assert_eq!(TracePlan::of(usize::MAX).bytes(), None);
    }
}

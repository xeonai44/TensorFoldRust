//! The joint schema head's device memory: each readout stream's state and the
//! scratch one finish shares, by layout.
//!
//! Port of `zig/src/core/joint_schema/plan.zig` (146 lines).

use crate::joint_schema::config::Config;

/// Query rows an attention block scores at once: the FP32 score block is
/// heads x 64 x keys.
pub const BLOCK: usize = 64;
const ALIGNMENT: usize = 256;

/// The largest readout the engine admits: prompt rows, questions, options, and
/// a piece's rows.
///
/// Upstream: `plan.zig:10  pub const Bounds`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    pub rows: usize,
    pub questions: usize,
    pub options: usize,
    pub piece: usize,
}

/// Byte offsets into one buffer, each region 256-aligned.
///
/// Upstream: `plan.zig:13  const Bump`.
#[derive(Default)]
struct Bump {
    at: usize,
}

impl Bump {
    fn take(&mut self, len: usize) -> usize {
        let here = self.at;
        self.at += len.next_multiple_of(ALIGNMENT);
        here
    }
}

/// A stream's state: the memory rows M, the FP32 span sums (questions then
/// options), the last row g, and its ints.
///
/// Upstream: `plan.zig:24  pub const Lane`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lane {
    pub memory: usize,
    pub sums: usize,
    pub g: usize,
    /// [start, end) pairs, questions then options.
    pub spans: usize,
    /// The prompt, for the options' lexical rows.
    pub ids: usize,
    /// Each option's question.
    pub owner: usize,
    /// Each question's first option, then the option count.
    pub first: usize,
    pub total: usize,
}

impl Lane {
    /// One stream's byte layout.
    ///
    /// Upstream: `plan.zig:34  pub fn of`.
    pub fn of(c: Config, b: Bounds) -> Lane {
        let mut p = Bump::default();
        let spans = b.questions + b.options;
        Lane {
            memory: p.take(b.rows * c.width as usize * 2),
            sums: p.take(spans * c.hidden_size as usize * 4),
            g: p.take(c.hidden_size as usize * 2),
            spans: p.take(spans * 8),
            ids: p.take(b.rows * 4),
            owner: p.take(b.options * 4),
            first: p.take((b.questions + 1) * 4),
            total: p.at,
        }
    }
}

/// The scratch every consume and finish shares (one runs at a time on the
/// engine's stream).
///
/// Upstream: `plan.zig:51  pub const Scratch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    /// A piece's normed rows (consume only; finish reuses the bytes).
    pub piece: usize,
    pub qv: usize,
    pub cv: usize,
    pub ev: usize,
    /// FP32 sums of the options' lm_head rows.
    pub lex: usize,
    pub routed: usize,
    pub tmp: usize,
    pub normed: usize,
    pub att: usize,
    pub ffh: usize,
    pub mn: usize,
    pub qp: usize,
    pub kp: usize,
    pub vp: usize,
    pub vf: usize,
    pub scores: usize,
    pub ctx32: usize,
    pub ctx: usize,
    pub fields: usize,
    pub summary: usize,
    /// Step 5's FP32 option weights, a slot an option.
    pub weights: usize,
    pub gp: usize,
    pub opts: usize,
    pub feat: usize,
    pub hid: usize,
    pub res: usize,
    /// FP32 prior then cosine.
    pub pc: usize,
    pub logits: usize,
    pub total: usize,
}

impl Scratch {
    /// The shared scratch's byte layout.
    ///
    /// Upstream: `plan.zig:82  pub fn of`.
    #[allow(clippy::too_many_lines)]
    pub fn of(c: Config, b: Bounds) -> Scratch {
        let h = c.hidden_size as usize;
        let w = c.width as usize;
        let t = b.options;
        let q = b.questions;
        let r = t.max(q); // the most query rows an attention or feed-forward takes
        let k = b.rows.max(q); // the most keys: the memory's rows, or the fields' in self-attention
        let mut p = Bump::default();
        let piece = p.take(0);
        let qv = p.take(q * h * 2);
        let cv = p.take(t * h * 2);
        let ev = p.take(t * h * 2);
        let lex = p.take(t * h * 4);
        let routed = p.take(t * w * 2);
        let tmp = p.take(r * w * 2);
        let normed = p.take(r * w * 2);
        let att = p.take(r * w * 2);
        let ffh = p.take(r * c.feedforward as usize * 2);
        let mn = p.take(b.rows * w * 2);
        let qp = p.take(r * w * 2);
        let kp = p.take(k * w * 2);
        let vp = p.take(k * w * 2);
        let vf = p.take(k * w * 4);
        let scores = p.take(c.heads as usize * BLOCK * k * 4);
        let ctx32 = p.take(BLOCK * w * 4);
        let ctx = p.take(r * w * 2);
        let fields = p.take(q * w * 2);
        let summary = p.take(q * w * 2);
        let weights = p.take(t * 4);
        let gp = p.take(w * 2);
        let opts = p.take(t * w * 2);
        let feat = p.take(t * 4 * w * 2);
        let hid = p.take(t * w * 2);
        let res = p.take(t * 2);
        let pc = p.take(t * 8);
        let logits = p.take(t * 2);
        let total = p.at.max(b.piece * h * 2);
        Scratch {
            piece,
            qv,
            cv,
            ev,
            lex,
            routed,
            tmp,
            normed,
            att,
            ffh,
            mn,
            qp,
            kp,
            vp,
            vf,
            scores,
            ctx32,
            ctx,
            fields,
            summary,
            weights,
            gp,
            opts,
            feat,
            hid,
            res,
            pc,
            logits,
            total,
        }
    }
}

/// Device bytes beside the weights: `streams` states and one scratch.
///
/// Upstream: `plan.zig:125  pub fn bytes`.
pub fn bytes(c: Config, b: Bounds, streams: usize) -> usize {
    streams * Lane::of(c, b).total + Scratch::of(c, b).total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `plan.zig:129`: Clef-Flash's state is 49 MiB a stream at 16,384
    /// rows, the scratch under 400 MiB.
    #[test]
    fn clef_flashs_state_is_49_mib_a_stream_and_the_scratch_under_400() {
        let b = Bounds { rows: 16384, questions: 64, options: 1024, piece: 1024 };
        let lane = Lane::of(Config::CLEF_FLASH, b);
        assert!(lane.total >= 49 << 20 && lane.total < 50 << 20);
        let s = Scratch::of(Config::CLEF_FLASH, b);
        assert!(s.total > 256 << 20 && s.total < 400 << 20);
        assert_eq!(lane.total * 3 + s.total, bytes(Config::CLEF_FLASH, b, 3));
    }

    /// Mirrors `plan.zig:138`: a window shorter than the questions still holds
    /// the fields' self-attention keys.
    #[test]
    fn a_short_window_still_holds_the_fields_self_attention_keys() {
        let b = Bounds { rows: 32, questions: 64, options: 1024, piece: 32 };
        let s = Scratch::of(Config::CLEF_FLASH, b);
        let w = Config::CLEF_FLASH.width as usize;
        assert!(s.vp - s.kp >= b.questions * w * 2);
        assert!(s.vf - s.vp >= b.questions * w * 2);
        assert!(s.scores - s.vf >= b.questions * w * 4);
        assert!(
            s.ctx32 - s.scores
                >= Config::CLEF_FLASH.heads as usize * BLOCK * b.questions * 4
        );
    }
}

//! Host run-planning of `block_prefill_emit.zig` and the prefill segment's
//! receive-buffer metadata.
//!
//! Host subset of `zig/src/families/deepseek_v41/block_prefill_emit.zig`
//! (234 lines): [`plan_runs`] (`:48`-`:69`, the multi-segment programs'
//! largest span layouts for `planRuns`) and [`emit_replay_gate`] (`:73`-`:75`,
//! `emitReplay`'s non-empty layer gate). [`plan_runs`] uses the host
//! `emitMulti` gates already ported in [`crate::block_prefill::plan_spans`]
//! (`block_prefill_emit.zig:24`-`:45`) and emits span plans instead of calls.
//! [`recv_meta`] is `block_prefill.zig:288`-`:291` `Seg.recv`'s role, dtype
//! and shape.
//!
//! Device/emitter gaps: `emitMulti`/`emitPrefill`/`emitReplay`/`emitTbo`
//! call emission, `Seg::run`/`matmul`/`fused`/`sendPiece`/`stashArgs`,
//! `block_prefill_{mhc,attn,select,moe}` and `ownArg`/`ownCalls`/
//! `ownCallsKeep` call-list rewriting stay gaps. `own_calls` rewrites
//! borrowed role names through `block_prefill::own_role`; Rust
//! `block_calls::Call` borrows its role strings, so a faithful owning
//! rewrite needs a call arena not introduced here.
//!
//! Labelled adaptations: upstream `planRuns` filters each candidate through
//! `emitMulti` and skips `error.Unsupported` (propagating other emitter
//! errors); the host port applies the ported `plan_spans` gate per candidate
//! and returns the normalized spans (`row0`/`cnt0` assigned), with no
//! emitter errors. Upstream passes `enc`/`dec` layer slices only to
//! `emitMulti`'s call emission; the host planner takes `dec: bool` for
//! `dec.is_some()`.

use crate::block::Options;
use crate::block_calls::Dt;
use crate::block_prefill::{self, Error, Part, Span};
use crate::ced;

/// One candidate run of [`plan_runs`]: the normalized spans whose calls the
/// forwarded run would emit, and their [`Part`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunPlan {
    pub part: Part,
    pub spans: Vec<Span>,
}

/// The multi-segment runs' programs at their largest, for the buffer plan
/// (`block_prefill_emit.zig:48  planRuns`). A candidate the host `emitMulti`
/// gate refuses adds nothing; the decoder tails only when the caller has
/// decoder layers (`dec`).
///
/// Mirrors the three candidate layouts in upstream order:
/// 1. `rows > 2 * 17`: spans `[rows - 17, 17]`.
/// 2. `rows > 16 * 17`: 15 spans of 17 rows and the last `rows - 15 * 17`.
/// 3. `dec`: `k = min(16, rows / ced.keep)` (`k >= 2`) decoder spans of
///    `ced.keep` rows.
#[must_use]
pub fn plan_runs(o: &Options, rows: i64, dec: bool, part: Part) -> Vec<RunPlan> {
    let mut out = Vec::new();
    let blank = |slot: u32, n: i64| Span {
        slot,
        start: 0,
        n,
        row0: 0,
        cnt0: 0,
    };
    if rows > 2 * 17 {
        let sp = [blank(0, rows - 17), blank(1, 17)];
        if let Ok((spans, _)) = block_prefill::plan_spans(o, &sp, part) {
            out.push(RunPlan { part, spans });
        }
    }
    // the counts' widest layout: 15 segments of 17 rows (each padded 3 to
    // the next multiple of 4) and the rest
    if rows > 16 * 17 {
        let mut sp = Vec::with_capacity(16);
        for i in 0..15u32 {
            sp.push(blank(i, 17));
        }
        sp.push(blank(15, rows - 15 * 17));
        if let Ok((spans, _)) = block_prefill::plan_spans(o, &sp, part) {
            out.push(RunPlan { part, spans });
        }
    }
    if dec {
        let keep = i64::from(ced::KEEP);
        let k = rows.div_euclid(keep).min(16);
        if k >= 2 {
            let sp: Vec<Span> = (0..k as u32).map(|i| blank(i, keep)).collect();
            if let Ok((spans, _)) = block_prefill::plan_spans(o, &sp, Part::Decoder) {
                out.push(RunPlan {
                    part: Part::Decoder,
                    spans,
                });
            }
        }
    }
    out
}

/// `emitReplay`'s layer gate (`block_prefill_emit.zig:73`-`:75`): no layers
/// is `Unsupported` before any call is emitted.
///
/// # Errors
/// [`Error::Unsupported`] when `layers` is empty.
pub fn emit_replay_gate(layers: &[u32]) -> Result<(), Error> {
    if layers.is_empty() {
        return Err(Error::Unsupported);
    }
    Ok(())
}

/// A receive buffer's role, dtype and shape (`block_prefill.zig:288
/// Seg.recv`): `"{L|w}.recv.{which}"`, bf16, `[world, n, hidden]`; a short
/// segment (<= 16 rows) lands in the window's `w.recv.*`, otherwise the
/// layer's `L.recv.*`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecvMeta {
    pub role: String,
    pub dt: Dt,
    pub shape: Vec<i64>,
}

/// Host metadata of `Seg.recv` (`block_prefill.zig:288`).
#[must_use]
pub fn recv_meta(which: &str, short: bool, world: u32, n: i64, hidden: u32) -> RecvMeta {
    RecvMeta {
        role: format!("{}.recv.{which}", if short { "w" } else { "L" }),
        dt: Dt::Bf16,
        shape: vec![i64::from(world), n, i64::from(hidden)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slots(spans: &[Span]) -> Vec<(u32, i64)> {
        spans.iter().map(|s| (s.slot, s.n)).collect()
    }

    /// Port-added: mirrors the `planRuns` layouts of `block_prefill_emit.zig:48`
    /// (`multi_test.zig:220` only consumes the emitted calls; the span
    /// planning is pinned here). The 15 x 17 layout also exercises
    /// `plan_spans`'s count padding (`cnt0` 0, 20, 40, ...; row0 0, 17, 34...).
    #[test]
    fn plan_runs_builds_the_largest_prompt_and_count_layouts() {
        let o = Options::default();
        // <= 34 rows: no multi-segment run
        assert!(plan_runs(&o, 1, false, Part::Whole).is_empty());
        assert!(plan_runs(&o, 34, false, Part::Whole).is_empty());
        // 35 rows: first layout only ([18, 17])
        let r = plan_runs(&o, 35, false, Part::Whole);
        assert_eq!(r.len(), 1);
        assert_eq!(slots(&r[0].spans), vec![(0, 18), (1, 17)]);
        assert_eq!((r[0].spans[0].row0, r[0].spans[0].cnt0), (0, 0));
        assert_eq!((r[0].spans[1].row0, r[0].spans[1].cnt0), (18, 20));
        assert_eq!(r[0].part, Part::Whole);
        // 273 rows: both prompt layouts (273 > 34 and > 272)
        let r = plan_runs(&o, 273, false, Part::Whole);
        assert_eq!(r.len(), 2);
        assert_eq!(slots(&r[0].spans), vec![(0, 256), (1, 17)]);
        assert_eq!(slots(&r[1].spans).len(), 16);
        assert_eq!(r[1].spans[14].n, 17);
        assert_eq!(r[1].spans[15].n, 273 - 15 * 17);
        assert_eq!(r[1].spans[15].slot, 15);
        // last count: each 17-row span pads forward to 4 = 20, so 15 spans
        // advance cnt to 15 * 20 = 300; row0 is the unpadded 15 * 17 = 255
        assert_eq!(r[1].spans[15].row0, 255);
        assert_eq!(r[1].spans[15].cnt0, 300);
        assert_eq!(r[1].spans[1].cnt0, 20);
        // total multiplicities: 16 spans, totals 273 each layout
        assert_eq!(r[1].spans.len(), 16);
        // 272 rows is not > 16*17, so only the first layout
        assert_eq!(plan_runs(&o, 272, false, Part::Whole).len(), 1);
    }

    /// Port-added: decoder tails use `ced.keep` (127) rows a segment, at most
    /// 16 segments, and are gated separately (`part == .decoder` requires
    /// > `split_rows` per span, satisfied by 127).
    #[test]
    fn plan_runs_adds_decoder_tails_when_decoder_layers_exist() {
        let o = Options::default();
        // 253 / 127 = 1 < 2: no tail layout
        let r = plan_runs(&o, 253, true, Part::Whole);
        assert_eq!(r.len(), 1); // only the prompt tail layout (> 34)
        // 254 / 127 = 2: one decoder run of two 127-row spans
        let r = plan_runs(&o, 254, true, Part::Whole);
        assert_eq!(r.len(), 2);
        let d = r.last().unwrap();
        assert_eq!(d.part, Part::Decoder);
        assert_eq!(slots(&d.spans), vec![(0, 127), (1, 127)]);
        assert_eq!((d.spans[0].row0, d.spans[0].cnt0), (0, 0));
        assert_eq!((d.spans[1].row0, d.spans[1].cnt0), (127, 128));
        // no decoder layers: decoder tails omitted
        let r = plan_runs(&o, 254, false, Part::Whole);
        assert_eq!(r.len(), 1);
        // rows 2000 (> 16*17): prompt layouts of 2000 rows fit 2048; decoder
        // k = min(16, 2000/127=15) = 15 spans of 127 = 1905 rows
        let r = plan_runs(&o, 2000, true, Part::Whole);
        assert_eq!(r.len(), 3);
        let d = r.last().unwrap();
        assert_eq!(d.spans.len(), 15);
        assert!(d.spans.iter().all(|s| s.n == 127));
    }

    /// Port-added: each candidate is filtered through the host `emitMulti`
    /// gate (`block_prefill_emit.zig:25`-`:39` / `block_prefill.rs:237`):
    /// image rows and a split pool refuse every layout; a total past
    /// `prefill_rows`/`rowsCap` refuses the prompt layouts while the smaller
    /// decoder tail can still fit.
    #[test]
    fn plan_runs_filters_each_candidate_through_emit_multi_gates() {
        let img = Options {
            image_rows: 1,
            ..Options::default()
        };
        assert!(plan_runs(&img, 300, true, Part::Whole).is_empty());
        let split = Options {
            pool: Some(crate::block::Pool {
                split: true,
                ..crate::block::Pool::default()
            }),
            ..Options::default()
        };
        assert!(plan_runs(&split, 300, true, Part::Whole).is_empty());
        // 2049 rows past prefill_rows 2048: prompt layouts refused, decoder
        // tail (16 * 127 = 2032 rows, k = min(16, 2049 / 127) = 16) still fits
        let r = plan_runs(&Options::default(), 2049, true, Part::Whole);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].part, Part::Decoder);
        assert_eq!(r[0].spans.len(), 16);
        assert!(
            r[0].spans
                .iter()
                .enumerate()
                .all(|(i, s)| { s.slot == i as u32 && s.n == 127 && s.row0 == i as i64 * 127 })
        );
        // 2050 rows: 16 * 127 = 2032 still fits; 17 segments are capped at 16
        let r = plan_runs(&Options::default(), 2050, true, Part::Whole);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].spans.len(), 16);
        // PF_4K raises the cap to 4096 when prefill_rows is raised too
        let four = Options {
            pf4k: true,
            prefill_rows: 4096,
            ..Options::default()
        };
        let r = plan_runs(&four, 3000, false, Part::Whole);
        assert_eq!(r.len(), 2);
    }

    /// Port-added: `emitReplay`'s layer gate and `Seg.recv` metadata.
    #[test]
    fn replay_gate_and_receive_buffer_metadata_match_block_prefill() {
        assert_eq!(emit_replay_gate(&[]), Err(Error::Unsupported));
        assert_eq!(emit_replay_gate(&[0, 40]), Ok(()));
        let long = recv_meta("attn", false, 2, 33, 5120);
        assert_eq!(long.role, "L.recv.attn");
        assert_eq!(long.dt, Dt::Bf16);
        assert_eq!(long.shape, vec![2, 33, 5120]);
        let short = recv_meta("moe", true, 4, 8, 5120);
        assert_eq!(short.role, "w.recv.moe");
        assert_eq!(short.dt, Dt::Bf16);
        assert_eq!(short.shape, vec![4, 8, 5120]);
    }
}

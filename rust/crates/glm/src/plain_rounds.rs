//! GLM-5.3-Flash's plain greedy rounds in generate: the next round
//! committed before this one's pick is read.
//!
//! Port of `zig/src/families/glm/plain_rounds.zig` (84 lines).

use tensorfold_metal::CommandBuffer;

use crate::engine::{Engine, Error, Out, Reason, Result};
use std::result::Result as StdResult;
use crate::forward::{self, Ctx};
use crate::weights::Ref;

/// A committed plain round: its command buffer and when its encoding
/// began.
///
/// Upstream: plain_rounds.zig:11  Pending.
struct Pending {
    cb: CommandBuffer,
    t_enc: u64,
    committed: u64,
}

/// One plain round at `pos`, its token from `from` (none: the ids as set),
/// its pick into `to`; after a round it waits on the fence, not the event.
///
/// Upstream: plain_rounds.zig:14  plainRound — the round's buffer waits on
/// the shared event only when it reads the ids as set (the first round),
/// and on the round fence when it copies its token (the pipelined ones).
fn plain_round(e: &Engine, x: &mut Ctx<'_>, from: Option<Ref<'_>>, to: Ref<'_>, pos: u32) -> Pending {
    let t_enc = crate::engine::mach_now();
    let fence = e.round_fence_ref();
    let command = e.command();
    if from.is_none() && e.ev_now() > 0 {
        command.wait_event(e.event(), e.ev_now());
    }
    let pass = command.compute();
    let enc = pass.encoder();
    if let Some(f) = from {
        fence.wait(&enc);
        enc.set_pipeline(&x.k.copy_u32);
        forward::bind(&enc, 0, &[f, e.sc().ids]);
        let one = 1u32;
        enc.set_value(&one, 2);
        enc.dispatch((1, 1, 1), (1, 1, 1));
    }
    forward::backbone(x, &enc, e.sc().ids, 1, pos);
    forward::head(x, &enc, e.sc().hidden, e.sc().logits, to, 1);
    fence.update(&enc);
    let ev = e.ev_bump();
    let cb = pass.launch_signaled(e.event(), ev);
    let committed = crate::engine::mach_now();
    e.set_committed(committed);
    Pending { cb, t_enc, committed }
}

/// Upstream: plain_rounds.zig:38  waitRound.
fn wait_round(e: &Engine, p: &Pending) -> StdResult<(), Error> {
    p.cb.wait();
    let span = (p.cb.gpu_start(), p.cb.gpu_end());
    e.set_gpu_span(span);
    if let Some(msg) = p.cb.failure() {
        e.event().set(e.ev_now());
        eprintln!("glm: command buffer failed: {msg}");
        return Err(Error::GpuFailed);
    }
    Ok(())
}

/// Plain rounds, each committed before the last one's pick is read; one
/// past the reply's end is waited out, its KDA slots flipped back.
///
/// Upstream: plain_rounds.zig:49  run.
pub fn run(
    e: &Engine,
    x: &mut Ctx<'_>,
    first: u32,
    max_tokens: usize,
    eos: &[u32],
    out: &mut dyn Out,
    res: &mut Result,
) -> StdResult<(), Error> {
    if !e.round_fence_opt() {
        e.make_round_fence()?;
    }
    // SAFETY: the engine synced before the plain rounds began.
    unsafe {
        e.u32s_mut(e.sc().ids, 1)[0] = first;
    }
    let mut emitted: usize = 1;
    let mut round: usize = 0;
    let mut last_end: f64 = 0.0;
    let pick_ring = e.pick_ring();
    let mut cur = plain_round(e, x, None, pick_ring, e.s().pos);
    loop {
        let ahead = emitted + 1 < max_tokens && e.s().pos + 3 <= e.s().cap;
        if ahead {
            // the next round reads this one's states, as the serial loop's next round would
            e.flip_kda();
        }
        let next = if ahead {
            Some(plain_round(
                e,
                x,
                Some(pick_ring.at((round % 2) * 4)),
                pick_ring.at(((round + 1) % 2) * 4),
                e.s().pos + 1,
            ))
        } else {
            None
        };
        wait_round(e, &cur)?;
        res.encode_seconds += (cur.committed - cur.t_enc) as f64 / 24e6;
        let span = e.gpu_span();
        res.gpu_seconds += span.1 - span.0;
        if last_end > 0.0 {
            res.gap_seconds += (span.0 - last_end).max(0.0);
        }
        last_end = span.1;
        // SAFETY: the round above waited.
        let tok = unsafe { e.u32s(pick_ring, 2)[round % 2] };
        res.rounds += 1;
        let mut stop = eos.contains(&tok);
        if out.tokens(&[tok]) {
            stop = true;
        }
        emitted += 1;
        res.generated = emitted as u64;
        e.advance_pos(1);
        let quit: Option<Reason> = if stop {
            Some(Reason::Stop)
        } else if emitted >= max_tokens {
            Some(Reason::Length)
        } else if out.cancelled() {
            Some(Reason::Cancelled)
        } else if e.s().pos + 2 > e.s().cap {
            Some(Reason::Length)
        } else {
            None
        };
        if let Some(q) = quit {
            if let Some(n) = next {
                wait_round(e, &n)?;
                e.flip_kda();
            }
            res.reason = Some(q);
            return Ok(());
        }
        cur = match next {
            Some(n) => n,
            None => return Err(Error::PipelineStalled),
        };
        round += 1;
    }
}

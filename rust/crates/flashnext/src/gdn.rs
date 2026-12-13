//! Flash Next's DeltaNet window step on fz_gdn (kernels/metal/decode/fn_gdn.metal): the recorded q4_gdn's arithmetic
//! with every row's conv, norms and gates at once and the state recurrence free of barriers between rows.
//!
//! Port of `zig/src/families/flashnext/gdn.zig`.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Encoder, Pipeline};

use crate::replay::{Buf, Run, MAXR};

/// Bytes of one window's replay record for one layer: k and v of every row
/// and head (bf16), then four floats each (upstream gdn.zig:11  RECORD).
pub const RECORD: usize = 2 * MAXR * 48 * 128 * 2 + MAXR * 48 * 4 * 4;

/// fz_gdn after the recorded kernels' helpers: every row's state stored, or
/// (`kept`) one state a layer kept in place with the previous window's kept
/// rows replayed into it (upstream gdn.zig:14  compile).
pub fn compile(r: &Run, kept: bool) -> Result<Pipeline, crate::replay::Error> {
    let define = if kept {
        "#define FZ_GDN_REPLAY 1\n"
    } else {
        "#define FZ_GDN_REPLAY 0\n"
    };
    let text = format!("{}{}{}", r.xnew_header, define, crate::sources::GDN);
    let lib = Library::from_source(r.device(), &text, CompileOptions::mlx())?;
    Ok(lib.pipeline(r.device(), "fz_gdn", false)?)
}

/// The step over value heads [h0, h0 + heads) for the rows `ins`' rows
/// buffer holds; inputs and outputs as q4_gdn's (upstream gdn.zig:22
/// step).
pub fn step(
    r: &Run,
    enc: &Encoder<'_>,
    pipe: &Pipeline,
    ins: &[Buf],
    outs: &[Buf],
    h0: u32,
    heads: usize,
) {
    if r.skip & Run::class("gdn") != 0 {
        return;
    }
    enc.set_pipeline(pipe);
    for (j, b) in ins.iter().enumerate() {
        enc.set_buffer(&b.b, b.off, j);
    }
    for (j, b) in outs.iter().enumerate() {
        enc.set_buffer(&b.b, b.off, ins.len() + j);
    }
    enc.set_value(&h0, ins.len() + outs.len());
    enc.dispatch(((heads * 1024) as u64, 1, 1), (1024, 1, 1));
    if !r.serial {
        enc.barrier();
    }
}

/// The kept-state step: `ins` as q4_gdn's with its state read and written
/// in place, outputs and conv windows in `outs`, the previous window's
/// record `prev` (its first ar`[0]` rows replayed) and this window's `cur`
/// (upstream gdn.zig:34  stepKept).
#[allow(clippy::too_many_arguments)] // upstream stepKept's own shape
pub fn step_kept(
    r: &Run,
    enc: &Encoder<'_>,
    pipe: &Pipeline,
    ins: &[Buf],
    outs: &[Buf],
    prev: &Buf,
    cur: &Buf,
    ar: &Buf,
    h0: u32,
    heads: usize,
) {
    if r.skip & Run::class("gdn") != 0 {
        return;
    }
    enc.set_pipeline(pipe);
    for (j, b) in ins.iter().enumerate() {
        enc.set_buffer(&b.b, b.off, j);
    }
    for (j, b) in outs.iter().enumerate() {
        enc.set_buffer(&b.b, b.off, 9 + j);
    }
    enc.set_buffer(&prev.b, prev.off, 11);
    enc.set_value(&h0, 12);
    enc.set_buffer(&cur.b, cur.off, 13);
    enc.set_buffer(&ar.b, ar.off, 14);
    enc.dispatch(((heads * 1024) as u64, 1, 1), (1024, 1, 1));
}

//! Encode-only BF16 target picks and deterministic verified-tree matching.
//!
//! Port of `zig/src/core/tree_round_gpu.zig` (58 lines) — the two
//! pipelines over the byte-identical kernel. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Buffer, Device, Encoder, Pipeline};

use crate::tree_round as contract;

/// The byte-identical kernel (upstream tree_round_sources.zig's embed).
const SOURCE: &str = include_str!("../../../kernels/metal/core/tree_round.metal");

/// A borrowed buffer reference (upstream tree_round_gpu.zig:5  Ref).
#[derive(Clone, Copy)]
pub struct Ref<'a> {
    pub buf: &'a Buffer,
    pub off: usize,
}

/// Why a round buffer or alias refused (upstream tree_round_gpu.zig's
/// error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadRoundBuffer,
    RoundAlias,
    RoundGpu,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadRoundBuffer => "a round buffer view is short or misaligned",
            Error::RoundAlias => "the round's input and result overlap",
            Error::RoundGpu => "the round's pipelines refused to compile",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The pipelines (upstream tree_round_gpu.zig:7  Ops).
pub struct Ops {
    argmax_pipe: Pipeline,
    match_pipe: Pipeline,
}

impl Ops {
    pub fn init(device: &Device) -> Result<Ops, Error> {
        let lib =
            Library::from_source(device, SOURCE, CompileOptions::mlx())
                .map_err(|_| Error::RoundGpu)?;
        let argmax_pipe = lib
            .pipeline(device, "tf_round_bf16_argmax", false)
            .map_err(|_| Error::RoundGpu)?;
        let match_pipe = lib
            .pipeline(device, "tf_tree_round_match", false)
            .map_err(|_| Error::RoundGpu)?;
        Ok(Ops { argmax_pipe, match_pipe })
    }

    /// The picks' argmax (upstream tree_round_gpu.zig:19  argmax).
    pub fn argmax(
        &self,
        e: &Encoder<'_>,
        logits: &Ref<'_>,
        picks: &Ref<'_>,
        p: contract::Argmax,
    ) -> Result<(), Error> {
        contract::check_argmax(p).map_err(|_| Error::BadRoundBuffer)?;
        let cells = (p.rows as usize - 1) * p.stride as usize + p.vocab as usize;
        let bytes = cells * 2;
        check(logits, bytes, 2)?;
        check(picks, p.rows as usize * std::mem::size_of::<contract::Pick>(), 4)?;
        distinct(
            picks,
            p.rows as usize * std::mem::size_of::<contract::Pick>(),
            logits,
            bytes,
        )?;
        e.set_pipeline(&self.argmax_pipe);
        e.set_buffer(logits.buf, logits.off, 0);
        e.set_buffer(picks.buf, picks.off, 1);
        e.set_value(&p, 2);
        e.dispatch_groups((p.rows as u64, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// The verified-tree match (upstream tree_round_gpu.zig:33  match).
    #[allow(clippy::too_many_arguments)]
    pub fn round(
        &self,
        e: &Encoder<'_>,
        tokens: &Ref<'_>,
        parents: &Ref<'_>,
        picks: &Ref<'_>,
        eos: Option<&Ref<'_>>,
        result: &Ref<'_>,
        p: contract::Match,
    ) -> Result<(), Error> {
        contract::check_match(p).map_err(|_| Error::BadRoundBuffer)?;
        if eos.is_some() != (p.eos_count != 0) {
            return Err(Error::BadRoundBuffer);
        }
        let rows = p.rows as usize;
        check(result, std::mem::size_of::<contract::RoundResult>(), 4)?;
        for (r, bytes) in [
            (tokens, rows * 4),
            (parents, rows * 4),
            (picks, rows * std::mem::size_of::<contract::Pick>()),
        ] {
            check(r, bytes, 4)?;
            distinct(result, std::mem::size_of::<contract::RoundResult>(), r, bytes)?;
        }
        if let Some(r) = eos {
            check(r, p.eos_count as usize * 4, 4)?;
            distinct(
                result,
                std::mem::size_of::<contract::RoundResult>(),
                r,
                p.eos_count as usize * 4,
            )?;
        }
        e.set_pipeline(&self.match_pipe);
        for (i, r) in [tokens, parents, picks, eos.unwrap_or(tokens)].into_iter().enumerate() {
            e.set_buffer(r.buf, r.off, i);
        }
        e.set_buffer(result.buf, result.off, 4);
        e.set_value(&p, 5);
        e.dispatch_groups((1, 1, 1), (1, 1, 1));
        Ok(())
    }
}

fn check(r: &Ref<'_>, bytes: usize, alignment: usize) -> Result<(), Error> {
    if r.off % alignment != 0 || r.off > r.buf.len() || bytes > r.buf.len() - r.off {
        return Err(Error::BadRoundBuffer);
    }
    Ok(())
}

fn distinct(
    out: &Ref<'_>,
    bytes: usize,
    input: &Ref<'_>,
    input_bytes: usize,
) -> Result<(), Error> {
    if std::ptr::eq(out.buf, input.buf)
        && out.off < input.off + input_bytes
        && input.off < out.off + bytes
    {
        return Err(Error::RoundAlias);
    }
    Ok(())
}

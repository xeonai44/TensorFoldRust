//! Row glue on Metal at runtime widths
//! (kernels/metal/core/row_glue.metal): embed, RMS norms, q/k norms with
//! RoPE.
//!
//! Port of `zig/src/core/row_glue.zig` (104 lines) — the head-layout check,
//! source selection, pipeline set and dispatches over the byte-identical
//! kernel. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Device, Encoder, Pipeline};

pub use crate::block_rows::Ref;

/// The byte-identical kernel (upstream `kernel_sources.core_row_glue`).
const CORE_ROW_GLUE: &str = include_str!("../../../kernels/metal/core/row_glue.metal");

/// Why a row-glue layout or pipeline refused (upstream row_glue.zig's error
/// set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnsupportedHeads,
    UnsupportedGluePipeline,
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedHeads => write!(f, "the q/k head layout is unsupported"),
            Error::UnsupportedGluePipeline => {
                write!(f, "the row glue pipeline's simd width is not 32")
            }
            Error::Compile(m) => write!(f, "compile: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// The embed, RMS and add-RMS argument block (upstream row_glue.zig:7
/// `Args`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Args {
    pub rows: u32,
    pub width: u32,
    pub eps: f32,
}

/// The q/k/v norm and RoPE argument block (upstream row_glue.zig:8
/// `QkArgs`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QkArgs {
    pub rows: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub dim: u32,
    pub rope: u32,
    pub ring: u32,
    pub eps: f32,
}

/// The library's text: `ctl` plants a contract control (0: none).
///
/// Upstream: `row_glue.zig:10  source` — the port's `String` allocation
/// cannot fail, so the allocator parameter is gone.
pub fn source(ctl: u8) -> String {
    format!("#define TF_CTL {ctl}\n{CORE_ROW_GLUE}")
}

/// Refuses head layouts the q/k kernel's lanes cannot hold: dim a multiple
/// of 64 up to 256.
///
/// Upstream: `row_glue.zig:15  checkHeads`.
pub fn check_heads(q: &QkArgs) -> Result<(), Error> {
    if q.dim == 0
        || q.dim % 64 != 0
        || q.dim > 256
        || q.heads == 0
        || q.kv_heads == 0
        || q.heads % q.kv_heads != 0
    {
        return Err(Error::UnsupportedHeads);
    }
    Ok(())
}

/// The pipelines (upstream row_glue.zig:21 `Pipes`).
pub struct Pipes {
    pub embed_pipe: Pipeline,
    pub rms_pipe: Pipeline,
    pub add_rms_pipe: Pipeline,
    pub qk_pipe: Pipeline,
}

impl Pipes {
    /// Compile the source and build the four pipelines.
    ///
    /// Upstream: `row_glue.zig:26  Pipes.init` — `math_functions = .precise`,
    /// which is the port's [`CompileOptions::plain`].
    pub fn init(device: &Device, ctl: u8) -> Result<Pipes, Error> {
        let text = source(ctl);
        let lib =
            Library::from_source(device, &text, CompileOptions::plain()).map_err(Error::Compile)?;
        let embed_pipe = lib
            .pipeline(device, "tf_glue_embed", false)
            .map_err(Error::Compile)?;
        let rms_pipe = lib
            .pipeline(device, "tf_glue_rms", false)
            .map_err(Error::Compile)?;
        let add_rms_pipe = lib
            .pipeline(device, "tf_glue_add_rms", false)
            .map_err(Error::Compile)?;
        let qk_pipe = lib
            .pipeline(device, "tf_glue_qk", false)
            .map_err(Error::Compile)?;
        if qk_pipe.simd_width() != 32 {
            return Err(Error::UnsupportedGluePipeline);
        }
        Ok(Pipes {
            embed_pipe,
            rms_pipe,
            add_rms_pipe,
            qk_pipe,
        })
    }

    /// res [rows, width] fp32 = table [V, width] bf16 rows at ids [rows] u32.
    ///
    /// Upstream: `row_glue.zig:49  embed`.
    pub fn embed(&self, e: &Encoder<'_>, ids: &Ref, table: &Ref, res: &Ref, a: Args) {
        e.set_pipeline(&self.embed_pipe);
        e.set_buffer(&ids.buf, ids.off, 0);
        e.set_buffer(&table.buf, table.off, 1);
        e.set_value(&a, 2);
        e.set_buffer(&res.buf, res.off, 3);
        e.dispatch((u64::from(a.width), u64::from(a.rows), 1), (256, 1, 1));
    }

    /// out bf16 = rms(x fp32) * w.
    ///
    /// Upstream: `row_glue.zig:59  rmsNorm`.
    pub fn rms_norm(&self, e: &Encoder<'_>, x: &Ref, w: &Ref, out: &Ref, a: Args) {
        e.set_pipeline(&self.rms_pipe);
        e.set_buffer(&x.buf, x.off, 0);
        e.set_buffer(&w.buf, w.off, 1);
        e.set_value(&a, 2);
        e.set_buffer(&out.buf, out.off, 3);
        e.dispatch_groups((u64::from(a.rows), 1, 1), (256, 1, 1));
    }

    /// res += rms(x bf16) * w1 in place, then out bf16 = rms(res) * w2.
    ///
    /// Upstream: `row_glue.zig:69  addRms`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rms(
        &self,
        e: &Encoder<'_>,
        x: &Ref,
        res: &Ref,
        w1: &Ref,
        w2: &Ref,
        out: &Ref,
        a: Args,
    ) {
        e.set_pipeline(&self.add_rms_pipe);
        for (i, r) in [x, res, w1, w2].into_iter().enumerate() {
            e.set_buffer(&r.buf, r.off, i);
        }
        e.set_value(&a, 4);
        e.set_buffer(&out.buf, out.off, 5);
        e.dispatch_groups((u64::from(a.rows), 1, 1), (256, 1, 1));
    }

    /// The q/k/v rows of qkv: q normed (and RoPE'd) into q, k likewise and v
    /// as is into the cache at pos (% ring).
    ///
    /// Upstream: `row_glue.zig:78  Pipes.Qk` and `row_glue.zig:80  qk`.
    #[allow(clippy::too_many_arguments)]
    pub fn qk(&self, e: &Encoder<'_>, b: &Qk, a: &QkArgs) -> Result<(), Error> {
        check_heads(a)?;
        e.set_pipeline(&self.qk_pipe);
        for (i, r) in [&b.qkv, &b.q_norm, &b.k_norm, &b.cos, &b.sin, &b.pos]
            .into_iter()
            .enumerate()
        {
            e.set_buffer(&r.buf, r.off, i);
        }
        e.set_value(a, 6);
        for (i, r) in [&b.q, &b.k_cache, &b.v_cache].into_iter().enumerate() {
            e.set_buffer(&r.buf, r.off, 7 + i);
        }
        let column_groups = u64::from(a.heads) + 2 * u64::from(a.kv_heads);
        e.dispatch_groups((column_groups, u64::from(a.rows), 1), (32, 1, 1));
        Ok(())
    }

    /// q alone, a layer reading another's cache: qk's q groups only (qkv
    /// keeps its k and v columns), no cache write.
    ///
    /// Upstream: `row_glue.zig:90  qOnly`.
    pub fn q_only(&self, e: &Encoder<'_>, b: &Qk, a: &QkArgs) -> Result<(), Error> {
        check_heads(a)?;
        e.set_pipeline(&self.qk_pipe);
        for (i, r) in [&b.qkv, &b.q_norm, &b.q_norm, &b.cos, &b.sin, &b.pos]
            .into_iter()
            .enumerate()
        {
            e.set_buffer(&r.buf, r.off, i);
        }
        e.set_value(a, 6);
        for (i, r) in [&b.q, &b.q, &b.q].into_iter().enumerate() {
            e.set_buffer(&r.buf, r.off, 7 + i);
        }
        e.dispatch_groups((u64::from(a.heads), u64::from(a.rows), 1), (32, 1, 1));
        Ok(())
    }
}

/// The q/k/v rows of qkv and their destinations (upstream row_glue.zig:78
/// `Qk`).
pub struct Qk {
    pub qkv: Ref,
    pub q_norm: Ref,
    pub k_norm: Ref,
    pub cos: Ref,
    pub sin: Ref,
    pub pos: Ref,
    pub q: Ref,
    pub k_cache: Ref,
    pub v_cache: Ref,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Kolibri's 48 / 4 at dim 128 pass, odd layouts are refused (upstream
    /// row_glue.zig's test).
    #[test]
    fn row_glue_heads_kolibris_48_4_at_dim_128_pass_odd_layouts_are_refused() {
        let good = QkArgs {
            rows: 1,
            heads: 48,
            kv_heads: 4,
            dim: 128,
            rope: 1,
            ring: 1088,
            eps: 1e-6,
        };
        check_heads(&good).unwrap();
        assert_eq!(
            Err(Error::UnsupportedHeads),
            check_heads(&QkArgs {
                kv_heads: 5,
                ring: 0,
                ..good
            })
        );
        assert_eq!(
            Err(Error::UnsupportedHeads),
            check_heads(&QkArgs {
                heads: 4,
                kv_heads: 1,
                dim: 96,
                ring: 0,
                ..good
            })
        );
    }
}

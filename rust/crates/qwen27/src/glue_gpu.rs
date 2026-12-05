//! Small operators use borrowed buffers and caller-owned encoders; copies
//! never reinterpret activations.
//!
//! Port of `zig/src/families/qwen27/glue_gpu.zig` (108 lines) — the
//! embed/head/slice/add/tap-gather launches over the glue ABI. macOS-gated
//! (the Metal host).

#![cfg(target_os = "macos")]

use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Encoder, Pipeline};

use crate::config::Config;
use crate::glue::{self, Float};
use crate::gpu_weights::Triple;

/// A borrowed buffer reference (upstream projection.zig:5  Ref).
#[derive(Clone)]
pub struct Ref {
    pub buffer: tensorfold_metal::Buffer,
    pub offset: usize,
}

/// Why a glue launch refused (upstream glue_gpu.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadSlice,
    BadTapGather,
    BadNorm(glue::Error),
    BadEmbedding(glue::Error),
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadSlice => write!(f, "the slice's parameters are wrong"),
            Error::BadTapGather => write!(f, "the tap gather's parameters are wrong"),
            Error::BadNorm(e) => write!(f, "{e}"),
            Error::BadEmbedding(e) => write!(f, "{e}"),
            Error::Compile(m) => write!(f, "compile: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// The slice record (upstream glue_gpu.zig:7  Slice).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Slice {
    pub rows: u32,
    pub width: u32,
    pub stride: u32,
    pub offset: u32,
}

/// The add record (upstream glue_gpu.zig:8  Add).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Add {
    pub rows: u32,
    pub width: u32,
}

/// The tap-gather record (upstream glue_gpu.zig:9  Gather).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Gather {
    pub rows: u32,
    pub width: u32,
    pub capacity: u32,
    pub planes: u32,
}

/// The glue kernels (upstream glue_gpu.zig:11  Kernels).
pub struct Kernels {
    pub embed: Pipeline,
    pub head: Pipeline,
    pub slice: Pipeline,
    pub add: Pipeline,
    pub gather: Pipeline,
}

const GLUE: &str = include_str!("../../../kernels/metal/qwen27/glue.metal");
const COPY: &str = include_str!("../../../kernels/metal/qwen27/copy.metal");

impl Kernels {
    pub fn init(device: &tensorfold_metal::Device) -> Result<Kernels, Error> {
        let lib =
            Library::from_source(device, GLUE, CompileOptions::mlx()).map_err(Error::Compile)?;
        let copy =
            Library::from_source(device, COPY, CompileOptions::mlx()).map_err(Error::Compile)?;
        let embed = lib.pipeline(device, "q27_embed", false).map_err(Error::Compile)?;
        let head = lib.pipeline(device, "q27_head_norm", false).map_err(Error::Compile)?;
        let slice = copy.pipeline(device, "q27_slice", false).map_err(Error::Compile)?;
        let add = copy.pipeline(device, "q27_add", false).map_err(Error::Compile)?;
        let gather = copy.pipeline(device, "q27_tap_gather", false).map_err(Error::Compile)?;
        Ok(Kernels { embed, head, slice, add, gather })
    }

    /// The embedding's lookup and dequant (upstream glue_gpu.zig:43
    /// embedding).
    pub fn embedding(
        &self,
        e: &Encoder<'_>,
        c: &Config,
        p: &Triple,
        ids: &Ref,
        out: &Ref,
        rows: u32,
    ) -> Result<(), Error> {
        let a = glue::Embed {
            width: c.hidden as u32,
            rows,
            vocab: c.vocab as u32,
            bits: 4,
            group: 64,
            metadata: Float::Bf16,
        };
        glue::check_embed(&a).map_err(Error::BadEmbedding)?;
        e.set_pipeline(&self.embed);
        e.set_buffer(&ids.buffer, ids.offset, 0);
        for (i, t) in [&p.weight, &p.scales, &p.biases].iter().enumerate() {
            e.set_buffer(&t.buffer, t.offset, 1 + i);
        }
        e.set_value(&a, 4);
        e.set_buffer(&out.buffer, out.offset, 5);
        e.dispatch((c.hidden as u64, rows as u64, 1), (256, 1, 1));
        Ok(())
    }

    /// The head norm (upstream glue_gpu.zig:59  headNorm).
    #[allow(clippy::too_many_arguments)] // upstream headNorm's own shape
    pub fn head_norm(
        &self,
        e: &Encoder<'_>,
        x: &Ref,
        weight: &Ref,
        out: &Ref,
        width: u32,
        rows: u32,
        eps: f32,
    ) -> Result<(), Error> {
        let a = glue::Head {
            width,
            rows,
            stride: width,
            activation: Float::Bf16,
            gain: Float::Bf16,
            eps,
        };
        e.set_pipeline(&self.head);
        e.set_buffer(&x.buffer, x.offset, 0);
        e.set_buffer(&weight.buffer, weight.offset, 1);
        e.set_value(&a, 2);
        e.set_buffer(&out.buffer, out.offset, 3);
        let threads = glue::head_threads(&a).map_err(Error::BadNorm)?;
        e.dispatch_groups((rows as u64, 1, 1), (threads as u64, 1, 1));
        Ok(())
    }

    /// The unstack copy (upstream glue_gpu.zig:70  unstack).
    pub fn unstack(&self, e: &Encoder<'_>, x: &Ref, y: &Ref, p: &Slice) -> Result<(), Error> {
        if p.rows == 0 || p.width == 0 || p.offset + p.width > p.stride {
            return Err(Error::BadSlice);
        }
        e.set_pipeline(&self.slice);
        e.set_buffer(&x.buffer, x.offset, 0);
        e.set_value(p, 1);
        e.set_buffer(&y.buffer, y.offset, 2);
        e.dispatch((p.width as u64, p.rows as u64, 1), (256, 1, 1));
        Ok(())
    }

    /// The residual add, unfenced (upstream glue_gpu.zig:84  residual).
    pub fn residual(&self, e: &Encoder<'_>, x: &Ref, r: &Ref, out: &Ref, width: u32, rows: u32) {
        e.set_pipeline(&self.add);
        e.set_buffer(&x.buffer, x.offset, 0);
        e.set_buffer(&r.buffer, r.offset, 1);
        let a = Add { width, rows };
        e.set_value(&a, 2);
        e.set_buffer(&out.buffer, out.offset, 3);
        e.dispatch((width as u64, rows as u64, 1), (256, 1, 1));
    }

    /// The tap rows' gather (upstream glue_gpu.zig:91  tapRows).
    pub fn tap_rows(
        &self,
        e: &Encoder<'_>,
        x: &Ref,
        kept: &Ref,
        y: &Ref,
        p: &Gather,
    ) -> Result<(), Error> {
        if p.rows == 0 || p.rows > p.capacity || p.planes != 5 || p.width == 0 {
            return Err(Error::BadTapGather);
        }
        if x.offset > x.buffer.len()
            || p.capacity as usize * p.width as usize * p.planes as usize * 2
                > x.buffer.len() - x.offset
            || kept.offset > kept.buffer.len()
            || p.rows as usize * 4 > kept.buffer.len() - kept.offset
            || y.offset > y.buffer.len()
            || p.rows as usize * p.width as usize * p.planes as usize * 2
                > y.buffer.len() - y.offset
        {
            return Err(Error::BadTapGather);
        }
        e.set_pipeline(&self.gather);
        e.set_buffer(&x.buffer, x.offset, 0);
        e.set_buffer(&kept.buffer, kept.offset, 1);
        e.set_value(p, 2);
        e.set_buffer(&y.buffer, y.offset, 3);
        e.dispatch(
            (p.width as u64 * p.planes as u64, p.rows as u64, 1),
            (256, 1, 1),
        );
        Ok(())
    }
}

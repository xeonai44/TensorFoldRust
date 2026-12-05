//! Caller-owned prompt pipelines compose RMS and activation stages without
//! changing decoder pipelines.
//!
//! Port of `zig/src/families/qwen27/prompt_gpu.zig` (71 lines) — the prompt
//! glue's launches. macOS-gated. Upstream has no in-tree constructor for
//! these pipelines (the prompt path's builder lands with its consumers);
//! the holder composes them. The error type rides glue_gpu's (the
//! storage/group refusals upstream names there).

#![cfg(target_os = "macos")]

use tensorfold_metal::{Encoder, Pipeline};

use crate::glue::{self, Head};
use crate::glue_gpu::{Error, Ref};
use crate::prompt_glue::{self, Decay, Product, Qk};

/// The prompt glue's kernels (upstream prompt_gpu.zig:8  Kernels).
pub struct Kernels {
    pub head_norm: Pipeline,
    pub product: Pipeline,
    pub silu: Pipeline,
    pub qk: Pipeline,
    pub decay: Pipeline,
}

impl Kernels {
    /// The prompt rows' rms norm (upstream prompt_gpu.zig:14  rms).
    pub fn rms(
        &self,
        e: &Encoder<'_>,
        x: &Ref,
        gain: &Ref,
        output: &Ref,
        a: &Head,
    ) -> Result<(), Error> {
        if a.activation != glue::Float::Bf16 || a.gain != glue::Float::Bf16 {
            return Err(Error::BadSlice); // upstream's UnsupportedPromptStorage
        }
        let threads = glue::head_threads(a).map_err(|_| Error::BadSlice)?;
        if threads as usize > self.head_norm.max_threads() {
            return Err(Error::BadSlice); // upstream's UnsupportedPromptGroup
        }
        e.set_pipeline(&self.head_norm);
        e.set_buffer(&x.buffer, x.offset, 0);
        e.set_buffer(&gain.buffer, gain.offset, 1);
        e.set_value(a, 2);
        e.set_buffer(&output.buffer, output.offset, 3);
        e.dispatch_groups((a.rows as u64, 1, 1), (threads as u64, 1, 1));
        e.barrier();
        Ok(())
    }

    /// The staged activation (upstream prompt_gpu.zig:27  activation).
    pub fn activation(
        &self,
        e: &Encoder<'_>,
        gate: &Ref,
        factor: &Ref,
        output: &Ref,
        a: &Product,
    ) -> Result<(), Error> {
        prompt_glue::product(a.width as usize, a.rows as usize, a.mode)
            .map_err(|_| Error::BadSlice)?;
        e.set_pipeline(&self.product);
        e.set_buffer(&gate.buffer, gate.offset, 0);
        e.set_buffer(&factor.buffer, factor.offset, 1);
        e.set_value(a, 2);
        e.set_buffer(&output.buffer, output.offset, 3);
        e.dispatch((a.width as u64 * a.rows as u64, 1, 1), (256, 1, 1));
        e.barrier();
        Ok(())
    }

    /// The convolution's activation (upstream prompt_gpu.zig:36
    /// convolutionActivation).
    pub fn convolution_activation(
        &self,
        e: &Encoder<'_>,
        input: &Ref,
        output: &Ref,
        a: &Product,
    ) -> Result<(), Error> {
        prompt_glue::product(a.width as usize, a.rows as usize, a.mode)
            .map_err(|_| Error::BadSlice)?;
        e.set_pipeline(&self.silu);
        e.set_buffer(&input.buffer, input.offset, 0);
        e.set_value(a, 1);
        e.set_buffer(&output.buffer, output.offset, 2);
        e.dispatch((a.width as u64 * a.rows as u64, 1, 1), (256, 1, 1));
        e.barrier();
        Ok(())
    }

    /// The normalized scaled Q/K (upstream prompt_gpu.zig:45
    /// normalizedQk).
    pub fn normalized_qk(
        &self,
        e: &Encoder<'_>,
        activation_rows: &Ref,
        output: &Ref,
        a: &Qk,
    ) -> Result<(), Error> {
        prompt_glue::check(*a).map_err(|_| Error::BadSlice)?;
        e.set_pipeline(&self.qk);
        e.set_buffer(&activation_rows.buffer, activation_rows.offset, 0);
        e.set_value(a, 1);
        e.set_buffer(&output.buffer, output.offset, 2);
        e.dispatch_groups((a.heads as u64, a.rows as u64, 1), (32, 1, 1));
        e.barrier();
        Ok(())
    }

    /// The GDN decay (upstream prompt_gpu.zig:54  gdnDecay).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_decay(
        &self,
        e: &Encoder<'_>,
        a_rows: &Ref,
        b_rows: &Ref,
        a_log: &Ref,
        dt: &Ref,
        g: &Ref,
        beta: &Ref,
        p: &Decay,
    ) -> Result<(), Error> {
        prompt_glue::check_decay(*p).map_err(|_| Error::BadSlice)?;
        e.set_pipeline(&self.decay);
        e.set_buffer(&a_rows.buffer, a_rows.offset, 0);
        e.set_buffer(&b_rows.buffer, b_rows.offset, 1);
        e.set_buffer(&a_log.buffer, a_log.offset, 2);
        e.set_buffer(&dt.buffer, dt.offset, 3);
        e.set_value(p, 4);
        e.set_buffer(&g.buffer, g.offset, 5);
        e.set_buffer(&beta.buffer, beta.offset, 6);
        e.dispatch((p.rows as u64 * p.heads as u64, 1, 1), (256, 1, 1));
        e.barrier();
        Ok(())
    }
}

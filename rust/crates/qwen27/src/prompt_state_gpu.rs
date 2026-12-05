//! Prompt chain output and final FP32 state are encoded without touching
//! decoder replay arithmetic.
//!
//! Port of `zig/src/families/qwen27/prompt_state_gpu.zig` (38 lines) — the
//! convolution and recurrence launches over the prompt chain. macOS-gated.
//! Upstream has no in-tree constructor for these pipelines (the prompt
//! path's builder lands with its consumers); the holder composes them.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Encoder, Pipeline};

use crate::glue_gpu::Ref;
use crate::prompt_state::{self, Conv, Recur};

/// The prompt chain's kernels (upstream prompt_state_gpu.zig:6  Kernels).
pub struct Kernels {
    pub conv: Pipeline,
    pub recur: Pipeline,
}

impl Kernels {
    /// The prompt chain's convolution (upstream prompt_state_gpu.zig:9
    /// convolution).
    #[allow(clippy::too_many_arguments)]
    pub fn convolution(
        &self,
        e: &Encoder<'_>,
        projected: &Ref,
        history: &Ref,
        weight: &Ref,
        output: &Ref,
        next_history: &Ref,
        p: Conv,
    ) -> Result<(), prompt_state::Error> {
        prompt_state::check_conv(p)?;
        e.set_pipeline(&self.conv);
        e.set_buffer(&projected.buffer, projected.offset, 0);
        e.set_buffer(&history.buffer, history.offset, 1);
        e.set_buffer(&weight.buffer, weight.offset, 2);
        e.set_value(&p, 3);
        e.set_buffer(&output.buffer, output.offset, 4);
        e.set_buffer(&next_history.buffer, next_history.offset, 5);
        e.dispatch(
            (p.channels as u64, p.rows as u64, p.streams as u64),
            (256, 1, 1),
        );
        e.barrier();
        Ok(())
    }

    /// The prompt chain's recurrence (upstream prompt_state_gpu.zig:22
    /// recurrence).
    #[allow(clippy::too_many_arguments)]
    pub fn recurrence(
        &self,
        e: &Encoder<'_>,
        q: &Ref,
        key: &Ref,
        value: &Ref,
        decay: &Ref,
        beta: &Ref,
        committed: &Ref,
        output: &Ref,
        next_state: &Ref,
        p: Recur,
    ) -> Result<(), prompt_state::Error> {
        prompt_state::check_recur(p)?;
        e.set_pipeline(&self.recur);
        e.set_buffer(&q.buffer, q.offset, 0);
        e.set_buffer(&key.buffer, key.offset, 1);
        e.set_buffer(&value.buffer, value.offset, 2);
        e.set_buffer(&decay.buffer, decay.offset, 3);
        e.set_buffer(&beta.buffer, beta.offset, 4);
        e.set_buffer(&committed.buffer, committed.offset, 5);
        e.set_value(&p, 6);
        e.set_buffer(&output.buffer, output.offset, 7);
        e.set_buffer(&next_state.buffer, next_state.offset, 8);
        e.dispatch(
            (
                32,
                (p.dv / 8) as u64,
                (p.nv * p.streams) as u64,
            ),
            (32, 2, 1),
        );
        e.barrier();
        Ok(())
    }
}

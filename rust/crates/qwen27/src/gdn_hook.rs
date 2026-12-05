//! QKV projects straight into the pool's log and ZBA into the frame's mixed
//! buffer, side by side from the same input.
//!
//! Port of `zig/src/families/qwen27/gdn_hook.zig` (46 lines) — the layer
//! walk's linear-mixer hook. macOS-gated.

#![cfg(target_os = "macos")]

use tensorfold_metal::Encoder;

use crate::gdn_pool_gpu::{DevicePlan, Metadata, Pool, Refs, Scalars, Error};
use crate::glue_gpu::Ref;
use crate::gdn_plan::Plan;
use crate::gpu_frame::{Field, Frame};
use crate::gpu_weights::Gdn;
use crate::quant_gpu::Kernels as Quant;

/// The layer walk's linear hook (upstream gdn_hook.zig:9  Hook).
pub struct Hook<'a> {
    pub pool: &'a mut Pool,
    pub quant: &'a mut Quant,
    pub glue: &'a crate::glue_gpu::Kernels,
    pub plan: &'a Plan,
    pub linear_index: &'a [u32],
    pub accepted_chain: bool,
}

impl<'a> Hook<'a> {
    /// The mixer's own walk (upstream gdn_hook.zig:17  forward).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        e: &Encoder<'_>,
        block: usize,
        weight: &Gdn,
        frame: &mut Frame,
        rows: u32,
    ) -> Result<(), Error> {
        if block >= self.linear_index.len()
            || self.linear_index[block] as usize >= self.pool.budget.layers
            || rows as usize != self.plan.parents.len()
        {
            return Err(Error::BadGdnHook);
        }
        let layer = self.linear_index[block] as usize;
        let sums = crate::forward::sums_fn(frame, Field::Sums, rows);
        let projected = self.pool.projected(layer)?;
        self.quant.quant(
            e,
            &weight.qkv,
            &frame.get(Field::Input),
            Some(&sums),
            &frame.get(Field::Dims),
            &projected,
            rows,
        ).map_err(|_| Error::BadGdnKernel)?;
        self.quant.quant(
            e,
            &weight.zba,
            &frame.get(Field::Input),
            Some(&sums),
            &frame.get(Field::Dims),
            &frame.get(Field::Mixed),
            rows,
        ).map_err(|_| Error::BadGdnKernel)?;
        e.barrier();
        let plan = device_plan(self.plan, frame);
        let refs = refs(weight, frame)?;
        if self.accepted_chain {
            self.pool
                .forward_chain(layer, &plan, &refs, e, self.quant.prompt)
        } else {
            self.pool.forward(layer, &plan, &refs, e)
        }
    }

    /// The round's commit (upstream gdn_hook.zig:31  commit).
    pub fn commit(
        &mut self,
        e: &Encoder<'_>,
        block: usize,
        frame: &mut Frame,
    ) -> Result<(), Error> {
        if block >= self.linear_index.len()
            || self.linear_index[block] as usize >= self.pool.budget.layers
        {
            return Err(Error::BadGdnHook);
        }
        let plan = device_plan(self.plan, frame);
        self.pool.commit(self.linear_index[block] as usize, &plan, e)
    }
}

/// z, b and a read in place from the fused zba rows (upstream gdn_hook.zig
/// :40  refs).
fn refs(weight: &Gdn, frame: &mut Frame) -> Result<Refs, Error> {
    let width = frame.config.gdn_value_dim();
    let heads = frame.config.v_heads;
    let mixed = frame.get(Field::Mixed);
    Ok(Refs {
        z: mixed.clone(),
        b: Ref {
            buffer: mixed.buffer.clone(),
            offset: mixed.offset + width * 2,
        },
        a: Ref {
            buffer: mixed.buffer.clone(),
            offset: mixed.offset + (width + heads) * 2,
        },
        output: frame.get(Field::MixerOut),
        scalars: Scalars::from(weight)?,
        zba_stride: (width + 2 * heads) as u32,
    })
}

/// The plan's metadata views in the frame (upstream gdn_hook.zig:50
/// devicePlan).
fn device_plan<'a>(plan: &'a Plan, frame: &mut Frame) -> DevicePlan<'a> {
    DevicePlan {
        host: plan,
        metadata: Metadata {
            parents: frame.get(Field::Parents),
            windows: frame.get(Field::Windows),
            row_slots: frame.get(Field::RowSlots),
            segments: frame.get(Field::Segments),
            keeps: frame.get(Field::Keeps),
            kept_rows: frame.get(Field::KeptRows),
        },
    }
}

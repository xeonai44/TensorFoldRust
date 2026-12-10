//! Apple Silicon Metal TFQ5 records and the fused MoE pipelines.
//!
//! Port of `zig/src/core/tfq5_metal.zig` (526 lines), the MoE half: the
//! `Ref`/`Weight`/`MoeLayer` records, `MoeParams`, `MoePipelines` and the two
//! MoE launches. The dense/prompt pipelines and their launches follow with
//! the store.

use crate::tfq5_format::Error;
use crate::tfq5_mixed::MoeActMode;
use tensorfold_metal::{Buffer, CompileOptions, Device, Encoder, Library, Pipeline};

/// The MoE launch's constant buffer (tfq5_metal.zig:18 MoeParams).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MoeParams {
    pub rows: u32,
    pub dims: u32,
    pub inter: u32,
    pub experts: u32,
    pub top_k: u32,
    pub pick_stride: u32,
    pub out_slot_stride: u32,
    pub act_mode: u32,
    pub param0: f32,
    pub param1: f32,
    pub x_stride: u32,
    pub flags: u32,
}

/// A buffer and an offset into it (tfq5_metal.zig:34 Ref).
#[derive(Clone)]
pub struct Ref {
    pub buf: Buffer,
    pub off: usize,
}

/// One dense tensor's device views (tfq5_metal.zig:37 Weight).
pub struct Weight {
    pub words: Ref,
    pub scales: Ref,
    pub lut_fp16: Ref,
    pub su: Option<Ref>,
    pub sv: Option<Ref>,
    pub rowblk_rates: Option<Ref>,
    pub rowblk_word_offs: Option<Ref>,
    pub n: u32,
    pub k: u32,
    pub rate_x2: u32,
}

impl Weight {
    pub fn is_mixed(&self) -> bool {
        self.rowblk_rates.is_some() && self.rowblk_word_offs.is_some()
    }
}

/// One MoE layer's device views (tfq5_metal.zig:60 MoeLayer).
pub struct MoeLayer {
    pub words: Ref,
    pub scales: Ref,
    pub su_sv: Ref,
    pub metas: Ref,
    pub lut_fp16: Ref,
    pub num_experts: u32,
    pub expert_first: u32,
    pub dims: u32,
    pub inter: u32,
}

/// The fused MoE kernel source (upstream `sources.core_tfq5_moe`, the
/// embedded `tfq5_moe.metal`).
pub const SOURCE: &str = include_str!("../../../kernels/metal/core/tfq5_moe.metal");

/// Why the MoE pipelines did not load.
#[derive(Debug, PartialEq, Eq)]
pub enum PipelineError {
    Compile(String),
    UnsupportedTfq5Pipeline,
}

impl std::fmt::Display for PipelineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PipelineError::Compile(e) => f.write_str(e),
            PipelineError::UnsupportedTfq5Pipeline => f.write_str("UnsupportedTfq5Pipeline"),
        }
    }
}

impl std::error::Error for PipelineError {}

/// The three fused MoE pipelines (tfq5_metal.zig:169 MoePipelines).
pub struct MoePipelines {
    moe_gu: Pipeline,
    moe_down: Pipeline,
    own_picks: Pipeline,
}

impl MoePipelines {
    /// Compile the MoE source and open its three pipelines (tfq5_metal.zig
    /// :174 load). The pipelines are released by their drop.
    ///
    /// # Errors
    /// The compile's message or the thread-limit refusal.
    pub fn load(device: &Device) -> Result<MoePipelines, PipelineError> {
        let lib = Library::from_source(device, SOURCE, CompileOptions::mlx())
            .map_err(PipelineError::Compile)?;
        let moe_gu = lib
            .pipeline(device, "tf_tfq5_moe_gu_swiglu", false)
            .map_err(PipelineError::Compile)?;
        let moe_down = lib
            .pipeline(device, "tf_tfq5_moe_down", false)
            .map_err(PipelineError::Compile)?;
        let own_picks = lib
            .pipeline(device, "tf_tfq5_moe_own_picks", false)
            .map_err(PipelineError::Compile)?;
        if moe_gu.max_threads() < 256 || moe_down.max_threads() < 256 {
            return Err(PipelineError::UnsupportedTfq5Pipeline);
        }
        Ok(MoePipelines {
            moe_gu,
            moe_down,
            own_picks,
        })
    }
}

/// The fused gate/up + swiglu then down MoE launches (tfq5_metal.zig:430
/// encodeMoe).
///
/// # Errors
/// [`Error::InvalidTfq5Geometry`] for an empty or unaligned layer, no rows,
/// no picks, or a short input stride.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe(
    p: &MoePipelines,
    e: &Encoder<'_>,
    layer: &MoeLayer,
    x: &Ref,
    x_stride: u32,
    picks: &Ref,
    pick_stride: u32,
    act_scratch: &Ref,
    ey: &Ref,
    out_slot_stride: u32,
    rows: u32,
    top_k: u32,
    act_mode: MoeActMode,
    param0: f32,
    param1: f32,
    in_f32: bool,
    out_f32: bool,
    act_f32: bool,
) -> Result<(), Error> {
    if rows == 0
        || top_k == 0
        || layer.dims == 0
        || layer.inter == 0
        || layer.dims % 128 != 0
        || layer.inter % 128 != 0
        || x_stride < layer.dims
    {
        return Err(Error::InvalidTfq5Geometry);
    }
    let flags: u32 = u32::from(in_f32) | (u32::from(out_f32) << 1) | (u32::from(act_f32) << 2);
    let params = MoeParams {
        rows,
        dims: layer.dims,
        inter: layer.inter,
        experts: layer.num_experts,
        top_k,
        pick_stride,
        out_slot_stride,
        act_mode: act_mode.backing(),
        param0,
        param1,
        x_stride,
        flags,
    };
    let slots = u64::from(rows) * u64::from(top_k);

    e.set_pipeline(&p.moe_gu);
    for (r, index) in [
        (&layer.words, 0),
        (&layer.scales, 1),
        (&layer.su_sv, 2),
        (&layer.metas, 3),
        (&layer.lut_fp16, 4),
        (x, 5),
        (picks, 6),
        (act_scratch, 7),
    ] {
        e.set_buffer(&r.buf, r.off, index);
    }
    e.set_value(&params, 8);
    e.dispatch_groups((u64::from(layer.inter >> 7), slots, 1), (256, 1, 1));
    e.barrier();

    e.set_pipeline(&p.moe_down);
    for (r, index) in [
        (&layer.words, 0),
        (&layer.scales, 1),
        (&layer.su_sv, 2),
        (&layer.metas, 3),
        (&layer.lut_fp16, 4),
        (act_scratch, 5),
        (picks, 6),
        (ey, 7),
    ] {
        e.set_buffer(&r.buf, r.off, index);
    }
    e.set_value(&params, 8);
    e.dispatch_groups((u64::from(layer.dims >> 7), slots, 1), (256, 1, 1));
    Ok(())
}

/// Remap global routed expert ids into `[0, count)` for EP-in-TP, marking
/// non-owned slots `-1` (tfq5_metal.zig:506 encodeOwnPicks).
pub fn encode_own_picks(
    p: &MoePipelines,
    e: &Encoder<'_>,
    picks_in: &Ref,
    picks_out: &Ref,
    total: u32,
    first: u32,
    count: u32,
) {
    if total == 0 {
        return;
    }
    e.set_pipeline(&p.own_picks);
    e.set_buffer(&picks_in.buf, picks_in.off, 0);
    e.set_buffer(&picks_out.buf, picks_out.off, 1);
    e.set_value(&[total, first, count, 0], 2);
    e.dispatch((u64::from(total), 1, 1), (256, 1, 1));
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_metal::owned_pass::Pass;
    use tensorfold_metal::{CommandBuffer, Gpu};

    /// The argument record keeps the kernel's 48-byte layout.
    #[test]
    fn the_moe_params_keep_the_kernel_layout() {
        assert_eq!(std::mem::size_of::<MoeParams>(), 48);
        let p = MoeParams {
            rows: 1,
            dims: 2,
            inter: 3,
            experts: 4,
            top_k: 5,
            pick_stride: 6,
            out_slot_stride: 7,
            act_mode: MoeActMode::SwigluSoftcap.backing(),
            param0: 1.5,
            param1: -2.5,
            x_stride: 8,
            flags: 9,
        };
        let words = [
            p.rows,
            p.dims,
            p.inter,
            p.experts,
            p.top_k,
            p.pick_stride,
            p.out_slot_stride,
            p.act_mode,
            p.param0.to_bits(),
            p.param1.to_bits(),
            p.x_stride,
            p.flags,
        ];
        assert_eq!(words[7], 2);
        assert_eq!(words[8], 1.5f32.to_bits());
    }

    /// The MoE source compiles into its three pipelines on this Mac.
    #[test]
    fn the_moe_pipelines_compile_on_the_gpu() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let p = MoePipelines::load(gpu.device()).unwrap();
        assert!(p.moe_gu.max_threads() >= 256);
        assert!(p.moe_down.max_threads() >= 256);
        assert!(p.own_picks.max_threads() > 0);
    }

    /// The geometry gate refuses before any encoding, and a zero-total
    /// pick remap encodes nothing (tfq5_metal.zig carries no walk of
    /// encodeMoe; this one pins its gate).
    #[test]
    fn the_moe_geometry_gate_refuses_before_encoding() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let p = MoePipelines::load(gpu.device()).unwrap();
        let buf = gpu.device().buffer_with_len(64);
        let r = Ref { buf, off: 0 };
        let layer = MoeLayer {
            words: r.clone(),
            scales: r.clone(),
            su_sv: r.clone(),
            metas: r.clone(),
            lut_fp16: r.clone(),
            num_experts: 1,
            expert_first: 0,
            dims: 128,
            inter: 128,
        };
        let mut pass = Pass::open(CommandBuffer::from_queue(&gpu.queue()));
        {
            let e = pass.encoder().unwrap();
            let encode = |rows, x_stride| {
                encode_moe(
                    &p,
                    &e,
                    &layer,
                    &r,
                    x_stride,
                    &r,
                    1,
                    &r,
                    &r,
                    1,
                    rows,
                    1,
                    MoeActMode::SwigluPlain,
                    0.0,
                    0.0,
                    false,
                    false,
                    false,
                )
            };
            assert_eq!(encode(0, 128), Err(Error::InvalidTfq5Geometry));
            assert_eq!(encode(1, 127), Err(Error::InvalidTfq5Geometry));
            encode_own_picks(&p, &e, &r, &r, 0, 0, 0);
        }
        pass.end();
    }
}

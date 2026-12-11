//! Apple Silicon Metal TFQ5 records and the fused MoE pipelines.
//!
//! Port of `zig/src/core/tfq5_metal.zig` (526 lines): the
//! `Ref`/`Weight`/`MoeLayer` records, the parameter words, the dense and MoE
//! pipeline sets, and the dense decode and MoE launches. The prompt launches
//! follow with the store.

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

/// The dense launch's constant buffer (tfq5_metal.zig:8 Params).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Params {
    pub m: u32,
    pub n: u32,
    pub c: u32,
    pub ldx: u32,
    pub ldo: u32,
    pub rate_x2: u32,
    pub split_k: u32,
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

/// The Split-K factor in `1..=8` that saturates the cores on small-R
/// projections (tfq5_metal.zig:79 pickSplitK).
pub fn pick_split_k(n: u32, k: u32, rows: u32) -> u32 {
    if rows == 0 || rows > 8 || n < 128 || k < 256 {
        return 1;
    }
    let nbr = n >> 7;
    let nbc = k >> 7;
    let r_tiles: u32 = if rows == 1 { 1 } else { rows.div_ceil(4) };
    let active = nbr * r_tiles;
    let target_tgs: u32 = 128;
    if active >= target_tgs {
        return 1;
    }
    let want = target_tgs.div_ceil(active);
    want.min(8).min(nbc).max(1)
}

/// The parameter flags: su, sv, f32 input, f32 output
/// (tfq5_metal.zig:196 flagsWord).
fn flags_word(has_su: bool, has_sv: bool, in_f32: bool, out_f32: bool) -> u32 {
    u32::from(has_su)
        | (u32::from(has_sv) << 1)
        | (u32::from(in_f32) << 2)
        | (u32::from(out_f32) << 3)
}

/// The dense decode/prompt kernel source (upstream `sources.core_tfq5`,
/// the embedded `tfq5.metal`).
pub const SOURCE: &str = include_str!("../../../kernels/metal/core/tfq5.metal");

/// The fused MoE kernel source (upstream `sources.core_tfq5_moe`, the
/// embedded `tfq5_moe.metal`).
pub const MOE_SOURCE: &str = include_str!("../../../kernels/metal/core/tfq5_moe.metal");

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

/// The dense decode kernel names by rate index (tfq5_metal.zig:66).
const DECODE1_NAMES: [&str; 8] = [
    "tf_tfq5_decode1_r3",
    "tf_tfq5_decode1_r4",
    "tf_tfq5_decode1_r5",
    "tf_tfq5_decode1_r6",
    "tf_tfq5_decode1_r7",
    "tf_tfq5_decode1_r8",
    "tf_tfq5_decode1_r9",
    "tf_tfq5_decode1_r10",
];

/// (tfq5_metal.zig:70).
const DECODE4_NAMES: [&str; 8] = [
    "tf_tfq5_decode4_r3",
    "tf_tfq5_decode4_r4",
    "tf_tfq5_decode4_r5",
    "tf_tfq5_decode4_r6",
    "tf_tfq5_decode4_r7",
    "tf_tfq5_decode4_r8",
    "tf_tfq5_decode4_r9",
    "tf_tfq5_decode4_r10",
];

/// (tfq5_metal.zig:74).
const PROMPT_NAMES: [&str; 8] = [
    "tf_tfq5_prompt_nax_r3",
    "tf_tfq5_prompt_nax_r4",
    "tf_tfq5_prompt_nax_r5",
    "tf_tfq5_prompt_nax_r6",
    "tf_tfq5_prompt_nax_r7",
    "tf_tfq5_prompt_nax_r8",
    "tf_tfq5_prompt_nax_r9",
    "tf_tfq5_prompt_nax_r10",
];

/// The dense decode and prompt pipelines (tfq5_metal.zig:91 Pipelines).
pub struct Pipelines {
    fwht_x: Pipeline,
    reduce_sv: Pipeline,
    decode1: Vec<Pipeline>,
    decode4: Vec<Pipeline>,
    prompt_nax: Vec<Pipeline>,
    decode1_mixed: Pipeline,
    decode4_mixed: Pipeline,
    prompt_nax_mixed: Pipeline,
}

impl Pipelines {
    /// Compile the dense source through the fragment layout and open every
    /// pipeline (tfq5_metal.zig:101 load).
    ///
    /// # Errors
    /// The compile's message or a thread/SIMD-limit refusal.
    pub fn load(device: &Device) -> Result<Pipelines, PipelineError> {
        let text = crate::frags::source(device, SOURCE);
        let lib = Library::from_source(device, &text, CompileOptions::mlx())
            .map_err(PipelineError::Compile)?;
        let fwht_x = lib
            .pipeline(device, "tf_tfq5_fwht_x", false)
            .map_err(PipelineError::Compile)?;
        let reduce_sv = lib
            .pipeline(device, "tf_tfq5_reduce_sv", false)
            .map_err(PipelineError::Compile)?;
        let mut decode1 = Vec::with_capacity(8);
        let mut decode4 = Vec::with_capacity(8);
        let mut prompt_nax = Vec::with_capacity(8);
        for i in 0..8 {
            let d1 = lib
                .pipeline(device, DECODE1_NAMES[i], false)
                .map_err(PipelineError::Compile)?;
            let d4 = lib
                .pipeline(device, DECODE4_NAMES[i], false)
                .map_err(PipelineError::Compile)?;
            let pn = lib
                .pipeline(device, PROMPT_NAMES[i], false)
                .map_err(PipelineError::Compile)?;
            if d1.simd_width() != 32 || d1.max_threads() < 256 || pn.max_threads() < 256 {
                return Err(PipelineError::UnsupportedTfq5Pipeline);
            }
            decode1.push(d1);
            decode4.push(d4);
            prompt_nax.push(pn);
        }
        let decode1_mixed = lib
            .pipeline(device, "tf_tfq5_decode1_mixed", false)
            .map_err(PipelineError::Compile)?;
        let decode4_mixed = lib
            .pipeline(device, "tf_tfq5_decode4_mixed", false)
            .map_err(PipelineError::Compile)?;
        let prompt_nax_mixed = lib
            .pipeline(device, "tf_tfq5_prompt_nax_mixed", false)
            .map_err(PipelineError::Compile)?;
        if decode1_mixed.max_threads() < 256
            || decode4_mixed.max_threads() < 256
            || prompt_nax_mixed.max_threads() < 256
        {
            return Err(PipelineError::UnsupportedTfq5Pipeline);
        }
        Ok(Pipelines {
            fwht_x,
            reduce_sv,
            decode1,
            decode4,
            prompt_nax,
            decode1_mixed,
            decode4_mixed,
            prompt_nax_mixed,
        })
    }
}

/// Why a dense launch fails: the format's refusal or a missing Split-K
/// partials buffer.
#[derive(Debug, PartialEq, Eq)]
pub enum LaunchError {
    Tfq5(Error),
    MissingPartialsBuffer,
}

impl std::fmt::Display for LaunchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LaunchError::Tfq5(e) => e.fmt(f),
            LaunchError::MissingPartialsBuffer => f.write_str("MissingPartialsBuffer"),
        }
    }
}

impl std::error::Error for LaunchError {}

impl From<Error> for LaunchError {
    fn from(e: Error) -> Self {
        LaunchError::Tfq5(e)
    }
}

/// The Split-K dense decode, automatic when `split_k_req` is zero
/// (tfq5_metal.zig:204 encodeDecode).
///
/// # Errors
/// A rate or geometry refusal, or a Split-K split without partials.
#[allow(clippy::too_many_arguments)]
pub fn encode_decode(
    p: &Pipelines,
    e: &Encoder<'_>,
    w: &Weight,
    x: &Ref,
    y: &Ref,
    partials: Option<&Ref>,
    rows: u32,
    ldx: u32,
    ldo: u32,
    split_k_req: u32,
    in_f32: bool,
    out_f32: bool,
) -> Result<(), LaunchError> {
    if w.is_mixed() {
        return encode_decode_mixed(
            p,
            e,
            w,
            x,
            y,
            partials,
            rows,
            ldx,
            ldo,
            split_k_req,
            in_f32,
            out_f32,
        );
    }
    if !crate::tfq5_format::valid_rate_x2(w.rate_x2) {
        return Err(Error::InvalidTfq5Rate.into());
    }
    if rows == 0
        || w.n == 0
        || w.k == 0
        || w.n % 128 != 0
        || w.k % 128 != 0
        || ldx < w.k
        || ldo < w.n
    {
        return Err(Error::InvalidTfq5Geometry.into());
    }
    let idx = (w.rate_x2 - 3) as usize;
    let nbc = w.k >> 7;
    let split_k = if split_k_req == 0 {
        pick_split_k(w.n, w.k, rows)
    } else {
        split_k_req.min(nbc)
    };
    let part_ref = if split_k > 1 {
        partials.ok_or(LaunchError::MissingPartialsBuffer)?
    } else {
        y
    };
    let su_ref = w.su.as_ref().unwrap_or(&w.lut_fp16);
    let sv_ref = w.sv.as_ref().unwrap_or(&w.lut_fp16);
    let params = Params {
        m: rows,
        n: w.n,
        c: w.k,
        ldx,
        ldo,
        rate_x2: w.rate_x2,
        split_k,
        flags: flags_word(w.su.is_some(), w.sv.is_some(), in_f32, out_f32),
    };
    let use_r4 = rows > 1;
    let row_groups: u32 = if use_r4 { rows.div_ceil(4) } else { rows };
    e.set_pipeline(if use_r4 {
        &p.decode4[idx]
    } else {
        &p.decode1[idx]
    });
    for (r, i) in [
        (&w.words, 0),
        (&w.scales, 1),
        (&w.lut_fp16, 2),
        (su_ref, 3),
        (sv_ref, 4),
        (x, 5),
        (y, 6),
        (part_ref, 7),
    ] {
        e.set_buffer(&r.buf, r.off, i);
    }
    e.set_value(&params, 8);
    e.dispatch_groups(
        (
            u64::from(w.n >> 7),
            u64::from(split_k),
            u64::from(row_groups),
        ),
        (256, 1, 1),
    );
    if split_k > 1 {
        e.barrier();
        e.set_pipeline(&p.reduce_sv);
        e.set_buffer(&part_ref.buf, part_ref.off, 0);
        e.set_buffer(&sv_ref.buf, sv_ref.off, 1);
        e.set_buffer(&y.buf, y.off, 2);
        e.set_value(&params, 3);
        e.dispatch_groups((u64::from(w.n >> 7), u64::from(rows), 1), (32, 1, 1));
    }
    Ok(())
}

/// The Split-K dense decode for a mixed-rate tensor
/// (tfq5_metal.zig:265 encodeDecodeMixed).
///
/// # Errors
/// A rate or geometry refusal, or a Split-K split without partials.
#[allow(clippy::too_many_arguments)]
pub fn encode_decode_mixed(
    p: &Pipelines,
    e: &Encoder<'_>,
    w: &Weight,
    x: &Ref,
    y: &Ref,
    partials: Option<&Ref>,
    rows: u32,
    ldx: u32,
    ldo: u32,
    split_k_req: u32,
    in_f32: bool,
    out_f32: bool,
) -> Result<(), LaunchError> {
    let rates_ref = w.rowblk_rates.as_ref().ok_or(Error::InvalidTfq5Rate)?;
    let offs_ref = w.rowblk_word_offs.as_ref().ok_or(Error::InvalidTfq5Rate)?;
    if rows == 0
        || w.n == 0
        || w.k == 0
        || w.n % 128 != 0
        || w.k % 128 != 0
        || ldx < w.k
        || ldo < w.n
    {
        return Err(Error::InvalidTfq5Geometry.into());
    }
    let nbc = w.k >> 7;
    let split_k = if split_k_req == 0 {
        pick_split_k(w.n, w.k, rows)
    } else {
        split_k_req.min(nbc)
    };
    let part_ref = if split_k > 1 {
        partials.ok_or(LaunchError::MissingPartialsBuffer)?
    } else {
        y
    };
    let su_ref = w.su.as_ref().unwrap_or(&w.lut_fp16);
    let sv_ref = w.sv.as_ref().unwrap_or(&w.lut_fp16);
    let params = Params {
        m: rows,
        n: w.n,
        c: w.k,
        ldx,
        ldo,
        rate_x2: 0,
        split_k,
        flags: flags_word(w.su.is_some(), w.sv.is_some(), in_f32, out_f32),
    };
    let use_r4 = rows > 1;
    let row_groups: u32 = if use_r4 { rows.div_ceil(4) } else { rows };
    e.set_pipeline(if use_r4 {
        &p.decode4_mixed
    } else {
        &p.decode1_mixed
    });
    for (r, i) in [
        (&w.words, 0),
        (&w.scales, 1),
        (&w.lut_fp16, 2),
        (su_ref, 3),
        (sv_ref, 4),
        (x, 5),
        (y, 6),
        (part_ref, 7),
    ] {
        e.set_buffer(&r.buf, r.off, i);
    }
    e.set_value(&params, 8);
    e.set_buffer(&rates_ref.buf, rates_ref.off, 9);
    e.set_buffer(&offs_ref.buf, offs_ref.off, 10);
    e.dispatch_groups(
        (
            u64::from(w.n >> 7),
            u64::from(split_k),
            u64::from(row_groups),
        ),
        (256, 1, 1),
    );
    if split_k > 1 {
        e.barrier();
        e.set_pipeline(&p.reduce_sv);
        e.set_buffer(&part_ref.buf, part_ref.off, 0);
        e.set_buffer(&sv_ref.buf, sv_ref.off, 1);
        e.set_buffer(&y.buf, y.off, 2);
        e.set_value(&params, 3);
        e.dispatch_groups((u64::from(w.n >> 7), u64::from(rows), 1), (32, 1, 1));
    }
    Ok(())
}

/// The input `su` rotation then the BM=64, BN=128 NAX prefill
/// (tfq5_metal.zig:327 encodePromptNax).
///
/// # Errors
/// A rate or geometry refusal.
#[allow(clippy::too_many_arguments)]
pub fn encode_prompt_nax(
    p: &Pipelines,
    e: &Encoder<'_>,
    w: &Weight,
    x: &Ref,
    x_rot: &Ref,
    y: &Ref,
    rows: u32,
    ldx: u32,
    ldo: u32,
    in_f32: bool,
    out_f32: bool,
) -> Result<(), LaunchError> {
    if w.is_mixed() {
        return encode_prompt_nax_mixed(p, e, w, x, x_rot, y, rows, ldx, ldo, in_f32, out_f32);
    }
    if !crate::tfq5_format::valid_rate_x2(w.rate_x2) {
        return Err(Error::InvalidTfq5Rate.into());
    }
    if rows == 0
        || w.n == 0
        || w.k == 0
        || w.n % 128 != 0
        || w.k % 128 != 0
        || ldx < w.k
        || ldo < w.n
    {
        return Err(Error::InvalidTfq5Geometry.into());
    }
    let idx = (w.rate_x2 - 3) as usize;
    let su_ref = w.su.as_ref().unwrap_or(&w.lut_fp16);
    let sv_ref = w.sv.as_ref().unwrap_or(&w.lut_fp16);
    let params = Params {
        m: rows,
        n: w.n,
        c: w.k,
        ldx,
        ldo,
        rate_x2: w.rate_x2,
        split_k: 1,
        flags: flags_word(w.su.is_some(), w.sv.is_some(), in_f32, out_f32),
    };
    e.set_pipeline(&p.fwht_x);
    e.set_buffer(&x.buf, x.off, 0);
    e.set_buffer(&su_ref.buf, su_ref.off, 1);
    e.set_buffer(&x_rot.buf, x_rot.off, 2);
    e.set_value(&params, 3);
    e.dispatch_groups((u64::from(w.k >> 7), u64::from(rows), 1), (32, 1, 1));
    e.barrier();

    e.set_pipeline(&p.prompt_nax[idx]);
    e.set_buffer(&w.words.buf, w.words.off, 0);
    e.set_buffer(&w.scales.buf, w.scales.off, 1);
    e.set_buffer(&w.lut_fp16.buf, w.lut_fp16.off, 2);
    e.set_buffer(&sv_ref.buf, sv_ref.off, 3);
    e.set_buffer(&x_rot.buf, x_rot.off, 4);
    e.set_buffer(&y.buf, y.off, 5);
    e.set_value(&params, 6);
    e.dispatch_groups(
        (u64::from(w.n >> 7), u64::from(rows.div_ceil(64)), 1),
        (256, 1, 1),
    );
    Ok(())
}

/// The BM=64, BN=128 NAX prefill for a mixed-rate tensor
/// (tfq5_metal.zig:378 encodePromptNaxMixed).
///
/// # Errors
/// A rate or geometry refusal.
#[allow(clippy::too_many_arguments)]
pub fn encode_prompt_nax_mixed(
    p: &Pipelines,
    e: &Encoder<'_>,
    w: &Weight,
    x: &Ref,
    x_rot: &Ref,
    y: &Ref,
    rows: u32,
    ldx: u32,
    ldo: u32,
    in_f32: bool,
    out_f32: bool,
) -> Result<(), LaunchError> {
    let rates_ref = w.rowblk_rates.as_ref().ok_or(Error::InvalidTfq5Rate)?;
    let offs_ref = w.rowblk_word_offs.as_ref().ok_or(Error::InvalidTfq5Rate)?;
    if rows == 0
        || w.n == 0
        || w.k == 0
        || w.n % 128 != 0
        || w.k % 128 != 0
        || ldx < w.k
        || ldo < w.n
    {
        return Err(Error::InvalidTfq5Geometry.into());
    }
    let su_ref = w.su.as_ref().unwrap_or(&w.lut_fp16);
    let sv_ref = w.sv.as_ref().unwrap_or(&w.lut_fp16);
    let params = Params {
        m: rows,
        n: w.n,
        c: w.k,
        ldx,
        ldo,
        rate_x2: 0,
        split_k: 1,
        flags: flags_word(w.su.is_some(), w.sv.is_some(), in_f32, out_f32),
    };
    e.set_pipeline(&p.fwht_x);
    e.set_buffer(&x.buf, x.off, 0);
    e.set_buffer(&su_ref.buf, su_ref.off, 1);
    e.set_buffer(&x_rot.buf, x_rot.off, 2);
    e.set_value(&params, 3);
    e.dispatch_groups((u64::from(w.k >> 7), u64::from(rows), 1), (32, 1, 1));
    e.barrier();

    e.set_pipeline(&p.prompt_nax_mixed);
    e.set_buffer(&w.words.buf, w.words.off, 0);
    e.set_buffer(&w.scales.buf, w.scales.off, 1);
    e.set_buffer(&w.lut_fp16.buf, w.lut_fp16.off, 2);
    e.set_buffer(&sv_ref.buf, sv_ref.off, 3);
    e.set_buffer(&x_rot.buf, x_rot.off, 4);
    e.set_buffer(&y.buf, y.off, 5);
    e.set_value(&params, 6);
    e.set_buffer(&rates_ref.buf, rates_ref.off, 7);
    e.set_buffer(&offs_ref.buf, offs_ref.off, 8);
    e.dispatch_groups(
        (u64::from(w.n >> 7), u64::from(rows.div_ceil(64)), 1),
        (256, 1, 1),
    );
    Ok(())
}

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
        let lib = Library::from_source(device, MOE_SOURCE, CompileOptions::mlx())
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

    /// Upstream's Split-K heuristic walk (tfq5_metal.zig:518).
    #[test]
    fn the_split_k_heuristic_saturates_small_r_projections() {
        assert_eq!(pick_split_k(4096, 14336, 1), 4);
        assert_eq!(pick_split_k(4096, 14336, 4), 4);
        assert_eq!(pick_split_k(8192, 14336, 1), 2);
        // 14336/128 = 112 row blocks x 1 row tile = 112 active < 128, so
        // ceil(128/112) = 2.
        assert_eq!(pick_split_k(14336, 4096, 4), 2);
        // no rows means no work, not a divide by zero
        assert_eq!(pick_split_k(4096, 14336, 0), 1);
    }

    /// The dense parameter record keeps the kernel's 32-byte layout.
    #[test]
    fn the_dense_params_keep_the_kernel_layout() {
        assert_eq!(std::mem::size_of::<Params>(), 32);
    }

    /// The dense source compiles into its twenty-two pipelines on this Mac.
    #[test]
    fn the_dense_pipelines_compile_on_the_gpu() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let p = Pipelines::load(gpu.device()).unwrap();
        assert_eq!(
            (p.decode1.len(), p.decode4.len(), p.prompt_nax.len()),
            (8, 8, 8)
        );
        assert!(p.fwht_x.max_threads() > 0 && p.reduce_sv.max_threads() > 0);
        assert!(p.decode1[3].max_threads() >= 256);
        assert!(p.prompt_nax_mixed.max_threads() >= 256);
    }

    /// One dense decode dispatch runs on the GPU and writes zero for a zero
    /// input (tfq5_metal.zig has only the Split-K test; this walk pins the
    /// launch, the geometry gate and the partials refusal).
    #[test]
    fn the_dense_decode_runs_on_the_gpu() {
        use crate::tfq5_format::{LUT_FP16_BYTES, LUT_FP16_OFFSET, build_canonical_pwv5};
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let p = Pipelines::load(gpu.device()).unwrap();
        let d = gpu.device();
        let table = build_canonical_pwv5();
        let lut = d.buffer_with_data(&table[LUT_FP16_OFFSET..][..LUT_FP16_BYTES]);
        let w = Weight {
            words: Ref {
                buf: d.buffer_with_len(1536 * 4),
                off: 0,
            },
            scales: Ref {
                buf: d.buffer_with_data(&0x3C00u16.to_le_bytes()),
                off: 0,
            },
            lut_fp16: Ref { buf: lut, off: 0 },
            su: None,
            sv: None,
            rowblk_rates: None,
            rowblk_word_offs: None,
            n: 128,
            k: 128,
            rate_x2: 6,
        };
        let wide = Weight {
            words: Ref {
                buf: d.buffer_with_len(3072 * 4),
                off: 0,
            },
            scales: Ref {
                buf: d.buffer_with_len(2),
                off: 0,
            },
            lut_fp16: Ref {
                buf: d.buffer_with_len(LUT_FP16_BYTES),
                off: 0,
            },
            su: None,
            sv: None,
            rowblk_rates: None,
            rowblk_word_offs: None,
            n: 128,
            k: 256,
            rate_x2: 6,
        };
        let x = Ref {
            buf: d.buffer_with_len(128 * 2),
            off: 0,
        };
        let y = Ref {
            buf: d.buffer_with_len(128 * 2),
            off: 0,
        };
        let mut pass = Pass::open(CommandBuffer::from_queue(&gpu.queue()));
        {
            let e = pass.encoder().unwrap();
            encode_decode(&p, &e, &w, &x, &y, None, 1, 128, 128, 0, false, false).unwrap();
            assert_eq!(
                encode_decode(&p, &e, &w, &x, &y, None, 0, 128, 128, 0, false, false),
                Err(LaunchError::Tfq5(Error::InvalidTfq5Geometry))
            );
            assert_eq!(
                encode_decode(&p, &e, &wide, &x, &y, None, 1, 256, 128, 2, false, false),
                Err(LaunchError::MissingPartialsBuffer)
            );
        }
        pass.end();
        let cb = pass.command().clone();
        cb.commit();
        cb.wait();
        assert!(cb.failure().is_none());
        // a zero input through zero words is a zero output
        assert!(y.buf.bytes().iter().all(|b| *b == 0));
    }

    /// One prompt dispatch runs on the GPU (the FWHT rotation then the NAX
    /// prefill), and its geometry gate refuses first. The buffers are
    /// generously sized so an over-read by the 64-row block cannot escape.
    #[test]
    fn the_prompt_launch_runs_on_the_gpu() {
        use crate::tfq5_format::{LUT_FP16_BYTES, LUT_FP16_OFFSET, build_canonical_pwv5};
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let p = Pipelines::load(gpu.device()).unwrap();
        let d = gpu.device();
        let table = build_canonical_pwv5();
        let w = Weight {
            words: Ref {
                buf: d.buffer_with_len(1536 * 4),
                off: 0,
            },
            scales: Ref {
                buf: d.buffer_with_len(2),
                off: 0,
            },
            lut_fp16: Ref {
                buf: d.buffer_with_data(&table[LUT_FP16_OFFSET..][..LUT_FP16_BYTES]),
                off: 0,
            },
            su: None,
            sv: None,
            rowblk_rates: None,
            rowblk_word_offs: None,
            n: 128,
            k: 128,
            rate_x2: 6,
        };
        let x = Ref {
            buf: d.buffer_with_len(64 * 128 * 2),
            off: 0,
        };
        let x_rot = Ref {
            buf: d.buffer_with_len(64 * 128 * 4),
            off: 0,
        };
        let y = Ref {
            buf: d.buffer_with_len(64 * 128 * 2),
            off: 0,
        };
        let mut pass = Pass::open(CommandBuffer::from_queue(&gpu.queue()));
        {
            let e = pass.encoder().unwrap();
            assert_eq!(
                encode_prompt_nax(&p, &e, &w, &x, &x_rot, &y, 0, 128, 128, false, false),
                Err(LaunchError::Tfq5(Error::InvalidTfq5Geometry))
            );
            encode_prompt_nax(&p, &e, &w, &x, &x_rot, &y, 1, 128, 128, false, false).unwrap();
        }
        pass.end();
        let cb = pass.command().clone();
        cb.commit();
        cb.wait_within(5_000).unwrap();
        assert!(cb.failure().is_none());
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

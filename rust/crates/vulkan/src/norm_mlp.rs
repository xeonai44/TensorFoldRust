//! Norm/SwiGLU build with -DUSE_BF16; binary_vec is bf16 by default (no
//! defines); runtime has no CPU fallback.
//!
//! Port of `zig/src/vulkan/norm_mlp.zig` (323 lines), including its five host
//! tests. `NormMlp::init` (GPU pipeline creation) is hardware-only and left
//! unported; the dispatch methods and geometry are ported.

use crate::commands::Commands;
use crate::device::Device;
use crate::dispatch::{self, Error, Pipeline};
use crate::memory::Buffer;
use crate::ops::cast32;
use crate::params::{self, Params};
use crate::tensor::{Kind, View};

/// The compiled shader images NormMlp runs.
///
/// Upstream: `norm_mlp.zig:15  pub const Shaders`.
pub struct Shaders<'a> {
    pub norm_bf16: &'a [u8],
    pub add_bf16: &'a [u8],
    pub add_preserve_bf16: &'a [u8],
    pub swiglu_bf16: &'a [u8],
    pub norm_f32: &'a [u8],
    pub norm_f32_in: &'a [u8],
    pub norm_bf16_in: &'a [u8],
    pub add_f32: &'a [u8],
    pub add_wide_bf16: &'a [u8],
    pub add_bf16_f32: &'a [u8],
    pub swiglu_f32: &'a [u8],
}

const DUMMY_BYTES: u64 = 256;

/// fast_norm.comp's push block ends at `beta`: 17 words.
///
/// Upstream: `norm_mlp.zig:33  const norm_push_bytes`.
pub const NORM_PUSH_BYTES: u32 = 68;
/// binary_vec.comp reads only the first nine words, the cast prefix.
///
/// Upstream: `norm_mlp.zig:35  const add_push_bytes`.
pub const ADD_PUSH_BYTES: u32 = 36;

/// swiglu.comp has its own four-word block.
///
/// Upstream: `norm_mlp.zig:37  const SwigluParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwigluParams {
    pub count: u32,
    pub gate_offset: u32,
    pub up_offset: u32,
    pub materialize: u32,
}

/// Upstream: `norm_mlp.zig:38  const swiglu_push_bytes`.
pub const SWIGLU_PUSH_BYTES: u32 = 16;

const _: () = {
    assert!(std::mem::offset_of!(Params, beta) + 4 == NORM_PUSH_BYTES as usize);
    assert!(ADD_PUSH_BYTES == params::CAST_PUSH_BYTES);
    assert!(std::mem::size_of::<SwigluParams>() == SWIGLU_PUSH_BYTES as usize);
};

fn groups(count: u64, local: u32, max_x: u32) -> Result<[u32; 3], Error> {
    let n = u32::try_from((count + u64::from(local) - 1) / u64::from(local))
        .map_err(|_| Error::TooLarge)?;
    Ok([n.min(max_x), 1, 1])
}

/// The rmsNorm kind combinations: gains stay bf16 in all four.
///
/// Upstream: `norm_mlp.zig:53  pub const NormVariant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormVariant {
    Bf16,
    F32,
    F32In,
    Bf16In,
}

/// (out, x, gamma) kinds -> norm pipeline, or Invalid; pure and host-tested.
///
/// Upstream: `norm_mlp.zig:56  pub fn normVariant`.
pub fn norm_variant(out: View, x: View, gamma: View) -> Result<NormVariant, Error> {
    if gamma.kind != Kind::Bf16 {
        return Err(Error::Invalid);
    }
    match (x.kind, out.kind) {
        (Kind::Bf16, Kind::Bf16) => Ok(NormVariant::Bf16),
        (Kind::F32, Kind::F32) => Ok(NormVariant::F32),
        (Kind::F32, Kind::Bf16) => Ok(NormVariant::F32In),
        (Kind::Bf16, Kind::F32) => Ok(NormVariant::Bf16In),
        _ => Err(Error::Invalid),
    }
}

/// The residual add kind combinations: bf16 h+r, f32 h+r, and the two mixed
/// transitions.
///
/// Upstream: `norm_mlp.zig:69  pub const AddVariant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddVariant {
    Bf16,
    F32,
    WideBf16,
    WideF32,
}

/// (out, a, b) kinds -> add pipeline, or Invalid; pure and host-tested.
///
/// Upstream: `norm_mlp.zig:72  pub fn addVariant`.
pub fn add_variant(out: View, a: View, b: View) -> Result<AddVariant, Error> {
    if out.elements != a.elements || a.elements != b.elements {
        return Err(Error::Invalid);
    }
    match (a.kind, b.kind, out.kind) {
        (Kind::Bf16, Kind::Bf16, Kind::Bf16) => Ok(AddVariant::Bf16),
        (Kind::F32, Kind::F32, Kind::F32) => Ok(AddVariant::F32),
        (Kind::F32, Kind::Bf16, Kind::Bf16) => Ok(AddVariant::WideBf16),
        (Kind::Bf16, Kind::F32, Kind::F32) => Ok(AddVariant::WideF32),
        _ => Err(Error::Invalid),
    }
}

/// SwiGLU takes all-bf16 or all-f32 operands; mixed kinds refuse.
///
/// Upstream: `norm_mlp.zig:81  pub fn swigluVariant`.
pub fn swiglu_variant(out: View, gate: View, up: View) -> Result<Kind, Error> {
    if out.elements != gate.elements || gate.elements != up.elements {
        return Err(Error::Invalid);
    }
    if out.kind != gate.kind || gate.kind != up.kind {
        return Err(Error::Invalid);
    }
    if out.kind != Kind::Bf16 && out.kind != Kind::F32 {
        return Err(Error::Invalid);
    }
    Ok(out.kind)
}

/// The norm/add/SwiGLU pipeline set.
///
/// Upstream: `norm_mlp.zig:89  pub const NormMlp`.
pub struct NormMlp {
    pub dev: *const Device,
    pub norm_bf16: Pipeline,
    pub add_bf16: Pipeline,
    pub swiglu_bf16: Pipeline,
    pub norm_f32: Pipeline,
    pub norm_f32_in: Pipeline,
    pub norm_bf16_in: Pipeline,
    pub add_f32: Pipeline,
    pub add_wide_bf16: Pipeline,
    pub add_wide_f32: Pipeline,
    pub swiglu_f32: Pipeline,
    /// Dummy bindings cover unused fast_norm bias 2 and unmaterialized SwiGLU
    /// sigmoid/silu 3,4.
    pub dummy: Buffer,
}

impl NormMlp {
    /// Destroys the pipelines and the dummy; call only after the last
    /// submission using them returned success.
    ///
    /// Upstream: `norm_mlp.zig:160  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.norm_bf16.deinit();
        self.add_bf16.deinit();
        self.swiglu_bf16.deinit();
        self.norm_f32.deinit();
        self.norm_f32_in.deinit();
        self.norm_bf16_in.deinit();
        self.add_f32.deinit();
        self.add_wide_bf16.deinit();
        self.add_wide_f32.deinit();
        self.swiglu_f32.deinit();
        self.dummy.deinit();
    }

    fn dummy_binding(&self) -> dispatch::Binding {
        dispatch::Binding {
            buffer: &self.dummy as *const Buffer,
            offset: 0,
            len: DUMMY_BYTES,
        }
    }

    fn norm_pipeline(&mut self, variant: NormVariant) -> &mut Pipeline {
        match variant {
            NormVariant::Bf16 => &mut self.norm_bf16,
            NormVariant::F32 => &mut self.norm_f32,
            NormVariant::F32In => &mut self.norm_f32_in,
            NormVariant::Bf16In => &mut self.norm_bf16_in,
        }
    }

    /// RMSNorm of each row of x with gamma; the variant follows the bf16 or
    /// f32 views.
    ///
    /// Upstream: `norm_mlp.zig:185  pub fn rmsNorm`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &mut self,
        cmds: &mut Commands,
        out: View,
        x: View,
        gamma: View,
        rows: u64,
        width: u64,
        eps: f32,
        timeout_ns: u64,
    ) -> Result<(), Error> {
        let variant = norm_variant(out, x, gamma)?;
        let plan = norm_plan(x.elements, out.elements, gamma.elements, rows, width, eps)?;
        // grid-stride row loop: a group count past the device limit still
        // covers every row
        // SAFETY: the device pointer is live for the pipeline's life.
        let dev = unsafe { &*self.dev };
        let g = groups(
            u64::from(plan.rows),
            1,
            dev.properties.limits.max_compute_work_group_count[0],
        )?;
        let dummy = self.dummy_binding();
        let bindings = [x.bind(), gamma.bind(), dummy, out.bind()];
        let pipe = self.norm_pipeline(variant);
        pipe.bind(&bindings)?;
        let p = Params {
            count: plan.count,
            lhs_size: plan.width, // not 1: the row-gamma read, per column
            reduce_size: plan.width,
            output_size: plan.rows,
            alpha: eps,
            ..Default::default()
        };
        // SAFETY: Params is repr(C) and the fast_norm prefix is 68 bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&p as *const Params).cast::<u8>(),
                NORM_PUSH_BYTES as usize,
            )
        };
        pipe.run(cmds, bytes, g, timeout_ns)
    }

    fn add_pipeline(&mut self, variant: AddVariant) -> &mut Pipeline {
        match variant {
            AddVariant::Bf16 => &mut self.add_bf16,
            AddVariant::F32 => &mut self.add_f32,
            AddVariant::WideBf16 => &mut self.add_wide_bf16,
            AddVariant::WideF32 => &mut self.add_wide_f32,
        }
    }

    /// Add is out-of-place; binary_vec loads 4 elements per run, so count must
    /// be %4==0 and views 16-byte aligned.
    ///
    /// Upstream: `norm_mlp.zig:209  pub fn add`.
    pub fn add(
        &mut self,
        cmds: &mut Commands,
        out: View,
        a: View,
        b: View,
        timeout_ns: u64,
    ) -> Result<(), Error> {
        let variant = add_variant(out, a, b)?;
        vec4_views_guard(&[out, a, b])?;
        let bindings = [a.bind(), b.bind(), out.bind()];
        // SAFETY: the device pointer is live for the pipeline's life.
        let max_x = unsafe { &*self.dev }
            .properties
            .limits
            .max_compute_work_group_count[0];
        let pipe = self.add_pipeline(variant);
        pipe.bind(&bindings)?;
        let p = Params {
            count: out.elem_count32()?,
            operation: 0, // add
            lhs_size: a.elem_count32()?,
            rhs_size: b.elem_count32()?,
            ..Default::default()
        };
        // SAFETY: Params is repr(C); binary_vec reads the cast prefix (36 bytes).
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&p as *const Params).cast::<u8>(),
                ADD_PUSH_BYTES as usize,
            )
        };
        let g = groups(u64::from(p.count), pipe.local[0], max_x)?;
        pipe.run(cmds, bytes, g, timeout_ns)
    }

    /// SwiGLU is 4-wide, out-of-place; bindings 3/4 materialize=0;
    /// ORACLE_QWEN35 rounds once, MLX fused_chain 3 times.
    ///
    /// Upstream: `norm_mlp.zig:228  pub fn swiglu`.
    pub fn swiglu(
        &mut self,
        cmds: &mut Commands,
        out: View,
        gate: View,
        up: View,
        timeout_ns: u64,
    ) -> Result<(), Error> {
        let kind = swiglu_variant(out, gate, up)?;
        vec4_views_guard(&[out, gate, up])?;
        let dummy = self.dummy_binding();
        let bindings = [gate.bind(), up.bind(), out.bind(), dummy, dummy];
        // SAFETY: the device pointer is live for the pipeline's life.
        let max_x = unsafe { &*self.dev }
            .properties
            .limits
            .max_compute_work_group_count[0];
        let pipe = if kind == Kind::F32 {
            &mut self.swiglu_f32
        } else {
            &mut self.swiglu_bf16
        };
        pipe.bind(&bindings)?;
        let p = SwigluParams {
            count: out.elem_count32()?,
            ..Default::default()
        };
        // SAFETY: SwigluParams is repr(C), four words.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&p as *const SwigluParams).cast::<u8>(),
                SWIGLU_PUSH_BYTES as usize,
            )
        };
        let g = groups(u64::from(p.count), pipe.local[0], max_x)?;
        pipe.run(cmds, bytes, g, timeout_ns)
    }
}

/// Refuses ragged element counts before 4-wide dispatch.
///
/// Upstream: `norm_mlp.zig:252  fn vec4Guard`.
pub fn vec4_guard(elements: u64) -> Result<(), Error> {
    if elements % 4 != 0 {
        return Err(Error::Invalid);
    }
    Ok(())
}

/// Refuses ragged counts and non-16-byte-aligned views before 4-wide add or
/// SwiGLU dispatch.
///
/// Upstream: `norm_mlp.zig:256  pub fn vec4ViewsGuard`.
pub fn vec4_views_guard(views: &[View]) -> Result<(), Error> {
    for v in views {
        vec4_guard(v.elements)?;
        if v.byte_offset % 16 != 0 {
            return Err(Error::Misaligned);
        }
    }
    Ok(())
}

/// The RMSNorm's derived geometry.
///
/// Upstream: `norm_mlp.zig:267  pub const NormPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormPlan {
    pub rows: u32,
    pub width: u32,
    pub count: u32,
}

/// The RMSNorm's derived geometry, or the named reason it cannot run; pure
/// and host-tested.
///
/// Upstream: `norm_mlp.zig:269  pub fn normPlan`.
pub fn norm_plan(
    x_elements: u64,
    out_elements: u64,
    gamma_elements: u64,
    rows: u64,
    width: u64,
    eps: f32,
) -> Result<NormPlan, Error> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Error::Invalid);
    }
    if rows == 0 || width == 0 {
        return Err(Error::Invalid);
    }
    let total = rows.checked_mul(width).ok_or(Error::TooLarge)?;
    if x_elements != total || out_elements != total {
        return Err(Error::Invalid);
    }
    // A one-element bf16 gamma cannot pass View.init's word-padding rule, so
    // no scalar form.
    if gamma_elements != width {
        return Err(Error::Invalid);
    }
    Ok(NormPlan {
        rows: cast32(rows)?,
        width: cast32(width)?,
        count: cast32(total)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::memory::{Buffer, Kind as BufferKind};

    fn fake_buffer(dev: &Device, len: u64) -> Buffer {
        Buffer {
            dev: dev as *const Device,
            handle: std::ptr::null_mut(),
            memory: std::ptr::null_mut(),
            len,
            kind: BufferKind::Device,
            mapped: None,
            coherent: false,
        }
    }

    fn view(buf: &Buffer, kind: Kind, offset: u64, elements: u64) -> View {
        View::init(buf, kind, offset, elements).expect("view")
    }

    /// Mirrors norm_mlp.zig:261: normVariant maps the four combinations and
    /// refuses mixed or foreign gains.
    #[test]
    fn normvariant_maps_the_four_combinations_and_refuses_mixed_or_foreign_gains() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 1 << 16);
        let bf = view(&buf, Kind::Bf16, 0, 64);
        let f3 = view(&buf, Kind::F32, 256, 64);
        let gain = view(&buf, Kind::Bf16, 1024, 8);
        assert_eq!(norm_variant(bf, bf, gain), Ok(NormVariant::Bf16));
        assert_eq!(norm_variant(f3, f3, gain), Ok(NormVariant::F32));
        assert_eq!(norm_variant(bf, f3, gain), Ok(NormVariant::F32In));
        assert_eq!(norm_variant(f3, bf, gain), Ok(NormVariant::Bf16In));
        assert_eq!(norm_variant(bf, bf, f3), Err(Error::Invalid)); // a f32 gain is never accepted
        assert_eq!(
            norm_variant(f3, view(&buf, Kind::U16, 0, 64), gain),
            Err(Error::Invalid)
        );
    }

    /// Mirrors norm_mlp.zig:274: addVariant maps the four combinations and
    /// refuses mixed kinds.
    #[test]
    fn addvariant_maps_the_four_combinations_and_refuses_mixed_kinds() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 1 << 16);
        let bf = view(&buf, Kind::Bf16, 0, 64);
        let f3 = view(&buf, Kind::F32, 256, 64);
        assert_eq!(add_variant(bf, bf, bf), Ok(AddVariant::Bf16));
        assert_eq!(add_variant(f3, f3, f3), Ok(AddVariant::F32));
        assert_eq!(add_variant(bf, f3, bf), Ok(AddVariant::WideBf16));
        assert_eq!(add_variant(f3, bf, f3), Ok(AddVariant::WideF32));
        assert_eq!(add_variant(f3, bf, bf), Err(Error::Invalid)); // bf16 stream under an f32 output
        assert_eq!(add_variant(bf, bf, f3), Err(Error::Invalid));
        assert_eq!(add_variant(bf, f3, f3), Err(Error::Invalid));
        assert_eq!(
            add_variant(bf, bf, view(&buf, Kind::Bf16, 512, 32)),
            Err(Error::Invalid)
        ); // torn shapes
    }

    /// Mirrors norm_mlp.zig:288: swigluVariant takes all-bf16 or all-f32 and
    /// refuses the rest.
    #[test]
    fn swigluvariant_takes_all_bf16_or_all_f32_and_refuses_the_rest() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 1 << 16);
        let bf = view(&buf, Kind::Bf16, 0, 64);
        let f3 = view(&buf, Kind::F32, 256, 64);
        assert_eq!(swiglu_variant(bf, bf, bf), Ok(Kind::Bf16));
        assert_eq!(swiglu_variant(f3, f3, f3), Ok(Kind::F32));
        assert_eq!(swiglu_variant(f3, bf, bf), Err(Error::Invalid));
        assert_eq!(swiglu_variant(bf, f3, f3), Err(Error::Invalid));
        assert_eq!(swiglu_variant(bf, bf, f3), Err(Error::Invalid));
        assert_eq!(
            swiglu_variant(view(&buf, Kind::U16, 0, 64), bf, bf),
            Err(Error::Invalid)
        );
    }

    /// Mirrors norm_mlp.zig:300: normPlan derives the geometry and refuses
    /// torn rows, wrong gamma, bad eps and overflow.
    #[test]
    fn normplan_derives_the_geometry_and_refuses_torn_rows_wrong_gamma_bad_eps_and_overflow() {
        let plan = norm_plan(4 * 8, 4 * 8, 8, 4, 8, 1e-6).expect("plan");
        assert_eq!(plan.rows, 4);
        assert_eq!(plan.width, 8);
        assert_eq!(plan.count, 32);
        assert_eq!(
            norm_plan(4 * 8, 4 * 8 + 1, 8, 4, 8, 1e-6),
            Err(Error::Invalid)
        );
        assert_eq!(norm_plan(4 * 8, 4 * 8, 7, 4, 8, 1e-6), Err(Error::Invalid));
        assert_eq!(norm_plan(4 * 8, 4 * 8, 8, 4, 8, 0.0), Err(Error::Invalid));
        assert_eq!(
            norm_plan(4 * 8, 4 * 8, 8, 4, 8, f32::INFINITY),
            Err(Error::Invalid)
        );
        assert_eq!(norm_plan(0, 0, 8, 0, 8, 1e-6), Err(Error::Invalid));
        assert_eq!(
            norm_plan(1 << 32, 1 << 32, 1 << 32, 1, 1 << 32, 1e-6),
            Err(Error::TooLarge)
        ); // width past u32
        assert_eq!(
            norm_plan(1 << 32, 1 << 32, 1 << 16, 1 << 16, 1 << 16, 1e-6),
            Err(Error::TooLarge)
        ); // past u32
    }

    /// Mirrors norm_mlp.zig:314: the four-wide gate refuses ragged element
    /// counts and non-16-byte-aligned views.
    #[test]
    fn the_four_wide_gate_refuses_ragged_element_counts_and_non_16_byte_aligned_views() {
        assert_eq!(vec4_guard(6), Err(Error::Invalid));
        assert!(vec4_guard(8).is_ok());
        let dev = Device::default();
        let buf = fake_buffer(&dev, 1024);
        let aligned = view(&buf, Kind::Bf16, 16, 8);
        assert!(vec4_views_guard(&[aligned, view(&buf, Kind::F32, 32, 8)]).is_ok());
        assert_eq!(
            vec4_views_guard(&[aligned, view(&buf, Kind::Bf16, 4, 8)]),
            Err(Error::Misaligned)
        );
        assert_eq!(
            vec4_views_guard(&[aligned, view(&buf, Kind::F32, 8, 8)]),
            Err(Error::Misaligned)
        );
        assert_eq!(
            vec4_views_guard(&[view(&buf, Kind::Bf16, 16, 6)]),
            Err(Error::Invalid)
        );
    }
}

//! Vulkan Gated DeltaNet host variants, fixed model geometry and f64 gate reference.
//!
//! Port of the host-portable part of `zig/src/vulkan/gdn.zig` (561 lines): the
//! `Model` constants, `wantSplitOutputs`, `splitVariant`, `gatedNormVariant`,
//! `refuseOverlap` and `gateReferenceF64`, with the three host variant walks at
//! gdn.zig:471-529. The `Gdn` pipeline owner, `init`/`deinit`, kernel recording,
//! the embedded-shader mask walks and the geometry plans of `gdn_plan.zig`
//! (concurrent unmerged tranche) are not duplicated here.

use crate::dispatch;
use crate::tensor::{Kind, View};

/// Upstream: `gdn.zig:13  const Error = dispatch.Error`.
pub type Error = dispatch::Error;

/// The fixed Qwen3.5 linear-layer geometry these primitives serve.
///
/// Upstream: `gdn.zig:16  pub const Model`.
pub struct Model;

impl Model {
    pub const LINEAR_LAYERS: usize = 18;
    pub const HEADS: usize = 16;
    pub const HEAD_DIM: usize = 128;
    pub const TAPS: usize = 4;
    pub const CONV_CHANNELS: usize = 6144;
    pub const CONV_STATE_ROWS: usize = Self::TAPS - 1;
    pub const LINEAR_DIM: usize = Self::HEADS * Self::HEAD_DIM; // 2048
    pub const STATE_ELEMENTS: usize = Self::HEADS * Self::HEAD_DIM * Self::HEAD_DIM; // 262144 f32
}

const _: () = {
    assert!(
        Model::CONV_CHANNELS == 2 * Model::HEADS * Model::HEAD_DIM + Model::HEADS * Model::HEAD_DIM
    );
};

/// qk l2 norm epsilon term, as the Metal oracle writes it: 1e-6 / DK.
pub const QK_NORM_EPS: f32 = 1e-6 / Model::HEAD_DIM as f32;
/// Upstream: `gdn.zig:27  const dummy_bytes`.
pub const DUMMY_BYTES: u64 = 256;
/// Upstream: `gdn.zig:75  const decode_raw_gates`.
pub const DECODE_RAW_GATES: u32 = 8;
/// Upstream: `gdn.zig:76  const decode_f32_alog`.
pub const DECODE_F32_ALOG: u32 = 512;
/// Upstream: `gdn.zig:78  const scan_flags`.
pub const SCAN_FLAGS: u32 = 4;
/// Upstream: `gdn.zig:79  const out_flags`.
pub const OUT_FLAGS: u32 = 4 | 8;
/// Upstream: `gdn.zig:81  const conv_decode_flags`.
pub const CONV_DECODE_FLAGS: u32 = 0;

/// Standalone and composite split outputs are bf16 soa/beta and f32 g (narrow) or f32
/// soa/beta/g (wide).
///
/// Upstream: `gdn.zig:98  pub fn wantSplitOutputs`.
pub fn want_split_outputs(out_soa: &View, g_out: &View, beta_out: &View) -> Result<(), Error> {
    if out_soa.kind != Kind::Bf16 && out_soa.kind != Kind::F32 {
        return Err(Error::Invalid);
    }
    if beta_out.kind != out_soa.kind {
        return Err(Error::Invalid);
    }
    want_f32(&[g_out])
}

fn want_f32(views: &[&View]) -> Result<(), Error> {
    for v in views {
        if v.kind != Kind::F32 {
            return Err(Error::Invalid);
        }
    }
    Ok(())
}

/// The split's activation kinds: conv_out and out_soa share bf16 (narrow) or f32
/// (wide layers).
///
/// Upstream: `gdn.zig:111  pub const SplitVariant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitVariant {
    Bf16,
    F32,
}

/// Upstream: `gdn.zig:114  pub fn splitVariant`.
pub fn split_variant(conv_out: &View, out_soa: &View) -> Result<SplitVariant, Error> {
    if conv_out.kind != out_soa.kind {
        return Err(Error::Invalid);
    }
    if conv_out.kind != Kind::Bf16 && conv_out.kind != Kind::F32 {
        return Err(Error::Invalid);
    }
    Ok(if conv_out.kind == Kind::F32 {
        SplitVariant::F32
    } else {
        SplitVariant::Bf16
    })
}

/// The gated norm's kinds: bf16 everywhere, or f32 y/z/out over a bf16 weight.
///
/// Upstream: `gdn.zig:125  pub const GatedNormVariant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatedNormVariant {
    Bf16,
    F32,
}

/// Upstream: `gdn.zig:128  pub fn gatedNormVariant`.
pub fn gated_norm_variant(
    out: &View,
    y: &View,
    z: &View,
    weight: &View,
) -> Result<GatedNormVariant, Error> {
    if weight.kind != Kind::Bf16 {
        return Err(Error::Invalid);
    }
    if out.kind != y.kind || y.kind != z.kind {
        return Err(Error::Invalid);
    }
    if out.kind != Kind::Bf16 && out.kind != Kind::F32 {
        return Err(Error::Invalid);
    }
    Ok(if out.kind == Kind::F32 {
        GatedNormVariant::F32
    } else {
        GatedNormVariant::Bf16
    })
}

/// Reject cross-dispatch read/write overlap.
///
/// Upstream: `gdn.zig:139  fn refuseOverlap`.
pub fn refuse_overlap(writes: &[&View], reads: &[&View]) -> Result<(), Error> {
    for w in writes {
        for r in reads {
            if w.overlaps(r) {
                return Err(Error::Aliased);
            }
        }
    }
    Ok(())
}

/// Independent f64 reference for split/decode gates; host assertions only, never a
/// tensor fallback.
///
/// Upstream: `gdn.zig:399  pub const GateF64`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateF64 {
    pub g: f64,
    pub beta: f64,
}

/// Upstream: `gdn.zig:402  pub fn gateReferenceF64`.
pub fn gate_reference_f64(a: f64, b: f64, a_log: f64, dt: f64) -> GateF64 {
    let s = a + dt;
    let sp = s.max(0.0) + (-s.abs()).exp().ln_1p();
    GateF64 {
        g: (-(a_log.exp() * sp)).exp(),
        beta: 1.0 / (1.0 + (-b).exp()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::memory::{Buffer, Kind as BufferKind};

    fn buffer(dev: &Device) -> Buffer {
        let words: u64 = 4096;
        Buffer {
            dev: dev as *const Device,
            handle: std::ptr::null_mut(),
            memory: std::ptr::null_mut(),
            len: words * 4,
            kind: BufferKind::Device,
            mapped: None,
            coherent: false,
        }
    }

    /// Mirrors gdn.zig:471 "splitVariant and gatedNormVariant accept only the narrow and wide combinations".
    #[test]
    fn split_variant_and_gated_norm_variant_accept_only_the_narrow_and_wide_combinations() {
        let dev = Device::default();
        let buf = buffer(&dev);
        let words: u64 = 4096;
        let bf = View::init(&buf, Kind::Bf16, 0, words / 2).unwrap();
        let f3 = View::init(&buf, Kind::F32, 0, words / 4).unwrap();
        assert_eq!(split_variant(&bf, &bf), Ok(SplitVariant::Bf16));
        assert_eq!(split_variant(&f3, &f3), Ok(SplitVariant::F32));
        assert_eq!(split_variant(&bf, &f3), Err(Error::Invalid)); // mixed activation kinds
        let u16v = View::init(&buf, Kind::U16, 0, words / 2).unwrap();
        assert_eq!(split_variant(&u16v, &bf), Err(Error::Invalid));
        let gain = View::init(&buf, Kind::Bf16, 256, 8).unwrap();
        assert_eq!(
            gated_norm_variant(&bf, &bf, &bf, &gain),
            Ok(GatedNormVariant::Bf16)
        );
        assert_eq!(
            gated_norm_variant(&f3, &f3, &f3, &gain),
            Ok(GatedNormVariant::F32)
        );
        assert_eq!(gated_norm_variant(&f3, &f3, &f3, &f3), Err(Error::Invalid)); // a f32 weight is never accepted
        assert_eq!(
            gated_norm_variant(&bf, &f3, &bf, &gain),
            Err(Error::Invalid)
        );
        let gain_u16 = View::init(&buf, Kind::U16, 512, 8).unwrap();
        assert_eq!(
            gated_norm_variant(&bf, &bf, &bf, &gain_u16),
            Err(Error::Invalid)
        );
    }

    /// Mirrors gdn.zig:496 "wantSplitOutputs requires bf16 soa/beta and f32 g on real View kinds".
    #[test]
    fn want_split_outputs_requires_bf16_soa_beta_and_f32_g_on_real_view_kinds() {
        // Fake buffers test view kinds/extents only; no device is needed.
        let dev = Device::default();
        let buf = buffer(&dev);
        let words: u64 = 4096;
        let soa = View::init(&buf, Kind::Bf16, 0, words / 2).unwrap();
        let g = View::init(&buf, Kind::F32, 0, words / 4).unwrap();
        let beta = View::init(&buf, Kind::Bf16, 256, words / 2 - 128).unwrap();
        assert_eq!(want_split_outputs(&soa, &g, &beta), Ok(()));
        // a bf16 g_out — the regression this guards — must refuse
        let g_bf16 = View::init(&buf, Kind::Bf16, 0, words / 2).unwrap();
        assert_eq!(
            want_split_outputs(&soa, &g_bf16, &beta),
            Err(Error::Invalid)
        );
        // so does an f32 beta or a u16 soa (u16 has the same extent as bf16, so the refusal is genuinely the kind check)
        let beta_f32 = View::init(&buf, Kind::F32, 0, words / 4).unwrap();
        assert_eq!(want_split_outputs(&soa, &g, &beta_f32), Err(Error::Invalid));
        let soa_u16 = View::init(&buf, Kind::U16, 0, words / 2).unwrap();
        assert_eq!(want_split_outputs(&soa_u16, &g, &beta), Err(Error::Invalid));
        // the wide layers: f32 soa takes an f32 beta (the shader stores floats) and refuses a bf16 one
        let soa_f32 = View::init(&buf, Kind::F32, 0, words / 4).unwrap();
        assert_eq!(want_split_outputs(&soa_f32, &g, &beta_f32), Ok(()));
        assert_eq!(want_split_outputs(&soa_f32, &g, &beta), Err(Error::Invalid));
    }

    /// Mirrors gdn.zig:518 "gateReferenceF64 behaves like exp(-exp(A_log) softplus) and a sigmoid".
    #[test]
    fn gate_reference_f64_behaves_like_softplus_and_a_sigmoid() {
        let g0 = gate_reference_f64(0.0, 0.0, 0.0, 0.0);
        let expect = (-0.0f64.exp() * 1.0f64.ln_1p()).exp();
        assert!((g0.g - expect).abs() < 1e-12);
        assert!((g0.beta - 0.5).abs() < 1e-12);
        // larger a (larger softplus) decays g; larger a_log decays it harder
        let up = gate_reference_f64(2.0, 0.0, 0.0, 0.0);
        assert!(g0.g > up.g && up.g > 0.0 && up.g < 1.0);
        let loud = gate_reference_f64(2.0, 0.0, 2.0, 0.0);
        assert!(loud.g < up.g);
        assert!(gate_reference_f64(0.0, 4.0, 0.0, 0.0).beta > g0.beta);
        assert!(gate_reference_f64(-40.0, 0.0, 0.0, 0.0).g > 0.999); // softplus saturates to 0
    }

    /// Mirrors gdn.zig:531 "the fixed model constants agree with the Metal kernel constexprs".
    #[test]
    fn the_fixed_model_constants_agree_with_the_metal_kernel_constexprs() {
        assert_eq!(Model::HEADS, 16);
        assert_eq!(Model::HEAD_DIM, 128);
        assert_eq!(Model::CONV_CHANNELS, 6144);
        assert_eq!(Model::TAPS, 4);
        assert_eq!(Model::LINEAR_LAYERS, 18);
        assert_eq!(Model::STATE_ELEMENTS, 262144);
        assert_eq!(Model::CONV_STATE_ROWS, 3);
        assert_eq!(Model::LINEAR_DIM, 2048);
        assert_eq!(DUMMY_BYTES, 256);
        assert_eq!(QK_NORM_EPS, 1e-6f32 / 128.0);
    }

    /// Port-added: `refuse_overlap` rejects same-buffer intersections and allows disjoint views.
    #[test]
    fn refuse_overlap_rejects_same_buffer_intersections() {
        let dev = Device::default();
        let buf = buffer(&dev);
        let other = buffer(&dev);
        let a = View::init(&buf, Kind::U32, 0, 16).unwrap();
        let b = View::init(&buf, Kind::U32, 64, 16).unwrap();
        let c = View::init(&buf, Kind::U32, 60, 4).unwrap();
        let d = View::init(&other, Kind::U32, 0, 16).unwrap();
        assert_eq!(refuse_overlap(&[&a], &[&b, &d]), Ok(()));
        assert_eq!(refuse_overlap(&[&a], &[&c]), Err(Error::Aliased));
    }
}

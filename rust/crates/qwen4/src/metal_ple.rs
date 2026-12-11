//! PLE specializes maintained Flash Next bodies, with explicit F32
//! convolution weights and kept row tails.
//!
//! Port of `zig/src/families/qwen4/metal_ple.zig` (112 lines) -- the source
//! half: the two kernel texts and their geometry edits. The `Kernels` struct
//! (pipelines, checked views and the two encodes over a command session)
//! rides the Metal device tranche.

use crate::config::Config;
use crate::hc_layout::{Geometry, HcError};
use crate::metal_control;
use crate::ple_control_source::Control;
use tensorfold_core::weight_only::Range;
use tensorfold_flashnext::geometry_source::{self, HybridGeometrySourceChanged};
use tensorfold_metal::command_session::SessionError;
use tensorfold_metal::{Buffer, CompileOptions, Device, Encoder, Library, Pipeline};

/// The generated kernels' names (metal_ple.zig:7 names).
pub const NAMES: [&str; 2] = ["qwen4_ple_gate", "qwen4_ple_conv"];

const GATE: &str =
    include_str!("../../../kernels/metal/flashnext/q4_ple_gate_6b4b48a5b2338042.metal");
const CONV: &str =
    include_str!("../../../kernels/metal/flashnext/q4_ple_conv_f30f7bbf4be76b4e.metal");

/// Why the PLE source was not produced: the HC geometry's, a moved source
/// boundary's, or the PLE geometry's.
#[derive(Debug, PartialEq, Eq)]
pub enum PleError {
    Hc(HcError),
    Changed,
    Qwen4PleGeometry,
    Qwen4PleContext,
    Qwen4PleBuffer,
    Qwen4PleAlignment,
    Qwen4PleAlias,
    Qwen4PleThreads,
    PleControl(String),
    Session(SessionError),
}

impl std::fmt::Display for PleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PleError::Hc(e) => e.fmt(f),
            PleError::Changed => f.write_str("HybridGeometrySourceChanged"),
            PleError::Qwen4PleGeometry => f.write_str("Qwen4PleGeometry"),
            PleError::Qwen4PleContext => f.write_str("Qwen4PleContext"),
            PleError::Qwen4PleBuffer => f.write_str("Qwen4PleBuffer"),
            PleError::Qwen4PleAlignment => f.write_str("Qwen4PleAlignment"),
            PleError::Qwen4PleAlias => f.write_str("Qwen4PleAlias"),
            PleError::Qwen4PleThreads => f.write_str("Qwen4PleThreads"),
            PleError::PleControl(e) => f.write_str(e),
            PleError::Session(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for PleError {}

impl From<HcError> for PleError {
    fn from(e: HcError) -> Self {
        PleError::Hc(e)
    }
}

impl From<HybridGeometrySourceChanged> for PleError {
    fn from(_: HybridGeometrySourceChanged) -> Self {
        PleError::Changed
    }
}

impl From<SessionError> for PleError {
    fn from(e: SessionError) -> Self {
        PleError::Session(e)
    }
}

/// The session operations the two PLE launches use (upstream's `session:
/// anytype`): the device, a compute encoder and buffer copies.
pub trait Session {
    fn device(&self) -> &Device;
    /// Encode `f` into the session's compute pass.
    fn with_encoder(&mut self, f: &mut dyn FnMut(&Encoder<'_>)) -> Result<(), PleError>;
    /// Copy `n` bytes between two buffers on the session's queue.
    fn copy(
        &mut self,
        to: &Buffer,
        to_offset: usize,
        from: &Buffer,
        from_offset: usize,
        n: usize,
    ) -> Result<(), PleError>;
}

impl Session for crate::metal_exlr8::MetalExlr8 {
    fn device(&self) -> &Device {
        &self.device
    }

    fn with_encoder(&mut self, f: &mut dyn FnMut(&Encoder<'_>)) -> Result<(), PleError> {
        crate::metal_exlr8::MetalExlr8::with_encoder(self, |e| f(e)).map_err(PleError::Session)
    }

    fn copy(
        &mut self,
        to: &Buffer,
        to_offset: usize,
        from: &Buffer,
        from_offset: usize,
        n: usize,
    ) -> Result<(), PleError> {
        crate::metal_exlr8::MetalExlr8::copy(self, to, to_offset, from, from_offset, n)
            .map_err(PleError::Session)
    }
}

/// One bound PLE buffer (metal_ple.zig:36 View).
#[derive(Clone)]
pub struct View {
    pub buffer: Buffer,
    pub offset: usize,
    pub len: usize,
}

/// The two PLE pipelines (metal_ple.zig:33 Kernels).
pub struct Kernels<'a> {
    device: Device,
    config: &'a Config,
    pipes: Vec<Pipeline>,
    control: Control,
}

impl<'a> Kernels<'a> {
    /// The production kernels for `c` (metal_ple.zig:42 load).
    ///
    /// # Errors
    /// The source's, the control pack's, a compile's, or the thread bound.
    pub fn load(device: &Device, c: &'a Config) -> Result<Kernels<'a>, PleError> {
        Kernels::load_control(device, c, Control::Production)
    }

    /// The kernels with `control`'s planted faults (metal_ple.zig:45
    /// loadControl).
    ///
    /// # Errors
    /// The source's, the control pack's, a compile's, or the thread bound.
    pub fn load_control(
        device: &Device,
        c: &'a Config,
        control: Control,
    ) -> Result<Kernels<'a>, PleError> {
        let production = source(c)?;
        let text = crate::ple_control_source::metal(&production, control)
            .map_err(|e| PleError::PleControl(e.to_string()))?;
        let lib = Library::from_source(device, &text, CompileOptions::mlx())
            .map_err(|_| PleError::Qwen4PleGeometry)?;
        let mut pipes = Vec::with_capacity(NAMES.len());
        for name in NAMES {
            let pipe = lib
                .pipeline(device, name, false)
                .map_err(|_| PleError::Qwen4PleGeometry)?;
            if pipe.max_threads() < 256 || pipe.simd_width() != 32 {
                return Err(PleError::Qwen4PleThreads);
            }
            pipes.push(pipe);
        }
        Ok(Kernels {
            device: device.clone(),
            config: c,
            pipes,
            control,
        })
    }

    /// The production encode (metal_ple.zig:66 encode).
    ///
    /// # Errors
    /// A geometry, binding or session refusal.
    pub fn encode(
        &self,
        session: &mut dyn Session,
        rows: usize,
        v: &[View; 11],
        tail_stride: usize,
    ) -> Result<(), PleError> {
        self.test_encode(session, rows, v, tail_stride, 0)
    }

    /// One control's encode, the eleven views checked first
    /// (metal_ple.zig:69 testEncode).
    ///
    /// # Errors
    /// A geometry, binding or session refusal.
    pub fn test_encode(
        &self,
        session: &mut dyn Session,
        rows: usize,
        v: &[View; 11],
        tail_stride: usize,
        repeat: u32,
    ) -> Result<(), PleError> {
        let c = self.config;
        let wide = c.wide();
        if rows == 0 || rows > 128 || rows * wide > i32::MAX as usize || tail_stride % 16 != 0 {
            return Err(PleError::Qwen4PleGeometry);
        }
        let tail = (c.ple_conv - 1) * c.ngram * wide * 2;
        let needs = [
            rows * (wide + c.hidden) * 2,
            rows * wide * 2,
            wide * 4,
            wide * 4,
            wide * 4,
            rows * wide * 2,
            rows * wide * 2,
            tail + rows * wide * 2,
            wide * c.ple_conv * 4,
            tail,
            (rows - 1) * tail_stride + tail,
        ];
        if !session.device().same(&self.device) {
            return Err(PleError::Qwen4PleContext);
        }
        let mut ranges = [Range { address: 0, len: 0 }; 11];
        for (i, (view, n)) in v.iter().zip(needs).enumerate() {
            if !view.buffer.device().same(&self.device) {
                return Err(PleError::Qwen4PleContext);
            }
            if view.offset > view.buffer.len
                || view.len > view.buffer.len - view.offset
                || view.len < n
            {
                return Err(PleError::Qwen4PleBuffer);
            }
            let address = (view.buffer.gpu_address() as usize)
                .checked_add(view.offset)
                .ok_or(PleError::Qwen4PleBuffer)?;
            let alignment = if (2..=4).contains(&i) || i == 8 { 4 } else { 2 };
            if address == 0 || address % alignment != 0 {
                return Err(PleError::Qwen4PleAlignment);
            }
            address
                .checked_add(view.len)
                .ok_or(PleError::Qwen4PleBuffer)?;
            ranges[i] = Range {
                address,
                len: view.len,
            };
        }
        for i in [5usize, 6, 7, 10] {
            for j in 0..11 {
                if i == j {
                    continue;
                }
                let x = ranges[i];
                let y = ranges[j];
                let overlap = if x.address <= y.address {
                    y.address - x.address < x.len
                } else {
                    x.address - y.address < y.len
                };
                if overlap {
                    return Err(PleError::Qwen4PleAlias);
                }
            }
        }
        let mut gate = |e: &Encoder<'_>| {
            e.set_pipeline(&self.pipes[0]);
            if self.control == Control::Repeat {
                metal_control_bind(e, repeat);
            }
            for (i, view) in v[..5].iter().enumerate() {
                e.set_buffer(&view.buffer, view.offset, i);
            }
            e.set_bytes(5, &c.eps.to_ne_bytes());
            e.set_buffer(&v[5].buffer, v[5].offset, 6);
            e.set_buffer(&v[6].buffer, v[6].offset, 7);
            e.dispatch_groups((c.streams as u64, rows as u64, 1), (256, 1, 1));
            e.barrier();
        };
        session.with_encoder(&mut gate)?;
        session.copy(&v[7].buffer, v[7].offset, &v[9].buffer, v[9].offset, tail)?;
        session.copy(
            &v[7].buffer,
            v[7].offset + tail,
            &v[6].buffer,
            v[6].offset,
            rows * wide * 2,
        )?;
        let mut conv = |e: &Encoder<'_>| {
            e.set_pipeline(&self.pipes[1]);
            if self.control == Control::Repeat {
                metal_control_bind(e, repeat);
            }
            for (i, view) in [&v[7], &v[8], &v[5], &v[1], &v[1]].into_iter().enumerate() {
                e.set_buffer(&view.buffer, view.offset, i);
            }
            e.dispatch((wide as u64, rows as u64, 1), (256, 1, 1));
            e.barrier();
        };
        session.with_encoder(&mut conv)?;
        for r in 0..rows {
            session.copy(
                &v[10].buffer,
                v[10].offset + r * tail_stride,
                &v[7].buffer,
                v[7].offset + (r + 1) * wide * 2,
                tail,
            )?;
        }
        Ok(())
    }
}

/// Bind the repeat control into the encoder's shared slot.
fn metal_control_bind<E: metal_control::SetBytes>(e: &E, repeat: u32) {
    metal_control::bind(e, repeat);
}

/// The two kernels' generated source for `c`
/// (metal_ple.zig:8 source).
///
/// # Errors
/// A geometry refusal or a moved source boundary.
pub fn source(c: &Config) -> Result<String, PleError> {
    from(c, GATE, CONV)
}

/// The source over caller-supplied kernel texts (metal_ple.zig:11 from).
///
/// # Errors
/// A geometry refusal or a moved source boundary.
pub fn from(c: &Config, original: &str, conv: &str) -> Result<String, PleError> {
    Geometry {
        hidden: c.hidden,
        streams: c.streams,
    }
    .validate()?;
    if c.ple_conv < 1 || c.ngram < 2 {
        return Err(PleError::Qwen4PleGeometry);
    }
    const OLD_GATE: &str = "custom_kernel_q4_ple_gate_6b4b48a5b2338042_bfloat16_t_bfloat16_t_float_float_float_floatc_bfloat16_t_bfloat16_t";
    const OLD_CONV: &str = "custom_kernel_q4_ple_conv_f30f7bbf4be76b4e_bfloat16_t_float_bfloat16_t_bfloat16_t_bfloat16_t";
    let mut gate = geometry_source::once(
        &geometry_source::reserved_function(original, OLD_GATE, "[[kernel]]", 256)?,
        OLD_GATE,
        NAMES[0],
    )?;
    let mut body = geometry_source::once(
        &geometry_source::reserved_function(conv, OLD_CONV, "[[kernel]]", 256)?,
        OLD_CONV,
        NAMES[1],
    )?;
    for (before, after) in [
        (
            "constexpr int S = 4;",
            format!("constexpr int S = {};", c.streams),
        ),
        (
            "constexpr int D = 2560;",
            format!("constexpr int D = {};", c.hidden),
        ),
    ] {
        gate = geometry_source::once(&gate, before, &after)?;
        body = geometry_source::once(&body, before, &after)?;
    }
    body = geometry_source::once(
        &body,
        "constexpr int TAPS = 4;",
        &format!("constexpr int TAPS = {};", c.ple_conv),
    )?;
    body = geometry_source::once(
        &body,
        "constexpr int DIL = 3;",
        &format!("constexpr int DIL = {};", c.ngram),
    )?;
    gate = geometry_source::once(
        &gate,
        "float(bfloat(gd)) / float(bfloat(metal::precise::sqrt(float(D))))",
        "float(bfloat(gd)) / metal::precise::sqrt(float(D))",
    )?;
    // torch SiLU reads the BF16 convolution result and rounds the activation
    // once.
    body = geometry_source::once(
        &body,
        "float(bfloat(yb * bsig(yb)))",
        "float(bfloat(yb >= 0.0f ? yb / (1.0f + metal::precise::exp(-yb)) : (yb * metal::precise::exp(yb)) / (1.0f + metal::precise::exp(yb))))",
    )?;
    Ok(format!(
        "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n{}\n{}\n{}\n",
        geometry_source::function(original, "inline float bsig(")?,
        gate,
        body
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fields::Problem;

    fn config() -> Config {
        let mut c = crate::config::parse(
            include_bytes!("../tests/fixtures/native-dense.json"),
            &mut Problem::default(),
        )
        .unwrap();
        c.hidden = 5120;
        c.streams = 8;
        c
    }

    /// The geometry reaches both kernels and the two rounding-policy edits
    /// (upstream carries no test in the source half; this walk pins the text).
    #[test]
    fn the_geometry_specializes_both_ple_kernels() {
        let c = config();
        let text = source(&c).unwrap();
        for name in NAMES {
            assert!(text.contains(name), "missing {name}");
        }
        for line in [
            "constexpr int S = 8;",
            "constexpr int D = 5120;",
            &format!("constexpr int TAPS = {};", c.ple_conv),
            &format!("constexpr int DIL = {};", c.ngram),
        ] {
            assert!(text.contains(line), "missing {line}");
        }
        assert!(text.contains("float(bfloat(gd)) / metal::precise::sqrt(float(D))"));
        assert!(text.contains("metal::precise::exp(-yb)"));
        assert!(!text.contains("float(bfloat(yb * bsig(yb)))"));
        let mut bad = config();
        bad.ngram = 1;
        assert_eq!(source(&bad).err(), Some(PleError::Qwen4PleGeometry));
    }

    /// The two pipelines compile on this Mac and the eleven views gate: the
    /// kernel runs over the sized buffers, an empty row refuses, and an
    /// aliased staging view refuses (metal_ple.zig carries no test; this
    /// walk pins the encode).
    #[test]
    fn the_ple_kernels_compile_and_encode() {
        use tensorfold_metal::Gpu;
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let c = config();
        let k = Kernels::load(gpu.device(), &c).unwrap();
        let mut g = crate::metal_exlr8::MetalExlr8::new(&gpu);
        let (rows, wide) = (1, c.wide());
        let tail = (c.ple_conv - 1) * c.ngram * wide * 2;
        let needs = [
            rows * (wide + c.hidden) * 2,
            rows * wide * 2,
            wide * 4,
            wide * 4,
            wide * 4,
            rows * wide * 2,
            rows * wide * 2,
            tail + rows * wide * 2,
            wide * c.ple_conv * 4,
            tail,
            tail,
        ];
        let views: [View; 11] = std::array::from_fn(|i| View {
            buffer: gpu.device().buffer_with_len(needs[i].max(16)),
            offset: 0,
            len: needs[i].max(16),
        });
        assert_eq!(
            k.test_encode(&mut g, 0, &views, 16, 0).err(),
            Some(PleError::Qwen4PleGeometry)
        );
        let mut aliased = std::array::from_fn(|i| views[i].clone());
        aliased[6] = View {
            buffer: aliased[5].buffer.clone(),
            offset: 0,
            len: aliased[5].len,
        };
        assert_eq!(
            k.test_encode(&mut g, rows, &aliased, 16, 0).err(),
            Some(PleError::Qwen4PleAlias)
        );
        // the two launches and the staging copies over zeroed buffers
        k.encode(&mut g, rows, &views, 16).unwrap();
        g.finish().unwrap();
    }
}

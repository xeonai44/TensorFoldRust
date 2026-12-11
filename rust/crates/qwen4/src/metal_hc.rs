//! Geometry-checked HC uses the maintained Metal norm, mix and dense
//! activation bodies.
//!
//! Port of `families/qwen4/metal_hc.zig` (90 lines): the specialized source,
//! the four pipelines and the checked encode over the ported HC layout.

use crate::hc_layout::{self, Call, Geometry, HcError, Op};
use crate::metal_control::{self, SetBytes};
use tensorfold_core::weight_only::Range;
use tensorfold_flashnext::hybrid_hc_sources::{self, HcSourcesError};
use tensorfold_metal::{Buffer, CompileOptions, Device, Encoder, Library, Pipeline};

pub use crate::hc_control_source::Control;

/// The Flash Next prompt glue with the stream RMS it calls
/// (metal_hc.zig:8 prompt).
pub const PROMPT: &str = concat!(
    include_str!("../../../kernels/metal/core/stream_rinv.metal"),
    include_str!("../../../kernels/metal/prefill/fn_prompt.metal"),
);

/// The maintained recorded kernel the HC bodies specialize
/// (metal_hc.zig:11).
pub const RECORDED: &str =
    include_str!("../../../kernels/metal/flashnext/q4_hc_norm_none_4e0640a899baccfe.metal");

/// Why an HC operation fails: the layout's, the source edit's, the control
/// pack's, a compile's, or a binding's.
#[derive(Debug)]
pub enum MetalHcError {
    Layout(HcError),
    Source(HcSourcesError),
    Control(crate::hc_control_source::ControlError),
    Compile(String),
    Qwen4HcThreads,
    Qwen4HcContext,
    Qwen4HcBuffer,
}

impl std::fmt::Display for MetalHcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MetalHcError::Layout(e) => e.fmt(f),
            MetalHcError::Source(e) => e.fmt(f),
            MetalHcError::Control(e) => e.fmt(f),
            MetalHcError::Compile(e) => f.write_str(e),
            MetalHcError::Qwen4HcThreads => f.write_str("Qwen4HcThreads"),
            MetalHcError::Qwen4HcContext => f.write_str("Qwen4HcContext"),
            MetalHcError::Qwen4HcBuffer => f.write_str("Qwen4HcBuffer"),
        }
    }
}

impl std::error::Error for MetalHcError {}

impl From<HcError> for MetalHcError {
    fn from(e: HcError) -> Self {
        MetalHcError::Layout(e)
    }
}

impl From<HcSourcesError> for MetalHcError {
    fn from(e: HcSourcesError) -> Self {
        MetalHcError::Source(e)
    }
}

impl From<crate::hc_control_source::ControlError> for MetalHcError {
    fn from(e: crate::hc_control_source::ControlError) -> Self {
        MetalHcError::Control(e)
    }
}

/// The HC source specialized for a geometry (metal_hc.zig:9 source).
///
/// # Errors
/// The geometry's bounds or a moved source boundary.
pub fn source(g: Geometry) -> Result<String, MetalHcError> {
    g.validate()?;
    let mut text = hybrid_hc_sources::metal(RECORDED, PROMPT, g.hidden, g.streams)?;
    // The pinned kernel revision defines pf_rinv in fn_prompt.metal while the
    // source generator extracts stream_rinv; carry the helper the recorded
    // body calls. (Current upstream kernels call stream_rinv directly.)
    if text.contains("pf_rinv(") && !text.contains("float pf_rinv(") {
        if let Ok(helper) =
            tensorfold_flashnext::geometry_source::function(PROMPT, "float pf_rinv(")
        {
            text.insert_str(0, &format!("{helper}\n"));
        }
    }
    Ok(text)
}

/// One bound HC buffer (metal_hc.zig:15 View).
#[derive(Clone)]
pub struct View {
    pub buffer: Buffer,
    pub offset: usize,
    pub len: usize,
}

/// The four HC kernel names, in [`Op`] order (metal_hc.zig:17 names).
pub const NAMES: [&str; 4] = [
    "qwen4_hc_sums",
    "qwen4_hc_normed",
    "qwen4_hc_mix",
    "qwen4_dense_act",
];

/// The compiled HC kernels (metal_hc.zig:13 Kernels).
pub struct Kernels {
    device: Device,
    pipes: Vec<Pipeline>,
    geometry: Geometry,
    control: Control,
}

impl Kernels {
    /// The production kernels for a geometry (metal_hc.zig:23 load).
    ///
    /// # Errors
    /// The source's or a pipeline's refusal.
    pub fn load(device: &Device, g: Geometry) -> Result<Kernels, MetalHcError> {
        Kernels::load_control(device, g, Control::Production)
    }

    /// The kernels with `control`'s planted faults (metal_hc.zig:26
    /// loadControl).
    ///
    /// # Errors
    /// The source's, the control pack's, a compile's, or the thread bound.
    pub fn load_control(
        device: &Device,
        g: Geometry,
        control: Control,
    ) -> Result<Kernels, MetalHcError> {
        let text = source(g)?;
        let controlled = crate::hc_control_source::source(&text, control)?;
        let text = std::str::from_utf8(&controlled)
            .map_err(|_| MetalHcError::Source(HcSourcesError::HybridHcSourceChanged))?;
        let lib = Library::from_source(device, text, CompileOptions::mlx())
            .map_err(MetalHcError::Compile)?;
        let mut pipes = Vec::with_capacity(NAMES.len());
        for name in NAMES {
            let pipe = lib
                .pipeline(device, name, false)
                .map_err(MetalHcError::Compile)?;
            if pipe.max_threads() < 256 || pipe.simd_width() != 32 {
                return Err(MetalHcError::Qwen4HcThreads);
            }
            pipes.push(pipe);
        }
        Ok(Kernels {
            device: device.clone(),
            pipes,
            geometry: g,
            control,
        })
    }

    pub fn geometry(&self) -> Geometry {
        self.geometry
    }

    pub fn control(&self) -> Control {
        self.control
    }

    /// The production dispatch (metal_hc.zig:48 encode).
    ///
    /// # Errors
    /// The layout's or a binding's refusal.
    pub fn encode(
        &self,
        e: &Encoder<'_>,
        op: Op,
        p: Call,
        views: &[View],
    ) -> Result<(), MetalHcError> {
        self.test_encode(e, op, p, views, 0)
    }

    /// One control's dispatch, the views checked first (metal_hc.zig:51
    /// testEncode).
    ///
    /// # Errors
    /// The layout's or a binding's refusal.
    pub fn test_encode(
        &self,
        e: &Encoder<'_>,
        op: Op,
        p: Call,
        views: &[View],
        repeat: u32,
    ) -> Result<(), MetalHcError> {
        if views.len() > 4 {
            return Err(MetalHcError::Qwen4HcBuffer);
        }
        let mut ranges = [Range { address: 0, len: 0 }; 4];
        for (v, range) in views.iter().zip(ranges.iter_mut()) {
            if !v.buffer.device().same(&self.device) {
                return Err(MetalHcError::Qwen4HcContext);
            }
            if v.offset > v.buffer.len || v.len > v.buffer.len - v.offset {
                return Err(MetalHcError::Qwen4HcBuffer);
            }
            let address = (v.buffer.gpu_address() as usize)
                .checked_add(v.offset)
                .ok_or(MetalHcError::Qwen4HcBuffer)?;
            *range = Range {
                address,
                len: v.len,
            };
        }
        hc_layout::validate_metal(self.geometry, p, op, &ranges[..views.len()])?;
        e.set_pipeline(&self.pipes[op as usize]);
        if self.control == Control::Repeat {
            metal_control::bind(e, repeat);
        }
        let d = self.geometry.hidden;
        let wide = d * self.geometry.streams;
        match op {
            Op::Sum => {
                e.set_buffer(&views[0].buffer, views[0].offset, 0);
                e.set_buffer(&views[0].buffer, views[0].offset, 1);
                e.set_buffer(&views[1].buffer, views[1].offset, 2);
                e.dispatch_groups(((d / 256) as u64, p.rows as u64, 1), (256, 1, 1));
            }
            Op::Norm => {
                for (v, i) in views[..3].iter().zip(0..) {
                    e.set_buffer(&v.buffer, v.offset, i);
                }
                e.set_bytes(3, &p.eps.to_ne_bytes());
                e.set_buffer(&views[3].buffer, views[3].offset, 4);
                e.dispatch((wide as u64, p.rows as u64, 1), (256, 1, 1));
            }
            Op::Mix => {
                for (v, i) in views[..3].iter().zip(0..) {
                    e.set_buffer(&v.buffer, v.offset, i);
                }
                e.dispatch((d as u64, p.rows as u64, 1), (256, 1, 1));
            }
            Op::Act => {
                for (v, i) in views.iter().zip(0..) {
                    e.set_buffer(&v.buffer, v.offset, i);
                }
                e.dispatch(((p.rows * p.width) as u64, 1, 1), (256, 1, 1));
            }
        }
        e.barrier();
        Ok(())
    }
}

impl SetBytes for Encoder<'_> {
    fn set_bytes(&self, bytes: &[u8], index: usize) {
        Encoder::set_bytes(self, index, bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_metal::Gpu;

    const GEOMETRY: Geometry = Geometry {
        hidden: 512,
        streams: 2,
    };

    /// The source specializes the geometry and the four kernels compile on
    /// this Mac; the activation dispatches over checked views.
    /// (metal_hc.zig carries no test; this walk pins the source and the act
    /// encode.)
    #[test]
    fn the_hc_source_compiles_and_the_activation_encodes() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let text = source(GEOMETRY).unwrap();
        assert!(text.contains("constexpr int S = 2, D = 512, W = S * D;"));
        assert!(text.contains("qwen4_dense_act"));
        let k = Kernels::load(gpu.device(), GEOMETRY).unwrap();
        assert_eq!(k.geometry(), GEOMETRY);
        assert_eq!(k.control(), Control::Production);

        let rows = 1;
        let width = 512;
        let n = rows * width * 2;
        let a = gpu.device().buffer_with_len(n);
        let b = gpu.device().buffer_with_len(n);
        let c = gpu.device().buffer_with_len(n);
        let views = [
            View {
                buffer: a,
                offset: 0,
                len: n,
            },
            View {
                buffer: b,
                offset: 0,
                len: n,
            },
            View {
                buffer: c,
                offset: 0,
                len: n,
            },
        ];
        let mut pass = tensorfold_metal::owned_pass::Pass::open(
            tensorfold_metal::CommandBuffer::from_queue(&gpu.queue()),
        );
        {
            let e = pass.encoder().unwrap();
            k.encode(
                &e,
                Op::Act,
                Call {
                    rows,
                    width,
                    ..Call::default()
                },
                &views,
            )
            .unwrap();
            // a short view and an aliased output refuse
            let short: [View; 3] = std::array::from_fn(|_| View {
                buffer: views[0].buffer.clone(),
                offset: 0,
                len: 1,
            });
            assert!(matches!(
                k.encode(
                    &e,
                    Op::Act,
                    Call {
                        rows,
                        width,
                        ..Call::default()
                    },
                    &short
                ),
                Err(MetalHcError::Layout(HcError::Qwen4HcBuffer))
            ));
        }
        pass.end();
        let cb = pass.command().clone();
        cb.commit();
        cb.wait();
        assert!(cb.failure().is_none());
    }
}

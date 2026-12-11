//! Metal binds the same core projection source and the same bounded schedule
//! as CUDA.
//!
//! Port of `families/qwen4/metal_exlr8.zig` (113 lines): the projection and
//! jobs sources, the runtime's [`Experts`] alias, and the [`Kernels`] struct
//! over the ported command session and arena backend.

use crate::arena::{Backend, Kind, Tensor};
use crate::exlr8_pack::{HIDDEN as H, TOP as T};
use crate::exlr8_runtime::{Kernels, Layer, Project, Projection, Upload};
use crate::metal_experts::{Mix, Route, checked};
use crate::moe_geometry::{EXPERTS, TOP};
use crate::moe_quant::MoeError;
use tensorfold_core::exlr8_job::{Combine, Rotate, Rows};
use tensorfold_metal::command_session::{Session, SessionError};
use tensorfold_metal::command_session_metal::MetalSurface;
use tensorfold_metal::{Buffer, CompileOptions, Device, Encoder, Gpu, Library, Pipeline};

/// The projection source: the codebook header then the kernel text
/// (metal_exlr8.zig:6 source).
pub const SOURCE: &str = concat!(
    include_str!("../../../kernels/metal/core/exlr8_codebooks.h"),
    include_str!("../../../kernels/metal/core/exlr8_projection.metal"),
);

/// The jobs source: the host prefix, then the family's select and jobs
/// kernels (metal_exlr8.zig:7 jobs_source).
pub const JOBS_SOURCE: &str = concat!(
    "#include <metal_stdlib>\nusing namespace metal;\n",
    "#define Q4_EXLR8_CONST device const\n",
    "#define Q4_EXLR8_WRITE device\n",
    include_str!("../../../kernels/metal/qwen4/exlr8_jobs.h"),
    include_str!("../../../kernels/metal/qwen4/exlr8_jobs.metal"),
);

/// The EXL8 runtime over this Metal backend and its kernels
/// (metal_exlr8.zig:8 Experts).
pub type Experts = crate::exlr8_runtime::Experts<MetalExlr8, Exlr8Kernels>;

/// Why a Metal EXL8 operation fails: the session's, a routed check's, a
/// pipeline compile's, or a kernel's thread limit.
#[derive(Debug)]
pub enum MetalExlr8Error {
    Session(SessionError),
    Moe(MoeError),
    Compile(String),
    UnsupportedExlr8Pipeline,
    Qwen4RouteThreadLimit,
    Hc(crate::metal_hc::MetalHcError),
    /// The gated activation was asked without the HC kernels loaded.
    Qwen4HcSourceUnported,
}

impl std::fmt::Display for MetalExlr8Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MetalExlr8Error::Session(e) => e.fmt(f),
            MetalExlr8Error::Moe(e) => e.fmt(f),
            MetalExlr8Error::Compile(e) => f.write_str(e),
            MetalExlr8Error::UnsupportedExlr8Pipeline => f.write_str("UnsupportedExlr8Pipeline"),
            MetalExlr8Error::Qwen4RouteThreadLimit => f.write_str("Qwen4RouteThreadLimit"),
            MetalExlr8Error::Hc(e) => e.fmt(f),
            MetalExlr8Error::Qwen4HcSourceUnported => f.write_str("Qwen4HcSourceUnported"),
        }
    }
}

impl std::error::Error for MetalExlr8Error {}

impl From<SessionError> for MetalExlr8Error {
    fn from(e: SessionError) -> Self {
        MetalExlr8Error::Session(e)
    }
}

impl From<MoeError> for MetalExlr8Error {
    fn from(e: MoeError) -> Self {
        MetalExlr8Error::Moe(e)
    }
}

impl From<crate::metal_hc::MetalHcError> for MetalExlr8Error {
    fn from(e: crate::metal_hc::MetalHcError) -> Self {
        MetalExlr8Error::Hc(e)
    }
}

/// The EXL8 Metal device: the queue's command session and the buffers the
/// arena allocates.
pub struct MetalExlr8 {
    pub device: Device,
    pub session: Session<MetalSurface>,
    /// The HC activation kernels, when the gated activation is used
    /// (upstream `g.hc`).
    pub hc: Option<crate::metal_hc::Kernels>,
    open: bool,
}

impl MetalExlr8 {
    /// The device and one command session on its queue.
    pub fn new(gpu: &Gpu) -> MetalExlr8 {
        MetalExlr8 {
            device: gpu.device().clone(),
            session: Session::init(gpu.queue()),
            hc: None,
            open: false,
        }
    }

    /// The device and session with the HC activation kernels for `geometry`
    /// compiled.
    ///
    /// # Errors
    /// The HC source's, a pipeline's, or the thread bound.
    pub fn with_hc(
        gpu: &Gpu,
        geometry: crate::hc_layout::Geometry,
    ) -> Result<MetalExlr8, crate::metal_hc::MetalHcError> {
        Ok(MetalExlr8 {
            hc: Some(crate::metal_hc::Kernels::load(gpu.device(), geometry)?),
            ..MetalExlr8::new(gpu)
        })
    }

    /// Encode `f` into the session's open compute pass, opening the command
    /// buffer on the first use.
    pub(crate) fn with_encoder<R>(
        &mut self,
        f: impl FnOnce(&Encoder<'_>) -> R,
    ) -> Result<R, SessionError> {
        if !self.open {
            self.session.begin()?;
            self.open = true;
        }
        let pass = self.session.encoder()?;
        let encoder = pass.encoder().ok_or(SessionError::MetalCommandMissing)?;
        Ok(f(&encoder))
    }

    /// One blit copy on the session's queue (the PLE kernels' staging
    /// copies).
    ///
    /// # Errors
    /// The session's refusal.
    pub fn copy(
        &mut self,
        to: &Buffer,
        to_offset: usize,
        from: &Buffer,
        from_offset: usize,
        n: usize,
    ) -> Result<(), SessionError> {
        self.session.copy(to, to_offset, from, from_offset, n)
    }

    /// Submit the open command buffer (if any) and wait for every buffer.
    ///
    /// # Errors
    /// The session's refusal or a GPU failure.
    pub fn finish(&mut self) -> Result<(), SessionError> {
        if self.open {
            self.session.submit()?;
            self.open = false;
        }
        self.session.drain()
    }
}

impl Backend for MetalExlr8 {
    type Buffer = Buffer;
    type Error = MetalExlr8Error;

    fn allocation_bytes(n: usize) -> u64 {
        n as u64
    }

    fn allocate(&mut self, n: usize) -> Buffer {
        self.device.buffer_with_len(n)
    }

    fn drain(&mut self) -> Result<(), Self::Error> {
        self.finish().map_err(MetalExlr8Error::Session)
    }

    fn release(&mut self, buffer: Buffer) {
        drop(buffer);
    }
}

impl Upload for MetalExlr8 {
    fn upload(&mut self, bytes: &[u8]) -> Buffer {
        if bytes.is_empty() {
            self.device.buffer_with_len(16)
        } else {
            self.device.buffer_with_data(bytes)
        }
    }
}

/// The EXL8 kernels: the projection, routing and jobs pipelines
/// (metal_exlr8.zig:11 Kernels).
pub struct Exlr8Kernels {
    rotate: Pipeline,
    project: Pipeline,
    combine: Pipeline,
    route: Pipeline,
    mix: Pipeline,
    jobs: Pipeline,
}

impl Kernels<MetalExlr8> for Exlr8Kernels {
    /// Compile the three sources and check their thread limits
    /// (metal_exlr8.zig:20 init).
    fn init(g: &mut MetalExlr8) -> Result<Self, MetalExlr8Error> {
        let lib = Library::from_source(&g.device, SOURCE, CompileOptions::mlx())
            .map_err(MetalExlr8Error::Compile)?;
        let rotate = lib
            .pipeline(&g.device, "tf_exlr8_rotate", false)
            .map_err(MetalExlr8Error::Compile)?;
        let project = lib
            .pipeline(&g.device, "tf_exlr8_project_1", false)
            .map_err(MetalExlr8Error::Compile)?;
        let combine = lib
            .pipeline(&g.device, "tf_exlr8_combine", false)
            .map_err(MetalExlr8Error::Compile)?;
        if rotate.simd_width() != 32
            || project.simd_width() != 32
            || combine.simd_width() != 32
            || project.max_threads() < 256
        {
            return Err(MetalExlr8Error::UnsupportedExlr8Pipeline);
        }
        let routing = Library::from_source(
            &g.device,
            &crate::limits_sources::moe_source(),
            CompileOptions::mlx(),
        )
        .map_err(MetalExlr8Error::Compile)?;
        let route = routing
            .pipeline(&g.device, "q4_route", false)
            .map_err(MetalExlr8Error::Compile)?;
        let mix = routing
            .pipeline(&g.device, "q4_mix", false)
            .map_err(MetalExlr8Error::Compile)?;
        let jobs_lib = Library::from_source(&g.device, JOBS_SOURCE, CompileOptions::mlx())
            .map_err(MetalExlr8Error::Compile)?;
        let jobs = jobs_lib
            .pipeline(&g.device, "q4_exlr8_jobs", false)
            .map_err(MetalExlr8Error::Compile)?;
        if rotate.max_threads() < 32
            || combine.max_threads() < 32
            || route.max_threads() < 1
            || mix.max_threads() < 128
            || jobs.max_threads() < 32
        {
            return Err(MetalExlr8Error::Qwen4RouteThreadLimit);
        }
        Ok(Exlr8Kernels {
            rotate,
            project,
            combine,
            route,
            mix,
            jobs,
        })
    }

    fn deinit(self) {}

    /// The router's picks and weights (metal_exlr8.zig:50 route).
    fn route(
        &mut self,
        g: &mut MetalExlr8,
        logits: &Tensor<Buffer>,
        ids: &Tensor<Buffer>,
        w: &Tensor<Buffer>,
        rows: usize,
    ) -> Result<(), MetalExlr8Error> {
        let a = Route {
            width: EXPERTS as u32,
            top: TOP as u32,
            rows: rows as u32,
            logits: checked(logits, rows, EXPERTS, Kind::Bf16)?,
            picks: checked(ids, rows, TOP, Kind::I32)?,
            weights: checked(w, rows, TOP, Kind::Bf16)?,
        };
        g.with_encoder(|e| {
            e.set_pipeline(&self.route);
            for (t, i) in [(logits, 0), (ids, 1), (w, 2)] {
                e.set_buffer(&t.buffer, t.offset, i);
            }
            e.set_value(&a, 3);
            e.dispatch((rows as u64, 1, 1), (1, 1, 1));
            e.barrier();
        })?;
        Ok(())
    }

    /// The shared and routed mixture (metal_exlr8.zig:59 mix).
    fn mix(
        &mut self,
        g: &mut MetalExlr8,
        experts: &Tensor<Buffer>,
        w: &Tensor<Buffer>,
        shared: &Tensor<Buffer>,
        gate: &Tensor<Buffer>,
        out: &Tensor<Buffer>,
        rows: usize,
    ) -> Result<(), MetalExlr8Error> {
        let a = Mix {
            width: H as u32,
            rows: rows as u32,
            experts: checked(experts, rows, TOP * H, Kind::Bf16)?,
            weights: checked(w, rows, TOP, Kind::Bf16)?,
            shared: checked(shared, rows, H, Kind::Bf16)?,
            gate: checked(gate, rows, 1, Kind::Bf16)?,
            out: checked(out, rows, H, Kind::Bf16)?,
        };
        g.with_encoder(|e| {
            e.set_pipeline(&self.mix);
            for (t, i) in [(experts, 0), (w, 1), (shared, 2), (gate, 3), (out, 4)] {
                e.set_buffer(&t.buffer, t.offset, i);
            }
            e.set_value(&a, 5);
            e.dispatch((H as u64, rows as u64, 1), (128, 1, 1));
            e.barrier();
        })?;
        Ok(())
    }

    /// The indirect jobs (metal_exlr8.zig:68 jobs).
    fn jobs(
        &mut self,
        g: &mut MetalExlr8,
        l: &Layer<Buffer>,
        scratch: &[Buffer],
        ids: &Tensor<Buffer>,
        slots: usize,
    ) -> Result<(), MetalExlr8Error> {
        let _ = checked(ids, slots / T, T, Kind::I32)?;
        g.with_encoder(|e| {
            e.set_pipeline(&self.jobs);
            e.set_buffer(&l.descriptors, 0, 0);
            e.set_buffer(&ids.buffer, ids.offset, 1);
            for (j, i) in [4usize, 5, 6, 7, 8].into_iter().zip(2..) {
                e.set_buffer(&scratch[j], 0, i);
            }
            e.set_value(&(slots as u32), 7);
            e.dispatch_groups((slots as u64, 1, 1), (32, 1, 1));
            e.barrier();
        })?;
        Ok(())
    }

    /// The signs and scales rotated (metal_exlr8.zig:79 rotate).
    #[allow(clippy::too_many_arguments)]
    fn rotate(
        &mut self,
        g: &mut MetalExlr8,
        x: &Tensor<Buffer>,
        l: &Layer<Buffer>,
        r: &Tensor<Buffer>,
        p: Rotate,
        threads: u32,
        count: u32,
        extra: Option<&Buffer>,
    ) -> Result<(), MetalExlr8Error> {
        g.with_encoder(|e| {
            e.set_pipeline(&self.rotate);
            e.set_buffer(&x.buffer, x.offset, 0);
            e.set_buffer(&l.signs, 0, 1);
            e.set_buffer(&l.halves, 0, 2);
            e.set_value(&p, 3);
            e.set_buffer(&r.buffer, r.offset, 4);
            e.set_buffer(extra.unwrap_or(&r.buffer), 0, 5);
            e.dispatch_groups((threads as u64, p.rows as u64, count as u64), (32, 1, 1));
            e.barrier();
        })?;
        Ok(())
    }

    /// The gated activation (metal_gpu.zig:178 swiglu, the HC activation's
    /// `.act` op).
    fn swiglu(
        &mut self,
        g: &mut MetalExlr8,
        gate: &Tensor<Buffer>,
        up: &Tensor<Buffer>,
        out: &Tensor<Buffer>,
    ) -> Result<(), MetalExlr8Error> {
        if !g.open {
            g.session.begin()?;
            g.open = true;
        }
        let hc =
            g.hc.as_ref()
                .ok_or(MetalExlr8Error::Qwen4HcSourceUnported)?;
        let views = [
            crate::metal_hc::View {
                buffer: gate.buffer.clone(),
                offset: gate.offset,
                len: gate.allocation_bytes,
            },
            crate::metal_hc::View {
                buffer: up.buffer.clone(),
                offset: up.offset,
                len: up.allocation_bytes,
            },
            crate::metal_hc::View {
                buffer: out.buffer.clone(),
                offset: out.offset,
                len: out.allocation_bytes,
            },
        ];
        let pass = g.session.encoder()?;
        let encoder = pass.encoder().ok_or(SessionError::MetalCommandMissing)?;
        hc.encode(
            &encoder,
            crate::hc_layout::Op::Act,
            crate::hc_layout::Call {
                rows: gate.rows,
                width: gate.width,
                ..crate::hc_layout::Call::default()
            },
            &views,
        )?;
        Ok(())
    }

    /// The projection (metal_exlr8.zig:91 project).
    #[allow(clippy::too_many_arguments)]
    fn project(
        &mut self,
        g: &mut MetalExlr8,
        l: &Layer<Buffer>,
        scratch: &[Buffer],
        x: &Tensor<Buffer>,
        y: &Tensor<Buffer>,
        projection: Projection,
        p: Project,
    ) -> Result<(), MetalExlr8Error> {
        let down = projection == Projection::Down;
        let a = Rows {
            rows: 1,
            x_stride: p.k as u32,
            y_stride: p.n as u32,
            y_f32: u32::from(down),
        };
        g.with_encoder(|e| {
            e.set_pipeline(&self.project);
            e.set_buffer(&x.buffer, x.offset, 0);
            for (v, i) in [
                (&l.weights, 1),
                (&l.bases, 2),
                (&l.halves, 3),
                (&l.signs, 4),
                (&scratch[if down { 5 } else { 4 }], 5),
            ] {
                e.set_buffer(v, 0, i);
            }
            e.set_value(&a, 6);
            e.set_buffer(&y.buffer, y.offset, 7);
            e.set_buffer(&scratch[6], 0, 8);
            e.dispatch_groups((p.rows as u64, 1, 1), (256, 1, 1));
            e.barrier();
        })?;
        Ok(())
    }

    /// The experts combined (metal_exlr8.zig:103 combine).
    fn combine(
        &mut self,
        g: &mut MetalExlr8,
        l: &Layer<Buffer>,
        scratch: &[Buffer],
        z: &Tensor<Buffer>,
        p: Combine,
    ) -> Result<(), MetalExlr8Error> {
        g.with_encoder(|e| {
            e.set_pipeline(&self.combine);
            for (v, i) in [
                (&scratch[3], 0),
                (&scratch[9], 1),
                (&scratch[8], 2),
                (&l.halves, 3),
                (&l.signs, 4),
            ] {
                e.set_buffer(v, 0, i);
            }
            e.set_value(&p, 5);
            e.set_buffer(&z.buffer, z.offset, 6);
            e.dispatch_groups((16, p.rows as u64, 1), (32, 1, 1));
            e.barrier();
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exlr8_runtime::{SIZES, open_scratch};

    fn tensor(buffer: Buffer, rows: usize, width: usize, kind: Kind) -> Tensor<Buffer> {
        Tensor {
            allocation_bytes: rows * width * kind.bytes(),
            buffer,
            offset: 0,
            rows,
            width,
            kind,
        }
    }

    /// The two sources carry the kernels their pipelines are named for, the
    /// jobs source's prefix before the family text.
    /// (metal_exlr8.zig carries no test; this walk pins the assembled text.)
    #[test]
    fn the_sources_carry_the_kernels_they_compile() {
        for name in ["tf_exlr8_rotate", "tf_exlr8_project_1", "tf_exlr8_combine"] {
            assert!(SOURCE.contains(name), "missing {name}");
        }
        for name in ["q4_exlr8_select", "q4_exlr8_jobs"] {
            assert!(JOBS_SOURCE.contains(name), "missing {name}");
        }
        for define in [
            "#define Q4_EXLR8_CONST device const\n",
            "#define Q4_EXLR8_WRITE device\n",
        ] {
            assert!(JOBS_SOURCE.contains(define), "missing {define}");
        }
        // the prefix comes first, then the family's job declarations
        assert!(
            JOBS_SOURCE.find("Q4Exlr8Descriptor").unwrap()
                > JOBS_SOURCE.find("using namespace metal;").unwrap()
        );
    }

    /// The EXL8 kernels compile on this Mac, the scratch table opens through
    /// the backend, and the router runs on the GPU: every pick is a valid
    /// expert and the mixture completes (metal_exlr8.zig carries no test;
    /// this walk pins the pipeline set and the two routing encodes).
    #[test]
    fn the_kernels_compile_and_route_on_the_gpu() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let mut g = MetalExlr8::new(&gpu);
        let mut k = Exlr8Kernels::init(&mut g).unwrap();
        let mut scratch = Vec::new();
        let bytes = open_scratch(&mut g, &mut scratch);
        assert_eq!(bytes, SIZES.iter().sum::<usize>());
        assert_eq!(scratch.len(), SIZES.len());

        let rows = 2;
        let logits = tensor(g.allocate(rows * EXPERTS * 2), rows, EXPERTS, Kind::Bf16);
        let ids = tensor(g.allocate(rows * TOP * 4), rows, TOP, Kind::I32);
        let weights = tensor(g.allocate(rows * TOP * 2), rows, TOP, Kind::Bf16);
        k.route(&mut g, &logits, &ids, &weights, rows).unwrap();
        g.finish().unwrap();
        // all-zero logits tie: the picks are the first experts in order
        let picks: Vec<i32> = ids
            .buffer
            .bytes()
            .chunks_exact(4)
            .map(|p| i32::from_le_bytes(p.try_into().unwrap()))
            .collect();
        assert_eq!(picks.len(), rows * TOP);
        for (i, pick) in picks.iter().enumerate() {
            assert_eq!(*pick, (i % TOP) as i32);
        }

        let experts = tensor(g.allocate(rows * TOP * H * 2), rows, TOP * H, Kind::Bf16);
        let shared = tensor(g.allocate(rows * H * 2), rows, H, Kind::Bf16);
        let gate = tensor(g.allocate(rows * 2), rows, 1, Kind::Bf16);
        let out = tensor(g.allocate(rows * H * 2), rows, H, Kind::Bf16);
        k.mix(&mut g, &experts, &weights, &shared, &gate, &out, rows)
            .unwrap();
        g.finish().unwrap();
        // zero experts and gate leave the mixture at zero
        assert!(out.buffer.bytes().iter().all(|b| *b == 0));
        k.deinit();
    }

    /// The gated activation dispatches through the HC kernels when they are
    /// loaded, and refuses without them (metal_exlr8.zig:84's `g.swiglu`).
    #[test]
    fn the_activation_dispatches_through_the_hc_kernels() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let geometry = crate::hc_layout::Geometry {
            hidden: 512,
            streams: 2,
        };
        let mut g = MetalExlr8::with_hc(&gpu, geometry).unwrap();
        let mut k = Exlr8Kernels::init(&mut g).unwrap();
        let rows = 1;
        let width = 512;
        let n = rows * width * 2;
        let gate = tensor(g.allocate(n), rows, width, Kind::Bf16);
        let up = tensor(g.allocate(n), rows, width, Kind::Bf16);
        let mut out_buf = g.allocate(n);
        out_buf.bytes_mut().fill(0xFF);
        let out = tensor(out_buf, rows, width, Kind::Bf16);
        k.swiglu(&mut g, &gate, &up, &out).unwrap();
        g.finish().unwrap();
        // the activation wrote the zero product over the filled buffer
        assert!(out.buffer.bytes().iter().all(|b| *b == 0));

        // without the HC kernels loaded the activation refuses
        let mut plain = MetalExlr8::new(&gpu);
        let mut k2 = Exlr8Kernels::init(&mut plain).unwrap();
        assert!(matches!(
            k2.swiglu(&mut plain, &gate, &up, &out),
            Err(MetalExlr8Error::Qwen4HcSourceUnported)
        ));
    }
}

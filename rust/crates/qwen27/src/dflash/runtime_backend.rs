//! The draft adapter owns workspace and rolling caches while the target
//! owns embedding, head and accepted state.
//!
//! Port of `zig/src/families/qwen27/dflash/runtime_backend.zig` (189
//! lines) — the workspace, the rolling caches, the prepared/tiled q4 maps,
//! and the Ops protocol's primitive half (the callbacks share it; the
//! context machine is runtime_context's). macOS-gated. The target rides
//! the port's raw-pointer bridge (upstream `*Target`).

#![cfg(target_os = "macos")]

use std::collections::HashMap;

use tensorfold_core::affine4;
use tensorfold_core::affine4_lane::Adapter;
use tensorfold_core::bf16_topk_gpu;
use tensorfold_core::checkpoint_metal::{Checkpoint, Tensor as MetalTensor};
use tensorfold_core::draft_ops;
use tensorfold_core::lane_projection as lane;
use tensorfold_core::shared_attention;
use tensorfold_core::simd_qmm;
use tensorfold_metal::{Buffer, Device, Encoder, MTLResourceOptions};
use tensorfold_safetensors::DType;

use crate::dflash::config::Config;
use crate::dflash::operators::{self, Mode, View};
use crate::dflash::runtime_frame::Frame;
use crate::dflash::runtime_head::Head;
use crate::dflash::runtime_lattice;
use crate::dflash::runtime_context;
use crate::model::Model;
use tensorfold_safetensors::Tensor;

/// Why the backend refused (upstream runtime_backend.zig's error set over
/// the walks').
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    DraftBackendFailed,
    UnownedDraftWeight,
    DraftTensorCoverage,
    DraftPreparationUnqualified,
    BadDraftHead,
    BadFrame,
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            BackendError::DraftBackendFailed => "the backend failed",
            BackendError::UnownedDraftWeight => "the weight is not the checkpoint's",
            BackendError::DraftTensorCoverage => "the preparation did not cover every linear",
            BackendError::DraftPreparationUnqualified => "the draft preparation is unqualified",
            BackendError::BadDraftHead => "the draft head's shape is unsupported",
            BackendError::BadFrame => "the frame refused the walk",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for BackendError {}

impl BackendError {
    /// The walks' refusals into the operators' error set (upstream's
    /// shared error namespace).
    pub fn into_op(self) -> operators::Error {
        match self {
            BackendError::DraftBackendFailed => operators::Error::DraftBackendFailed,
            BackendError::UnownedDraftWeight => operators::Error::UnownedDraftWeight,
            BackendError::DraftTensorCoverage => operators::Error::DraftTensorCoverage,
            BackendError::DraftPreparationUnqualified => {
                operators::Error::DraftPreparationUnqualified
            }
            BackendError::BadDraftHead => operators::Error::BadDraftHead,
            BackendError::BadFrame => operators::Error::BadFrame,
        }
    }
}

/// The runtime frame's retained ref (upstream runtime_backend.zig:12
/// re-exports core.draft_ops.Ref; the port's owned form is the frame's).
pub use crate::dflash::runtime_frame::Ref;

/// One stream's rolling cache (upstream runtime_backend.zig:13  Cache).
pub struct Cache {
    pub keys: Buffer,
    pub values: Buffer,
}

const OPTIONS: MTLResourceOptions = MTLResourceOptions::StorageModeShared;

/// Chips without tensor units: a prepared q4 matrix in MLX layout on
/// simdgroup-matrix tiles (upstream runtime_backend.zig:16  Tiled).
pub struct Tiled {
    pub w: Buffer,
    pub scales: Buffer,
    pub biases: Buffer,
    pub n: usize,
    pub k: usize,
}

impl Tiled {
    fn init(device: &Device, p: &affine4::Prepared) -> Result<Tiled, BackendError> {
        let mut w = device.buffer_with_options(p.words.len() * 4, OPTIONS);
        let mut scales = device.buffer_with_options(p.scales.len() * 2, OPTIONS);
        let mut biases = device.buffer_with_options(p.biases.len() * 2, OPTIONS);
        w.bytes_mut().copy_from_slice(by_u32(&p.words));
        scales.bytes_mut().copy_from_slice(by_u16(&p.scales));
        biases.bytes_mut().copy_from_slice(by_u16(&p.biases));
        Ok(Tiled { w, scales, biases, n: p.n, k: p.k })
    }

    pub fn matrix(&self) -> simd_qmm::Matrix {
        simd_qmm::Matrix {
            w: self.w.clone(),
            w_off: 0,
            scales: self.scales.clone(),
            s_off: 0,
            biases: self.biases.clone(),
            b_off: 0,
            n: self.n,
            k: self.k,
        }
    }
}

fn by_u32(slice: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

fn by_u16(slice: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

/// Ops a draft frame encodes before committing them, so the GPU starts
/// while the CPU encodes the rest (upstream runtime_backend.zig:31
/// part_ops).
const PART_OPS: u32 = 40;

/// The draft adapter (upstream runtime_backend.zig:33  Backend).
pub struct Backend {
    /// the caller's model, alive through the drafter's life (the port's
    /// bridge)
    pub target: *mut Model,
    pub checkpoint: *const Checkpoint,
    pub config: Config,
    pub primitives: draft_ops::Ops,
    pub attention: shared_attention::Attention,
    pub topk: bf16_topk_gpu::Ops,
    pub head: Head,
    pub frame: Frame,
    pub caches: Vec<Cache>,
    pub context: operators::Context,
    pub(crate) transaction: Option<u64>,
    pub(crate) staged: Option<u64>,
    pub(crate) appended: u32,
    pub(crate) appended_rows: u32,
    pub failed: bool,
    prepared: HashMap<usize, Adapter>,
    tiled: HashMap<usize, Tiled>,
    simd: Option<simd_qmm::Pipelines>,
}

impl Backend {
    /// The target rides the port's raw-pointer bridge (upstream `*Target`).
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // upstream's *Target signature
    pub fn init(
        target: *mut Model,
        checkpoint: *const Checkpoint,
        c: Config,
    ) -> Result<Backend, BackendError> {
        let device = unsafe { &*target }.device.clone();
        c.check().map_err(|_| BackendError::BadDraftHead)?;
        let primitives = draft_ops::Ops::init(&device).map_err(|_| BackendError::BadFrame)?;
        let attention = shared_attention::Attention::init(
            &device,
            shared_attention::Shape {
                query_heads: c.heads as usize,
                kv_heads: c.kv_heads as usize,
                head_dim: c.head_dim as usize,
                rotary_dim: c.head_dim as usize,
                rope: shared_attention::Rope::SplitHalf,
                capacity: c.window as usize + 16,
                output: shared_attention::Output::Bf16,
            },
        )
        .map_err(|_| BackendError::BadFrame)?;
        let topk = bf16_topk_gpu::Ops::init(&device).map_err(|_| BackendError::BadFrame)?;
        let head = Head::init(
            &device,
            &unsafe { &*target }.weights.head,
        )
        .map_err(|_| BackendError::BadDraftHead)?;
        let queue = unsafe { &*target }.queue.clone();
        let mut caches: Vec<Cache> = Vec::with_capacity(c.layers as usize);
        let bytes = (c.window as usize + 16) * c.kv_width() as usize * 2;
        for _ in 0..c.layers {
            caches.push(Cache {
                keys: device.buffer_with_options(bytes, OPTIONS),
                values: device.buffer_with_options(bytes, OPTIONS),
            });
        }
        Ok(Backend {
            target,
            checkpoint,
            config: c,
            primitives,
            attention,
            topk,
            head,
            frame: Frame::init(&device, queue),
            caches,
            context: operators::Context { cache: 1, begin: 0, end: 0 },
            transaction: None,
            staged: None,
            appended: 0,
            appended_rows: 0,
            failed: false,
            prepared: HashMap::new(),
            tiled: HashMap::new(),
            simd: None,
        })
    }

    /// The prepared-q4 lane adapters over every checkpoint linear (upstream
    /// runtime_backend.zig:79  prepare).
    pub fn prepare(&mut self) -> Result<(), BackendError> {
        let device = unsafe { &*self.target }.device.clone();
        if !device.tensor_units() {
            return self.prepare_tiled();
        }
        let order = lane::RegOrder::init(&device).map_err(|_| BackendError::BadFrame)?;
        let tensors = unsafe { &*self.checkpoint }.tensors();
        for (name, tensor) in tensors.iter() {
            if tensor.shape.len() != 2 || !name.ends_with(".weight") {
                continue;
            }
            if tensor.dtype != DType::BF16
                || tensor.shape[0] % 32 != 0
                || tensor.shape[1] % 64 != 0
            {
                return Err(BackendError::DraftPreparationUnqualified);
            }
            let prepared =
                affine4::prepare(tensor.host::<u16>(), tensor.shape[0], tensor.shape[1])
                    .map_err(|_| BackendError::DraftPreparationUnqualified)?;
            let sk = crate::projection::split(tensor.shape[0], tensor.shape[1])
                .map_err(|_| BackendError::DraftPreparationUnqualified)?;
            let adapter = Adapter::init(&device, &prepared, sk as usize, Some(&order))
                .map_err(|_| BackendError::BadFrame)?;
            let key = tensor.buffer.as_ptr() as usize + tensor.offset;
            self.prepared.insert(key, adapter);
        }
        if self.prepared.len() != self.config.linear_count() {
            return Err(BackendError::DraftTensorCoverage);
        }
        Ok(())
    }

    /// The same q4 words, scales and biases as the M5 path, on
    /// simdgroup-matrix tiles (upstream runtime_backend.zig:98
    /// prepareTiled).
    fn prepare_tiled(&mut self) -> Result<(), BackendError> {
        let device = unsafe { &*self.target }.device.clone();
        self.simd =
            Some(simd_qmm::Pipelines::load(&device).map_err(|_| BackendError::BadFrame)?);
        let tensors = unsafe { &*self.checkpoint }.tensors();
        for (name, tensor) in tensors.iter() {
            if tensor.shape.len() != 2 || !name.ends_with(".weight") {
                continue;
            }
            if tensor.dtype != DType::BF16
                || tensor.shape[0] % 32 != 0
                || tensor.shape[1] % 64 != 0
            {
                return Err(BackendError::DraftPreparationUnqualified);
            }
            let prepared =
                affine4::prepare(tensor.host::<u16>(), tensor.shape[0], tensor.shape[1])
                    .map_err(|_| BackendError::DraftPreparationUnqualified)?;
            let t = Tiled::init(&device, &prepared)?;
            let key = tensor.buffer.as_ptr() as usize + tensor.offset;
            self.tiled.insert(key, t);
        }
        if self.tiled.len() != self.config.linear_count() {
            return Err(BackendError::DraftTensorCoverage);
        }
        Ok(())
    }

    /// A Metal checkpoint tensor as host bytes (upstream runtime_backend
    /// .zig:127  cpu).
    pub fn cpu(t: &MetalTensor) -> Tensor<'_> {
        Tensor {
            dtype: t.dtype,
            shape: &t.shape,
            data: &t.buffer.bytes()[t.offset..t.offset + t.bytes],
        }
    }

    /// The checkpoint tensor behind a borrowed host view (upstream
    /// runtime_backend.zig:136  weight).
    pub fn weight(&self, t: &Tensor<'_>) -> Result<Ref, BackendError> {
        let tensors = unsafe { &*self.checkpoint }.tensors();
        for candidate in tensors.values() {
            let bytes = &candidate.buffer.bytes()[candidate.offset..candidate.offset + candidate.bytes];
            if bytes.as_ptr() == t.data.as_ptr()
                && bytes.len() == t.data.len()
                && candidate.dtype == t.dtype
            {
                return Ok(Ref {
                    buf: candidate.buffer.clone(),
                    off: candidate.offset,
                });
            }
        }
        Err(BackendError::UnownedDraftWeight)
    }

    /// The frame's ordering walk: the failure gate, the epoch check, the
    /// op count and the part commits (upstream runtime_backend.zig:149
    /// encoder; the callers take `frame.encoder()` after their allocs).
    pub fn encoder(&mut self, epoch: u64) -> Result<(), BackendError> {
        if self.failed {
            return Err(BackendError::DraftBackendFailed);
        }
        self.frame.require(epoch).map_err(|_| BackendError::BadFrame)?;
        self.frame.ops += 1;
        if self.frame.ops % PART_OPS == 0 {
            self.frame.part().map_err(|_| BackendError::BadFrame)?;
        }
        Ok(())
    }

    /// 128-row unstack chunks between two refs (upstream runtime_backend
    /// .zig:158  copy).
    pub fn copy(
        &self,
        e: &Encoder<'_>,
        x: &Ref,
        y: &Ref,
        rows: u32,
        width: u32,
    ) -> Result<(), BackendError> {
        let target = unsafe { &*self.target };
        let mut first: u32 = 0;
        while first < rows {
            let off = first as usize * width as usize * 2;
            target
                .glue
                .unstack(
                    e,
                    &crate::glue_gpu::Ref {
                        buffer: x.buf.clone(),
                        offset: x.off + off,
                    },
                    &crate::glue_gpu::Ref {
                        buffer: y.buf.clone(),
                        offset: y.off + off,
                    },
                    &crate::glue_gpu::Slice {
                        rows: (rows - first).min(128),
                        width,
                        stride: width,
                        offset: 0,
                    },
                )
                .map_err(|_| BackendError::BadFrame)?;
            e.barrier();
            first += 128;
        }
        Ok(())
    }

    /// The primitive project walk (upstream runtime_callbacks.zig:20
    /// project).
    fn project_impl(
        &mut self,
        epoch: u64,
        x: View,
        w: &Tensor<'_>,
        mode: Mode,
    ) -> Result<View, BackendError> {
        self.encoder(epoch)?;
        let n = w.shape[0] as u32;
        let y = self
            .frame
            .alloc(x.rows, n, DType::BF16)
            .map_err(|_| BackendError::BadFrame)?;
        if mode == Mode::Bf16Reference {
            let input = self.frame.ref_(&x).map_err(|_| BackendError::BadFrame)?;
            let output = self.frame.ref_(&y).map_err(|_| BackendError::BadFrame)?;
            let weight = self.weight(w)?;
            let frame = &self.frame;
            let e = frame.encoder();
            self.primitives
                .linear(
                    &e,
                    &draft_ops::Ref { buf: &input.buf, off: input.off },
                    &draft_ops::Ref { buf: &weight.buf, off: weight.off },
                    &draft_ops::Ref { buf: &output.buf, off: output.off },
                    &draft_ops::Linear {
                        rows: x.rows,
                        n: y.width,
                        k: x.width,
                        x_stride: x.stride,
                        w_stride: x.width,
                        y_stride: y.stride,
                    },
                )
                .map_err(|_| BackendError::BadFrame)?;
        } else if let Some(t) = self.tiled.get(&(w.data.as_ptr() as usize)) {
            if x.stride != x.width || y.stride != y.width {
                return Err(BackendError::DraftPreparationUnqualified);
            }
            let input = self.frame.ref_(&x).map_err(|_| BackendError::BadFrame)?;
            let output = self.frame.ref_(&y).map_err(|_| BackendError::BadFrame)?;
            let pipelines = self.simd.as_ref().ok_or(BackendError::DraftPreparationUnqualified)?;
            let call = simd_qmm::call(pipelines, t.n, t.k, x.rows as usize, false)
                .map_err(|_| BackendError::BadFrame)?;
            let frame = &self.frame;
            let e = frame.encoder();
            tensorfold_core::simd_qmm::encode(
                &e,
                &call,
                &t.matrix(),
                &input.buf,
                input.off,
                &output.buf,
                output.off,
            );
        } else {
            let adapter = self
                .prepared
                .get(&(w.data.as_ptr() as usize))
                .ok_or(BackendError::DraftPreparationUnqualified)?;
            let input = self.frame.ref_(&x).map_err(|_| BackendError::BadFrame)?;
            let output = self.frame.ref_(&y).map_err(|_| BackendError::BadFrame)?;
            let frame = &self.frame;
            let e = frame.encoder();
            let mut first: u32 = 0;
            while first < x.rows {
                let take = (x.rows - first).min(16);
                let xr = lane::Ref {
                    buf: &input.buf,
                    off: input.off + first as usize * x.stride as usize * 2,
                };
                let yr = lane::Ref {
                    buf: &output.buf,
                    off: output.off + first as usize * y.stride as usize * 2,
                };
                adapter
                    .encode(&e, xr, yr, take)
                    .map_err(|_| BackendError::BadFrame)?;
                first += take;
            }
        }
        let frame = &self.frame;
        let e = frame.encoder();
        e.barrier();
        Ok(y)
    }

    fn norm_impl(
        &mut self,
        epoch: u64,
        x: View,
        p: &operators::Norm<'_>,
    ) -> Result<View, BackendError> {
        self.encoder(epoch)?;
        let y = self
            .frame
            .alloc(x.rows, x.width, DType::BF16)
            .map_err(|_| BackendError::BadFrame)?;
        let input = self.frame.ref_(&x).map_err(|_| BackendError::BadFrame)?;
        let output = self.frame.ref_(&y).map_err(|_| BackendError::BadFrame)?;
        let weight = self.weight(&p.weight)?;
        let frame = &self.frame;
        let e = frame.encoder();
        self.primitives
            .norm(
                &e,
                &draft_ops::Ref { buf: &input.buf, off: input.off },
                &draft_ops::Ref { buf: &weight.buf, off: weight.off },
                &draft_ops::Ref { buf: &output.buf, off: output.off },
                &draft_ops::Norm {
                    rows: x.rows,
                    heads: p.heads,
                    dim: p.head_dim,
                    x_stride: x.stride,
                    y_stride: y.stride,
                    round_normalized: 1,
                    eps: p.eps,
                },
            )
            .map_err(|_| BackendError::BadFrame)?;
        let frame = &self.frame;
        let e = frame.encoder();
        e.barrier();
        Ok(y)
    }

    fn embed_impl(
        &mut self,
        epoch: u64,
        ids: &[u32],
    ) -> Result<View, BackendError> {
        self.encoder(epoch)?;
        let tokens = self
            .frame
            .alloc(ids.len() as u32, 1, DType::U32)
            .map_err(|_| BackendError::BadFrame)?;
        let mut r = self.frame.ref_(&tokens).map_err(|_| BackendError::BadFrame)?;
        r.buf.bytes_mut()[r.off..][..ids.len() * 4]
            .copy_from_slice(by_u32(ids));
        let y = self
            .frame
            .alloc(ids.len() as u32, self.config.hidden, DType::BF16)
            .map_err(|_| BackendError::BadFrame)?;
        let out = self.frame.ref_(&y).map_err(|_| BackendError::BadFrame)?;
        let target = unsafe { &*self.target };
        let frame = &self.frame;
        let e = frame.encoder();
        target
            .glue
            .embedding(
                &e,
                &target.config,
                &target.weights.embed,
                &crate::glue_gpu::Ref { buffer: r.buf.clone(), offset: r.off },
                &crate::glue_gpu::Ref { buffer: out.buf.clone(), offset: out.off },
                ids.len() as u32,
            )
            .map_err(|_| BackendError::BadFrame)?;
        let frame = &self.frame;
        let e = frame.encoder();
        e.barrier();
        Ok(y)
    }

    fn conv_impl(
        &mut self,
        epoch: u64,
        x: View,
        p: &operators::Conv<'_>,
    ) -> Result<View, BackendError> {
        self.encoder(epoch)?;
        let y = self
            .frame
            .alloc(x.rows, x.width, DType::BF16)
            .map_err(|_| BackendError::BadFrame)?;
        let input = self.frame.ref_(&x).map_err(|_| BackendError::BadFrame)?;
        let dynamic = self.frame.ref_(&p.dynamic).map_err(|_| BackendError::BadFrame)?;
        let residual = match &p.residual {
            Some(r) => Some(self.frame.ref_(r).map_err(|_| BackendError::BadFrame)?),
            None => None,
        };
        let output = self.frame.ref_(&y).map_err(|_| BackendError::BadFrame)?;
        let base = self.weight(&p.base)?;
        let frame = &self.frame;
        let e = frame.encoder();
        let residual_ref = residual
            .as_ref()
            .map(|r| draft_ops::Ref { buf: &r.buf, off: r.off });
        self.primitives
            .conv(
                &e,
                &draft_ops::Ref { buf: &input.buf, off: input.off },
                &draft_ops::Ref { buf: &dynamic.buf, off: dynamic.off },
                &draft_ops::Ref { buf: &base.buf, off: base.off },
                residual_ref.as_ref(),
                &draft_ops::Ref { buf: &output.buf, off: output.off },
                &draft_ops::Conv::new(
                    x.rows,
                    x.width,
                    p.branch,
                    if p.residual.is_some() { 1 } else { 0 },
                    x.stride,
                    p.dynamic.stride,
                    y.stride,
                ),
            )
            .map_err(|_| BackendError::BadFrame)?;
        let frame = &self.frame;
        let e = frame.encoder();
        e.barrier();
        Ok(y)
    }

    fn rope_impl(
        &mut self,
        epoch: u64,
        x: View,
        p: &operators::Rotary<'_>,
    ) -> Result<View, BackendError> {
        self.encoder(epoch)?;
        let positions = self
            .frame
            .alloc(x.rows, 1, DType::U64)
            .map_err(|_| BackendError::BadFrame)?;
        let mut r = self.frame.ref_(&positions).map_err(|_| BackendError::BadFrame)?;
        let bytes: Vec<u8> = p
            .positions
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        r.buf.bytes_mut()[r.off..][..bytes.len()].copy_from_slice(&bytes);
        let y = self
            .frame
            .alloc(x.rows, x.width, DType::BF16)
            .map_err(|_| BackendError::BadFrame)?;
        let input = self.frame.ref_(&x).map_err(|_| BackendError::BadFrame)?;
        let output = self.frame.ref_(&y).map_err(|_| BackendError::BadFrame)?;
        let frame = &self.frame;
        let e = frame.encoder();
        self.primitives
            .rope(
                &e,
                &draft_ops::Ref { buf: &input.buf, off: input.off },
                &draft_ops::Ref { buf: &r.buf, off: r.off },
                &draft_ops::Ref { buf: &output.buf, off: output.off },
                &draft_ops::Rope {
                    rows: x.rows,
                    heads: p.heads,
                    dim: p.dim,
                    x_stride: x.stride,
                    y_stride: y.stride,
                    theta: p.theta as f32,
                },
            )
            .map_err(|_| BackendError::BadFrame)?;
        let frame = &self.frame;
        let e = frame.encoder();
        e.barrier();
        Ok(y)
    }

    fn swiglu_impl(
        &mut self,
        epoch: u64,
        g: View,
        u: View,
    ) -> Result<View, BackendError> {
        self.encoder(epoch)?;
        let y = self
            .frame
            .alloc(g.rows, g.width, DType::BF16)
            .map_err(|_| BackendError::BadFrame)?;
        let gate = self.frame.ref_(&g).map_err(|_| BackendError::BadFrame)?;
        let up = self.frame.ref_(&u).map_err(|_| BackendError::BadFrame)?;
        let output = self.frame.ref_(&y).map_err(|_| BackendError::BadFrame)?;
        let frame = &self.frame;
        let e = frame.encoder();
        self.primitives
            .swiglu(
                &e,
                &draft_ops::Ref { buf: &gate.buf, off: gate.off },
                &draft_ops::Ref { buf: &up.buf, off: up.off },
                &draft_ops::Ref { buf: &output.buf, off: output.off },
                &draft_ops::Activation::new(
                    g.rows,
                    g.width,
                    g.stride,
                    u.stride,
                    y.stride,
                ),
            )
            .map_err(|_| BackendError::BadFrame)?;
        let frame = &self.frame;
        let e = frame.encoder();
        e.barrier();
        Ok(y)
    }

    fn mask_rows_impl(
        &mut self,
        epoch: u64,
        x: View,
        first: u32,
        rows: u32,
    ) -> Result<View, BackendError> {
        self.encoder(epoch)?;
        if first > x.rows || rows > x.rows - first {
            return Err(BackendError::BadFrame);
        }
        let r = self.frame.ref_(&x).map_err(|_| BackendError::BadFrame)?;
        self.frame
            .add(
                Ref { buf: r.buf.clone(), off: r.off + first as usize * x.stride as usize * 2 },
                rows,
                x.width,
                x.stride,
                DType::BF16,
            )
            .map_err(|_| BackendError::BadFrame)
    }

    fn head_impl(
        &mut self,
        epoch: u64,
        x: View,
    ) -> Result<operators::Head, BackendError> {
        self.encoder(epoch)?;
        let y = self
            .frame
            .alloc(x.rows, self.head.linear.n, DType::BF16)
            .map_err(|_| BackendError::BadFrame)?;
        let input = self.frame.ref_(&x).map_err(|_| BackendError::BadFrame)?;
        let output = self.frame.ref_(&y).map_err(|_| BackendError::BadFrame)?;
        let target = unsafe { &mut *self.target };
        {
            let frame = &self.frame;
            let e = frame.encoder();
            target.kernels.quant(
                &e,
                &self.head.linear,
                &crate::glue_gpu::Ref { buffer: input.buf.clone(), offset: input.off },
                None,
                &target.frame.get(crate::gpu_frame::Field::Dims),
                &crate::glue_gpu::Ref { buffer: output.buf.clone(), offset: output.off },
                x.rows,
            )
            .map_err(|_| BackendError::BadFrame)?;
        }
        {
            let frame = &self.frame;
            let e = frame.encoder();
            e.barrier();
        }
        let token_ids = match &self.head.ids {
            Some(ids) => Some(
                self.frame
                    .add(
                        Ref::whole(ids.clone()),
                        1,
                        self.head.linear.n,
                        self.head.linear.n,
                        DType::U32,
                    )
                    .map_err(|_| BackendError::BadFrame)?,
            ),
            None => None,
        };
        Ok(operators::Head { logits: y, token_ids })
    }

    fn lattice_impl(
        &mut self,
        epoch: u64,
        h: operators::Head,
        projected: View,
        c: &Config,
    ) -> Result<operators::Lattice, BackendError> {
        self.encoder(epoch)?;
        let output = self
            .frame
            .alloc(
                h.logits.rows,
                std::mem::size_of::<tensorfold_core::bf16_topk::Row>() as u32,
                DType::U8,
            )
            .map_err(|_| BackendError::BadFrame)?;
        let logits = self.frame.ref_(&h.logits).map_err(|_| BackendError::BadFrame)?;
        let out = self.frame.ref_(&output).map_err(|_| BackendError::BadFrame)?;
        {
            let frame = &self.frame;
            let e = frame.encoder();
            self.topk
                .encode(
                    &e,
                    &bf16_topk_gpu::Ref { buf: &logits.buf, off: logits.off },
                    &bf16_topk_gpu::Ref { buf: &out.buf, off: out.off },
                    tensorfold_core::bf16_topk::Params {
                        rows: h.logits.rows,
                        vocab: h.logits.width,
                        k: c.topk,
                        stride: h.logits.stride,
                    },
                )
                .map_err(|_| BackendError::BadFrame)?;
        }
        {
            let frame = &self.frame;
            let e = frame.encoder();
            e.barrier();
        }
        if self.frame.finish().is_err() {
            self.failed = true;
            return Err(BackendError::BadFrame);
        }
        runtime_lattice::read(&self.frame, &output, &projected, c, &h)
            .map_err(|_| BackendError::BadFrame)
    }
}

impl operators::Ops for Backend {
    fn begin(&mut self) -> Result<u64, operators::Error> {
        if self.failed {
            return Err(operators::Error::DraftBackendFailed);
        }
        self.frame.begin().map_err(|_| operators::Error::DraftFrameNotActive)
    }

    fn release(&mut self, epoch: u64) {
        if epoch == self.frame.epoch() {
            self.frame.release();
        }
    }

    fn project(
        &mut self,
        epoch: u64,
        x: View,
        w: Tensor<'_>,
        mode: Mode,
    ) -> Result<View, operators::Error> {
        self.project_impl(epoch, x, &w, mode)
            .map_err(operators::Error::from)
    }

    fn norm(
        &mut self,
        epoch: u64,
        x: View,
        p: operators::Norm<'_>,
    ) -> Result<View, operators::Error> {
        self.norm_impl(epoch, x, &p)
            .map_err(operators::Error::from)
    }

    fn embed(
        &mut self,
        epoch: u64,
        _w: crate::dflash::weights::Linear<'_>,
        ids: &[u32],
    ) -> Result<View, operators::Error> {
        self.embed_impl(epoch, ids)
            .map_err(operators::Error::from)
    }

    fn conv(
        &mut self,
        epoch: u64,
        x: View,
        p: operators::Conv<'_>,
    ) -> Result<View, operators::Error> {
        self.conv_impl(epoch, x, &p)
            .map_err(operators::Error::from)
    }

    fn rope(
        &mut self,
        epoch: u64,
        x: View,
        p: operators::Rotary<'_>,
    ) -> Result<View, operators::Error> {
        self.rope_impl(epoch, x, &p)
            .map_err(operators::Error::from)
    }

    fn attention(
        &mut self,
        epoch: u64,
        p: operators::Attention<'_>,
    ) -> Result<View, operators::Error> {
        runtime_context::attention(self, epoch, &p)
    }

    fn swiglu(
        &mut self,
        epoch: u64,
        gate: View,
        up: View,
    ) -> Result<View, operators::Error> {
        self.swiglu_impl(epoch, gate, up)
            .map_err(operators::Error::from)
    }

    fn mask_rows(
        &mut self,
        epoch: u64,
        x: View,
        start: u32,
        count: u32,
    ) -> Result<View, operators::Error> {
        self.mask_rows_impl(epoch, x, start, count)
            .map_err(operators::Error::from)
    }

    fn head(
        &mut self,
        epoch: u64,
        _w: crate::dflash::weights::Linear<'_>,
        x: View,
    ) -> Result<operators::Head, operators::Error> {
        self.head_impl(epoch, x)
            .map_err(operators::Error::from)
    }

    fn lattice(
        &mut self,
        epoch: u64,
        head: operators::Head,
        hidden: View,
        c: &Config,
    ) -> Result<operators::Lattice, operators::Error> {
        self.lattice_impl(epoch, head, hidden, c)
            .map_err(operators::Error::from)
    }

    fn context_begin(
        &mut self,
        current: operators::Context,
    ) -> Result<u64, operators::Error> {
        runtime_context::begin(self, current)
    }

    fn context_append(
        &mut self,
        transaction: u64,
        epoch: u64,
        layer: u32,
        keys: View,
        values: View,
        positions: &[u64],
    ) -> Result<(), operators::Error> {
        runtime_context::append(self, transaction, epoch, layer, keys, values, positions)
    }

    fn context_stage(
        &mut self,
        transaction: u64,
        epoch: u64,
        next: operators::Context,
    ) -> Result<(), operators::Error> {
        runtime_context::stage(self, transaction, epoch, next)
    }

    fn context_commit(
        &mut self,
        transaction: u64,
        epoch: u64,
        next: operators::Context,
    ) -> Result<(), operators::Error> {
        runtime_context::commit(self, transaction, epoch, next)
    }

    fn context_abort(&mut self, transaction: u64) {
        runtime_context::abort(self, transaction)
    }
}

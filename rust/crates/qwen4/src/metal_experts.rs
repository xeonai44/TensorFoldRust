//! The routed-expert ABI records, the routed tensor check and the MoE owner.
//!
//! Port of `families/qwen4/metal_experts.zig` (103 lines): the [`Route`] and
//! [`Mix`] records `moe_route.metal` reads, `checked`, and the `Experts`
//! struct over the ported TFQ5 store and MoE pipelines.

use crate::arena::{Kind, Tensor};
use crate::config::Config;
use crate::fields::Problem;
use crate::moe_geometry;
use crate::moe_quant::{self, MoeError};
use tensorfold_core::tfq5_metal::{self, MoePipelines, Ref, encode_moe};
use tensorfold_core::tfq5_metal_store::{self, OwnedMoeLayer, StoreError, load_moe_layer_rank};
use tensorfold_core::tfq5_mixed::MoeActMode;
use std::path::Path;
use tensorfold_metal::{Buffer, CompileOptions, Device, Encoder, Library, Pipeline};

/// These scalar fields mirror the constant buffers in moe_route.metal
/// (metal_experts.zig:5 Route).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Route {
    pub width: u32,
    pub top: u32,
    pub rows: u32,
    pub logits: u32,
    pub picks: u32,
    pub weights: u32,
}

/// (metal_experts.zig:6 Mix).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mix {
    pub width: u32,
    pub rows: u32,
    pub experts: u32,
    pub weights: u32,
    pub shared: u32,
    pub gate: u32,
    pub out: u32,
}

/// A device buffer's byte length (upstream's `t.buffer.length()`).
pub trait BufferLen {
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl BufferLen for tensorfold_metal::Buffer {
    fn len(&self) -> usize {
        self.len
    }
}

/// A routed tensor's shape checked, then its allocated element count
/// (metal_experts.zig:9 checked).
///
/// # Errors
/// [`MoeError::Qwen4RouterShape`] for a mismatched row/width/kind, or the
/// arena's extent refusal when the allocation cannot hold the view.
pub(crate) fn checked<Buf: Clone + BufferLen>(
    t: &Tensor<Buf>,
    rows: usize,
    width: usize,
    kind: Kind,
) -> Result<u32, MoeError> {
    moe_quant::shape(t, rows, width, kind)?;
    t.allocated_elements(t.buffer.len())
        .map_err(MoeError::Arena)
}

/// The routed geometry a load or forward needs (the `g.c` fields
/// metal_experts.zig reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub experts: usize,
    pub top_k: usize,
}

impl Shape {
    /// A shape admitting the packed router (moe_quant.zig:15's geometry) and
    /// 128-aligned expert widths.
    ///
    /// # Errors
    /// [`MoeError::Qwen4RouterGeometry`] off 256 experts by 8 picks,
    /// [`MoeError::Qwen4RouterShape`] for a zero or unaligned width.
    pub fn new(
        layers: usize,
        hidden: usize,
        intermediate: usize,
        experts: usize,
        top_k: usize,
    ) -> Result<Shape, MoeError> {
        if experts != moe_geometry::EXPERTS || top_k != moe_geometry::TOP {
            return Err(MoeError::Qwen4RouterGeometry);
        }
        if hidden == 0 || intermediate == 0 || hidden % 128 != 0 || intermediate % 128 != 0 {
            return Err(MoeError::Qwen4RouterShape);
        }
        Ok(Shape {
            layers,
            hidden,
            intermediate,
            experts,
            top_k,
        })
    }

    /// The shape an admitted config carries.
    pub fn from_config(c: &Config) -> Result<Shape, MoeError> {
        Shape::new(c.layers, c.hidden, c.intermediate, c.experts, c.top_k)
    }
}

/// Why a MoE owner does not load: the store's or shard's refusal (with the
/// file recorded in the problem), a pipeline's, or the thread limit.
#[derive(Debug)]
pub enum LoadError {
    Moe(MoeError),
    Pipeline(tfq5_metal::PipelineError),
    Qwen4RouteThreadLimit,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Moe(e) => e.fmt(f),
            LoadError::Pipeline(e) => e.fmt(f),
            LoadError::Qwen4RouteThreadLimit => f.write_str("Qwen4RouteThreadLimit"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<MoeError> for LoadError {
    fn from(e: MoeError) -> Self {
        LoadError::Moe(e)
    }
}

impl From<tfq5_metal::PipelineError> for LoadError {
    fn from(e: tfq5_metal::PipelineError) -> Self {
        LoadError::Pipeline(e)
    }
}

/// Why a forward fails: the routed check, the MoE launch's geometry, or the
/// TFQ5 encoder's.
#[derive(Debug)]
pub enum ForwardError {
    Moe(MoeError),
    Tfq5(tensorfold_core::tfq5_format::Error),
}

impl std::fmt::Display for ForwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ForwardError::Moe(e) => e.fmt(f),
            ForwardError::Tfq5(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for ForwardError {}

impl From<MoeError> for ForwardError {
    fn from(e: MoeError) -> Self {
        ForwardError::Moe(e)
    }
}

impl From<tensorfold_core::tfq5_format::Error> for ForwardError {
    fn from(e: tensorfold_core::tfq5_format::Error) -> Self {
        ForwardError::Tfq5(e)
    }
}

fn cause(e: &StoreError) -> MoeError {
    match e {
        StoreError::Io(io) if io.kind() == std::io::ErrorKind::NotFound => MoeError::FileNotFound,
        StoreError::Tfq5(t) => MoeError::Other(t.to_string()),
        StoreError::Tp(t) => MoeError::Other(t.to_string()),
        StoreError::Io(io) => MoeError::Other(io.to_string()),
        StoreError::DuplicateTfq5Tensor => MoeError::Other("DuplicateTfq5Tensor".to_owned()),
    }
}

/// The routed MoE owner: the shared tables, the fused MoE pipelines, the
/// router pipelines and the per-layer packed experts
/// (metal_experts.zig:14 Experts). Its teardown is its drop.
pub struct Experts {
    pub tables: Buffer,
    pub moe: MoePipelines,
    pub route: Pipeline,
    pub mix: Pipeline,
    pub layers: Vec<OwnedMoeLayer>,
}

impl Experts {
    /// The tables, pipelines and every layer's packed experts loaded
    /// (metal_experts.zig:23 load). The dense shards are read where they are
    /// needed; this owner holds the MoE ones.
    ///
    /// # Errors
    /// A missing or invalid tables/shard file (recorded in `problem`), a
    /// pipeline compile, or the route/mix thread limit.
    pub fn load(
        device: &Device,
        dir: &Path,
        shape: Shape,
        problem: &mut Problem,
    ) -> Result<Experts, LoadError> {
        let tables = tfq5_metal_store::load_tables(device, dir)
            .map_err(|e| LoadError::Moe(moe_quant::file_error(problem, tfq5_metal_store::TABLES, cause(&e))))?;
        let moe = MoePipelines::load(device)?;
        let text = crate::limits_sources::moe_source();
        let lib = Library::from_source(device, &text, CompileOptions::mlx())
            .map_err(|e| LoadError::Pipeline(tfq5_metal::PipelineError::Compile(e)))?;
        let route = lib
            .pipeline(device, "q4_route", false)
            .map_err(|e| LoadError::Pipeline(tfq5_metal::PipelineError::Compile(e)))?;
        let mix = lib
            .pipeline(device, "q4_mix", false)
            .map_err(|e| LoadError::Pipeline(tfq5_metal::PipelineError::Compile(e)))?;
        // forward dispatches route one thread a group and mix 128
        if route.max_threads() < 1 || mix.max_threads() < 128 {
            return Err(LoadError::Qwen4RouteThreadLimit);
        }
        let mut layers = Vec::with_capacity(shape.layers);
        for i in 0..shape.layers {
            let name = moe_quant::shard_name(i);
            let path = dir.join(&name);
            let layer = load_moe_layer_rank(
                device,
                &path,
                &tables,
                shape.experts as u32,
                shape.hidden as u32,
                shape.intermediate as u32,
                1,
                0,
            )
            .map_err(|e| LoadError::Moe(moe_quant::file_error(problem, &name, cause(&e))))?;
            layers.push(layer);
        }
        Ok(Experts {
            tables,
            moe,
            route,
            mix,
            layers,
        })
    }

    /// One layer's routed MoE on the encoder (metal_experts.zig:64 forward).
    ///
    /// # Errors
    /// [`MoeError::Qwen4RouterShape`] for a layer past the loaded ones or a
    /// routed tensor's wrong shape, or the MoE launch's geometry.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        e: &Encoder<'_>,
        shape: Shape,
        layer: usize,
        x: Tensor<Buffer>,
        logits: Tensor<Buffer>,
        shared_gate: Tensor<Buffer>,
        shared: Tensor<Buffer>,
        picks: Tensor<Buffer>,
        weights: Tensor<Buffer>,
        acts: Tensor<Buffer>,
        expert_out: Tensor<Buffer>,
        y: Tensor<Buffer>,
    ) -> Result<(), ForwardError> {
        let rows = x.rows;
        let hidden = shape.hidden;
        let top = shape.top_k;
        if layer >= self.layers.len() {
            return Err(ForwardError::Moe(MoeError::Qwen4RouterShape));
        }
        let _ = checked(&x, rows, hidden, Kind::Bf16)?;
        let act_width = top
            .checked_mul(shape.intermediate)
            .ok_or(MoeError::Qwen4RouterShape)?;
        let _ = checked(&acts, rows, act_width, Kind::Bf16)?;
        let route = Route {
            width: moe_geometry::EXPERTS as u32,
            top: top as u32,
            rows: rows as u32,
            logits: checked(&logits, rows, moe_geometry::EXPERTS, Kind::Bf16)?,
            picks: checked(&picks, rows, top, Kind::I32)?,
            weights: checked(&weights, rows, top, Kind::Bf16)?,
        };
        let mix = Mix {
            width: hidden as u32,
            rows: route.rows,
            experts: checked(
                &expert_out,
                rows,
                top.checked_mul(hidden)
                    .ok_or(MoeError::Qwen4RouterShape)?,
                Kind::Bf16,
            )?,
            weights: route.weights,
            shared: checked(&shared, rows, hidden, Kind::Bf16)?,
            gate: checked(&shared_gate, rows, 1, Kind::Bf16)?,
            out: checked(&y, rows, hidden, Kind::Bf16)?,
        };
        e.set_pipeline(&self.route);
        for (t, i) in [(&logits, 0), (&picks, 1), (&weights, 2)] {
            e.set_buffer(&t.buffer, t.offset, i);
        }
        e.set_value(&route, 3);
        e.dispatch((rows as u64, 1, 1), (1, 1, 1));
        e.barrier();
        encode_moe(
            &self.moe,
            e,
            &self.layers[layer].layer,
            &tensor_ref(&x),
            x.width as u32,
            &tensor_ref(&picks),
            top as u32,
            &tensor_ref(&acts),
            &tensor_ref(&expert_out),
            top as u32,
            rows as u32,
            top as u32,
            MoeActMode::SwigluPlain,
            0.0,
            0.0,
            false,
            false,
            false,
        )?;
        e.set_pipeline(&self.mix);
        for (t, i) in [
            (&expert_out, 0),
            (&weights, 1),
            (&shared, 2),
            (&shared_gate, 3),
            (&y, 4),
        ] {
            e.set_buffer(&t.buffer, t.offset, i);
        }
        e.set_value(&mix, 5);
        e.dispatch((hidden as u64, rows as u64, 1), (128, 1, 1));
        e.barrier();
        Ok(())
    }
}

/// A tensor's buffer and offset (metal_experts.zig:61 ref).
fn tensor_ref(t: &Tensor<Buffer>) -> Ref {
    Ref {
        buf: t.buffer.clone(),
        off: t.offset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::tfq5_format::{FLAG_HAS_SU, FLAG_HAS_SV, FORMAT_VERSION, MAGIC_TFP5, Tfp5TensorMeta, build_canonical_pwv5};
    use std::path::PathBuf;
    use tensorfold_metal::Gpu;
    use tensorfold_metal::command_session::Session;
    use tensorfold_metal::command_session_metal::MetalSurface;

    fn put_u32(bytes: &mut [u8], off: usize, value: u32) {
        bytes[off..off + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u64(bytes: &mut [u8], off: usize, value: u64) {
        bytes[off..off + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn write_meta(buf: &mut [u8], off: usize, m: &Tfp5TensorMeta) {
        buf[off..off + 56].copy_from_slice(&m.name);
        for (i, v) in [
            m.r, m.c, m.orig_r, m.orig_c, m.rate_x2, m.flags, m.sc_off, m.su_off, m.sv_off,
            m.snr_db.to_bits(),
        ]
        .into_iter()
        .enumerate()
        {
            put_u32(buf, off + 56 + 4 * i, v);
        }
        for (i, v) in [m.word_off, m.word_count, m.weight_xxh64, m.block_meta_off]
            .into_iter()
            .enumerate()
        {
            put_u64(buf, off + 96 + 8 * i, v);
        }
    }

    /// The upstream fixture's buffer: a byte length.
    #[derive(Clone, Copy)]
    struct Mock {
        len: usize,
    }

    impl BufferLen for Mock {
        fn len(&self) -> usize {
            self.len
        }
    }

    /// The records keep moe_route.metal's constant-buffer layouts, and a
    /// routed tensor is checked before it can reach a kernel.
    /// (metal_experts.zig carries no test; this walk pins the ABI and the
    /// check.)
    #[test]
    fn the_route_records_keep_the_kernels_layout_and_the_tensor_check() {
        assert_eq!(std::mem::size_of::<Route>(), 24);
        assert_eq!(std::mem::size_of::<Mix>(), 28);
        let good = Tensor {
            buffer: Mock { len: 256 },
            offset: 16,
            rows: 2,
            width: 8,
            kind: Kind::I32,
            allocation_bytes: 64,
        };
        assert_eq!(checked(&good, 2, 8, Kind::I32), Ok(16));
        assert_eq!(
            checked(&good, 3, 8, Kind::I32),
            Err(MoeError::Qwen4RouterShape)
        );
        assert_eq!(
            checked(&good, 2, 8, Kind::Bf16),
            Err(MoeError::Qwen4RouterShape)
        );
        let mut short = good.clone();
        short.allocation_bytes -= 4;
        assert_eq!(
            checked(&short, 2, 8, Kind::I32),
            Err(MoeError::Arena(crate::arena::ArenaError::Qwen4RouterExtent))
        );
        let mut truncated = good;
        truncated.buffer.len = 79;
        assert_eq!(
            checked(&truncated, 2, 8, Kind::I32),
            Err(MoeError::Arena(crate::arena::ArenaError::Qwen4RouterExtent))
        );
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-qwen4-{tag}-{}-{now}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// One shard of `experts` at 128x128 rate 6, gate/up/down named, zero
    /// weights: the loader's full shape without the 300 MB of a real width.
    fn full_moe_shard(experts: usize) -> Vec<u8> {
        let n = experts * 3;
        let words = 1536u64;
        let off_meta = 64u64;
        let meta_end = off_meta + n as u64 * 128;
        let off_scales = tensorfold_core::tfq5_format::align_up16k(meta_end);
        let off_su_sv = tensorfold_core::tfq5_format::align_up16k(off_scales + n as u64 * 2);
        let su_sv_halfs = n as u64 * 256;
        let off_weights = off_su_sv + su_sv_halfs * 2;
        let mut buf = vec![0u8; (off_weights + n as u64 * words * 4) as usize];
        put_u32(&mut buf, 0, MAGIC_TFP5);
        put_u32(&mut buf, 4, FORMAT_VERSION);
        put_u32(&mut buf, 8, n as u32);
        put_u64(&mut buf, 16, off_meta);
        put_u64(&mut buf, 24, off_scales);
        put_u64(&mut buf, 32, off_su_sv);
        put_u64(&mut buf, 40, off_weights);
        put_u64(&mut buf, 48, n as u64);
        put_u64(&mut buf, 56, n as u64 * words);
        for i in 0..n {
            let head = format!("e{}.", i / 3);
            let leaf: &[u8] = [b"gate".as_slice(), b"up", b"down"][i % 3];
            let mut name = [0u8; 56];
            name[..head.len()].copy_from_slice(head.as_bytes());
            name[head.len()..head.len() + leaf.len()].copy_from_slice(leaf);
            let m = Tfp5TensorMeta {
                name,
                r: 128,
                c: 128,
                orig_r: 128,
                orig_c: 128,
                rate_x2: 6,
                flags: FLAG_HAS_SU | FLAG_HAS_SV,
                sc_off: i as u32,
                su_off: i as u32 * 256,
                sv_off: i as u32 * 256 + 128,
                word_off: i as u64 * words,
                word_count: words,
                weight_xxh64: tensorfold_core::xxhash64::hash(0, &[0u8; 4 * 1536]),
                ..Tfp5TensorMeta::default()
            };
            write_meta(&mut buf, off_meta as usize + 128 * i, &m);
        }
        buf
    }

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

    /// A layer's routed MoE loads from a synthetic shard and runs on the GPU:
    /// route picks, the fused experts, then mix writes `y`
    /// (metal_experts.zig carries no test; this walk pins the whole path).
    #[test]
    fn the_experts_load_a_layer_and_run_the_routed_moe() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let dir = temp_dir("moe");
        std::fs::write(dir.join(tfq5_metal_store::TABLES), build_canonical_pwv5()).unwrap();
        std::fs::write(dir.join("moe_L00.tffp5"), full_moe_shard(256)).unwrap();
        let shape = Shape::new(1, 128, 128, 256, 8).unwrap();
        let mut problem = Problem::default();
        let experts = Experts::load(gpu.device(), &dir, shape, &mut problem).unwrap();
        assert_eq!(experts.layers.len(), 1);
        assert_eq!(experts.layers[0].layer.num_experts, 256);

        let rows = 1;
        let d = gpu.device();
        let x = tensor(d.buffer_with_len(rows * 128 * 2), rows, 128, Kind::Bf16);
        let logits = tensor(d.buffer_with_len(rows * 256 * 2), rows, 256, Kind::Bf16);
        let shared_gate = tensor(d.buffer_with_len(rows * 2), rows, 1, Kind::Bf16);
        let shared = tensor(d.buffer_with_len(rows * 128 * 2), rows, 128, Kind::Bf16);
        let picks = tensor(d.buffer_with_len(rows * 8 * 4), rows, 8, Kind::I32);
        let weights = tensor(d.buffer_with_len(rows * 8 * 2), rows, 8, Kind::Bf16);
        let acts = tensor(d.buffer_with_len(rows * 8 * 128 * 2), rows, 8 * 128, Kind::Bf16);
        let expert_out = tensor(d.buffer_with_len(rows * 8 * 128 * 2), rows, 8 * 128, Kind::Bf16);
        let y = tensor(d.buffer_with_len(rows * 128 * 2), rows, 128, Kind::Bf16);

        // a layer past the loaded ones refuses before the encoder sees it
        let mut session = Session::<MetalSurface>::init(gpu.queue());
        session.begin().unwrap();
        {
            let pass = session.encoder().unwrap();
            let enc = pass.encoder().unwrap();
            assert!(matches!(
                experts.forward(
                    &enc, shape, 1, x.clone(), logits.clone(), shared_gate.clone(),
                    shared.clone(), picks.clone(), weights.clone(), acts.clone(),
                    expert_out.clone(), y.clone()
                ),
                Err(ForwardError::Moe(MoeError::Qwen4RouterShape))
            ));
            // the full routed MoE
            experts
                .forward(
                    &enc, shape, 0, x, logits, shared_gate, shared, picks, weights, acts,
                    expert_out, y,
                )
                .unwrap();
        }
        session.submit().unwrap();
        session.drain().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

//! Backend-neutral placement keeps lexical tables mapped and uploads each
//! projection in its stored weight format.
//!
//! Port of `zig/src/families/qwen4/device_weights.zig` (330 lines): the
//! centered-norm naming, the packed-table shard math, and the `Placed`
//! placement that walks the weight census into device buffers through the
//! [`PlaceBackend`] trait.

use crate::config::{Config, NormWeights};
use crate::fields::{Problem, UnsupportedQwen4};
use crate::input_embedding::{Bytes, Held, Residency};
use crate::moe_quant::MoeError;
use crate::reader::Reader;
use crate::weights::{self, Sink, Want, WeightsError};
use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::Tensor;

/// The refusals the shard math raises (upstream's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardError {
    Qwen4MoeTableShardShape,
    Qwen4LookupShape,
    Overflow,
}

impl std::fmt::Display for ShardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ShardError::Qwen4MoeTableShardShape => "Qwen4MoeTableShardShape",
            ShardError::Qwen4LookupShape => "Qwen4LookupShape",
            ShardError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for ShardError {}

/// Whether the norm's weight is centered (HF's gamma minus one) by its
/// name (upstream device_weights.zig:11 centeredNorm).
pub fn centered_norm(name: &str) -> bool {
    [
        ".pre_fc_norm_embedding.weight",
        ".pre_fc_norm_hidden.weight",
        ".hc_norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        ".q_layernorm.weight",
        ".k_layernorm.weight",
        ".norm_key.weight",
        ".norm_query.weight",
        ".norm_conv.weight",
    ]
    .iter()
    .any(|tail| name.ends_with(tail))
}

/// The shard of a packed table holding row `id`; `first` is shard_0, whose
/// row count every shard shares (upstream device_weights.zig:18
/// packedShard).
pub fn packed_shard(first: &Tensor<'_>, id: usize, len: usize, parts: usize) -> Result<usize, ShardError> {
    if first.shape.len() != 2 || first.shape[0] == 0 || first.shape[1] != len {
        return Err(ShardError::Qwen4MoeTableShardShape);
    }
    let shard_id = id / first.shape[0];
    if shard_id >= parts {
        return Err(ShardError::Qwen4LookupShape);
    }
    Ok(shard_id)
}

/// Row `id`'s stored bytes in `part`, the shard `packed_shard` named for
/// it (upstream device_weights.zig:26 shardRow).
pub fn shard_row<'a>(
    first: &Tensor<'_>,
    part: &'a Tensor<'_>,
    id: usize,
    len: usize,
) -> Result<&'a [u8], ShardError> {
    if part.shape.len() != 2 || part.shape[0] != first.shape[0] || part.shape[1] != len {
        return Err(ShardError::Qwen4MoeTableShardShape);
    }
    let width = len
        .checked_mul(part.dtype.size())
        .ok_or(ShardError::Overflow)?;
    let start = (id % first.shape[0])
        .checked_mul(width)
        .ok_or(ShardError::Overflow)?;
    if start > part.data.len() || width > part.data.len() - start {
        return Err(ShardError::Qwen4MoeTableShardShape);
    }
    Ok(&part.data[start..][..width])
}

/// The device the placement runs over (upstream's `B`): the embedding
/// backend's allocate/upload/release plus a drain.
pub trait PlaceBackend: crate::input_embedding::EmbeddingBackend {
    fn drain(&mut self) -> Result<(), crate::node_trace::Fail>;
}

/// One placed projection: its three device buffers and the kernel params
/// (upstream device_weights.zig:38 Matrix).
#[derive(Clone, Copy, Debug)]
pub struct Matrix<Buf> {
    pub weight: Buf,
    pub scales: Buf,
    pub biases: Buf,
    pub params: tensorfold_core::weight_only::Params,
}

/// What part of the checkpoint a walk places (upstream device_weights.zig:58
/// Part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Model,
    Mtp,
}

/// The placement's refusals: the census's, the MoE files', the shard
/// math's, the reader's, and its own named ones.
#[derive(Debug)]
pub enum PlaceError {
    Unsupported,
    Weights(WeightsError),
    Moe(MoeError),
    Shard(ShardError),
    Reader(String),
    Quant(tensorfold_core::quant::types::Error),
    /// upstream's named errors (the string is its spelling)
    Named(&'static str),
    Backend(String),
    WeightsDoNotFit,
    PlacementChanged,
    Overflow,
}

impl std::fmt::Display for PlaceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlaceError::Unsupported => f.write_str("UnsupportedQwen4"),
            PlaceError::Weights(e) => write!(f, "{e}"),
            PlaceError::Moe(e) => write!(f, "{e}"),
            PlaceError::Shard(e) => write!(f, "{e}"),
            PlaceError::Reader(e) => f.write_str(e),
            PlaceError::Quant(e) => write!(f, "{e}"),
            PlaceError::Named(n) => f.write_str(n),
            PlaceError::Backend(e) => f.write_str(e),
            PlaceError::WeightsDoNotFit => f.write_str("Qwen4WeightsDoNotFit"),
            PlaceError::PlacementChanged => f.write_str("Qwen4PlacementChanged"),
            PlaceError::Overflow => f.write_str("Overflow"),
        }
    }
}

impl std::error::Error for PlaceError {}

impl From<WeightsError> for PlaceError {
    fn from(e: WeightsError) -> Self {
        PlaceError::Weights(e)
    }
}

impl From<MoeError> for PlaceError {
    fn from(e: MoeError) -> Self {
        PlaceError::Moe(e)
    }
}

impl From<ShardError> for PlaceError {
    fn from(e: ShardError) -> Self {
        PlaceError::Shard(e)
    }
}

impl From<crate::reader::ReaderError> for PlaceError {
    fn from(e: crate::reader::ReaderError) -> Self {
        PlaceError::Reader(e.to_string())
    }
}

impl From<UnsupportedQwen4> for PlaceError {
    fn from(_: UnsupportedQwen4) -> Self {
        PlaceError::Unsupported
    }
}

impl From<tensorfold_core::quant::types::Error> for PlaceError {
    fn from(e: tensorfold_core::quant::types::Error) -> Self {
        PlaceError::Quant(e)
    }
}

/// The placement: the reader's tensors uploaded in their stored formats,
/// the matrices and vectors keyed by name, and the input embedding's held
/// placement (upstream device_weights.zig:35 Placed).
pub struct Placed<'a, B: PlaceBackend> {
    pub backend: Option<&'a mut B>,
    pub reader: &'a Reader,
    pub c: &'a Config,
    pub matrices: std::collections::HashMap<String, Matrix<B::Buffer>>,
    pub vectors: std::collections::HashMap<String, B::Buffer>,
    allocations: Vec<B::Buffer>,
    dummy: Option<B::Buffer>,
    pub bytes: u64,
    dry: bool,
    pub input: Held<B>,
    pub embedding_bytes: Bytes,
    dropped: bool,
}

impl<'a, B: PlaceBackend> Placed<'a, B> {
    fn bare(reader: &'a Reader, c: &'a Config) -> Placed<'a, B> {
        Placed {
            backend: None,
            reader,
            c,
            matrices: std::collections::HashMap::new(),
            vectors: std::collections::HashMap::new(),
            allocations: Vec::new(),
            dummy: None,
            bytes: 0,
            dry: true,
            input: Held::default(),
            embedding_bytes: Bytes::default(),
            dropped: false,
        }
    }

    fn device(&mut self) -> &mut B {
        self.backend
            .as_deref_mut()
            .expect("a device-backed placement")
    }

    fn walk(&mut self, part: Part, problem: &mut Problem) -> Result<(), PlaceError> {
        let c = self.c;
        let ns = self.reader.namespace;
        let packed = self.reader.stats.packed_ple;
        let shared = self.reader.stats.shared_expert;
        match part {
            Part::Model => weights::walk_layout(c, ns, packed, shared, self, problem)
                .map_err(PlaceError::from),
            Part::Mtp => weights::walk_mtp(c, self, problem).map_err(PlaceError::from),
        }
    }

    /// The model's placed bytes (the dry walk).
    pub fn measure(reader: &'a Reader, c: &'a Config, problem: &mut Problem) -> Result<u64, PlaceError> {
        Self::measure_part(reader, c, Part::Model, problem)
    }

    pub fn measure_part(
        reader: &'a Reader,
        c: &'a Config,
        part: Part,
        problem: &mut Problem,
    ) -> Result<u64, PlaceError> {
        let mut out = Self::bare(reader, c);
        out.add_bytes(4)?;
        out.walk(part, problem)?;
        Ok(out.bytes)
    }

    pub fn open(
        backend: &'a mut B,
        reader: &'a Reader,
        c: &'a Config,
        budget: u64,
        problem: &mut Problem,
    ) -> Result<Placed<'a, B>, PlaceError> {
        Self::open_part_for(backend, reader, c, Part::Model, budget, Residency::Auto, problem)
    }

    pub fn open_part(
        backend: &'a mut B,
        reader: &'a Reader,
        c: &'a Config,
        part: Part,
        budget: u64,
        problem: &mut Problem,
    ) -> Result<Placed<'a, B>, PlaceError> {
        Self::open_part_for(backend, reader, c, part, budget, Residency::Auto, problem)
    }

    pub fn measure_for(
        reader: &'a Reader,
        c: &'a Config,
        mode: Residency,
        problem: &mut Problem,
    ) -> Result<u64, PlaceError> {
        let embedding = crate::input_embedding::measure::<B>(reader, c, mode, problem)?;
        let extra = if mode == Residency::Device && !c.tie_embeddings {
            embedding.device
        } else {
            0
        };
        Self::measure(reader, c, problem)?
            .checked_add(extra)
            .ok_or(PlaceError::Overflow)
    }

    pub fn open_for(
        backend: &'a mut B,
        reader: &'a Reader,
        c: &'a Config,
        budget: u64,
        mode: Residency,
        problem: &mut Problem,
    ) -> Result<Placed<'a, B>, PlaceError> {
        Self::open_part_for(backend, reader, c, Part::Model, budget, mode, problem)
    }

    /// The whole path counted before the first allocation, then placed and
    /// re-counted (the dry walk and the device walk must agree)
    /// (upstream device_weights.zig:91 openPartFor).
    pub fn open_part_for(
        backend: &'a mut B,
        reader: &'a Reader,
        c: &'a Config,
        part: Part,
        budget: u64,
        mode: Residency,
        problem: &mut Problem,
    ) -> Result<Placed<'a, B>, PlaceError> {
        let mut out = Self::bare(reader, c);
        out.backend = Some(backend);
        if part == Part::Model {
            out.embedding_bytes =
                crate::input_embedding::measure::<B>(reader, c, mode, problem)?;
            if !B::MAPPED && mode == Residency::Host {
                return Err(problem
                    .reject("--embedding-residency host: backend has no mapped-host storage")
                    .into());
            }
        }
        // The whole path is counted before the first device allocation,
        // including widened scalar vectors.
        out.add_bytes(4)?;
        out.walk(part, problem)?;
        let added = part == Part::Model && mode == Residency::Device && !c.tie_embeddings;
        if added {
            out.add_bytes(crate::input_embedding::weight(reader)?.data.len())?;
        }
        if out.bytes > budget {
            return Err(PlaceError::WeightsDoNotFit);
        }
        let expected = out.bytes;
        out.bytes = 0;
        out.dry = false;
        out.dummy = Some(out.put(&[0, 0, 0, 0])?);
        out.walk(part, problem)?;
        if part == Part::Model {
            let tied: Option<B::Buffer> = if c.tie_embeddings {
                Some(
                    out.matrices
                        .get(&format!("{}embed_tokens", reader.namespace.prefix()))
                        .expect("the embedding was placed")
                        .weight,
                )
            } else {
                None
            };
            let held = Held::open(
                out.backend.as_deref_mut().expect("the device"),
                reader,
                mode,
                tied,
                problem,
            )?;
            out.input = held;
            if added {
                out.add_bytes(crate::input_embedding::weight(reader)?.data.len())?;
            }
        }
        if out.bytes != expected {
            return Err(PlaceError::PlacementChanged);
        }
        Ok(out)
    }

    fn stack(&mut self, name: &str, want: Want) -> Result<(), PlaceError> {
        let t = self
            .reader
            .get(name)
            .map_err(|e| PlaceError::Reader(e.to_string()))?;
        let experts = want.shape.dims[0];
        let rows = want.shape.dims[1];
        let k = want.shape.dims[2];
        let fused = rows == 2 * self.c.intermediate && k == self.c.hidden;
        let parts: usize = if fused { 2 } else { 1 };
        let n = rows / parts;
        let bytes = n * k * 2;
        if t.data.len() != experts * parts * bytes {
            return Err(PlaceError::Named("Qwen4ExpertStackShape"));
        }
        for e in 0..experts {
            for j in 0..parts {
                let slice = &t.data[(e * parts + j) * bytes..][..bytes];
                if self.dry {
                    self.add_bytes(bytes)?;
                    continue;
                }
                let key = if fused {
                    format!("{name}.{e}.{}", if j == 0 { "gate" } else { "up" })
                } else {
                    format!("{name}.{e}")
                };
                let p = tensorfold_core::weight_only::Params {
                    rows: 1,
                    n: n as i32,
                    k: k as i32,
                    format: tensorfold_core::weight_only::Format::Bf16,
                    group: 64,
                    scale_kind: tensorfold_core::weight_only::Scale::Bf16,
                    global_scale: 1.0,
                    ..Default::default()
                };
                tensorfold_core::weight_only::validate(p)
                    .map_err(|_| PlaceError::Named("WeightOnlyShape"))?;
                let weight = self.put(slice)?;
                let dummy = self.dummy.expect("the device's dummy");
                self.matrices.insert(
                    key,
                    Matrix {
                        weight,
                        scales: dummy,
                        biases: dummy,
                        params: p,
                    },
                );
            }
        }
        Ok(())
    }

    fn add_bytes(&mut self, len: usize) -> Result<(), PlaceError> {
        self.bytes = self
            .bytes
            .checked_add(B::allocation_bytes(len))
            .ok_or(PlaceError::Overflow)?;
        Ok(())
    }

    fn put(&mut self, bytes: &[u8]) -> Result<B::Buffer, PlaceError> {
        self.add_bytes(bytes.len())?;
        let buffer = self
            .device()
            .upload(bytes)
            .map_err(|e| PlaceError::Backend(e.to_string()))?;
        self.allocations.push(buffer);
        Ok(buffer)
    }

    fn tensor(&self, name: &str, tail: &str) -> Result<tensorfold_safetensors::Tensor<'_>, PlaceError> {
        self.reader
            .get(&format!("{name}.{tail}"))
            .map_err(|e| PlaceError::Reader(e.to_string()))
    }

    fn raw(&mut self, name: &str, tail: &str) -> Result<Option<B::Buffer>, PlaceError> {
        let (len, data) = {
            let t = self.tensor(name, tail)?;
            (t.data.len(), t.data.to_vec())
        };
        if self.dry {
            self.add_bytes(len)?;
            return Ok(None);
        }
        Ok(Some(self.put(&data)?))
    }

    fn packed_table(&self, name: &str) -> bool {
        self.c.experts > 0 && name.ends_with(".ngram_embedding")
    }

    /// Row `id` of a packed table: its shard and the row's stored bytes.
    fn packed_row(
        &self,
        name: &str,
        id: usize,
        len: usize,
    ) -> Result<(DType, Vec<u8>), PlaceError> {
        let first = self.tensor(name, "shard_0.weight")?;
        let shard_id = packed_shard(&first, id, len, self.c.ngram_parts)?;
        let part = self.tensor(name, &format!("shard_{shard_id}.weight"))?;
        let row = shard_row(&first, &part, id, len)?;
        Ok((part.dtype, row.to_vec()))
    }

    /// The stored bytes `lookup` reads for row `id` where they are one
    /// range (packed shards, BF16, FP8); else None (upstream
    /// device_weights.zig:231 rowBytes).
    pub fn row_bytes(
        &mut self,
        name: &str,
        id: usize,
        len: usize,
        problem: &mut Problem,
    ) -> Result<Option<Vec<u8>>, PlaceError> {
        if self.packed_table(name) {
            return Ok(Some(self.packed_row(name, id, len)?.1));
        }
        let w = self.tensor(name, "weight")?;
        if w.shape.len() != 2 || id >= w.shape[0] || w.shape[1] != len {
            return Ok(None);
        }
        let size: usize = match self.c.quant.of(name, problem)?.format {
            crate::quant::Format::Bf16 => 2,
            crate::quant::Format::Fp8 => 1,
            _ => return Ok(None),
        };
        let width = len.checked_mul(size).ok_or(PlaceError::Overflow)?;
        let start = id.checked_mul(width).ok_or(PlaceError::Overflow)?;
        if start > w.data.len() || width > w.data.len() - start {
            return Ok(None);
        }
        Ok(Some(w.data[start..][..width].to_vec()))
    }

    /// The checkpoint's row is a lookup, not a projection: only the
    /// selected row is decoded and staged (upstream device_weights.zig:246
    /// lookup).
    pub fn lookup(
        &mut self,
        name: &str,
        id: usize,
        out: &mut [u16],
        problem: &mut Problem,
    ) -> Result<(), PlaceError> {
        use tensorfold_core::quant::fp8;
        use tensorfold_core::quant::nvfp4;
        if self.packed_table(name) {
            let (part_dtype, row) = self.packed_row(name, id, out.len())?;
            if self.reader.stats.packed_ple == crate::weights::PackedPle::Bf16 {
                if part_dtype != DType::BF16 {
                    return Err(PlaceError::Named("Qwen4MoeTableShardShape"));
                }
                for (v, i) in out.iter_mut().zip(0..) {
                    *v = u16::from_le_bytes(row[i * 2..][..2].try_into().expect("2 bytes"));
                }
                return Ok(());
            }
            if part_dtype != DType::F8E4M3 {
                return Err(PlaceError::Named("Qwen4MoeTableShardShape"));
            }
            let scale = scalar(&self.tensor(name, "weight_scale")?, 0);
            if !scale.is_finite() || scale <= 0.0 {
                return Err(PlaceError::Named("Qwen4ScaleStorage"));
            }
            for (v, code) in out.iter_mut().zip(&row) {
                *v = tensorfold_core::quant::convert::bf16((fp8::e4m3(*code) as f32) * scale);
            }
            return Ok(());
        }
        let w = self.tensor(name, "weight")?;
        if w.shape.len() != 2 {
            return Err(PlaceError::Named("Qwen4LookupShape"));
        }
        if id >= w.shape[0] {
            return Err(PlaceError::Named("TokenOutOfRange"));
        }
        let recipe = self.c.quant.of(name, problem)?;
        let width = out.len();
        let stored_width = match recipe.format {
            crate::quant::Format::Bf16 | crate::quant::Format::Fp8 => w.shape[1],
            crate::quant::Format::Mlx4 => w.shape[1].checked_mul(8).ok_or(PlaceError::Overflow)?,
            crate::quant::Format::Mlx8 => w.shape[1].checked_mul(4).ok_or(PlaceError::Overflow)?,
            crate::quant::Format::Nvfp4 => w.shape[1].checked_mul(2).ok_or(PlaceError::Overflow)?,
        };
        if width != stored_width {
            return Err(PlaceError::Named("Qwen4LookupShape"));
        }
        if recipe.format == crate::quant::Format::Bf16 {
            for (v, i) in out.iter_mut().zip(0..) {
                *v = u16::from_le_bytes(w.data[2 * (id * width + i)..][..2].try_into().expect("2 bytes"));
            }
            return Ok(());
        }
        let bits: usize = if recipe.format == crate::quant::Format::Mlx4 { 4 } else { 8 };
        let mlx = matches!(recipe.format, crate::quant::Format::Mlx4 | crate::quant::Format::Mlx8);
        let s = self.tensor(name, if mlx { "scales" } else { "weight_scale" })?;
        let b = if mlx {
            Some(self.tensor(name, "biases")?)
        } else {
            None
        };
        let global: f32 = if matches!(recipe.format, crate::quant::Format::Fp8 | crate::quant::Format::Nvfp4)
        {
            let t = self.tensor(
                name,
                if recipe.format == crate::quant::Format::Fp8 {
                    "weight_scale"
                } else {
                    "weight_scale_2"
                },
            )?;
            f32::from_le_bytes(t.data[..4].try_into().expect("4 bytes"))
        } else {
            1.0
        };
        for (i, value) in out.iter_mut().enumerate() {
            let at = id * width + i;
            let decoded: f32 = match recipe.format {
                crate::quant::Format::Bf16 => unreachable!("handled above"),
                crate::quant::Format::Mlx4 | crate::quant::Format::Mlx8 => {
                    let code = (w.data[at * bits / 8] >> ((at * bits) % 8) as u32)
                        & (if bits == 4 { 0x0F } else { 0xFF });
                    let g = id * (width / recipe.group) + i / recipe.group;
                    code as f32 * scalar(&s, g) + scalar(b.as_ref().expect("mlx biases"), g)
                }
                crate::quant::Format::Fp8 => (fp8::e4m3(w.data[at]) as f32) * global,
                crate::quant::Format::Nvfp4 => {
                    let code = (w.data[at / 2] >> ((at % 2) * 4) as u32) & 0xF;
                    ((nvfp4::e2m1(code) as f32)
                        * (fp8::e4m3(s.data[id * (width / 16) + i / 16]) as f32))
                        * global
                }
            };
            *value = tensorfold_core::quant::convert::bf16(decoded);
        }
        Ok(())
    }

    /// A failed drain retains every allocation and mapping owner for a
    /// retry or an explicit teardown (upstream device_weights.zig:306
    /// close).
    pub fn close(&mut self) -> Result<(), PlaceError> {
        self.device()
            .drain()
            .map_err(|e| PlaceError::Backend(e.to_string()))?;
        self.drop_all();
        Ok(())
    }

    /// Only an owner that has proved completion, or has queued no work,
    /// may release the borrowed views (upstream device_weights.zig:311
    /// deinitDrained).
    pub fn deinit_drained(mut self) {
        self.drop_all();
    }

    fn drop_all(&mut self) {
        if self.dropped {
            return;
        }
        self.dropped = true;
        if let Some(b) = self.backend.as_deref_mut() {
            self.input.drop_held(b);
            for buffer in self.allocations.drain(..) {
                b.release(buffer);
            }
        }
    }
}

impl<B: PlaceBackend> Drop for Placed<'_, B> {
    fn drop(&mut self) {
        self.drop_all();
    }
}

/// A scale table's element as f32 (bf16/f16/f32) (upstream device_weights.zig:323
/// scalar).
fn scalar(t: &tensorfold_safetensors::Tensor<'_>, at: usize) -> f32 {
    match t.dtype {
        DType::BF16 => f32::from_bits(
            (u16::from_le_bytes(t.data[2 * at..][..2].try_into().expect("2 bytes")) as u32) << 16,
        ),
        DType::F16 => tensorfold_core::exl3_format::f64_of_f16_bits(u16::from_le_bytes(
            t.data[2 * at..][..2].try_into().expect("2 bytes"),
        )) as f32,
        DType::F32 => f32::from_le_bytes(t.data[4 * at..][..4].try_into().expect("4 bytes")),
        _ => unreachable!("the callers admitted a table dtype"),
    }
}

impl<B: PlaceBackend> Sink for Placed<'_, B> {
    fn take(&mut self, name: &str, want: Want, p: &mut Problem) -> Result<(), WeightsError> {
        self.take_placed(name, want, p)
            .map_err(|e| match e {
                PlaceError::Weights(w) => w,
                PlaceError::Unsupported => WeightsError::Unsupported,
                PlaceError::Moe(m) => WeightsError::Moe(m),
                other => WeightsError::Moe(MoeError::Other(other.to_string())),
            })
    }
}

impl<'a, B: PlaceBackend> Placed<'a, B> {
    fn take_placed(&mut self, name: &str, want: Want, _problem: &mut Problem) -> Result<(), PlaceError> {
        use crate::weights::Role;
        if matches!(want.role, Role::IntegerVector | Role::Fp8Table | Role::Bf16Table | Role::TableScale) {
            return Ok(());
        }
        if want.role == Role::ExpertStack {
            return self.stack(name, want);
        }
        if want.role == Role::Embedding
            && !(self.c.tie_embeddings && name.ends_with("embed_tokens"))
        {
            return Ok(());
        }
        if want.role != Role::Matrix && want.role != Role::Embedding {
            let t = self
                .reader
                .get(name)
                .map_err(|e| PlaceError::Reader(e.to_string()))?;
            let count = t.data.len() / t.dtype.size();
            let bytes = count.checked_mul(4).ok_or(PlaceError::Overflow)?;
            if self.dry {
                self.add_bytes(bytes)?;
                return Ok(());
            }
            let mut widened = Vec::with_capacity(count);
            for i in 0..count {
                let v: f32 = match t.dtype {
                    DType::BF16 => f32::from_bits(
                        (u16::from_le_bytes(t.data[2 * i..][..2].try_into().expect("2 bytes")) as u32) << 16,
                    ),
                    DType::F32 => f32::from_le_bytes(t.data[4 * i..][..4].try_into().expect("4 bytes")),
                    _ => return Err(PlaceError::Named("Qwen4VectorStorage")),
                };
                widened.push(v);
            }
            // These HF names store gamma, while the shared native kernels
            // read the prepared F32 multiplier.
            if centered_norm(name) && self.c.norm_weights == NormWeights::HfGamma {
                for v in widened.iter_mut() {
                    *v += 1.0;
                }
            }
            let bytes: Vec<u8> = widened.iter().flat_map(|v| v.to_le_bytes()).collect();
            let buffer = self.put(&bytes)?;
            self.vectors.insert(name.to_string(), buffer);
            return Ok(());
        }
        let recipe = want.recipe;
        let scale = match recipe.format {
            crate::quant::Format::Bf16 => None,
            crate::quant::Format::Mlx4 | crate::quant::Format::Mlx8 => self.raw(name, "scales")?,
            crate::quant::Format::Fp8 => None,
            crate::quant::Format::Nvfp4 => self.raw(name, "weight_scale")?,
        };
        let biases = if matches!(recipe.format, crate::quant::Format::Mlx4 | crate::quant::Format::Mlx8) {
            self.raw(name, "biases")?
        } else {
            None
        };
        let weight = self.raw(name, "weight")?;
        if self.dry {
            return Ok(());
        }
        let weight = weight.expect("device");
        let dummy = self.dummy.expect("the device's dummy");
        let scale = scale.unwrap_or(dummy);
        let biases = biases.unwrap_or(dummy);
        let mlx = matches!(recipe.format, crate::quant::Format::Mlx4 | crate::quant::Format::Mlx8);
        let kind: tensorfold_core::weight_only::Scale = if mlx {
            match self.tensor(name, "scales")?.dtype {
                DType::BF16 => tensorfold_core::weight_only::Scale::Bf16,
                DType::F16 => tensorfold_core::weight_only::Scale::F16,
                DType::F32 => tensorfold_core::weight_only::Scale::F32,
                _ => return Err(PlaceError::Named("Qwen4ScaleStorage")),
            }
        } else {
            tensorfold_core::weight_only::Scale::Bf16
        };
        let global: f32 = if matches!(recipe.format, crate::quant::Format::Fp8 | crate::quant::Format::Nvfp4) {
            let t = self.tensor(
                name,
                if recipe.format == crate::quant::Format::Fp8 {
                    "weight_scale"
                } else {
                    "weight_scale_2"
                },
            )?;
            f32::from_le_bytes(t.data[..4].try_into().expect("4 bytes"))
        } else {
            1.0
        };
        let params = tensorfold_core::weight_only::Params {
            rows: 1,
            n: want.shape.dims[0] as i32,
            k: want.shape.dims[1] as i32,
            format: match recipe.format {
                crate::quant::Format::Bf16 => tensorfold_core::weight_only::Format::Bf16,
                crate::quant::Format::Mlx4 => tensorfold_core::weight_only::Format::Mlx4,
                crate::quant::Format::Mlx8 => tensorfold_core::weight_only::Format::Mlx8,
                crate::quant::Format::Fp8 => tensorfold_core::weight_only::Format::Fp8,
                crate::quant::Format::Nvfp4 => tensorfold_core::weight_only::Format::Nvfp4,
            },
            group: if mlx { recipe.group as i32 } else { 64 },
            scale_kind: kind,
            global_scale: global,
            ..Default::default()
        };
        tensorfold_core::weight_only::validate(params)
            .map_err(|_| PlaceError::Named("WeightOnlyShape"))?;
        self.matrices.insert(
            name.to_string(),
            Matrix {
                weight,
                scales: scale,
                biases,
                params,
            },
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_safetensors::dtype::DType;

    #[test]
    fn the_centered_norm_tails_are_named() {
        // upstream carries no test in the head; the walk pins the list
        assert!(centered_norm("model.layers.0.self_attn.q_norm.weight"));
        assert!(centered_norm("model.layers.0.linear_attn.norm_conv.weight"));
        assert!(centered_norm("model.hyper_connection_mixer.hc_norm.weight"));
        assert!(!centered_norm("model.layers.0.mlp.down_proj.weight"));
        assert!(!centered_norm("model.norm.weight"));
    }

    #[test]
    fn the_packed_shard_math_divides_and_bounds() {
        let first = Tensor {
            dtype: DType::BF16,
            shape: &[32, 4],
            data: &[0u8; 32 * 4 * 2],
        };
        // row 33 lives in shard 1 of 4
        assert_eq!(packed_shard(&first, 33, 4, 4), Ok(1));
        // past the parts refuses
        assert_eq!(packed_shard(&first, 200, 4, 4), Err(ShardError::Qwen4LookupShape));
        // a wrong width refuses
        assert_eq!(packed_shard(&first, 0, 5, 4), Err(ShardError::Qwen4MoeTableShardShape));
        // the row's bytes are its shard-local index times the row width
        let part = Tensor {
            dtype: DType::BF16,
            shape: &[32, 4],
            data: &[7u8; 32 * 4 * 2],
        };
        let row = shard_row(&first, &part, 33, 4).unwrap();
        assert_eq!(row.len(), 4 * 2);
        let at = (33 % first.shape[0]) * 8;
        assert_eq!(row, &part.data[at..][..8]);
        // a short part refuses
        let short = Tensor {
            dtype: DType::BF16,
            shape: &[32, 4],
            data: &[0u8; 8],
        };
        assert_eq!(shard_row(&first, &short, 1, 4), Err(ShardError::Qwen4MoeTableShardShape));
    }

    use crate::fields::Problem;
    use crate::input_embedding::{self, EmbeddingBackend, Residency};
    use crate::reader::{NoRelease, Reader, ReaderError};
    use crate::weights::{Header, Namespace, Stats};
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    /// The recording backend of `device_weights_test.zig:8 Recording`; the
    /// buffer is a store handle and the counters sit behind a shared `Rc`
    /// so the test can flip faults and read uploads while `Placed` borrows
    /// the backend (labelled adaptation).
    #[derive(Default)]
    struct Counters {
        live: usize,
        calls: usize,
        fail_at: Option<usize>,
        drain_fail: bool,
        buffers: HashMap<usize, Vec<u8>>,
        next: usize,
    }

    #[derive(Clone, Default)]
    struct Recording {
        shared: Rc<RefCell<Counters>>,
    }

    impl EmbeddingBackend for Recording {
        type Buffer = usize;
        type Mapped = ();

        fn allocation_bytes(n: usize) -> u64 {
            n.div_ceil(256) as u64 * 256
        }

        fn upload(&mut self, bytes: &[u8]) -> Result<usize, ReaderError> {
            let mut c = self.shared.borrow_mut();
            c.calls += 1;
            if c.calls == c.fail_at.unwrap_or(usize::MAX) {
                return Err(ReaderError::Checkpoint("PlantedUpload".into()));
            }
            let id = c.next;
            c.next += 1;
            c.buffers.insert(id, bytes.to_vec());
            c.live += 1;
            Ok(id)
        }

        fn release(&mut self, buffer: usize) {
            let mut c = self.shared.borrow_mut();
            c.buffers.remove(&buffer);
            c.live = c.live.checked_sub(1).expect("release of a live buffer");
        }
    }

    impl PlaceBackend for Recording {
        fn drain(&mut self) -> Result<(), crate::node_trace::Fail> {
            if self.shared.borrow().drain_fail {
                Err(Box::new(std::io::Error::other("PlantedDrain")))
            } else {
                Ok(())
            }
        }
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-qwen4-placement-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn tiny() -> Config {
        crate::config::parse(
            include_bytes!("../tests/fixtures/tiny-dense.json"),
            &mut Problem::new(),
        )
        .unwrap()
    }

    /// Mirrors `device_weights_test.zig:32  test "Qwen4 placement: budget
    /// before upload mapped tables and failed-drain retention"`.
    #[test]
    fn placement_budget_before_upload_and_failed_drain_retention() {
        let c = tiny();
        let dir = temp_dir("budget");
        crate::reader_fixture::write(&dir, &c, false).unwrap();
        let mut problem = Problem::new();
        let reader = Reader::open::<NoRelease>(&dir, &c, &mut problem).unwrap();
        let mut backend = Recording::default();
        let counters = backend.shared.clone();
        assert!(matches!(
            Placed::open(&mut backend, &reader, &c, 0, &mut problem),
            Err(PlaceError::WeightsDoNotFit)
        ));
        assert_eq!(counters.borrow().calls, 0);
        let mut weights =
            Placed::open(&mut backend, &reader, &c, u64::MAX, &mut problem).unwrap();
        assert!(weights.bytes > 0);
        assert!(weights.matrices.contains_key("model.layers.0.mlp.gate_proj"));
        assert!(!weights
            .matrices
            .contains_key("model.layers.0.ple.ple_embedding.ngram_embedding"));
        assert!(!weights.matrices.contains_key("model.embed_tokens"));
        let matrix = weights
            .matrices
            .get("model.layers.0.mlp.gate_proj")
            .unwrap();
        assert_eq!(matrix.params.k, 16);
        let gate_buffer = matrix.weight;
        let stored = reader
            .get("model.layers.0.mlp.gate_proj.weight")
            .unwrap()
            .data
            .to_vec();
        let mut row = [0u16; 16];
        weights
            .lookup("model.embed_tokens", 3, &mut row, &mut problem)
            .unwrap();
        assert!(matches!(
            weights.lookup("model.embed_tokens", 32, &mut row, &mut problem),
            Err(PlaceError::Named("TokenOutOfRange"))
        ));
        assert_eq!(stored, counters.borrow().buffers[&gate_buffer]);
        counters.borrow_mut().drain_fail = true;
        let live = counters.borrow().live;
        assert!(matches!(
            weights.close(),
            Err(PlaceError::Backend(message)) if message.contains("PlantedDrain")
        ));
        assert_eq!(live, counters.borrow().live);
        counters.borrow_mut().drain_fail = false;
        weights.close().unwrap();
        drop(weights);
        assert_eq!(counters.borrow().live, 0);
        for fail in 1..=live {
            counters.borrow_mut().calls = 0;
            counters.borrow_mut().fail_at = Some(fail);
            // Labelled adaptation: the placement's Sink wraps a mid-walk
            // upload refusal in Weights(Moe(Other)) instead of a bare
            // PlantedUpload error; the name survives in the message.
            let result = Placed::open(&mut backend, &reader, &c, u64::MAX, &mut problem);
            let error = result.err().expect("the planted upload refuses");
            assert!(
                error.to_string().contains("PlantedUpload"),
                "fail {fail}: {error}"
            );
            assert_eq!(counters.borrow().live, 0);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `device_weights_test.zig:75  test "Qwen4 embedding accounting:
    /// tied heads count once and unsupported explicit placements refuse
    /// before allocation"`.
    #[test]
    fn embedding_accounting_tied_heads_and_explicit_placement_refusals() {
        for tied in [false, true] {
            let mut c = tiny();
            c.tie_embeddings = tied;
            let dir = temp_dir(if tied { "emb-tied" } else { "emb-untied" });
            crate::reader_fixture::write(&dir, &c, false).unwrap();
            let mut p = Problem::new();
            let reader = Reader::open::<NoRelease>(&dir, &c, &mut p).unwrap();
            let bytes =
                input_embedding::measure::<Recording>(&reader, &c, Residency::Auto, &mut p)
                    .unwrap();
            let table = input_embedding::weight(&reader).unwrap();
            assert_eq!(table.data.len() as u64, bytes.stored);
            assert_eq!(bytes.stored, bytes.host_ram);
            assert_eq!(tied, bytes.shared_head);
            assert_eq!(
                if tied {
                    Recording::allocation_bytes(table.data.len())
                } else {
                    0
                },
                bytes.device
            );
            let mut backend = Recording::default();
            let counters = backend.shared.clone();
            if tied {
                // Labelled adaptation: the reader's UnsupportedQwen4 rides
                // PlaceError::Reader (upstream maps the same name).
                assert!(matches!(
                    Placed::open_for(
                        &mut backend,
                        &reader,
                        &c,
                        u64::MAX,
                        Residency::Host,
                        &mut p
                    ),
                    Err(PlaceError::Reader(message)) if message == "UnsupportedQwen4"
                ));
                assert_eq!(p.name(), "--embedding-residency host: tied lm_head");
                assert_eq!(counters.borrow().calls, 0);
            }
            let mut weights =
                Placed::open(&mut backend, &reader, &c, u64::MAX, &mut p).unwrap();
            assert_eq!(
                tied,
                weights.matrices.contains_key("model.embed_tokens")
            );
            weights.close().unwrap();
            drop(weights);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Mirrors the placement half of `device_weights_test.zig:109  test
    /// "Qwen4 placement: real MLX4 MLX8 FP8 and NVFP4 storage retains A16 maps
    /// and row lookup"`; the `model.Model` assertions need the unported
    /// `model.zig` and stay excluded.
    #[test]
    fn real_mlx4_mlx8_fp8_and_nvfp4_storage_retains_a16_maps_and_row_lookup() {
        for recipe in [
            r#""quantization":{"bits":4,"group_size":32}"#,
            r#""quantization":{"bits":8,"group_size":32}"#,
            r#""quantization_config":{"quant_method":"modelopt","quant_algo":"FP8"}"#,
            r#""quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4","group_size":16}"#,
        ] {
            let mut doc: serde_json::Value = serde_json::from_slice(
                include_bytes!("../tests/fixtures/tiny-dense.json"),
            )
            .unwrap();
            let object = doc.as_object_mut().unwrap();
            for (key, value) in [
                ("hidden_size", 32),
                ("hc_lowrank", 32),
                ("intermediate_size", 64),
                ("num_attention_heads", 4),
                ("linear_num_value_heads", 8),
                ("ple_embed_dim", 128),
            ] {
                object.insert(key.into(), serde_json::Value::from(value));
            }
            let mut text = serde_json::to_string(&doc).unwrap();
            text.pop();
            text.push(',');
            text.push_str(recipe);
            text.push('}');
            let c =
                crate::config::parse(text.as_bytes(), &mut Problem::new()).unwrap();
            let dir = temp_dir("recipes");
            crate::reader_fixture::write(&dir, &c, false).unwrap();
            let mut p = Problem::new();
            let reader = Reader::open::<NoRelease>(&dir, &c, &mut p).unwrap();
            let mut backend = Recording::default();
            let counters = backend.shared.clone();
            let mut weights =
                Placed::open(&mut backend, &reader, &c, u64::MAX, &mut p).unwrap();
            let mut row = [0u16; 32];
            weights
                .lookup("model.embed_tokens", 7, &mut row, &mut p)
                .unwrap();
            for element in row {
                assert_eq!(0x3f00, element);
            }
            assert!(matches!(
                weights.lookup("model.embed_tokens", 7, &mut row[..16], &mut p),
                Err(PlaceError::Named("Qwen4LookupShape"))
            ));
            let projected = weights
                .matrices
                .get("model.layers.0.mlp.gate_proj")
                .unwrap();
            assert_eq!(32, projected.params.k);
            let want_format = match c.quant.default.format {
                crate::quant::Format::Bf16 => tensorfold_core::weight_only::Format::Bf16,
                crate::quant::Format::Mlx4 => tensorfold_core::weight_only::Format::Mlx4,
                crate::quant::Format::Mlx8 => tensorfold_core::weight_only::Format::Mlx8,
                crate::quant::Format::Fp8 => tensorfold_core::weight_only::Format::Fp8,
                crate::quant::Format::Nvfp4 => tensorfold_core::weight_only::Format::Nvfp4,
            };
            assert_eq!(want_format, projected.params.format);
            let projected_weight = projected.weight;
            let stored = reader
                .get("model.layers.0.mlp.gate_proj.weight")
                .unwrap()
                .data
                .to_vec();
            assert_eq!(stored, counters.borrow().buffers[&projected_weight]);
            weights.close().unwrap();
            drop(weights);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Mirrors the vector placement half of `device_weights_test.zig:172
    /// test "Qwen4 placement: original F32 convolution and norm storage
    /// survive exact preparation"`; the `model.Model` preparation fields stay
    /// with the unported model.
    #[test]
    fn original_f32_convolution_and_norm_storage_survive_preparation() {
        let c = tiny();
        let dir = temp_dir("f32");
        crate::reader_fixture::write_f32_vectors(&dir, &c).unwrap();
        let mut p = Problem::new();
        let reader = Reader::open::<NoRelease>(&dir, &c, &mut p).unwrap();
        let mut backend = Recording::default();
        let counters = backend.shared.clone();
        let mut weights =
            Placed::open(&mut backend, &reader, &c, u64::MAX, &mut p).unwrap();
        let names = [
            "model.layers.0.linear_attn.conv1d.weight",
            "model.layers.0.linear_attn.norm.weight",
            "model.layers.0.linear_attn.A_log",
            "model.layers.0.linear_attn.dt_bias",
        ];
        let mut placed = Vec::new();
        for name in names {
            let tensor = reader.get(name).unwrap();
            assert_eq!(tensor.dtype, DType::F32);
            placed.push((name.to_string(), weights.vectors[name]));
        }
        let hc_name = "model.layers.0.attn_hyper_connection.hc_norm.weight";
        let hc_stored = reader.get(hc_name).unwrap().data.to_vec();
        let hc_placed = weights.vectors[hc_name];
        for (name, id) in placed {
            assert_eq!(reader.get(&name).unwrap().data, counters.borrow().buffers[&id]);
        }
        let raw: Vec<f32> = hc_stored
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let prepared: Vec<f32> = counters.borrow().buffers[&hc_placed]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        for (v, actual) in raw.iter().zip(prepared) {
            assert_eq!(1.0f32 + v, actual);
        }
        weights.close().unwrap();
        drop(weights);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `device_weights_test.zig:240  test "Qwen4 placement: rowBytes
    /// names the stored bytes lookup reads, and nothing past the table"`.
    #[test]
    fn row_bytes_names_stored_bytes_and_nothing_past_the_table() {
        let c = tiny();
        let dir = temp_dir("rowbytes");
        crate::reader_fixture::write_nonzero(&dir, &c).unwrap();
        let mut p = Problem::new();
        let reader = Reader::open::<NoRelease>(&dir, &c, &mut p).unwrap();
        let mut backend = Recording::default();
        let mut weights =
            Placed::open(&mut backend, &reader, &c, u64::MAX, &mut p).unwrap();
        let mut rows = [[0u16; 16]; 2];
        for (row, id) in rows.iter_mut().zip(3..) {
            weights
                .lookup("model.embed_tokens", id, row, &mut p)
                .unwrap();
            let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(
                bytes,
                weights
                    .row_bytes("model.embed_tokens", id, 16, &mut p)
                    .unwrap()
                    .unwrap()
            );
        }
        assert_ne!(rows[0], rows[1]);
        assert!(weights
            .row_bytes("model.embed_tokens", 32, 16, &mut p)
            .unwrap()
            .is_none());
        weights.close().unwrap();
        drop(weights);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: the routed fixture writer emits the packed PLE shards
    /// and the MTP head's tensors in one checkpoint (`reader_fixture.zig:107
    /// writeRouted`).
    #[test]
    fn routed_fixture_writer_emits_packed_ple_and_mtp_tensors() {
        let text =
            crate::mtp_fixture::config(r#""mtp_num_hidden_layers": 1"#).unwrap();
        let mut p = Problem::new();
        let c = crate::config::parse(text.as_bytes(), &mut p).unwrap();
        let dir = temp_dir("routed");
        crate::reader_fixture::write_routed(&dir, &c, true).unwrap();
        let checkpoint = tensorfold_core::checkpoint::Checkpoint::open(&dir).unwrap();
        let names: std::collections::HashSet<&str> =
            checkpoint.entries().map(|(name, _)| name).collect();
        assert!(names.contains("model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"));
        assert!(names.contains("model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale"));
        assert!(names.contains("mtp.fc_hidden.weight"));
        assert!(names.contains("mtp.layers.0.mlp.experts.gate_up_proj"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors the placement half of `mtp_weights_test.zig:59  test "Qwen4
    /// MTP weights: placement keeps every expert's gate, up and down bytes
    /// and the host embedding norm"`; the `model.Model(fake.B).mtp` fields
    /// (`hidden_norm.centered`, `readout.inject`, `layer.attention.inject`)
    /// need the unported `model.zig` and stay excluded.
    #[test]
    fn mtp_placement_keeps_every_experts_gate_up_down_bytes_and_host_norm() {
        let text =
            crate::mtp_fixture::config(r#""mtp_num_hidden_layers": 1"#).unwrap();
        let mut p = Problem::new();
        let c = crate::config::parse(text.as_bytes(), &mut p).unwrap();
        let dir = temp_dir("mtp");
        crate::reader_fixture::write_mtp(&dir, &c).unwrap();
        let checkpoint = tensorfold_core::checkpoint::Checkpoint::open(&dir).unwrap();
        let reader = Reader {
            checkpoint,
            header: Header::default(),
            namespace: Namespace::Causal,
            stats: Stats::default(),
        };
        let bytes = Placed::<Recording>::measure_part(&reader, &c, Part::Mtp, &mut p).unwrap();
        let mut backend = Recording::default();
        let counters = backend.shared.clone();
        assert!(matches!(
            Placed::open_part(&mut backend, &reader, &c, Part::Mtp, bytes - 1, &mut p),
            Err(PlaceError::WeightsDoNotFit)
        ));
        assert_eq!(0, counters.borrow().live);
        let mut w =
            Placed::open_part(&mut backend, &reader, &c, Part::Mtp, bytes, &mut p).unwrap();
        let per = c.intermediate * c.hidden * 2;
        let gate_up = reader
            .get("mtp.layers.0.mlp.experts.gate_up_proj")
            .unwrap()
            .data
            .to_vec();
        let down = reader
            .get("mtp.layers.0.mlp.experts.down_proj")
            .unwrap()
            .data
            .to_vec();
        let mut expected = Vec::new();
        for e in [0usize, 3, c.experts - 1] {
            let gate = format!("mtp.layers.0.mlp.experts.gate_up_proj.{e}.gate");
            let up = format!("mtp.layers.0.mlp.experts.gate_up_proj.{e}.up");
            let dn = format!("mtp.layers.0.mlp.experts.down_proj.{e}");
            let g = w.matrices.get(&gate).unwrap();
            let u = w.matrices.get(&up).unwrap();
            let d = w.matrices.get(&dn).unwrap();
            expected.push((g.weight, gate_up[2 * e * per..][..per].to_vec()));
            expected.push((u.weight, gate_up[(2 * e + 1) * per..][..per].to_vec()));
            expected.push((d.weight, down[e * per..][..per].to_vec()));
            assert_eq!(c.intermediate as i32, g.params.n);
            assert_eq!(c.hidden as i32, d.params.n);
        }
        let norm_name = "mtp.pre_fc_norm_embedding.weight";
        let norm = reader.get(norm_name).unwrap().data.to_vec();
        let norm_id = w.vectors[norm_name];
        for (id, want) in expected {
            assert_eq!(want, counters.borrow().buffers[&id]);
        }
        let actual: Vec<f32> = counters.borrow().buffers[&norm_id]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        for (i, v) in actual.iter().enumerate() {
            let stored = f32::from_bits(
                u32::from(u16::from_le_bytes(
                    norm[2 * i..][..2].try_into().unwrap(),
                )) << 16,
            );
            assert_eq!(1.0 + stored, *v);
        }
        w.close().unwrap();
        drop(w);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

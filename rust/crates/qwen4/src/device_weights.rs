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
    pub fn close(mut self) -> Result<(), PlaceError> {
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
}

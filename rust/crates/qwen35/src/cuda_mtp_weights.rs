//! The Qwen3.6 MTP layer's weights (mtp-4bit.safetensors beside the
//! checkpoint) onto the device, their own arena.
//!
//! Port of the pure sizing/admission half of
//! `zig/src/families/qwen3_5/cuda_mtp_weights.zig` (lines 1-247): checked
//! arithmetic, geometry validation, packed/raw/expert byte sizes, the dense
//! tensor list, `sourceForTarget`, `hasHead` and `allocationPlan`. The device
//! arena and `load` stay device gaps.

use std::path::Path;

use tensorfold_core::checkpoint::CheckpointError;
use tensorfold_core::{Checkpoint, DType};

use crate::cuda_sm110::{Arith, Geometry, HEAD_DIM};

/// The MTP weight loader's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpError {
    MtpMemorySizeOverflow,
    UnsupportedMtpGeometry,
    UnsupportedMtpWeightFormat,
    NoMtpLayer,
    NoLoopMtpFile,
    DuplicateTensor,
    MissingTensor,
    UnexpectedTensor,
    BadSafetensors,
    Io,
    ArenaExhausted,
    FormatNotLoaded,
}

impl std::fmt::Display for MtpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MtpError::MtpMemorySizeOverflow => "MtpMemorySizeOverflow",
            MtpError::UnsupportedMtpGeometry => "UnsupportedMtpGeometry",
            MtpError::UnsupportedMtpWeightFormat => "UnsupportedMtpWeightFormat",
            MtpError::NoMtpLayer => "NoMtpLayer",
            MtpError::NoLoopMtpFile => "NoLoopMtpFile",
            MtpError::DuplicateTensor => "DuplicateTensor",
            MtpError::MissingTensor => "MissingTensor",
            MtpError::UnexpectedTensor => "UnexpectedTensor",
            MtpError::BadSafetensors => "BadSafetensors",
            MtpError::Io => "Io",
            MtpError::ArenaExhausted => "ArenaExhausted",
            MtpError::FormatNotLoaded => "FormatNotLoaded",
        })
    }
}

impl std::error::Error for MtpError {}

const ARENA_ALIGNMENT: usize = 256;
const MAX_LAYERS: usize = 128;
const MAX_QUERY_HEADS: usize = 32;

/// Upstream: `cuda_mtp_weights.zig:16  pub fn checkedAdd`.
///
/// # Errors
/// [`MtpError::MtpMemorySizeOverflow`].
pub fn checked_add(a: usize, b: usize) -> Result<usize, MtpError> {
    a.checked_add(b).ok_or(MtpError::MtpMemorySizeOverflow)
}

/// Upstream: `cuda_mtp_weights.zig:20  pub fn checkedMul`.
///
/// # Errors
/// [`MtpError::MtpMemorySizeOverflow`].
pub fn checked_mul(a: usize, b: usize) -> Result<usize, MtpError> {
    a.checked_mul(b).ok_or(MtpError::MtpMemorySizeOverflow)
}

/// Upstream: `cuda_mtp_weights.zig:24  pub fn checkedAligned`.
///
/// # Errors
/// [`MtpError::MtpMemorySizeOverflow`].
pub fn checked_aligned(n: usize) -> Result<usize, MtpError> {
    let rounded = checked_add(n, ARENA_ALIGNMENT - 1)?;
    Ok(rounded & !(ARENA_ALIGNMENT - 1))
}

fn padded_rows(n: usize) -> Result<usize, MtpError> {
    checked_mul(checked_add(n, 127)? / 128, 128)
}

fn packed_bytes(n: usize, k: usize) -> Result<usize, MtpError> {
    let npad = padded_rows(n)?;
    let max_c_int = i32::MAX as usize;
    if npad > max_c_int {
        return Err(MtpError::UnsupportedMtpGeometry);
    }
    let words = checked_mul(npad, k)? / 2;
    let scale_words = checked_mul(k / 64, npad)?;
    let scales = checked_mul(scale_words, 2)?;
    checked_add(
        checked_aligned(words)?,
        checked_mul(2, checked_aligned(scales)?)?,
    )
}

fn raw_bytes(n: usize, k: usize) -> Result<usize, MtpError> {
    let elements = checked_mul(n, k)?;
    let words = checked_mul(elements / 8, 4)?;
    let scale_bytes = checked_mul(elements / 64, 2)?;
    checked_add(words, checked_mul(2, scale_bytes)?)
}

fn expert_bytes(count: usize, n: usize, k: usize) -> Result<usize, MtpError> {
    let mut bytes = checked_mul(count, n / 32)?;
    bytes = checked_mul(bytes, k / 64)?;
    checked_mul(bytes, 288 * 4)
}

fn routed_bytes(experts: usize, intermediate: usize, hidden: usize) -> Result<usize, MtpError> {
    let count = checked_add(experts, 1)?;
    let pair = checked_aligned(checked_mul(
        2,
        expert_bytes(count, intermediate, hidden)?,
    )?)?;
    let down = checked_aligned(expert_bytes(count, hidden, intermediate)?)?;
    let rows = checked_aligned(checked_mul(checked_mul(count, hidden)?, 2)?)?;
    checked_add(checked_add(pair, down)?, rows)
}

/// Upstream: `cuda_mtp_weights.zig:72  pub fn validateGeometry`.
///
/// # Errors
/// [`MtpError::UnsupportedMtpGeometry`] or an overflow refusal.
pub fn validate_geometry(g: &Geometry) -> Result<(), MtpError> {
    let max_c_int = i32::MAX as usize;
    if g.hidden == 0
        || g.hidden > 8192
        || g.intermediate == 0
        || g.layers == 0
        || g.layers > MAX_LAYERS
        || g.vocab == 0
        || g.q_heads == 0
        || g.kv_heads == 0
    {
        return Err(MtpError::UnsupportedMtpGeometry);
    }
    if g.hidden % 64 != 0 || g.intermediate % 64 != 0 {
        return Err(MtpError::UnsupportedMtpGeometry);
    }
    if g.q_heads > MAX_QUERY_HEADS || g.q_heads % g.kv_heads != 0 || g.experts > 256 {
        return Err(MtpError::UnsupportedMtpGeometry);
    }
    if g.hidden > max_c_int
        || g.intermediate > max_c_int
        || g.vocab > max_c_int
        || g.experts > max_c_int
    {
        return Err(MtpError::UnsupportedMtpGeometry);
    }
    let aw = checked_mul(g.q_heads, HEAD_DIM)?;
    let kw = checked_mul(g.kv_heads, HEAD_DIM)?;
    let q_width = checked_mul(2, aw)?;
    if aw > max_c_int || kw > max_c_int || q_width > max_c_int {
        return Err(MtpError::UnsupportedMtpGeometry);
    }
    for n in [g.hidden, g.intermediate, aw, kw, q_width] {
        if padded_rows(n)? > max_c_int {
            return Err(MtpError::UnsupportedMtpGeometry);
        }
    }
    Ok(())
}

/// Upstream: `cuda_mtp_weights.zig:91  pub const file`.
pub const FILE: &str = "mtp-4bit.safetensors";

/// Upstream: `cuda_mtp_weights.zig:93  pub const AllocationPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationPlan {
    pub resident: usize,
    pub staging: usize,
}

/// Upstream: `cuda_mtp_weights.zig:94  pub const Source`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    StandaloneAffine4,
    IndexedBf16,
}

fn has_file(dir: &Path) -> bool {
    dir.join(FILE).is_file()
}

/// Choose only formats whose loader matches this target and the stored MTP
/// tensors.
///
/// Upstream: `cuda_mtp_weights.zig:105  pub fn sourceForTarget`.
///
/// # Errors
/// [`MtpError::UnsupportedMtpWeightFormat`] or [`MtpError::NoMtpLayer`].
pub fn source_for_target(
    g: &Geometry,
    standalone: bool,
    indexed_head: bool,
    indexed_scales: bool,
) -> Result<Source, MtpError> {
    if !g.moe() && standalone {
        return Err(MtpError::UnsupportedMtpWeightFormat);
    }
    if standalone {
        return Ok(Source::StandaloneAffine4);
    }
    if !indexed_head {
        return Err(MtpError::NoMtpLayer);
    }
    if indexed_scales {
        return Err(MtpError::UnsupportedMtpWeightFormat);
    }
    Ok(Source::IndexedBf16)
}

/// Whether this target can use a standalone or checkpoint-indexed MTP head.
///
/// Upstream: `cuda_mtp_weights.zig:114  pub fn hasHead`.
#[must_use]
pub fn has_head(dir: &Path) -> bool {
    if has_file(dir) {
        return true;
    }
    let Ok(ck) = Checkpoint::open_prefix(dir, "mtp.") else {
        return false;
    };
    ck.has("mtp.fc.weight")
}

/// Device bytes of everything `load` packs.
///
/// Upstream: `cuda_mtp_weights.zig:157  pub fn total`.
///
/// # Errors
/// The geometry validation's or a size overflow's refusal.
pub fn total(g: &Geometry) -> Result<usize, MtpError> {
    validate_geometry(g)?;
    let mut t: usize = 0;
    let add = |t: &mut usize, v: usize| -> Result<(), MtpError> {
        *t = checked_add(*t, v)?;
        Ok(())
    };
    let add_product = |t: &mut usize, count: usize, value: usize| -> Result<(), MtpError> {
        add(t, checked_mul(count, value)?)
    };
    add_product(&mut t, 2, packed_bytes(g.hidden, g.hidden)?)?;
    add_product(
        &mut t,
        7,
        checked_aligned(checked_mul(g.hidden.max(HEAD_DIM), 2)?)?,
    )?;
    let aw = checked_mul(g.q_heads, HEAD_DIM)?;
    let kw = checked_mul(g.kv_heads, HEAD_DIM)?;
    add(&mut t, packed_bytes(checked_mul(2, aw)?, g.hidden)?)?;
    add_product(&mut t, 2, packed_bytes(kw, g.hidden)?)?;
    add(&mut t, packed_bytes(g.hidden, aw)?)?;
    if g.moe() {
        add(&mut t, routed_bytes(g.experts, g.intermediate, g.hidden)?)?;
    } else {
        add_product(&mut t, 2, packed_bytes(g.intermediate, g.hidden)?)?;
        add(&mut t, packed_bytes(g.hidden, g.intermediate)?)?;
    }
    Ok(t)
}

/// The largest tensor `load` stages, as stored: fc's whole rows, an attention
/// projection or an expert table.
///
/// Upstream: `cuda_mtp_weights.zig:177  pub fn stageBytes`.
///
/// # Errors
/// The geometry validation's or a size overflow's refusal.
pub fn stage_bytes(g: &Geometry) -> Result<usize, MtpError> {
    validate_geometry(g)?;
    let aw = checked_mul(g.q_heads, HEAD_DIM)?;
    let mlp = if g.moe() {
        raw_bytes(checked_mul(g.experts, g.intermediate)?, g.hidden)?
            .max(raw_bytes(checked_mul(g.experts, g.hidden)?, g.intermediate)?)
    } else {
        raw_bytes(g.intermediate, g.hidden)?.max(raw_bytes(g.hidden, g.intermediate)?)
    };
    Ok(raw_bytes(g.hidden, checked_mul(2, g.hidden)?)?
        .max(raw_bytes(checked_mul(2, aw)?, g.hidden)?)
        .max(mlp))
}

/// Upstream: `cuda_mtp_weights.zig:233  pub const DenseTensor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseTensor {
    pub name: &'static str,
    pub shape: [usize; 2],
    pub rank: usize,
    pub split_fc: bool,
}

/// Upstream: `cuda_mtp_weights.zig:235  pub fn denseTensors`.
#[must_use]
pub fn dense_tensors(g: &Geometry) -> [DenseTensor; 15] {
    let hidden = g.hidden;
    let aw = g.attn_width();
    let kvw = g.kv_heads * HEAD_DIM;
    let d = |name, rows, cols, rank, split_fc| DenseTensor {
        name,
        shape: [rows, cols],
        rank,
        split_fc,
    };
    [
        d("mtp.fc.weight", hidden, 2 * hidden, 2, true),
        d("mtp.pre_fc_norm_embedding.weight", hidden, 0, 1, false),
        d("mtp.pre_fc_norm_hidden.weight", hidden, 0, 1, false),
        d("mtp.norm.weight", hidden, 0, 1, false),
        d("mtp.layers.0.input_layernorm.weight", hidden, 0, 1, false),
        d("mtp.layers.0.post_attention_layernorm.weight", hidden, 0, 1, false),
        d("mtp.layers.0.self_attn.q_norm.weight", HEAD_DIM, 0, 1, false),
        d("mtp.layers.0.self_attn.k_norm.weight", HEAD_DIM, 0, 1, false),
        d("mtp.layers.0.self_attn.q_proj.weight", 2 * aw, hidden, 2, false),
        d("mtp.layers.0.self_attn.k_proj.weight", kvw, hidden, 2, false),
        d("mtp.layers.0.self_attn.v_proj.weight", kvw, hidden, 2, false),
        d("mtp.layers.0.self_attn.o_proj.weight", hidden, aw, 2, false),
        d("mtp.layers.0.mlp.gate_proj.weight", g.intermediate, hidden, 2, false),
        d("mtp.layers.0.mlp.up_proj.weight", g.intermediate, hidden, 2, false),
        d("mtp.layers.0.mlp.down_proj.weight", hidden, g.intermediate, 2, false),
    ]
}

fn has_indexed_scales(ck: &Checkpoint, g: &Geometry) -> bool {
    for name in [
        "mtp.fc.weight_scale",
        "mtp.layers.0.self_attn.q_proj.weight_scale",
        "mtp.layers.0.self_attn.k_proj.weight_scale",
        "mtp.layers.0.self_attn.v_proj.weight_scale",
        "mtp.layers.0.self_attn.o_proj.weight_scale",
    ] {
        if ck.has(name) {
            return true;
        }
    }
    if !g.moe() {
        for name in [
            "mtp.layers.0.mlp.gate_proj.weight_scale",
            "mtp.layers.0.mlp.up_proj.weight_scale",
            "mtp.layers.0.mlp.down_proj.weight_scale",
        ] {
            if ck.has(name) {
                return true;
            }
        }
    }
    false
}

fn validate_dense_bf16(ck: &Checkpoint, g: &Geometry) -> Result<(), MtpError> {
    for tensor in dense_tensors(g) {
        ck.expect(
            tensor.name,
            DType::BF16,
            &tensor.shape[..tensor.rank],
        )
        .map_err(|e| match e {
            CheckpointError::MissingTensor(_) => MtpError::MissingTensor,
            _ => MtpError::UnexpectedTensor,
        })?;
    }
    Ok(())
}

/// Peak device bytes needed while loading the MTP weights. The arena and
/// staging buffer coexist.
///
/// Upstream: `cuda_mtp_weights.zig:196  pub fn allocationPlan`.
///
/// # Errors
/// The geometry, checkpoint or format refusal.
pub fn allocation_plan(g: &Geometry, dir: &Path) -> Result<AllocationPlan, MtpError> {
    if g.exlr8 {
        return Err(MtpError::UnsupportedMtpWeightFormat);
    }
    if g.arith == Arith::SenseNova {
        return crate::cuda_mtp_dense::allocation_plan(g, dir);
    }
    let resident = total(g)?;
    let staging = stage_bytes(g)?;
    if has_file(dir) {
        let _ = source_for_target(g, true, false, false)?;
        return Ok(AllocationPlan { resident, staging });
    }
    let ck = Checkpoint::open_prefix(dir, "mtp.").map_err(|_| MtpError::MissingTensor)?;
    let indexed_head = ck.has("mtp.fc.weight");
    let indexed_scales = has_indexed_scales(&ck, g);
    let _ = source_for_target(g, false, indexed_head, indexed_scales)?;
    if !g.moe() {
        validate_dense_bf16(&ck, g)?;
    }
    Ok(AllocationPlan { resident, staging })
}

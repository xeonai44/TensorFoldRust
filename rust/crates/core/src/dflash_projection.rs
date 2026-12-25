//! Core lane NT32 packing and fixed member K split, independent of active
//! rows.
//!
//! Port of `zig/src/core/dflash_projection.zig` (329 lines) — macOS-gated
//! (the Metal host and its owned buffers). The upstream `core/` contract
//! `SnLinear` and `Exlr8Weight` variants name family and EXLR8 GPU types that
//! are not ported to `tensorfold-core` yet; the local mirror records carry
//! the same fields over safe `Buffer` handles.
//!
//! Adaptations from upstream:
//! - The allocator argument and manual buffer list become `owned: &mut
//!   Vec<Buffer>` with cloned handles (the port's owned-buffer convention);
//!   `Linear` owns its fields and `runs`/`SnLinear.runs` are `Vec`s.
//! - Host-side packing writes through safe byte slices (and a staged word
//!   vector only for the non-4/64 lane layouts), so the module needs no
//!   `unsafe`.
//! - Lane and row refusals propagate as flat named variants matching the
//!   upstream error names.

#![cfg(target_os = "macos")]

use tensorfold_metal::{Buffer, Device, MTLResourceOptions};
use tensorfold_safetensors::DType;

use crate::checkpoint_metal as checkpoint;
use crate::lane_projection as lane;
use crate::row_projection as row;

/// A buffer view (upstream dflash_projection.zig:9  Ref).
#[derive(Clone)]
pub struct Ref {
    pub buffer: Buffer,
    pub offset: usize,
}

impl Ref {
    /// A ref at the buffer's start.
    pub fn new(buffer: Buffer) -> Ref {
        Ref { buffer, offset: 0 }
    }
}

/// A BF16 device matrix (upstream `sensenova_loop.linear_gpu.Bf16Matrix`,
/// mirrored because that GPU module is not ported to core).
#[derive(Clone)]
pub struct Bf16Matrix {
    pub buf: Buffer,
    pub off: usize,
    pub n: u32,
    pub k: u32,
}

/// An AWQ device matrix (upstream `sensenova_loop.linear_gpu.AwqMatrix`,
/// mirrored).
#[derive(Clone)]
pub struct AwqMatrix {
    pub w: Buffer,
    pub w_off: usize,
    pub sb: Buffer,
    pub sb_off: usize,
    pub input_scale: Option<Buffer>,
    pub input_scale_off: usize,
    pub n: u32,
    pub k: u32,
    pub m5_layout: bool,
    pub owns: bool,
}

/// A SenseNova-Loop matrix (upstream dflash_projection.zig:10  SnMat).
#[derive(Clone)]
pub enum SnMat {
    Bf16(Bf16Matrix),
    Awq(AwqMatrix),
}

/// One run inside a fused SenseNova-Loop linear (upstream
/// dflash_projection.zig:14  SnRun).
#[derive(Clone)]
pub struct SnRun {
    pub mat: SnMat,
    pub first: u32,
}

/// A SenseNova-Loop fused linear (upstream dflash_projection.zig:15
/// SnLinear; the borrowed run slice is an owned `Vec`).
#[derive(Clone)]
pub struct SnLinear {
    pub runs: Vec<SnRun>,
    pub n: u32,
    pub k: u32,
}

/// The trellis projection's tables (upstream `exlr8_projection.Tables`,
/// mirrored).
#[derive(Clone)]
pub struct Exlr8TrellisTables {
    pub weights: Buffer,
    pub bases: Buffer,
    pub halves: Buffer,
    pub signs: Buffer,
    pub jobs: Buffer,
    pub count: usize,
    pub jobs_off: usize,
    pub blocks: usize,
    pub sets: usize,
}

/// The dense row projection's tables (upstream `exlr8_dense_gpu.Tables`,
/// mirrored).
#[derive(Clone)]
pub struct Exlr8RowsTables {
    pub weights: Buffer,
    pub jobs: Buffer,
    pub groups: Buffer,
    pub count: usize,
    pub groups_off: usize,
    pub narrow: bool,
}

/// A dense EXLR8 row stack (upstream dflash_projection.zig:16  Exlr8Rows).
#[derive(Clone)]
pub struct Exlr8Rows {
    pub tables: Exlr8RowsTables,
    pub n: u32,
    pub k: u32,
}

/// An EXLR8 projection (upstream dflash_projection.zig:17  Exlr8Weight; the
/// trellis layout reuses core's ported `exlr8_pack::Trellis`).
#[derive(Clone)]
pub enum Exlr8Weight {
    Trellis {
        layout: crate::exlr8_pack::Trellis,
        tables: Exlr8TrellisTables,
    },
    Bf16(Bf16Matrix),
    Rows(Exlr8Rows),
}

/// A device matrix; `runs` non-empty means fused members of different
/// widths. `gn`: the checkpoint's rows (0 = `n`) (upstream
/// dflash_projection.zig:24  Linear).
#[derive(Clone)]
pub struct Linear {
    pub words: Ref,
    pub pairs: Ref,
    pub n: u32,
    pub k: u32,
    pub tile: u32,
    pub slices: u32,
    pub raw: Option<row::Weights>,
    pub bits: u8,
    pub group: u32,
    pub runs: Vec<Run>,
    pub gn: usize,
    pub sn: Option<SnLinear>,
    pub exlr8: Option<Exlr8Weight>,
    /// 4-bit g64 words left in lane_projection.weight_layout for qk, not
    /// reordered for tf_lane_reg
    pub plain: bool,
    /// the same words in reg_layout beside them, which only the A/B tools
    /// make
    pub reg_copy: Option<Ref>,
}

/// One product inside a mixed fused matrix, writing output columns
/// `[first, first + linear.n)` (upstream dflash_projection.zig:42  Run).
#[derive(Clone)]
pub struct Run {
    pub linear: Linear,
    pub first: u32,
}

/// Staged tensors: `gn` the part's rows when `weight.shape[0]` is a slice,
/// `whole` its tensor's rows as a block (upstream dflash_projection.zig:44
/// Triple).
#[derive(Clone)]
pub struct Triple {
    pub weight: checkpoint::Tensor,
    pub scales: checkpoint::Tensor,
    pub biases: checkpoint::Tensor,
    pub bits: u8,
    pub group: u32,
    pub gn: usize,
    pub whole: usize,
}

impl Triple {
    /// A triple at the default 4-bit g64 format with the staging fields at
    /// their defaults.
    pub fn new(
        weight: checkpoint::Tensor,
        scales: checkpoint::Tensor,
        biases: checkpoint::Tensor,
    ) -> Triple {
        Triple {
            weight,
            scales,
            biases,
            bits: 4,
            group: 64,
            gn: 0,
            whole: 0,
        }
    }
}

/// Why a projection refused (upstream's error names, including the lane and
/// row refusals `prepare` propagates).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadProjectionShape,
    BadAffineMetadata,
    // lane_projection refusals
    UnsupportedBits,
    UnsupportedGroup,
    UnsupportedCooperativeFormat,
    UnsupportedRegFormat,
    InvalidShape,
    InvalidSchedule,
    InvalidGroupCut,
    PartialOutputNeedsFloat,
    ThreadgroupMemoryLimit,
    InvalidTileRange,
    InvalidStorage,
    OverlappingStorage,
    MisalignedBuffer,
    BufferTooSmall,
    InvalidRows,
    SumsNeedReg,
    TensorUnitsRequired,
    GpuFailed,
    // row_projection refusals
    UnsupportedRowShape,
    UnsupportedRowBits,
    UnsupportedExpertShape,
    NoRows,
    Compile(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadProjectionShape => "the projection's shape is wrong",
            Error::BadAffineMetadata => "the projection's affine metadata is wrong",
            Error::UnsupportedBits => "unsupported bits",
            Error::UnsupportedGroup => "unsupported group",
            Error::UnsupportedCooperativeFormat => "unsupported cooperative format",
            Error::UnsupportedRegFormat => "unsupported reg format",
            Error::InvalidShape => "invalid shape",
            Error::InvalidSchedule => "invalid schedule",
            Error::InvalidGroupCut => "invalid group cut",
            Error::PartialOutputNeedsFloat => "the partial output needs float",
            Error::ThreadgroupMemoryLimit => "the threadgroup memory passes the limit",
            Error::InvalidTileRange => "invalid tile range",
            Error::InvalidStorage => "invalid storage",
            Error::OverlappingStorage => "overlapping storage",
            Error::MisalignedBuffer => "a buffer is misaligned",
            Error::BufferTooSmall => "a buffer is too small",
            Error::InvalidRows => "invalid rows",
            Error::SumsNeedReg => "the sums need the reg kernel",
            Error::TensorUnitsRequired => "the tensor units are required",
            Error::GpuFailed => "the GPU failed",
            Error::UnsupportedRowShape => "the row projection's shape is unsupported",
            Error::UnsupportedRowBits => "the row projection's code width is unsupported",
            Error::UnsupportedExpertShape => "the expert stack's shape is unsupported",
            Error::NoRows => "the dispatch has no rows",
            Error::Compile(m) => return write!(f, "compile: {m}"),
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

impl From<lane::Error> for Error {
    fn from(e: lane::Error) -> Error {
        match e {
            lane::Error::UnsupportedBits => Error::UnsupportedBits,
            lane::Error::UnsupportedGroup => Error::UnsupportedGroup,
            lane::Error::UnsupportedCooperativeFormat => Error::UnsupportedCooperativeFormat,
            lane::Error::UnsupportedRegFormat => Error::UnsupportedRegFormat,
            lane::Error::InvalidShape => Error::InvalidShape,
            lane::Error::InvalidSchedule => Error::InvalidSchedule,
            lane::Error::InvalidGroupCut => Error::InvalidGroupCut,
            lane::Error::PartialOutputNeedsFloat => Error::PartialOutputNeedsFloat,
            lane::Error::ThreadgroupMemoryLimit => Error::ThreadgroupMemoryLimit,
            lane::Error::InvalidTileRange => Error::InvalidTileRange,
            lane::Error::InvalidStorage => Error::InvalidStorage,
            lane::Error::OverlappingStorage => Error::OverlappingStorage,
            lane::Error::MisalignedBuffer => Error::MisalignedBuffer,
            lane::Error::BufferTooSmall => Error::BufferTooSmall,
            lane::Error::InvalidRows => Error::InvalidRows,
            lane::Error::SumsNeedReg | lane::Error::PreparedSumsRequired => Error::SumsNeedReg,
            lane::Error::TensorUnitsRequired => Error::TensorUnitsRequired,
            lane::Error::InvalidOutputStride => Error::InvalidShape,
            lane::Error::UnsupportedPipelineShape | lane::Error::GpuFailed => Error::GpuFailed,
        }
    }
}

impl From<row::Error> for Error {
    fn from(e: row::Error) -> Error {
        match e {
            row::Error::UnsupportedRowShape => Error::UnsupportedRowShape,
            row::Error::UnsupportedRowBits => Error::UnsupportedRowBits,
            row::Error::UnsupportedExpertShape => Error::UnsupportedExpertShape,
            row::Error::NoRows => Error::NoRows,
            row::Error::Compile(m) => Error::Compile(m),
        }
    }
}

/// The K split for an [n, k] lane matrix (upstream dflash_projection.zig:46
/// split): doubling while the tiles stay under 1024 and the K slices keep
/// 8+ groups each.
pub fn split(n: usize, k: usize) -> Result<u32, Error> {
    if n == 0 || k == 0 || n % 4 != 0 || k % 64 != 0 {
        return Err(Error::BadProjectionShape);
    }
    let mut slices: u32 = 1;
    while slices < 8
        && n.div_ceil(32) * (slices as usize) < 1024
        && k / 64 / (2 * (slices as usize)) >= 8
    {
        slices *= 2;
    }
    Ok(slices)
}

/// K splits fastest on an M5 Ultra, each shape streamed over every layer's
/// matrix (tf-qwen27-bench QWEN27_DISTINCT) (upstream
/// dflash_projection.zig:54  m5Split).
fn m5_split(n: usize, k: usize) -> Option<u32> {
    const TABLE: [(usize, usize, u32); 6] = [
        (10240, 5120, 2),
        (6240, 5120, 4),
        (5120, 6144, 4),
        (12288, 5120, 2),
        (2048, 5120, 8),
        (5120, 17408, 4),
    ];
    TABLE
        .iter()
        .find(|t| t.0 == n && t.1 == k)
        .map(|t| t.2)
}

/// Prompt-row K splits fastest at 128 rows on an M5; prompt rows may differ
/// in bits from decoded rows (upstream dflash_projection.zig:61
/// promptSplit).
pub fn prompt_split(n: usize, k: usize) -> Option<u32> {
    const TABLE: [(usize, usize, u32); 5] = [
        (34816, 5120, 1),
        (10240, 5120, 1),
        (5120, 17408, 2),
        (5120, 6144, 2),
        (12288, 5120, 2),
    ];
    TABLE
        .iter()
        .find(|t| t.0 == n && t.1 == k)
        .map(|t| t.2)
}

/// The K split a staged matrix takes: the tensor's rows key the fp32 order,
/// the fused checkpoint rows the M5 table (upstream dflash_projection.zig:96
/// Split).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    pub slices: u32,
    pub m5: Option<u32>,
}

/// A tensor-unit lane matrix's split: 4-bit g64 its M5 table; 5/6-bit g64
/// keep v1.3.4's `split` (its fp32 K order) (upstream dflash_projection.zig:68
/// laneSplit).
pub fn lane_split(bits: u8, group: u32, key: Split) -> u32 {
    if bits == 4 && group == 64 {
        key.m5.unwrap_or(key.slices)
    } else {
        key.slices
    }
}

/// A prompt pass's split: 5/6/8-bit g64 keep the decode split (their plain
/// kernel's fp32 K order); 4-bit its table (upstream dflash_projection.zig:73
/// promptSlices).
pub fn prompt_slices(bits: u8, group: u32, gn: usize, k: usize, slices: u32) -> u32 {
    if group == 64 && matches!(bits, 5 | 6 | 8) {
        return slices;
    }
    prompt_split(gn, k).unwrap_or(slices)
}

/// A part's rows in the checkpoint, which are the staged rows on one Mac
/// (upstream dflash_projection.zig:79  globalRows).
fn global_rows(p: &Triple) -> usize {
    if p.gn != 0 {
        p.gn
    } else {
        p.weight.shape.first().copied().unwrap_or(0)
    }
}

/// The checkpoint tensor's rows, which the split keys on: a block of one
/// tensor keys the whole tensor (upstream dflash_projection.zig:84
/// tensorRows).
fn tensor_rows(p: &Triple) -> usize {
    if p.whole != 0 {
        p.whole
    } else {
        global_rows(p)
    }
}

/// The fused matrix's rows in the checkpoint: what the M5 and prompt tables
/// key on (upstream dflash_projection.zig:89  splitRows).
fn split_rows(parts: &[Triple]) -> usize {
    parts.iter().map(global_rows).sum()
}

/// The K split a staged matrix takes (upstream dflash_projection.zig:98
/// splitFor).
fn split_for(parts: &[Triple], k: usize) -> Result<Split, Error> {
    let first = parts.first().ok_or(Error::BadProjectionShape)?;
    Ok(Split {
        slices: split(tensor_rows(first), k)?,
        m5: m5_split(split_rows(parts), k),
    })
}

/// The options every prepared buffer asks for: shared, untracked.
fn options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
}

/// Allocate a buffer and record a clone in `owned` (upstream
/// dflash_projection.zig:322  own; Vec allocation is infallible here).
fn own(device: &Device, owned: &mut Vec<Buffer>, bytes: usize, opts: MTLResourceOptions) -> Buffer {
    let b = device.buffer_with_options(bytes, opts);
    owned.push(b.clone());
    b
}

/// Prepare a staged stack into one device matrix (upstream
/// dflash_projection.zig:102  prepare).
pub fn prepare(
    device: &Device,
    owned: &mut Vec<Buffer>,
    parts: &[Triple],
    tile: u32,
) -> Result<Linear, Error> {
    if tile != 32 || parts.is_empty() {
        return Err(Error::BadProjectionShape);
    }
    let bits = parts[0].bits;
    let group = parts[0].group;
    if bits == 0 || bits > 8 || group == 0 {
        return Err(Error::BadAffineMetadata);
    }
    // the checkpoint's packed width, whole on every rank's member
    let cols = parts[0].weight.shape.get(1).copied().unwrap_or(0);
    let k = cols.checked_mul(32).ok_or(Error::BadAffineMetadata)? / bits as usize;
    if k == 0 || k % group as usize != 0 {
        return Err(Error::BadAffineMetadata);
    }
    // The split keys on the leading part's tensor; the fused checkpoint rows
    // key the M5 table.
    let gn = split_rows(parts);
    let key = split_for(parts, k)?;
    let mut slices = key.slices;
    let mut n: usize = 0;
    let group_usize = group as usize;
    let ng = k / group_usize;
    for p in parts {
        let rows = p.weight.shape.first().copied().unwrap_or(0);
        if p.bits != bits || p.group != group {
            return Err(Error::BadAffineMetadata);
        }
        let packed = k.checked_mul(bits as usize).ok_or(Error::BadProjectionShape)?;
        let cols_ok = p.weight.shape.len() == 2
            && p.weight.shape[1].checked_mul(32) == Some(packed);
        if p.weight.shape.len() != 2
            || p.weight.dtype != DType::U32
            || !cols_ok
            || rows % 4 != 0
        {
            return Err(Error::BadProjectionShape);
        }
        if p.scales.dtype != DType::BF16
            || p.biases.dtype != DType::BF16
            || p.scales.shape.len() != 2
            || p.biases.shape.len() != 2
            || p.scales.shape[0] != rows
            || p.biases.shape[0] != rows
            || p.scales.shape[1] != ng
            || p.biases.shape[1] != ng
        {
            return Err(Error::BadAffineMetadata);
        }
        n = n.checked_add(rows).ok_or(Error::BadProjectionShape)?;
    }
    if !device.tensor_units() || n % tile as usize != 0 {
        return prepare_rows(device, owned, parts, n, k, tile, slices, gn);
    }
    slices = lane_split(bits, group, key);
    if bits != 4 || group != 64 {
        return prepare_lanes(device, owned, parts, n, k, tile, slices, gn);
    }
    let opts = options();
    let w_bytes = n
        .checked_mul(k)
        .ok_or(Error::BadProjectionShape)?
        / 2;
    let sb_bytes = n
        .checked_mul(ng)
        .ok_or(Error::BadProjectionShape)?
        .checked_mul(4)
        .ok_or(Error::BadProjectionShape)?;
    let mut w = own(device, owned, w_bytes, opts);
    let mut sb = own(device, owned, sb_bytes, opts);
    let groups = ng;
    let tile_usize = tile as usize;
    let row_words = k / 8;
    {
        let dst = w.bytes_mut();
        let pair = sb.bytes_mut();
        let mut base: usize = 0;
        for p in parts {
            let rows = p.weight.shape[0];
            let words = p.weight.host::<u8>();
            let scales = p.scales.host::<u16>();
            let biases = p.biases.host::<u16>();
            for r in 0..rows {
                for g in 0..groups {
                    let at = base + r;
                    let src_words = r * row_words + g * 8;
                    let src = src_words * 4;
                    let to_word = ((at / tile_usize) * groups + g) * tile_usize * 8
                        + (at % tile_usize) * 8;
                    let to = to_word * 4;
                    dst[to..to + 32].copy_from_slice(&words[src..src + 32]);
                    let pair_at = (g * n + at) * 4;
                    pair[pair_at..pair_at + 2]
                        .copy_from_slice(&scales[r * groups + g].to_ne_bytes());
                    pair[pair_at + 2..pair_at + 4]
                        .copy_from_slice(&biases[r * groups + g].to_ne_bytes());
                }
            }
            base += rows;
        }
    }
    let n32 = u32::try_from(n).map_err(|_| Error::BadProjectionShape)?;
    let k32 = u32::try_from(k).map_err(|_| Error::BadProjectionShape)?;
    Ok(Linear {
        words: Ref { buffer: w, offset: 0 },
        pairs: Ref { buffer: sb, offset: 0 },
        n: n32,
        k: k32,
        tile,
        slices,
        raw: None,
        bits,
        group,
        runs: Vec::new(),
        gn,
        sn: None,
        exlr8: None,
        plain: false,
        reg_copy: None,
    })
}

/// A member as stored: words `[rows][k*bits/32]`, scales and biases
/// `[rows][k/group]` (upstream dflash_projection.zig:276  Member).
#[derive(Clone, Copy)]
pub struct Member<'a> {
    pub words: &'a [u32],
    pub scales: &'a [u16],
    pub biases: &'a [u16],
    pub rows: usize,
}

/// Copies a member's rows into lane_projection.weight_layout rows
/// `[base, base + rows)`, bytes unchanged (upstream
/// dflash_projection.zig:279  packTiles).
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn pack_tiles(
    p: Member<'_>,
    base: usize,
    n: usize,
    k: usize,
    bits: usize,
    group: usize,
    out_w: &mut [u32],
    out_sb: &mut [u16],
) {
    let ng = k / group;
    let wp = group * bits / 32;
    for r in 0..p.rows {
        for g in 0..ng {
            let at = base + r;
            let src = (r * ng + g) * wp;
            let dst = ((at / 32 * ng + g) * 32 + at % 32) * wp;
            out_w[dst..dst + wp].copy_from_slice(&p.words[src..src + wp]);
            out_sb[(g * n + at) * 2] = p.scales[r * ng + g];
            out_sb[(g * n + at) * 2 + 1] = p.biases[r * ng + g];
        }
    }
}

/// The no-tensor-unit path (upstream dflash_projection.zig:232
/// prepareRows).
#[allow(clippy::too_many_arguments)] // upstream's shape
fn prepare_rows(
    device: &Device,
    owned: &mut Vec<Buffer>,
    parts: &[Triple],
    n: usize,
    k: usize,
    tile: u32,
    slices: u32,
    gn: usize,
) -> Result<Linear, Error> {
    let opts = options();
    let bits = parts[0].bits;
    let group = parts[0].group;
    let ng = k / group as usize;
    let row_bytes = k * bits as usize / 8;
    let mut w = own(
        device,
        owned,
        n.checked_mul(row_bytes).ok_or(Error::BadProjectionShape)?,
        opts,
    );
    let mut scale = own(
        device,
        owned,
        n.checked_mul(ng)
            .ok_or(Error::BadProjectionShape)?
            .checked_mul(2)
            .ok_or(Error::BadProjectionShape)?,
        opts,
    );
    let mut bias = own(
        device,
        owned,
        n.checked_mul(ng)
            .ok_or(Error::BadProjectionShape)?
            .checked_mul(2)
            .ok_or(Error::BadProjectionShape)?,
        opts,
    );
    {
        let wbytes = w.bytes_mut();
        let sbytes = scale.bytes_mut();
        let bbytes = bias.bytes_mut();
        let mut base: usize = 0;
        for p in parts {
            let rows = p.weight.shape[0];
            let words = p.weight.host::<u8>();
            let scales = p.scales.host::<u8>();
            let biases = p.biases.host::<u8>();
            for r in 0..rows {
                let at = base + r;
                wbytes[at * row_bytes..][..row_bytes]
                    .copy_from_slice(&words[r * row_bytes..][..row_bytes]);
                sbytes[at * ng * 2..][..ng * 2]
                    .copy_from_slice(&scales[r * ng * 2..][..ng * 2]);
                bbytes[at * ng * 2..][..ng * 2]
                    .copy_from_slice(&biases[r * ng * 2..][..ng * 2]);
            }
            base += rows;
        }
    }
    let raw = row::Weights {
        w: w.clone(),
        w_off: 0,
        scales: scale.clone(),
        s_off: 0,
        biases: bias.clone(),
        b_off: 0,
        n,
        k,
        group: group as usize,
        bits,
        sum: row::Sum::F32,
    };
    raw.validate()?;
    let n32 = u32::try_from(n).map_err(|_| Error::BadProjectionShape)?;
    let k32 = u32::try_from(k).map_err(|_| Error::BadProjectionShape)?;
    Ok(Linear {
        words: Ref { buffer: w, offset: 0 },
        pairs: Ref { buffer: scale, offset: 0 },
        n: n32,
        k: k32,
        tile,
        slices,
        raw: Some(raw),
        bits,
        group,
        runs: Vec::new(),
        gn,
        sn: None,
        exlr8: None,
        plain: false,
        reg_copy: None,
    })
}

/// Widths other than 4/64 on tensor units: lane_projection.weight_layout byte
/// copies; 8-bit g64 then takes reg order (upstream dflash_projection.zig:260
/// prepareLanes).
#[allow(clippy::too_many_arguments)] // upstream's shape
fn prepare_lanes(
    device: &Device,
    owned: &mut Vec<Buffer>,
    parts: &[Triple],
    n: usize,
    k: usize,
    tile: u32,
    slices: u32,
    gn: usize,
) -> Result<Linear, Error> {
    let opts = options();
    let bits = parts[0].bits;
    let group = parts[0].group;
    let mut layout = lane::Layout::new(n, k, bits, group as usize);
    layout.sk = slices as usize;
    layout.validate()?;
    let weight_words = layout.weight_words();
    let metadata = layout.metadata_elements();
    let w_bytes = weight_words
        .checked_mul(4)
        .ok_or(Error::BadProjectionShape)?;
    let sb_bytes = metadata
        .checked_mul(2)
        .ok_or(Error::BadProjectionShape)?;
    let mut w = own(device, owned, w_bytes, opts);
    let mut sb = own(device, owned, sb_bytes, opts);
    // Staged in owned host vectors so the packing and reg-order helpers run
    // safely on slices; the exact bytes then fill the shared buffers.
    let mut out_w = vec![0u32; weight_words];
    let mut out_sb = vec![0u16; metadata];
    let mut base: usize = 0;
    for p in parts {
        let rows = p.weight.shape[0];
        let words = p.weight.host::<u32>();
        let scales = p.scales.host::<u16>();
        let biases = p.biases.host::<u16>();
        pack_tiles(
            Member { words, scales, biases, rows },
            base,
            n,
            k,
            bits as usize,
            group as usize,
            &mut out_w,
            &mut out_sb,
        );
        base += rows;
    }
    if bits == 8 && group == 64 {
        lane::reg_order8(&mut out_w, n, k)?;
    }
    {
        let dst = w.bytes_mut();
        for (chunk, word) in dst.chunks_exact_mut(4).zip(out_w.iter()) {
            chunk.copy_from_slice(&word.to_ne_bytes());
        }
        let dst = sb.bytes_mut();
        for (chunk, word) in dst.chunks_exact_mut(2).zip(out_sb.iter()) {
            chunk.copy_from_slice(&word.to_ne_bytes());
        }
    }
    let n32 = u32::try_from(n).map_err(|_| Error::BadProjectionShape)?;
    let k32 = u32::try_from(k).map_err(|_| Error::BadProjectionShape)?;
    Ok(Linear {
        words: Ref { buffer: w, offset: 0 },
        pairs: Ref { buffer: sb, offset: 0 },
        n: n32,
        k: k32,
        tile,
        slices,
        raw: None,
        bits,
        group,
        runs: Vec::new(),
        gn,
        sn: None,
        exlr8: None,
        plain: false,
        reg_copy: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream dflash_projection.zig:156.
    #[test]
    fn stacked_gate_up_keeps_the_member_k_split_rather_than_recomputing_it_from_stacked_width() {
        assert_eq!(2, split(17408, 5120).unwrap());
        assert_eq!(1, split(34816, 5120).unwrap());
        assert_eq!(8, split(48, 5120).unwrap());
        assert_eq!(8, split(6144, 5120).unwrap());
        assert_eq!(8, split(5120, 17408).unwrap());
    }

    fn blank(device: &Device) -> checkpoint::Tensor {
        checkpoint::Tensor {
            buffer: device.buffer_with_options(16, options()),
            offset: 0,
            bytes: 0,
            dtype: DType::U32,
            shape: vec![1, 1],
        }
    }

    fn tri(rows: usize, gn: usize, blank: &checkpoint::Tensor) -> Triple {
        let mut t = blank.clone();
        t.shape[0] = rows;
        Triple {
            weight: t.clone(),
            scales: t.clone(),
            biases: t,
            bits: 4,
            group: 64,
            gn,
            whole: 0,
        }
    }

    /// Upstream dflash_projection.zig:171.
    #[test]
    fn a_ranks_row_slice_keeps_the_checkpoint_matrixs_k_split() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; a_ranks_row_slice_keeps_the_checkpoint_matrixs_k_split skips");
            return;
        };
        let blank = blank(gpu.device());
        // gate | up: a rank stages 8,704 rows a member of the checkpoint's
        // 17,408, so the leading member keys 2, not 4.
        let gate = [tri(8704, 17408, &blank), tri(8704, 17408, &blank)];
        assert_eq!(17408, global_rows(&gate[0]));
        assert_eq!(2, split(global_rows(&gate[0]), 5120).unwrap());
        assert_eq!(4, split(gate[0].weight.shape[0], 5120).unwrap());
        // The fused matrix's checkpoint rows double, as the single Mac's
        // stack: 34,816, the tables' key.
        assert_eq!(34816, split_rows(&gate));
        // q: 12,288 checkpoint rows, 6,144 a rank's, 4 and 8 slices.
        let q = tri(6144, 12288, &blank);
        assert_eq!(4, split(global_rows(&q), 5120).unwrap());
        assert_eq!(8, split(q.weight.shape[0], 5120).unwrap());
        // down_proj: the M5 and prompt tables hold the checkpoint's 5,120
        // rows over 17,408, which a rank's 2,560 miss.
        let down = tri(2560, 5120, &blank);
        assert_eq!(Some(4), m5_split(split_rows(std::slice::from_ref(&down)), 17408));
        assert_eq!(None, m5_split(down.weight.shape[0], 17408));
        assert_eq!(
            Some(2),
            prompt_split(split_rows(std::slice::from_ref(&down)), 17408)
        );
        assert_eq!(None, prompt_split(down.weight.shape[0], 17408));
        // q | k | v: three blocks of one 10,240-row tensor, so the blocks'
        // checkpoint rows sum to its width.
        let mut qkv = [
            tri(1024, 2048, &blank),
            tri(1024, 2048, &blank),
            tri(3072, 6144, &blank),
        ];
        for part in &mut qkv {
            part.whole = 10240;
        }
        assert_eq!(10240, split_rows(&qkv));
        assert_eq!(Some(2), m5_split(split_rows(&qkv), 5120));
        assert_eq!(Some(1), prompt_split(split_rows(&qkv), 5120));
        // The tensor's 10,240 rows key 4, as main's single tensor did; keyed
        // on the block's 2,048 it would take 8.
        assert_eq!(4, split(tensor_rows(&qkv[0]), 5120).unwrap());
        assert_eq!(8, split(global_rows(&qkv[0]), 5120).unwrap());
        // A rank's three local blocks are 5,120 rows and key neither table,
        // so the fallback split would stand.
        let local: usize = qkv.iter().map(|p| p.weight.shape[0]).sum();
        assert_eq!(5120, local);
        assert_eq!(None, m5_split(local, 5120));
        assert_eq!(None, prompt_split(local, 5120));
    }

    /// Upstream dflash_projection.zig:207.
    #[test]
    fn every_one_mac_stack_keeps_mains_k_split() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; every_one_mac_stack_keeps_mains_k_split skips");
            return;
        };
        let blank = blank(gpu.device());
        // One Mac stages every block whole: `gn` the checkpoint's rows,
        // `whole` the tensor's when the parts block one.
        struct Table {
            rows: [usize; 3],
            len: usize,
            whole: usize,
            k: usize,
            slices: u32,
            m5: Option<u32>,
        }
        let table = [
            Table { rows: [2048, 2048, 6144], len: 3, whole: 10240, k: 5120, slices: 4, m5: Some(2) },
            Table { rows: [12288, 0, 0], len: 1, whole: 0, k: 5120, slices: 4, m5: Some(2) },
            Table { rows: [1024, 1024, 0], len: 2, whole: 0, k: 5120, slices: 8, m5: Some(8) },
            Table { rows: [5120, 0, 0], len: 1, whole: 0, k: 6144, slices: 8, m5: Some(4) },
            Table { rows: [17408, 17408, 0], len: 2, whole: 0, k: 5120, slices: 2, m5: None },
            Table { rows: [5120, 0, 0], len: 1, whole: 0, k: 17408, slices: 8, m5: Some(4) },
            Table { rows: [6144, 48, 48], len: 3, whole: 0, k: 5120, slices: 8, m5: Some(4) },
            Table { rows: [248320, 0, 0], len: 1, whole: 0, k: 5120, slices: 1, m5: None },
        ];
        for t in table {
            let mut parts = Vec::new();
            for &rows in &t.rows[..t.len] {
                parts.push(Triple {
                    weight: blank.clone(),
                    scales: blank.clone(),
                    biases: blank.clone(),
                    bits: 4,
                    group: 64,
                    gn: rows,
                    whole: t.whole,
                });
            }
            let key = split_for(&parts, t.k).unwrap();
            assert_eq!(t.slices, key.slices);
            assert_eq!(t.m5, key.m5);
        }
    }

    /// Upstream dflash_projection.zig:290.
    #[test]
    fn a_stack_packed_member_by_member_equals_the_core_lane_pack_of_the_whole_matrix() {
        let n = 64;
        let k = 256;
        let mut rng = crate::contract::zig_random::Random::new(7);
        for bits in [4u8, 6, 8] {
            for group in [32usize, 64, 128] {
                let l = lane::Layout::new(n, k, bits, group);
                let w: Vec<u32> = (0..l.weight_words()).map(|_| rng.u32()).collect();
                let ng = k / group;
                let sb: Vec<u16> = (0..n * ng * 2).map(|_| rng.u32() as u16).collect();
                let scales = &sb[..n * ng];
                let biases = &sb[n * ng..];
                let mut want_w = vec![0u32; w.len()];
                let mut want_sb = vec![0u16; l.metadata_elements()];
                lane::pack(&l, &w, scales, biases, &mut want_w, &mut want_sb).unwrap();
                let mut got_w = vec![0u32; w.len()];
                let mut got_sb = vec![0u16; want_sb.len()];
                let row_words = w.len() / n;
                for (start, len) in [(0usize, 32usize), (32, 16), (48, 16)] {
                    pack_tiles(
                        Member {
                            words: &w[start * row_words..][..len * row_words],
                            scales: &scales[start * ng..][..len * ng],
                            biases: &biases[start * ng..][..len * ng],
                            rows: len,
                        },
                        start,
                        n,
                        k,
                        bits as usize,
                        group,
                        &mut got_w,
                        &mut got_sb,
                    );
                }
                assert_eq!(want_w, got_w);
                assert_eq!(want_sb, got_sb);
            }
        }
    }

    fn u32_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_ne_bytes()).collect()
    }

    fn u16_bytes(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_ne_bytes()).collect()
    }

    fn tensor(device: &Device, dtype: DType, shape: Vec<usize>, bytes: &[u8]) -> checkpoint::Tensor {
        checkpoint::Tensor {
            buffer: device.buffer_with_data(bytes),
            offset: 0,
            bytes: bytes.len(),
            dtype,
            shape,
        }
    }

    /// Port walk over the production rows path (`prepareRows`): the
    /// checkpoint's row-major bytes copy whole and the row weights validate.
    #[test]
    fn prepare_rows_copies_members_into_the_rows_path_and_validates() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; prepare_rows_copies_members_into_the_rows_path_and_validates skips");
            return;
        };
        let device = gpu.device();
        let (n, k, bits, group) = (8usize, 64usize, 4u8, 64u32);
        let mut rng = crate::contract::zig_random::Random::new(7);
        let words: Vec<u32> = (0..n * (k * bits as usize / 32)).map(|_| rng.u32()).collect();
        let scales: Vec<u16> = (0..n * (k / group as usize)).map(|_| rng.u32() as u16).collect();
        let biases: Vec<u16> = (0..n * (k / group as usize)).map(|_| rng.u32() as u16).collect();
        let wb = u32_bytes(&words);
        let sb = u16_bytes(&scales);
        let bb = u16_bytes(&biases);
        let triple = Triple {
            weight: tensor(device, DType::U32, vec![n, k * bits as usize / 32], &wb),
            scales: tensor(device, DType::BF16, vec![n, k / group as usize], &sb),
            biases: tensor(device, DType::BF16, vec![n, k / group as usize], &bb),
            bits,
            group,
            gn: 0,
            whole: 0,
        };
        let mut owned = Vec::new();
        let lin = prepare(device, &mut owned, std::slice::from_ref(&triple), 32).unwrap();
        assert_eq!((lin.n, lin.k, lin.tile, lin.slices), (n as u32, k as u32, 32, 1));
        assert_eq!((lin.bits, lin.group, lin.gn), (bits, group, n));
        assert_eq!(lin.words.buffer.bytes(), wb.as_slice());
        assert_eq!(lin.pairs.buffer.bytes(), sb.as_slice());
        let raw = lin.raw.as_ref().expect("the rows path owns row weights");
        assert_eq!(raw.biases.bytes(), bb.as_slice());
        raw.validate().unwrap();
        assert_eq!(owned.len(), 3);

        assert!(matches!(
            prepare(device, &mut owned, &[], 32),
            Err(Error::BadProjectionShape)
        ));
        assert!(matches!(
            prepare(device, &mut owned, std::slice::from_ref(&triple), 31),
            Err(Error::BadProjectionShape)
        ));
        let mut bad = triple.clone();
        bad.bits = 0;
        assert!(matches!(
            prepare(device, &mut owned, std::slice::from_ref(&bad), 32),
            Err(Error::BadAffineMetadata)
        ));
        let mut bad = triple.clone();
        bad.weight.shape = vec![n, k * bits as usize / 32, 1];
        assert!(matches!(
            prepare(device, &mut owned, std::slice::from_ref(&bad), 32),
            Err(Error::BadProjectionShape)
        ));
        let mut bad = triple.clone();
        bad.scales.dtype = DType::F32;
        assert!(matches!(
            prepare(device, &mut owned, std::slice::from_ref(&bad), 32),
            Err(Error::BadAffineMetadata)
        ));
    }

    /// Port walk over the non-4/64 lane path (`prepareLanes`): the member
    /// rows pack into weight_layout and 8-bit g64 takes the host reg order.
    #[test]
    fn prepare_lanes_packs_members_and_rewrites_8_bit_g64_reg_order() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; prepare_lanes_packs_members_and_rewrites_8_bit_g64_reg_order skips");
            return;
        };
        let device = gpu.device();
        let (n, k, bits, group) = (32usize, 64usize, 8u8, 64u32);
        let mut rng = crate::contract::zig_random::Random::new(11);
        let words: Vec<u32> = (0..n * (k * bits as usize / 32)).map(|_| rng.u32()).collect();
        let scales: Vec<u16> = (0..n * (k / group as usize)).map(|_| rng.u32() as u16).collect();
        let biases: Vec<u16> = (0..n * (k / group as usize)).map(|_| rng.u32() as u16).collect();
        let wb = u32_bytes(&words);
        let sb = u16_bytes(&scales);
        let bb = u16_bytes(&biases);
        let triple = Triple {
            weight: tensor(device, DType::U32, vec![n, k * bits as usize / 32], &wb),
            scales: tensor(device, DType::BF16, vec![n, k / group as usize], &sb),
            biases: tensor(device, DType::BF16, vec![n, k / group as usize], &bb),
            bits,
            group,
            gn: 0,
            whole: 0,
        };
        let mut owned = Vec::new();
        let lin =
            prepare_lanes(device, &mut owned, std::slice::from_ref(&triple), n, k, 32, 1, n)
                .unwrap();
        let layout = lane::Layout::new(n, k, bits, group as usize);
        let mut want_w = vec![0u32; layout.weight_words()];
        let mut want_sb = vec![0u16; layout.metadata_elements()];
        pack_tiles(
            Member { words: &words, scales: &scales, biases: &biases, rows: n },
            0,
            n,
            k,
            bits as usize,
            group as usize,
            &mut want_w,
            &mut want_sb,
        );
        lane::reg_order8(&mut want_w, n, k).unwrap();
        assert_eq!(lin.words.buffer.bytes(), u32_bytes(&want_w).as_slice());
        assert_eq!(lin.pairs.buffer.bytes(), u16_bytes(&want_sb).as_slice());
        assert!(lin.raw.is_none());
        assert_eq!(owned.len(), 2);
    }
}

//! Host metadata admission for the DeepSeek V4.1 Metal weight loaders: the
//! queue-and-place bookkeeping of `metal/weights.zig`, `metal/weights_exl3.zig`,
//! `metal/exl3_lane.zig`'s shape/scratch admission, `metal/load_admission.zig`,
//! `metal/pipelines.zig`'s fixed-shape check and `metal/dspark_weights.zig`'s
//! pre-device refusals.
//!
//! These are the host halves the `metal/published_admission_test.zig` walks
//! exercise without a device: every check runs over the pack's metadata only
//! (or over the in-memory source bytes of a synthetic F32 file for `bf16_exact`
//! fill). Device buffers, Metal pipelines, the mapped-shard path, kernel
//! encoding and DSpark head loading stay device gaps.
//!
//! Labelled adaptations: `mtl.Buffer` handles become `u32` buffer ids (or an
//! arena-relative [`Place`]); `Loader::fill` reads through [`crate::pack::Pack`]
//! into an owned byte slice; the error enum flattens the upstream `error{...}`
//! names so the walks can compare them directly.

use std::fmt;

use tensorfold_core::DType;
use tensorfold_core::exl3_format::Codebook;
use tensorfold_core::exl3_gate_up;
use tensorfold_core::exl3_layout;
use tensorfold_core::exl3_projection;

use crate::config::{Config, Format};
use crate::names::{ExpertProj, NativeSpec, Store};
use crate::pack::{self, Info, Pack, Span};
use crate::projection::{self, Projection, ScaleFormat};

/// Kernel load widths (`weights.zig:23`/`:24`).
pub const ALIGN_FP8: u32 = 16;
/// Kernel load width for raw tensors (`weights.zig:24`).
pub const ALIGN_RAW: u32 = 8;
/// Distinct buffers one layer's addresses and Refs may span
/// (`weights.zig:26  pub const max_backing`).
pub const MAX_BACKING: u8 = 8;
/// Distinct mapped shard buffers one layer may read, slot 0 kept for its
/// arena (`weights.zig:28  pub const max_shard_backing`).
pub const MAX_SHARD_BACKING: u8 = MAX_BACKING - 1;
/// `wo_a`'s groups an EXL3 pack may hold (`exl3_lane.zig:51  pub const max_groups`).
pub const MAX_GROUPS: u32 = 8;
/// Rows a decode launch carries (`pipelines.zig:25  pub const max_rows`).
pub const MAX_ROWS: usize = 16;
/// Kernel fixed shapes (`csa2_attn.zig:6-10`, `index.zig:6-8`,
/// `experts.zig:6`/`:9`, `engram.zig:7`, `fp8_rows.zig:7`).
pub const ATTN_HEAD_DIM: u32 = 512;
/// `csa2_attn.zig:7`.
pub const ATTN_WINDOW: u32 = 128;
/// `csa2_attn.zig:8`.
pub const ATTN_MAX_SELECTED: u32 = 512;
/// `csa2_attn.zig:10`.
pub const ATTN_ROPE_DIMS: u32 = 64;
/// `index.zig:6`.
pub const INDEX_HEADS: u32 = 32;
/// `index.zig:7`.
pub const INDEX_DIM: u32 = 128;
/// `index.zig:8`.
pub const INDEX_BLOCK: u32 = 8;
/// `experts.zig:6`.
pub const EXPERTS_HIDDEN: u32 = 5120;
/// `experts.zig:9`.
pub const EXPERTS_TOPK: u32 = 6;
/// `engram.zig:7`.
pub const ENGRAM_HEAD: u32 = 256;
/// `fp8_rows.zig:7`.
pub const FP8_MAX_TILES: u32 = 32;

/// The flattened error names of the host admission paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedProjection,
    UnsupportedBias,
    BadProjectionShape,
    BadTrellis,
    MissingTensor,
    AmbiguousScales,
    BadScales,
    BadMarker,
    UnsupportedExl3Width,
    UnsupportedExl3Shape,
    InvalidExl3Stride,
    InvalidExl3Rows,
    InvalidExl3Shape,
    Overflow,
    UnsupportedNative,
    BadNativeTensor,
    UnsupportedShape,
    TooManyBackingBuffers,
    DsparkOnExl3,
    NoDspark,
    InexactNative,
    UnsupportedAttention,
    UnsupportedIndexer,
    UnsupportedExperts,
    UnsupportedDspark,
    UnsupportedEngram,
    UnsupportedCheckpoint,
    UnsupportedDType,
    PackMissingTensor,
    PackMarkerBad,
    PackRead(&'static str),
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::UnsupportedProjection => "UnsupportedProjection",
            Error::UnsupportedBias => "UnsupportedBias",
            Error::BadProjectionShape => "BadProjectionShape",
            Error::BadTrellis => "BadTrellis",
            Error::MissingTensor => "MissingTensor",
            Error::AmbiguousScales => "AmbiguousScales",
            Error::BadScales => "BadScales",
            Error::BadMarker => "BadMarker",
            Error::UnsupportedExl3Width => "UnsupportedExl3Width",
            Error::UnsupportedExl3Shape => "UnsupportedExl3Shape",
            Error::InvalidExl3Stride => "InvalidExl3Stride",
            Error::InvalidExl3Rows => "InvalidExl3Rows",
            Error::InvalidExl3Shape => "InvalidExl3Shape",
            Error::Overflow => "Overflow",
            Error::UnsupportedNative => "UnsupportedNative",
            Error::BadNativeTensor => "BadNativeTensor",
            Error::UnsupportedShape => "UnsupportedShape",
            Error::TooManyBackingBuffers => "TooManyBackingBuffers",
            Error::DsparkOnExl3 => "DsparkOnExl3",
            Error::NoDspark => "NoDspark",
            Error::InexactNative => "InexactNative",
            Error::UnsupportedAttention => "UnsupportedAttention",
            Error::UnsupportedIndexer => "UnsupportedIndexer",
            Error::UnsupportedExperts => "UnsupportedExperts",
            Error::UnsupportedDspark => "UnsupportedDspark",
            Error::UnsupportedEngram => "UnsupportedEngram",
            Error::UnsupportedCheckpoint => "UnsupportedCheckpoint",
            Error::UnsupportedDType => "UnsupportedDType",
            Error::PackMissingTensor => "MissingTensor",
            Error::PackMarkerBad => "BadMarker",
            Error::PackRead(name) => name,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<pack::Error> for Error {
    fn from(e: pack::Error) -> Error {
        match e {
            pack::Error::MissingTensor => Error::MissingTensor,
            pack::Error::BadMarker | pack::Error::UnknownCodebookMarker => Error::BadMarker,
            pack::Error::AmbiguousScales => Error::AmbiguousScales,
            pack::Error::BadScales => Error::BadScales,
            pack::Error::BadTrellis => Error::BadTrellis,
            pack::Error::UnsupportedProjection => Error::UnsupportedProjection,
            pack::Error::UnsupportedBias => Error::UnsupportedBias,
            pack::Error::UnsupportedDenseProjection => Error::UnsupportedProjection,
            pack::Error::UnsupportedPackedScales => Error::UnsupportedProjection,
            pack::Error::UnsupportedDType => Error::UnsupportedDType,
            pack::Error::ShortRead => Error::PackRead("ShortRead"),
            pack::Error::HeaderOnlyPack => Error::PackRead("HeaderOnlyPack"),
            pack::Error::BadSpan => Error::PackRead("BadSpan"),
            pack::Error::Io => Error::PackRead("Io"),
            pack::Error::BadSafetensors => Error::PackRead("BadSafetensors"),
            pack::Error::NoSafetensors => Error::PackRead("NoSafetensors"),
            pack::Error::BadIndex => Error::PackRead("BadIndex"),
            pack::Error::DuplicateTensor => Error::PackRead("DuplicateTensor"),
        }
    }
}

impl From<exl3_layout::Error> for Error {
    fn from(e: exl3_layout::Error) -> Error {
        match e {
            exl3_layout::Error::BadTrellis => Error::BadTrellis,
            _ => Error::BadMarker,
        }
    }
}

impl From<exl3_projection::Error> for Error {
    fn from(e: exl3_projection::Error) -> Error {
        match e {
            exl3_projection::Error::UnsupportedExl3Shape => Error::UnsupportedExl3Shape,
            exl3_projection::Error::InvalidExl3Shape => Error::InvalidExl3Shape,
            exl3_projection::Error::UnsupportedExl3Width => Error::UnsupportedExl3Width,
            exl3_projection::Error::InvalidExl3Stride => Error::InvalidExl3Stride,
            exl3_projection::Error::Overflow => Error::Overflow,
            exl3_projection::Error::InvalidExl3Rows => Error::InvalidExl3Rows,
            _ => Error::InvalidExl3Shape,
        }
    }
}

/// `weights.zig:50  pub fn bf16Round` (NaN becomes `0x7fc0`).
#[must_use]
pub fn bf16_round(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7fc0;
    }
    let b = v.to_bits();
    ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
}

/// How a tensor is stored (`weights.zig:37  pub const IntoMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntoMode {
    Raw,
    F32,
    Bf16,
    Bf16Exact,
}

/// Where a tensor lands: in a mapped shard's own buffer (`buf` set) or at
/// `off` in the layer's arena (`weights.zig:41  pub const Place`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub buf: Option<u32>,
    pub off: usize,
}

/// One queued tensor (`weights.zig:39  const Item`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    pub info: Info,
    pub into: IntoMode,
    pub at: usize,
}

/// A queued dense FP8 projection (`weights.zig:41  pub const Fp8Place`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Place {
    pub w: Place,
    pub s: Place,
    pub k: u32,
    pub n: u32,
}

/// A layer's dense FP8 projection for `Layer.fp8ProjectionShapes`
/// (`weights.zig:30  pub const Fp8`, geometry only; buffers omitted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8 {
    pub k: u32,
    pub n: u32,
}

/// The fields `weights.Layer.fp8ProjectionShapes` reads
/// (`weights.zig:64  pub const Layer`, host subset).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerShapes {
    pub wq_a: Fp8,
    pub wkv: Fp8,
    pub wq_b: Fp8,
    pub wo_b: Fp8,
    pub shared: [Fp8; 3],
    pub ix_wq_b: Option<Fp8>,
}

/// One named dense FP8 projection (`weights.zig:33  pub const NamedFp8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NamedFp8 {
    pub name: &'static str,
    pub w: Fp8,
}

impl LayerShapes {
    /// Dense FP8 projections timed per layer; appends `ix_wq_b` only when
    /// present (`weights.zig:170  Layer.fp8ProjectionShapes`).
    #[must_use]
    pub fn fp8_projection_shapes(&self) -> ([NamedFp8; 7], usize) {
        let mut out = [NamedFp8 {
            name: "",
            w: Fp8 { k: 0, n: 0 },
        }; 7];
        out[0] = NamedFp8 {
            name: "wq_a",
            w: self.wq_a,
        };
        out[1] = NamedFp8 {
            name: "wkv",
            w: self.wkv,
        };
        out[2] = NamedFp8 {
            name: "wq_b",
            w: self.wq_b,
        };
        out[3] = NamedFp8 {
            name: "wo_b",
            w: self.wo_b,
        };
        out[4] = NamedFp8 {
            name: "shared w1",
            w: self.shared[0],
        };
        out[5] = NamedFp8 {
            name: "shared w2",
            w: self.shared[1],
        };
        if let Some(ix) = self.ix_wq_b {
            out[6] = NamedFp8 {
                name: "ix_wq_b",
                w: ix,
            };
            return (out, 7);
        }
        (out, 6)
    }
}

/// Tensors queued by name, then read into one arena in a single pass
/// (`weights.zig:185  pub const Loader`, host metadata subset).
pub struct Loader<'a> {
    pub pack: &'a Pack,
    pub items: Vec<Item>,
    pub size: usize,
    pub back_ids: Vec<u32>,
    pub nback: u8,
}

impl<'a> Loader<'a> {
    #[must_use]
    pub fn new(pack: &'a Pack) -> Loader<'a> {
        Loader {
            pack,
            items: Vec::new(),
            size: 0,
            back_ids: Vec::new(),
            nback: 0,
        }
    }

    /// A mapped shard buffer this layer reads, once
    /// (`weights.zig:198  Loader.note`).
    ///
    /// # Errors
    /// [`Error::TooManyBackingBuffers`] past `MAX_SHARD_BACKING` distinct ids.
    pub fn note(&mut self, id: u32) -> Result<(), Error> {
        if self.back_ids.contains(&id) {
            return Ok(());
        }
        if self.nback == MAX_SHARD_BACKING {
            return Err(Error::TooManyBackingBuffers);
        }
        self.back_ids.push(id);
        self.nback += 1;
        Ok(())
    }

    /// Queue `info`'s bytes as stored or converted (`weights.zig:207  Loader.add`,
    /// without the mapped-shard path).
    ///
    /// # Errors
    /// [`Error::Overflow`] for a byte size that does not fit `usize`.
    pub fn add(&mut self, info: Info, into: IntoMode, _al: u32) -> Result<Place, Error> {
        let n = usize::try_from(info.nbytes).map_err(|_| Error::Overflow)?;
        let unit = info.dtype.size();
        let bytes = match into {
            IntoMode::Raw => n,
            IntoMode::F32 => n / unit * 4,
            IntoMode::Bf16 | IntoMode::Bf16Exact => n / unit * 2,
        };
        let off = (self.size + 255) & !255;
        self.size = off + bytes;
        self.items.push(Item {
            info,
            into,
            at: off,
        });
        Ok(Place { buf: None, off })
    }

    /// Queue a block's native tensor by spec (`weights.zig:220  Loader.native`).
    ///
    /// # Errors
    /// [`Error::MissingTensor`], [`Error::BadNativeTensor`] or
    /// [`Error::UnsupportedNative`].
    pub fn native(&mut self, block: &str, spec: NativeSpec) -> Result<Place, Error> {
        let name = format!("{block}.{}", spec.suffix);
        let info = self.pack.need(&name)?;
        if !spec.store.accepts(info.dtype) || info.rank != spec.rank {
            return Err(Error::BadNativeTensor);
        }
        let want = spec.dims();
        let got = info.dims();
        if want.len() != got.len() || want.iter().zip(got).any(|(w, g)| *w as usize != *g) {
            return Err(Error::BadNativeTensor);
        }
        let into = match spec.store {
            Store::Norm | Store::F32 | Store::Bias => IntoMode::F32,
            Store::Half => IntoMode::Bf16,
            Store::Param => match info.dtype {
                DType::BF16 => IntoMode::Raw,
                DType::F32 => IntoMode::Bf16Exact,
                _ => return Err(Error::UnsupportedNative),
            },
        };
        self.add(info, into, ALIGN_RAW)
    }

    /// A dense FP8 projection by name (`weights.zig:238  Loader.fp8`).
    ///
    /// # Errors
    /// Projection refusals, [`Error::BadProjectionShape`] or add overflow.
    pub fn fp8(&mut self, block: &str, suffix: &str, k: u32, n: u32) -> Result<Fp8Place, Error> {
        let prefix = format!("{block}.{suffix}");
        let p = projection::read(self.pack, &prefix)?;
        let Projection::Fp8Block {
            weight,
            scale,
            k: pk,
            n: pn,
        } = p
        else {
            return Err(Error::UnsupportedProjection);
        };
        if pk != k as usize || pn != n as usize {
            return Err(Error::BadProjectionShape);
        }
        Ok(Fp8Place {
            w: self.add(weight, IntoMode::Raw, ALIGN_FP8)?,
            s: self.add(scale, IntoMode::Raw, ALIGN_RAW)?,
            k,
            n,
        })
    }

    /// A bf16 projection kept as stored (`weights.zig:249  Loader.half`).
    ///
    /// # Errors
    /// [`Error::BadProjectionShape`] when the name is absent or not `[n][k]` bf16.
    pub fn half(&mut self, block: &str, suffix: &str, k: u32, n: u32) -> Result<Place, Error> {
        let name = format!("{block}.{suffix}.weight");
        let info = self.pack.need(&name)?;
        if !info.is(DType::BF16, &[n as usize, k as usize]) {
            return Err(Error::BadProjectionShape);
        }
        self.add(info, IntoMode::Raw, ALIGN_FP8)
    }

    /// One routed expert's MXFP4 projection (`weights.zig:256  Loader.mxfp4`).
    ///
    /// # Errors
    /// Projection refusals, [`Error::BadProjectionShape`] or add overflow.
    pub fn mxfp4(
        &mut self,
        block: &str,
        e: u32,
        p: ExpertProj,
        c: &Config,
    ) -> Result<[Place; 2], Error> {
        let pname = match p {
            ExpertProj::W1 => "w1",
            ExpertProj::W2 => "w2",
            ExpertProj::W3 => "w3",
        };
        let prefix = format!("{block}.ffn.experts.{e}.{pname}");
        let pr = projection::read(self.pack, &prefix)?;
        let Projection::Mxfp4 {
            weight,
            scale,
            k,
            n,
        } = pr
        else {
            return Err(Error::UnsupportedProjection);
        };
        let kn = p.kn(c);
        if k != kn[0] as usize || n != kn[1] as usize {
            return Err(Error::BadProjectionShape);
        }
        Ok([
            self.add(weight, IntoMode::Raw, ALIGN_RAW)?,
            self.add(scale, IntoMode::Raw, ALIGN_RAW)?,
        ])
    }

    /// Read every queued tensor into `dst` (`weights.zig:267  Loader.fill`,
    /// arena slice only; mapped shard places are not produced by this host
    /// loader).
    ///
    /// # Errors
    /// [`Error::InexactNative`] for a non-zero low half in `bf16_exact`, a
    /// pack read error, or [`Error::BadNativeTensor`] for an unexpected dtype.
    pub fn fill(&self, dst: &mut [u8]) -> Result<(), Error> {
        let mut tmp: Vec<u8> = Vec::new();
        for it in &self.items {
            let n = usize::try_from(it.info.nbytes).map_err(|_| Error::Overflow)?;
            let span = Span {
                offset: 0,
                len: it.info.nbytes,
                stride: 0,
                count: 1,
            };
            if it.into == IntoMode::Raw {
                self.pack.read(it.info, span, &mut dst[it.at..it.at + n])?;
                continue;
            }
            if tmp.len() < n {
                tmp.resize(n, 0);
            }
            self.pack.read(it.info, span, &mut tmp[..n])?;
            let size = it.info.dtype.size();
            let count = n / size;
            for i in 0..count {
                let v = match it.info.dtype {
                    DType::F32 => f32::from_bits(u32::from_le_bytes(
                        tmp[4 * i..4 * i + 4].try_into().expect("4 bytes"),
                    )),
                    DType::BF16 => f32::from_bits(
                        u32::from(u16::from_le_bytes(
                            tmp[2 * i..2 * i + 2].try_into().expect("2 bytes"),
                        )) << 16,
                    ),
                    DType::F16 => tensorfold_core::day0_loader::f16_to_f32(u16::from_le_bytes(
                        tmp[2 * i..2 * i + 2].try_into().expect("2 bytes"),
                    )),
                    _ => return Err(Error::BadNativeTensor),
                };
                let bits = v.to_bits();
                if it.into == IntoMode::Bf16Exact && bits & 0xffff != 0 {
                    return Err(Error::InexactNative);
                }
                match it.into {
                    IntoMode::F32 => {
                        dst[it.at + 4 * i..it.at + 4 * i + 4].copy_from_slice(&bits.to_le_bytes())
                    }
                    IntoMode::Bf16Exact => dst[it.at + 2 * i..it.at + 2 * i + 2]
                        .copy_from_slice(&((bits >> 16) as u16).to_le_bytes()),
                    IntoMode::Bf16 => dst[it.at + 2 * i..it.at + 2 * i + 2]
                        .copy_from_slice(&bf16_round(v).to_le_bytes()),
                    IntoMode::Raw => unreachable!("raw handled above"),
                }
            }
        }
        Ok(())
    }
}

/// `pipelines.zig:12  fn tilesOf` (fp8_rows).
#[must_use]
pub fn tiles_of(k: u32, split: u32) -> u32 {
    let per: u32 = if split == 1 { 32 } else { 8 };
    (k / 32).div_ceil(per)
}

/// `metal/pipelines.zig:32  pub fn check`: the config's fixed kernel shapes,
/// without compiling a pipeline.
///
/// # Errors
/// The named shape refusals; the EXL3 shape/scratch refusals when the format
/// is `exl3`.
pub fn pipelines_check(c: &Config) -> Result<(), Error> {
    if c.head_dim != ATTN_HEAD_DIM || c.rope_dim != ATTN_ROPE_DIMS || c.window != ATTN_WINDOW {
        return Err(Error::UnsupportedAttention);
    }
    if c.index_heads != INDEX_HEADS || c.index_dim != INDEX_DIM || c.index_topk != ATTN_MAX_SELECTED
    {
        return Err(Error::UnsupportedIndexer);
    }
    if c.candidate_block_size != INDEX_BLOCK {
        return Err(Error::UnsupportedIndexer);
    }
    if c.topk != EXPERTS_TOPK || c.experts > 1024 || c.experts < c.topk {
        return Err(Error::UnsupportedExperts);
    }
    if c.mtp_layers > 0
        && c.dspark_experts > 0
        && (c.dspark_experts > c.experts
            || c.dspark_experts % 8 != 0
            || c.dspark_topk == 0
            || c.dspark_topk > c.topk)
    {
        return Err(Error::UnsupportedDspark);
    }
    if c.hidden > EXPERTS_HIDDEN || c.expert_width > 3072 || c.shared_experts != 1 {
        return Err(Error::UnsupportedExperts);
    }
    if c.hc_mult != 4 || c.q_lora % 32 != 0 || c.o_lora % 32 != 0 {
        return Err(Error::UnsupportedShape);
    }
    if c.heads % c.o_groups != 0 || ((c.heads / c.o_groups) * c.head_dim) % 32 != 0 {
        return Err(Error::UnsupportedShape);
    }
    let eng_k = u64::from(c.hash_cols()) * u64::from(c.engram_head_dim);
    if !c.engram_layers.is_empty()
        && (c.engram_head_dim != ENGRAM_HEAD
            || (c.engram_gate_clamp - 1e-6).abs() > 0.0
            || tiles_of(eng_k as u32, 1) > FP8_MAX_TILES)
    {
        return Err(Error::UnsupportedEngram);
    }
    exl3_lane_check(c)
}

/// `metal/load_admission.zig:4  pub fn checkDrafts`.
///
/// # Errors
/// [`Error::DsparkOnExl3`] for drafts enabled on an EXL3 checkpoint with MTP.
pub fn check_drafts(c: &Config, enabled: bool) -> Result<(), Error> {
    if enabled && c.mtp_layers > 0 && c.format == Format::Exl3 {
        return Err(Error::DsparkOnExl3);
    }
    Ok(())
}

/// `metal/dspark_weights.zig:104  pub fn load`'s pre-device admission: the
/// host refusals it raises before any device allocation or pack read.
///
/// # Errors
/// [`Error::NoDspark`], [`Error::DsparkOnExl3`] or (EXL3 format) the group
/// admission refusal. `Ok(())` means the metadata admits a DSpark load; the
/// device loader itself is unported.
pub fn dspark_load_admission(c: &Config) -> Result<(), Error> {
    if c.mtp_layers == 0 || c.dspark_targets.is_empty() {
        return Err(Error::NoDspark);
    }
    check_drafts(c, true)?;
    Ok(())
}

/// The host shape list of `metal/exl3_lane.zig:37  fn shapes`.
fn exl3_shapes(c: &Config) -> Vec<[usize; 2]> {
    let kg = (c.heads as usize) / c.o_groups as usize * c.head_dim as usize;
    let mut out = vec![
        [c.hidden as usize, c.q_lora as usize],
        [c.hidden as usize, c.head_dim as usize],
        [c.q_lora as usize, c.heads as usize * c.head_dim as usize],
        [kg, c.o_lora as usize],
        [c.o_groups as usize * c.o_lora as usize, c.hidden as usize],
        [
            c.q_lora as usize,
            c.index_heads as usize * c.index_dim as usize,
        ],
        [c.head_dim as usize, c.index_dim as usize],
        [c.hidden as usize, c.expert_width as usize],
        [c.expert_width as usize, c.hidden as usize],
        [c.hidden as usize, c.vocab as usize],
    ];
    if !c.engram_layers.is_empty() {
        out.push([
            c.hash_cols() as usize * c.engram_head_dim as usize,
            (c.hc_mult as usize + 1) * c.hidden as usize,
        ]);
    }
    out
}

fn align16(v: usize) -> usize {
    (v + 15) & !15usize
}

/// `metal/experts_exl3.zig:88  pub fn scratchBytes` for the experts call.
fn experts_exl3_scratch_bytes(k: usize, n: usize, experts: u32, topk: u32) -> Result<usize, Error> {
    let _ = experts;
    let pairs = MAX_ROWS.checked_mul(topk as usize).ok_or(Error::Overflow)?;
    let up_sums = align16(
        2usize
            .checked_mul(pairs)
            .and_then(|v| v.checked_mul(k))
            .and_then(|v| v.checked_mul(2))
            .ok_or(Error::Overflow)?,
    );
    let up_end = up_sums
        .checked_add(
            2usize
                .checked_mul(pairs)
                .and_then(|v| v.checked_mul(n))
                .and_then(|v| v.checked_mul(4))
                .ok_or(Error::Overflow)?,
        )
        .ok_or(Error::Overflow)?;
    let down_sums = align16(
        pairs
            .checked_mul(n)
            .and_then(|v| v.checked_mul(2))
            .ok_or(Error::Overflow)?,
    );
    let down_end = down_sums
        .checked_add(
            pairs
                .checked_mul(k)
                .and_then(|v| v.checked_mul(4))
                .ok_or(Error::Overflow)?,
        )
        .ok_or(Error::Overflow)?;
    Ok(up_end.max(down_end))
}

/// `metal/exl3_lane.zig:39  pub fn check`.
///
/// # Errors
/// [`Error::UnsupportedShape`] past `MAX_GROUPS`, or the shape refusals of
/// the EXL3 projection/gate-up/experts scratch arithmetic.
pub fn exl3_lane_check(c: &Config) -> Result<(), Error> {
    if c.format != Format::Exl3 {
        return Ok(());
    }
    if c.o_groups > MAX_GROUPS {
        return Err(Error::UnsupportedShape);
    }
    for s in exl3_shapes(c) {
        exl3_projection::scratch_bytes(s[0], s[1], MAX_ROWS)?;
    }
    exl3_gate_up::scratch_bytes(c.hidden as usize, c.expert_width as usize, MAX_ROWS)?;
    Ok(())
}

/// Scratch of one EXL3 launch at the widest linear (gate and up take two), or
/// 0 for the release's format (`metal/exl3_lane.zig:54  pub fn scratchBytes`).
///
/// # Errors
/// The shape/rows/overflow refusals of the scratch arithmetic.
pub fn exl3_lane_scratch_bytes(c: &Config) -> Result<usize, Error> {
    if c.format != Format::Exl3 {
        return Ok(0);
    }
    let mut most: usize = 0;
    for s in exl3_shapes(c) {
        most = most.max(exl3_projection::scratch_bytes(s[0], s[1], MAX_ROWS)?);
    }
    let gu = exl3_gate_up::scratch_bytes(c.hidden as usize, c.expert_width as usize, MAX_ROWS)?;
    let xe = experts_exl3_scratch_bytes(
        c.hidden as usize,
        c.expert_width as usize,
        c.experts,
        c.topk,
    )?;
    Ok(most.max(gu).max(xe))
}

/// Host geometry of `exl3_projection.Matrix` (`metal/exl3_projection.zig`
/// aliased as `exl3_proj`), without Metal buffer views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostMatrix {
    pub k: usize,
    pub n: usize,
    pub halves: u16,
    pub book: Codebook,
    pub tile_k_stride: usize,
    pub tile_n_stride: usize,
}

/// The descriptor fields `exl3_projection.descriptor` derives on the host
/// (GPU addresses omitted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostDescriptor {
    pub halves: u16,
    pub codebook: u32,
    pub tile_k_stride: u64,
    pub tile_n_stride: u64,
}

impl HostMatrix {
    fn tile_bytes(&self) -> usize {
        self.halves as usize * 8 * 2
    }

    fn n_stride(&self) -> usize {
        if self.tile_n_stride == 0 {
            self.tile_bytes()
        } else {
            self.tile_n_stride
        }
    }

    /// `exl3_projection.Matrix.validate` geometry half.
    ///
    /// # Errors
    /// [`Error::UnsupportedExl3Shape`], [`Error::UnsupportedExl3Width`],
    /// [`Error::Overflow`] or [`Error::InvalidExl3Stride`].
    pub fn validate(&self) -> Result<(), Error> {
        if self.k == 0
            || self.n == 0
            || self.k % 128 != 0
            || self.n % 128 != 0
            || self.k > u32::MAX as usize
            || self.n > u32::MAX as usize
        {
            return Err(Error::UnsupportedExl3Shape);
        }
        if self.halves < 2
            || self.halves > 16
            || (self.halves % 2 == 1 && (self.book != Codebook::Mul1 || self.halves > 7))
        {
            return Err(Error::UnsupportedExl3Width);
        }
        let n_stride = self.n_stride();
        let row_bytes = (self.n / 16).checked_mul(n_stride).ok_or(Error::Overflow)?;
        let k_stride = if self.tile_k_stride == 0 {
            row_bytes
        } else {
            self.tile_k_stride
        };
        if n_stride < self.tile_bytes()
            || n_stride % 2 != 0
            || k_stride < row_bytes
            || k_stride % 2 != 0
        {
            return Err(Error::InvalidExl3Stride);
        }
        Ok(())
    }

    /// `exl3_projection.zig:63  fn storageBytes`.
    ///
    /// # Errors
    /// The validate refusals and [`Error::Overflow`].
    pub fn storage_bytes(&self) -> Result<usize, Error> {
        self.validate()?;
        let k_stride = if self.tile_k_stride == 0 {
            (self.n / 16)
                .checked_mul(self.n_stride())
                .ok_or(Error::Overflow)?
        } else {
            self.tile_k_stride
        };
        let last_k = (self.k / 16 - 1)
            .checked_mul(k_stride)
            .ok_or(Error::Overflow)?;
        let last_n = (self.n / 16 - 1)
            .checked_mul(self.n_stride())
            .ok_or(Error::Overflow)?;
        last_k
            .checked_add(last_n)
            .and_then(|v| v.checked_add(self.tile_bytes()))
            .ok_or(Error::Overflow)
    }

    /// `exl3_projection.zig:109  pub fn descriptor`, host-error half (the
    /// storage/stride arithmetic runs before any address is formed).
    ///
    /// # Errors
    /// The storage/stride refusals.
    pub fn descriptor(&self) -> Result<HostDescriptor, Error> {
        let _ = self.storage_bytes()?;
        let codebook = match self.book {
            Codebook::Inst3 => 0,
            Codebook::Mcg => 1,
            Codebook::Mul1 => 2,
        };
        Ok(HostDescriptor {
            halves: self.halves,
            codebook,
            tile_k_stride: if self.tile_k_stride == 0 {
                (self.n / 16 * self.n_stride()) as u64
            } else {
                self.tile_k_stride as u64
            },
            tile_n_stride: self.n_stride() as u64,
        })
    }
}

/// Validate `k x n` at `halves`/`book` with the matrix's default strides
/// (`exl3_projection.Matrix.validate` as `weights_exl3.group` calls it).
fn validate_matrix_geometry(k: u32, n: u32, halves: u16, book: Codebook) -> Result<(), Error> {
    HostMatrix {
        k: k as usize,
        n: n as usize,
        halves,
        book,
        tile_k_stride: 0,
        tile_n_stride: 0,
    }
    .validate()
}

/// The host half of `metal/weights_exl3.zig:37  pub const Placed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    pub trellis: Place,
    pub su: Place,
    pub sv: Place,
    pub marker: Option<Place>,
    pub book: Codebook,
    pub k: u32,
    pub n: u32,
    pub halves: u16,
    pub signs: bool,
}

/// `metal/weights_exl3.zig:26  pub struct Dense` holding [`Placed`] groups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DensePlaced {
    pub wq_a: Placed,
    pub wkv: Placed,
    pub wq_b: Placed,
    pub wo_a: [Option<Placed>; MAX_GROUPS as usize],
    pub wo_b: Placed,
    pub comp_wkv: Option<Placed>,
    pub comp_wgate: Option<Placed>,
    pub ix_wk: Option<Placed>,
    pub ix_wq_b: Option<Placed>,
    pub shared: [Placed; 3],
    pub engram_wkv: Option<Placed>,
}

/// `metal/weights_exl3.zig:41  pub const Places`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Places {
    pub dense: DensePlaced,
    pub experts: Vec<[Placed; 3]>,
}

/// `metal/weights_exl3.zig:47  pub fn group`: queue `prefix`'s trellis group,
/// refusing anything not one of `k x n` in a width and codebook the kernels
/// decode.
///
/// # Errors
/// [`Error::UnsupportedProjection`], [`Error::BadProjectionShape`],
/// [`Error::BadMarker`] or the width/shape refusals.
pub fn weights_exl3_group(
    l: &mut Loader<'_>,
    prefix: &str,
    k: u32,
    n: u32,
) -> Result<Placed, Error> {
    let p = projection::trellis_group(l.pack, prefix)?;
    let Projection::Exl3 {
        trellis,
        geometry,
        scales,
        marker,
    } = p
    else {
        return Err(Error::UnsupportedProjection);
    };
    if geometry.k() != k || geometry.n() != n {
        return Err(Error::BadProjectionShape);
    }
    let marker_name = l.pack.marker(prefix)?;
    let book: Codebook = match marker_name.as_deref() {
        Some(name) if name.ends_with(".mul1") => Codebook::Mul1,
        Some(_) => Codebook::Mcg,
        None => Codebook::Inst3,
    };
    let halves = u16::try_from(geometry.k2()).map_err(|_| Error::Overflow)?;
    validate_matrix_geometry(k, n, halves, book)?;
    Ok(Placed {
        trellis: l.add(trellis, IntoMode::Raw, 2)?,
        su: l.add(scales.input, IntoMode::Raw, 2)?,
        sv: l.add(scales.output, IntoMode::Raw, 2)?,
        marker: match marker {
            Some(info) => Some(l.add(info, IntoMode::Raw, 4)?),
            None => None,
        },
        book,
        k,
        n,
        halves,
        signs: scales.format == ScaleFormat::PackedSigns,
    })
}

fn named_group(
    l: &mut Loader<'_>,
    block: &str,
    suffix: &str,
    k: u32,
    n: u32,
) -> Result<Placed, Error> {
    weights_exl3_group(l, &format!("{block}.{suffix}"), k, n)
}

/// `metal/weights_exl3.zig:75  pub fn place`: layer `layer`'s trellis groups
/// under `block`, each against the config's K x N.
///
/// # Errors
/// [`Error::UnsupportedShape`] past `MAX_GROUPS` or any group refusal.
pub fn weights_exl3_place(
    l: &mut Loader<'_>,
    block: &str,
    c: &Config,
    layer: u32,
) -> Result<Places, Error> {
    if c.o_groups > MAX_GROUPS {
        return Err(Error::UnsupportedShape);
    }
    let kg = c.heads / c.o_groups * c.head_dim;
    let w = c.expert_width;
    let wq_a = named_group(l, block, "attn.wq_a", c.hidden, c.q_lora)?;
    let wkv = named_group(l, block, "attn.wkv", c.hidden, c.head_dim)?;
    let wq_b = named_group(l, block, "attn.wq_b", c.q_lora, c.heads * c.head_dim)?;
    let wo_b = named_group(l, block, "attn.wo_b", c.o_groups * c.o_lora, c.hidden)?;
    let shared = [
        named_group(l, block, "ffn.shared_experts.w1", c.hidden, w)?,
        named_group(l, block, "ffn.shared_experts.w2", w, c.hidden)?,
        named_group(l, block, "ffn.shared_experts.w3", c.hidden, w)?,
    ];
    let mut dense = DensePlaced {
        wq_a,
        wkv,
        wq_b,
        wo_a: [None; MAX_GROUPS as usize],
        wo_b,
        comp_wkv: None,
        comp_wgate: None,
        ix_wk: None,
        ix_wq_b: None,
        shared,
        engram_wkv: None,
    };
    for gi in 0..c.o_groups {
        let p = weights_exl3_group(l, &format!("{block}.attn.wo_a.slice.{gi}"), kg, c.o_lora)?;
        dense.wo_a[gi as usize] = Some(p);
    }
    if c.is_kv_source(layer) {
        dense.comp_wkv = Some(named_group(
            l,
            block,
            "attn.compressor.wkv",
            c.hidden,
            c.head_dim,
        )?);
        if c.compress_ratio(layer) > 1 {
            dense.comp_wgate = Some(named_group(
                l,
                block,
                "attn.compressor.wgate",
                c.hidden,
                c.head_dim,
            )?);
        }
        dense.ix_wk = Some(named_group(
            l,
            block,
            "attn.indexer.wk",
            c.head_dim,
            c.index_dim,
        )?);
    }
    if c.is_index_source(layer) {
        dense.ix_wq_b = Some(named_group(
            l,
            block,
            "attn.indexer.wq_b",
            c.q_lora,
            c.index_heads * c.index_dim,
        )?);
    }
    if c.is_engram(layer) {
        dense.engram_wkv = Some(named_group(
            l,
            block,
            "engram.wkv",
            c.hash_cols() * c.engram_head_dim,
            (c.hc_mult + 1) * c.hidden,
        )?);
    }
    let count = c.experts_of(layer).0;
    let mut experts = Vec::with_capacity(count as usize);
    for i in 0..count {
        let pre = format!("{block}.ffn.experts.{i}");
        experts.push([
            named_group(l, &pre, "w1", c.hidden, w)?,
            named_group(l, &pre, "w3", c.hidden, w)?,
            named_group(l, &pre, "w2", w, c.hidden)?,
        ]);
    }
    Ok(Places { dense, experts })
}

/// `metal/weights_exl3.zig:126  fn magic`: its codebook's marker value.
fn magic(book: Codebook) -> u32 {
    match book {
        Codebook::Mul1 => exl3_layout::MARKER_MUL1,
        Codebook::Mcg => exl3_layout::MARKER_MCG,
        Codebook::Inst3 => unreachable!("an inst3 group has no marker"),
    }
}

/// `metal/weights_exl3.zig:135  pub fn checkMarker`: a group's marker holds
/// its codebook's value in the arena bytes.
///
/// # Errors
/// [`Error::BadMarker`] for a marker value other than the book's magic.
pub fn check_marker(p: Placed, arena: &[u8]) -> Result<(), Error> {
    let Some(mk) = p.marker else {
        return Ok(());
    };
    if mk.buf.is_some() {
        // a mapped marker keeps its bytes in the shard buffer (device path)
        return Ok(());
    }
    let at = arena
        .get(mk.off..mk.off.saturating_add(4))
        .ok_or(Error::BadMarker)?;
    let v = u32::from_le_bytes(at.try_into().expect("4 bytes"));
    if v != magic(p.book) {
        return Err(Error::BadMarker);
    }
    Ok(())
}

/// `metal/weights_exl3.zig:142  pub fn checkMarkers`: every queued group's
/// marker, after the loader's fill.
///
/// # Errors
/// [`Error::BadMarker`] for the first mismatching marker.
pub fn check_markers(p: &Places, arena: &[u8]) -> Result<(), Error> {
    let d = &p.dense;
    for g in [d.wq_a, d.wkv, d.wq_b, d.wo_b] {
        check_marker(g, arena)?;
    }
    for g in d.wo_a.iter().flatten() {
        check_marker(*g, arena)?;
    }
    for g in [d.comp_wkv, d.comp_wgate, d.ix_wk, d.ix_wq_b, d.engram_wkv]
        .into_iter()
        .flatten()
    {
        check_marker(g, arena)?;
    }
    for g in d.shared {
        check_marker(g, arena)?;
    }
    for e in &p.experts {
        for g in e {
            check_marker(*g, arena)?;
        }
    }
    Ok(())
}

/// `metal/weights.zig:397  pub fn loadTopFrom`'s host validation: embed,
/// head (release) or head trellis group (EXL3), and the final norm, refused
/// before any arena allocation.
///
/// # Errors
/// [`Error::MissingTensor`], [`Error::BadNativeTensor`] or the head group's
/// refusals.
pub fn load_top_validate(pack: &Pack, c: &Config) -> Result<(), Error> {
    let mut l = Loader::new(pack);
    let heads: &[&str] = if c.format == Format::Exl3 {
        &["embed.weight"]
    } else {
        &["embed.weight", "head.weight"]
    };
    let vocab_hidden = [c.vocab as usize, c.hidden as usize];
    for name in heads {
        let info = pack.need(name)?;
        if !info.is(DType::BF16, &vocab_hidden) {
            return Err(Error::BadNativeTensor);
        }
        l.add(info, IntoMode::Raw, ALIGN_FP8)?;
    }
    if c.format == Format::Exl3 {
        let _ = weights_exl3_group(&mut l, "head", c.hidden, c.vocab)?;
    }
    let norm = pack.need("norm.weight")?;
    if !(norm.is(DType::BF16, &[c.hidden as usize]) || norm.is(DType::F32, &[c.hidden as usize])) {
        return Err(Error::BadNativeTensor);
    }
    l.add(norm, IntoMode::F32, ALIGN_RAW)?;
    Ok(())
}

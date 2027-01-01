//! Host metadata of DeepSeek V4.1's Metal weights loader: projection shape
//! names, BF16 rounding, and the tensor queue/fill conversions.
//!
//! Port of the host subset of
//! `zig/src/families/deepseek_v41/metal/weights.zig`: `max_backing` (`:25`),
//! `max_shard_backing` (`:27`), `Fp8`/`NamedFp8` (`:30`/`:33`),
//! `Into` (`:39`), `bf16Round` (`:57`), `fp8ProjectionShapes` (`:130`),
//! `Loader.note` (`:159`), `Loader.add` (`:167`), `Loader.native` (`:184`),
//! `Loader.fp8` (`:202`), `Loader.half` (`:212`), `Loader.mxfp4` (`:219`),
//! `Loader.fill` (`:228`) and the inline walk at `:423`. The Metal buffers,
//! `Map` (mapped shards), device allocation, layer assembly and the top-level
//! loader's device uploads stay device-bound and unported.
//!
//! Labelled adaptations: [`Place`] carries the arena offset only (no Metal
//! buffer handle) and the `al` argument of [`Loader::add`] is accepted but
//! unused because the host loader has no mapped-shard map; [`Loader::note`]
//! tracks host buffer ids (`u32`) rather than Metal buffer ids; checked
//! arithmetic returns [`Error::Overflow`]/[`Error::ArenaTooSmall`] instead of
//! trapping; F16 narrowing uses core's
//! [`tensorfold_core::exl3_format::f64_of_f16_bits`].

use tensorfold_core::DType;
use tensorfold_core::exl3_format;
use tensorfold_core::exl3_layout::Span;

use crate::config::Config;
use crate::metal_ctx::{Fp8, Ref};
use crate::names::{ExpertProj, NativeSpec, Store};
use crate::pack::{Error as PackError, Info, Pack};
use crate::projection::{self, Projection};

/// Distinct buffers one layer's addresses and Refs may span (its arena and
/// the mapped shards it touches).
///
/// Upstream: `weights.zig:25  pub const max_backing`.
pub const MAX_BACKING: usize = 8;
/// Distinct mapped shard buffers one layer may read while keeping slot 0 for
/// its arena.
///
/// Upstream: `weights.zig:27  pub const max_shard_backing`.
pub const MAX_SHARD_BACKING: usize = MAX_BACKING - 1;
/// Dense FP8 weights are read as uint4.
const ALIGN_FP8: u32 = 16;
/// Every other raw tensor is read as uint2 at most.
const ALIGN_RAW: u32 = 8;

/// A named dense FP8 projection of one layer for timing runs.
///
/// Upstream: `weights.zig:33  pub const NamedFp8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NamedFp8 {
    pub name: &'static str,
    pub w: Fp8,
}

/// How a tensor is stored: as read, widened to fp32, rounded to bf16, or
/// narrowed to bf16 only where no bit is lost.
///
/// Upstream: `weights.zig:39  pub const Into`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Into {
    Raw,
    F32,
    Bf16,
    Bf16Exact,
}

/// Where a tensor lands: at `off` in the layer's arena.
///
/// Upstream: `weights.zig:43  pub const Place` (host offset; the mapped
/// shard buffer field is omitted).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Place {
    pub off: usize,
}

/// A queued FP8 projection's places.
///
/// Upstream: `weights.zig:55  pub const Fp8Place`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Place {
    pub w: Place,
    pub s: Place,
    pub k: u32,
    pub n: u32,
}

/// The dense FP8 projection shape fields of a layer
/// (`weights.zig:64  pub const Layer`, host subset): only the fields
/// `fp8ProjectionShapes` reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layer {
    pub wq_a: Fp8,
    pub wkv: Fp8,
    pub wq_b: Fp8,
    pub wo_b: Fp8,
    pub shared: [Fp8; 3],
    pub ix_wq_b: Option<Fp8>,
}

impl Layer {
    /// Dense FP8 projections timed per layer; appends `ix_wq_b` only when
    /// present.
    ///
    /// Upstream: `weights.zig:138  Layer.fp8ProjectionShapes`.
    pub fn fp8_projection_shapes<'a>(&self, out: &'a mut [NamedFp8; 7]) -> &'a [NamedFp8] {
        out[..6].copy_from_slice(&[
            NamedFp8 {
                name: "wq_a",
                w: self.wq_a,
            },
            NamedFp8 {
                name: "wkv",
                w: self.wkv,
            },
            NamedFp8 {
                name: "wq_b",
                w: self.wq_b,
            },
            NamedFp8 {
                name: "wo_b",
                w: self.wo_b,
            },
            NamedFp8 {
                name: "shared w1",
                w: self.shared[0],
            },
            NamedFp8 {
                name: "shared w2",
                w: self.shared[1],
            },
        ]);
        if let Some(ix) = self.ix_wq_b {
            out[6] = NamedFp8 {
                name: "ix_wq_b",
                w: ix,
            };
            return &out[..7];
        }
        &out[..6]
    }
}

/// Round fp32 to bf16 bits, NaN canonical.
///
/// Upstream: `weights.zig:57  pub fn bf16Round`.
#[must_use]
pub fn bf16_round(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return 0x7fc0;
    }
    ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
}

/// The loader's refusals: pack/projection refusals plus the weights-specific
/// ones and the host arithmetic guards.
///
/// Upstream: `weights.zig`'s `BadNativeTensor`/`UnsupportedNative`/
/// `UnsupportedProjection`/`BadProjectionShape`/`TooManyBackingBuffers`/
/// `InexactNative` plus `pack`/`projection` errors; `Overflow` and
/// `ArenaTooSmall` are port-added safety guards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Pack(PackError),
    BadNativeTensor,
    UnsupportedNative,
    UnsupportedProjection,
    BadProjectionShape,
    TooManyBackingBuffers,
    InexactNative,
    Overflow,
    ArenaTooSmall,
}

impl Error {
    /// The error's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Pack(e) => e.name(),
            Error::BadNativeTensor => "BadNativeTensor",
            Error::UnsupportedNative => "UnsupportedNative",
            Error::UnsupportedProjection => "UnsupportedProjection",
            Error::BadProjectionShape => "BadProjectionShape",
            Error::TooManyBackingBuffers => "TooManyBackingBuffers",
            Error::InexactNative => "InexactNative",
            Error::Overflow => "Overflow",
            Error::ArenaTooSmall => "ArenaTooSmall",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Pack(e) => e.fmt(f),
            _ => f.write_str(self.name()),
        }
    }
}

impl std::error::Error for Error {}

impl From<PackError> for Error {
    fn from(e: PackError) -> Error {
        Error::Pack(e)
    }
}

/// One queued tensor: its pack info, conversion and arena offset.
///
/// Upstream: `weights.zig:42  const Item`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    pub info: Info,
    pub into: Into,
    pub at: usize,
}

/// Tensors queued by name, then read into one arena in a single pass
/// (`fill`).
///
/// Upstream: `weights.zig:148  pub const Loader` (host subset: no allocator
/// parameter, no mapped-shard map, no Metal buffer handles).
pub struct Loader<'p> {
    pack: &'p Pack,
    items: Vec<Item>,
    size: usize,
    back: [u32; MAX_SHARD_BACKING],
    nback: u8,
}

impl<'p> Loader<'p> {
    /// An empty loader over `pack`.
    #[must_use]
    pub fn new(pack: &'p Pack) -> Loader<'p> {
        Loader {
            pack,
            items: Vec::new(),
            size: 0,
            back: [0; MAX_SHARD_BACKING],
            nback: 0,
        }
    }

    /// Tensors queued so far, in queue order.
    #[must_use]
    pub fn items(&self) -> &[Item] {
        &self.items
    }

    /// Arena bytes queued so far (256-byte aligned items).
    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    /// The backing buffer ids noted so far.
    #[must_use]
    pub fn backing(&self) -> &[u32] {
        &self.back[..self.nback as usize]
    }

    /// Number of distinct backing buffers noted.
    #[must_use]
    pub fn nback(&self) -> u8 {
        self.nback
    }

    /// A mapped shard buffer this layer reads, once.
    ///
    /// Upstream: `weights.zig:159  Loader.note` (host ids stand in for
    /// `mtl.Buffer.id`).
    ///
    /// # Errors
    /// [`Error::TooManyBackingBuffers`] past [`MAX_SHARD_BACKING`].
    pub fn note(&mut self, id: u32) -> Result<(), Error> {
        if self.backing().contains(&id) {
            return Ok(());
        }
        if self.nback as usize == MAX_SHARD_BACKING {
            return Err(Error::TooManyBackingBuffers);
        }
        self.back[self.nback as usize] = id;
        self.nback += 1;
        Ok(())
    }

    /// Bytes as stored go to the arena at a 256-byte aligned offset.
    ///
    /// Upstream: `weights.zig:167  Loader.add` (`al` only tunes mapped-shard
    /// placement upstream, so it is unused in the host loader).
    ///
    /// # Errors
    /// [`Error::Overflow`] when the arena extent overflows `usize`.
    pub fn add(&mut self, info: Info, into: Into, _al: u32) -> Result<Place, Error> {
        let n = usize::try_from(info.nbytes).map_err(|_| Error::Overflow)?;
        let elem = info.dtype.size();
        let bytes = match into {
            Into::Raw => n,
            Into::F32 => n
                .checked_div(elem)
                .and_then(|c| c.checked_mul(4))
                .ok_or(Error::Overflow)?,
            Into::Bf16 | Into::Bf16Exact => n
                .checked_div(elem)
                .and_then(|c| c.checked_mul(2))
                .ok_or(Error::Overflow)?,
        };
        let off = self
            .size
            .div_ceil(256)
            .checked_mul(256)
            .ok_or(Error::Overflow)?;
        self.size = off.checked_add(bytes).ok_or(Error::Overflow)?;
        self.items.push(Item {
            info,
            into,
            at: off,
        });
        Ok(Place { off })
    }

    /// Queue a native tensor of `block` by its spec.
    ///
    /// Upstream: `weights.zig:184  Loader.native`.
    ///
    /// # Errors
    /// [`Error::BadNativeTensor`], [`Error::UnsupportedNative`], the pack's
    /// errors, or [`Error::Overflow`].
    pub fn native(&mut self, block: &str, spec: NativeSpec) -> Result<Place, Error> {
        let name = format!("{block}.{}", spec.suffix);
        let info = self.pack.need(&name)?;
        if !spec.store.accepts(info.dtype) || info.rank != spec.rank {
            return Err(Error::BadNativeTensor);
        }
        for (want, got) in spec.dims().iter().zip(info.dims()) {
            if usize::try_from(*want).map_err(|_| Error::Overflow)? != *got {
                return Err(Error::BadNativeTensor);
            }
        }
        let into = match spec.store {
            Store::Norm | Store::F32 | Store::Bias => Into::F32,
            Store::Half => Into::Bf16,
            // an EXL3 pack widens the release's bf16 parameters to fp32; any
            // other value is refused at the fill
            Store::Param => match info.dtype {
                DType::BF16 => Into::Raw,
                DType::F32 => Into::Bf16Exact,
                _ => return Err(Error::UnsupportedNative),
            },
        };
        self.add(info, into, ALIGN_RAW)
    }

    /// Queue a dense FP8 projection of `block`.
    ///
    /// Upstream: `weights.zig:202  Loader.fp8`.
    ///
    /// # Errors
    /// [`Error::UnsupportedProjection`], [`Error::BadProjectionShape`], the
    /// pack's errors, or [`Error::Overflow`].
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
        if pk != usize::try_from(k).map_err(|_| Error::Overflow)?
            || pn != usize::try_from(n).map_err(|_| Error::Overflow)?
        {
            return Err(Error::BadProjectionShape);
        }
        Ok(Fp8Place {
            w: self.add(weight, Into::Raw, ALIGN_FP8)?,
            s: self.add(scale, Into::Raw, ALIGN_RAW)?,
            k,
            n,
        })
    }

    /// Queue a bf16 projection kept as stored: `{block}.{suffix}.weight`
    /// `[n][k]`.
    ///
    /// Upstream: `weights.zig:212  Loader.half`.
    ///
    /// # Errors
    /// [`Error::BadProjectionShape`], the pack's errors, or
    /// [`Error::Overflow`].
    pub fn half(&mut self, block: &str, suffix: &str, k: u32, n: u32) -> Result<Place, Error> {
        let name = format!("{block}.{suffix}.weight");
        let info = self.pack.need(&name)?;
        let n_usize = usize::try_from(n).map_err(|_| Error::Overflow)?;
        let k_usize = usize::try_from(k).map_err(|_| Error::Overflow)?;
        if !info.is(DType::BF16, &[n_usize, k_usize]) {
            return Err(Error::BadProjectionShape);
        }
        self.add(info, Into::Raw, ALIGN_FP8)
    }

    /// Queue one routed expert's MXFP4 projection `w` and its scales.
    ///
    /// Upstream: `weights.zig:219  Loader.mxfp4`.
    ///
    /// # Errors
    /// [`Error::UnsupportedProjection`], [`Error::BadProjectionShape`], the
    /// pack's errors, or [`Error::Overflow`].
    pub fn mxfp4(
        &mut self,
        block: &str,
        e: u32,
        p: ExpertProj,
        c: &Config,
    ) -> Result<[Place; 2], Error> {
        let suffix = match p {
            ExpertProj::W1 => "w1",
            ExpertProj::W2 => "w2",
            ExpertProj::W3 => "w3",
        };
        let prefix = format!("{block}.ffn.experts.{e}.{suffix}");
        let pr = projection::read(self.pack, &prefix)?;
        let Projection::Mxfp4 {
            weight,
            scale,
            k: pk,
            n: pn,
        } = pr
        else {
            return Err(Error::UnsupportedProjection);
        };
        let kn = p.kn(c);
        if pk != usize::try_from(kn[0]).map_err(|_| Error::Overflow)?
            || pn != usize::try_from(kn[1]).map_err(|_| Error::Overflow)?
        {
            return Err(Error::BadProjectionShape);
        }
        Ok([
            self.add(weight, Into::Raw, ALIGN_RAW)?,
            self.add(scale, Into::Raw, ALIGN_RAW)?,
        ])
    }

    /// Read every queued tensor into `dst` (an arena of at least
    /// [`Loader::size`] bytes), converting non-raw tensors as upstream does.
    ///
    /// Upstream: `weights.zig:228  Loader.fill` (`io` dropped: the pack reads
    /// through its own positional file handle).
    ///
    /// # Errors
    /// [`Error::ArenaTooSmall`], [`Error::BadNativeTensor`],
    /// [`Error::InexactNative`], [`Error::Overflow`], or the pack's errors.
    pub fn fill(&self, dst: &mut [u8]) -> Result<(), Error> {
        if dst.len() < self.size {
            return Err(Error::ArenaTooSmall);
        }
        let mut tmp: Vec<u8> = Vec::new();
        for it in &self.items {
            let n = usize::try_from(it.info.nbytes).map_err(|_| Error::Overflow)?;
            let end = it.at.checked_add(n).ok_or(Error::Overflow)?;
            let span = Span {
                offset: 0,
                len: it.info.nbytes,
                stride: 0,
                count: 1,
            };
            if it.into == Into::Raw {
                let slot = dst.get_mut(it.at..end).ok_or(Error::ArenaTooSmall)?;
                self.pack.read(it.info, span, slot)?;
                continue;
            }
            tmp.resize(n, 0);
            self.pack.read(it.info, span, &mut tmp)?;
            let count = n / it.info.dtype.size();
            for i in 0..count {
                let v: f32 = match it.info.dtype {
                    DType::F32 => {
                        let b = tmp
                            .get(4 * i..4 * i + 4)
                            .and_then(|s| <[u8; 4]>::try_from(s).ok())
                            .ok_or(Error::BadNativeTensor)?;
                        f32::from_bits(u32::from_le_bytes(b))
                    }
                    DType::BF16 => {
                        let b = tmp
                            .get(2 * i..2 * i + 2)
                            .and_then(|s| <[u8; 2]>::try_from(s).ok())
                            .ok_or(Error::BadNativeTensor)?;
                        f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)
                    }
                    DType::F16 => {
                        let b = tmp
                            .get(2 * i..2 * i + 2)
                            .and_then(|s| <[u8; 2]>::try_from(s).ok())
                            .ok_or(Error::BadNativeTensor)?;
                        exl3_format::f64_of_f16_bits(u16::from_le_bytes(b)) as f32
                    }
                    _ => return Err(Error::BadNativeTensor),
                };
                let bits = v.to_bits();
                if it.into == Into::Bf16Exact && bits & 0xffff != 0 {
                    return Err(Error::InexactNative);
                }
                match it.into {
                    Into::F32 => {
                        let slot = dst
                            .get_mut(it.at + 4 * i..it.at + 4 * i + 4)
                            .ok_or(Error::ArenaTooSmall)?;
                        slot.copy_from_slice(&bits.to_le_bytes());
                    }
                    Into::Bf16Exact => {
                        let bits16 = (bits >> 16) as u16;
                        let slot = dst
                            .get_mut(it.at + 2 * i..it.at + 2 * i + 2)
                            .ok_or(Error::ArenaTooSmall)?;
                        slot.copy_from_slice(&bits16.to_le_bytes());
                    }
                    Into::Bf16 => {
                        let slot = dst
                            .get_mut(it.at + 2 * i..it.at + 2 * i + 2)
                            .ok_or(Error::ArenaTooSmall)?;
                        slot.copy_from_slice(&bf16_round(v).to_le_bytes());
                    }
                    Into::Raw => unreachable!("raw handled above"),
                }
            }
        }
        Ok(())
    }
}

/// Host helper returning the identity place of a [`Ref`] (unused device
/// refs stay at offset zero).
#[must_use]
pub fn ref_off(r: Ref) -> usize {
    r.off
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::names::Slice;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn fp8(k: u32, n: u32) -> Fp8 {
        Fp8 {
            w: Ref::default(),
            s: Ref::default(),
            k,
            n,
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-dsv41-metal-weights-{tag}-{}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Mirrors `weights.zig:423  test "fp8 projection shapes omit indexer on
    /// non-index layers and include it when present"`.
    #[test]
    fn fp8_projection_shapes_omit_indexer_on_non_index_layers_and_include_it_when_present() {
        let mut l = Layer {
            wq_a: fp8(16, 32),
            wkv: fp8(16, 64),
            wq_b: fp8(32, 96),
            wo_b: fp8(64, 16),
            shared: [fp8(16, 128); 3],
            ix_wq_b: None,
        };
        let mut out = [NamedFp8 {
            name: "",
            w: Fp8::default(),
        }; 7];
        let non_index = l.fp8_projection_shapes(&mut out);
        assert_eq!(6, non_index.len());
        assert!(non_index.iter().all(|sh| sh.name != "ix_wq_b"));
        assert_eq!("shared w2", non_index[5].name);
        l.ix_wq_b = Some(fp8(32, 256));
        let indexed = l.fp8_projection_shapes(&mut out);
        assert_eq!(7, indexed.len());
        assert_eq!("ix_wq_b", indexed[6].name);
        assert_eq!(256, indexed[6].w.n);
        assert_eq!(0, ref_off(Ref::default()));
    }

    /// Adapts `published_admission_test.zig:330` (mapped shard capacity
    /// includes the arena, one excess shard negative): host ids replace Metal
    /// buffer ids and pointers.
    #[test]
    fn mapped_shard_capacity_includes_the_arena_with_one_excess_shard_negative() {
        let pack = Pack::new();
        let mut l = Loader::new(&pack);
        for i in 0..MAX_SHARD_BACKING as u32 {
            l.note(0x1000 + i * 16).unwrap();
        }
        l.note(0x1000).unwrap();
        assert_eq!(MAX_SHARD_BACKING as u8, l.nback());
        assert_eq!(Err(Error::TooManyBackingBuffers), l.note(0x2000));
        assert_eq!(MAX_SHARD_BACKING, l.backing().len());
    }

    /// Adapts `published_admission_test.zig:354` (synthetic F32 exactness
    /// control, published parameters do not select it) over a temp
    /// safetensors file.
    #[test]
    fn synthetic_f32_exactness_control_published_parameters_do_not_select_it() {
        let dir = temp_dir("exact");
        let path = dir.join("model.safetensors");
        let head = "{\"p\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
        let build = |value: u32| {
            let mut bytes: Vec<u8> = Vec::new();
            bytes.extend_from_slice(&(head.len() as u64).to_le_bytes());
            bytes.extend_from_slice(head.as_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
            bytes
        };
        std::fs::write(&path, build(0x3f80_0001)).unwrap();
        let p = Pack::open(&dir).unwrap();
        let mut l = Loader::new(&p);
        let info = p.need("p").unwrap();
        let placed = l.add(info, Into::Bf16Exact, 8).unwrap();
        let mut out = vec![0u8; l.size()];
        assert_eq!(Err(Error::InexactNative), l.fill(&mut out));
        std::fs::write(&path, build(0x3f80_0000)).unwrap();
        l.fill(&mut out).unwrap();
        assert_eq!(
            0x3f80u16,
            u16::from_le_bytes(out[placed.off..placed.off + 2].try_into().unwrap())
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Port-added: BF16 rounding, alignment, native/fp8/half/mxfp4 metadata
    /// queueing and refusals.
    #[test]
    fn bf16_rounding_queue_metadata_alignment_and_refusals() {
        assert_eq!(0x3f80, bf16_round(1.0));
        assert_eq!(0x0000, bf16_round(0.0));
        assert_eq!(0x7fc0, bf16_round(f32::NAN));
        assert_eq!(0x7f80, bf16_round(f32::INFINITY));
        assert_eq!(0x7fc0, bf16_round(-f32::NAN));

        let mut p = Pack::new();
        p.add_header(
            "native",
            concat!(
                "{",
                "\"blk.n.weight\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]},",
                "\"blk.f.weight\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[8,24]},",
                "\"blk.h.weight\":{\"dtype\":\"F16\",\"shape\":[2,2],\"data_offsets\":[24,32]}",
                "}",
            ),
            32,
        )
        .unwrap();
        p.add_header(
            "proj",
            concat!(
                "{",
                "\"blk.attn.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[32,32],\"data_offsets\":[0,1024]},",
                "\"blk.attn.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[1,1],\"data_offsets\":[1024,1025]}",
                "}",
            ),
            1025,
        )
        .unwrap();
        p.add_header(
            "half",
            "{\"blk.half.weight\":{\"dtype\":\"BF16\",\"shape\":[4,8],\"data_offsets\":[0,64]}}",
            64,
        )
        .unwrap();
        p.add_header(
            "dense",
            concat!(
                "{",
                "\"blk.d.weight\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]},",
                "\"blk.d.suh\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[8,12]},",
                "\"blk.d.svh\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[12,16]}",
                "}",
            ),
            16,
        )
        .unwrap();
        p.add_header(
            "expert",
            concat!(
                "{",
                "\"blk.ffn.experts.0.w1.weight\":{\"dtype\":\"I8\",\"shape\":[2304,2560],\"data_offsets\":[0,5898240]},",
                "\"blk.ffn.experts.0.w1.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[2304,160],\"data_offsets\":[5898240,6266880]}",
                "}",
            ),
            6_266_880,
        )
        .unwrap();
        let mut l = Loader::new(&p);
        let spec = NativeSpec {
            suffix: "n.weight",
            store: Store::Param,
            shape: [2, 2],
            rank: 2,
            slice: Slice::Whole,
        };
        let a = l.native("blk", spec).unwrap();
        assert_eq!(0, a.off);
        assert_eq!(Into::Raw, l.items()[0].into);
        assert_eq!(8, l.size());
        let f = l
            .native(
                "blk",
                NativeSpec {
                    suffix: "f.weight",
                    store: Store::Param,
                    ..spec
                },
            )
            .unwrap();
        assert_eq!(256, f.off);
        assert_eq!(Into::Bf16Exact, l.items()[1].into);
        assert_eq!(264, l.size());
        assert_eq!(
            Err(Error::UnsupportedNative),
            l.native(
                "blk",
                NativeSpec {
                    suffix: "h.weight",
                    store: Store::Param,
                    ..spec
                }
            )
        );
        assert_eq!(
            Err(Error::BadNativeTensor),
            l.native(
                "blk",
                NativeSpec {
                    suffix: "n.weight",
                    store: Store::Param,
                    shape: [3, 2],
                    rank: 2,
                    slice: Slice::Whole,
                }
            )
        );
        assert_eq!(
            Err(Error::Pack(PackError::MissingTensor)),
            l.native(
                "blk",
                NativeSpec {
                    suffix: "absent.weight",
                    ..spec
                }
            )
        );

        let mut l = Loader::new(&p);
        let placed = l.fp8("blk", "attn", 32, 32).unwrap();
        assert_eq!(
            (0, 1024, 32, 32),
            (placed.w.off, placed.s.off, placed.k, placed.n)
        );
        assert_eq!(
            Err(Error::BadProjectionShape),
            l.fp8("blk", "attn", 64, 32).map(|_| ())
        );
        let half = l.half("blk", "half", 8, 4).unwrap();
        assert_eq!(1280, half.off);
        assert_eq!(1344, l.size());
        assert_eq!(
            Err(Error::BadProjectionShape),
            l.half("blk", "half", 9, 4).map(|_| ())
        );

        let mut m = Loader::new(&p);
        let c = Config::default();
        let w1 = m.mxfp4("blk", 0, ExpertProj::W1, &c).unwrap();
        assert_eq!(0, w1[0].off);
        assert_eq!(5_898_240usize.div_ceil(256) * 256, w1[1].off);
        assert_eq!(
            Err(Error::BadProjectionShape),
            m.mxfp4("blk", 0, ExpertProj::W1, &Config::tiny())
                .map(|_| ())
        );
        assert_eq!(
            Err(Error::UnsupportedProjection),
            m.fp8("blk", "d", 2, 2).map(|_| ())
        );

        // add: 3 raw bytes then another 3 raw bytes land 256 apart.
        let mut q = Pack::new();
        q.add_header(
            "s",
            "{\"x\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]}}",
            3,
        )
        .unwrap();
        let mut s = Loader::new(&q);
        let x = q.need("x").unwrap();
        assert_eq!(Place { off: 0 }, s.add(x, Into::Raw, 1).unwrap());
        assert_eq!(Place { off: 256 }, s.add(x, Into::Raw, 1).unwrap());
        assert_eq!(259, s.size());
        assert_eq!(Err(Error::ArenaTooSmall), s.fill(&mut vec![0u8; 258]));
    }
}

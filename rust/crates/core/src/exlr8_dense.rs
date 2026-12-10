//! EXLR8 dense and vocabulary matrices: the int64\[8\] records, formats 1-7 as
//! HF weights (out, in), block checksums.
//!
//! Port of `zig/src/core/exlr8_dense.zig` (384 lines). Upstream's `st.File`
//! entry points take the parsed [`View`] and its memory, since the port's
//! safetensors indexes a header rather than a mapped file handle.

use tensorfold_safetensors::DType;

use crate::exlr8_codebooks::{Codebook, Trellis};
use crate::exlr8_codec;
use crate::exlr8_dense_decode as decode_mod;
use crate::exlr8_descriptions as descriptions;
use crate::exlr8_job;
use crate::exlr8_metadata::{Error as MetaError, View};
use crate::xxhash64;

/// The dense formats as the record numbers them (exlr8_dense.zig:8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Format {
    Trellis = 1,
    Int4 = 2,
    Mxfp8 = 3,
    Fp8Block = 4,
    Fp8Row = 5,
    Bf16 = 6,
    Fp32 = 7,
    Fp8B32 = 8,
    RowTrellis = 9,
    Int8 = 10,
}

impl Format {
    /// Every format, in the record's numbering.
    pub const ALL: [Format; 10] = [
        Format::Trellis,
        Format::Int4,
        Format::Mxfp8,
        Format::Fp8Block,
        Format::Fp8Row,
        Format::Bf16,
        Format::Fp32,
        Format::Fp8B32,
        Format::RowTrellis,
        Format::Int8,
    ];

    /// The format a record number names, if any.
    pub fn from_int(n: u8) -> Option<Format> {
        Format::ALL.into_iter().find(|f| *f as u8 == n)
    }
}

/// Which channels a tensor-parallel shard splits
/// (exlr8_dense.zig:10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Side {
    Replicated = 0,
    Output = 1,
    Input = 2,
}

impl Side {
    pub fn from_int(n: u8) -> Option<Side> {
        match n {
            0 => Some(Side::Replicated),
            1 => Some(Side::Output),
            2 => Some(Side::Input),
            _ => None,
        }
    }
}

/// The dense module's refusals (its own set over the metadata's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadExlr8Record,
    BadExlr8Group,
    BadExlr8Shape,
    BadExlr8Rows,
    BadExlr8Int8Code,
    BadExlr8Int8Scale,
    BadExlr8Split,
    DenseExlr8MixedCodebook,
    Exlr8NeedsValueDecoder,
    Exlr8SplitNeedsRowMajorData,
    Exlr8ChecksumMismatch,
    BadExlr8Slice,
    BadExlr8ExpertUnit,
    BadExlr8NativeUnit,
    TrellisHasItsOwnKernels,
    TrellisNeedsCodebook,
    MissingExlr8Tensor,
    NoExlr8Checksums,
    Metadata,
    Codebooks,
    Widths,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadExlr8Record => "BadExlr8Record",
            Error::BadExlr8Group => "BadExlr8Group",
            Error::BadExlr8Shape => "BadExlr8Shape",
            Error::BadExlr8Rows => "BadExlr8Rows",
            Error::BadExlr8Int8Code => "BadExlr8Int8Code",
            Error::BadExlr8Int8Scale => "BadExlr8Int8Scale",
            Error::BadExlr8Split => "BadExlr8Split",
            Error::DenseExlr8MixedCodebook => "DenseExlr8MixedCodebook",
            Error::Exlr8NeedsValueDecoder => "Exlr8NeedsValueDecoder",
            Error::Exlr8SplitNeedsRowMajorData => "Exlr8SplitNeedsRowMajorData",
            Error::Exlr8ChecksumMismatch => "Exlr8ChecksumMismatch",
            Error::BadExlr8Slice => "BadExlr8Slice",
            Error::BadExlr8ExpertUnit => "BadExlr8ExpertUnit",
            Error::BadExlr8NativeUnit => "BadExlr8NativeUnit",
            Error::TrellisHasItsOwnKernels => "TrellisHasItsOwnKernels",
            Error::TrellisNeedsCodebook => "TrellisNeedsCodebook",
            Error::MissingExlr8Tensor => "MissingExlr8Tensor",
            Error::NoExlr8Checksums => "NoExlr8Checksums",
            Error::Metadata => "Metadata",
            Error::Codebooks => "Codebooks",
            Error::Widths => "Widths",
        })
    }
}

impl std::error::Error for Error {}

impl From<MetaError> for Error {
    fn from(_: MetaError) -> Self {
        Error::Metadata
    }
}

impl From<crate::exlr8_codebooks::Error> for Error {
    fn from(_: crate::exlr8_codebooks::Error) -> Self {
        Error::Codebooks
    }
}

impl From<crate::exlr8_descriptions::Error> for Error {
    fn from(_: crate::exlr8_descriptions::Error) -> Self {
        Error::Metadata
    }
}

impl From<crate::exlr8_codec::Error> for Error {
    fn from(_: crate::exlr8_codec::Error) -> Self {
        Error::Codebooks
    }
}

/// A matrix record, the int64 words the format, shape and sharding read
/// (exlr8_dense.zig:13).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    pub format: Format,
    pub out: usize,
    pub r#in: usize,
    pub k: u8,
    pub side: Side,
    pub channels: usize,
    pub rotation: u8,
    pub solve: u8,
    pub halves: u8,
    pub group: u8,
}

impl Record {
    /// The field defaults (`halves` 0, `group` 32).
    pub const DEFAULT: Record = Record {
        format: Format::Trellis,
        out: 0,
        r#in: 0,
        k: 0,
        side: Side::Replicated,
        channels: 0,
        rotation: 0,
        solve: 0,
        halves: 0,
        group: 32,
    };

    /// The trellis width in halves: the explicit one, else twice the k.
    pub fn half_width(&self) -> u8 {
        if self.halves != 0 {
            self.halves
        } else {
            2 * self.k
        }
    }

    /// The record parsed from its eight words (exlr8_dense.zig:28).
    ///
    /// # Errors
    /// [`Error::BadExlr8Record`] for a wrong shape, an unknown format or side,
    /// or a field past its range.
    pub fn parse(t: &tensorfold_safetensors::Tensor<'_>) -> Result<Record, Error> {
        if !t.is(DType::I64, &[8]) {
            return Err(Error::BadExlr8Record);
        }
        let f = descriptions::fields(t)?;
        if !(-12..=6).contains(&f[3]) {
            return Err(Error::BadExlr8Record);
        }
        let u8_of = |v: i64| u8::try_from(v).ok();
        let us_of = |v: i64| usize::try_from(v).ok();
        let r = Record {
            format: u8_of(f[0])
                .and_then(Format::from_int)
                .ok_or(Error::BadExlr8Record)?,
            out: us_of(f[1]).ok_or(Error::BadExlr8Record)?,
            r#in: us_of(f[2]).ok_or(Error::BadExlr8Record)?,
            k: if f[3] < 0 {
                0
            } else {
                u8_of(f[3]).ok_or(Error::BadExlr8Record)?
            },
            halves: if f[3] < 0 {
                u8_of(-f[3]).ok_or(Error::BadExlr8Record)?
            } else {
                0
            },
            side: u8_of(f[4])
                .and_then(Side::from_int)
                .ok_or(Error::BadExlr8Record)?,
            channels: us_of(f[5]).ok_or(Error::BadExlr8Record)?,
            rotation: u8_of(f[6]).ok_or(Error::BadExlr8Record)?,
            solve: u8_of(f[7]).ok_or(Error::BadExlr8Record)?,
            ..Record::DEFAULT
        };
        if r.k > 6 || r.halves > 12 {
            return Err(Error::BadExlr8Record);
        }
        let trellis = matches!(r.format, Format::Trellis | Format::RowTrellis);
        if r.out == 0
            || r.r#in == 0
            || trellis != (r.half_width() != 0)
            || r.half_width() > 12
            || r.format == Format::Int8
        {
            return Err(Error::BadExlr8Record);
        }
        Ok(r)
    }

    /// The dense kernels' format number (exlr8_dense.zig:50).
    ///
    /// # Errors
    /// [`Error::TrellisHasItsOwnKernels`] for a trellis record.
    pub fn kernel_format(&self) -> Result<u32, Error> {
        Ok(match self.format {
            Format::Trellis => return Err(Error::TrellisHasItsOwnKernels),
            Format::Int8 => {
                4096 | u32::from(self.group) | if self.side == Side::Input { 256 } else { 0 }
            }
            Format::Fp8B32 => {
                if self.side == Side::Input {
                    264
                } else {
                    8
                }
            }
            Format::Int4 => {
                if self.side == Side::Input {
                    exlr8_job::DENSE_INT4_IN
                } else {
                    u32::from(self.format as u8)
                }
            }
            other => u32::from(other as u8),
        })
    }

    /// 128-channel blocks on the sharded side: one checksum each
    /// (exlr8_dense.zig:57).
    pub fn blocks(&self) -> usize {
        (if self.side == Side::Input {
            self.r#in
        } else {
            self.out
        })
        .div_ceil(128)
    }
}

/// The data tensors of each format, in checksum order
/// (exlr8_dense.zig:78).
pub fn parts(f: Format) -> &'static [&'static str] {
    match f {
        Format::Trellis => &["trellis", "suh", "svh"],
        Format::RowTrellis => &["rows", "suh", "svh"],
        Format::Int8 => &["q8", "s8"],
        Format::Fp8B32 => &["fp8", "e8m0"],
        Format::Int4 => &["q4", "s4"],
        Format::Mxfp8 => &["fp8", "e8m0"],
        Format::Fp8Block | Format::Fp8Row => &["fp8", "scale"],
        Format::Bf16 => &["bf16"],
        Format::Fp32 => &["fp32"],
    }
}

/// The fp32 decode (upstream `decode`).
pub use crate::exlr8_dense_decode::decode;
/// The split-file view (upstream `files`).
pub use crate::exlr8_dense_files as files;

/// One dense matrix: its record, data tensors and checksum
/// (exlr8_dense.zig:85).
#[derive(Clone)]
pub struct Matrix<'a> {
    pub record: Record,
    pub data: [Option<tensorfold_safetensors::Tensor<'a>>; 3],
    pub checksum: Option<tensorfold_safetensors::Tensor<'a>>,
    pub book: Codebook,
    pub base_verified: bool,
    pub source_file: bool,
}

impl<'a> Matrix<'a> {
    /// The tensor of `data[i]` the format filled.
    pub(crate) fn part(&self, i: usize) -> tensorfold_safetensors::Tensor<'a> {
        let t = self.data[i].as_ref().expect("the format fills this part");
        tensorfold_safetensors::Tensor {
            dtype: t.dtype,
            shape: t.shape,
            data: t.data,
        }
    }

    /// The matrix named `name` in a whole file (exlr8_dense.zig:93).
    ///
    /// # Errors
    /// The metadata's, a missing tensor's or a shape's.
    pub fn get(view: &'a View<'a>, name: &str) -> Result<Matrix<'a>, Error> {
        if view.meta.contains_key("rows") {
            return Ok(files::Split::from_view(view, name)?.matrix);
        }
        Matrix::from_view(view, name)
    }

    /// The matrix from the record named `name` (exlr8_dense.zig:105).
    ///
    /// # Errors
    /// A missing record, the description's refusal or a shape's.
    pub fn from_view(view: &'a View<'a>, name: &str) -> Result<Matrix<'a>, Error> {
        let rec = descriptions::parse(
            view,
            name,
            &view
                .get(&format!("{name}.record"))
                .ok_or(Error::MissingExlr8Tensor)?,
        )?;
        Matrix::from_record(view, name, rec)
    }

    /// The matrix from an already parsed record, every tensor read and
    /// checked (exlr8_dense.zig:110).
    ///
    /// # Errors
    /// A missing tensor, a mixed codebook or a shape's.
    pub fn from_record(view: &'a View<'a>, name: &str, rec: Record) -> Result<Matrix<'a>, Error> {
        let mut m = Matrix {
            record: rec,
            source_file: true,
            data: [None, None, None],
            checksum: view.get(&format!("{name}.checksum")),
            book: Codebook::Mcg,
            base_verified: false,
        };
        for (i, part) in parts(rec.format).iter().enumerate() {
            let full = format!("{name}.{part}");
            if i == 0 && matches!(rec.format, Format::Trellis | Format::RowTrellis) {
                let selected = view
                    .resolve(&full, rec.half_width(), 1)
                    .map_err(|_| Error::MissingExlr8Tensor)?;
                if selected.ids.is_some() {
                    return Err(Error::DenseExlr8MixedCodebook);
                }
                m.data[i] = Some(selected.tensor);
                m.book = selected.single.book;
            } else {
                m.data[i] = Some(view.get(&full).ok_or(Error::MissingExlr8Tensor)?);
            }
        }
        m.check()?;
        Ok(m)
    }

    /// Every data tensor's shape against the record, and its checksum's
    /// (exlr8_dense.zig:124).
    ///
    /// # Errors
    /// [`Error::BadExlr8Group`], [`Error::BadExlr8Shape`],
    /// [`Error::BadExlr8Int8Code`] or [`Error::BadExlr8Int8Scale`].
    pub fn check(&self) -> Result<(), Error> {
        let r = self.record;
        if r.format == Format::Int8 && (r.group < 16 || r.group > 128 || !r.group.is_power_of_two())
        {
            return Err(Error::BadExlr8Group);
        }
        if matches!(r.format, Format::Trellis | Format::RowTrellis) {
            let _ = Trellis::init(r.half_width(), self.book)?;
        }
        let d0 = self.part(0);
        let d1 = self.data[1].clone();
        let d2 = self.data[2].clone();
        let is = |t: &Option<tensorfold_safetensors::Tensor<'_>>, dtype, shape: &[usize]| {
            t.as_ref().is_some_and(|t| t.is(dtype, shape))
        };
        let group = r.group as usize;
        let ok = match r.format {
            Format::Trellis => {
                let n = if r.side == Side::Input { r.r#in } else { r.out };
                let k = if r.side == Side::Input { r.out } else { r.r#in };
                d0.is(
                    DType::U8,
                    &[
                        n / 128,
                        8usize
                            .checked_mul(usize::from(r.half_width()))
                            .and_then(|w| w.checked_mul(k))
                            .ok_or(Error::BadExlr8Shape)?,
                    ],
                ) && is(&d1, DType::F16, &[r.r#in])
                    && is(&d2, DType::F16, &[r.out])
            }
            Format::RowTrellis => {
                r.r#in % 256 == 0
                    && d0.is(
                        DType::U8,
                        &[r.out, r.r#in / 256 * 16 * usize::from(r.half_width())],
                    )
                    && is(&d1, DType::F16, &[r.r#in])
                    && is(&d2, DType::F16, &[r.out])
            }
            Format::Int8 => {
                if r.side == Side::Input {
                    d0.is(DType::I8, &[r.r#in / 128, r.out, 128])
                        && is(&d1, DType::F16, &[r.r#in / 128, r.out, 128 / group])
                } else {
                    d0.is(DType::I8, &[r.out, r.r#in])
                        && is(&d1, DType::F16, &[r.out, r.r#in / group])
                }
            }
            Format::Fp8B32 => {
                if r.side == Side::Input {
                    d0.is(DType::U8, &[r.r#in / 128, r.out, 128])
                        && is(&d1, DType::U8, &[r.r#in / 128, r.out.div_ceil(32), 4])
                } else {
                    d0.is(DType::U8, &[r.out, r.r#in])
                        && is(&d1, DType::U8, &[r.out.div_ceil(32), r.r#in.div_ceil(32)])
                }
            }
            Format::Int4 => {
                if r.side == Side::Input {
                    d0.is(DType::U8, &[r.r#in / 128, r.out, 64])
                        && is(&d1, DType::F16, &[r.r#in / 128, r.out, 4])
                } else {
                    d0.is(DType::U8, &[r.out, r.r#in / 2])
                        && is(&d1, DType::F16, &[r.out, r.r#in / 32])
                }
            }
            Format::Mxfp8 => {
                d0.is(DType::U8, &[r.out, r.r#in]) && is(&d1, DType::U8, &[r.out, r.r#in / 32])
            }
            Format::Fp8Block => {
                d0.is(DType::U8, &[r.out, r.r#in])
                    && is(
                        &d1,
                        DType::F32,
                        &[r.out.div_ceil(128), r.r#in.div_ceil(128)],
                    )
            }
            Format::Fp8Row => d0.is(DType::U8, &[r.out, r.r#in]) && is(&d1, DType::F32, &[r.out]),
            Format::Bf16 => d0.is(DType::BF16, &[r.out, r.r#in]),
            Format::Fp32 => d0.is(DType::F32, &[r.out, r.r#in]),
        };
        let group_ok = match r.format {
            Format::Trellis | Format::RowTrellis => 128,
            Format::Int8 => {
                if r.side == Side::Input {
                    128
                } else {
                    group
                }
            }
            Format::Fp8B32 => {
                if r.side == Side::Input {
                    128
                } else {
                    1
                }
            }
            Format::Int4 | Format::Mxfp8 => {
                if r.side == Side::Input {
                    128
                } else {
                    32
                }
            }
            _ => 1,
        };
        if !ok || r.r#in % group_ok != 0 || (r.format == Format::Trellis && r.out % 128 != 0) {
            return Err(Error::BadExlr8Shape);
        }
        if r.format == Format::Int8 {
            if d0.data.contains(&128) {
                return Err(Error::BadExlr8Int8Code);
            }
            let scale_t = d1.as_ref().expect("int8 scale");
            for i in 0..scale_t.data.len() / 2 {
                let scale = f16_at(scale_t, i);
                if !scale.is_finite() || scale < 0.0 {
                    return Err(Error::BadExlr8Int8Scale);
                }
            }
        }
        if let Some(c) = &self.checksum
            && !c.is(DType::U64, &[r.blocks()])
        {
            return Err(Error::BadExlr8Shape);
        }
        Ok(())
    }

    /// Rows `[row0, row0 + n)` of the HF weight `(out, in)` in fp32, every
    /// format but trellis (exlr8_dense.zig:189).
    ///
    /// # Errors
    /// [`Error::TrellisNeedsCodebook`], [`Error::BadExlr8Rows`] for a range
    /// past the matrix or a wrong output length.
    pub fn rows(&self, row0: usize, n: usize, out: &mut [f32]) -> Result<(), Error> {
        let r = self.record;
        if r.format == Format::Trellis {
            return Err(Error::TrellisNeedsCodebook);
        }
        if r.format == Format::RowTrellis {
            return decode_mod::row_trellis(self, row0, n, out);
        }
        if row0 > r.out
            || n > r.out - row0
            || out.len() != n.checked_mul(r.r#in).ok_or(Error::BadExlr8Rows)?
        {
            return Err(Error::BadExlr8Rows);
        }
        let d0 = self.part(0);
        for ro in 0..n {
            for i in 0..r.r#in {
                let o = row0 + ro;
                out[ro * r.r#in + i] = match r.format {
                    Format::Int8 => {
                        let at = if r.side == Side::Input {
                            ((i / 128) * r.out + o) * 128 + i % 128
                        } else {
                            o * r.r#in + i
                        };
                        let scale = f16_at(&self.part(1), at / usize::from(r.group));
                        f32::from(d0.data[at] as i8) * scale
                    }
                    Format::Fp8B32 => {
                        let at = if r.side == Side::Input {
                            ((i / 128) * r.out + o) * 128 + i % 128
                        } else {
                            o * r.r#in + i
                        };
                        let sc = if r.side == Side::Input {
                            ((i / 128) * r.out.div_ceil(32) + o / 32) * 4 + (i % 128) / 32
                        } else {
                            (o / 32) * r.r#in.div_ceil(32) + i / 32
                        };
                        exlr8_codec::scale_quantized(
                            exlr8_codec::e4m3_value(d0.data[at]),
                            self.part(1).data[sc],
                        )
                    }
                    Format::Int4 => {
                        let (q, s) = if r.side == Side::Input {
                            (
                                d0.data[((i / 128) * r.out + o) * 64 + (i % 128) / 2],
                                f16_at(&self.part(1), ((i / 128) * r.out + o) * 4 + (i % 128) / 32),
                            )
                        } else {
                            (
                                d0.data[o * (r.r#in / 2) + i / 2],
                                f16_at(&self.part(1), o * (r.r#in / 32) + i / 32),
                            )
                        };
                        let nibble: i32 = if i % 2 == 0 {
                            i32::from(q & 15)
                        } else {
                            i32::from(q >> 4)
                        };
                        (nibble - 8) as f32 * s
                    }
                    Format::Mxfp8 => exlr8_codec::scale_quantized(
                        exlr8_codec::e4m3_value(d0.data[o * r.r#in + i]),
                        self.part(1).data[o * (r.r#in / 32) + i / 32],
                    ),
                    Format::Fp8Block => {
                        exlr8_codec::e4m3_value(d0.data[o * r.r#in + i])
                            * f32_at(&self.part(1), (o / 128) * r.r#in.div_ceil(128) + i / 128)
                    }
                    Format::Fp8Row => {
                        exlr8_codec::e4m3_value(d0.data[o * r.r#in + i]) * f32_at(&self.part(1), o)
                    }
                    Format::Bf16 => f32::from_bits(
                        u32::from(u16::from_le_bytes(
                            d0.data[2 * (o * r.r#in + i)..][..2]
                                .try_into()
                                .expect("2 bytes"),
                        )) << 16,
                    ),
                    Format::Fp32 => f32_at(&d0, o * r.r#in + i),
                    Format::Trellis | Format::RowTrellis => unreachable!("returned above"),
                };
            }
        }
        Ok(())
    }

    /// The trellis tiles as E4M3 codes `T` `(in, out)`; entries are output
    /// columns, or input rows on a sharded side (exlr8_dense.zig:240).
    ///
    /// # Errors
    /// [`Error::Exlr8NeedsValueDecoder`] unless a plain mcg book at its own width,
    /// or [`Error::BadExlr8Rows`] for a wrong shape.
    pub fn trellis_codes(&self, book: &exlr8_codec::Codebook, out: &mut [u8]) -> Result<(), Error> {
        let r = self.record;
        if self.book != Codebook::Mcg || r.half_width() != 2 * r.k {
            return Err(Error::Exlr8NeedsValueDecoder);
        }
        if r.format != Format::Trellis || out.len() != r.r#in * r.out {
            return Err(Error::BadExlr8Rows);
        }
        let d0 = self.part(0);
        let entry = d0.shape[1];
        if r.side == Side::Input {
            for g in 0..(r.r#in / 128) {
                exlr8_codec::decode_run(
                    book,
                    r.k,
                    exlr8_codec::Order::InMajor,
                    &d0.data[g * entry..][..entry],
                    128,
                    r.out,
                    &mut out[g * 128 * r.out..][..128 * r.out],
                )?;
            }
            return Ok(());
        }
        let mut cols = [0u8; 128 * 128];
        for g in 0..(r.out / 128) {
            for b in 0..(r.r#in / 128) {
                let tiles = 64 * exlr8_codec::tile_bytes(u32::from(r.k));
                exlr8_codec::decode_run(
                    book,
                    r.k,
                    exlr8_codec::Order::OutMajor,
                    &d0.data[g * entry + b * tiles..][..tiles],
                    128,
                    128,
                    &mut cols,
                )?;
                for row in 0..128 {
                    out[(b * 128 + row) * r.out + g * 128..][..128]
                        .copy_from_slice(&cols[row * 128..][..128]);
                }
            }
        }
        Ok(())
    }

    /// The input scales.
    pub fn suh(&self, out: &mut [f32]) {
        let t = self.part(1);
        for (i, v) in out.iter_mut().enumerate() {
            *v = f16_at(&t, i);
        }
    }

    /// The output scales.
    pub fn svh(&self, out: &mut [f32]) {
        let t = self.part(2);
        for (i, v) in out.iter_mut().enumerate() {
            *v = f16_at(&t, i);
        }
    }

    /// Every stored block checksum against xxhash64 of the bytes the format
    /// names; false on the first mismatch (exlr8_dense.zig:263).
    ///
    /// # Errors
    /// [`Error::NoExlr8Checksums`] when the matrix has none.
    pub fn verify(&self) -> Result<bool, Error> {
        if self.base_verified {
            return Ok(true);
        }
        let Some(c) = &self.checksum else {
            return Err(Error::NoExlr8Checksums);
        };
        let r = self.record;
        for b in 0..r.blocks() {
            let mut x = xxhash64::Hasher::init(0);
            let d0 = self.part(0);
            match r.format {
                Format::Trellis => {
                    let (own, other) = if r.side == Side::Input {
                        (1, 2)
                    } else {
                        (2, 1)
                    };
                    x.update(row_bytes(&d0, b, 1));
                    x.update(row_bytes(&self.part(own), 128 * b, 128));
                    x.update(self.part(other).data);
                }
                Format::Fp8Block => {
                    x.update(row_bytes(&d0, 128 * b, 128));
                    x.update(row_bytes(&self.part(1), b, 1));
                }
                Format::RowTrellis => {
                    x.update(row_bytes(&d0, 128 * b, 128));
                    x.update(row_bytes(&self.part(2), 128 * b, 128));
                    x.update(self.part(1).data);
                }
                Format::Fp8B32 if r.side == Side::Input => {
                    x.update(row_bytes(&d0, b, 1));
                    x.update(row_bytes(&self.part(1), b, 1));
                }
                Format::Fp8B32 => {
                    x.update(row_bytes(&d0, 128 * b, 128));
                    x.update(row_bytes(&self.part(1), 4 * b, 4));
                }
                Format::Int4 | Format::Int8 if r.side == Side::Input => {
                    x.update(row_bytes(&d0, b, 1));
                    x.update(row_bytes(&self.part(1), b, 1));
                }
                Format::Int4 | Format::Int8 => {
                    for i in 0..parts(r.format).len() {
                        x.update(row_bytes(&self.part(i), 128 * b, 128));
                    }
                }
                _ => {
                    for i in 0..parts(r.format).len() {
                        x.update(row_bytes(&self.part(i), 128 * b, 128));
                    }
                }
            }
            if x.final_() != u64::from_le_bytes(c.data[8 * b..][..8].try_into().expect("8 bytes")) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Rows `[row, row + n)` of a tensor along its first dimension, clipped
/// (exlr8_dense.zig:277).
fn row_bytes<'a>(t: &tensorfold_safetensors::Tensor<'a>, row: usize, n: usize) -> &'a [u8] {
    let stride = t.data.len() / t.shape[0];
    let end = (row + n).min(t.shape[0]);
    &t.data[row * stride..end * stride]
}

/// Tensors stored as shipped (norms, biases, router corrections): every name
/// no matrix owns, in header order (exlr8_dense.zig:284).
///
/// # Errors
/// The metadata's or a matrix's refusal.
pub fn plain_names<'a>(view: &'a View<'a>) -> Result<Vec<&'a str>, Error> {
    let mut excluded: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let names: Vec<&str> = view.names.keys().map(String::as_str).collect();
    for key in &names {
        if let Some(base) = key.strip_suffix(".record") {
            let matrix = if view.meta.contains_key("rows") {
                files::Split::from_view(view, base)?.matrix
            } else {
                Matrix::from_view(view, base)?
            };
            excluded.insert(key);
            let checksum = format!("{base}.checksum");
            if let Some(name) = names.iter().find(|n| **n == checksum.as_str()) {
                excluded.insert(name);
            }
            for i in 0..parts(matrix.record.format).len() {
                let part = matrix.part(i);
                for name in &names {
                    if let Some(t) = view.get(name)
                        && std::ptr::eq(t.data.as_ptr(), part.data.as_ptr())
                        && t.data.len() == part.data.len()
                    {
                        excluded.insert(name);
                    }
                }
            }
        }
    }
    Ok(names
        .into_iter()
        .filter(|k| !k.starts_with("__pad.") && !excluded.contains(k))
        .collect())
}

/// Every matrix name in a dense or vocabulary file (tensors named
/// `M.record`), in header order (exlr8_dense.zig:311).
pub fn names<'a>(view: &'a View<'a>) -> Vec<&'a str> {
    view.names
        .keys()
        .filter_map(|k| k.strip_suffix(".record"))
        .collect()
}

fn f16_at(t: &tensorfold_safetensors::Tensor<'_>, i: usize) -> f32 {
    crate::exl3_format::f64_of_f16_bits(u16::from_le_bytes(
        t.data[2 * i..][..2].try_into().expect("2 bytes"),
    )) as f32
}

fn f32_at(t: &tensorfold_safetensors::Tensor<'_>, i: usize) -> f32 {
    f32::from_le_bytes(t.data[4 * i..][..4].try_into().expect("4 bytes"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exlr8_fixture::{Item, record, view};
    use serde_json::json;

    /// The record parses every field and refuses an unknown format, side or a
    /// trellis without a width (exlr8_dense.zig:319).
    #[test]
    fn the_record_parses_and_refuses() {
        let bytes = record([1, 16384, 2048, 4, 1, 256, 2, 1]);
        let t = tensorfold_safetensors::Tensor {
            dtype: DType::I64,
            shape: &[8],
            data: &bytes,
        };
        let r = Record::parse(&t).unwrap();
        assert_eq!(r.format, Format::Trellis);
        assert_eq!(r.blocks(), 128);
        assert_eq!(r.rotation, 2);
        let mut b = record([1, 16384, 2048, 4, 1, 256, 2, 1]);
        b[32..40].copy_from_slice(&2i64.to_le_bytes());
        let t = tensorfold_safetensors::Tensor { data: &b, ..t };
        assert_eq!(Record::parse(&t).unwrap().blocks(), 16);
        let mut bad = record([99, 16384, 2048, 4, 1, 256, 2, 1]);
        assert_eq!(
            Record::parse(&tensorfold_safetensors::Tensor { data: &bad, ..t }).err(),
            Some(Error::BadExlr8Record)
        );
        bad[..8].copy_from_slice(&6i64.to_le_bytes());
        assert_eq!(
            Record::parse(&tensorfold_safetensors::Tensor { data: &bad, ..t }).err(),
            Some(Error::BadExlr8Record)
        );
        // seven words are not a record
        assert_eq!(
            Record::parse(&tensorfold_safetensors::Tensor { shape: &[7], ..t }).err(),
            Some(Error::BadExlr8Record)
        );
    }

    /// An fp32 matrix reads as stored and checks its blocks
    /// (exlr8_dense.zig:337).
    #[test]
    fn an_fp32_matrix_reads_and_verifies() {
        let vals: Vec<f32> = (0..64).map(|i| i as f32 * 0.25 - 3.0).collect();
        let data: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rec = record([7, 2, 32, 0, 0, 0, 0, 0]);
        let sum = xxhash64::hash(0, &data).to_le_bytes().to_vec();
        let matrix = Matrix {
            record: Record::parse(&tensorfold_safetensors::Tensor {
                dtype: DType::I64,
                shape: &[8],
                data: &rec,
            })
            .unwrap(),
            data: [
                Some(tensorfold_safetensors::Tensor {
                    dtype: DType::F32,
                    shape: &[2, 32],
                    data: &data,
                }),
                None,
                None,
            ],
            checksum: Some(tensorfold_safetensors::Tensor {
                dtype: DType::U64,
                shape: &[1],
                data: &sum,
            }),
            book: Codebook::Mcg,
            base_verified: false,
            source_file: true,
        };
        matrix.check().unwrap();
        let mut out = [0f32; 64];
        matrix.rows(0, 2, &mut out).unwrap();
        assert_eq!(out, vals.as_slice());
        assert!(matrix.verify().unwrap());
        let mut broken_sum = sum.clone();
        broken_sum[0] ^= 1;
        let broken = Matrix {
            checksum: Some(tensorfold_safetensors::Tensor {
                dtype: DType::U64,
                shape: &[1],
                data: &broken_sum,
            }),
            ..matrix
        };
        assert!(!broken.verify().unwrap());
    }

    /// A trellis record whose row width wraps past 2^64 is refused, not
    /// compared at the wrapped width (exlr8_dense.zig:377). Upstream runs it
    /// in a child because a safe build would panic; the port's checked
    /// arithmetic returns the refusal.
    #[test]
    fn a_wrapping_trellis_width_is_refused() {
        let rec = record([1, 1 << 60, 128, 1, 2, 0, 0, 0]);
        let scales = [0u8; 256];
        let matrix = Matrix {
            record: Record::parse(&tensorfold_safetensors::Tensor {
                dtype: DType::I64,
                shape: &[8],
                data: &rec,
            })
            .unwrap(),
            data: [
                Some(tensorfold_safetensors::Tensor {
                    dtype: DType::U8,
                    shape: &[1, 0],
                    data: &[],
                }),
                Some(tensorfold_safetensors::Tensor {
                    dtype: DType::F16,
                    shape: &[128],
                    data: &scales,
                }),
                Some(tensorfold_safetensors::Tensor {
                    dtype: DType::F16,
                    shape: &[128],
                    data: &scales,
                }),
            ],
            checksum: None,
            book: Codebook::Mcg,
            base_verified: false,
            source_file: true,
        };
        assert_eq!(matrix.check().err(), Some(Error::BadExlr8Shape));
        // the fixture view reads a record and its plain names
        let rec_bytes = record([7, 2, 32, 0, 0, 0, 0, 0]);
        let payload = [0u8; 8];
        let metadata = json!({"format": "exlr8-v2", "model": "GlmMoeDsaForCausalLM"});
        let v = view(
            &metadata,
            &[
                Item {
                    name: "m.record",
                    dtype: "I64",
                    shape: &[8],
                    bytes: &rec_bytes,
                },
                Item {
                    name: "m.fp32",
                    dtype: "F32",
                    shape: &[2],
                    bytes: &payload,
                },
            ],
        )
        .unwrap();
        assert_eq!(names(&v), ["m"]);
    }
}

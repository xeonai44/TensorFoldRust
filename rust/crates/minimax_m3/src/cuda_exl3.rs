//! A TP rank's host metadata for a published EXL3 MiniMax-M3.1-Flash
//! (exllamav3 1.x, mul1): config admission and projection/row/tile slicing.
//!
//! Port of the host slice of `zig/src/families/minimax_m3/cuda_exl3.zig`
//! (233 lines): `mul1_magic` (`:11`), `admit` (`:14`), `Cut` (`:27`), `Group`
//! (`:30`), `group` (`:44`), `cut` (`:62`) and `f16Rows` (`:182`). The CUDA
//! `linear`/`experts` uploads and `Loader`/`cuda.exl3` device paths need a
//! driver and stay unported.

use crate::cuda_shard::Span;

/// The mul1 codebook marker's value.
///
/// Upstream: `cuda_exl3.zig:11  const mul1_magic`.
pub const MUL1_MAGIC: u32 = 0x83DC_D12D;

/// The EXL3 reader's refusals.
///
/// Upstream: `cuda_exl3.zig:14  admit` (`NotExl3`, `UnsupportedExl3`),
/// `:44  group` (`UnexpectedMiniMaxTensor`, `UnsupportedExl3`),
/// `:62  cut` (`BadSplit`) and `:182  f16Rows` (`InexactBf16`), plus the
/// JSON parse error `std.json` propagates.
#[derive(Debug)]
pub enum Error {
    NotExl3,
    UnsupportedExl3,
    UnexpectedMiniMaxTensor,
    BadSplit,
    InexactBf16,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NotExl3 => f.write_str("NotExl3"),
            Error::UnsupportedExl3 => f.write_str("UnsupportedExl3"),
            Error::UnexpectedMiniMaxTensor => f.write_str("UnexpectedMiniMaxTensor"),
            Error::BadSplit => f.write_str("BadSplit"),
            Error::InexactBf16 => f.write_str("InexactBf16"),
            Error::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

/// `config.json`'s `quantization_config`: EXL3 from exllamav3 1.x on mul1
/// (each tensor's width is checked as it loads).
///
/// Upstream: `cuda_exl3.zig:14  pub fn admit`.
///
/// # Errors
/// [`Error::NotExl3`] when the object/method is not EXL3,
/// [`Error::UnsupportedExl3`] for another codebook or a version not `1.*`.
pub fn admit(config_json: &str) -> Result<(), Error> {
    let doc: serde_json::Value = serde_json::from_str(config_json)?;
    let Some(root) = doc.as_object() else {
        return Err(Error::NotExl3);
    };
    let Some(q) = root.get("quantization_config") else {
        return Err(Error::NotExl3);
    };
    let Some(q) = q.as_object() else {
        return Err(Error::NotExl3);
    };
    let Some(method) = q.get("quant_method") else {
        return Err(Error::NotExl3);
    };
    if method.as_str() != Some("exl3") {
        return Err(Error::NotExl3);
    }
    let Some(book) = q.get("codebook") else {
        return Err(Error::UnsupportedExl3);
    };
    if book.as_str() != Some("mul1") {
        return Err(Error::UnsupportedExl3);
    }
    let Some(version) = q.get("version") else {
        return Err(Error::UnsupportedExl3);
    };
    match version.as_str() {
        Some(v) if v.starts_with("1.") => Ok(()),
        _ => Err(Error::UnsupportedExl3),
    }
}

/// What a rank takes of a projection: all of it, its output columns, or its
/// input rows (each a multiple of 128).
///
/// Upstream: `cuda_exl3.zig:27  pub const Cut`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    Whole,
    Cols(Span),
    Rows(Span),
}

/// A host checkpoint tensor's metadata and bytes.
///
/// Upstream: `core.checkpoint.Tensor` (`dtype`, `rank`, `shape: [5]usize`,
/// `bytes`).
#[derive(Clone, Copy, Debug)]
pub struct Tensor<'a> {
    pub dtype: Dtype,
    pub rank: usize,
    pub shape: [usize; 5],
    pub bytes: &'a [u8],
}

/// The checkpoint storage types the EXL3 host checks name.
///
/// Upstream: `core/checkpoint.zig` `DType` variants used by
/// `cuda_exl3.zig:44`/`:182`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    I16,
    I32,
    F16,
}

impl<'a> Tensor<'a> {
    /// Upstream: `core.checkpoint.Tensor.dim`.
    #[must_use]
    pub fn dim(&self, i: usize) -> usize {
        self.shape[i]
    }

    /// Upstream: `core.checkpoint.Tensor.is`.
    #[must_use]
    pub fn is(&self, dtype: Dtype, dims: &[usize]) -> bool {
        self.dtype == dtype && self.rank == dims.len() && self.shape[..dims.len()] == *dims
    }
}

/// One stored projection's tensors, checked: trellis `[k/16][n/16][16 * bits]`
/// i16, the mul1 marker, fp16 suh and svh.
///
/// Upstream: `cuda_exl3.zig:30  const Group`.
#[derive(Clone, Copy, Debug)]
pub struct Group<'a> {
    pub trellis: Tensor<'a>,
    pub suh: Tensor<'a>,
    pub svh: Tensor<'a>,
    pub halves: u32,
}

impl Group<'_> {
    /// A 16x16 tile's bytes: `16 * bits` int16 words.
    ///
    /// Upstream: `cuda_exl3.zig:37  fn tile`.
    #[must_use]
    pub fn tile(&self) -> usize {
        self.halves as usize * 16
    }
}

/// Check a stored projection's four tensors.
///
/// Upstream: `cuda_exl3.zig:44  fn group` (the `Loader.get` name lookups
/// become explicit host tensors).
///
/// # Errors
/// [`Error::UnexpectedMiniMaxTensor`] for a wrong trellis dtype/rank/shape or
/// suh/svh dtype/shape; [`Error::UnsupportedExl3`] for a bad halves count or
/// mul1 marker.
pub fn group_of<'a>(
    trellis: Tensor<'a>,
    marker: Tensor<'a>,
    suh: Tensor<'a>,
    svh: Tensor<'a>,
    n: usize,
    k: usize,
) -> Result<Group<'a>, Error> {
    if trellis.dtype != Dtype::I16
        || trellis.rank != 3
        || trellis.dim(0) != k / 16
        || trellis.dim(1) != n / 16
        || trellis.dim(2) % 8 != 0
    {
        return Err(Error::UnexpectedMiniMaxTensor);
    }
    let halves = trellis.dim(2) / 8;
    if !(2..=16).contains(&halves) {
        return Err(Error::UnsupportedExl3);
    }
    if marker.dtype != Dtype::I32
        || marker.bytes.len() != 4
        || u32::from_le_bytes(marker.bytes[..4].try_into().expect("four bytes")) != MUL1_MAGIC
    {
        return Err(Error::UnsupportedExl3);
    }
    if !suh.is(Dtype::F16, &[k]) || !svh.is(Dtype::F16, &[n]) {
        return Err(Error::UnexpectedMiniMaxTensor);
    }
    Ok(Group {
        trellis,
        suh,
        svh,
        halves: halves as u32,
    })
}

/// The cut's shape `(k, n)` and, appended to `out`, its trellis words, suh and
/// svh in the stored layout.
///
/// Upstream: `cuda_exl3.zig:62  fn cut`.
///
/// # Errors
/// [`Error::BadSplit`] when a column or row span is not a non-empty multiple
/// of 128 inside `n`/`k`.
pub fn cut(
    g: &Group<'_>,
    n: usize,
    k: usize,
    c: Cut,
    out: &mut Vec<u8>,
    suh: &mut Vec<u8>,
    svh: &mut Vec<u8>,
) -> Result<[usize; 2], Error> {
    let tb = g.tile();
    let nt = n / 16;
    let tr = g.trellis.bytes;
    match c {
        Cut::Whole => {
            out.extend_from_slice(tr);
            suh.extend_from_slice(g.suh.bytes);
            svh.extend_from_slice(g.svh.bytes);
            Ok([k, n])
        }
        Cut::Cols(s) => {
            if s.lo % 128 != 0 || s.len() % 128 != 0 || s.hi > n || s.is_empty() {
                return Err(Error::BadSplit);
            }
            for kt in 0..k / 16 {
                let start = (kt * nt + s.lo / 16) * tb;
                out.extend_from_slice(&tr[start..start + s.len() / 16 * tb]);
            }
            suh.extend_from_slice(g.suh.bytes);
            svh.extend_from_slice(&g.svh.bytes[2 * s.lo..2 * s.hi]);
            Ok([k, s.len()])
        }
        Cut::Rows(s) => {
            if s.lo % 128 != 0 || s.len() % 128 != 0 || s.hi > k || s.is_empty() {
                return Err(Error::BadSplit);
            }
            let start = s.lo / 16 * nt * tb;
            let end = s.hi / 16 * nt * tb;
            out.extend_from_slice(&tr[start..end]);
            suh.extend_from_slice(&g.suh.bytes[2 * s.lo..2 * s.hi]);
            svh.extend_from_slice(g.svh.bytes);
            Ok([s.len(), n])
        }
    }
}

/// Exact IEEE-754 binary16 to binary32 bit widening, keeping NaN payload bits
/// and signs (so `f16Rows`' low-16-bit exactness test matches the hardware
/// float cast).
fn f16_to_f32_bits(bits: u16) -> u32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = u32::from(bits & 0x3ff);
    if exp == 0 {
        if frac == 0 {
            return sign;
        }
        let mut e: i32 = -14;
        let mut f = frac;
        while f & 0x400 == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3ff;
        return sign | (((e + 127) as u32) << 23) | (f << 13);
    }
    if exp == 0x1f {
        return sign | 0x7f80_0000 | (frac << 13);
    }
    sign | ((u32::from(exp) + 112) << 23) | (frac << 13)
}

/// An fp16 `[n][k]` matrix's rows `[lo, hi)` as bf16 into `out`, refused
/// unless exact.
///
/// Upstream: `cuda_exl3.zig:182  pub fn f16Rows`.
///
/// # Errors
/// [`Error::InexactBf16`] when a widened value has any low 16 bits set;
/// [`Error::UnexpectedMiniMaxTensor`] for a short byte buffer.
pub fn f16_rows(t: &Tensor<'_>, lo: usize, hi: usize, out: &mut Vec<u16>) -> Result<(), Error> {
    let k = t.dim(1);
    for j in lo * k..hi * k {
        let at = 2 * j;
        let Some(raw) = t.bytes.get(at..at + 2) else {
            return Err(Error::UnexpectedMiniMaxTensor);
        };
        let bits = u16::from_le_bytes([raw[0], raw[1]]);
        let f = f16_to_f32_bits(bits);
        if f & 0xffff != 0 {
            return Err(Error::InexactBf16);
        }
        out.push((f >> 16) as u16);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_exl3.zig:196  test "admit takes exllamav3 1.x on mul1
    /// and refuses other codebooks, versions and formats"`.
    #[test]
    fn admit_takes_exllamav3_1_x_on_mul1_and_refuses_other_codebooks_versions_and_formats() {
        admit("{\"quantization_config\":{\"quant_method\":\"exl3\",\"version\":\"1.6.1\",\"codebook\":\"mul1\"}}")
            .unwrap();
        assert!(matches!(
            admit(
                "{\"quantization_config\":{\"quant_method\":\"exl3\",\"version\":\"1.6.1\",\"codebook\":\"mcg\"}}"
            ),
            Err(Error::UnsupportedExl3)
        ));
        assert!(matches!(
            admit(
                "{\"quantization_config\":{\"quant_method\":\"exl3\",\"version\":\"0.9\",\"codebook\":\"mul1\"}}"
            ),
            Err(Error::UnsupportedExl3)
        ));
        assert!(matches!(admit("{\"text_config\":{}}"), Err(Error::NotExl3)));
    }

    /// Mirrors `cuda_exl3.zig:204  test "a cut takes a rank's tile columns of
    /// every k row, or its whole tile rows, with the matching scales"`.
    #[test]
    fn a_cut_takes_a_ranks_tile_columns_of_every_k_row_or_its_whole_tile_rows_with_matching_scales()
    {
        // k = 256, n = 256 at 1 bit (2 halves, 32-byte tiles): 16 x 16 tiles,
        // each tile's bytes its (kt, nt) index.
        let mut words = [0u8; 16 * 16 * 32];
        for kt in 0..16usize {
            for nt in 0..16usize {
                let at = (kt * 16 + nt) * 32;
                words[at..at + 32].fill((kt * 16 + nt) as u8);
            }
        }
        let mut scales = [0u8; 512];
        for (j, s) in scales.iter_mut().enumerate() {
            *s = (j / 2 % 256) as u8;
        }
        let t = Tensor {
            dtype: Dtype::I16,
            rank: 3,
            shape: [16, 16, 16, 1, 1],
            bytes: &words,
        };
        let v = Tensor {
            dtype: Dtype::F16,
            rank: 1,
            shape: [256, 1, 1, 1, 1],
            bytes: &scales,
        };
        let g = Group {
            trellis: t,
            suh: v,
            svh: v,
            halves: 2,
        };
        let mut tr: Vec<u8> = Vec::new();
        let mut su: Vec<u8> = Vec::new();
        let mut sv: Vec<u8> = Vec::new();
        assert_eq!(
            [256, 128],
            cut(
                &g,
                256,
                256,
                Cut::Cols(Span { lo: 128, hi: 256 }),
                &mut tr,
                &mut su,
                &mut sv
            )
            .unwrap()
        );
        assert_eq!(16 * 8 * 32, tr.len());
        assert_eq!(8, tr[0]);
        assert_eq!(16 + 8, tr[8 * 32]);
        assert_eq!(512, su.len());
        assert_eq!(&scales[256..], sv.as_slice());
        tr.clear();
        su.clear();
        sv.clear();
        assert_eq!(
            [128, 256],
            cut(
                &g,
                256,
                256,
                Cut::Rows(Span { lo: 128, hi: 256 }),
                &mut tr,
                &mut su,
                &mut sv
            )
            .unwrap()
        );
        assert_eq!(8 * 16, tr[0]);
        assert_eq!(&scales[256..], su.as_slice());
        assert!(matches!(
            cut(
                &g,
                256,
                256,
                Cut::Cols(Span { lo: 64, hi: 192 }),
                &mut tr,
                &mut su,
                &mut sv
            ),
            Err(Error::BadSplit)
        ));
    }

    /// Port-added: the whole cut copies every stored byte, `group_of` checks
    /// the four tensors in upstream order, and `f16_rows` accepts exact bf16
    /// values while refusing lossy, short and malformed inputs.
    #[test]
    fn port_added_whole_cut_group_validation_and_exact_f16_rows() {
        let mut trellis = vec![0u8; 2 * 2 * 32];
        for (i, b) in trellis.iter_mut().enumerate() {
            *b = i as u8;
        }
        let marker = MUL1_MAGIC.to_le_bytes();
        let suh: Vec<u8> = (0..32u16)
            .flat_map(|i| (0x3f80u16 + i).to_le_bytes())
            .collect();
        let svh: Vec<u8> = (0..32u16)
            .flat_map(|i| (0x3f80u16 + i).to_le_bytes())
            .collect();
        let t = Tensor {
            dtype: Dtype::I16,
            rank: 3,
            shape: [2, 2, 16, 1, 1],
            bytes: &trellis,
        };
        let m = Tensor {
            dtype: Dtype::I32,
            rank: 1,
            shape: [1, 1, 1, 1, 1],
            bytes: &marker,
        };
        let u = Tensor {
            dtype: Dtype::F16,
            rank: 1,
            shape: [32, 1, 1, 1, 1],
            bytes: &suh,
        };
        let v = Tensor {
            dtype: Dtype::F16,
            rank: 1,
            shape: [32, 1, 1, 1, 1],
            bytes: &svh,
        };
        let g = group_of(t, m, u, v, 32, 32).unwrap();
        assert_eq!(2, g.halves);
        assert_eq!(32, g.tile());
        let (mut out, mut su, mut sv) = (Vec::new(), Vec::new(), Vec::new());
        assert_eq!(
            [32, 32],
            cut(&g, 32, 32, Cut::Whole, &mut out, &mut su, &mut sv).unwrap()
        );
        assert_eq!(trellis, out);
        assert_eq!(suh, su);
        assert_eq!(svh, sv);

        let bad_book = [0u8; 4];
        let bad = Tensor {
            bytes: &bad_book,
            ..m
        };
        assert!(matches!(
            group_of(t, bad, u, v, 32, 32),
            Err(Error::UnsupportedExl3)
        ));
        let bad_suh = Tensor {
            dtype: Dtype::I16,
            ..u
        };
        assert!(matches!(
            group_of(t, m, bad_suh, v, 32, 32),
            Err(Error::UnexpectedMiniMaxTensor)
        ));
        let bad_trellis = Tensor {
            shape: [2, 2, 8, 1, 1],
            ..t
        };
        assert!(matches!(
            group_of(bad_trellis, m, u, v, 32, 32),
            Err(Error::UnsupportedExl3)
        ));

        // f16 rows: [2][4], exact bf16-representable f16 words (1.0, 1.5, 2.0,
        // -0.0), widening to bf16 0x3f80, 0x3fc0, 0x4000, 0x8000.
        let f16s: [u16; 8] = [
            0x3c00, 0x3e00, 0x4000, 0x8000, 0x3c00, 0x3e00, 0x4000, 0x8000,
        ];
        let raw: Vec<u8> = f16s.iter().flat_map(|x| x.to_le_bytes()).collect();
        let ft = Tensor {
            dtype: Dtype::F16,
            rank: 2,
            shape: [2, 4, 1, 1, 1],
            bytes: &raw,
        };
        let mut rows = Vec::new();
        f16_rows(&ft, 1, 2, &mut rows).unwrap();
        assert_eq!([0x3f80u16, 0x3fc0, 0x4000, 0x8000], rows.as_slice());
        // 0x3c01 (1.0009765625) needs low mantissa bits that bf16 drops.
        let lossy: Vec<u8> = [0x3c01u16, 0x3c00]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let lt = Tensor {
            dtype: Dtype::F16,
            rank: 2,
            shape: [1, 2, 1, 1, 1],
            bytes: &lossy,
        };
        let mut none = Vec::new();
        assert!(matches!(
            f16_rows(&lt, 0, 1, &mut none),
            Err(Error::InexactBf16)
        ));
        assert!(none.is_empty());
        let exact2: Vec<u8> = [0x3c00u16, 0x3c00]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let lt2 = Tensor {
            dtype: Dtype::F16,
            rank: 2,
            shape: [1, 2, 1, 1, 1],
            bytes: &exact2,
        };
        let short = Tensor {
            bytes: &exact2[..3],
            ..lt2
        };
        assert!(matches!(
            f16_rows(&short, 0, 1, &mut none),
            Err(Error::UnexpectedMiniMaxTensor)
        ));
    }
}

//! MLX affine words and tables as fp32, the way torch computes them: the
//! product rounded, then the sum, for widths 2 to 8.
//!
//! Port of `zig/src/core/quant/mlx.zig:113-166, 180-203, 210-284` (rows,
//! bytes, halves, the row/column/stack slices, the device view, elements,
//! reference, dequant, hostOf).

use super::convert;
use super::mlx_geometry as geometry;
use super::mlx_widths;
use super::slice;
use super::types::{self, Tensor};
use tensorfold_safetensors::DType;

/// The dequant's refusals (upstream's inferred set).
#[derive(Debug, PartialEq)]
pub enum Error {
    Tensor(types::Error),
    Geometry(geometry::Error),
    UnsupportedQuantization,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Tensor(e) => e.fmt(f),
            Error::Geometry(e) => e.fmt(f),
            Error::UnsupportedQuantization => f.write_str("UnsupportedQuantization"),
        }
    }
}

impl std::error::Error for Error {}

impl From<types::Error> for Error {
    fn from(e: types::Error) -> Self {
        Error::Tensor(e)
    }
}

fn unexpected() -> Error {
    Error::Tensor(types::Error::UnexpectedTensor)
}

/// The tensor registry the MLX reader queries (upstream's `t: anytype`,
/// the shape `quant::bf16::Source` already has).
pub trait Source {
    fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error>;
    fn has(&self, key: &str) -> bool;
    /// The width the config declares for `key` (the table's own).
    fn width(&self, key: &str) -> Result<mlx_widths::Width, types::Error>;
}

/// Whether `key` holds an MLX affine projection (a table of scales beside
/// its words) (mlx.zig:85 matches).
pub fn matches(t: &impl Source, key: &str) -> bool {
    t.has(&format!("{key}.scales"))
}

/// A table tensor: borrowed at a stored dtype, or converted to fp32
/// (the port's shape of upstream's arena-owned conversions).
#[derive(Clone, Debug)]
pub struct Table<'a> {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: std::borrow::Cow<'a, [u8]>,
}

impl<'a> Table<'a> {
    /// The table as the shared [`Tensor`] view.
    pub fn tensor(&self) -> Tensor<'_> {
        Tensor {
            dtype: self.dtype,
            shape: &self.shape,
            data: &self.data,
        }
    }
}

impl<'a> From<&Tensor<'a>> for Table<'a> {
    fn from(t: &Tensor<'a>) -> Self {
        Table {
            dtype: t.dtype,
            shape: t.shape.to_vec(),
            data: std::borrow::Cow::Borrowed(t.data),
        }
    }
}

/// The fp32 scale and bias tables when the pair is not one of the dtypes the
/// kernels read as stored (mlx.zig:91 tables).
///
/// # Errors
/// The widening's refusal.
pub fn tables<'a>(scale: &Tensor<'a>, bias: &Tensor<'a>) -> Result<[Table<'a>; 2], convert::Error> {
    if scale.dtype == bias.dtype && convert::table_dtype(scale.dtype) {
        return Ok([Table::from(scale), Table::from(bias)]);
    }
    // the widened bytes: borrowed at fp32, owned otherwise (the source's
    // data lifetime, not the local reference's)
    let convert_one = |t: &Tensor<'a>| -> Result<Table<'a>, convert::Error> {
        let data = if t.dtype == DType::F32 {
            std::borrow::Cow::Borrowed(t.data)
        } else {
            std::borrow::Cow::Owned(convert::float32(t)?.into_owned())
        };
        Ok(Table {
            dtype: DType::F32,
            shape: t.shape.to_vec(),
            data,
        })
    };
    Ok([convert_one(scale)?, convert_one(bias)?])
}

/// Why a packed read refused (mlx.zig:97's inferred set).
#[derive(Debug)]
pub enum ReadError {
    Registry(types::Error),
    Geometry,
    Convert(convert::Error),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::Registry(e) => e.fmt(f),
            ReadError::Geometry => f.write_str("UnexpectedTensor"),
            ReadError::Convert(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for ReadError {}

impl From<types::Error> for ReadError {
    fn from(e: types::Error) -> Self {
        ReadError::Registry(e)
    }
}

impl From<convert::Error> for ReadError {
    fn from(e: convert::Error) -> Self {
        ReadError::Convert(e)
    }
}

/// An affine projection as stored: the int32 words and the table pair,
/// widened only when not fp32, bf16 or fp16 pairs (mlx.zig:97 read).
#[derive(Clone, Debug)]
pub struct Packed<'a> {
    pub words: Tensor<'a>,
    pub scales: Table<'a>,
    pub biases: Table<'a>,
    pub bits: u8,
    pub group: u16,
}

impl Packed<'_> {
    /// The packed view of a host whose bytes are already `'static` (a leaked
    /// cut): the tables borrow them.
    pub fn from_host(h: Host<'static>) -> Packed<'static> {
        Packed {
            words: h.words,
            scales: Table {
                dtype: h.scales.dtype,
                shape: h.scales.shape.to_vec(),
                data: std::borrow::Cow::Borrowed(h.scales.data),
            },
            biases: Table {
                dtype: h.biases.dtype,
                shape: h.biases.shape.to_vec(),
                data: std::borrow::Cow::Borrowed(h.biases.data),
            },
            bits: h.bits,
            group: h.group,
        }
    }

    /// The borrowed host view the dequant and reference take.
    pub fn host(&self) -> Host<'_> {
        Host {
            words: Tensor {
                dtype: self.words.dtype,
                shape: self.words.shape,
                data: self.words.data,
            },
            scales: self.scales.tensor(),
            biases: self.biases.tensor(),
            bits: self.bits,
            group: self.group,
        }
    }
}

/// `_packed`: an affine projection as stored
/// (mlx.zig:97 read).
///
/// # Errors
/// A missing tensor or width, a weight that is not packed int32 words, an
/// incompatible geometry, or a table widening's refusal.
pub fn read<'a>(t: &'a impl Source, key: &str) -> Result<Packed<'a>, ReadError> {
    let words = t.get(&format!("{key}.weight"))?;
    let w = t.width(key)?;
    if (words.dtype != DType::U32 && words.dtype != DType::I32) || words.shape.len() != 2 {
        eprintln!("{key}: weight is not packed int32 words");
        return Err(types::Error::UnexpectedTensor.into());
    }
    // the kernels see signed packed words
    let words = Tensor {
        dtype: DType::I32,
        ..words
    };
    let scale = t.get(&format!("{key}.scales"))?;
    let bias = t.get(&format!("{key}.biases"))?;
    if geometry::shape(
        &words,
        &scale,
        &bias,
        usize::from(w.bits),
        usize::from(w.group),
        false,
    )
    .is_err()
    {
        eprintln!(
            "{key}: packed words and group tables have incompatible or unrepresentable geometry"
        );
        return Err(ReadError::Geometry);
    }
    let [scales, biases] = tables(&scale, &bias)?;
    Ok(Packed {
        words,
        scales,
        biases,
        bits: w.bits,
        group: w.group,
    })
}

/// A projection's stored words and tables with their width
/// (mlx.zig:82 Host).
#[derive(Clone, Debug)]
pub struct Host<'a> {
    pub words: Tensor<'a>,
    pub scales: Tensor<'a>,
    pub biases: Tensor<'a>,
    pub bits: u8,
    pub group: u16,
}

fn table64(dtype: DType, data: &[u8], i: usize) -> f64 {
    f64::from(convert::load(dtype, data, i))
}

/// Weights of a projection: its rows (a stack's leading dimensions folded)
/// by K (mlx.zig:210 elements).
pub fn elements(h: &Host<'_>) -> usize {
    let mut n_rows: usize = 1;
    for d in &h.words.shape[..h.words.shape.len() - 1] {
        n_rows *= d;
    }
    n_rows * h.scales.shape[h.scales.shape.len() - 1] * usize::from(h.group)
}

/// fp64 dequantization of every row of `h` (leading dimensions folded),
/// scale * code + bias, into `out` `[rows, K]` (mlx.zig:217 reference).
///
/// # Errors
/// The geometry's refusal, a non-table dtype, or a short output.
pub fn reference(h: &Host<'_>, out: &mut [f64]) -> Result<(), Error> {
    let dims = geometry::scalar_shape(
        &h.words,
        &h.scales,
        &h.biases,
        usize::from(h.bits),
        usize::from(h.group),
        h.words.shape.len() == 3,
    )
    .map_err(Error::Geometry)?;
    if !convert::table_dtype(h.scales.dtype) || !convert::table_dtype(h.biases.dtype) {
        return Err(unexpected());
    }
    let rank = h.words.shape.len();
    let mut n_rows: usize = 1;
    for d in &h.words.shape[..rank - 1] {
        n_rows *= d;
    }
    let groups = h.scales.shape[rank - 1];
    let k = groups * usize::from(h.group);
    let words_row = h.words.shape[rank - 1];
    if out.len() != dims.elements {
        return Err(unexpected());
    }
    let bits = usize::from(h.bits);
    let mask: u64 = (1u64 << bits) - 1;
    let word = |at: usize| -> u64 {
        u64::from(u32::from_le_bytes(
            h.words.data[4 * at..][..4].try_into().expect("4 bytes"),
        ))
    };
    for r in 0..n_rows {
        for c in 0..k {
            let bit = c * bits;
            let at = r * words_row + (bit >> 5);
            let lo = word(at);
            let hi: u64 = if (bit & 31) + bits > 32 {
                word(at + 1)
            } else {
                0
            };
            let code = ((lo | hi << 32) >> (bit & 31)) & mask;
            let g = r * groups + c / usize::from(h.group);
            out[r * k + c] = code as f64 * table64(h.scales.dtype, h.scales.data, g)
                + table64(h.biases.dtype, h.biases.data, g);
        }
    }
    Ok(())
}

/// Output rows N of a projection (mlx.zig:113 rows).
pub fn rows(h: &Host<'_>) -> usize {
    h.words.shape[0]
}

/// The bytes of the three tensors (mlx.zig:118 bytes).
pub fn bytes(h: &Host<'_>) -> usize {
    h.words.data.len() + h.scales.data.len() + h.biases.data.len()
}

/// A fused `[embedding | hidden]` projection split in two along K, words and
/// group tables alike (mlx.zig:123 halves; the port's host owns its cut bytes
/// through [`slice::leak`]).
///
/// # Errors
/// The geometry's refusal, or a width that does not split on a word boundary.
pub fn halves(p: &Host<'_>) -> Result<[Host<'static>; 2], Error> {
    geometry::shape(
        &p.words,
        &p.scales,
        &p.biases,
        usize::from(p.bits),
        usize::from(p.group),
        false,
    )
    .map_err(Error::Geometry)?;
    let groups = p.scales.shape[1];
    let half = groups * usize::from(p.group) / 2;
    if groups % 2 != 0 || half * usize::from(p.bits) % 32 != 0 {
        types::refuse("fc", "does not split on a word boundary")?;
    }
    let word = p.words.shape[1] / 2;
    let tab = groups / 2;
    let cut = |i: usize| -> Host<'static> {
        let (w0, w1) = if i == 0 {
            (0, word)
        } else {
            (word, p.words.shape[1])
        };
        let (g0, g1) = if i == 0 { (0, tab) } else { (tab, groups) };
        Host {
            words: slice::leak(slice::take_cols(&p.words, w0, w1)),
            scales: slice::leak(slice::take_cols(&p.scales, g0, g1)),
            biases: slice::leak(slice::take_cols(&p.biases, g0, g1)),
            bits: p.bits,
            group: p.group,
        }
    };
    Ok([cut(0), cut(1)])
}

/// The output rows `spans` of a projection (mlx.zig:146 sliceRows).
///
/// # Errors
/// [`slice::UnevenSplit`] for a geometry the cut cannot take.
pub fn slice_rows(
    p: &Host<'_>,
    spans: &[slice::Span],
) -> Result<Host<'static>, slice::UnevenSplit> {
    if geometry::shape(
        &p.words,
        &p.scales,
        &p.biases,
        usize::from(p.bits),
        usize::from(p.group),
        false,
    )
    .is_err()
    {
        return Err(slice::UnevenSplit);
    }
    Ok(Host {
        words: slice::leak(slice::take_rows(&p.words, spans)),
        scales: slice::leak(slice::take_rows(&p.scales, spans)),
        biases: slice::leak(slice::take_rows(&p.biases, spans)),
        bits: p.bits,
        group: p.group,
    })
}

/// One rank's whole input groups of a row-split projection, whose fp32
/// outputs the ranks sum (mlx.zig:152 sliceCols).
///
/// # Errors
/// [`slice::UnevenSplit`] for a geometry or group count the cut cannot take.
pub fn slice_cols(
    p: &Host<'_>,
    r: slice::Rank,
    what: &str,
) -> Result<Host<'static>, slice::UnevenSplit> {
    if geometry::shape(
        &p.words,
        &p.scales,
        &p.biases,
        usize::from(p.bits),
        usize::from(p.group),
        false,
    )
    .is_err()
    {
        return Err(slice::UnevenSplit);
    }
    let groups = slice::even(p.scales.shape[1], r.world, what)?;
    let words = groups * usize::from(p.group) * usize::from(p.bits) / 32;
    Ok(Host {
        words: slice::leak(slice::take_cols(
            &p.words,
            r.rank * words,
            (r.rank + 1) * words,
        )),
        scales: slice::leak(slice::take_cols(
            &p.scales,
            r.rank * groups,
            (r.rank + 1) * groups,
        )),
        biases: slice::leak(slice::take_cols(
            &p.biases,
            r.rank * groups,
            (r.rank + 1) * groups,
        )),
        bits: p.bits,
        group: p.group,
    })
}

/// A stack of E + 1 experts cut to a rank's `part` of them (the shared one
/// last, kept on rank 0) (mlx.zig:160 sliceStack).
///
/// # Errors
/// [`slice::UnevenSplit`] for a geometry the cut cannot take.
pub fn slice_stack(
    p: &Host<'_>,
    r: slice::Rank,
    part: usize,
) -> Result<Host<'static>, slice::UnevenSplit> {
    if geometry::shape(
        &p.words,
        &p.scales,
        &p.biases,
        usize::from(p.bits),
        usize::from(p.group),
        true,
    )
    .is_err()
    {
        return Err(slice::UnevenSplit);
    }
    Ok(Host {
        words: slice::leak(slice::take_experts(&p.words, r, part)),
        scales: slice::leak(slice::take_experts(&p.scales, r, part)),
        biases: slice::leak(slice::take_experts(&p.biases, r, part)),
        bits: p.bits,
        group: p.group,
    })
}

/// An uploaded projection (or stack of them): the same tensors on the device
/// (mlx.zig:172 Device).
#[derive(Clone, Copy, Debug)]
pub struct Device {
    pub words: types::Buf,
    pub scales: types::Buf,
    pub biases: types::Buf,
    pub bits: u8,
    pub group: u16,
}

/// The checkpoint's words and tables on the device as stored: this format
/// keeps its layout (mlx.zig:175 upload).
///
/// # Errors
/// The geometry's refusal, or the uploader's own.
pub fn upload<U: types::Uploader>(
    u: &mut U,
    h: &Host<'_>,
) -> Result<Device, Box<dyn std::error::Error>> {
    geometry::shape(
        &h.words,
        &h.scales,
        &h.biases,
        usize::from(h.bits),
        usize::from(h.group),
        h.words.shape.len() == 3,
    )?;
    Ok(Device {
        words: types::tensor(u, &h.words)?,
        scales: types::tensor(u, &h.scales)?,
        biases: types::tensor(u, &h.biases)?,
        bits: h.bits,
        group: h.group,
    })
}

/// What the kernels read of an MLX projection: the three addresses, the
/// tables' type and the width (mlx.zig:181 Matrix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matrix {
    pub words: u64,
    pub scale: u64,
    pub bias: u64,
    pub tables: types::Tables,
    pub bits: u8,
    pub group: u16,
}

/// A projection's shape and its kernel view (mlx.zig:183 View).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub n: u32,
    pub k: u32,
    pub matrix: Matrix,
}

/// Why a device tensor cannot be read (mlx.zig's `UnsupportedTables`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsupportedTables;

impl std::fmt::Display for UnsupportedTables {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnsupportedTables")
    }
}

impl std::error::Error for UnsupportedTables {}

/// The table dtypes the kernels read (mlx.zig:185 tableKind).
fn table_kind(dtype: DType) -> Result<types::Tables, UnsupportedTables> {
    match dtype {
        DType::F32 => Ok(types::Tables::F32),
        DType::F16 => Ok(types::Tables::F16),
        DType::BF16 => Ok(types::Tables::Bf16),
        _ => Err(UnsupportedTables),
    }
}

/// The projection's (N, K) and addresses; a stack (E + 1, N, ...) reads as
/// one expert's shape at the stack's addresses (mlx.zig:195 view).
///
/// # Errors
/// [`UnsupportedTables`] for a geometry the kernels do not read, tables of
/// different dtypes, a null or overflowing address, or a table dtype the
/// kernels do not take.
pub fn view(d: &Device, stacked: bool) -> Result<View, UnsupportedTables> {
    let dims = geometry::shape(
        &d.words,
        &d.scales,
        &d.biases,
        usize::from(d.bits),
        usize::from(d.group),
        stacked,
    )
    .map_err(|_| UnsupportedTables)?;
    if d.scales.dtype != d.biases.dtype {
        return Err(UnsupportedTables);
    }
    for buffer in [d.words, d.scales, d.biases] {
        geometry::address(buffer).map_err(|_| UnsupportedTables)?;
    }
    let matrix = Matrix {
        words: d.words.ptr,
        scale: d.scales.ptr,
        bias: d.biases.ptr,
        tables: table_kind(d.scales.dtype)?,
        bits: d.bits,
        group: d.group,
    };
    Ok(View {
        n: dims.n,
        k: dims.k,
        matrix,
    })
}

/// MLX affine words and tables as fp32 `[R, K]`, widths 2 to 8
/// (mlx.zig:240 dequant). The scale and bias are read at their own dtype, and
/// the code is multiplied then added (two roundings, as torch does).
///
/// # Errors
/// The tensor checks' (`UnexpectedTensor`), the geometry's, or an
/// unsupported bit width.
pub fn dequant(
    words: &Tensor<'_>,
    scale: &Tensor<'_>,
    bias: &Tensor<'_>,
    group: usize,
) -> Result<Vec<f32>, Error> {
    if words.shape.len() != 2
        || scale.shape.len() != 2
        || bias.shape.len() != 2
        || scale.shape[..2] != bias.shape[..2]
    {
        return Err(unexpected());
    }
    if words.dtype != DType::U32 && words.dtype != DType::I32 {
        return Err(unexpected());
    }
    if !convert::is_float(scale.dtype)
        || scale.dtype == DType::F64
        || !convert::is_float(bias.dtype)
        || bias.dtype == DType::F64
    {
        return Err(unexpected());
    }
    let n_rows = words.shape[0];
    let k = geometry::product(scale.shape[1], group).map_err(Error::Geometry)?;
    let packed_bits = geometry::product(32, words.shape[1]).map_err(Error::Geometry)?;
    if k == 0 {
        return Err(unexpected());
    }
    let bits = packed_bits / k;
    if !(2..=8).contains(&bits) {
        return Err(Error::UnsupportedQuantization);
    }
    let dims =
        geometry::scalar_shape(words, scale, bias, bits, group, false).map_err(Error::Geometry)?;
    let row_words = words.shape[1];
    let mask: u64 = (1u64 << bits) - 1;
    let word = |at: usize| -> u64 {
        u64::from(u32::from_le_bytes(
            words.data[4 * at..][..4].try_into().expect("4 bytes"),
        ))
    };
    let mut out = vec![0f32; dims.elements];
    for r in 0..n_rows {
        for c in 0..k {
            // a code may run into the next word (3, 5, 6 and 7 bits): read the pair
            let bit = c * bits;
            let at = r * row_words + (bit >> 5);
            let lo = word(at);
            let hi: u64 = if (bit & 31) + bits > 32 {
                word(at + 1)
            } else {
                0
            };
            let code = ((lo | hi << 32) >> (bit & 31)) & mask;
            let g = r * scale.shape[1] + c / group;
            let s = convert::load(scale.dtype, scale.data, g);
            let b = convert::load(bias.dtype, bias.data, g);
            // torch multiplies, then adds: two roundings
            out[r * k + c] = code as f32 * s + b;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor<'a>(dtype: DType, shape: &'a [usize], data: &'a [u8]) -> Tensor<'a> {
        Tensor { dtype, shape, data }
    }

    /// The Host over raw words and tables, as upstream's test helper does
    /// (mlx.zig:274 hostOf; the bytes are leaked for the walk).
    fn host_of(
        words: &[u32],
        scales: &[u16],
        biases: &[u16],
        rows_n: usize,
        bits: u8,
        group: u16,
    ) -> Host<'static> {
        let groups = scales.len() / rows_n;
        let word_bytes: &'static [u8] = Box::leak(
            words
                .iter()
                .flat_map(|w| w.to_ne_bytes())
                .collect::<Vec<u8>>()
                .into_boxed_slice(),
        );
        let scale_bytes: &'static [u8] = Box::leak(
            scales
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>()
                .into_boxed_slice(),
        );
        let bias_bytes: &'static [u8] = Box::leak(
            biases
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>()
                .into_boxed_slice(),
        );
        let word_shape: &'static [usize] =
            Box::leak(vec![rows_n, words.len() / rows_n].into_boxed_slice());
        let table_shape: &'static [usize] = Box::leak(vec![rows_n, groups].into_boxed_slice());
        Host {
            words: Tensor {
                dtype: DType::I32,
                shape: word_shape,
                data: word_bytes,
            },
            scales: Tensor {
                dtype: DType::BF16,
                shape: table_shape,
                data: scale_bytes,
            },
            biases: Tensor {
                dtype: DType::BF16,
                shape: table_shape,
                data: bias_bytes,
            },
            bits,
            group,
        }
    }

    /// Upstream's walk (mlx.zig:285): the reference unpacks low code first,
    /// across words for 3 bits.
    #[test]
    fn the_reference_unpacks_low_code_first_across_words() {
        let four = [0x76543210u32];
        let scale = [0x4000u16]; // bf16 2.0
        let bias = [0xBF80u16]; // bf16 -1.0
        let mut out4 = [0f64; 8];
        reference(&host_of(&four, &scale, &bias, 1, 4, 8), &mut out4).unwrap();
        assert_eq!(out4, [-1.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0]);
        // 32 codes of 3 bits: code i is i % 8, packed little-endian over three words
        let mut three = [0u32; 3];
        for i in 0..32usize {
            let bit = i * 3;
            let shifted = ((i % 8) as u64) << (bit & 31);
            three[bit >> 5] |= shifted as u32;
            if (bit & 31) + 3 > 32 {
                three[(bit >> 5) + 1] |= (shifted >> 32) as u32;
            }
        }
        let scale3 = [0x3F80u16]; // 1.0
        let bias3 = [0u16];
        let mut out3 = [0f64; 32];
        reference(&host_of(&three, &scale3, &bias3, 1, 3, 32), &mut out3).unwrap();
        for (i, v) in out3.iter().enumerate() {
            assert_eq!(*v, (i % 8) as f64, "i {i}");
        }
    }

    /// Upstream's walk (mlx.zig:307): 4-bit words unpack low nibble first.
    #[test]
    fn dequant_unpacks_four_bit_words_low_nibble_first() {
        let words = 0x76543210u32.to_le_bytes();
        let scale = 0x4000u16.to_le_bytes(); // bf16 2.0
        let bias = 0xBF80u16.to_le_bytes(); // bf16 -1.0
        let out = dequant(
            &tensor(DType::U32, &[1, 1], &words),
            &tensor(DType::BF16, &[1, 1], &scale),
            &tensor(DType::BF16, &[1, 1], &bias),
            8,
        )
        .unwrap();
        assert_eq!(out, [-1.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0]);
    }

    /// Upstream's walk (mlx.zig:318): 3- and 6-bit codes across words.
    #[test]
    fn dequant_reads_three_and_six_bit_codes_across_words() {
        for bits in [3usize, 6] {
            // one row of 32 codes, code i = i % 2^bits, packed little-endian
            let mut words = vec![0u32; bits];
            for i in 0..32usize {
                let bit = i * bits;
                let v: u64 = (i % (1 << bits)) as u64;
                let shifted = v << (bit & 31);
                words[bit >> 5] |= shifted as u32;
                if (bit & 31) + bits > 32 {
                    words[(bit >> 5) + 1] |= (shifted >> 32) as u32;
                }
            }
            let word_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let word_bytes: &'static [u8] = Box::leak(word_bytes.into_boxed_slice());
            let scale = 0x4000u16.to_le_bytes(); // 2.0
            let bias = 0xBF80u16.to_le_bytes(); // -1.0
            let out = dequant(
                &tensor(DType::U32, &[1, bits], word_bytes),
                &tensor(DType::BF16, &[1, 1], &scale),
                &tensor(DType::BF16, &[1, 1], &bias),
                32,
            )
            .unwrap();
            for (i, x) in out.iter().enumerate() {
                assert_eq!(
                    *x,
                    (i % (1 << bits)) as f32 * 2.0 - 1.0,
                    "bits {bits} i {i}"
                );
            }
        }
    }

    fn buf(ptr: u64, len: usize, dtype: DType, shape: &[usize]) -> types::Buf {
        let mut dims = [1usize; tensorfold_safetensors::MAX_RANK];
        dims[..shape.len()].copy_from_slice(shape);
        types::Buf {
            ptr,
            len,
            dtype,
            rank: shape.len() as u8,
            shape: dims,
        }
    }

    fn u32s(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn u16s(bytes: &[u8]) -> Vec<u16> {
        bytes
            .chunks_exact(2)
            .map(|c| u16::from_ne_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// The upload: the three tensors on the device with their width kept, and
    /// a bad geometry refused.
    #[test]
    fn an_upload_puts_the_three_tensors_and_keeps_the_width() {
        struct Fake;
        impl types::Uploader for Fake {
            fn put(&mut self, t: &Tensor<'_>) -> Result<types::Buf, Box<dyn std::error::Error>> {
                Ok(buf(0x1000, t.data.len(), t.dtype, t.shape))
            }
        }
        let words: Vec<u32> = (0..8).collect();
        let scales = [10u16, 11, 12, 13];
        let word_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        let table_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let h = Host {
            words: Tensor {
                dtype: DType::U32,
                shape: &[2, 4],
                data: &word_bytes,
            },
            scales: Tensor {
                dtype: DType::BF16,
                shape: &[2, 2],
                data: &table_bytes,
            },
            biases: Tensor {
                dtype: DType::BF16,
                shape: &[2, 2],
                data: &table_bytes,
            },
            bits: 2,
            group: 32,
        };
        let d = upload(&mut Fake, &h).unwrap();
        assert_eq!((d.bits, d.group), (2, 32));
        assert_eq!(d.words.len, word_bytes.len());
        assert_eq!(d.scales.len, table_bytes.len());
        assert_eq!(d.biases.dtype, DType::BF16);
        // a width the geometry cannot read refuses before the upload
        let bad = Host { bits: 7, ..h };
        assert!(upload(&mut Fake, &bad).is_err());
    }

    /// The view: the projection's shape, the three addresses and the table
    /// kind, with every unsupported form refused (upstream mlx.zig:358's
    /// device arm plus this walk).
    #[test]
    fn a_view_reads_the_shape_addresses_and_table_kind() {
        let d = Device {
            words: buf(0x1000, 32, DType::U32, &[2, 4]),
            scales: buf(0x2000, 8, DType::BF16, &[2, 2]),
            biases: buf(0x3000, 8, DType::BF16, &[2, 2]),
            bits: 2,
            group: 32,
        };
        let v = view(&d, false).unwrap();
        assert_eq!((v.n, v.k), (2, 64));
        assert_eq!(v.matrix.words, 0x1000);
        assert_eq!(v.matrix.scale, 0x2000);
        assert_eq!(v.matrix.bias, 0x3000);
        assert_eq!(v.matrix.tables, types::Tables::Bf16);
        // a null address refuses
        let null = Device {
            words: buf(0, 32, DType::U32, &[2, 4]),
            ..d
        };
        assert_eq!(view(&null, false).err(), Some(UnsupportedTables));
        // mismatched table dtypes refuse
        let mixed = Device {
            biases: buf(0x3000, 8, DType::F16, &[2, 2]),
            ..d
        };
        assert_eq!(view(&mixed, false).err(), Some(UnsupportedTables));
        // a table dtype the kernels do not read refuses
        let wide = Device {
            scales: buf(0x2000, 32, DType::F64, &[2, 2]),
            biases: buf(0x3000, 32, DType::F64, &[2, 2]),
            ..d
        };
        assert_eq!(view(&wide, false).err(), Some(UnsupportedTables));
    }

    struct Registry(&'static str);

    impl Source for Registry {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            if key == self.0 {
                Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &[1],
                    data: &[0, 1],
                })
            } else {
                Err(types::Error::UnexpectedTensor)
            }
        }
        fn has(&self, key: &str) -> bool {
            key == self.0
        }
        fn width(&self, _key: &str) -> Result<mlx_widths::Width, types::Error> {
            Err(types::Error::UnexpectedTensor)
        }
    }

    /// A registry holding one packed projection: 2 rows of 8 words at 4/32
    /// with bf16 tables.
    struct PackedRegistry;

    static WORDS: [u8; 64] = [0; 64];
    static TABLE: [u8; 8] = [0x80, 0x3F, 0x80, 0x3F, 0x80, 0x3F, 0x80, 0x3F];

    impl Source for PackedRegistry {
        fn get(&self, key: &str) -> Result<Tensor<'_>, types::Error> {
            match key {
                "w.weight" => Ok(Tensor {
                    dtype: DType::U32,
                    shape: &[2, 8],
                    data: &WORDS,
                }),
                "w.scales" | "w.biases" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &[2, 2],
                    data: &TABLE,
                }),
                "plain.weight" => Ok(Tensor {
                    dtype: DType::BF16,
                    shape: &[2, 8],
                    data: &WORDS,
                }),
                _ => Err(types::Error::UnexpectedTensor),
            }
        }
        fn has(&self, key: &str) -> bool {
            key.ends_with(".scales")
        }
        fn width(&self, key: &str) -> Result<mlx_widths::Width, types::Error> {
            if key == "w" {
                Ok(mlx_widths::Width { bits: 4, group: 32 })
            } else {
                Err(types::Error::UnexpectedTensor)
            }
        }
    }

    /// The packed read: the words as int32, the stored table pair, the width;
    /// a non-word weight and an unknown width refuse.
    #[test]
    fn a_packed_projection_reads_its_words_pair_and_width() {
        let t = PackedRegistry;
        let p = read(&t, "w").unwrap();
        assert_eq!(p.words.dtype, DType::I32);
        assert_eq!(p.words.shape, &[2, 8]);
        assert_eq!((p.bits, p.group), (4, 32));
        assert_eq!(p.scales.data.as_ref(), TABLE);
        let h = p.host();
        assert_eq!(h.bits, 4);
        assert_eq!(h.scales.dtype, DType::BF16);
        // a non-word weight refuses
        assert!(matches!(
            read(&t, "plain"),
            Err(ReadError::Registry(types::Error::UnexpectedTensor))
        ));
        // an undeclared width refuses
        assert!(matches!(
            read(&t, "other"),
            Err(ReadError::Registry(types::Error::UnexpectedTensor))
        ));
    }

    /// `matches` asks the registry for the scale table beside the words.
    #[test]
    fn an_affine_projection_is_matched_by_its_scale_table() {
        let t = Registry("w.scales");
        assert!(matches(&t, "w"));
        assert!(!matches(&t, "other"));
    }

    /// A stored table pair is borrowed whole; a mixed pair widens both to fp32.
    #[test]
    fn a_table_pair_is_borrowed_when_stored_and_widened_otherwise() {
        let scale_bytes = 0x3F80u16.to_ne_bytes(); // 1.0
        let bias_bytes = 0x4000u16.to_ne_bytes(); // 2.0
        let scale = Tensor {
            dtype: DType::BF16,
            shape: &[1],
            data: &scale_bytes,
        };
        let bias = Tensor {
            dtype: DType::BF16,
            shape: &[1],
            data: &bias_bytes,
        };
        let pair = tables(&scale, &bias).unwrap();
        assert_eq!(pair[0].tensor().dtype, DType::BF16);
        assert_eq!(pair[0].data.as_ref(), scale_bytes);
        // a mixed pair is widened to fp32 (1.0 and 2.0)
        let fp32 = Tensor {
            dtype: DType::F32,
            shape: &[1],
            data: &1.0f32.to_ne_bytes(),
        };
        let pair = tables(&scale, &fp32).unwrap();
        assert_eq!(pair[0].tensor().dtype, DType::F32);
        assert_eq!(pair[0].data.as_ref(), 1.0f32.to_le_bytes());
        assert_eq!(pair[1].data.as_ref(), 1.0f32.to_le_bytes());
    }

    /// Upstream's walk (mlx.zig:343): a projection splits its words and group
    /// tables on the same boundary.
    #[test]
    fn a_projection_splits_its_words_and_group_tables_on_the_same_boundary() {
        let words: Vec<u32> = (0..8).collect();
        let scales = [10u16, 11, 12, 13];
        // upstream names only the error: the refusal may come from the
        // geometry or the tensor checks
        let err = halves(&host_of(&words, &scales, &scales, 2, 4, 32))
            .err()
            .unwrap();
        assert_eq!(err.to_string(), "UnexpectedTensor");
        let p = host_of(&words, &scales, &scales, 2, 2, 32);
        let pair = halves(&p).unwrap();
        assert_eq!(pair[0].words.shape[1], 2);
        assert_eq!(pair[1].scales.shape[1], 1);
        assert_eq!(u32s(pair[1].words.data), [2, 3, 6, 7]);
        assert_eq!(u16s(pair[1].scales.data), [11, 13]);
    }

    /// Upstream's walk (mlx.zig:358): a column split keeps whole groups and a
    /// row split its own rows, and an unsupported device view refuses.
    #[test]
    fn a_column_split_keeps_whole_groups_and_a_row_split_its_own_rows() {
        let words: Vec<u32> = (0..16).collect();
        let scales = [0u16, 1, 2, 3, 4, 5, 6, 7];
        // two bits: four words a row hold sixty-four codes, two admitted
        // groups of thirty-two
        let p = host_of(&words, &scales, &scales, 4, 2, 32);
        // an unadmitted group refuses the view
        let unsupported = Device {
            words: buf(0x1000, 16, DType::U32, &[4, 4]),
            scales: buf(0x2000, 8, DType::BF16, &[4, 2]),
            biases: buf(0x3000, 8, DType::BF16, &[4, 2]),
            bits: 8,
            group: 8,
        };
        assert_eq!(view(&unsupported, false).err(), Some(UnsupportedTables));
        let c = slice_cols(&p, slice::Rank { rank: 1, world: 2 }, "test").unwrap();
        assert_eq!(c.words.shape[1], 2);
        assert_eq!(u32s(c.words.data), [2, 3, 6, 7, 10, 11, 14, 15]);
        assert_eq!(u16s(c.scales.data), [1, 3, 5, 7]);
        let q = slice_rows(
            &p,
            &[
                slice::Span { from: 1, to: 2 },
                slice::Span { from: 3, to: 4 },
            ],
        )
        .unwrap();
        assert_eq!(u32s(q.words.data), [4, 5, 6, 7, 12, 13, 14, 15]);
    }
}

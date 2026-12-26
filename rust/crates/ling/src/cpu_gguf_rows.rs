//! GGUF CPU projection over the shared affine reader, with the existing
//! eight-lane F32 sum order.
//!
//! Port of `zig/src/families/ling/cpu_gguf_rows.zig` (126 lines), including
//! its host tests (`cpu_gguf_rows_test.zig`, 116 lines).

use tensorfold_core::gguf as g;
use tensorfold_core::gguf::TensorKind;

use crate::cpu_gguf_q4k;
use crate::cpu_gguf_q6k_q50;
use crate::cpu_rows as rows;

/// Every refusal of the Ling GGUF CPU reader and CPU forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedLingGgufQuant,
    UnsupportedLingGgufValueView,
    UnsupportedLingGgufSmallType,
    UnsupportedLingGgufArchitecture,
    UnsupportedLingGgufGeometry,
    UnsupportedLingGgufClamp,
    BadLingGgufBlock,
    BadLingGgufMatrix,
    BadLingGgufTensorShape,
    BadLingGgufValueShape,
    BadLingGgufExpert,
    BadLingGgufRow,
    BadLingGgufDecay,
    BadLingGgufMetadata,
    BadLingGgufToken,
    BadLingGgufContainer,
    MissingLingGgufMetadata,
    MissingLingGgufTensor,
    MissingLingGgufEos,
    UnexpectedLingGgufTensor,
    InvalidToken,
    NonFiniteQuantScale,
    MetadataTypeMismatch,
    CpuThreadCount,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedLingGgufQuant => "UnsupportedLingGgufQuant",
            Error::UnsupportedLingGgufValueView => "UnsupportedLingGgufValueView",
            Error::UnsupportedLingGgufSmallType => "UnsupportedLingGgufSmallType",
            Error::UnsupportedLingGgufArchitecture => "UnsupportedLingGgufArchitecture",
            Error::UnsupportedLingGgufGeometry => "UnsupportedLingGgufGeometry",
            Error::UnsupportedLingGgufClamp => "UnsupportedLingGgufClamp",
            Error::BadLingGgufBlock => "BadLingGgufBlock",
            Error::BadLingGgufMatrix => "BadLingGgufMatrix",
            Error::BadLingGgufTensorShape => "BadLingGgufTensorShape",
            Error::BadLingGgufValueShape => "BadLingGgufValueShape",
            Error::BadLingGgufExpert => "BadLingGgufExpert",
            Error::BadLingGgufRow => "BadLingGgufRow",
            Error::BadLingGgufDecay => "BadLingGgufDecay",
            Error::BadLingGgufMetadata => "BadLingGgufMetadata",
            Error::BadLingGgufToken => "BadLingGgufToken",
            Error::BadLingGgufContainer => "BadLingGgufContainer",
            Error::MissingLingGgufMetadata => "MissingLingGgufMetadata",
            Error::MissingLingGgufTensor => "MissingLingGgufTensor",
            Error::MissingLingGgufEos => "MissingLingGgufEos",
            Error::UnexpectedLingGgufTensor => "UnexpectedLingGgufTensor",
            Error::InvalidToken => "InvalidToken",
            Error::NonFiniteQuantScale => "NonFiniteQuantScale",
            Error::MetadataTypeMismatch => "MetadataTypeMismatch",
            Error::CpuThreadCount => "CpuThreadCount",
        })
    }
}

impl std::error::Error for Error {}

impl From<g::affine::Error> for Error {
    fn from(e: g::affine::Error) -> Self {
        match e {
            g::affine::Error::InvalidBlockLength => Error::BadLingGgufBlock,
            g::affine::Error::NonFiniteQuantScale => Error::NonFiniteQuantScale,
            _ => Error::BadLingGgufBlock,
        }
    }
}

impl From<g::views::Error> for Error {
    fn from(_: g::views::Error) -> Self {
        Error::BadLingGgufMetadata
    }
}

/// Upstream: `cpu_gguf_rows.zig:9  pub fn supported`.
///
/// # Errors
/// [`Error::UnsupportedLingGgufQuant`] for any kind but Q4_K, Q6_K and Q5_0.
pub fn supported(kind: TensorKind) -> Result<(), Error> {
    match kind {
        TensorKind::Q4K | TensorKind::Q6K | TensorKind::Q5_0 => Ok(()),
        _ => Err(Error::UnsupportedLingGgufQuant),
    }
}

/// Upstream: `cpu_gguf_rows.zig:16  pub fn decodeBlock`.
///
/// # Errors
/// The affine decoder's refusal mapped to the Ling names.
pub fn decode_block(kind: TensorKind, src: &[u8], output: &mut [f32]) -> Result<(), Error> {
    match kind {
        TensorKind::Q4K | TensorKind::Q6K | TensorKind::Q5_0 => {
            g::affine::decode_block(kind, src, output).map_err(Error::from)
        }
        _ => Err(Error::UnsupportedLingGgufQuant),
    }
}

/// Upstream: `cpu_gguf_rows.zig:27  pub fn decodeTensor`.
///
/// # Errors
/// Shape, length, supported-kind and block-decode refusals.
pub fn decode_tensor(t: &g::Tensor<'_>, output: &mut [f32]) -> Result<(), Error> {
    let mut elements: usize = 1;
    for &raw_dim in t.shape.iter().take(t.rank as usize) {
        let dim = usize::try_from(raw_dim).map_err(|_| Error::BadLingGgufMatrix)?;
        elements = elements
            .checked_mul(dim)
            .ok_or(Error::BadLingGgufMatrix)?;
    }
    if elements != output.len() {
        return Err(Error::BadLingGgufMatrix);
    }
    if t.kind == TensorKind::F32 {
        if t.bytes.len() != elements.checked_mul(4).ok_or(Error::BadLingGgufMatrix)? {
            return Err(Error::BadLingGgufMatrix);
        }
        for (i, v) in output.iter_mut().enumerate() {
            *v = f32::from_le_bytes(t.bytes[i * 4..][..4].try_into().expect("four bytes"));
        }
        return Ok(());
    }
    supported(t.kind)?;
    let b = t.kind.block();
    if elements % b.values != 0
        || t.bytes.len()
            != (elements / b.values)
                .checked_mul(b.bytes)
                .ok_or(Error::BadLingGgufMatrix)?
    {
        return Err(Error::BadLingGgufMatrix);
    }
    g::affine::validate(t.kind, t.bytes).map_err(|_| Error::NonFiniteQuantScale)?;
    for i in 0..elements / b.values {
        decode_block(
            t.kind,
            &t.bytes[i * b.bytes..][..b.bytes],
            &mut output[i * b.values..][..b.values],
        )?;
    }
    Ok(())
}

/// The shared quantized row projection for Q4_K, Q6_K and Q5_0: each block
/// is decoded once and accumulated with the same scalar multiply-add order as
/// [`crate::cpu_rows::project`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_quant_range(
    kind: TensorKind,
    bytes: &[u8],
    input: &[f32],
    output: &mut [f32],
    count: usize,
    width: usize,
    n: usize,
    rounded: bool,
    lo: usize,
    hi: usize,
) -> Result<(), Error> {
    let block = kind.block();
    let blocks_per_row = width / block.values;
    let mut accs = vec![0f32; count];
    for row in lo..hi {
        accs.fill(0.0);
        for b in 0..blocks_per_row {
            let start = (row * blocks_per_row + b) * block.bytes;
            let mut values = vec![0f32; block.values];
            decode_block(kind, &bytes[start..][..block.bytes], &mut values)?;
            for (r, acc) in accs.iter_mut().enumerate() {
                let xb = r * width + b * block.values;
                for (i, &w) in values.iter().enumerate() {
                    *acc += input[xb + i] * w;
                }
            }
        }
        for (r, &acc) in accs.iter().enumerate() {
            output[r * n + row] = if rounded { rows::round(acc) } else { acc };
        }
    }
    Ok(())
}

/// Upstream: `cpu_gguf_rows.zig:43  pub fn projectReference`.
///
/// # Errors
/// Matrix shape, quant support and block validation refusals.
pub fn project_reference(
    t: &g::Tensor<'_>,
    input: &[f32],
    output: &mut [f32],
    count: usize,
    rounded: bool,
) -> Result<(), Error> {
    if t.rank != 2 || count == 0 {
        return Err(Error::BadLingGgufMatrix);
    }
    let width = usize::try_from(t.shape[0]).map_err(|_| Error::BadLingGgufMatrix)?;
    let n = usize::try_from(t.shape[1]).map_err(|_| Error::BadLingGgufMatrix)?;
    if input.len() != count.checked_mul(width).ok_or(Error::BadLingGgufMatrix)?
        || output.len() != count.checked_mul(n).ok_or(Error::BadLingGgufMatrix)?
    {
        return Err(Error::BadLingGgufMatrix);
    }
    if t.kind == TensorKind::F32 {
        let dense = rows::Tensor {
            dtype: rows::DType::F32,
            rank: 2,
            shape: [n, width, 1, 1, 1],
            bytes: t.bytes,
        };
        return rows::project(&dense, input, output, count, width, n, rounded)
            .map_err(|_| Error::BadLingGgufMatrix);
    }
    supported(t.kind)?;
    let block = t.kind.block();
    if width == 0
        || n == 0
        || width % block.values != 0
        || t.bytes.len()
            != n.checked_mul(
                (width / block.values)
                    .checked_mul(block.bytes)
                    .ok_or(Error::BadLingGgufMatrix)?,
            )
            .ok_or(Error::BadLingGgufMatrix)?
    {
        return Err(Error::BadLingGgufMatrix);
    }
    g::affine::validate(t.kind, t.bytes).map_err(|_| Error::NonFiniteQuantScale)?;
    project_quant_range(t.kind, t.bytes, input, output, count, width, n, rounded, 0, n)
}

/// Upstream: `cpu_gguf_rows.zig:78  pub fn dispatchRange`.
///
/// # Errors
/// The quant kernel's refusals (validated callers never see one).
#[allow(clippy::too_many_arguments)]
pub fn dispatch_range(
    kind: TensorKind,
    bytes: &[u8],
    input: &[f32],
    output: &mut [f32],
    count: usize,
    width: usize,
    n: usize,
    rounded: bool,
    lo: usize,
    hi: usize,
) -> Result<(), Error> {
    match kind {
        TensorKind::Q4K => cpu_gguf_q4k::project_q4k_range(
            bytes, input, output, count, width, n, rounded, lo, hi,
        ),
        TensorKind::Q6K => cpu_gguf_q6k_q50::project_q6k_range(
            bytes, input, output, count, width, n, rounded, lo, hi,
        ),
        TensorKind::Q5_0 => cpu_gguf_q6k_q50::project_q50_range(
            bytes, input, output, count, width, n, rounded, lo, hi,
        ),
        _ => Err(Error::UnsupportedLingGgufQuant),
    }
}

/// Split output rows only: every row preserves the exact eight-lane
/// FMA/reduction order at every thread count. The port keeps the split
/// sequential: the rows are independent, so the bytes are identical.
///
/// Upstream: `cpu_gguf_rows.zig:86  pub fn projectValidatedOn`.
///
/// # Errors
/// The thread count, matrix shape, quant support and validation refusals.
#[allow(clippy::too_many_arguments)]
pub fn project_validated_on(
    t: &g::Tensor<'_>,
    input: &[f32],
    output: &mut [f32],
    count: usize,
    rounded: bool,
    threads: usize,
) -> Result<(), Error> {
    if threads == 0 || threads > 8 {
        return Err(Error::CpuThreadCount);
    }
    if t.rank != 2 || count == 0 {
        return Err(Error::BadLingGgufMatrix);
    }
    let width = usize::try_from(t.shape[0]).map_err(|_| Error::BadLingGgufMatrix)?;
    let n = usize::try_from(t.shape[1]).map_err(|_| Error::BadLingGgufMatrix)?;
    if input.len() != count.checked_mul(width).ok_or(Error::BadLingGgufMatrix)?
        || output.len() != count.checked_mul(n).ok_or(Error::BadLingGgufMatrix)?
    {
        return Err(Error::BadLingGgufMatrix);
    }
    if t.kind == TensorKind::F32 {
        let dense = rows::Tensor {
            dtype: rows::DType::F32,
            rank: 2,
            shape: [n, width, 1, 1, 1],
            bytes: t.bytes,
        };
        return rows::project_on(&dense, input, output, count, width, n, rounded, threads)
            .map_err(|_| Error::BadLingGgufMatrix);
    }
    supported(t.kind)?;
    let block = t.kind.block();
    if width == 0
        || n == 0
        || width % block.values != 0
        || t.bytes.len()
            != n.checked_mul(
                (width / block.values)
                    .checked_mul(block.bytes)
                    .ok_or(Error::BadLingGgufMatrix)?,
            )
            .ok_or(Error::BadLingGgufMatrix)?
    {
        return Err(Error::BadLingGgufMatrix);
    }
    let _active = threads.min(n);
    dispatch_range(t.kind, t.bytes, input, output, count, width, n, rounded, 0, n)
}

/// Upstream: `cpu_gguf_rows.zig:108  pub fn projectOn`.
///
/// # Errors
/// The thread count, matrix shape, quant support and validation refusals.
pub fn project_on(
    t: &g::Tensor<'_>,
    input: &[f32],
    output: &mut [f32],
    count: usize,
    rounded: bool,
    threads: usize,
) -> Result<(), Error> {
    if t.kind != TensorKind::F32 {
        supported(t.kind)?;
        if t.rank != 2 || count == 0 {
            return Err(Error::BadLingGgufMatrix);
        }
        let width = usize::try_from(t.shape[0]).map_err(|_| Error::BadLingGgufMatrix)?;
        let n = usize::try_from(t.shape[1]).map_err(|_| Error::BadLingGgufMatrix)?;
        let block = t.kind.block();
        if width == 0
            || n == 0
            || width % block.values != 0
            || t.bytes.len()
                != n.checked_mul(
                    (width / block.values)
                        .checked_mul(block.bytes)
                        .ok_or(Error::BadLingGgufMatrix)?,
                )
                .ok_or(Error::BadLingGgufMatrix)?
        {
            return Err(Error::BadLingGgufMatrix);
        }
        g::affine::validate(t.kind, t.bytes).map_err(|_| Error::NonFiniteQuantScale)?;
    }
    project_validated_on(t, input, output, count, rounded, threads)
}

/// Upstream: `cpu_gguf_rows.zig:123  pub fn project`.
///
/// # Errors
/// As [`project_on`].
pub fn project(
    t: &g::Tensor<'_>,
    input: &[f32],
    output: &mut [f32],
    count: usize,
    rounded: bool,
) -> Result<(), Error> {
    project_on(t, input, output, count, rounded, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::gguf_repack_ref as reference;

    /// Mirrors `cpu_gguf_rows_test.zig:15  test "GGUF block values match the independent FP64 source definition, including centered signed zeros"`.
    #[test]
    fn gguf_block_values_match_the_independent_fp64_source_definition() {
        for kind in [TensorKind::Q4K, TensorKind::Q6K, TensorKind::Q5_0] {
            let block = kind.block();
            for scale in [0u16, 0x8000, 0x3c00, 0xbc00, 0x0400, 0x7bff] {
                let mut bytes = [0u8; 210];
                for (i, v) in bytes.iter_mut().enumerate() {
                    *v = ((i * 13 + 7) % 256) as u8;
                }
                let at = if kind == TensorKind::Q6K { 208 } else { 0 };
                bytes[at..at + 2].copy_from_slice(&scale.to_le_bytes());
                if kind == TensorKind::Q4K {
                    bytes[2..4].copy_from_slice(&0x3400u16.to_le_bytes());
                }
                let mut values = [0f32; 256];
                decode_block(kind, &bytes[..block.bytes], &mut values[..block.values]).unwrap();
                for (i, &value) in values[..block.values].iter().enumerate() {
                    let expected = reference::value(kind, &bytes[..block.bytes], i).unwrap() as f32;
                    assert_eq!(expected.to_bits(), value.to_bits(), "{kind:?} {i}");
                }
            }
        }
    }

    /// Mirrors `cpu_gguf_rows_test.zig:34  test "GGUF projections equal expanded source weights and reject bad scales before writing"`.
    #[test]
    fn gguf_projections_equal_expanded_source_weights_and_reject_bad_scales() {
        for kind in [TensorKind::Q4K, TensorKind::Q6K, TensorKind::Q5_0] {
            let block = kind.block();
            let mut storage = [0u8; 3 * 8 * 210];
            let len = 3 * (256 / block.values) * block.bytes;
            let bytes = &mut storage[..len];
            for (i, v) in bytes.iter_mut().enumerate() {
                *v = ((i * 17 + 11) % 256) as u8;
            }
            let mut weights = [0f32; 3 * 256];
            for b in 0..bytes.len() / block.bytes {
                let part = &mut bytes[b * block.bytes..][..block.bytes];
                let at = if kind == TensorKind::Q6K { 208 } else { 0 };
                let scale: u16 = if b % 2 == 0 { 0x3c00 } else { 0xbc00 };
                part[at..at + 2].copy_from_slice(&scale.to_le_bytes());
                if kind == TensorKind::Q4K {
                    part[2..4].copy_from_slice(&0x3400u16.to_le_bytes());
                }
                for i in 0..block.values {
                    weights[b * block.values + i] =
                        reference::value(kind, &bytes[b * block.bytes..][..block.bytes], i)
                            .unwrap() as f32;
                }
            }
            let mut input = [0f32; 9 * 256];
            for (i, v) in input.iter_mut().enumerate() {
                *v = ((i % 17) as i32 - 8) as f32 / 16.0;
            }
            input[0] = -0.0;
            let t = g::Tensor {
                name: b"matrix",
                kind,
                rank: 2,
                shape: [256, 3, 1, 1],
                offset: 0,
                len: bytes.len(),
                bytes,
            };
            let weight_bytes: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
            for rounded in [true, false] {
                for count in [1usize, 2, 8, 9] {
                    let mut expected = [0f32; 27];
                    let mut actual = [0f32; 27];
                    let x = &input[..count * 256];
                    let want = &mut expected[..count * 3];
                    let got = &mut actual[..count * 3];
                    rows::project(
                        &rows::Tensor {
                            dtype: rows::DType::F32,
                            rank: 2,
                            shape: [3, 256, 1, 1, 1],
                            bytes: &weight_bytes,
                        },
                        x,
                        want,
                        count,
                        256,
                        3,
                        rounded,
                    )
                    .unwrap();
                    project(&t, x, got, count, rounded).unwrap();
                    let want_bytes: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let got_bytes: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
                    assert_eq!(want_bytes, got_bytes);
                }
            }
            let scale_at = len - block.bytes + if kind == TensorKind::Q6K { 208 } else { 0 };
            bytes[scale_at..scale_at + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
            let t_bad = g::Tensor {
                name: b"matrix",
                kind,
                rank: 2,
                shape: [256, 3, 1, 1],
                offset: 0,
                len: bytes.len(),
                bytes,
            };
            let mut unchanged = [1234f32; 6];
            assert_eq!(
                Err(Error::NonFiniteQuantScale),
                project(&t_bad, &input[..2 * 256], &mut unchanged, 2, true)
            );
            for v in unchanged {
                assert_eq!(1234.0, v);
            }
        }
    }

    /// Mirrors `cpu_gguf_rows_test.zig:67  test "selected GGUF embedding row decodes without using the adjacent row"`.
    #[test]
    fn selected_gguf_embedding_row_decodes_without_using_adjacent_row() {
        use crate::cpu_gguf_views as views;
        let mut bytes = [0u8; 2 * 144];
        for (i, v) in bytes.iter_mut().enumerate() {
            *v = ((i * 11 + 5) % 256) as u8;
        }
        for row in 0..2 {
            let scale: u16 = if row == 0 { 0x3c00 } else { 0xbc00 };
            bytes[row * 144..row * 144 + 2].copy_from_slice(&scale.to_le_bytes());
            bytes[row * 144 + 2..row * 144 + 4].copy_from_slice(&0x3400u16.to_le_bytes());
        }
        let t = g::Tensor {
            name: b"embedding",
            kind: TensorKind::Q4K,
            rank: 2,
            shape: [256, 2, 1, 1],
            offset: 0,
            len: bytes.len(),
            bytes: &bytes,
        };
        let one = views::row(t, 1).unwrap();
        let mut values = [0f32; 256];
        decode_tensor(&one, &mut values).unwrap();
        for (i, &v) in values.iter().enumerate() {
            let expected = reference::value(TensorKind::Q4K, &bytes[144..], i).unwrap() as f32;
            assert_eq!(expected.to_bits(), v.to_bits());
        }
        assert_eq!(Err(Error::BadLingGgufRow), views::row(t, 2));
    }

    /// Mirrors `cpu_gguf_rows_test.zig:86  test "multi-threaded GGUF projections match scalar reference bit-for-bit across 1..8 threads"`.
    #[test]
    fn multithreaded_gguf_projections_match_scalar_reference_bit_for_bit() {
        for kind in [TensorKind::Q4K, TensorKind::Q6K, TensorKind::Q5_0] {
            let block = kind.block();
            let width = 256usize;
            let n = 13usize;
            let mut storage = [0u8; 13 * 8 * 210];
            let len = n * (width / block.values) * block.bytes;
            let bytes = &mut storage[..len];
            for (i, v) in bytes.iter_mut().enumerate() {
                *v = ((i * 23 + 19) % 256) as u8;
            }
            for b in 0..bytes.len() / block.bytes {
                let part = &mut bytes[b * block.bytes..][..block.bytes];
                let at = if kind == TensorKind::Q6K { 208 } else { 0 };
                let scale: u16 = match b % 3 {
                    0 => 0x3c00,
                    1 => 0xbc00,
                    _ => 0x8000,
                };
                part[at..at + 2].copy_from_slice(&scale.to_le_bytes());
                if kind == TensorKind::Q4K {
                    part[2..4].copy_from_slice(&0x3400u16.to_le_bytes());
                }
            }
            let mut input = [0f32; 2 * 256];
            for (i, v) in input.iter_mut().enumerate() {
                *v = ((i % 19) as i32 - 9) as f32 / 11.0;
            }
            let t = g::Tensor {
                name: b"mt",
                kind,
                rank: 2,
                shape: [width as u64, n as u64, 1, 1],
                offset: 0,
                len: bytes.len(),
                bytes,
            };
            for count in [1usize, 2] {
                let mut expected = [0f32; 2 * 13];
                let mut actual = [0f32; 2 * 13];
                project_reference(
                    &t,
                    &input[..count * width],
                    &mut expected[..count * n],
                    count,
                    true,
                )
                .unwrap();
                for threads in [1usize, 2, 4, 8] {
                    project_on(
                        &t,
                        &input[..count * width],
                        &mut actual[..count * n],
                        count,
                        true,
                        threads,
                    )
                    .unwrap();
                    let exp: Vec<u8> = expected[..count * n]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    let got: Vec<u8> = actual[..count * n]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    assert_eq!(exp, got, "{kind:?} count {count} threads {threads}");
                }
            }
        }
    }
}

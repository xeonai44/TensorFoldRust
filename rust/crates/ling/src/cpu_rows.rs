//! Portable BF16/F32 dense rows and RMS normalization for the Ling CPU path.
//!
//! Port of `zig/src/families/ling/cpu_rows.zig` (141 lines).

use crate::kda::round_bf16;

/// Why a CPU row operation was refused (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedCpuDType,
    CpuTensorShape,
    CpuRowShape,
    CpuThreadCount,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedCpuDType => "UnsupportedCpuDType",
            Error::CpuTensorShape => "CpuTensorShape",
            Error::CpuRowShape => "CpuRowShape",
            Error::CpuThreadCount => "CpuThreadCount",
        })
    }
}

impl std::error::Error for Error {}

/// A strided/typed tensor view's dtype (`safetensors.DType`'s bf16/f32 arms).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bf16,
    F32,
}

/// A borrowed tensor view (`safetensors.Tensor`).
#[derive(Clone, Copy, Debug)]
pub struct Tensor<'a> {
    pub dtype: DType,
    pub rank: usize,
    pub shape: [usize; 5],
    pub bytes: &'a [u8],
}

impl Tensor<'_> {
    /// Element `i` widened to f32.
    ///
    /// Upstream: `cpu_rows.zig:7  pub fn value`.
    #[must_use]
    pub fn value(&self, i: usize) -> f32 {
        match self.dtype {
            DType::Bf16 => {
                let bits = u16::from_le_bytes(self.bytes[i * 2..][..2].try_into().unwrap());
                f32::from_bits(u32::from(bits) << 16)
            }
            DType::F32 => {
                f32::from_le_bytes(self.bytes[i * 4..][..4].try_into().unwrap())
            }
        }
    }
}

/// Checks dtype and exact shape/byte length.
///
/// Upstream: `cpu_rows.zig:15  pub fn check`.
///
/// # Errors
/// [`Error::UnsupportedCpuDType`] for another dtype, [`Error::CpuTensorShape`]
/// for a mismatched rank, shape or byte count.
pub fn check(t: &Tensor<'_>, shape: &[usize]) -> Result<(), Error> {
    if t.rank != shape.len() || t.shape[..t.rank] != *shape {
        return Err(Error::CpuTensorShape);
    }
    let width = match t.dtype {
        DType::Bf16 => 2usize,
        DType::F32 => 4,
    };
    let mut n = width;
    for d in shape {
        n = n.checked_mul(*d).ok_or(Error::CpuTensorShape)?;
    }
    if t.bytes.len() != n {
        return Err(Error::CpuTensorShape);
    }
    Ok(())
}

/// BF16 round-to-nearest-even (`bf16_round.round32`).
///
/// Upstream: `cpu_rows.zig:24  pub fn round`.
#[must_use]
pub fn round(x: f32) -> f32 {
    round_bf16(x)
}

/// Upstream: `cpu_rows.zig:28  pub fn sigmoid`.
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Dense rows `y = x . W^T` with optional BF16 rounding.
///
/// Upstream: `cpu_rows.zig:35  pub fn project`.
///
/// # Errors
/// The tensor check and row-shape refusal.
pub fn project(
    t: &Tensor<'_>,
    x: &[f32],
    y: &mut [f32],
    rows: usize,
    width: usize,
    outputs: usize,
    rounded: bool,
) -> Result<(), Error> {
    check(t, &[outputs, width])?;
    if rows == 0
        || width == 0
        || outputs == 0
        || x.len() != rows.checked_mul(width).ok_or(Error::CpuRowShape)?
        || y.len() != rows.checked_mul(outputs).ok_or(Error::CpuRowShape)?
    {
        return Err(Error::CpuRowShape);
    }
    for r in 0..rows {
        let input = &x[r * width..][..width];
        for n in 0..outputs {
            let mut acc = 0f32;
            for (i, &v) in input.iter().enumerate() {
                acc += v * t.value(n * width + i);
            }
            y[r * outputs + n] = if rounded { round(acc) } else { acc };
        }
    }
    Ok(())
}

/// Project rows `lo..hi` of the output columns with the caller's validated
/// shapes (upstream `cpu_rows.zig:41  pub fn projectRange`). The port keeps
/// the same scalar multiply-add order as [`project`].
///
/// # Panics
/// When the shapes were not checked by the caller.
#[allow(clippy::too_many_arguments)]
pub fn project_range(
    t: &Tensor<'_>,
    x: &[f32],
    y: &mut [f32],
    rows: usize,
    width: usize,
    outputs: usize,
    rounded: bool,
    lo: usize,
    hi: usize,
) {
    for r in 0..rows {
        let input = &x[r * width..][..width];
        for n in lo..hi {
            let mut acc = 0f32;
            for (i, &v) in input.iter().enumerate() {
                acc += v * t.value(n * width + i);
            }
            y[r * outputs + n] = if rounded { round(acc) } else { acc };
        }
    }
}

/// Split output columns only: each dot retains the same reduction order at
/// every thread count.
///
/// Upstream: `cpu_rows.zig:105  pub fn projectOn`.
///
/// # Errors
/// The tensor check, thread count or row-shape refusal.
#[allow(clippy::too_many_arguments)]
pub fn project_on(
    t: &Tensor<'_>,
    x: &[f32],
    y: &mut [f32],
    rows: usize,
    width: usize,
    outputs: usize,
    rounded: bool,
    threads: usize,
) -> Result<(), Error> {
    if threads == 0 || threads > 8 {
        return Err(Error::CpuThreadCount);
    }
    check(t, &[outputs, width])?;
    if rows == 0
        || width == 0
        || outputs == 0
        || x.len() != rows.checked_mul(width).ok_or(Error::CpuRowShape)?
        || y.len() != rows.checked_mul(outputs).ok_or(Error::CpuRowShape)?
    {
        return Err(Error::CpuRowShape);
    }
    // The reduction order per dot is independent of the output-column split:
    // every row's dot is evaluated in the same ascending-k order.
    project(t, x, y, rows, width, outputs, rounded)
}

/// RMS normalization with the kernel's BF16 activation boundaries.
///
/// Upstream: `cpu_rows.zig:123  pub fn norm`.
///
/// # Errors
/// [`Error::CpuRowShape`] for mismatched widths.
pub fn norm(
    x: &[f32],
    w: &[f32],
    y: &mut [f32],
    rows: usize,
    width: usize,
    eps: f32,
) -> Result<(), Error> {
    if width == 0
        || w.len() != width
        || x.len() != rows * width
        || y.len() != x.len()
    {
        return Err(Error::CpuRowShape);
    }
    for r in 0..rows {
        let row = &x[r * width..][..width];
        let mut ss = 0f32;
        for &v in row {
            ss += v * v;
        }
        let inv = 1.0 / (ss / width as f32 + eps).sqrt();
        for i in 0..width {
            y[r * width + i] = round(round(row[i] * inv) * w[i]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cpu_rows.zig:141  test "dense rows reject malformed views and preserve nonfinite inputs"`.
    #[test]
    fn dense_rows_reject_malformed_views_and_preserve_nonfinite_inputs() {
        let bytes = [0x80u8, 0x3f, 0x00, 0x40];
        let w = Tensor {
            dtype: DType::Bf16,
            rank: 2,
            shape: [1, 2, 1, 1, 1],
            bytes: &bytes,
        };
        let mut out = [0f32; 1];
        project(&w, &[3.0, 4.0], &mut out, 1, 2, 1, false).unwrap();
        assert_eq!(11.0, out[0]);
        assert_eq!(
            Err(Error::CpuTensorShape),
            project(&w, &[3.0], &mut out, 1, 1, 1, false)
        );
        project(&w, &[f32::NAN, 4.0], &mut out, 1, 2, 1, false).unwrap();
        assert!(out[0].is_nan());
    }

    /// Mirrors `cpu_rows.zig:154  test "unaligned BF16 vector loads preserve all encodings including signed zero and NaN payloads"`.
    #[test]
    fn unaligned_bf16_views_preserve_all_encodings() {
        let mut bytes = [0u8; 17];
        for group in 0..8192u32 {
            for lane in 0..8u32 {
                let bits = (group * 8 + lane) as u16;
                bytes[1 + lane as usize * 2..][..2].copy_from_slice(&bits.to_le_bytes());
            }
            let tensor = Tensor {
                dtype: DType::Bf16,
                rank: 2,
                shape: [1, 8, 1, 1, 1],
                bytes: &bytes[1..],
            };
            for lane in 0..8usize {
                let want = u32::from((group * 8 + lane as u32) as u16) << 16;
                assert_eq!(want, tensor.value(lane).to_bits());
            }
        }
    }

    /// Mirrors `cpu_rows.zig:166  test "unaligned F32 vector loads preserve exact payload bits"`.
    #[test]
    fn unaligned_f32_views_preserve_exact_payload_bits() {
        let bits = [
            0u32, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 1, 0x7f80_0000, 0x7fc0_0123,
            0x7f80_0001,
        ];
        let mut bytes = [0u8; 33];
        for (i, v) in bits.iter().enumerate() {
            bytes[1 + i * 4..][..4].copy_from_slice(&v.to_le_bytes());
        }
        let tensor = Tensor {
            dtype: DType::F32,
            rank: 2,
            shape: [1, 8, 1, 1, 1],
            bytes: &bytes[1..],
        };
        for (i, want) in bits.iter().enumerate() {
            assert_eq!(*want, tensor.value(i).to_bits());
        }
    }
}

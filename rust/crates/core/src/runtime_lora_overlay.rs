//! Owned rank-two factors and allocation-free host evaluation of
//! y += (x A) B * alpha/r.
//!
//! Port of `zig/src/core/runtime_lora_overlay.zig` (66 lines).

use crate::lora_merge::{parse_adapter_key, AdapterKey};
use crate::lora_quant;
use crate::runtime_lora::Error;
use crate::runtime_lora_target::Storage;
use tensorfold_safetensors::{DType, Tensor};

/// One module's detached, owned LoRA factors.
///
/// Upstream: `runtime_lora_overlay.zig:7  pub const Overlay`.
#[derive(Clone, Debug, PartialEq)]
pub struct Overlay {
    pub module: String,
    pub n: usize,
    pub k: usize,
    pub rank: usize,
    pub scale: f64,
    pub storage: Storage,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl Overlay {
    fn check(
        &self,
        x: &[f64],
        x_stride: usize,
        y: &[f64],
        y_stride: usize,
        rows: usize,
        work: &[f64],
    ) -> Result<(), Error> {
        if rows == 0 {
            return Ok(());
        }
        if x_stride < self.k || y_stride < self.n {
            return Err(Error::InvalidBatchStride);
        }
        let x_offset = (rows - 1)
            .checked_mul(x_stride)
            .ok_or(Error::InvalidBatchStorage)?;
        let y_offset = (rows - 1)
            .checked_mul(y_stride)
            .ok_or(Error::InvalidBatchStorage)?;
        let x_span = x_offset
            .checked_add(self.k)
            .ok_or(Error::InvalidBatchStorage)?;
        let y_span = y_offset
            .checked_add(self.n)
            .ok_or(Error::InvalidBatchStorage)?;
        let work_len = rows
            .checked_mul(self.rank)
            .ok_or(Error::InvalidBatchStorage)?;
        if x.len() < x_span || y.len() < y_span || work.len() < work_len {
            return Err(Error::InvalidBatchStorage);
        }
        Ok(())
    }

    /// `y += (x A) B * scale` over `rows` row-major rows.
    ///
    /// Upstream: `runtime_lora_overlay.zig:28  pub fn apply`.
    ///
    /// # Errors
    /// [`Error::InvalidBatchStride`] or [`Error::InvalidBatchStorage`] for
    /// incompatible batch geometry.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        x: &[f64],
        x_stride: usize,
        y: &mut [f64],
        y_stride: usize,
        rows: usize,
        work: &mut [f64],
    ) -> Result<(), Error> {
        self.check(x, x_stride, y, y_stride, rows, work)?;
        if self.scale == 0.0 {
            return Ok(());
        }
        for row in 0..rows {
            let input = &x[row * x_stride..row * x_stride + self.k];
            let latent_start = row * self.rank;
            let latent = &mut work[latent_start..latent_start + self.rank];
            for (j, sum) in latent.iter_mut().enumerate() {
                let factors = &self.a[j * self.k..(j + 1) * self.k];
                let mut acc = 0.0f64;
                for (value, factor) in input.iter().zip(factors) {
                    acc += value * f64::from(*factor);
                }
                *sum = acc;
            }
            let output_start = row * y_stride;
            let output = &mut y[output_start..output_start + self.n];
            for (column, value) in output.iter_mut().enumerate() {
                let factors = &self.b[column * self.rank..(column + 1) * self.rank];
                let mut sum = 0.0f64;
                for (left, factor) in latent.iter().zip(factors) {
                    sum += left * f64::from(*factor);
                }
                let delta = sum * self.scale;
                if delta != 0.0 {
                    *value += delta;
                }
            }
        }
        Ok(())
    }
}

/// The factor is a rank-two tensor of `rows x columns` in f32, bf16 or
/// f16 whose payload fills its shape.
///
/// Upstream: `runtime_lora_overlay.zig:49  pub fn validateFactor`.
///
/// # Errors
/// [`Error::MismatchedTensorShape`] or [`Error::UnsupportedAdapterDType`].
pub fn validate_factor(t: &Tensor<'_>, rows: usize, columns: usize) -> Result<(), Error> {
    if t.rank() != 2 || t.dim(0) != rows || t.dim(1) != columns {
        return Err(Error::MismatchedTensorShape);
    }
    if t.dtype != DType::F32 && t.dtype != DType::BF16 && t.dtype != DType::F16 {
        return Err(Error::UnsupportedAdapterDType);
    }
    let count = rows
        .checked_mul(columns)
        .ok_or(Error::MismatchedTensorShape)?;
    let bytes = count
        .checked_mul(t.dtype.size())
        .ok_or(Error::MismatchedTensorShape)?;
    if t.data.len() != bytes {
        return Err(Error::MismatchedTensorShape);
    }
    Ok(())
}

/// Converts a validated factor to finite f32 values.
///
/// Upstream: `runtime_lora_overlay.zig:57  pub fn convertFactor`.
///
/// # Errors
/// [`Error::MismatchedTensorShape`], [`Error::UnsupportedAdapterDType`] or
/// [`Error::NonFiniteAdapter`].
pub fn convert_factor(
    t: &Tensor<'_>,
    rows: usize,
    columns: usize,
    out: &mut [f32],
) -> Result<(), Error> {
    validate_factor(t, rows, columns)?;
    if rows.checked_mul(columns) != Some(out.len()) {
        return Err(Error::MismatchedTensorShape);
    }
    lora_quant::to_f32(t.dtype, t.data, out).map_err(|e| match e {
        lora_quant::Error::UnsupportedDType => Error::UnsupportedAdapterDType,
        lora_quant::Error::BadLength => Error::MismatchedTensorShape,
        lora_quant::Error::BadGroup => Error::MismatchedTensorShape,
    })?;
    for value in out.iter() {
        if !value.is_finite() {
            return Err(Error::NonFiniteAdapter);
        }
    }
    Ok(())
}

/// Upstream: `runtime_lora_overlay.zig:64  pub fn parseName`.
pub fn parse_name(name: &str) -> Option<AdapterKey<'_>> {
    parse_adapter_key(name)
}

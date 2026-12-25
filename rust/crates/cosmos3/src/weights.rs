//! Checked projector binding; callers supply checkpoint names rather than an
//! unverified family namespace.
//!
//! Port of `zig/src/families/cosmos3/weights.zig` (61 lines). Upstream's
//! `st.Tensor` view is a local borrowed [`Tensor`]; `source.get` is the
//! [`Source`] trait.

use crate::config::Config;
use tensorfold_safetensors::DType;

/// Why a tensor or source was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TensorShape,
    TensorDtype,
    NonFiniteWeight,
    TensorNames,
    MissingTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::TensorShape => "TensorShape",
            Error::TensorDtype => "TensorDtype",
            Error::NonFiniteWeight => "NonFiniteWeight",
            Error::TensorNames => "TensorNames",
            Error::MissingTensor => "MissingTensor",
        })
    }
}

impl std::error::Error for Error {}

/// A borrowed tensor view (upstream `safetensors.Tensor`'s fields).
#[derive(Clone, Copy, Debug)]
pub struct Tensor<'a> {
    pub dtype: DType,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

#[derive(Clone, Copy, Debug)]
pub struct Names {
    pub norm_weight: &'static str,
    pub norm_bias: &'static str,
    pub projection: &'static str,
    pub bias: &'static str,
}

/// A checkpoint-like source; the test and future loaders implement it.
pub trait Source {
    fn get(&self, name: &str) -> Option<Tensor<'_>>;
}

/// Views borrow their source's backing storage; keep it alive while projecting.
#[derive(Clone, Copy, Debug)]
pub struct Weights<'a> {
    pub norm_weight: Tensor<'a>,
    pub norm_bias: Tensor<'a>,
    pub projection: Tensor<'a>,
    pub bias: Tensor<'a>,
}

impl Weights<'_> {
    /// Upstream: `weights.zig:15  pub fn validate`.
    ///
    /// # Errors
    /// [`Error::TensorShape`], [`Error::TensorDtype`] or
    /// [`Error::NonFiniteWeight`].
    pub fn validate(&self, c: &Config) -> Result<(), Error> {
        let norm = c.norm_width().map_err(|_| Error::TensorShape)?;
        check(&self.norm_weight, &[norm])?;
        check(&self.norm_bias, &[norm])?;
        let merged = c.merged_width().map_err(|_| Error::TensorShape)?;
        check(&self.projection, &[c.text.hidden, merged])?;
        check(&self.bias, &[c.text.hidden])?;
        Ok(())
    }
}

fn f16_to_f64(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x3ff;
    if exp == 0 {
        if frac == 0 {
            return sign * 0.0;
        }
        return sign * f64::from(frac) * 2f64.powi(-24);
    }
    if exp == 0x1f {
        if frac == 0 {
            return sign * f64::INFINITY;
        }
        return f64::NAN;
    }
    sign * (1.0 + f64::from(frac) / 1024.0) * 2f64.powi(i32::from(exp) - 15)
}

/// Upstream: `weights.zig:26  pub fn value`.
///
/// # Panics
/// When the dtype is not one of F64, F32, BF16 or F16 (the callers check the
/// dtype after `validate`).
#[must_use]
pub fn value(tensor: &Tensor<'_>, index: usize) -> f64 {
    match tensor.dtype {
        DType::F64 => f64::from_le_bytes(tensor.bytes[index * 8..][..8].try_into().unwrap()),
        DType::F32 => f64::from(f32::from_le_bytes(
            tensor.bytes[index * 4..][..4].try_into().unwrap(),
        )),
        DType::BF16 => {
            let bits = u16::from_le_bytes(tensor.bytes[index * 2..][..2].try_into().unwrap());
            f64::from(f32::from_bits(u32::from(bits) << 16))
        }
        DType::F16 => {
            let bits = u16::from_le_bytes(tensor.bytes[index * 2..][..2].try_into().unwrap());
            f16_to_f64(bits)
        }
        _ => unreachable!(),
    }
}

fn check(tensor: &Tensor<'_>, shape: &[usize]) -> Result<(), Error> {
    if tensor.shape != shape {
        return Err(Error::TensorShape);
    }
    match tensor.dtype {
        DType::F64 | DType::F32 | DType::BF16 | DType::F16 => {}
        _ => return Err(Error::TensorDtype),
    }
    let mut count: usize = 1;
    for &dim in shape {
        count = count.checked_mul(dim).ok_or(Error::TensorShape)?;
    }
    let bytes = count
        .checked_mul(tensor.dtype.size())
        .ok_or(Error::TensorShape)?;
    if tensor.bytes.len() != bytes {
        return Err(Error::TensorShape);
    }
    for i in 0..count {
        if !value(tensor, i).is_finite() {
            return Err(Error::NonFiniteWeight);
        }
    }
    Ok(())
}

/// Upstream: `weights.zig:48  pub fn load`.
///
/// # Errors
/// The tensor-source or validation refusals.
pub fn load<'a, S: Source + ?Sized>(
    c: &Config,
    source: &'a S,
    names: &Names,
) -> Result<Weights<'a>, Error> {
    c.validate().map_err(|_| Error::TensorShape)?;
    let all = [
        names.norm_weight,
        names.norm_bias,
        names.projection,
        names.bias,
    ];
    for (i, &name) in all.iter().enumerate() {
        if name.is_empty() {
            return Err(Error::TensorNames);
        }
        for &earlier in &all[..i] {
            if name == earlier {
                return Err(Error::TensorNames);
            }
        }
    }
    let result = Weights {
        norm_weight: source.get(names.norm_weight).ok_or(Error::MissingTensor)?,
        norm_bias: source.get(names.norm_bias).ok_or(Error::MissingTensor)?,
        projection: source.get(names.projection).ok_or(Error::MissingTensor)?,
        bias: source.get(names.bias).ok_or(Error::MissingTensor)?,
    };
    result.validate(c)?;
    Ok(result)
}

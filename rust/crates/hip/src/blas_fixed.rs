//! BF16/FP32 hipBLASLt products with one single-row algorithm retained
//! across request widths.
//!
//! Port of `zig/src/hip/blas_fixed.zig` (140 lines): the ABI layouts and the
//! pure shape/alias checks. The dynamic library loading and submits stay with
//! the recorded device walks.

use crate::blas;

/// Upstream: `blas_fixed.zig:7  const Algo`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Algo {
    pub data: [u8; 16],
    pub max_workspace: usize,
}


/// Upstream: `blas_fixed.zig:8  const Result`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Result {
    pub algo: Algo,
    pub workspace: usize,
    pub state: i32,
    pub waves: f32,
    pub reserved: [i32; 4],
}

/// Upstream: `blas_fixed.zig:16  pub const Dimensions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dimensions {
    pub n: usize,
    pub k: usize,
}

/// Upstream: `blas_fixed.zig:10  const Api`'s exact symbol names.
pub const API_SYMBOLS: [&str; 12] = [
    "hipblasLtCreate",
    "hipblasLtDestroy",
    "hipblasLtMatmulDescCreate",
    "hipblasLtMatmulDescDestroy",
    "hipblasLtMatmulDescSetAttribute",
    "hipblasLtMatrixLayoutCreate",
    "hipblasLtMatrixLayoutDestroy",
    "hipblasLtMatrixLayoutSetAttribute",
    "hipblasLtMatmulPreferenceCreate",
    "hipblasLtMatmulPreferenceDestroy",
    "hipblasLtMatmulAlgoGetHeuristic",
    "hipblasLtMatmul",
];

/// Why a fixed hipBLASLt plan cannot be built or run.
///
/// Upstream: `blas_fixed.zig`'s error names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    NoFixedHipblasltAlgorithm,
    HipblasltFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Invalid => "invalid hipBLASLt arguments",
            Error::NoFixedHipblasltAlgorithm => "no fixed hipBLASLt algorithm",
            Error::HipblasltFailed => "hipBLASLt failed",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `blas_fixed.zig:124  fn check`.
pub fn check(status: i32) -> std::result::Result<(), Error> {
    if status != 0 {
        eprintln!("hipBLASLt status {status}");
        return Err(Error::HipblasltFailed);
    }
    Ok(())
}

/// The dimension checks `Fixed.open` makes before loading a library.
///
/// Upstream: `blas_fixed.zig:38  Fixed.open` (its refusal prefix).
pub fn check_dimensions(dimensions: &[Dimensions]) -> std::result::Result<(), Error> {
    if dimensions.is_empty() || dimensions.len() > 8 {
        return Err(Error::Invalid);
    }
    for (i, d) in dimensions.iter().enumerate() {
        blas::Shape::of(1, d.n, d.k).map_err(|_| Error::Invalid)?;
        for previous in &dimensions[..i] {
            if previous.n == d.n && previous.k == d.k {
                return Err(Error::Invalid);
            }
        }
    }
    Ok(())
}

/// Upstream: `blas_fixed.zig:110  fn validate`.
pub fn validate(
    x: u64,
    w: u64,
    y: u64,
    m: usize,
    n: usize,
    k: usize,
) -> std::result::Result<(), Error> {
    if x == 0 || w == 0 || y == 0 || x % 2 != 0 || w % 2 != 0 || y % 2 != 0 {
        return Err(Error::Invalid);
    }
    let xb = (m as u64)
        .checked_mul((k as u64).checked_mul(2).ok_or(Error::Invalid)?)
        .ok_or(Error::Invalid)?;
    let wb = (n as u64)
        .checked_mul((k as u64).checked_mul(2).ok_or(Error::Invalid)?)
        .ok_or(Error::Invalid)?;
    let yb = (m as u64)
        .checked_mul((n as u64).checked_mul(2).ok_or(Error::Invalid)?)
        .ok_or(Error::Invalid)?;
    let xe = x.checked_add(xb).ok_or(Error::Invalid)?;
    let we = w.checked_add(wb).ok_or(Error::Invalid)?;
    let ye = y.checked_add(yb).ok_or(Error::Invalid)?;
    if (x < ye && y < xe) || (w < ye && y < we) {
        return Err(Error::Invalid);
    }
    Ok(())
}

/// The shape and alias checks `Fixed.project` makes before any library call.
///
/// Upstream: `blas_fixed.zig:100  Fixed.project` (its refusal prefix).
pub fn check_project(
    x: u64,
    weight: u64,
    out: u64,
    m: usize,
    n: usize,
    k: usize,
) -> std::result::Result<(), Error> {
    blas::Shape::of(m, n, k).map_err(|_| Error::Invalid)?;
    validate(x, weight, out, m, n, k)
}

const _: () = assert!(std::mem::size_of::<Algo>() == 24);
const _: () = assert!(std::mem::size_of::<Result>() == 56);

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors blas_fixed.zig:129: ABI, shapes and aliases are checked without
    /// library calls.
    #[test]
    fn hip_fixed_blas_abi_shapes_and_aliases_are_checked_without_library_calls() {
        assert_eq!(std::mem::size_of::<Algo>(), 24);
        assert_eq!(std::mem::size_of::<Result>(), 56);
        assert_eq!(check_dimensions(&[]), Err(Error::Invalid));
        assert_eq!(
            check_dimensions(&[Dimensions { n: 0, k: 1 }]),
            Err(Error::Invalid)
        );
        assert_eq!(
            check_dimensions(&[
                Dimensions { n: 1, k: 1 },
                Dimensions { n: 1, k: 1 }
            ]),
            Err(Error::Invalid)
        );
        assert_eq!(check_project(2, 4, 6, 0, 1, 1), Err(Error::Invalid));
        assert_eq!(check_project(100, 200, 102, 2, 2, 2), Err(Error::Invalid));
        assert_eq!(
            check_project(u64::MAX - 1, 100, 200, 1, 1, 2),
            Err(Error::Invalid)
        );
        assert_eq!(
            check_dimensions(&[Dimensions { n: 8, k: 16 }]),
            Ok(())
        );
    }
}

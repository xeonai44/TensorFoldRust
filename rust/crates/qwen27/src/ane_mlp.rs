//! The Neural Engine's share of each layer's MLP for prompt chunks: host
//! sizing and admission.
//!
//! Host subset of `zig/src/families/qwen27/ane_mlp.zig`: `width` `:10`,
//! `max_slices` `:11`, `Share.bytes` `:38`, `Share.admissionBytes` `:43`,
//! `Share.totalBytes` `:52` and `Share.cacheBytes` `:58`. The program build,
//! surface/buffer allocation, worker thread and drain stay device-bound gaps.

use crate::config::Config;

/// Program rows: 128 rows of a prompt pass a call, zero past its last (rows
/// never depend on each other).
///
/// Upstream: `ane_mlp.zig:10  pub const width`.
pub const WIDTH: u32 = 128;

/// Upstream: `ane_mlp.zig:11  pub const max_slices`.
pub const MAX_SLICES: u32 = 16;

/// The share-sizing refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadAneShare,
    MissingAneOverhead,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadAneShare => "BadAneShare",
            Error::MissingAneOverhead => "MissingAneOverhead",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

/// The fp16 weights a share of `columns` holds: every layer's gate, up and
/// down over those columns.
///
/// Upstream: `ane_mlp.zig:38  pub fn bytes`.
#[must_use]
pub fn bytes(c: &Config, columns: u32) -> u64 {
    3 * u64::from(columns) * c.hidden as u64 * 2 * c.layers as u64
}

/// Known persistent payload: program weights, fp32 partials and both fp16
/// surfaces for every slice.
///
/// Upstream: `ane_mlp.zig:43  pub fn admissionBytes`.
///
/// # Errors
/// [`Error::BadAneShare`] for zero columns/slices or more than
/// [`MAX_SLICES`], [`Error::Overflow`] on a checked-u64 overflow.
pub fn admission_bytes(c: &Config, columns: u32, slices: u32) -> Result<u64, Error> {
    if columns == 0 || slices == 0 || slices > MAX_SLICES {
        return Err(Error::BadAneShare);
    }
    let weights = 6u64
        .checked_mul(u64::from(columns))
        .and_then(|x| x.checked_mul(c.hidden as u64))
        .and_then(|x| x.checked_mul(c.layers as u64))
        .ok_or(Error::Overflow)?;
    let buffers = u64::from(slices)
        .checked_mul(u64::from(WIDTH))
        .and_then(|x| x.checked_mul(c.hidden as u64))
        .and_then(|x| x.checked_mul(8))
        .ok_or(Error::Overflow)?;
    weights.checked_add(buffers).ok_or(Error::Overflow)
}

/// An absent private build/runtime peak price refuses admission rather than
/// silently pricing it at zero.
///
/// Upstream: `ane_mlp.zig:52  pub fn totalBytes`.
///
/// # Errors
/// [`Error::MissingAneOverhead`] when `overhead` is `None`, plus the
/// refusals of [`admission_bytes`].
pub fn total_bytes(
    c: &Config,
    columns: u32,
    slices: u32,
    overhead: Option<u64>,
) -> Result<u64, Error> {
    let known = admission_bytes(c, columns, slices)?;
    let overhead = overhead.ok_or(Error::MissingAneOverhead)?;
    known.checked_add(overhead).ok_or(Error::Overflow)
}

/// The host fields of `Share` that `cacheBytes` reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Share {
    pub columns: u32,
    pub slices: u32,
    pub footprint_growth: Option<u64>,
}

impl Share {
    /// Reserve the full priced share less only the footprint growth observed
    /// across its successful construction.
    ///
    /// Upstream: `ane_mlp.zig:58  pub fn cacheBytes`.
    ///
    /// # Errors
    /// The refusals of [`total_bytes`]; a missing policy overhead surfaces
    /// as [`Error::MissingAneOverhead`].
    pub fn cache_bytes(&self, c: &Config) -> Result<u64, Error> {
        let total = total_bytes(
            c,
            self.columns,
            self.slices,
            crate::ane_policy::BUILD_RUNTIME_OVERHEAD,
        )?;
        Ok(total.saturating_sub(self.footprint_growth.unwrap_or(0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `model.zig:378`: the 27B's Neural Engine share of 3,072
    /// columns holds 5,760 MiB of fp16 weights.
    #[test]
    fn the_27b_share_of_3072_columns_holds_5760_mib() {
        let c = Config::default();
        assert_eq!(5_760u64 << 20, bytes(&c, 3072));
        assert_eq!(128, WIDTH);
        assert_eq!(16, MAX_SLICES);
    }

    /// Port-added: admission refuses zero/over-limit slices, sums weights
    /// and buffers with checked u64 arithmetic (`ane_mlp.zig:43-56`).
    #[test]
    fn admission_bounds_and_sums() {
        let c = Config::default();
        assert_eq!(Err(Error::BadAneShare), admission_bytes(&c, 0, 1));
        assert_eq!(Err(Error::BadAneShare), admission_bytes(&c, 64, 0));
        assert_eq!(Err(Error::BadAneShare), admission_bytes(&c, 64, 17));
        let weights = 6 * 3072 * c.hidden as u64 * c.layers as u64;
        let buffers = 4 * 128 * c.hidden as u64 * 8;
        assert_eq!(Ok(weights + buffers), admission_bytes(&c, 3072, 4));
        assert_eq!(
            Ok(weights + buffers + 1024),
            total_bytes(&c, 3072, 4, Some(1024))
        );
        assert_eq!(
            Err(Error::MissingAneOverhead),
            total_bytes(&c, 3072, 4, None)
        );
        let huge = Config {
            layers: usize::MAX,
            ..Config::default()
        };
        assert_eq!(Err(Error::Overflow), admission_bytes(&huge, 64, 1));
    }

    /// Port-added: the policy overhead prices the cache and observed
    /// footprint growth subtracts with saturation (`ane_mlp.zig:58-62`).
    #[test]
    fn cache_bytes_subtracts_footprint_growth() {
        let c = Config::default();
        let policy = crate::ane_policy::BUILD_RUNTIME_OVERHEAD;
        let base = total_bytes(&c, 3072, 4, policy).unwrap();
        let share = Share {
            columns: 3072,
            slices: 4,
            footprint_growth: None,
        };
        assert_eq!(base, share.cache_bytes(&c).unwrap());
        let grown = Share {
            footprint_growth: Some(4096),
            ..share
        };
        assert_eq!(base - 4096, grown.cache_bytes(&c).unwrap());
        let over = Share {
            footprint_growth: Some(u64::MAX),
            ..share
        };
        assert_eq!(0, over.cache_bytes(&c).unwrap());
        let bad = Share {
            columns: 0,
            slices: 4,
            footprint_growth: None,
        };
        assert_eq!(Err(Error::BadAneShare), bad.cache_bytes(&c));
    }
}

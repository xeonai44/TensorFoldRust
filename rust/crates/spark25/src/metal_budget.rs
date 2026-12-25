//! What a Spark2.5 load on Metal may hold: weights, scratch and every stream's caches,
//! below the panic line.
//!
//! Port of `zig/src/families/spark25/metal_budget.zig` (41 lines).

use crate::metal_state::{cache_bytes, MAX_CAPACITY};

/// The default share of RAM: past about 80% wired, macOS stalls until its watchdog
/// restarts the Mac.
pub const DEFAULT_SHARE: f64 = 0.75;
/// Kept free inside the limit for the command buffers, the keepalive and the host.
pub const MARGIN: u64 = 2 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadLimitError {
    BadLoadLimit,
}

impl std::fmt::Display for LoadLimitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadLoadLimit")
    }
}

impl std::error::Error for LoadLimitError {}

/// Bytes for caches: `ram` times the share (or `SPARK_LOAD_LIMIT_GB`'s GB, at most the
/// GPU's working set), less the rest.
/// Upstream: `metal_budget.zig:11  pub fn caches`.
pub fn caches(
    ram: u64,
    working_set: u64,
    text: Option<&str>,
    resident: u64,
) -> Result<u64, LoadLimitError> {
    let mut limit = (ram as f64 * DEFAULT_SHARE) as u64;
    let trimmed = text.unwrap_or("").trim_matches(|c| c == ' ' || c == '\t');
    if !trimmed.is_empty() {
        let gb: f64 = trimmed.parse().map_err(|_| LoadLimitError::BadLoadLimit)?;
        if !gb.is_finite() || gb <= 0.0 {
            return Err(LoadLimitError::BadLoadLimit);
        }
        limit = ((gb * 1e9) as u64).min(ram.min(working_set));
    }
    Ok(if limit > resident + MARGIN {
        limit - resident - MARGIN
    } else {
        0
    })
}

/// The longest context one stream's caches fit in `bytes`, at most `most`.
/// Upstream: `metal_budget.zig:27  pub fn longest`.
#[must_use]
pub fn longest(bytes: u64, most: usize) -> usize {
    if cache_bytes(1) as u64 > bytes {
        return 0;
    }
    let mut lo = 1usize;
    let mut hi = most.min(MAX_CAPACITY);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if cache_bytes(mid) as u64 <= bytes {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors metal_budget.zig:32 "spark metal budget: a share of RAM less the
    /// weights, a set limit capped at the working set, bad text refused".
    #[test]
    fn a_share_of_ram_less_weights_and_bad_text_refused() {
        let gib: u64 = 1 << 30;
        assert_eq!(
            caches(256 * gib, 240 * gib, None, 6 * gib).unwrap(),
            192 * gib - 6 * gib - MARGIN
        );
        assert_eq!(caches(256 * gib, 240 * gib, None, 191 * gib).unwrap(), 0);
        assert_eq!(
            caches(256 * gib, 240 * gib, Some("68.719476736"), 6 * gib).unwrap(),
            64 * gib - 6 * gib - MARGIN
        );
        assert_eq!(
            caches(256 * gib, 240 * gib, Some("lots"), 6 * gib),
            Err(LoadLimitError::BadLoadLimit)
        );
        assert_eq!(longest(cache_bytes(4096) as u64, 1 << 20), 4096);
    }
}

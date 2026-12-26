//! What a MiniMax-M3 load may hold: weights, scratch and every stream's caches
//! under a limit set below the panic line.
//!
//! Port of `zig/src/families/minimax_m3/budget.zig` (44 lines).

use crate::config::Config;
use crate::state;

/// The default share of RAM: past about 80% wired, macOS stalls until its
/// watchdog restarts the Mac.
///
/// Upstream: `budget.zig:7  pub const default_share`.
pub const DEFAULT_SHARE: f64 = 0.75;
/// Kept free inside the limit for the command buffers, the keepalive and the
/// host.
///
/// Upstream: `budget.zig:9  pub const margin`.
pub const MARGIN: u64 = 2 << 30;

/// The load limit's refusals.
///
/// Upstream: `budget.zig:12  error{BadLoadLimit}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetError {
    BadLoadLimit,
}

impl std::fmt::Display for BudgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadLoadLimit")
    }
}

impl std::error::Error for BudgetError {}

/// Bytes for caches: `ram` times the share (or `MINIMAX_LOAD_LIMIT_GB`, at most
/// the working set), less the rest.
///
/// Upstream: `budget.zig:12  pub fn caches`.
///
/// # Errors
/// `BadLoadLimit` when the text is not a positive finite number of gigabytes.
pub fn caches(
    ram: u64,
    working_set: u64,
    text: Option<&str>,
    resident: u64,
) -> Result<u64, BudgetError> {
    let mut limit: u64 = (ram as f64 * DEFAULT_SHARE) as u64;
    let t = text.unwrap_or("").trim_matches([' ', '\t']);
    if !t.is_empty() {
        let gb: f64 = t.parse().map_err(|_| BudgetError::BadLoadLimit)?;
        if !gb.is_finite() || gb <= 0.0 {
            return Err(BudgetError::BadLoadLimit);
        }
        let most = ram.min(working_set);
        // compared as a float first: a huge limit would overflow the integer
        let bytes = gb * 1e9;
        limit = if bytes >= most as f64 {
            most
        } else {
            bytes as u64
        };
    }
    Ok(if limit > resident + MARGIN {
        limit - resident - MARGIN
    } else {
        0
    })
}

/// The longest context one stream's caches fit in `bytes`, at most `most`.
///
/// Upstream: `budget.zig:26  pub fn longest`.
#[must_use]
pub fn longest(c: &Config, bytes: u64, most: usize) -> usize {
    if state::cache_bytes(c, 1) as u64 > bytes {
        return 0;
    }
    let mut lo: usize = 1;
    let mut hi: usize = most;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if state::cache_bytes(c, mid) as u64 <= bytes {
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
    use crate::config;

    /// Mirrors budget.zig:37: a share of RAM less the weights, a set limit capped
    /// at the working set, bad text refused.
    #[test]
    fn a_share_of_ram_less_the_weights_a_set_limit_capped_at_the_working_set_bad_text_refused() {
        const GIB: u64 = 1 << 30;
        assert_eq!(
            caches(256 * GIB, 240 * GIB, None, 24 * GIB),
            Ok(192 * GIB - 24 * GIB - MARGIN)
        );
        assert_eq!(caches(256 * GIB, 240 * GIB, None, 191 * GIB), Ok(0));
        assert_eq!(
            caches(256 * GIB, 240 * GIB, Some("68.719476736"), 24 * GIB),
            Ok(64 * GIB - 24 * GIB - MARGIN)
        );
        assert_eq!(
            caches(256 * GIB, 240 * GIB, Some("lots"), 24 * GIB),
            Err(BudgetError::BadLoadLimit)
        );
        assert_eq!(
            caches(256 * GIB, 240 * GIB, Some("1e30"), 24 * GIB),
            Ok(240 * GIB - 24 * GIB - MARGIN)
        );
    }

    /// Port-added: blank limit text keeps the default share; negative, zero and
    /// non-finite limits are refused; trimming accepts spaces and tabs.
    #[test]
    fn port_added_limit_text_must_be_positive_finite_and_is_trimmed() {
        const GIB: u64 = 1 << 30;
        assert_eq!(
            caches(256 * GIB, 240 * GIB, Some(" \t"), 0),
            Ok(192 * GIB - MARGIN)
        );
        assert_eq!(
            caches(256 * GIB, 240 * GIB, Some(" 68.719476736\t"), 0),
            Ok(64 * GIB - MARGIN)
        );
        for bad in ["0", "-1", "inf", "NaN"] {
            assert_eq!(
                caches(256 * GIB, 240 * GIB, Some(bad), 0),
                Err(BudgetError::BadLoadLimit)
            );
        }
    }

    /// Port-added: `longest` is the inverse of `cache_bytes` at the fixture's shape.
    #[test]
    fn port_added_longest_context_matches_cache_bytes() {
        const FIXTURE: &str = include_str!("../fixtures/config_fixture.json");
        let c = config::parse(FIXTURE.as_bytes()).expect("the release");
        assert_eq!(longest(&c, 0, 1 << 20), 0);
        assert_eq!(longest(&c, state::cache_bytes(&c, 1) as u64 - 1, 1 << 20), 0);
        let bytes = state::cache_bytes(&c, 2049) as u64;
        // slots round up to whole 128-key blocks, so every capacity in
        // 2049..=2176 fits the same cache and 2177 needs another block
        assert_eq!(state::slots(&c, 2049), 2176);
        assert_eq!(state::slots(&c, 2177), 2304);
        assert_eq!(longest(&c, bytes, 1 << 20), 2176);
        assert_eq!(longest(&c, bytes - 1, 1 << 20), 2048);
        assert_eq!(longest(&c, bytes, 1000), 1000);
    }
}

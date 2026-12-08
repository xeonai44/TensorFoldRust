//! What a Mac family's load may hold: weights, scratch and every stream's
//! caches under a limit below the panic line.
//!
//! Port of `zig/src/core/load_budget.zig` (59 lines).

/// The default share of RAM: past about 80% wired, macOS stalls until its
/// watchdog restarts the Mac.
pub const DEFAULT_SHARE: f64 = 0.75;
/// Kept free inside the limit for the command buffers, the keepalive and
/// the host.
pub const MARGIN: u64 = 2 << 30;

/// The limit's refusal (upstream's `error.BadLoadLimit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BadLoadLimit;

impl std::fmt::Display for BadLoadLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadLoadLimit")
    }
}

impl std::error::Error for BadLoadLimit {}

/// The limit: `ram` times the share, or `text`'s GB capped at the GPU's
/// working set; more GB than `ram` is refused (upstream load_budget.zig:9
/// limit).
pub fn limit(ram: u64, working_set: u64, text: Option<&str>) -> Result<u64, BadLoadLimit> {
    let t = text.unwrap_or("").trim();
    if t.is_empty() {
        return Ok((ram as f64 * DEFAULT_SHARE) as u64);
    }
    let gb: f64 = t.parse().map_err(|_| BadLoadLimit)?;
    // compared as floats, so a value past u64's range never reaches the cast
    if !gb.is_finite() || gb <= 0.0 || gb * 1e9 > ram as f64 {
        return Err(BadLoadLimit);
    }
    Ok(((gb * 1e9) as u64).min(ram.min(working_set)))
}

/// Bytes for caches: the limit less what stays resident and the margin
/// (upstream load_budget.zig:21 caches).
pub fn caches(
    ram: u64,
    working_set: u64,
    text: Option<&str>,
    resident: u64,
) -> Result<u64, BadLoadLimit> {
    let most = limit(ram, working_set, text)?;
    Ok(if most > resident.saturating_add(MARGIN) {
        most - resident - MARGIN
    } else {
        0
    })
}

/// The longest context one stream's caches (`cache_bytes(ctx, n)` for `n`
/// tokens) fit in `bytes`, at most `most` (upstream load_budget.zig:29
/// longest).
pub fn longest<C>(
    ctx: &C,
    cache_bytes: impl Fn(&C, usize) -> usize,
    bytes: u64,
    most: usize,
) -> usize {
    if cache_bytes(ctx, 1) as u64 > bytes {
        return 0;
    }
    let (mut lo, mut hi) = (1usize, most);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if cache_bytes(ctx, mid) as u64 <= bytes {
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

    #[test]
    fn a_share_of_ram_less_the_weights_a_set_limit_capped_at_the_working_set_bad_or_huge_text_refused() {
        // upstream load_budget.zig:42's test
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
            caches(256 * GIB, 240 * GIB, Some("270"), 24 * GIB),
            Ok(240 * GIB - 24 * GIB - MARGIN)
        );
        for bad in ["lots", "900", "1e30", "inf", "-1"] {
            assert_eq!(caches(256 * GIB, 240 * GIB, Some(bad), 24 * GIB), Err(BadLoadLimit), "{bad}");
        }
    }

    #[test]
    fn the_longest_context_is_the_last_whose_caches_fit() {
        // upstream load_budget.zig:54's test
        let per = |row: &u64, n: usize| (*row as usize) * n;
        assert_eq!(longest(&1024u64, per, 4096 * 1024, 1 << 20), 4096);
        assert_eq!(longest(&1024u64, per, 4096 * 1024, 512), 512);
        assert_eq!(longest(&1024u64, per, 1000, 512), 0);
    }
}

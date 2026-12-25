//! The XPU runner's size settings, checked before any buffer is sized from
//! them (host-tested, no device).
//!
//! Port of `zig/src/xpu/limits.zig` (49 lines).

/// The model's own context limit: a stream holds 1 to this many positions.
///
/// Upstream: `limits.zig:5  pub const MAX_CONTEXT`.
pub const MAX_CONTEXT: i64 = 262144;

/// `XPU_CHUNK`: prompt rows per forward, a multiple of the GDN chunk (64)
/// from 64 to 8192.
///
/// Upstream: `limits.zig:8  pub fn chunk`.
pub fn chunk(text: &str) -> Result<u32, BadChunk> {
    let n: u32 = text.parse().map_err(|_| BadChunk)?;
    if n == 0 || n % 64 != 0 || n > 8192 {
        return Err(BadChunk);
    }
    Ok(n)
}

/// Upstream: `limits.zig:8  error{BadChunk}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadChunk;

impl std::fmt::Display for BadChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadChunk")
    }
}

impl std::error::Error for BadChunk {}

/// A stream's positions, refused outside 1 .. MAX_CONTEXT.
///
/// Upstream: `limits.zig:15  pub fn context`.
pub fn context(n: i64) -> Result<u32, BadContext> {
    if n <= 0 || n > MAX_CONTEXT {
        return Err(BadContext);
    }
    Ok(n as u32)
}

/// Upstream: `limits.zig:15  error{BadContext}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadContext;

impl std::fmt::Display for BadContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadContext")
    }
}

impl std::error::Error for BadContext {}

/// GDN chunks of 64 rows over `rows`, rounded up: the last one is padded.
///
/// Upstream: `limits.zig:21  pub fn chunks`.
pub fn chunks(rows: u32) -> u32 {
    rows.div_ceil(64)
}

/// Attention splits of `split` keys over `keys`, rounded up: the last one may
/// be partial.
///
/// Upstream: `limits.zig:26  pub fn splits`.
pub fn splits(keys: u32, split: u32) -> u32 {
    keys.div_ceil(split)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors limits.zig:30: XPU_CHUNK must be a positive multiple of 64
    /// within 8192.
    #[test]
    fn xpu_chunk_must_be_a_positive_multiple_of_64_within_8192() {
        assert_eq!(chunk("1024"), Ok(1024));
        assert_eq!(chunk("64"), Ok(64));
        for t in ["66", "0", "8256", "-64", "x", ""] {
            assert_eq!(chunk(t), Err(BadChunk), "{t:?}");
        }
    }

    /// Mirrors limits.zig:36: a context outside 1 .. MAX_CONTEXT is refused.
    #[test]
    fn a_context_outside_1_max_context_is_refused() {
        assert_eq!(context(32768), Ok(32768));
        assert_eq!(context(0), Err(BadContext));
        assert_eq!(context(-1), Err(BadContext));
        assert_eq!(context(MAX_CONTEXT + 1), Err(BadContext));
        assert_eq!(context(1 << 33), Err(BadContext));
    }

    /// Mirrors limits.zig:44: chunk and split counts round up.
    #[test]
    fn chunk_and_split_counts_round_up() {
        assert_eq!(chunks(194), 4); // 193 rows + a rest pad to 256
        assert_eq!(chunks(1152), 18);
        assert_eq!(splits(4097, 32), 129);
        assert_eq!(splits(4096, 32), 128);
    }
}

//! What a lane round's launches depend on, so a graph captured for a shape
//! replays for any streams of that shape.
//!
//! Port of `zig/src/families/qwen3_5/backend/hip/forward/round_shape.zig` (37
//! lines).

/// Rows a round runs are padded up to one of these (and the limit), so the
/// shapes stay few.
pub const BUCKETS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];

/// Shortest span the attention walk covers; spans double from here.
pub const MIN_SPAN: usize = 128;

/// The rows a round of `rows` real rows runs: the smallest bucket that holds
/// them, the limit past the last bucket.
///
/// Upstream: `round_shape.zig:12  pub fn bucketOf`.
pub fn bucket_of(rows: usize, limit: usize) -> usize {
    for b in BUCKETS {
        if b >= rows {
            return b.min(limit);
        }
    }
    limit
}

/// The keys the attention walk covers when the longest row sees `visible`:
/// [`MIN_SPAN`] doubled until it holds them.
///
/// Upstream: `round_shape.zig:18  pub fn spanOf`.
pub fn span_of(visible: usize) -> usize {
    let mut span = MIN_SPAN;
    while span < visible {
        span *= 2;
    }
    span
}

/// A round's rows (padding included), slots (streams', empties to a bucket,
/// then the padding's scratch slot) and keys.
///
/// Upstream: `round_shape.zig:25  pub const Shape`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub rows: u32,
    pub slots: u32,
    pub span: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors round_shape.zig:31: buckets round up and the span doubles.
    #[test]
    fn buckets_round_up_and_the_span_doubles() {
        assert_eq!(bucket_of(3, 64), 4);
        assert_eq!(bucket_of(17, 32), 32);
        assert_eq!(bucket_of(5, 6), 6);
        assert_eq!(bucket_of(65, 64), 64);
        assert_eq!(span_of(1), 128);
        assert_eq!(span_of(128), 128);
        assert_eq!(span_of(129), 256);
        assert_eq!(span_of(300), 512);
    }
}

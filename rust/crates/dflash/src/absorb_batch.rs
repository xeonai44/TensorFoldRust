//! TF_Q27_DFLASH_ABSORB_BATCH: which streams' new taps share one absorb
//! pass, and where each stream's rows sit in it.
//!
//! Port of `zig/src/families/dflash/absorb_batch.zig` (36 lines).

/// The most rows one stacked absorb takes; a larger round keeps the
/// per-stream absorb.
///
/// Upstream: `absorb_batch.zig:5  pub const max_rows`.
pub const MAX_ROWS: u32 = 128;

/// A stream's rows `[first, first + rows)` of the stacked pass.
///
/// Upstream: `absorb_batch.zig:8  pub const Span`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub stream: u32,
    pub first: u32,
    pub rows: u32,
}

/// Spans in stream order for `rows` (0: the stream absorbs nothing), written
/// into `out`; none unless 2+ streams absorb within [`MAX_ROWS`].
///
/// Upstream: `absorb_batch.zig:11  pub fn plan`.
pub fn plan<'a>(rows: &[u32], out: &'a mut [Span]) -> Option<&'a [Span]> {
    if out.len() < rows.len() {
        return None;
    }
    let mut n = 0;
    let mut total: u32 = 0;
    for (stream, &count) in rows.iter().enumerate() {
        if count == 0 {
            continue;
        }
        if count > MAX_ROWS - total {
            return None;
        }
        out[n] = Span {
            stream: stream as u32,
            first: total,
            rows: count,
        };
        total += count;
        n += 1;
    }
    if n < 2 { None } else { Some(&out[..n]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors absorb_batch.zig:25: the plan keeps stream order and uneven
    /// rows.
    #[test]
    fn the_plan_keeps_stream_order_and_uneven_rows() {
        let mut out = [Span::default(); 4];
        let spans = plan(&[3, 0, 1, 5], &mut out).expect("spans");
        assert_eq!(
            spans,
            [
                Span {
                    stream: 0,
                    first: 0,
                    rows: 3
                },
                Span {
                    stream: 2,
                    first: 3,
                    rows: 1
                },
                Span {
                    stream: 3,
                    first: 4,
                    rows: 5
                },
            ]
        );
    }

    /// Mirrors absorb_batch.zig:31: the plan declines one stream and more
    /// than 128 rows.
    #[test]
    fn the_plan_declines_one_stream_and_more_than_128_rows() {
        let mut out = [Span::default(); 4];
        assert_eq!(plan(&[0, 7, 0, 0], &mut out), None);
        assert_eq!(plan(&[100, 29], &mut out), None);
        assert_eq!(plan(&[100, 28], &mut out).expect("spans").len(), 2);
    }
}

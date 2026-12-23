//! The rows file formats and the shared file IO the paged stores keep.
//!
//! Port of `zig/src/core/rows_file.zig` (440 lines): the latency history
//! first; the file records and the writer follow.

/// The bucket edges, in milliseconds.
pub const LATENCY_EDGES: [f64; 12] =
    [1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0];

/// A fixed-bucket latency histogram in milliseconds: the bucket edge a
/// percentile reports.
///
/// Upstream: `rows_file.zig:46  pub const Latency`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Latency {
    /// One more than the edges: the top bucket is past the last edge.
    pub counts: [u64; LATENCY_EDGES.len() + 1],
    pub n: u64,
}

impl Latency {
    /// One observation, in milliseconds.
    ///
    /// Upstream: `rows_file.zig:51  pub fn observe`.
    pub fn observe(&mut self, ms: f64) {
        self.n += 1;
        for (i, edge) in LATENCY_EDGES.iter().enumerate() {
            if ms <= *edge {
                self.counts[i] += 1;
                return;
            }
        }
        self.counts[LATENCY_EDGES.len()] += 1;
    }

    /// The edge of the bucket `p` of the observations fall under (0: none
    /// yet, past the top edge: the top edge).
    ///
    /// Upstream: `rows_file.zig:59  pub fn percentile`.
    pub fn percentile(&self, p: f64) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        let half = self.n as f64 * p;
        let mut seen: f64 = 0.0;
        for (edge, count) in LATENCY_EDGES.iter().zip(&self.counts) {
            seen += *count as f64;
            if seen >= half {
                return *edge;
            }
        }
        LATENCY_EDGES[LATENCY_EDGES.len() - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An observation lands in its edge's bucket, a percentile reports that
    /// edge, and no observations reads zero.
    #[test]
    fn the_latency_history_buckets_and_reports_edges() {
        let mut l = Latency::default();
        assert_eq!(l.percentile(0.5), 0.0);
        for ms in [0.5, 3.0, 7.0, 120.0] {
            l.observe(ms);
        }
        assert_eq!(l.n, 4);
        assert_eq!(l.counts[0], 1); // 0.5
        assert_eq!(l.counts[2], 1); // 3
        assert_eq!(l.counts[3], 1); // 7
        assert_eq!(l.counts[7], 1); // 120
        assert_eq!(l.percentile(0.5), 5.0);
        assert_eq!(l.percentile(0.95), 250.0);
        // past the top edge, the top edge is the answer
        let mut top = Latency::default();
        top.observe(9000.0);
        assert_eq!(top.percentile(1.0), 5000.0);
    }
}

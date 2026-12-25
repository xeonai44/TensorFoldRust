//! Teacher-forced top-token fidelity with FP64 GEMM replacement
//! (XPU_FIDELITY), runner only.
//!
//! Port of `zig/src/xpu/fp64_fidelity.zig` (181 lines). The device probe
//! walks need the XPU runtime; the top-two token tracker and the FP64 head
//! top loop's pure helper are ported.

/// The two top tokens of a row.
///
/// Upstream: `fp64_fidelity.zig:83  const Top`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Top {
    pub t1: u32,
    pub v1: f64,
    pub t2: u32,
    pub v2: f64,
}

impl Default for Top {
    fn default() -> Self {
        Top {
            t1: 0,
            v1: f64::NEG_INFINITY,
            t2: 0,
            v2: f64::NEG_INFINITY,
        }
    }
}

/// Upstream: `fp64_fidelity.zig:85  fn push`.
pub fn push(t: &mut Top, i: u32, v: f64) {
    if v > t.v1 {
        t.t2 = t.t1;
        t.v2 = t.v1;
        t.t1 = i;
        t.v1 = v;
    } else if v > t.v2 {
        t.t2 = i;
        t.v2 = v;
    }
}

/// Upstream: `fp64_fidelity.zig:96  fn headTops`: the two top tokens from one
/// row's logits.
pub fn top_two(logits: &[f64]) -> Top {
    let mut t = Top::default();
    for (i, &v) in logits.iter().enumerate() {
        push(&mut t, i as u32, v);
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the top-two tracker keeps the best and runner-up, ties to
    /// the earlier index.
    #[test]
    fn the_top_two_tracker_keeps_the_best_and_runner_up_ties_to_the_earlier_index() {
        let t = top_two(&[1.0, 3.0, 3.0, 2.0]);
        assert_eq!((t.t1, t.v1), (1, 3.0));
        assert_eq!((t.t2, t.v2), (2, 3.0));
        let t = top_two(&[]);
        assert_eq!(t.v1, f64::NEG_INFINITY);
    }
}

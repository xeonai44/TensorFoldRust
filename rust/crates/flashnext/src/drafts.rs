//! The decode's draft widths: the depth rule over recent landing, and copy
//! drafts from the token history.
//!
//! Port of `zig/src/families/flashnext/drafts.zig` (63 lines).

/// Round width from recent landing: 3 (prose), 6 while drafts land (code),
/// the widest while nearly all land.
///
/// Upstream: `drafts.zig:5  pub const DepthRule`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthRule {
    /// Moving average of the head's drafts landed over drafts offered.
    pub rate: f64,
    pub depth: usize,
    /// Speed-up mode: even windows only (an odd window's last row costs a Mac
    /// a whole expert row).
    pub pair: bool,
}

impl Default for DepthRule {
    fn default() -> Self {
        DepthRule {
            rate: 0.6,
            depth: 3,
            pair: false,
        }
    }
}

impl DepthRule {
    /// The round's draft width.
    ///
    /// Upstream: `drafts.zig:10  pub fn pick`.
    pub fn pick(&self) -> usize {
        self.depth
    }

    /// A head round's drafts and how many landed: 3, 6 or 8 on one Mac, 3 or
    /// 7 on the pair.
    ///
    /// Upstream: `drafts.zig:15  pub fn update`.
    pub fn update(&mut self, depth: usize, landed: usize) {
        self.rate = 0.7 * self.rate + 0.3 * landed as f64 / depth as f64;
        if self.pair {
            if self.depth == 3 && self.rate > 0.95 {
                self.depth = 7;
            } else if self.depth == 7 && self.rate < 0.8 {
                self.depth = 3;
            }
            return;
        }
        if self.depth == 3 && self.rate > 0.8 {
            self.depth = 6;
        } else if self.depth == 6 && self.rate > 0.74 {
            self.depth = 8;
        } else if self.depth == 8 && self.rate < 0.62 {
            self.depth = 6;
        } else if self.depth == 6 && self.rate < 0.65 {
            self.depth = 3;
        }
    }
}

/// Copies into `out` what followed the latest earlier match of `hist`'s
/// longest repeated suffix (`min`..8), or 0.
///
/// Upstream: `drafts.zig:43  pub fn copyDrafts`.
pub fn copy_drafts(hist: &[u32], min: usize, out: &mut [u32]) -> usize {
    let n = hist.len();
    if n < min + 1 {
        return 0;
    }
    let mut len = 8.min(n - 1);
    while len >= min {
        let suffix = &hist[n - len..];
        let mut end = n - 1;
        while end >= len {
            if hist[end - len..end] == suffix[..] {
                let k = out.len().min(n - end);
                out[..k].copy_from_slice(&hist[end..end + k]);
                return k;
            }
            end -= 1;
        }
        len -= 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors drafts.zig:31: the pair's depth rule keeps every window even.
    #[test]
    fn the_pairs_depth_rule_keeps_every_window_even() {
        let mut pair = DepthRule {
            pair: true,
            ..DepthRule::default()
        };
        for _ in 0..20 {
            let d = pair.pick();
            pair.update(d, d);
        }
        assert_eq!(pair.pick(), 7);
        for _ in 0..20 {
            pair.update(pair.pick(), 1);
        }
        assert_eq!(pair.pick(), 3);
        let mut one = DepthRule::default();
        for _ in 0..20 {
            let d = one.pick();
            one.update(d, d);
        }
        assert_eq!(one.pick(), 8);
    }

    /// Upstream has no walk for the copy; this one pins the latest earlier
    /// match, the output bound and the no-repeat zero.
    #[test]
    fn the_copy_takes_the_latest_earlier_match_bounded_by_the_output() {
        let mut out = [0u32; 8];
        let k = copy_drafts(&[1, 2, 3, 1, 2], 2, &mut out);
        assert_eq!(k, 3);
        // the latest earlier match of the suffix [1, 2] ends at 2: what follows is 3, 1, 2
        assert_eq!(&out[..k], &[3, 1, 2]);
        let mut short = [0u32; 2];
        assert_eq!(copy_drafts(&[1, 2, 3, 1, 2], 2, &mut short), 2);
        assert_eq!(short, [3, 1]);
        assert_eq!(copy_drafts(&[1, 2, 3, 4], 2, &mut out), 0);
        assert_eq!(copy_drafts(&[9], 2, &mut out), 0);
    }
}

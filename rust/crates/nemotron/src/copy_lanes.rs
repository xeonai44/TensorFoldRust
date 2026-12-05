//! Copy lanes for a lone stream's GPU round: a chain copied after the
//! context's matched suffix, priced by its rows' hits.
//!
//! Port of `zig/src/families/nemotron/copy_lanes.zig` (127 lines).

/// Copy rows a window takes at most (upstream copy_lanes.zig:4
/// max_rows).
pub const MAX_ROWS: usize = 30;

/// A round's cost in ms by window rows (the load-time window table,
/// read between its timed widths) (upstream copy_lanes.zig:7 Costs).
#[derive(Clone, Copy, Debug)]
pub struct Costs<'a> {
    /// ms at each timed width
    pub rows: &'a [f64],
    pub widths: &'a [usize],
}

impl Costs<'_> {
    /// (upstream copy_lanes.zig:11 at — proportional below the first
    /// width and past the last, interpolated between)
    pub fn at(&self, rows: usize) -> f64 {
        let mut i = 0usize;
        while i + 1 < self.widths.len() && self.widths[i + 1] <= rows {
            i += 1;
        }
        if i + 1 == self.widths.len() || self.widths[i] >= rows {
            return self.rows[i] * rows as f64 / self.widths[i].max(1) as f64;
        }
        let span = (self.widths[i + 1] - self.widths[i]) as f64;
        let t = (rows - self.widths[i]) as f64 / span;
        self.rows[i] + t * (self.rows[i + 1] - self.rows[i])
    }
}

/// How copied rows landed, by their place in the copy (decayed counts;
/// a row with few offers leans on them all) (upstream copy_lanes.zig:22
/// Hits).
#[derive(Clone, Copy, Debug)]
pub struct Hits {
    pub offered: [f64; MAX_ROWS],
    pub landed: [f64; MAX_ROWS],
}

const PRIOR: f64 = 2.0; // pseudo-offers at the pooled share
const PRIOR_SHARE: f64 = 0.95; // the pooled share before any copy
const KEEP: f64 = 0.97;

impl Default for Hits {
    /// (upstream's `.{}` — every count zero)
    fn default() -> Hits {
        Hits {
            offered: [0.0; MAX_ROWS],
            landed: [0.0; MAX_ROWS],
        }
    }
}

impl Hits {
    /// A copy of `rows` rows after `before` rows that had to land
    /// first, in a window that kept `kept` rows (upstream
    /// copy_lanes.zig:31 add).
    pub fn add(&mut self, before: u32, rows: u32, kept: u32) {
        let n = rows.min(MAX_ROWS as u32) as usize;
        for i in 1..=n {
            if before + i as u32 > kept {
                break;
            }
            self.offered[i - 1] = KEEP * self.offered[i - 1] + 1.0;
            // upstream: before + i + 1 <= kept
            self.landed[i - 1] = KEEP * self.landed[i - 1]
                + f64::from(u32::from((before + i as u32) < kept));
        }
    }

    /// (upstream copy_lanes.zig:39 pooled)
    pub fn pooled(&self) -> f64 {
        let mut l = 0.0;
        let mut o = 0.0;
        for (&x, &y) in self.landed.iter().zip(self.offered.iter()) {
            l += x;
            o += y;
        }
        if o > 0.0 {
            l / o
        } else {
            PRIOR_SHARE
        }
    }

    /// Row i's chance to land once the rows before it did (upstream
    /// copy_lanes.zig:50 share).
    pub fn share(&self, i: usize, pool: f64) -> f64 {
        (self.landed[i] + PRIOR * pool) / (self.offered[i] + PRIOR)
    }
}

/// The copy rows' pricing (upstream copy_lanes.zig:55 Copy).
#[derive(Clone, Copy, Debug)]
pub struct Copy {
    /// copy rows a window takes at most
    pub most: usize,
    /// copies that start the window
    pub window: Hits,
    /// copies after the head's drafts
    pub tail: Hits,
    /// tokens a ms of the stream's head windows (recent)
    pub head_rate: f64,
    /// rounds since the GPU last found a long match
    pub since_match: usize,
    pub rounds: usize,
    /// tokens and modelled ms of the head's windows, and of every window
    pub head_tokens: f64,
    pub head_ms: f64,
    pub all_ms: f64,
}

impl Copy {
    /// (upstream's required `most`; everything else at its default)
    pub fn new(most: usize) -> Copy {
        Copy {
            most,
            window: Hits::default(),
            tail: Hits::default(),
            head_rate: 0.0,
            since_match: 1 << 20,
            rounds: 0,
            head_tokens: 0.0,
            head_ms: 0.0,
            all_ms: 0.0,
        }
    }

    /// A round's copy rows (0: a head window), tail rows, rows, kept
    /// tokens, long match, modelled ms, its head part's ms (upstream
    /// copy_lanes.zig:67 observe).
    #[allow(clippy::too_many_arguments)]
    pub fn observe(
        &mut self,
        copy_rows: u32,
        tail_rows: u32,
        window_rows: u32,
        kept: u32,
        matched: bool,
        ms: f64,
        head_ms: f64,
    ) {
        self.rounds += 1;
        self.since_match = if matched { 0 } else { self.since_match + 1 };
        self.all_ms += ms;
        if copy_rows > 0 {
            self.window.add(0, copy_rows, kept);
            return;
        }
        if tail_rows > 0 {
            self.tail.add(window_rows - 1 - tail_rows, tail_rows, kept);
        }
        let head_kept = kept.min(window_rows - tail_rows);
        self.head_tokens += head_kept as f64;
        self.head_ms += head_ms;
        if head_ms > 0.0 {
            let r = head_kept as f64 / head_ms;
            self.head_rate = if self.head_rate == 0.0 {
                r
            } else {
                self.head_rate + 0.1 * (r - self.head_rate)
            };
        }
    }

    /// The share of the stream's time its head windows took (1 before
    /// any copy), by the window table (upstream copy_lanes.zig:83
    /// headShare).
    pub fn head_share(&self) -> f64 {
        if self.all_ms > 0.0 && self.head_ms > 0.0 {
            self.head_ms / self.all_ms
        } else {
            1.0
        }
    }

    /// Copy rows for the next window (0: the head's) with the most
    /// tokens a ms; none without a long match lately (upstream
    /// copy_lanes.zig:88 rows).
    pub fn rows(&self, costs: Costs<'_>, over_ms: f64) -> u32 {
        if self.since_match > 16 {
            return 0;
        }
        let pool = self.window.pooled();
        let most = self.most;
        let mut best: usize = 0;
        let mut best_rate = self.head_rate;
        let mut expected: f64 = 1.0;
        let mut reach: f64 = 1.0;
        for m in 1..=most {
            reach *= self.window.share(m - 1, pool);
            expected += reach;
            let rate = expected / (costs.at(1 + m) + over_ms);
            if rate > best_rate {
                best = m;
                best_rate = rate;
            }
        }
        // every sixteenth round a short copy, so a stream's copy rows stay measured
        if best < 2 && self.rounds % 16 == 0 {
            best = 4.min(most);
        }
        u32::from(best >= 2) * best as u32
    }

    /// Whether the head's drafts may be continued by a copy: while those
    /// copies' first rows land often enough (upstream copy_lanes.zig:111
    /// tails).
    pub fn tails(&self) -> bool {
        self.tail.share(0, self.tail.pooled()) >= 0.5 || self.rounds % 16 == 0
    }
}

#[cfg(test)]
mod tests {
    use super::{Copy, Costs};

    /// Copy rows that keep landing price a long window; ones that miss
    /// price none (upstream copy_lanes.zig:116 — mirrored).
    #[test]
    fn rows_price_landing_copies() {
        let widths = [1usize, 2, 4, 8, 16, 24, 32];
        let ms = [5.0f64, 6.3, 8.3, 11.6, 17.0, 24.0, 30.0];
        let costs = Costs {
            rows: &ms,
            widths: &widths,
        };
        let mut good = Copy::new(24);
        good.head_rate = 0.25;
        good.since_match = 0;
        for _ in 0..40 {
            good.observe(20, 0, 21, 21, true, 0.0, 0.0);
        }
        assert!(good.rows(costs, 0.5) >= 12);
        let mut bad = Copy::new(24);
        bad.head_rate = 0.25;
        bad.since_match = 0;
        for _ in 0..40 {
            bad.observe(8, 0, 9, 1, true, 0.0, 0.0);
        }
        assert_eq!(bad.rows(costs, 0.5) * u32::from(bad.rounds % 16 != 0), 0);
        assert!((costs.at(9) - 12.275).abs() < 1e-9);
    }
}

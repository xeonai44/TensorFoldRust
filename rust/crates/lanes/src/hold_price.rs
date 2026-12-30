//! A drafter's hold pass priced from its timed passes: by the blocks it
//! holds and their depth.
//!
//! Port of `zig/src/core/lanes/hold_price.zig` (84 lines).

/// One timed pass: `streams` blocks, each `depth` drafts deep, in ms
/// (upstream hold_price.zig:5 HoldCost).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoldCost {
    pub streams: u32,
    pub depth: u32,
    pub ms: f64,
}

/// A hold pass's ms: linear in depth at each timed stream count, then in
/// streams (past the widest by its slope) (upstream hold_price.zig:8
/// holdMs).
pub fn hold_ms(costs: &[HoldCost], streams: usize, depth: i64) -> f64 {
    let mut below: Option<u32> = None;
    let mut above: Option<u32> = None;
    for c in costs {
        if (c.streams as usize) <= streams && below.is_none_or(|b| c.streams > b) {
            below = Some(c.streams);
        }
        if (c.streams as usize) >= streams && above.is_none_or(|b| c.streams < b) {
            above = Some(c.streams);
        }
    }
    // Zig `const lo = below orelse above.?;`: a count below every timed pass
    // prices as the nearest pass above (`hi == lo`, `above != null`).
    let lo = below.or(above).expect("a timed count");
    let hi = above.unwrap_or(lo);
    let at_lo = at_depth(costs, lo, depth);
    if hi == lo {
        if above.is_some() {
            return at_lo;
        }
        // past the widest timed count: the slope from the count below it
        let mut under: Option<u32> = None;
        for c in costs {
            if c.streams < lo && under.is_none_or(|u| c.streams > u) {
                under = Some(c.streams);
            }
        }
        let Some(u) = under else {
            return at_lo * streams as f64 / lo as f64;
        };
        let slope = (at_lo - at_depth(costs, u, depth)) / (lo - u) as f64;
        return at_lo + slope * (streams - lo as usize) as f64;
    }
    let t = (streams - lo as usize) as f64 / (hi - lo) as f64;
    at_lo + t * (at_depth(costs, hi, depth) - at_lo)
}

/// Interpolate the neighboring depths, or extrapolate the nearest end segment (one alone: as
/// timed) (upstream hold_price.zig:34 atDepth).
fn at_depth(costs: &[HoldCost], streams: u32, depth: i64) -> f64 {
    let mut a: Option<HoldCost> = None;
    let mut b: Option<HoldCost> = None;
    for c in costs {
        if c.streams != streams {
            continue;
        }
        if c.depth as i64 == depth {
            return c.ms;
        }
        if (c.depth as i64) < depth && a.is_none_or(|x| c.depth > x.depth) {
            a = Some(*c);
        }
        if (c.depth as i64) > depth && b.is_none_or(|x| c.depth < x.depth) {
            b = Some(*c);
        }
    }
    if a.is_none() {
        a = b;
        b = None;
        for c in costs {
            if c.streams == streams
                && c.depth > a.expect("set").depth
                && b.is_none_or(|x| c.depth < x.depth)
            {
                b = Some(*c);
            }
        }
        if b.is_none() {
            return a.expect("set").ms;
        }
    } else if b.is_none() {
        b = a;
        a = None;
        for c in costs {
            if c.streams == streams
                && c.depth < b.expect("set").depth
                && a.is_none_or(|x| c.depth > x.depth)
            {
                a = Some(*c);
            }
        }
        if a.is_none() {
            return b.expect("set").ms;
        }
    }
    let x = a.expect("set");
    let y = b.expect("set");
    let t = (depth - x.depth as i64) as f64 / (y.depth as i64 - x.depth as i64) as f64;
    x.ms + t * (y.ms - x.ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hold_prices_retain_measured_kernel_transitions_and_use_the_adjacent_depth_segment() {
        // upstream hold_price.zig:64's test
        let t = [
            HoldCost { streams: 8, depth: 4, ms: 18.0 },
            HoldCost { streams: 8, depth: 1, ms: 10.0 },
            HoldCost { streams: 8, depth: 2, ms: 17.0 },
        ];
        assert_eq!(hold_ms(&t, 8, 2), 17.0);
        assert_eq!(hold_ms(&t, 8, 3), 17.5);
        assert_eq!(hold_ms(&t, 8, 5), 18.5);
        assert_eq!(hold_ms(&t, 8, 0), 3.0);
    }

    #[test]
    fn a_holds_ms_between_and_past_the_timed_passes() {
        // upstream hold_price.zig:76's test
        let t = [
            HoldCost { streams: 1, depth: 1, ms: 1.0 },
            HoldCost { streams: 1, depth: 4, ms: 2.5 },
            HoldCost { streams: 4, depth: 1, ms: 3.0 },
            HoldCost { streams: 4, depth: 4, ms: 4.5 },
            HoldCost { streams: 8, depth: 1, ms: 4.0 },
        ];
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12;
        assert!(close(hold_ms(&t, 1, 1), 1.0));
        assert!(close(hold_ms(&t, 1, 3), 2.0)); // linear in depth
        assert!(close(hold_ms(&t, 1, 5), 3.0)); // and past the deepest
        assert!(close(hold_ms(&t, 2, 1), 1.0 + 2.0 / 3.0)); // linear in streams
        assert!(close(hold_ms(&t, 8, 3), 4.0)); // one depth timed: as timed
        assert!(close(hold_ms(&t, 12, 1), 5.0)); // past the widest: the slope below it
    }
}

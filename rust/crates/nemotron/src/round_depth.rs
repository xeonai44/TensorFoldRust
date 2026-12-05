//! A GPU round's head depth: all its levels while those past 4 bring a
//! tenth of the tokens, else 4 until rounds keep 5+.
//!
//! Port of `zig/src/families/nemotron/round_depth.zig` (35 lines).

/// The GPU rounds' head depth (upstream round_depth.zig:3 Depth).
pub struct Depth {
    pub levels: usize,
    pub most: usize,
    pub fixed: bool,
    /// the last rounds' kept tokens at the current depth
    pub kept: [u32; 8],
    pub seen: usize,
}

const SHALLOW: u32 = 4; // upstream round_depth.zig:10  shallow

impl Depth {
    pub fn new(levels: usize, fixed: bool) -> Depth {
        Depth {
            levels,
            most: levels,
            fixed,
            kept: [0; 8],
            seen: 0,
        }
    }

    /// (upstream round_depth.zig:12 observe)
    pub fn observe(&mut self, kept: u32) {
        self.kept[self.seen % self.kept.len()] = kept;
        self.seen += 1;
    }

    /// (upstream round_depth.zig:17 next)
    #[allow(clippy::should_implement_trait)] // upstream's name
    pub fn next(&mut self) -> usize {
        if self.fixed || self.seen < self.kept.len() || self.most <= SHALLOW as usize {
            return self.levels;
        }
        let mut all: u32 = 0;
        let mut past: u32 = 0; // tokens the levels past 4 brought
        let mut long: u32 = 0; // rounds that kept every token of a 4-level window
        for &k in &self.kept {
            all += k;
            past += k.saturating_sub(SHALLOW + 1);
            long += u32::from(k > SHALLOW); // upstream: k >= shallow + 1
        }
        let deep = self.levels > SHALLOW as usize;
        let switch_ = if deep {
            past * 10 < all
        } else {
            long * 2 > self.kept.len() as u32
        };
        if switch_ {
            self.levels = if deep { SHALLOW as usize } else { self.most };
            self.seen = 0;
        }
        self.levels
    }
}

#[cfg(test)]
mod tests {
    use super::Depth;

    /// Full keeps at a deep depth drop to 4; keeps at a dropped depth
    /// climb back to the most (upstream round_depth.zig:17 next's two
    /// switches).
    #[test]
    fn the_depth_switches_both_ways() {
        let mut d = Depth::new(8, false);
        for _ in 0..8 {
            d.observe(5);
        }
        assert_eq!(d.next(), 4); // past = 0 (nothing cleared 4's window), deep: drop
        for _ in 0..8 {
            d.observe(5);
        }
        assert_eq!(d.next(), 8); // shallow now: every round kept 5+, long*2 > 8 — climb
        assert_eq!(d.next(), 8); // the record reset, the depth stays
    }

    /// A fixed depth never moves.
    #[test]
    fn the_fixed_depth_stays() {
        let mut d = Depth::new(7, true);
        for _ in 0..16 {
            d.observe(7);
        }
        assert_eq!(d.next(), 7);
    }
}

//! TF_Q27_DFLASH_ADAPTIVE_BLOCK: a lone stream's DFlash2 block rows from its
//! landed depth; the target is unchanged.
//!
//! Port of `zig/src/native/qwen27_draft_block.zig` (112 lines).

pub const WIDE: u32 = 16;
pub const NARROW: u32 = 8;
/// Consecutive rounds landing at most [`CALM_DEPTH`] tree drafts before the
/// block narrows.
pub const CALM_ROUNDS: u32 = 8;
pub const CALM_DEPTH: u32 = 4;
/// A round landing this many tree drafts is near the narrow block's depth of
/// 7, so the block widens at once.
pub const DEEP_DEPTH: u32 = 6;

/// The block rule: start wide, narrow after a calm run, widen on one deep
/// round.
///
/// Upstream: `qwen27_draft_block.zig:13  pub const Rule`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule {
    pub rows: u32,
    pub calm: u32,
}

impl Default for Rule {
    fn default() -> Self {
        Rule {
            rows: WIDE,
            calm: 0,
        }
    }
}

impl Rule {
    /// Feed one round's landed tree drafts.
    ///
    /// Upstream: `qwen27_draft_block.zig:17  pub fn observe`.
    pub fn observe(&mut self, landed_drafts: u32) {
        if landed_drafts >= DEEP_DEPTH {
            *self = Rule::default();
        } else if landed_drafts > CALM_DEPTH {
            self.calm = 0;
        } else {
            self.calm = (self.calm + 1).min(CALM_ROUNDS);
            if self.calm == CALM_ROUNDS {
                self.rows = NARROW;
            }
        }
    }
}

/// One lone stream's rule and its proposal counts; another stream starts the
/// rule again.
///
/// Upstream: `qwen27_draft_block.zig:30  pub const Lone`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lone {
    pub enabled: bool,
    pub owner: usize,
    pub rule: Rule,
    pub narrow_rounds: u64,
    pub wide_rounds: u64,
}

impl Lone {
    /// The block rows for `stream`'s round, counting it.
    ///
    /// Upstream: `qwen27_draft_block.zig:37  pub fn rows`.
    pub fn rows(&mut self, stream: usize) -> u32 {
        if !self.enabled {
            return WIDE;
        }
        if self.owner != stream {
            self.start(stream);
        }
        if self.rule.rows == NARROW {
            self.narrow_rounds += 1;
        } else {
            self.wide_rounds += 1;
        }
        self.rule.rows
    }

    /// Feed `stream`'s round; another stream's rounds do not train it.
    ///
    /// Upstream: `qwen27_draft_block.zig:44  pub fn observe`.
    pub fn observe(&mut self, stream: usize, landed_drafts: u32) {
        if self.enabled && self.owner == stream {
            self.rule.observe(landed_drafts);
        }
    }

    /// Give the rule back, keeping the enable.
    ///
    /// Upstream: `qwen27_draft_block.zig:48  pub fn drop`.
    #[expect(
        clippy::should_implement_trait,
        reason = "mirrors upstream Lone.drop; it is an explicit reset, not a destructor"
    )]
    pub fn drop(&mut self) {
        self.start(0);
    }

    fn start(&mut self, stream: usize) {
        let enabled = self.enabled;
        *self = Lone {
            enabled,
            owner: stream,
            ..Lone::default()
        };
    }
}

/// Kept path rows that were tree drafts: row 0 is the pending token and rows
/// past `tree_rows` are copies.
///
/// Upstream: `qwen27_draft_block.zig:58  pub fn landed`.
pub fn landed(path: &[u32], tree_rows: usize) -> u32 {
    let mut n: u32 = 0;
    for &row in path {
        n += u32::from(row >= 1 && row as usize <= tree_rows);
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    fn replay(history: &[u32]) -> Rule {
        let mut r = Rule::default();
        for &depth in history {
            r.observe(depth);
        }
        r
    }

    /// Mirrors qwen27_draft_block.zig:70: stays wide until eight consecutive
    /// calm rounds.
    #[test]
    fn stays_wide_until_eight_calm_rounds() {
        assert_eq!(replay(&[2, 3, 1, 4, 0, 2, 3]).rows, WIDE);
        assert_eq!(replay(&[2, 3, 1, 4, 0, 2, 3, 4]).rows, NARROW);
        assert_eq!(replay(&[2, 3, 1, 5, 0, 2, 3, 4]).rows, WIDE);
    }

    /// Mirrors qwen27_draft_block.zig:76: a depth of five holds the block and
    /// one deep round widens it.
    #[test]
    fn a_depth_of_five_holds_and_a_deep_round_widens() {
        let mut calm = vec![2u32; 8];
        let seven = [1u32; 7];
        let eight = [1u32; 8];
        calm.push(5);
        assert_eq!(replay(&calm).rows, NARROW);
        calm.pop();
        calm.push(6);
        assert_eq!(replay(&calm).rows, WIDE);
        let mut deep = calm.clone();
        deep.extend_from_slice(&seven);
        assert_eq!(replay(&deep).rows, WIDE);
        deep.extend_from_slice(&eight);
        assert_eq!(replay(&deep).rows, NARROW);
    }

    /// Mirrors qwen27_draft_block.zig:86: off is always the wide block and
    /// counts nothing.
    #[test]
    fn off_is_always_wide_and_counts_nothing() {
        let mut l = Lone::default();
        for _ in 0..32 {
            assert_eq!(l.rows(7), WIDE);
            l.observe(7, 0);
        }
        assert_eq!(l.narrow_rounds + l.wide_rounds, 0);
        assert_eq!(l.rule.rows, WIDE);
    }

    /// Mirrors qwen27_draft_block.zig:96: a new stream starts wide and another
    /// stream's rounds do not train it.
    #[test]
    fn a_new_stream_starts_wide_and_others_do_not_train_it() {
        let mut l = Lone {
            enabled: true,
            ..Lone::default()
        };
        let _ = l.rows(1);
        for _ in 0..8 {
            l.observe(1, 1);
        }
        assert_eq!(l.rows(1), NARROW);
        l.observe(2, 9);
        assert_eq!(l.rows(1), NARROW);
        assert_eq!(l.rows(2), WIDE);
        l.drop();
        assert_eq!(l.owner, 0);
        assert!(l.enabled);
    }

    /// Mirrors qwen27_draft_block.zig:109: landed counts tree rows only.
    #[test]
    fn landed_counts_tree_rows_only() {
        assert_eq!(landed(&[0, 1, 3, 9], 4), 2);
        assert_eq!(landed(&[0], 15), 0);
    }
}

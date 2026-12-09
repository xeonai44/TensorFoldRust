//! Long reasoning loops: a passage repeated verbatim, found from where each
//! `gram`-token run of the reasoning ended.
//!
//! Port of `zig/src/core/lanes/long_loop.zig` (115 lines).

use tensorfold_core::wyhash::Wyhash;
use std::collections::HashMap;

/// Tokens a run is hashed over; the shortest period looked for (shorter
/// ones are the stream's short cycles).
pub const GRAM: usize = 32;
/// The shortest period this index looks for.
pub const MIN_PERIOD: usize = 9;
/// The repeat that fires: a whole period, and at least this many tokens, each
/// equal to the one a period before.
pub const MIN_REPEAT: usize = 1024;

/// Each indexed run's end chained to the previous end with the same hash
/// (upstream long_loop.zig:12 Index).
#[derive(Default)]
pub struct Index {
    last: HashMap<u64, u32>,
    /// prev[n]: the previous end with run n's hash (0: none)
    prev: Vec<u32>,
    /// positions indexed so far: run ends in [gram, upto]
    upto: usize,
}

/// The token at a position of the two-window view (the head is the
/// committed prefix, the tail the window).
fn at(head: &[u32], tail: &[u32], i: usize) -> u32 {
    if i < head.len() {
        head[i]
    } else {
        tail[i - head.len()]
    }
}

/// The run of `GRAM` tokens ending at position n (upstream long_loop.zig:67
/// hash).
fn hash(head: &[u32], tail: &[u32], n: usize) -> u64 {
    let mut h = Wyhash::init(0x6c6f_6f70);
    for i in n - GRAM..n {
        h.update(&at(head, tail, i).to_ne_bytes());
    }
    h.final_()
}

impl Index {
    /// Reserve every possible new run before publishing tokens or changing
    /// the index's logical state (upstream long_loop.zig:23 reserve).
    pub fn reserve(&mut self, upto: usize) {
        if upto <= self.upto {
            return;
        }
        self.prev.reserve(upto - self.prev.len());
        let first = self.upto.max(GRAM - 1);
        if upto > first {
            self.last.reserve(upto - first);
        }
    }

    /// Index every run end up to `tokens.len` (tokens: emitted, committed
    /// only) (upstream long_loop.zig:31 add).
    pub fn add(&mut self, tokens: &[u32]) {
        self.reserve(tokens.len());
        self.add_assume_capacity(tokens);
    }

    /// Commit runs after `reserve` succeeded, without an allocation that
    /// could fail after token publication (upstream long_loop.zig:37
    /// addAssumeCapacity).
    pub fn add_assume_capacity(&mut self, tokens: &[u32]) {
        while self.upto < tokens.len() {
            self.upto += 1;
            self.prev.push(0);
            if self.upto < GRAM {
                continue;
            }
            let key = hash(tokens, &[], self.upto);
            let entry = self.last.entry(key).or_insert(0);
            self.prev[self.upto - 1] = *entry;
            *entry = self.upto as u32;
        }
    }

    /// The period back to the run's latest end `MIN_PERIOD`+ back, if
    /// max(period, MIN_REPEAT) tokens repeat it (upstream long_loop.zig:49
    /// cycleAt).
    pub fn cycle_at(&self, head: &[u32], tail: &[u32], n: usize) -> Option<u32> {
        if n < GRAM + MIN_PERIOD {
            return None;
        }
        let mut q: u32 = *self.last.get(&hash(head, tail, n))?;
        while q > 0 && q as usize + MIN_PERIOD > n {
            q = self.prev[q as usize - 1];
        }
        if q == 0 {
            return None;
        }
        let p = n - q as usize;
        let need = p.max(MIN_REPEAT);
        if n < need + p {
            return None;
        }
        for k in 1..need + 1 {
            if at(head, tail, n - k) != at(head, tail, n - k - p) {
                return None;
            }
        }
        Some(p as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::test_rng::Rng;

    /// Where the cycle fires in `prefix` unrelated tokens then a
    /// `period`-token passage repeated, `step` tokens a round (upstream's
    /// fireAt).
    fn fire_at(prefix: usize, period: usize, total: usize, step: usize) -> Option<usize> {
        let mut rng = Rng::new(period as u64);
        let mut tokens: Vec<u32> = Vec::new();
        for _ in 0..prefix {
            tokens.push((rng.less_than(u32::MAX)));
        }
        let passage: Vec<u32> = (0..period).map(|_| (rng.less_than(u32::MAX))).collect();
        while tokens.len() < total {
            tokens.push(passage[(tokens.len() - prefix) % period]);
        }
        let mut x = Index::default();
        let mut done: usize = 0;
        while done < total {
            let w = step.min(total - done);
            let head = &tokens[..done];
            for i in 0..w {
                if let Some(p) = x.cycle_at(head, &tokens[done..][..w], done + i + 1) {
                    assert_eq!(p as usize, period);
                    return Some(done + i + 1);
                }
            }
            done += w;
            x.add(&tokens[..done]);
        }
        None
    }

    #[test]
    fn a_repeated_passage_fires_once_a_whole_period_and_1024_tokens_repeat_at_the_same_token_in_windows() {
        // upstream long_loop.zig:100's test
        // 4,500-token passage: fires when its second copy completes
        assert_eq!(fire_at(3000, 4500, 20000, 1), Some(3000 + 2 * 4500));
        assert_eq!(fire_at(3000, 4500, 20000, 6), Some(3000 + 2 * 4500));
        // 100-token passage: 1,024 repeated tokens past its first copy
        assert_eq!(fire_at(500, 100, 5000, 1), Some(500 + 100 + 1024));
        assert_eq!(fire_at(500, 100, 5000, 6), Some(500 + 100 + 1024));
    }

    #[test]
    fn no_long_cycle_in_text_that_does_not_repeat_or_that_repeats_less_than_the_rule_asks() {
        // upstream long_loop.zig:110's test
        assert_eq!(fire_at(20000, 1, 20000, 1), None);
        // a 3,000-token passage written twice but cut 1 token short of its
        // second copy
        assert_eq!(fire_at(100, 3000, 100 + 2 * 3000 - 1, 6), None);
    }
}

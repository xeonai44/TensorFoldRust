//! How often the 27B's drafted nodes land, by their own log-probability:
//! greedy rounds' counts kept apart.
//!
//! Port of `zig/src/native/qwen27_landing.zig` (57 lines).

/// The landing counts: greedy rounds', then every round's: offered, landed.
///
/// Upstream: `qwen27_landing.zig:4  pub const Landing`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Landing {
    pub counts: [[[f64; 2]; 16]; 2],
}

impl Landing {
    /// The count bucket of a node's own log-probability: half-nat steps, at
    /// most 15.
    fn bucket(own: f64) -> usize {
        ((-own / 0.5).floor().max(0.0) as usize).min(15)
    }

    /// A node offered with its parent row kept; `keyed`: a sampled round,
    /// which the greedy counts skip.
    ///
    /// Upstream: `qwen27_landing.zig:12  pub fn observe`.
    pub fn observe(&mut self, keyed: bool, own: f64, landed: bool) {
        for table in &mut self.counts[usize::from(keyed)..] {
            let x = &mut table[Self::bucket(own)];
            x[0] += 1.0;
            if landed {
                x[1] += 1.0;
            }
        }
    }

    /// A cost-pruned lone proposal's observations do not describe an unpriced
    /// shared tree or its lone tail.
    ///
    /// Upstream: `qwen27_landing.zig:21  pub fn observeFor`.
    pub fn observe_for(&mut self, shared: bool, keyed: bool, own: f64, landed: bool) {
        if !shared {
            self.observe(keyed, own, landed);
        }
    }

    /// The chance for a shared or lone node.
    ///
    /// Upstream: `qwen27_landing.zig:25  pub fn chanceFor`.
    pub fn chance_for(&self, shared: bool, keyed: bool, own: f64) -> f64 {
        if shared {
            own.exp()
        } else {
            self.chance(keyed, own)
        }
    }

    /// A node's chance of landing given its parent: its bucket's counts,
    /// e^own as the prior.
    ///
    /// Upstream: `qwen27_landing.zig:30  pub fn chance`.
    pub fn chance(&self, keyed: bool, own: f64) -> f64 {
        let x = self.counts[usize::from(keyed)][Self::bucket(own)];
        (x[1] + 2.0 * own.exp()) / (x[0] + 2.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors qwen27_landing.zig:36: sampled rounds' landings move sampled
    /// streams' chances alone.
    #[test]
    fn sampled_rounds_landings_move_sampled_streams_chances_alone() {
        let mut l = Landing::default();
        for _ in 0..40 {
            l.observe(false, -0.2, true);
        }
        let greedy = l.chance(false, -0.2);
        let every = l.chance(true, -0.2);
        assert_eq!(greedy, every); // greedy rounds count for both
        for _ in 0..400 {
            l.observe(true, -0.2, false);
        }
        assert_eq!(greedy, l.chance(false, -0.2));
        assert!(l.chance(true, -0.2) < 0.1 * greedy);
        assert_eq!(Landing::bucket(-30.0), 15);
    }

    /// Mirrors qwen27_landing.zig:48: shared tails do not train the lone
    /// proposal's landing counts.
    #[test]
    fn shared_tails_do_not_train_the_lone_proposals_counts() {
        let mut l = Landing::default();
        l.observe_for(false, false, -0.25, true);
        let before = l;
        for keyed in [false, true] {
            for _ in 0..200 {
                l.observe_for(true, keyed, -0.25, false);
            }
        }
        assert_eq!(before, l);
        l.observe_for(false, true, -0.25, false);
        assert_eq!(before.chance(false, -0.25), l.chance(false, -0.25));
        assert!(l.chance(true, -0.25) < before.chance(true, -0.25));
    }
}

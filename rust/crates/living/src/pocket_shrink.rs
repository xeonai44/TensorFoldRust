//! A provisional removal changes only a new neuron's input row; rejection
//! restores that row's exact bits.
//!
//! Partial port of `zig/src/living/pocket_shrink.zig` (59 lines): the action
//! and state. `act` needs the Pocket owner (`p: anytype`), which is not
//! ported yet.

/// What a shrink step asks for.
///
/// Upstream: `pocket_shrink.zig:3  pub const Action`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Action {
    #[default]
    None,
    Next,
    Keep,
    Restore,
}

/// The one staged removal.
///
/// Upstream: `pocket_shrink.zig:4  pub const State`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    pub at: usize,
    pub pending: bool,
    pub used: usize,
    /// The neuron's input row before the provisional zeroing.
    pub up: Vec<f32>,
}

impl State {
    /// Clears the staged position.
    ///
    /// Upstream: `pocket_shrink.zig:9  pub fn reset`.
    pub fn reset(&mut self) {
        self.at = 0;
        self.pending = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the reset leaving the saved row
    /// and count alone.
    #[test]
    fn the_reset_clears_only_the_staged_position() {
        let mut s = State {
            at: 3,
            pending: true,
            used: 9,
            up: vec![1.0, 2.0],
        };
        s.reset();
        assert_eq!(s.at, 0);
        assert!(!s.pending);
        assert_eq!(s.used, 9);
        assert_eq!(s.up, [1.0, 2.0]);
        assert_eq!(Action::default(), Action::None);
    }
}

//! Per-lane logical position, reset at admission and advanced only by
//! committed prompt rows and audio frames.
//!
//! Port of `zig/src/families/drama3/kv_state.zig` (17 lines).

/// One lane's logical position.
///
/// Upstream: `kv_state.zig:3  pub const State`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub prompt: usize,
    pub frames: usize,
    pub started: bool,
}

impl State {
    /// Resets the lane to admission's state.
    ///
    /// Upstream: `kv_state.zig:8  pub fn reset`.
    pub fn reset(&mut self) {
        *self = State::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors kv_state.zig:13: a reused lane starts at the same logical state
    /// as a fresh lane.
    #[test]
    fn a_reused_lane_starts_at_the_same_logical_state_as_a_fresh_lane() {
        let mut s = State {
            prompt: 128,
            frames: 9,
            started: true,
        };
        s.reset();
        assert_eq!(s, State::default());
    }
}

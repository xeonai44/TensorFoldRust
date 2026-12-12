//! The MTP prompt's tap scope: a boundary is local only when it crosses a
//! prompt chunk, and restoring it never rewinds the target epoch.
//!
//! Port of `zig/src/families/qwen3_5/cuda_mtp_prompt.zig` (52 lines).

/// The prompt's MTP mode.
///
/// Upstream: `cuda_mtp_prompt.zig:3  pub const Mode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Normal,
    Mtp,
    MtpDirect,
    None,
}

/// The tap state: the mode, the boundary and the target epoch.
///
/// Upstream: `cuda_mtp_prompt.zig:5  pub const State`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub mode: Mode,
    pub from: Option<usize>,
    pub epoch: u64,
}

/// The mode and boundary a scope restores.
///
/// Upstream: `cuda_mtp_prompt.zig:10  pub const TapConfig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapConfig {
    pub mode: Mode,
    pub from: Option<usize>,
}

impl State {
    /// Sets the mode for a prompt of `end` rows, returning the previous config.
    ///
    /// Upstream: `cuda_mtp_prompt.zig:12  pub fn setForPrompt`.
    pub fn set_for_prompt(
        &mut self,
        from: Option<usize>,
        end: usize,
        direct: bool,
        taps: bool,
    ) -> TapConfig {
        let previous = TapConfig {
            mode: self.mode,
            from: self.from,
        };
        self.mode = if let Some(boundary) = from {
            if end <= boundary {
                Mode::None
            } else if direct {
                Mode::MtpDirect
            } else {
                Mode::Mtp
            }
        } else if taps {
            if direct { Mode::MtpDirect } else { Mode::Mtp }
        } else {
            Mode::Normal
        };
        self.from = from;
        previous
    }

    /// Restores a scope's mode and boundary, leaving the epoch.
    ///
    /// Upstream: `cuda_mtp_prompt.zig:21  pub fn restoreTapConfig`.
    pub fn restore_tap_config(&mut self, previous: TapConfig) {
        self.mode = previous.mode;
        self.from = previous.from;
    }

    /// The local tap row for a chunk starting at `start` of `rows`, or None when
    /// the boundary does not cross it.
    ///
    /// Upstream: `cuda_mtp_prompt.zig:26  pub fn tapFrom`.
    pub fn tap_from(&self, start: usize, rows: usize) -> Option<usize> {
        let boundary = self.from?;
        if boundary <= start {
            return None;
        }
        let offset = boundary - start;
        if offset < rows { Some(offset) } else { None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors cuda_mtp_prompt.zig:34: the MTP tap boundary is local only when
    /// it crosses a prompt chunk.
    #[test]
    fn the_tap_boundary_is_local_only_across_a_chunk() {
        let state = State {
            from: Some(4096),
            ..State::default()
        };
        assert_eq!(state.tap_from(0, 4096), None);
        assert_eq!(state.tap_from(4094, 2), None);
        assert_eq!(state.tap_from(4094, 3), Some(2));
        assert_eq!(state.tap_from(4096, 8), None);
        assert_eq!(state.tap_from(4094, 0), None);
    }

    /// Mirrors cuda_mtp_prompt.zig:43: the prompt tap scope restores mode and
    /// boundary without rewinding the target epoch.
    #[test]
    fn the_scope_restores_without_rewinding_the_epoch() {
        let mut state = State {
            epoch: 7,
            ..State::default()
        };
        let previous = state.set_for_prompt(Some(4096), 4096, false, true);
        assert_eq!(state.mode, Mode::None);
        state.epoch += 1;
        state.restore_tap_config(previous);
        assert_eq!(state.mode, Mode::Normal);
        assert_eq!(state.from, None);
        assert_eq!(state.epoch, 8);
        // the no-boundary modes
        let mut state = State::default();
        state.set_for_prompt(None, 10, false, true);
        assert_eq!(state.mode, Mode::Mtp);
        state.set_for_prompt(None, 10, true, true);
        assert_eq!(state.mode, Mode::MtpDirect);
        state.set_for_prompt(None, 10, false, false);
        assert_eq!(state.mode, Mode::Normal);
        state.set_for_prompt(Some(4), 10, true, false);
        assert_eq!(state.mode, Mode::MtpDirect);
    }
}

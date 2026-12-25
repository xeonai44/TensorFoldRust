//! The opt-in speech output flags, parsed beside the serve parser's own flag
//! dispatch.
//!
//! Port of `zig/src/server/speech_cli.zig` (29 lines).

/// Upstream: `flags` (speech_cli.zig:5).
pub const FLAGS: [&str; 1] = ["--speech-speed"];

/// Upstream: `Flags` (speech_cli.zig:9).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flags {
    /// `--speech-speed`: a speech request's `speed` from 0.25 to 4 stretches
    /// the finished take.
    pub speed: bool,
}

/// True when `name` is a speech output flag, now set.
///
/// Upstream: `apply` (speech_cli.zig:17).
pub fn apply(flags: &mut Flags, name: &str) -> bool {
    if name != "--speech-speed" {
        return false;
    }
    flags.speed = true;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `speech_cli.zig:24  test "speech CLI: --speech-speed
    /// defaults off and is a switch"`.
    #[test]
    fn speech_speed_defaults_off_and_is_a_switch() {
        let mut flags = Flags::default();
        assert!(!flags.speed);
        assert!(apply(&mut flags, "--speech-speed"));
        assert!(flags.speed);
        assert!(!apply(&mut flags, "--speech-speed=1"));
        assert!(!apply(&mut flags, "--other"));
        assert_eq!(FLAGS, ["--speech-speed"]);
    }
}

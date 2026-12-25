//! The opt-in voice flags of a speech server, parsed beside the serve
//! parser's own flag dispatch.
//!
//! Port of `zig/src/server/voice_cli.zig` (37 lines).

use crate::cli_flag::{Flag, Kind};

/// Upstream: `voice_cli.zig:5  pub const flags`.
pub const FLAGS: [Flag<'static>; 2] = [
    Flag { name: "--request-voices", kind: Kind::StoreTrue, choices: &[], native: true, advertised: true, native_values: None, path: false },
    Flag { name: "--manage-voices", kind: Kind::StoreTrue, choices: &[], native: true, advertised: true, native_values: None, path: false },
];

/// Upstream: `voice_cli.zig:11  pub const Flags`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flags {
    /// `--request-voices`: a speech request's `voice` may be an attested voice
    /// object instead of a catalog name.
    pub inline_voices: bool,
    /// `--manage-voices`: admin keys add and delete catalog voices.
    pub manage: bool,
}

/// True when `name` is a voice flag, now set.
///
/// Upstream: `voice_cli.zig:26  pub fn apply`.
pub fn apply(f: &mut Flags, name: &str) -> bool {
    if name == "--request-voices" {
        f.inline_voices = true;
    } else if name == "--manage-voices" {
        f.manage = true;
    } else {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `voice_cli.zig:31` (the parse part is exercised through cli_test).
    #[test]
    fn voice_cli_flags_default_off_and_are_switches() {
        let mut f = Flags::default();
        assert!(!f.inline_voices && !f.manage);
        assert!(apply(&mut f, "--request-voices"));
        assert!(f.inline_voices && !f.manage);
        assert!(apply(&mut f, "--manage-voices"));
        assert!(f.inline_voices && f.manage);
        assert!(!apply(&mut f, "--other"));
        assert_eq!(FLAGS.len(), 2);
    }
}

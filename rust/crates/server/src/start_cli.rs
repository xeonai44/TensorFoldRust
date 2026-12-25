//! `tensorfold start`: pick a fitting checkpoint, consent to its pull, serve
//! it and prove one reply.
//!
//! Port of the pure surfaces of `zig/src/server/start_cli.zig` (291 lines):
//! usage/help, argument parsing, the native sibling path and the first-reply
//! token budget. The registry-driven selection, pull consent and serve-child
//! loop wait on `checkpoint_cli` (which is absent from this source tree) and
//! the full serve parser.

/// Upstream: `start_cli.zig:19  pub const usage`.
pub const USAGE: &str = "usage: tensorfold start [--yes] [--check] [--startup-timeout SECONDS]\n";
/// Upstream: `start_cli.zig:20  const first_reply_tokens`.
pub const FIRST_REPLY_TOKENS: i64 = 256;
/// Upstream: `start_cli.zig:117  const windows`.
pub const WINDOWS: bool = cfg!(windows);
/// Upstream: `start_cli.zig:123  pub fn main` help epilogue.
pub const HELP_TAIL: &str = "Pick the largest catalog model that fits this machine, ask before any download, serve on loopback, and send one reply.\n--yes consents to the registered download; without it a non-interactive run downloads nothing.\n--check stops the server after a successful first reply and uses a private temporary key; persistent mode requires TENSORFOLD_API_KEY.\n";

/// Upstream: `start_cli.zig:40  const Args`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Args {
    pub yes: bool,
    pub check: bool,
    pub startup_timeout: Option<f64>,
    pub help: bool,
}

/// Upstream: `start_cli.zig:42  fn parse`.
#[must_use]
pub fn parse(args: &[&str]) -> Option<Args> {
    let mut out = Args::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i];
        if arg == "--yes" {
            out.yes = true;
        } else if arg == "--check" {
            out.check = true;
        } else if arg == "--help" || arg == "-h" {
            out.help = true;
        } else if arg == "--startup-timeout" {
            i += 1;
            if i == args.len() {
                return None;
            }
            let seconds = args[i].parse::<f64>().ok()?;
            if !(seconds > 0.0 && seconds <= 3600.0) {
                return None;
            }
            out.startup_timeout = Some(seconds);
        } else {
            return None;
        }
        i += 1;
    }
    Some(out)
}

/// CUDA's low-level `tensorfold` routes start to its native serving sibling,
/// never back to itself.
///
/// Upstream: `start_cli.zig:70  pub fn nativeSibling`.
#[must_use]
pub fn native_sibling(current: &str) -> String {
    let base = current.rsplit('/').next().unwrap_or(current);
    let sibling = if base.eq_ignore_ascii_case("tensorfold") {
        "tensorfold-native"
    } else if base.eq_ignore_ascii_case("tensorfold.exe") {
        "tensorfold-native.exe"
    } else {
        return current.to_string();
    };
    let directory = current.rsplit_once('/').map_or(".", |(d, _)| d);
    let dir_base = directory.rsplit('/').next().unwrap_or(directory);
    if dir_base.eq_ignore_ascii_case("bin") {
        let prefix = directory
            .rsplit_once('/')
            .map_or(".", |(p, _)| p);
        return if prefix == "." && !directory.starts_with('.') {
            format!("./native/bin/{sibling}")
        } else {
            format!("{prefix}/native/bin/{sibling}")
        };
    }
    format!("{directory}/{sibling}")
}

/// Upstream: `start_cli.zig:107  pub fn command`'s parse/help prologue only.
///
/// # Errors
/// The writers' I/O error.
pub fn command_help(out: &mut dyn std::io::Write, err: &mut dyn std::io::Write, argv: &[&str]) -> std::io::Result<Option<u8>> {
    let Some(args) = parse(argv) else {
        err.write_all(USAGE.as_bytes())?;
        return Ok(Some(2));
    };
    if args.help {
        out.write_all(format!("{USAGE}{HELP_TAIL}").as_bytes())?;
        return Ok(Some(0));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: parse accepts the flags and refuses unknown or out-of-range values.
    #[test]
    fn start_parse_accepts_yes_check_and_bounded_startup_timeout() {
        assert_eq!(
            parse(&[]),
            Some(Args { yes: false, check: false, startup_timeout: None, help: false })
        );
        assert_eq!(
            parse(&["--yes", "--check", "--startup-timeout", "30"]),
            Some(Args { yes: true, check: true, startup_timeout: Some(30.0), help: false })
        );
        assert!(parse(&["-h"]).unwrap().help);
        assert_eq!(parse(&["--bogus"]), None);
        assert_eq!(parse(&["--startup-timeout"]), None);
        assert_eq!(parse(&["--startup-timeout", "0"]), None);
        assert_eq!(parse(&["--startup-timeout", "3601"]), None);
        assert_eq!(parse(&["--startup-timeout", "nan"]), None);
        assert_eq!(FIRST_REPLY_TOKENS, 256);
    }

    /// Port-added: the native sibling rule maps CUDA's `bin/tensorfold` to
    /// `native/bin/tensorfold-native` and leaves other names alone.
    #[test]
    fn native_sibling_maps_the_low_level_binary_to_its_native_sibling() {
        assert_eq!(
            native_sibling("/opt/tf/bin/tensorfold"),
            "/opt/tf/native/bin/tensorfold-native"
        );
        assert_eq!(
            native_sibling("/opt/tf/bin/tensorfold.exe"),
            "/opt/tf/native/bin/tensorfold-native.exe"
        );
        assert_eq!(native_sibling("/opt/tf/tensorfold"), "/opt/tf/tensorfold-native");
        assert_eq!(native_sibling("/opt/tf/other"), "/opt/tf/other");
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(command_help(&mut out, &mut err, &["--help"]).unwrap(), Some(0));
        assert!(String::from_utf8(out).unwrap().contains("--check"));
        assert_eq!(command_help(&mut Vec::new(), &mut err, &["bad"]).unwrap(), Some(2));
    }
}

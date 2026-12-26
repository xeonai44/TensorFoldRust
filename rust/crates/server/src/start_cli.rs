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

/// The consent question written to stderr before reading stdin.
/// Upstream: `start_cli.zig:155`.
pub const CONSENT_PROMPT: &str = "Download these model weights? [y/N] ";
/// One GiB in bytes (`sys.machine.gib`, `machine.zig:6`).
pub const GIB: u64 = 1 << 30;

/// Whether a consent line agrees to the download: `y` or `yes`, ignoring
/// ASCII case, with spaces, tabs and carriage returns trimmed.
///
/// Upstream: `start_cli.zig:157-158` in `run`.
#[must_use]
pub fn consent_answer(line: Option<&str>) -> bool {
    let answer = line.unwrap_or("").trim_matches([' ', '\t', '\r']);
    answer.eq_ignore_ascii_case("y") || answer.eq_ignore_ascii_case("yes")
}

/// Model weight bytes as GiB.
///
/// Upstream: `start_cli.zig:261  fn gibs`.
#[must_use]
pub fn gibs(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

/// Write the tail of a failed server's log: one line as `Last server log
/// line: ...`, several under `Last server log lines:` indented by two
/// spaces, then flush.
///
/// Upstream: `start_cli.zig:254  fn lastLines`.
///
/// # Errors
/// The writer's I/O error.
pub fn last_lines(err: &mut dyn std::io::Write, tail: &[&str]) -> std::io::Result<()> {
    if tail.len() == 1 {
        writeln!(err, "Last server log line: {}", tail[0])?;
    }
    if tail.len() > 1 {
        writeln!(err, "Last server log lines:")?;
        for line in tail {
            writeln!(err, "  {line}")?;
        }
    }
    err.flush()
}

/// One progress line to `w`, flushed.
///
/// Upstream: `start_cli.zig:265  fn say` (the format is applied by the
/// caller; upstream appends `"\n"` and flushes).
///
/// # Errors
/// The writer's I/O error.
pub fn say(w: &mut dyn std::io::Write, line: &str) -> std::io::Result<()> {
    writeln!(w, "{line}")?;
    w.flush()
}

/// One `tensorfold start: ...` refusal to stderr, flushed, returning `code`.
///
/// Upstream: `start_cli.zig:270  fn fail`.
///
/// # Errors
/// The writer's I/O error.
pub fn fail(err: &mut dyn std::io::Write, code: u8, message: &str) -> std::io::Result<u8> {
    writeln!(err, "tensorfold start: {message}")?;
    err.flush()?;
    Ok(code)
}

/// CUDA's low-level `tensorfold` routes start to its native serving sibling,
/// never back to itself.
///
/// Upstream: `start_cli.zig:81  pub fn nativeSibling`.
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

    /// Port-added: consent accepts only y/yes in ASCII case, trimming the
    /// same blanks as `start_cli.zig:157`.
    #[test]
    fn consent_answer_accepts_only_y_or_yes_trimmed() {
        for yes in ["y", "Y", "yes", "YeS", " y \r", "\tyes\t", "YES\r"] {
            assert!(consent_answer(Some(yes)), "{yes:?}");
        }
        for no in [None, Some(""), Some("  "), Some("n"), Some("no"), Some("ye"), Some("yess"), Some("true")] {
            assert!(!consent_answer(no), "{no:?}");
        }
        assert_eq!(CONSENT_PROMPT, "Download these model weights? [y/N] ");
    }

    /// Port-added: bytes convert to GiB with 2^30, so the download line's
    /// `{d:.1} GiB` matches `start_cli.zig:151`.
    #[test]
    fn gibs_converts_bytes_with_one_gib_as_1073741824() {
        assert_eq!(GIB, 1_073_741_824);
        assert!((gibs(0) - 0.0).abs() < f64::EPSILON);
        assert!((gibs(GIB) - 1.0).abs() < f64::EPSILON);
        assert!((gibs(5 * GIB) - 5.0).abs() < f64::EPSILON);
        assert!((gibs(1_610_612_736) - 1.5).abs() < f64::EPSILON);
        assert_eq!(format!("{:.1}", gibs(1_610_612_736)), "1.5");
    }

    /// Port-added: `lastLines` prints one line inline, several under a
    /// heading with two-space indents, and nothing for an empty tail.
    #[test]
    fn last_lines_prints_one_inline_and_many_indented() {
        let mut err = Vec::new();
        last_lines(&mut err, &[]).unwrap();
        assert!(err.is_empty());
        last_lines(&mut err, &["boom"]).unwrap();
        assert_eq!(String::from_utf8(err.clone()).unwrap(), "Last server log line: boom\n");
        err.clear();
        last_lines(&mut err, &["first", "second"]).unwrap();
        assert_eq!(
            String::from_utf8(err).unwrap(),
            "Last server log lines:\n  first\n  second\n"
        );
    }

    /// Port-added: `say` appends a newline; `fail` prefixes
    /// `tensorfold start: ` and returns the code unchanged.
    #[test]
    fn say_and_fail_write_exact_lines_and_return_the_code() {
        let mut out = Vec::new();
        say(&mut out, "Selected Model, 4-bit: Org/Model").unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "Selected Model, 4-bit: Org/Model\n"
        );
        let mut err = Vec::new();
        assert_eq!(fail(&mut err, 2, "nothing was downloaded").unwrap(), 2);
        assert_eq!(
            String::from_utf8(err).unwrap(),
            "tensorfold start: nothing was downloaded\n"
        );
        let mut err = Vec::new();
        assert_eq!(fail(&mut err, 1, "pull m failed").unwrap(), 1);
        assert_eq!(String::from_utf8(err).unwrap(), "tensorfold start: pull m failed\n");
    }
}

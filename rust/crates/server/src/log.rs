//! Server output: ``[tensorfold]`` lines on stdout, and the live status
//! line they clear first.
//!
//! Port of `zig/src/server/log.zig` (117 lines). The upstream writer
//! rides a raw fd-1 write under a mutex; the port locks stdout. The
//! Conn-bound `keySuffix`/`request` access lines land with the axum
//! access-log middleware (the http_conn replacement, ADR-004) — they
//! need the request's peer and line, which the routes layer owns.

use std::io::Write;
use std::sync::Mutex;

/// The live line is on screen; the newest write ended its line, so a
/// redraw cannot split it; the server's silent switch (upstream
/// log.zig:9-11 shown, line_start, quiet).
#[derive(Default)]
struct State {
    shown: bool,
    line_start: bool,
    quiet: bool,
}

static STATE: Mutex<State> = Mutex::new(State {
    shown: false,
    line_start: true,
    quiet: false,
});

const CLEAR: &str = "\r\x1b[2K";

/// The server's output switch (upstream log.zig:14 init).
pub fn init(silent: bool) {
    let mut s = STATE.lock().unwrap();
    s.quiet = silent;
}

fn write_out(bytes: &str) {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(bytes.as_bytes());
    let _ = out.flush();
}

/// One ``[tensorfold] ...`` line (upstream log.zig:25 line — the port's
/// call sites preformat with format!, so the text arrives whole; a
/// test's stdout is the build runner's channel, so tests stay quiet).
pub fn line(text: &str) {
    if STATE.lock().unwrap().quiet || cfg!(test) {
        return;
    }
    raw(&format!("[tensorfold] {text}\n"));
}

/// Text as given, the live line cleared first (upstream log.zig:34
/// raw).
pub fn raw(text: &str) {
    let mut s = STATE.lock().unwrap();
    if s.shown {
        write_out(CLEAR);
        s.shown = false;
    }
    write_out(text);
    if !text.is_empty() {
        s.line_start = text.ends_with('\n');
    }
}

/// Redraws the status line unless a log line is half written (upstream
/// log.zig:45 status).
pub fn status(text: &str, width: usize) {
    let mut s = STATE.lock().unwrap();
    if !s.line_start {
        return;
    }
    write_out(CLEAR);
    // upstream cuts a byte length (log.zig:49); the port walks the cut
    // back to a char boundary where upstream would fault
    let mut keep = text.len().min(usize::max(20, width).saturating_sub(1));
    while keep > 0 && !text.is_char_boundary(keep) {
        keep -= 1;
    }
    write_out(&text[..keep]);
    s.shown = true;
}

pub fn clear_status() {
    let mut s = STATE.lock().unwrap();
    if s.shown {
        write_out(CLEAR);
    }
    s.shown = false;
}

/// ``refused <id>: <message>``, the message cut to 300 characters: why
/// a request got an error reply (upstream log.zig:69 refused — the cut
/// rides reply_text.after_chars, so a character never splits).
pub fn refused(id: &str, message: &str) -> String {
    // after_chars is the tail past 300 characters; the cut is the head
    // before it (upstream log.zig:71 message[0..len - tail.len])
    let tail = crate::reply_text::after_chars(message, 300);
    let head = &message[..message.len() - tail.len()];
    format!("refused {id}: {head}")
}

/// ``ended <id> reason=...``: a request that ends without its reply,
/// because its client left (``why`` None) or it failed (upstream
/// log.zig:75 ended).
pub fn ended(id: &str, why: Option<&str>, prompt: usize, tokens: usize, after: f64) -> String {
    let reason = match why {
        Some(e) => format!("error ({e})"),
        None => "client-left".to_string(),
    };
    format!("ended {id} reason={reason} prompt={prompt} tokens={tokens} after={after:.2}s")
}

/// One argument of a log line under `--confidential`: fixed words, a
/// number/bool, a server-made id (`Safe`), or text the request supplied
/// (`Text`, never shown).
#[derive(Clone, Copy, Debug)]
pub enum Withheld<'a> {
    Safe(&'a str),
    Text(&'a str),
    Num(i64),
    Float(f64),
    Bool(bool),
}

/// A log line's fixed words under `--confidential`: `{:?}` markers of
/// `Withheld` arguments are kept when safe and show `-` for request text.
/// (Upstream `log.zig:103  pub fn withheld` formats with comptime type
/// inspection; the port's call sites pass the typed arguments.)
pub fn withheld(fmt: &str, args: &[Withheld<'_>]) -> String {
    let mut out = String::new();
    let mut rest = fmt;
    let mut next = 0usize;
    while let Some(at) = rest.find('{') {
        if rest[at..].starts_with("{{") {
            out.push_str(&rest[..at + 1]);
            rest = &rest[at + 2..];
            continue;
        }
        let Some(end) = rest[at..].find('}') else {
            break;
        };
        out.push_str(&rest[..at]);
        let Some(arg) = args.get(next) else {
            out.push_str(&rest[at..]);
            rest = "";
            break;
        };
        next += 1;
        match arg {
            Withheld::Safe(t) => out.push_str(t),
            Withheld::Text(_) => out.push('-'),
            Withheld::Num(n) => out.push_str(&n.to_string()),
            Withheld::Float(x) => out.push_str(&format!("{x}")),
            Withheld::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        }
        rest = &rest[at + end + 1..];
    }
    out.push_str(rest);
    out
}

/// The access line under `--confidential`: request id, status, and an
/// error's allowed type and code (`log.zig:128  pub fn confidentialAccess`).
pub fn confidential_access(id: &str, status: u16, kind: Option<&str>, code: Option<&str>) -> String {
    format!(
        "{id} {status} {} {}",
        kind.unwrap_or("-"),
        code.unwrap_or("-")
    )
}

/// `refused <id>: <message>`; under `--confidential` nothing (the access
/// line names the request and its fixed code). Upstream `log.zig:133`.
pub fn refused_line(id: &str, message: &str) -> Option<String> {
    if crate::confidential_output::active() {
        return None;
    }
    Some(refused(id, message))
}

/// `ended <id> ...`; under `--confidential` a failure's reason is `error`.
/// Upstream `log.zig:140  pub fn endedLine`.
pub fn ended_line(id: &str, why: Option<&str>, prompt: usize, tokens: usize, after: f64) -> String {
    let reason = if why.is_some() && crate::confidential_output::active() {
        Some("error")
    } else {
        why
    };
    ended(id, reason, prompt, tokens, after)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_requests_refused_and_ended_lines() {
        // two bytes a character, so a byte cut would split one (upstream
        // log.zig's test)
        let accents = "é".repeat(301);
        let cut = refused("cmpl-1", &accents);
        assert!(cut.starts_with("refused cmpl-1: "));
        assert_eq!(cut["refused cmpl-1: ".len()..], "é".repeat(300));
        assert_eq!(refused("cmpl-1", "short"), "refused cmpl-1: short");
        assert_eq!(
            ended("chatcmpl-1", None, 12, 3, 0.5),
            "ended chatcmpl-1 reason=client-left prompt=12 tokens=3 after=0.50s"
        );
        assert_eq!(
            ended("chatcmpl-1", Some("OutOfMemory"), 12, 0, 1.25),
            "ended chatcmpl-1 reason=error (OutOfMemory) prompt=12 tokens=0 after=1.25s"
        );
    }

    /// Upstream: `confidential_output_test.zig:27` (the log-line half): the
    /// refused, ended, and access lines never carry request text under
    /// `--confidential`, and the control without it still does.
    #[test]
    fn confidential_log_lines_withhold_request_text_and_keep_fixed_parts() {
        let marker = "MARKER-7f3a";
        assert_eq!(
            refused_line("chatcmpl-1", &format!("unknown role '{marker}'")).as_deref(),
            Some(format!("refused chatcmpl-1: unknown role '{marker}'").as_str())
        );
        assert_eq!(
            ended_line("chatcmpl-1", Some(&format!("tool text {marker}")), 3, 1, 0.5),
            format!("ended chatcmpl-1 reason=error (tool text {marker}) prompt=3 tokens=1 after=0.50s")
        );
        let line = withheld(
            "stream error: {s}",
            &[Withheld::Text(marker)],
        );
        assert_eq!(line, "stream error: -");
        assert_eq!(
            withheld(
                "a {s} b {d} c {} {f} {?d} end",
                &[
                    Withheld::Text(marker),
                    Withheld::Num(5),
                    Withheld::Bool(true),
                    Withheld::Safe("chatcmpl-1"),
                    Withheld::Num(9),
                ]
            ),
            "a - b 5 c true chatcmpl-1 9 end"
        );
        let _lock = crate::confidential_output::test_lock();
        crate::confidential_output::confine();
        let restored = crate::confidential_output::TestGuard;
        let _ = restored;
        assert!(refused_line("chatcmpl-1", &format!("unknown role '{marker}'")).is_none());
        assert_eq!(
            ended_line("chatcmpl-1", Some(&format!("tool text {marker}")), 3, 1, 0.5),
            "ended chatcmpl-1 reason=error (error) prompt=3 tokens=1 after=0.50s"
        );
        assert_eq!(
            confidential_access("chatcmpl-1", 400, Some("invalid_request_error"), None),
            "chatcmpl-1 400 invalid_request_error -"
        );
        drop(restored);
    }
}

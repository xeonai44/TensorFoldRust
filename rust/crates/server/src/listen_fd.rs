//! ``--listen-fd N``: serve the bound Unix socket the parent passed, the only
//! way in: no path, port or key beside it.
//!
//! Port of `zig/src/server/listen_fd.zig` (35 lines); the descriptor's
//! inheritance itself waits on the axum listener seam.

use crate::cli_args::{Args, Repeated, Usage, UsageError, fail};

/// The descriptor's range, and the flags that open another way in or name a
/// key, refused beside it.
///
/// Upstream: `listen_fd.zig:10  pub fn check`.
///
/// # Errors
/// [`UsageError::Usage`] for out-of-range or conflicting flags.
pub fn check(
    out: &Args,
    repeated: &Repeated,
    tcp_flag: Option<&str>,
    u: &mut Usage,
) -> Result<(), UsageError> {
    let Some(fd) = out.listen_fd else {
        return Ok(());
    };
    if cfg!(windows) {
        return fail(u, "argument --listen-fd: not served on Windows".into());
    }
    if fd < 0 || fd > i64::from(i32::MAX) {
        return fail(
            u,
            format!("argument --listen-fd: expected a descriptor number from 0: '{fd}'"),
        );
    }
    let other: Option<&str> = if out.unix_socket.is_some() {
        Some("--unix-socket")
    } else if let Some(t) = tcp_flag {
        Some(t)
    } else if !repeated.keys.is_empty() {
        Some("--api-key")
    } else if out.api_key_file.is_some() {
        Some("--api-key-file")
    } else {
        None
    };
    if let Some(o) = other {
        return fail(u, format!("argument --listen-fd: not allowed with {o}"));
    }
    Ok(())
}

/// `TENSORFOLD_API_KEY` beside `--listen-fd` (`env_keys`), refused: only the
/// process that passed the socket connects.
///
/// Upstream: `listen_fd.zig:20  pub fn keyRefusal`.
#[must_use]
pub fn key_refusal(args: &Args, env_keys: &str) -> Option<&'static str> {
    if args.listen_fd.is_none()
        || env_keys
            .trim_matches([' ', '\t', '\r', '\n', '\x0b', '\x0c', ','])
            .is_empty()
    {
        return None;
    }
    Some("--listen-fd: not allowed with TENSORFOLD_API_KEY; only the process that passed the socket can connect")
}

//! The server ``tensorfold chat MODEL`` starts through the benchmark's serve
//! child: its flags checked, then ready.
//!
//! Port of the pure helpers of `zig/src/server/chat_cli_child.zig` (104
//! lines): the child's argv, startup words and fresh key. `plan`/`start`/
//! `check` need the full serve flag parser and hub resolver; those are
//! reported as gaps.

/// The startup failure words as owned `Words`.
///
/// Upstream: `chat_cli_child.zig:10  pub const words`.
#[must_use]
pub fn words() -> crate::benchmark_server::Words {
    crate::benchmark_server::Words {
        log: "Model server could not start; check the checkpoint and directory permissions".into(),
        spawn: "Could not start the model server; check the TensorFold installation".into(),
        exited: "Model server exited during startup; check the checkpoint and backend toolchain"
            .into(),
        timed_out: "Model server startup timed out after".into(),
        stuck: "Model server did not exit after termination; cleanup is incomplete".into(),
    }
}

/// Managed child setup: request ``key`` (fresh by default), and optional
/// full-list ``environment_key`` for the child.
///
/// Upstream: `chat_cli_child.zig:18  pub const Setup`.
#[derive(Clone, Debug)]
pub struct Setup {
    pub exe: Option<String>,
    pub key: Option<String>,
    pub environment_key: Option<String>,
    pub log_dir: String,
    pub secrets: Vec<String>,
}

/// The started server, the name it serves and the key every request to it carries.
///
/// Upstream: `chat_cli_child.zig:21  pub const Child`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Child {
    pub served: String,
    pub key: String,
}

/// The serve child's arguments: the checkpoint, loopback, a free port and the
/// model's own name, then ``extra``.
///
/// Upstream: `chat_cli_child.zig:24  pub fn argv`.
#[must_use]
pub fn argv(exe: &str, dir: &str, served: &str, extra: &[String]) -> Vec<String> {
    let mut out = vec![
        exe.to_string(),
        "serve".into(),
        dir.to_string(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        "0".into(),
        "--name".into(),
        served.to_string(),
    ];
    out.extend(extra.iter().cloned());
    out
}

/// A fresh key for one child, 32 random bytes as hex, so the server answers
/// this chat and no other local user.
///
/// Upstream: `chat_cli_child.zig:84  pub fn freshKey`.
///
/// # Errors
/// The operating system's random source failed.
pub fn fresh_key() -> Result<String, getrandom::Error> {
    let mut raw = [0u8; 32];
    getrandom::fill(&mut raw)?;
    Ok(raw.iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `chat_cli_child.zig:95  test "chat CLI: the started server's flags are serve's, checked before a spawn; its address and keys stay the chat's"` (the argv head).
    #[test]
    fn chat_cli_child_argv_names_loopback_free_port_and_model() {
        let a = argv(
            "/opt/example/tensorfold-native",
            "/models/example",
            "example",
            &["--parallel".to_string(), "1".to_string()],
        );
        assert_eq!(a[1], "serve");
        assert_eq!(a[2], "/models/example");
        assert_eq!(&a[3..5], &["--host".to_string(), "127.0.0.1".to_string()]);
        assert_eq!(&a[5..7], &["--port".to_string(), "0".to_string()]);
        assert_eq!(&a[7..9], &["--name".to_string(), "example".to_string()]);
        assert_eq!(&a[9..], &["--parallel".to_string(), "1".to_string()]);
        let w = words();
        assert!(w.log.starts_with("Model server could not start"));
        assert!(w.timed_out.starts_with("Model server startup timed out after"));
    }

    /// Upstream: `chat_cli_child.zig:114  test "chat CLI: each child's key is 64 hex characters of fresh randomness"`.
    #[test]
    fn chat_cli_child_each_childs_key_is_64_hex_characters_of_fresh_randomness() {
        let one = fresh_key().unwrap();
        let two = fresh_key().unwrap();
        assert_eq!(one.len(), 64);
        assert_ne!(one, two);
        for ch in one.chars() {
            assert!(ch.is_ascii_digit() || ('a'..='f').contains(&ch));
        }
    }
}

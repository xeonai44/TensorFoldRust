//! Pin/unpin talks to the running server so its in-memory graph and persisted
//! file change in one transaction.
//!
//! Port of `zig/src/server/slide_pin_cli.zig` (68 lines): the argument parser
//! and route target. The HTTP POST main remains in the CLI binary where the
//! stream client lives.

/// Upstream: `slide_pin_cli.zig:4  pub const Command`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Command {
    pub url: String,
    pub pinned: bool,
    pub key_file: Option<String>,
}

/// Upstream: `slide_pin_cli.zig:5  pub const usage`.
pub const USAGE: &str =
    "usage: tensorfold slide {pin|unpin} ID [--server URL] [--api-key-file FILE]\n";

/// Upstream: `slide_pin_cli.zig:7  error{BadArguments}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadArguments,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadArguments")
    }
}

impl std::error::Error for Error {}

/// Upstream: `slide_pin_cli.zig:9  pub fn parse`.
///
/// # Errors
/// [`Error::BadArguments`] for a malformed id, URL or option.
pub fn parse(argv: &[&str]) -> Result<Command, Error> {
    if argv.len() < 2 {
        return Err(Error::BadArguments);
    }
    let pinned = argv[0] == "pin";
    if !pinned && argv[0] != "unpin" {
        return Err(Error::BadArguments);
    }
    let id = argv[1].parse::<u32>().map_err(|_| Error::BadArguments)?;
    if id == 0 {
        return Err(Error::BadArguments);
    }
    let mut server = "http://127.0.0.1:8080";
    let mut key_file: Option<String> = None;
    let mut seen_server = false;
    let mut i = 2usize;
    while i < argv.len() {
        if i + 1 == argv.len() || argv[i + 1].is_empty() {
            return Err(Error::BadArguments);
        }
        if argv[i] == "--server" && !seen_server {
            server = argv[i + 1];
            seen_server = true;
        } else if argv[i] == "--api-key-file" && key_file.is_none() {
            key_file = Some(argv[i + 1].to_string());
        } else {
            return Err(Error::BadArguments);
        }
        i += 2;
    }
    if crate::benchmark_stream::split_url(server).is_none() {
        return Err(Error::BadArguments);
    }
    let mut base = server.trim_end_matches('/');
    if let Some(stripped) = base.strip_suffix("/v1") {
        base = stripped;
    }
    Ok(Command {
        url: format!("{base}/v1/slide/facts/{id}/pin"),
        pinned,
        key_file,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `slide_pin_cli.zig:63  test "fact usage: slide CLI targets the pin route and rejects malformed ids, URLs and options"`.
    #[test]
    fn fact_usage_slide_cli_targets_the_pin_route_and_rejects_malformed_ids_urls_and_options() {
        let p = parse(&["pin", "7"]).unwrap();
        assert_eq!(p.url, "http://127.0.0.1:8080/v1/slide/facts/7/pin");
        assert!(p.pinned && p.key_file.is_none());
        let u = parse(&[
            "unpin",
            "9",
            "--server",
            "https://server.example.test/api/v1/",
            "--api-key-file",
            "keyfile",
        ])
        .unwrap();
        assert_eq!(u.url, "https://server.example.test/api/v1/slide/facts/9/pin");
        assert!(!u.pinned);
        assert_eq!(u.key_file.as_deref(), Some("keyfile"));
        assert_eq!(parse(&["pin", "0"]), Err(Error::BadArguments));
        assert_eq!(
            parse(&["pin", "7", "--server", "https://user:secret@server.example.test"]),
            Err(Error::BadArguments)
        );
        assert_eq!(
            parse(&["pin", "7", "--server", "http://server.example.test?q=x"]),
            Err(Error::BadArguments)
        );
        assert_eq!(
            parse(&["pin", "7", "--api-key-file"]),
            Err(Error::BadArguments)
        );
    }
}

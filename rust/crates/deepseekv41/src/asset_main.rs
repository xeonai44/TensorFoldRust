//! CPU-only asset planning; no command opens a CUDA driver or executes model
//! code.
//!
//! Port of the pure command parser and its host test in
//! `zig/src/families/deepseek_v41/asset_main.zig` (66 lines). `main` itself
//! (stdio/stdout dispatch to `engram_discovery.run` and `aot_needs.main`)
//! is not ported.

/// Upstream: `asset_main.zig:4  const Command`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    Help,
    Needs {
        sigs: String,
        output: String,
    },
    EngramList {
        index: String,
        prefix: Option<String>,
    },
}

/// Why an argument vector is refused (upstream's `BadArguments`).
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

/// Upstream: `asset_main.zig:10  fn parse`.
///
/// # Errors
/// [`Error::BadArguments`] for any command or path the asset planner does not
/// accept (including GPU command words).
pub fn parse(args: &[&str]) -> Result<Command, Error> {
    if args.len() == 2 && args[1] == "--help" {
        return Ok(Command::Help);
    }
    if args.len() == 4 && args[1] == "aot-needs" {
        if args[2].is_empty() || args[3].is_empty() {
            return Err(Error::BadArguments);
        }
        return Ok(Command::Needs {
            sigs: args[2].to_owned(),
            output: args[3].to_owned(),
        });
    }
    if (args.len() == 3 || args.len() == 4) && args[1] == "engram-list" {
        if args[2].is_empty() {
            return Err(Error::BadArguments);
        }
        return Ok(Command::EngramList {
            index: args[2].to_owned(),
            prefix: if args.len() == 4 {
                Some(args[3].to_owned())
            } else {
                None
            },
        });
    }
    Err(Error::BadArguments)
}

/// Upstream's usage line (`asset_main.zig:34`).
pub const USAGE: &str =
    "usage: tf-dsv41-assets aot-needs SIGS OUT | engram-list INDEX [BARE_SHARD_PREFIX]";

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: asset_main.zig:48 "asset commands cannot select a GPU
    /// operation".
    #[test]
    fn asset_commands_cannot_select_a_gpu_operation() {
        assert_eq!(
            parse(&["assets", "follow", "pack", "assets"]),
            Err(Error::BadArguments)
        );
        assert_eq!(
            parse(&["assets", "generate", "pack", "trace"]),
            Err(Error::BadArguments)
        );
        assert_eq!(
            parse(&["assets", "aot-needs", "sigs"]),
            Err(Error::BadArguments)
        );
        assert_eq!(
            parse(&["assets", "aot-needs", "", "out"]),
            Err(Error::BadArguments)
        );
        assert_eq!(
            parse(&["assets", "engram-list"]),
            Err(Error::BadArguments)
        );
        assert_eq!(
            parse(&["assets", "engram-list", ""]),
            Err(Error::BadArguments)
        );
        let discovery = parse(&["assets", "engram-list", "index.json", "shards"]).unwrap();
        assert_eq!(
            discovery,
            Command::EngramList {
                index: "index.json".to_owned(),
                prefix: Some("shards".to_owned()),
            }
        );
        let got = parse(&["assets", "aot-needs", "sigs.json", "needs.json"]).unwrap();
        assert_eq!(
            got,
            Command::Needs {
                sigs: "sigs.json".to_owned(),
                output: "needs.json".to_owned(),
            }
        );
    }

    /// Port-added: `--help` and a bare `engram-list` prefix-less form parse.
    #[test]
    fn port_added_help_and_bare_engram_list() {
        assert_eq!(parse(&["assets", "--help"]), Ok(Command::Help));
        assert_eq!(
            parse(&["assets", "engram-list", "index.json"]),
            Ok(Command::EngramList {
                index: "index.json".to_owned(),
                prefix: None,
            })
        );
        assert_eq!(parse(&[]), Err(Error::BadArguments));
    }
}

//! The checkpoint-subcommand router surface (`models`, `start`, `info`, `rm`,
//! `pull`, `plan`, `merge`, `tfq3`, `log`, `setup`, `tune`).
//!
//! Port of `zig/src/cli/cli.zig:20-46`: the usage block and `wants`, the test
//! for which `argv[0]` names a checkpoint subcommand. The Rust binary's
//! clap `Command` enum in `main.rs` parses and dispatches the same subcommands;
//! this module keeps the pure host predicate and usage text available to
//! callers that route a raw argv (and pins upstream's `wants` walk).

/// The checkpoint subcommands' usage block, byte-identical to `cli.zig:20-39`.
///
/// Upstream: `zig/src/cli/cli.zig:20  const usage`.
pub const USAGE: &str = "\
usage: tensorfold models [--all] [--json]
       tensorfold start [--yes] [--check] [--startup-timeout SECONDS]
       tensorfold info MODEL [--context N] [--parallel N|auto]
       tensorfold info --hexagon FILE.gguf
       tensorfold rm REPO[@REVISION] [--yes] [--dry-run]
       tensorfold pull REPO[@REVISION]
       tensorfold pull REPO[@REVISION] --exlr8 PROFILE --node R/N --dir DIR
       tensorfold pull REPO[@REVISION] --tfq TIER|GIB [--node R/N] --dir DIR
                (tiers: ultra|pro|balanced|compact|micro, grades: 15..50 step 5, or RAM: 512g; --tfq5 alias)
                (a gated or private REPO: set HF_TOKEN, or log in with `hf auth login`)
       tensorfold plan MODEL [--memory-gb GIB] [--ram GB]... [--context N] [--parallel N|auto] [--prompt-cache-gib GIB]
       tensorfold merge MODEL ADAPTER OUT
       tensorfold merge DENSE ADAPTER OUT --quantize SHIPPED
       tensorfold tfq3 MODEL [--out DIR] [--profile 4b|3.5b|3b] [--target-gib GB] [--fit auto|GB] [--native]
       tensorfold log [list|show ID|follow] [PATH] [--json]   (the request journal, read-only)
       tensorfold setup <claude-code|cursor|codex|opencode|aider|cline> [--url URL] [--model MODEL] [--json]
       tensorfold tune --catalog|--show|--reset|--verify-profile PATH [--json]
";

/// The subcommand names `wants` accepts, in upstream's order.
///
/// Upstream: `cli.zig:45` `std.mem.eql` chain.
pub const CHECKPOINT_COMMANDS: [&str; 10] = [
    "models", "info", "pull", "merge", "plan", "rm", "tfq3", "log", "setup", "tune",
];

/// True when argv starts with a checkpoint subcommand.
///
/// Upstream: `zig/src/cli/cli.zig:42  pub fn wants`.
#[must_use]
pub fn wants(args: &[&str]) -> bool {
    args.first()
        .is_some_and(|cmd| CHECKPOINT_COMMANDS.contains(cmd))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cli.zig:151  test "wants only the checkpoint subcommands"`.
    #[test]
    fn wants_only_the_checkpoint_subcommands() {
        assert!(wants(&["models"]));
        assert!(wants(&["info", "Org/Flash"]));
        assert!(wants(&["merge", "model", "adapter", "out"]));
        assert!(wants(&[
            "merge",
            "dense",
            "adapter",
            "out",
            "--quantize",
            "shipped"
        ]));
        assert!(wants(&["rm", "Org/Flash@main", "--yes"]));
        assert!(wants(&["tfq3", "Qwen/Qwen3.8-27B"]));
        assert!(wants(&["log"]) && wants(&["log", "show", "chatcmpl-a"]));
        assert!(wants(&["setup", "claude-code"]));
        assert!(wants(&["tune"]) && wants(&["tune", "--catalog"]));
        assert!(!wants(&["run"]) && !wants(&[]) && !wants(&["serve"]));
        // `start` is served beside the checkpoint group (cli.zig:22) but is
        // routed before `wants` in server/main.zig; it is not one of the ten.
        assert!(!wants(&["start", "--yes"]));
        assert!(wants(&["plan"]));
    }

    /// Port-added: the usage block is the exact upstream checkpoint block with
    /// every routed subcommand and its trailing newline.
    #[test]
    fn usage_is_the_upstream_checkpoint_block() {
        assert!(USAGE.starts_with("usage: tensorfold models [--all] [--json]\n"));
        assert!(USAGE.ends_with(
            "tensorfold tune --catalog|--show|--reset|--verify-profile PATH [--json]\n"
        ));
        assert_eq!(USAGE.lines().count(), 17);
        for command in CHECKPOINT_COMMANDS {
            assert!(
                USAGE.contains(&format!("tensorfold {command} ")),
                "usage is missing {command}"
            );
        }
        assert!(!USAGE.contains("tensorfold serve"));
        assert_eq!(CHECKPOINT_COMMANDS.len(), 10);
    }
}

//! `tensorfold-native`: `capabilities --json` for the switch tooling, and
//! `serve MODEL [flags]` with no Python.
//!
//! Port of `zig/src/server/main.zig`'s command surface. The checkpoint subcommands
//! (`models`, `info`, `pull`) are not ported yet — they answer with a clear refusal and
//! land in Phase 2 (see docs/PORTING-PLAN.md), the way the Zig binary refuses flags it
//! does not honour.

mod cache_fit;
mod capabilities;
#[allow(dead_code)]
mod catalog;
mod hub;
mod info;
mod journal_log;
mod journal_show;
mod models;
#[allow(dead_code)]
mod pull_auth;
#[allow(dead_code)]
mod pull_route;
mod rm;
mod rm_remove;
mod pull;
mod pull_parts;
#[cfg(test)]
mod pipeline_admission_test;
#[allow(dead_code)] // the `rm` command is its caller
mod rm_plan;
mod serve;
#[cfg(target_os = "macos")]
mod serve_flashnext;
#[allow(dead_code)] // the CUDA serve (serve_cuda, Linux-gated) is its caller
mod cuda_window;
#[cfg(target_os = "linux")]
mod serve_cuda;

use clap::Parser;
use std::io::Write;

/// Upstream: `server/main.zig:26  usage: tensorfold-native --version | capabilities
/// --json | models | info MODEL | pull REPO[@REVISION] | serve MODEL [flags]`.
#[derive(Parser)]
#[command(
    name = "tensorfold-native",
    version,
    about = "TensorFold's native engine, ported to Rust",
    disable_help_subcommand = true,
    subcommand_required = true
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Subcommand)]
// One Command a process; boxing the serve flags would buy nothing.
#[allow(clippy::large_enum_variant)]
enum Command {
    /// The capabilities document (with --json), for switch tooling.
    Capabilities { #[arg(long)] json: bool },

    /// List the cached checkpoints this build can serve.
    Models {
        /// Print the machine-readable listing.
        #[arg(long)]
        json: bool,
    },

    /// Show one checkpoint's family, format, context and memory floor.
    Info { model: String },

    /// Download a checkpoint into the Hugging Face cache.
    Pull { repo: String },

    /// Remove a cached checkpoint or one of its snapshots.
    Rm {
        /// REPO[@REVISION]
        spec: String,
        #[arg(long)]
        yes: bool,
        #[arg(long)]
        dry_run: bool,
    },

    /// Read the request journal or request log, oldest first.
    Log {
        /// `list`, `show ID`, or `follow`, then flags and an optional PATH.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// Serve a local model directory.
    Serve {
        /// A complete local model directory, or an existing Hugging Face
        /// cache entry by repo id (hub.zig:23's resolve — the same
        /// resolution pull fills).
        model: String,
        #[command(flatten)]
        flags: serve::ServeFlags,
    },
}

fn main() {
    let cli = Cli::parse();
    let code = match cli.command {
        Command::Capabilities { json } => capabilities::run(json),
        Command::Models { json } => models::run_with(
            &mut std::io::stdout(),
            None,
            models::Options { json },
        ),
        Command::Info { model } => info::run(&mut std::io::stdout(), None, &model),
        Command::Pull { repo } => pull::run(&mut std::io::stdout(), &repo) as i32,
        Command::Rm {
            spec,
            yes,
            dry_run,
        } => {
            let mut args = vec![spec];
            if yes {
                args.push("--yes".into());
            }
            if dry_run {
                args.push("--dry-run".into());
            }
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let Some(parsed) = rm::parse_args(&refs) else {
                let _ = writeln!(
                    std::io::stderr(),
                    "tensorfold rm: {} is not a repo id with flags; usage: tensorfold rm REPO[@REVISION] [--yes] [--dry-run]",
                    refs.first().copied().unwrap_or("")
                );
                std::process::exit(2);
            };
            let mut input = rm::StdinInput;
            let mut ask = rm::Ask {
                interactive: std::io::IsTerminal::is_terminal(&std::io::stdin()),
                input: &mut input,
            };
            let mut out = std::io::stdout();
            let mut err = std::io::stderr();
            match rm::run(&mut out, &mut err, None, None, &parsed, &mut ask) {
                Ok(code) => code as i32,
                Err(e) => {
                    let _ = writeln!(err, "tensorfold rm: {e}");
                    1
                }
            }
        }
        Command::Log { args } => {
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let env = journal_log::process_env();
            match journal_log::run(
                &mut std::io::stdout(),
                &mut std::io::stderr(),
                Some(&env),
                &refs,
            ) {
                Ok(code) => code as i32,
                Err(e) => {
                    let _ = writeln!(std::io::stderr(), "tensorfold log: {e}");
                    1
                }
            }
        }
        Command::Serve { model, flags } => serve::run(&model, &flags),
    };
    std::process::exit(code);
}



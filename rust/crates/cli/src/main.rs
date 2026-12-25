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
mod info_hexagon;
mod info_qwen4;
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
mod pull_exlr8;
mod pull_exlr8_plan;
mod pull_runs;
mod pull_tfq5;
mod tfq3;
#[allow(dead_code)]
mod tfq3_cli_output;
mod tfq3_validate;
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

    /// Show one checkpoint's family, format, context and memory floor, or
    /// inspect a Hexagon GGUF with --hexagon FILE.gguf.
    Info {
        model: Option<String>,
        /// Inspect this GGUF against the Gemma 4 E4B IT Q4_0 text layout.
        #[arg(long)]
        hexagon: Option<String>,
    },

    /// Download a checkpoint into the Hugging Face cache.
    Pull {
        repo: String,
        /// `--exlr8 PROFILE --node R/N --dir DIR` or `--tfq PROFILE [--node R/N] --dir DIR`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// Pull or resolve a checkpoint and quantize to TFQ3.
    Tfq3 {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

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

    /// Chat with a running TensorFold server (--url URL) in the terminal.
    Chat {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// Report this machine's device profile and whether a model runs here.
    Device {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// Pick a fitting catalog checkpoint, consent to its pull, serve and check.
    Start {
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
    // `serve --config FILE`: the config file's flags come before the command
    // line's, and clap reads the expanded arguments (cli_config.zig:34).
    let mut raw: Vec<String> = std::env::args().collect();
    if raw.get(1).map(String::as_str) == Some("serve") {
        let serve_args = &raw[2..];
        if serve_args.iter().any(|a| a == "--config" || a.starts_with("--config=")) {
            match serve::expand_config_args(serve_args) {
                Ok(expanded) => {
                    let mut out = vec![raw.remove(0), "serve".to_string()];
                    out.extend(expanded);
                    raw = out;
                }
                Err(message) => {
                    let _ = writeln!(std::io::stderr(), "tensorfold-native: {message}");
                    std::process::exit(2);
                }
            }
        }
    }
    let cli = Cli::parse_from(raw);
    let code = match cli.command {
        Command::Capabilities { json } => capabilities::run(json),
        Command::Models { json } => models::run_with(
            &mut std::io::stdout(),
            None,
            models::Options { json },
        ),
        Command::Info { model, hexagon } => {
            if let Some(file) = hexagon {
                if model.is_some() {
                    let _ = writeln!(std::io::stderr(), "usage: tensorfold info --hexagon FILE.gguf");
                    std::process::exit(2);
                }
                crate::info_hexagon::run(
                    &mut std::io::stdout(),
                    &mut std::io::stderr(),
                    &file,
                ) as i32
            } else if let Some(model) = model {
                info::run(&mut std::io::stdout(), None, &model)
            } else {
                let _ = writeln!(std::io::stderr(), "usage: tensorfold info MODEL");
                std::process::exit(2);
            }
        }
        Command::Pull { repo, args } => {
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            match pull_tfq5::parse_flags(&refs) {
                Ok(Some(o)) => {
                    match pull_tfq5::run(
                        &mut std::io::stdout(),
                        &mut std::io::stderr(),
                        None,
                        &repo,
                        o,
                    ) {
                        Ok(code) => code as i32,
                        Err(e) => {
                            let _ = writeln!(std::io::stderr(), "tensorfold pull: {e}");
                            1
                        }
                    }
                }
                Ok(None) => match pull_exlr8::parse_flags(&refs) {
                    Ok(Some(o)) => match pull_exlr8::run(
                        &mut std::io::stdout(),
                        &mut std::io::stderr(),
                        None,
                        &repo,
                        o,
                    ) {
                        Ok(code) => code as i32,
                        Err(e) => {
                            let _ = writeln!(std::io::stderr(), "tensorfold pull: {e}");
                            1
                        }
                    },
                    Ok(None) => pull::run(&mut std::io::stdout(), &repo) as i32,
                    Err(_) => {
                        let _ = writeln!(std::io::stderr(), "tensorfold pull: bad node flags");
                        2
                    }
                },
                Err(_) => {
                    let _ = writeln!(std::io::stderr(), "tensorfold pull: bad tfq5 flags");
                    2
                }
            }
        }
        Command::Tfq3 { args } => {
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            match tfq3::run(&mut std::io::stdout(), &mut std::io::stderr(), None, &refs) {
                Ok(code) => code as i32,
                Err(e) => {
                    let _ = writeln!(std::io::stderr(), "tensorfold tfq3: {e}");
                    1
                }
            }
        }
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
        Command::Chat { args } => {
            let env: std::collections::BTreeMap<String, String> =
                std::env::vars().collect();
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let interactive = std::io::IsTerminal::is_terminal(&std::io::stdin());
            let terminal = std::io::IsTerminal::is_terminal(&std::io::stdout());
            let stdin = std::io::stdin();
            let mut input = stdin.lock();
            let mut out = std::io::stdout();
            let mut err = std::io::stderr();
            let mut ctx = tensorfold_server::chat_cli::Context {
                environ: &env,
                out: &mut out,
                err: &mut err,
                input: &mut input,
                interactive,
                terminal,
                self_exe: None,
                signals: true,
            };
            match tensorfold_server::chat_cli::command(&mut ctx, &refs) {
                Ok(code) => code as i32,
                Err(e) => {
                    let _ = writeln!(err, "tensorfold chat: {e}");
                    1
                }
            }
        }
        Command::Device { args } => match tensorfold_server::device_cli::parse_args(&args) {
            tensorfold_server::device_cli::Parsed::Help => {
                let _ = std::io::Write::write_all(
                    &mut std::io::stdout(),
                    tensorfold_server::device_cli::USAGE.as_bytes(),
                );
                0
            }
            tensorfold_server::device_cli::Parsed::UsageError => {
                let _ = std::io::Write::write_all(
                    &mut std::io::stderr(),
                    tensorfold_server::device_cli::USAGE.as_bytes(),
                );
                2
            }
            tensorfold_server::device_cli::Parsed::Run(_) => {
                let _ = writeln!(
                    std::io::stderr(),
                    "tensorfold device: the live machine scan is not available in this build"
                );
                1
            }
        },
        Command::Start { args } => {
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let mut out = std::io::stdout();
            let mut err = std::io::stderr();
            match tensorfold_server::start_cli::command_help(&mut out, &mut err, &refs) {
                Ok(Some(code)) => code as i32,
                Ok(None) => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "tensorfold start: the checkpoint registry is not available in this build"
                    );
                    1
                }
                Err(_) => 1,
            }
        }
        Command::Serve { model, flags } => serve::run(&model, &flags),
    };
    std::process::exit(code);
}



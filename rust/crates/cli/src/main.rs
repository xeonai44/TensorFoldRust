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
mod resident;
mod info_hexagon;
mod info_qwen4;
mod journal_log;
mod journal_show;
mod models;
#[allow(dead_code)]
mod pull_auth;
#[allow(dead_code)]
mod pull_route;
#[allow(dead_code)]
mod pull_meta;
#[allow(dead_code)]
mod pull_parts_auth;
#[allow(dead_code)]
mod pull_security_host;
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
mod tfq3_cli_inspect;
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
        /// Show every catalog model with why it does not fit here.
        #[arg(long)]
        all: bool,
    },

    /// Show one checkpoint's family, format, context and memory floor, or
    /// inspect a Hexagon GGUF with --hexagon FILE.gguf.
    Info {
        model: Option<String>,
        /// Inspect this GGUF against the Gemma 4 E4B IT Q4_0 text layout.
        #[arg(long)]
        hexagon: Option<String>,
        /// Price a start at this context length (as serve reads it).
        #[arg(long, allow_hyphen_values = true)]
        context: Option<String>,
        /// Price this many parallel streams or `auto` (as serve reads it).
        #[arg(long, allow_hyphen_values = true)]
        parallel: Option<String>,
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

    /// Inspect exactness-safe tuning knobs, show/reset profiles or verify one.
    Tune {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// Report a checkpoint's mapped and GPU-resident bytes.
    Resident {
        /// A local model directory or cached checkpoint.
        dir: String,
        /// Override the model_type read from config.json.
        #[arg(long = "model-type")]
        model_type: Option<String>,
        /// Override the on-disk byte count (defaults to the folder's size).
        #[arg(long = "on-disk")]
        on_disk: Option<u64>,
    },

    /// Fold a PEFT LoRA adapter into a shipped checkpoint, or quantize dense.
    Merge {
        /// MODEL (or DENSE with --quantize), then ADAPTER and OUT.
        model: String,
        adapter: String,
        out: String,
        /// Quantize DENSE plus the adapter onto SHIPPED's grid.
        #[arg(long)]
        quantize: Option<String>,
    },

    /// Estimate startup memory per RAM class without loading weights.
    Plan {
        model: String,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// Print coding-agent setup commands or config snippets.
    Setup {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// `tensorfold-xpu` host surface (usage, refusals, devices, run shell).
    #[command(name = "xpu-main")]
    XpuMain {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// CUDA check subcommands' host preflight (usage/argument validation).
    #[command(name = "cuda-main")]
    CudaMain {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// Host validation for `tf-qwen35-learn MODEL IDS_JSON_ARRAY`.
    #[command(name = "qwen35-learn")]
    Qwen35Learn {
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
        Command::Models { json, all } => {
            models::run_with(&mut std::io::stdout(), None, models::Options { json, all })
        }
        Command::Info {
            model,
            hexagon,
            context,
            parallel,
        } => {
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
                let mut args: Vec<&str> = Vec::new();
                if let Some(v) = context.as_deref() {
                    args.push("--context");
                    args.push(v);
                }
                if let Some(v) = parallel.as_deref() {
                    args.push("--parallel");
                    args.push(v);
                }
                match info::parse_start(&args) {
                    Some(start) => info::run_start(&mut std::io::stdout(), None, &model, start),
                    None => {
                        let _ = writeln!(
                            std::io::stderr(),
                            "usage: tensorfold info MODEL [--context N] [--parallel N|auto]"
                        );
                        std::process::exit(2);
                    }
                }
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
            tensorfold_server::device_cli::Parsed::Run(options) => {
                let file = tensorfold_server::device::profile::path();
                let quick = tensorfold_server::device::read::quick();
                let version = env!("CARGO_PKG_VERSION");
                let bin = tensorfold_server::device::scan::Binary {
                    version,
                    offer: tensorfold_server::device::support::Offer {
                        version,
                        ..Default::default()
                    },
                    driver: None,
                };
                let secs = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0);
                let now = tensorfold_server::device::profile::stamp(secs);
                let checkpoints: Vec<tensorfold_server::device_cli::Checkpoint> =
                    models::on_disk(None, None)
                        .into_iter()
                        .map(|d| tensorfold_server::device_cli::Checkpoint {
                            repo: d.repo,
                            title: d.family,
                            model_type: d.model_type,
                            bytes: d.bytes,
                            resident: d.resident,
                        })
                        .collect();
                let file_path = file.as_deref().map(std::path::Path::new);
                let mut out = std::io::stdout();
                let mut err = std::io::stderr();
                match tensorfold_server::device_cli::run_with(
                    &mut out,
                    &mut err,
                    options,
                    file_path,
                    quick,
                    &bin,
                    &now,
                    &checkpoints,
                ) {
                    Ok(code) => code as i32,
                    Err(e) => {
                        let _ = writeln!(std::io::stderr(), "tensorfold device: {e}");
                        1
                    }
                }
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
        Command::Tune { args } => {
            let env: std::collections::HashMap<String, String> = std::env::vars().collect();
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let mut out = std::io::stdout();
            let mut err = std::io::stderr();
            match tensorfold_native::tune::run(&mut out, &mut err, Some(&env), &refs) {
                Ok(code) => i32::from(code),
                Err(e) => {
                    let _ = writeln!(err, "tensorfold tune: {e}");
                    1
                }
            }
        }
        Command::Resident {
            dir,
            model_type,
            on_disk,
        } => {
            let path = std::path::Path::new(&dir);
            let model_type = model_type.unwrap_or_else(|| hub::model_type(path));
            let on_disk = on_disk.unwrap_or_else(|| hub::size_of(path));
            match tensorfold_native::resident::mapped_bytes(path, &model_type) {
                Ok(mapped) => match tensorfold_native::resident::resident_bytes(path, &model_type, on_disk) {
                    Ok(resident) => {
                        let mut out = std::io::stdout();
                        let _ = writeln!(out, "mapped: {mapped} bytes");
                        let _ = writeln!(out, "resident: {resident} bytes ({on_disk} on disk)");
                        0
                    }
                    Err(e) => {
                        let _ = writeln!(std::io::stderr(), "tensorfold resident: {e}");
                        1
                    }
                },
                Err(e) => {
                    let _ = writeln!(std::io::stderr(), "tensorfold resident: {e}");
                    1
                }
            }
        }
        Command::Merge {
            model,
            adapter,
            out,
            quantize,
        } => {
            let mut args = vec![model.as_str(), adapter.as_str(), out.as_str()];
            let mut with_quantize = Vec::new();
            if let Some(shipped) = quantize.as_deref() {
                with_quantize.extend_from_slice(&args);
                with_quantize.push("--quantize");
                with_quantize.push(shipped);
                args = with_quantize;
            }
            match tensorfold_core::lora_merge_dir::parse_args(&args) {
                Some(parsed) => {
                    let mut out_w = std::io::stdout();
                    let mut err_w = std::io::stderr();
                    tensorfold_core::lora_merge_dir::run(
                        &mut out_w,
                        &mut err_w,
                        parsed.dense.as_deref().map(std::path::Path::new),
                        std::path::Path::new(&parsed.adapter),
                        std::path::Path::new(&parsed.dest),
                        std::path::Path::new(&parsed.shipped),
                    ) as i32
                }
                None => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "usage: tensorfold merge MODEL ADAPTER OUT [--quantize SHIPPED]"
                    );
                    2
                }
            }
        }
        Command::Plan { model, args } => {
            let mut argv: Vec<&str> = vec![model.as_str()];
            argv.extend(args.iter().map(String::as_str));
            match tensorfold_native::plan::parse_args(&argv) {
                Some(parsed) => {
                    let env: std::collections::HashMap<String, String> =
                        std::env::vars().collect();
                    let options = tensorfold_native::plan::Options {
                        mem_gb: parsed.mem_gb,
                        ram: parsed.ram,
                        start: parsed.start,
                    };
                    match tensorfold_native::plan::run(
                        &mut std::io::stdout(),
                        Some(&env),
                        &parsed.model,
                        &options,
                    ) {
                        Ok(code) => i32::from(code),
                        Err(e) => {
                            let _ = writeln!(std::io::stderr(), "tensorfold plan: {e}");
                            1
                        }
                    }
                }
                None => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "usage: tensorfold plan MODEL [--memory-gb GIB] [--ram GB]... [--context N] [--parallel N|auto] [--prompt-cache-gib GIB]"
                    );
                    2
                }
            }
        }
        Command::Setup { args } => {
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let mut text = String::new();
            let mut err_text = String::new();
            let code = tensorfold_native::setup_agents::run(&refs, &mut text, &mut err_text);
            let _ = std::io::Write::write_all(&mut std::io::stdout(), text.as_bytes());
            let _ = std::io::Write::write_all(&mut std::io::stderr(), err_text.as_bytes());
            i32::from(code)
        }
        Command::XpuMain { args } => {
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let mut out = std::io::stdout();
            let mut err = std::io::stderr();
            match tensorfold_native::xpu_main::host_command(&refs, &mut out, &mut err) {
                Ok(code) => i32::from(code),
                Err(_) => 1,
            }
        }
        Command::CudaMain { args } => {
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let mut out = std::io::stdout();
            let mut err = std::io::stderr();
            match tensorfold_native::cuda_main::host_command(&refs, &mut out, &mut err) {
                Ok(code) => i32::from(code),
                Err(_) => 1,
            }
        }
        Command::Qwen35Learn { args } => {
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let mut out = std::io::stdout();
            let mut err = std::io::stderr();
            match tensorfold_native::qwen35_learn::host_command(&refs, &mut out, &mut err) {
                Ok(code) => i32::from(code),
                Err(_) => 1,
            }
        }
        Command::Serve { model, flags } => serve::run(&model, &flags),
    };
    std::process::exit(code);
}



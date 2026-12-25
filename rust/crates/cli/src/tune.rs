//! `tensorfold tune`: inspect exactness-safe TF_* knob catalog, show/reset
//! saved profiles, and verify profile JSON.
//!
//! Port of `zig/src/cli/tune.zig` (222 lines): environment/file access goes
//! through `std`, the catalog and profile logic live in `tensorfold-core`.

use crate::pull_auth::EnvMap;
use std::io::Write;
use std::path::Path;
use tensorfold_core::tune_catalog::{self, BackendScope};
use tensorfold_core::tune_profile::{self, Profile};

/// Upstream: `tune.zig:9  pub const usage`.
pub const USAGE: &str = "\
usage: tensorfold tune --catalog [--backend cuda|metal|hip|all] [--all] [--json]
       tensorfold tune --show --device FP --checkpoint ID [--json]
       tensorfold tune --reset [--device FP] [--checkpoint ID]
       tensorfold tune --verify-profile PATH [--json]
       tensorfold tune --help
";

/// Upstream: `tune.zig:18  pub const Action`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Help,
    Catalog,
    Show,
    Reset,
    VerifyProfile,
}

/// Upstream: `tune.zig:20  pub const Options`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub action: Action,
    pub backend: BackendScope,
    pub include_order_affecting: bool,
    pub device: Option<String>,
    pub checkpoint: Option<String>,
    pub verify_path: Option<String>,
    pub json: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            action: Action::Help,
            backend: BackendScope::All,
            include_order_affecting: false,
            device: None,
            checkpoint: None,
            verify_path: None,
            json: false,
        }
    }
}

/// Parses argv after `tune`; None on unknown flags, missing values, or
/// conflicting actions.
///
/// Upstream: `tune.zig:31  pub fn parseArgs`.
#[must_use]
pub fn parse_args(args: &[&str]) -> Option<Options> {
    if args.is_empty() {
        return None;
    }
    let mut action: Option<Action> = None;
    let mut opts = Options::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i];
        if arg == "--help" || arg == "-h" {
            return if args.len() == 1 {
                Some(Options {
                    action: Action::Help,
                    ..Options::default()
                })
            } else {
                None
            };
        } else if arg == "--catalog" {
            if action.is_some() {
                return None;
            }
            action = Some(Action::Catalog);
        } else if arg == "--show" {
            if action.is_some() {
                return None;
            }
            action = Some(Action::Show);
        } else if arg == "--reset" {
            if action.is_some() {
                return None;
            }
            action = Some(Action::Reset);
        } else if arg == "--verify-profile" {
            if action.is_some() || i + 1 >= args.len() {
                return None;
            }
            action = Some(Action::VerifyProfile);
            i += 1;
            opts.verify_path = Some(args[i].to_string());
        } else if arg == "--device" {
            if opts.device.is_some() || i + 1 >= args.len() {
                return None;
            }
            i += 1;
            opts.device = Some(args[i].to_string());
        } else if arg == "--checkpoint" {
            if opts.checkpoint.is_some() || i + 1 >= args.len() {
                return None;
            }
            i += 1;
            opts.checkpoint = Some(args[i].to_string());
        } else if arg == "--backend" {
            if i + 1 >= args.len() {
                return None;
            }
            i += 1;
            opts.backend = tune_catalog::parse_backend(args[i])?;
        } else if arg == "--all" {
            opts.include_order_affecting = true;
        } else if arg == "--json" {
            opts.json = true;
        } else {
            return None;
        }
        i += 1;
    }
    opts.action = action?;
    if opts.action == Action::Reset && opts.checkpoint.is_some() && opts.device.is_none() {
        return None;
    }
    if opts.action != Action::Catalog
        && (opts.include_order_affecting || opts.backend != BackendScope::All)
    {
        return None;
    }
    Some(opts)
}

/// Runs `tune`; returns the process exit code.
///
/// Upstream: `tune.zig:78  pub fn run`.
///
/// # Errors
/// The writers' I/O error.
pub fn run(
    out: &mut dyn Write,
    err: &mut dyn Write,
    env: Option<&EnvMap>,
    args: &[&str],
) -> std::io::Result<u8> {
    let Some(opts) = parse_args(args) else {
        err.write_all(USAGE.as_bytes())?;
        return Ok(2);
    };
    match opts.action {
        Action::Help => {
            out.write_all(USAGE.as_bytes())?;
            Ok(0)
        }
        Action::Catalog => run_catalog(out, &opts),
        Action::Show => run_show(out, err, env, &opts),
        Action::Reset => run_reset(out, err, env, &opts),
        Action::VerifyProfile => run_verify(out, err, &opts),
    }
}

fn env_value<'a>(env: Option<&'a EnvMap>, name: &str) -> Option<&'a str> {
    match env {
        Some(m) => m.get(name).map(String::as_str),
        None => None,
    }
}

fn home_dir(env: Option<&EnvMap>) -> Option<String> {
    if env.is_some() {
        env_value(env, "HOME")
            .or_else(|| env_value(env, "USERPROFILE"))
            .filter(|h| !h.is_empty())
            .map(str::to_string)
    } else {
        std::env::var("HOME")
            .ok()
            .filter(|h| !h.is_empty())
            .or_else(|| std::env::var("USERPROFILE").ok().filter(|h| !h.is_empty()))
    }
}

fn run_catalog(out: &mut dyn Write, opts: &Options) -> std::io::Result<u8> {
    let selected: Vec<tune_catalog::Knob> = tune_catalog::KNOBS
        .iter()
        .copied()
        .filter(|k| tune_catalog::matches_backend(*k, opts.backend))
        .filter(|k| {
            opts.include_order_affecting
                || k.exactness == tune_catalog::ExactnessClass::OrderPreserving
        })
        .collect();
    if opts.json {
        let knobs: Vec<serde_json::Value> = selected
            .iter()
            .map(|k| {
                serde_json::json!({
                    "name": k.name,
                    "exactness": k.exactness.label(),
                    "backend": k.backend.label(),
                    "candidates": k.candidates,
                    "summary": k.summary,
                })
            })
            .collect();
        let value = serde_json::json!({ "knobs": knobs });
        writeln!(
            out,
            "{}",
            serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{}".into())
        )?;
        return Ok(0);
    }
    for k in &selected {
        write!(
            out,
            "{}\t{}\t{}\t[",
            k.name,
            k.backend.label(),
            k.exactness.label()
        )?;
        for (idx, c) in k.candidates.iter().enumerate() {
            if idx > 0 {
                out.write_all(b",")?;
            }
            out.write_all(c.as_bytes())?;
        }
        writeln!(out, "]\t{}", k.summary)?;
    }
    Ok(0)
}

fn run_show(
    out: &mut dyn Write,
    err: &mut dyn Write,
    env: Option<&EnvMap>,
    opts: &Options,
) -> std::io::Result<u8> {
    let Some(device) = opts.device.as_deref() else {
        err.write_all(b"tensorfold tune --show: requires --device FP and --checkpoint ID\n")?;
        return Ok(2);
    };
    let Some(ckpt) = opts.checkpoint.as_deref() else {
        err.write_all(b"tensorfold tune --show: requires --device FP and --checkpoint ID\n")?;
        return Ok(2);
    };
    if !tune_profile::is_safe_segment(device) || !tune_profile::is_safe_segment(ckpt) {
        err.write_all(b"tensorfold tune --show: invalid device fingerprint or checkpoint id\n")?;
        return Ok(2);
    }
    let Some(home) = home_dir(env) else {
        err.write_all(b"tensorfold tune --show: HOME is not set\n")?;
        return Ok(1);
    };
    let prof: Profile = match tune_profile::load(&home, device, ckpt) {
        Ok(p) => p,
        Err(e) => {
            writeln!(err, "tensorfold tune --show: cannot load profile ({e})")?;
            return Ok(1);
        }
    };
    if opts.json {
        let text = match tune_profile::format_json(&prof) {
            Ok(t) => t,
            Err(e) => {
                writeln!(err, "tensorfold tune --show: cannot load profile ({e})")?;
                return Ok(1);
            }
        };
        writeln!(out, "{text}")?;
        return Ok(0);
    }
    writeln!(
        out,
        "device={} checkpoint={} exact_verified={} median_gain_pct={:.2} overrides={}",
        prof.device_fingerprint,
        prof.checkpoint_id,
        prof.exact_verified,
        prof.median_gain_pct,
        prof.overrides.len()
    )?;
    for ov in &prof.overrides {
        writeln!(out, "  {}={}", ov.name, ov.value)?;
    }
    Ok(0)
}

fn run_reset(
    out: &mut dyn Write,
    err: &mut dyn Write,
    env: Option<&EnvMap>,
    opts: &Options,
) -> std::io::Result<u8> {
    let Some(home) = home_dir(env) else {
        err.write_all(b"tensorfold tune --reset: HOME is not set\n")?;
        return Ok(1);
    };
    if let Some(dev) = opts.device.as_deref() {
        if !tune_profile::is_safe_segment(dev) {
            err.write_all(b"tensorfold tune --reset: invalid device fingerprint\n")?;
            return Ok(2);
        }
        if let Some(ckpt) = opts.checkpoint.as_deref() {
            if !tune_profile::is_safe_segment(ckpt) {
                err.write_all(b"tensorfold tune --reset: invalid checkpoint id\n")?;
                return Ok(2);
            }
            let removed = tune_profile::remove(&home, dev, ckpt).unwrap_or(false);
            writeln!(out, "{}: {dev}/{ckpt}", if removed { "removed" } else { "not found" })?;
            return Ok(0);
        }
        let dir = match tune_profile::device_dir(&home, dev) {
            Ok(d) => d,
            Err(e) => {
                writeln!(err, "tensorfold tune --reset: {e}")?;
                return Ok(2);
            }
        };
        let removed = tune_profile::remove_tree_if_present(&dir).unwrap_or(false);
        writeln!(out, "{}: {dev}", if removed { "removed" } else { "not found" })?;
        return Ok(0);
    }
    let root = match tune_profile::tune_root_dir(&home) {
        Ok(r) => r,
        Err(e) => {
            writeln!(err, "tensorfold tune --reset: {e}")?;
            return Ok(2);
        }
    };
    let removed = tune_profile::remove_tree_if_present(&root).unwrap_or(false);
    writeln!(
        out,
        "{}: all tune profiles",
        if removed { "removed" } else { "not found" }
    )?;
    Ok(0)
}

fn run_verify(
    out: &mut dyn Write,
    err: &mut dyn Write,
    opts: &Options,
) -> std::io::Result<u8> {
    let Some(path) = opts.verify_path.as_deref() else {
        return Ok(2);
    };
    let prof = match tune_profile::load_from_path(Path::new(path)) {
        Ok(p) => p,
        Err(e) => return report_verify_result(out, err, opts.json, false, &e.to_string(), path),
    };
    if let Err(e) = tune_profile::verify_profile(&prof, true) {
        return report_verify_result(out, err, opts.json, false, &e.to_string(), path);
    }
    report_verify_result(out, err, opts.json, true, "ok", path)
}

fn report_verify_result(
    out: &mut dyn Write,
    err: &mut dyn Write,
    as_json: bool,
    valid: bool,
    detail: &str,
    path: &str,
) -> std::io::Result<u8> {
    if as_json {
        let value = serde_json::json!({
            "valid": valid,
            "detail": detail,
            "path": path,
        });
        writeln!(
            out,
            "{}",
            serde_json::to_string(&value).unwrap_or_else(|_| "{}".into())
        )?;
    } else if valid {
        writeln!(out, "verified: {path}")?;
    } else {
        writeln!(
            err,
            "tensorfold tune --verify-profile: invalid profile {path} ({detail})"
        )?;
    }
    Ok(if valid { 0 } else { 1 })
}

#[cfg(test)]
#[path = "tune_test.rs"]
mod tests;

//! `tensorfold slide rollback FOLDER`: a folder --slide taught put back as
//! it was before its first lesson.
//!
//! Port of `zig/src/server/slide_cli.zig` (55 lines). The audit and
//! pin/unpin HTTP clients stay with the CLI binary (`slide_audit_cli` and
//! `slide_pin_cli`); this module holds the dispatcher, the usage line and
//! the rollback command's output.

use crate::slide_audit_cli;
use crate::slide_pin_cli;
use std::io::Write;

/// Upstream `slide_cli.zig:5 usage` (the three tools' usage lines).
pub const USAGE: &str =
    "usage: tensorfold slide rollback FOLDER\n\
usage: tensorfold slide {pin|unpin} ID [--server URL] [--api-key-file FILE]\n\
usage: tensorfold slide audit [--server URL] [--threshold RATE] [--key-stdin] [--json]\n";

/// The subcommand `argv` (after `slide`) names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dispatch {
    /// `slide audit ...`: the remaining arguments go to the audit CLI.
    Audit(Vec<String>),
    /// `slide pin|unpin ...`: the pin CLI parses and sends it.
    Pin,
    /// `slide rollback FOLDER`.
    Rollback(String),
    /// `slide --help` / `slide -h`: print the usage, exit 0.
    Help,
    /// Anything else: print the usage, exit 2.
    Usage,
}

/// Split the arguments after `slide` into the subcommand (upstream
/// `slide_cli.zig:9 main`'s order: audit, help, pin/unpin, rollback).
pub fn dispatch(argv: &[String]) -> Dispatch {
    if argv.first().map(String::as_str) == Some("audit") {
        return Dispatch::Audit(argv[1..].to_vec());
    }
    if argv.len() == 1 && (argv[0] == "--help" || argv[0] == "-h") {
        return Dispatch::Help;
    }
    if argv
        .first()
        .map(String::as_str)
        .is_some_and(|a| a == "pin" || a == "unpin")
    {
        return Dispatch::Pin;
    }
    if argv.len() != 2
        || argv[0] != "rollback"
        || argv[1].is_empty()
        || argv[1].starts_with('-')
    {
        return Dispatch::Usage;
    }
    Dispatch::Rollback(argv[1].clone())
}

/// A rollback's result and process step, injected for the output walk.
pub trait RollbackOps {
    fn rollback(&self, dir: &str) -> Result<tensorfold_lanes::originals::Restored, (String, String)>;
    fn finish_save(&self, dir: &str) -> Result<(), String>;
}

/// The real filesystem rollback over `lanes::originals` and the core's save
/// guard.
pub struct RealOps;

impl RollbackOps for RealOps {
    fn rollback(
        &self,
        dir: &str,
    ) -> Result<tensorfold_lanes::originals::Restored, (String, String)> {
        let mut why = String::new();
        match tensorfold_lanes::originals::rollback(
            dir,
            &tensorfold_lanes::originals::Options::default(),
            &mut why,
        ) {
            Ok(r) => Ok(r),
            Err(e) => Err((
                if why.is_empty() {
                    e.name().to_string()
                } else {
                    why
                },
                e.name().to_string(),
            )),
        }
    }

    fn finish_save(&self, dir: &str) -> Result<(), String> {
        tensorfold_core::save_guard::finish(std::path::Path::new(dir))
            .map_err(|e| e.to_string())
    }
}

/// Runs `slide rollback FOLDER` (upstream `slide_cli.zig:18`): the output
/// lines and exit status. `err` gets the diagnostic lines, `out` the done
/// table and removals.
pub fn rollback_with(
    dir: &str,
    out: &mut dyn Write,
    err: &mut dyn Write,
    ops: &dyn RollbackOps,
) -> i32 {
    let r = match ops.rollback(dir) {
        Ok(r) => r,
        Err((why, fallback)) => {
            let _ = writeln!(
                err,
                "tensorfold: {}",
                if why.is_empty() { fallback } else { why }
            );
            return 1;
        }
    };
    if let Err(e) = ops.finish_save(dir) {
        let _ = writeln!(err, "tensorfold: rollback save marker: {e}");
        return 1;
    }
    let gb = r.bytes as f64 / 1e9;
    let _ = writeln!(
        out,
        "tensorfold: {dir} is as it was before its first lesson: {} files ({gb:.1} GB, {} cloned) put back from {}, each matching its SHA-256, in {:.1} s",
        r.files,
        r.cloned,
        tensorfold_lanes::originals::FOLDER_NAME,
        r.seconds
    );
    for name in &r.removed {
        let _ = writeln!(out, "tensorfold: removed {name}, which a lesson added");
    }
    let suffix = tensorfold_lanes::originals::TAUGHT_SUFFIX;
    for g in &r.graphs {
        let _ = writeln!(out, "tensorfold: removed the fact graph {}", g.path);
        if let Some(e) = &g.err {
            let _ = writeln!(
                out,
                "tensorfold: could not remove {}{} ({}): delete it by hand",
                g.path,
                suffix,
                e.name()
            );
        }
    }
    for g in &r.left {
        if let Some(e) = &g.err {
            let _ = writeln!(
                out,
                "tensorfold: left the fact graph {}: its {} file could not be read ({})",
                g.path,
                suffix,
                e.name()
            );
        } else {
            let _ = writeln!(
                out,
                "tensorfold: left the fact graph {}: no {} file beside it says this folder learned from it",
                g.path, suffix
            );
        }
    }
    let _ = out.flush();
    0
}

/// Real `slide rollback FOLDER` over the filesystem.
pub fn rollback_dir(dir: &str, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    rollback_with(dir, out, err, &RealOps)
}

/// The full `slide` dispatcher over injected audit/pin runners (the CLI
/// binary owns their network clients). Returns the process exit status.
#[allow(clippy::too_many_arguments)]
pub fn run_with(
    argv: &[String],
    out: &mut dyn Write,
    err: &mut dyn Write,
    audit: &mut dyn FnMut(&[String]) -> i32,
    pin: &mut dyn FnMut(&[String]) -> i32,
    ops: &dyn RollbackOps,
) -> i32 {
    let _ = &slide_audit_cli::USAGE;
    let _ = &slide_pin_cli::USAGE;
    match dispatch(argv) {
        Dispatch::Audit(rest) => audit(&rest),
        Dispatch::Help => {
            let _ = out.write_all(USAGE.as_bytes());
            let _ = out.flush();
            0
        }
        Dispatch::Pin => pin(argv),
        Dispatch::Rollback(dir) => rollback_with(&dir, out, err, ops),
        Dispatch::Usage => {
            let _ = err.write_all(USAGE.as_bytes());
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeOps {
        result: std::sync::Mutex<
            Option<Result<tensorfold_lanes::originals::Restored, (String, String)>>,
        >,
        finish: Result<(), String>,
    }

    impl FakeOps {
        fn new(
            result: Result<tensorfold_lanes::originals::Restored, (String, String)>,
            finish: Result<(), String>,
        ) -> FakeOps {
            FakeOps {
                result: std::sync::Mutex::new(Some(result)),
                finish,
            }
        }
    }

    impl RollbackOps for FakeOps {
        fn rollback(
            &self,
            _dir: &str,
        ) -> Result<tensorfold_lanes::originals::Restored, (String, String)> {
            self.result
                .lock()
                .unwrap()
                .take()
                .expect("one rollback per fake")
        }

        fn finish_save(&self, _dir: &str) -> Result<(), String> {
            self.finish.clone()
        }
    }

    /// Mirrors `slide_cli.zig`'s dispatcher: audit first, help only alone,
    /// pin/unpin, then exactly `rollback FOLDER`.
    #[test]
    fn slide_cli_dispatch_matches_upstream_order_and_help_and_usage() {
        let v = |xs: &[&str]| -> Vec<String> {
            xs.iter().map(|s| (*s).to_string()).collect()
        };
        assert_eq!(
            dispatch(&v(&["audit", "--json"])),
            Dispatch::Audit(v(&["--json"]))
        );
        assert_eq!(dispatch(&v(&["--help"])), Dispatch::Help);
        assert_eq!(dispatch(&v(&["-h"])), Dispatch::Help);
        assert_eq!(dispatch(&v(&["pin", "7"])), Dispatch::Pin);
        assert_eq!(dispatch(&v(&["unpin", "7", "--server", "x"])), Dispatch::Pin);
        assert_eq!(
            dispatch(&v(&["rollback", "/tmp/model"])),
            Dispatch::Rollback("/tmp/model".to_string())
        );
        for argv in [
            vec!["rollback"],
            vec!["rollback", "-bad"],
            vec!["rollback", ""],
            vec!["rollback", "a", "b"],
            vec!["other"],
            vec!["--help", "extra"],
        ] {
            assert_eq!(dispatch(&v(&argv)), Dispatch::Usage, "{argv:?}");
        }
        assert!(USAGE.contains("slide rollback FOLDER"));
        assert!(USAGE.contains("slide audit"));
        assert!(USAGE.contains("slide {pin|unpin}"));
    }

    /// Port-added: the rollback output lines, save-marker failure and
    /// rollback failure statuses follow upstream's wording.
    #[test]
    fn slide_cli_rollback_prints_the_done_table_removals_and_graphs() {
        let restored = tensorfold_lanes::originals::Restored {
            files: 3,
            bytes: 2_500_000_000,
            cloned: 1,
            removed: vec!["model-00003.safetensors".into()],
            graphs: vec![tensorfold_lanes::originals::Graph {
                path: "/tmp/graph.json".into(),
                err: None,
            }],
            left: vec![tensorfold_lanes::originals::Graph {
                path: "/tmp/other.json".into(),
                err: None,
            }],
            seconds: 1.25,
        };
        let ops = FakeOps::new(Ok(restored), Ok(()));
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(rollback_dir_with("/m", &mut out, &mut err, &ops), 0);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("/m is as it was before its first lesson: 3 files (2.5 GB, 1 cloned)"));
        assert!(text.contains("put back from .tensorfold-original"));
        assert!(text.contains("removed model-00003.safetensors, which a lesson added"));
        assert!(text.contains("removed the fact graph /tmp/graph.json"));
        assert!(text.contains("left the fact graph /tmp/other.json"));
        assert!(err.is_empty());

        let ops = FakeOps::new(
            Ok(tensorfold_lanes::originals::Restored::default()),
            Err("Io(disk full)".into()),
        );
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(rollback_dir_with("/m", &mut out, &mut err, &ops), 1);
        assert!(String::from_utf8(err).unwrap().contains("rollback save marker"));

        let ops = FakeOps::new(
            Err(("no snapshot".into(), "NoSnapshot".into())),
            Ok(()),
        );
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(rollback_dir_with("/m", &mut out, &mut err, &ops), 1);
        assert_eq!(String::from_utf8(err).unwrap(), "tensorfold: no snapshot\n");

        let ops = FakeOps::new(Err((String::new(), "NoSnapshot".into())), Ok(()));
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(rollback_dir_with("/m", &mut out, &mut err, &ops), 1);
        assert_eq!(String::from_utf8(err).unwrap(), "tensorfold: NoSnapshot\n");
    }

    fn rollback_dir_with(
        dir: &str,
        out: &mut dyn Write,
        err: &mut dyn Write,
        ops: &dyn RollbackOps,
    ) -> i32 {
        rollback_with(dir, out, err, ops)
    }

    /// Port-added: `run_with` routes audit, pin, help and usage to the
    /// injected handlers and keeps the exit codes.
    #[test]
    fn slide_cli_run_with_routes_subcommands_and_exit_codes() {
        let ops = FakeOps::new(
            Ok(tensorfold_lanes::originals::Restored::default()),
            Ok(()),
        );
        let v = |xs: &[&str]| -> Vec<String> {
            xs.iter().map(|s| (*s).to_string()).collect()
        };
        let mut out = Vec::new();
        let mut err = Vec::new();
        let seen_audit = std::sync::atomic::AtomicBool::new(false);
        let seen_pin = std::sync::atomic::AtomicBool::new(false);
        let mut audit = |rest: &[String]| {
            seen_audit.store(rest == ["--json"], std::sync::atomic::Ordering::Release);
            7
        };
        let mut pin = |_argv: &[String]| {
            seen_pin.store(true, std::sync::atomic::Ordering::Release);
            8
        };
        assert_eq!(
            run_with(
                &v(&["audit", "--json"]),
                &mut out,
                &mut err,
                &mut audit,
                &mut pin,
                &ops
            ),
            7
        );
        assert!(
            seen_audit.load(std::sync::atomic::Ordering::Acquire)
                && !seen_pin.load(std::sync::atomic::Ordering::Acquire)
        );
        assert_eq!(
            run_with(
                &v(&["pin", "3"]),
                &mut out,
                &mut err,
                &mut audit,
                &mut pin,
                &ops
            ),
            8
        );
        assert!(seen_pin.load(std::sync::atomic::Ordering::Acquire));
        out.clear();
        assert_eq!(
            run_with(&v(&["--help"]), &mut out, &mut err, &mut audit, &mut pin, &ops),
            0
        );
        assert!(String::from_utf8_lossy(&out).starts_with("usage: tensorfold slide rollback"));
        err.clear();
        assert_eq!(
            run_with(&v(&["bad"]), &mut out, &mut err, &mut audit, &mut pin, &ops),
            2
        );
        assert!(String::from_utf8_lossy(&err).contains("usage:"));
    }
}

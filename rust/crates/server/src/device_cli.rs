//! `tensorfold device [--json] [--rescan]`, the summary bare `tensorfold`
//! and `--help` print, and serve's early check.
//!
//! Port of `zig/src/server/device_cli.zig` (92 lines): argument parsing, the
//! JSON report builder, the text report selection and the serve refusal over
//! the device profile seams. The live quick scan and the checkpoint listing
//! (`read.quick`, `checkpoint_cli.onDisk`) remain unported, so [`run`] is not
//! wired into the CLI; [`serve_refusal_with`] takes the quick machine the
//! caller read.

use super::device::machine::Machine;
use super::device::profile::{self, Doc};
use super::device::report::{self, Fit};
use super::device::scan;
use super::device::support::{self, Offer, Support, Verdict};
use serde_json::{json, Value};
use std::path::Path;

/// Upstream: `device_cli.zig:10  pub const usage`.
pub const USAGE: &str = "usage: tensorfold device [--json] [--rescan]\n";

/// The `device` arguments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub json: bool,
    pub rescan: bool,
}

/// What the argument walk decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parsed {
    Run(Options),
    Help,
    UsageError,
}

/// The argument walk of upstream's `device_cli.zig:23  pub fn main`: `--json`,
/// `--rescan`, `--help`/`-h`; anything else is the usage error (exit 2).
pub fn parse_args(args: &[String]) -> Parsed {
    let mut options = Options::default();
    for arg in args {
        if arg == "--json" {
            options.json = true;
        } else if arg == "--rescan" {
            options.rescan = true;
        } else if arg == "--help" || arg == "-h" {
            return Parsed::Help;
        } else {
            return Parsed::UsageError;
        }
    }
    Parsed::Run(options)
}

/// The verdict's tag name, as Zig's enum serializes in the JSON document.
pub fn verdict_tag(verdict: Verdict) -> &'static str {
    match verdict {
        Verdict::Fits => "fits",
        Verdict::TooLarge => "too_large",
        Verdict::NotHere => "not_here",
        Verdict::NotServed => "not_served",
    }
}

/// The `--json` document: the machine, what runs here, its support and the
/// checkpoints on disk.
///
/// Upstream: `device_cli.zig:62` (the `std.json.Stringify` object).
pub fn json_document(doc: &Doc, support: &Support, fits: &[Fit<'_>]) -> Value {
    json!({
        "schema": doc.schema,
        "scanned_at": doc.scanned_at,
        "binary_version": doc.binary_version,
        "fingerprint": doc.fingerprint,
        "scan": doc.scan.tag(),
        "machine": profile::machine_value(&doc.machine),
        "support": profile::support_value(support),
        "models": fits
            .iter()
            .map(|f| json!({
                "repo": f.repo,
                "title": f.title,
                "model_type": f.model_type,
                "bytes": f.bytes,
                "resident": f.resident,
                "verdict": verdict_tag(f.verdict),
            }))
            .collect::<Vec<_>>(),
    })
}

/// The output text: indented JSON with a trailing newline, or the short report.
///
/// Upstream: `device_cli.zig:64-76`.
pub fn format_output(
    options: Options,
    doc: &Doc,
    support: &Support,
    version: &str,
    fits: &[Fit<'_>],
) -> String {
    if options.json {
        let value = json_document(doc, support, fits);
        let mut out = serde_json::to_string_pretty(&value).expect("device JSON");
        out.push('\n');
        out
    } else {
        report::full(doc, support, version, fits)
    }
}

/// Why serve should stop before loading `model_type`, from a current saved
/// profile's certain facts only; None to go on as before.
///
/// Upstream: `device_cli.zig:82  pub fn serveRefusal`.
pub fn serve_refusal_with(
    quick: Option<&Machine>,
    lookup: &dyn Fn(&str) -> Option<String>,
    version: &str,
    offer: Option<&Offer>,
    model_type: &str,
    file_override: Option<&str>,
) -> Option<String> {
    // TENSORFOLD_DEVICE_CHECK=0 skips this check, for a profile that names
    // the machine wrongly
    if lookup("TENSORFOLD_DEVICE_CHECK").as_deref() == Some("0") {
        return None;
    }
    let file = file_override
        .map(str::to_string)
        .or_else(|| profile::path_with(lookup))?;
    let quick = quick?;
    let doc = scan::fresh(Some(Path::new(&file)), quick, version)?;
    let support = support::derive(&doc.machine, offer?);
    let why = support::refusal(&support, model_type)?;
    Some(format!(
        "{why} (from ~/.tensorfold/device.json; `tensorfold device --rescan` checks again)"
    ))
}

/// One checkpoint the report lists, from the CLI's checkpoint listing
/// (`checkpoint_cli.onDisk` upstream, `models::onDisk` in the port).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    pub repo: String,
    pub title: String,
    pub model_type: String,
    pub bytes: u64,
    pub resident: u64,
}

/// The `device` command: scan (when the profile is missing, stale or quick) and
/// write the report; the exit code. Upstream: `device_cli.zig:23  pub fn main`.
///
/// # Errors
/// The writers' I/O error.
#[allow(clippy::too_many_arguments)]
pub fn run_with(
    out: &mut dyn std::io::Write,
    err: &mut dyn std::io::Write,
    options: Options,
    file: Option<&Path>,
    quick: Machine,
    bin: &scan::Binary<'_>,
    now: &str,
    checkpoints: &[Checkpoint],
) -> std::io::Result<u8> {
    let got = scan::current(file, quick, bin, now, options.rescan, true);
    let fits: Vec<Fit<'_>> = checkpoints
        .iter()
        .map(|c| Fit {
            repo: &c.repo,
            title: &c.title,
            model_type: &c.model_type,
            bytes: c.bytes,
            resident: Some(c.resident),
            verdict: support::fit(
                &got.support,
                bin.offer.families,
                &c.model_type,
                c.resident,
            ),
        })
        .collect();
    let text = format_output(options, &got.doc, &got.support, bin.version, &fits);
    out.write_all(text.as_bytes())?;
    if file.is_none() {
        err.write_all(
            b"tensorfold device: no HOME or USERPROFILE, so the profile was not saved\n",
        )?;
    }
    if file.is_some() && got.scanned.is_some() && !got.saved {
        err.write_all(b"tensorfold device: could not write ~/.tensorfold/device.json\n")?;
    }
    Ok(0)
}

/// `serve_refusal_with` reading the profile path from this process's
/// environment.
pub fn serve_refusal(
    quick: Option<&Machine>,
    version: &str,
    offer: Option<&Offer>,
    model_type: &str,
) -> Option<String> {
    serve_refusal_with(
        quick,
        &|name| std::env::var(name).ok(),
        version,
        offer,
        model_type,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::machine::{self, Os};
    use crate::device::profile::{Doc, Scan};
    use crate::device::support::{Offer, Support};

    /// Port-added: `--json`, `--rescan`, `--help`/`-h` and any unknown
    /// argument follow upstream's walk.
    #[test]
    fn device_cli_parses_json_rescan_help_and_refuses_unknown_arguments() {
        let args = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(parse_args(&args(&[])), Parsed::Run(Options::default()));
        assert_eq!(
            parse_args(&args(&["--json", "--rescan"])),
            Parsed::Run(Options { json: true, rescan: true })
        );
        assert_eq!(parse_args(&args(&["--help"])), Parsed::Help);
        assert_eq!(parse_args(&args(&["-h"])), Parsed::Help);
        assert_eq!(parse_args(&args(&["--JSON"])), Parsed::UsageError);
        assert_eq!(parse_args(&args(&["model"])), Parsed::UsageError);
        for verdict in [
            Verdict::Fits,
            Verdict::TooLarge,
            Verdict::NotHere,
            Verdict::NotServed,
        ] {
            assert!(!verdict_tag(verdict).contains('-'));
        }
    }

    fn profile_doc(quick: &Machine, version: &str) -> Doc {
        Doc {
            schema: profile::SCHEMA,
            scanned_at: "2026-11-13T01:00:00Z".into(),
            binary_version: version.into(),
            fingerprint: scan::hex_bytes(&machine::fingerprint(quick)),
            scan: Scan::Quick,
            machine: quick.clone(),
            support: Support::default(),
        }
    }

    fn quick_linux() -> Machine {
        Machine {
            os: Os::Linux,
            os_version: "test".into(),
            arch: "x86_64".into(),
            cpu: "test cpu".into(),
            cores: 8,
            ram: 16 << 30,
            ..Machine::default()
        }
    }

    fn quick_macos_m1() -> Machine {
        Machine {
            os: Os::Macos,
            os_version: "test".into(),
            arch: "aarch64".into(),
            cpu: "Apple M1".into(),
            cores: 8,
            ram: 16 << 30,
            ..Machine::default()
        }
    }

    /// Port-added: the JSON document carries the profile fields, the derived
    /// support and each on-disk model's verdict with its tag.
    #[test]
    fn device_cli_json_document_names_the_machine_support_and_models() {
        let quick = quick_linux();
        let offer = Offer::default();
        let support = support::derive(&quick, &offer);
        let doc = profile_doc(&quick, "1.2.3");
        let fits = [Fit {
            repo: "Org/Pack",
            title: "Family",
            model_type: "qwen4",
            bytes: 17 << 30,
            resident: Some(12 << 30),
            verdict: Verdict::TooLarge,
        }];
        let value = json_document(&doc, &support, &fits);
        assert_eq!(value["schema"], 1);
        assert_eq!(value["scanned_at"], "2026-11-13T01:00:00Z");
        assert_eq!(value["binary_version"], "1.2.3");
        assert_eq!(value["scan"], "quick");
        assert_eq!(value["machine"]["os"], "linux");
        assert_eq!(value["machine"]["gpus"], json!([]));
        assert_eq!(value["support"]["backend"], Value::Null);
        assert_eq!(value["models"][0]["repo"], "Org/Pack");
        assert_eq!(value["models"][0]["verdict"], "too_large");
        assert_eq!(value["models"][0]["resident"], json!(12u64 << 30));
        let options = Options { json: true, ..Options::default() };
        let text = format_output(options, &doc, &support, "1.2.3", &fits);
        assert!(text.ends_with('\n'));
        let round: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(round["schema"], 1);
        let text = format_output(Options::default(), &doc, &support, "1.2.3", &fits);
        assert!(text.starts_with("This machine: "));
        assert!(text.contains("Org/Pack"));
    }

    /// Port-added: `run_with` scans and saves a missing profile, lists the
    /// checkpoints with their verdicts, and returns 0.
    #[test]
    fn device_cli_run_with_scans_saves_lists_checkpoints_and_warns_without_a_home() {
        let quick = quick_linux();
        let version = "1.2.3";
        let dir = std::env::temp_dir().join(format!(
            "tf-device-run-{}-{}",
            std::process::id(),
            crate::clock::now_ns()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(".tensorfold").join("device.json");
        let offer = Offer::default();
        let bin = scan::Binary {
            version,
            offer,
            driver: None,
        };
        let checkpoints = [Checkpoint {
            repo: "Org/Pack".into(),
            title: "Family".into(),
            model_type: "qwen4".into(),
            bytes: 17 << 30,
            resident: 12 << 30,
        }];
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &mut out,
            &mut err,
            Options { json: true, rescan: false },
            Some(&file),
            quick.clone(),
            &bin,
            "2026-11-13T01:00:00Z",
            &checkpoints,
        )
        .unwrap();
        assert_eq!(code, 0);
        assert!(err.is_empty(), "{}", String::from_utf8_lossy(&err));
        let value: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(value["scan"], "quick");
        assert_eq!(value["models"][0]["repo"], "Org/Pack");
        assert_eq!(value["models"][0]["verdict"], "not_served");
        assert!(file.is_file(), "the profile was saved");
        // second call reads the saved profile without rescanning
        let mut out2 = Vec::new();
        let mut err2 = Vec::new();
        run_with(
            &mut out2,
            &mut err2,
            Options { json: true, rescan: false },
            Some(&file),
            quick.clone(),
            &bin,
            "2026-11-13T01:00:00Z",
            &checkpoints,
        )
        .unwrap();
        let value2: Value = serde_json::from_slice(&out2).unwrap();
        assert_eq!(value2["scanned_at"], "2026-11-13T01:00:00Z");
        // no profile path: the report still renders and the warning names HOME
        let mut out3 = Vec::new();
        let mut err3 = Vec::new();
        run_with(
            &mut out3,
            &mut err3,
            Options::default(),
            None,
            quick,
            &bin,
            "2026-11-13T01:00:00Z",
            &[],
        )
        .unwrap();
        assert!(String::from_utf8_lossy(&out3).contains("This machine:"));
        assert!(String::from_utf8_lossy(&err3).contains("no HOME or USERPROFILE"));
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Port-added: serve refuses only a current profile's certain facts, with
    /// the profile suffix; `TENSORFOLD_DEVICE_CHECK=0` and a stale profile
    /// skip it.
    #[test]
    fn device_cli_serve_refusal_uses_only_a_current_profile_and_honors_the_skip() {
        let quick = quick_macos_m1();
        let version = "1.2.3";
        let doc = profile_doc(&quick, version);
        let dir = std::env::temp_dir().join(format!(
            "tf-device-cli-{}-{}",
            std::process::id(),
            crate::clock::now_ns()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("device.json");
        std::fs::write(&file, profile::write(&doc)).unwrap();
        let path = file.to_string_lossy().into_owned();
        let lookup = |name: &str| -> Option<String> {
            match name {
                "TENSORFOLD_DEVICE_CHECK" => None,
                "HOME" => Some(dir.to_string_lossy().into_owned()),
                _ => None,
            }
        };
        let offer = Offer {
            backends: &["metal"],
            families: &[crate::device::support::Family {
                model_type: "llama",
                formats: &["mlx-q4g64"],
            }],
            ..Offer::default()
        };
        let why = serve_refusal_with(
            Some(&quick),
            &lookup,
            version,
            Some(&offer),
            "llama",
            Some(&path),
        )
        .expect("refused");
        assert!(why.starts_with("llama does not run on this machine:"));
        assert!(why.ends_with(
            "(from ~/.tensorfold/device.json; `tensorfold device --rescan` checks again)"
        ));
        let skip = |name: &str| -> Option<String> {
            if name == "TENSORFOLD_DEVICE_CHECK" {
                Some("0".into())
            } else {
                lookup(name)
            }
        };
        assert_eq!(
            serve_refusal_with(
                Some(&quick),
                &skip,
                version,
                Some(&offer),
                "llama",
                Some(&path)
            ),
            None
        );
        // a different binary version is stale, so no refusal
        let stale = serve_refusal_with(
            Some(&quick),
            &lookup,
            "9.9.9",
            Some(&offer),
            "llama",
            Some(&path),
        );
        assert_eq!(stale, None);
        // without the quick machine or offer the check goes on as before
        assert_eq!(
            serve_refusal_with(None, &lookup, version, Some(&offer), "llama", Some(&path)),
            None
        );
        assert_eq!(
            serve_refusal_with(
                Some(&quick),
                &lookup,
                version,
                None,
                "llama",
                Some(&path)
            ),
            None
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

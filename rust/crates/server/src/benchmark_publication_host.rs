//! Host-safe publication walks for the benchmark command.
//!
//! Mirrors the two walks of `zig/src/server/benchmark_publication_test.zig`
//! (`:29` and `:52`). Labelled adaptation: this base has no `benchmark.zig`
//! command driver or `Publication` service table, so this module carries a
//! local in-process command/publication harness over the existing
//! `benchmark_args`, `benchmark_receipt`, `benchmark_check`,
//! `benchmark_upload` and `benchmark_server` APIs. The injected services
//! count calls and never reach the network; the harness models the command's
//! publish path and run preflight only.

use crate::benchmark_args::{self, Action, Args, Backend, ParseError};
use crate::benchmark_check::{self, Mode};
use crate::benchmark_receipt::{self, test_support};
use crate::benchmark_server;
use crate::benchmark_upload::{self, Ack, Options};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const NOW_MS: i64 = 1_767_225_660_000;

/// Inert publication effects: call counts and fixed answers, no network.
#[derive(Default)]
struct Publication {
    touched: [usize; 3],
    stop_at_credential: bool,
}

impl Publication {
    fn credential(&mut self, _o: &Options, problem: &mut String) -> Option<String> {
        self.touched[0] += 1;
        if self.stop_at_credential {
            *problem = "inert credential boundary".into();
            return None;
        }
        Some("inert-publication-value".into())
    }

    fn verify_public(&mut self, _o: &Options, _v: &Value, _problem: &mut String) -> bool {
        self.touched[1] += 1;
        true
    }

    fn upload(&mut self, _o: &Options, _v: &Value, _problem: &mut String) -> Option<Ack> {
        self.touched[2] += 1;
        Some(Ack {
            id: "inert".into(),
            status: "pending".into(),
            results_url: None,
        })
    }
}

struct Command {
    home: PathBuf,
    env: BTreeMap<String, String>,
    out: String,
    err: String,
    publication: Publication,
}

impl Command {
    fn new(home: PathBuf) -> Command {
        Command {
            home,
            env: BTreeMap::new(),
            out: String::new(),
            err: String::new(),
            publication: Publication::default(),
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.home.join(name)
    }

    fn has(&self, text: &str) -> bool {
        self.out.contains(text) || self.err.contains(text)
    }

    fn fail(&mut self, message: &str) -> u8 {
        self.err
            .push_str(&format!("tensorfold benchmark: {message}\n"));
        1
    }

    fn options(&self, api: &str) -> Options {
        Options::new(api, self.env.clone(), &self.home, NOW_MS)
    }

    /// Mirrors `zig/src/server/benchmark.zig:188  fn publish`.
    fn publish(&mut self, args: &Args, v: &Value) -> u8 {
        let mut problem = String::new();
        let Some(api) = benchmark_upload::api_url(&args.upload_url, &mut problem) else {
            return self.fail(&problem);
        };
        let o = self.options(&api);
        if !benchmark_check::receipt(v, Mode::Publish, o.now_ms, &mut problem) {
            return self.fail(&problem);
        }
        if !benchmark_upload::publication_allowed(v, &mut problem) {
            return self.fail(&problem);
        }
        if self.publication.credential(&o, &mut problem).is_none() {
            return self.fail(&problem);
        }
        if !self.publication.verify_public(&o, v, &mut problem) {
            return self.fail(&problem);
        }
        self.out.push_str("Public upload preview:\n");
        self.out.push_str(&benchmark_receipt::preview(v));
        self.out
            .push_str("New submissions are community-reported and pending moderation.\n");
        if !args.yes {
            return self
                .fail("Publishing needs explicit consent; inspect the receipt and pass --yes");
        }
        let Some(ack) = self.publication.upload(&o, v, &mut problem) else {
            return self.fail(&problem);
        };
        self.out
            .push_str(&format!("Submission {}: {}\n", ack.id, ack.status));
        if let Some(u) = ack.results_url {
            self.out.push_str(&format!("{u}\n"));
        }
        0
    }

    /// Mirrors the pre-start checks of `zig/src/server/benchmark.zig:326  fn run`.
    fn run(&mut self, args: &Args) -> u8 {
        let backend = match args.backend {
            Backend::Auto => benchmark_server::build_backend(),
            Backend::Mlx => "mlx",
            Backend::Cuda => "cuda",
            Backend::Rocm => "rocm",
        };
        if !matches!(backend, "mlx" | "cuda" | "rocm") {
            return self.fail(&format!(
                "community-v2 runs cover mlx, cuda and rocm; this build serves {backend}"
            ));
        }
        if backend == "rocm" && args.publish {
            return self.fail(benchmark_check::ROCM_LOCAL);
        }
        if args.publish && !benchmark_upload::V2_SUBMISSIONS_ENABLED {
            return self.fail(benchmark_upload::V2_DISABLED);
        }
        if args.publish {
            let mut problem = String::new();
            let Some(api) = benchmark_upload::api_url(&args.upload_url, &mut problem) else {
                return self.fail(&problem);
            };
            let o = self.options(&api);
            if self.publication.credential(&o, &mut problem).is_none() {
                return self.fail(&problem);
            }
        }
        self.fail("benchmark run driver is not ported")
    }

    /// Mirrors `zig/src/server/benchmark.zig:91  pub fn command` for the host paths.
    fn command(&mut self, argv: &[&str]) -> u8 {
        self.out.clear();
        self.err.clear();
        let args = match benchmark_args::parse(argv) {
            Ok(a) => a,
            Err(ParseError::Usage(problem)) => {
                self.err.push_str(&format!(
                    "{}\ntensorfold benchmark: error: {problem}\n",
                    benchmark_args::USAGE_LINE
                ));
                return 2;
            }
            Err(ParseError::Invalid(problem)) => return self.fail(&problem),
        };
        match args.action {
            Action::Publish | Action::Inspect => {
                let file = args.file.as_deref().unwrap_or("");
                let path = if let Some(rest) = file.strip_prefix("~/") {
                    self.home.join(rest)
                } else {
                    PathBuf::from(file)
                };
                let mut problem = String::new();
                let Some(v) = benchmark_receipt::load(&path, NOW_MS, &mut problem) else {
                    return self.fail(&problem);
                };
                if args.action == Action::Publish {
                    return self.publish(&args, &v);
                }
                0
            }
            Action::Run => self.run(&args),
            _ => 0,
        }
    }
}

impl Drop for Command {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

/// Mirrors `zig/src/server/benchmark_publication_test.zig:29  test
/// "benchmark publication: saved v2 refuses every effect while v1 still
/// reaches the services"`.
#[test]
fn saved_v2_refuses_every_effect_while_v1_still_reaches_the_services() {
    let root = test_support::tmp_dir("publication-effects");
    let mut r = Command::new(root);
    let out = r.path("v2.json");
    let mut why = String::new();
    assert!(
        benchmark_receipt::save(&test_support::valid(), &out, NOW_MS, &mut why),
        "{why}"
    );
    r.publication = Publication::default();
    r.publication.stop_at_credential = false;
    let out_text = out.to_string_lossy().into_owned();
    let code = r.command(&["publish", &out_text, "--yes"]);
    assert_eq!(r.publication.touched, [0, 0, 0]);
    assert_eq!(code, 1);
    assert!(r.has(benchmark_upload::V2_DISABLED));
    let legacy = r.path("v1.json");
    assert!(
        benchmark_receipt::save(&test_support::legacy(), &legacy, NOW_MS, &mut why),
        "{why}"
    );
    let legacy_text = legacy.to_string_lossy().into_owned();
    assert_eq!(r.command(&["publish", &legacy_text, "--yes"]), 0);
    assert_eq!(r.publication.touched, [1, 1, 1]);
}

/// Mirrors `zig/src/server/benchmark_publication_test.zig:52  test
/// "benchmark publication: run publish refuses before credentials, server
/// work or a saved receipt"`.
#[test]
fn run_publish_refuses_before_credentials_server_work_or_a_saved_receipt() {
    let root = test_support::tmp_dir("publication-run");
    let mut r = Command::new(root);
    for backend in ["cuda", "mlx"] {
        let out = r.path("run.json");
        r.publication = Publication::default();
        r.publication.stop_at_credential = true;
        let out_text = out.to_string_lossy().into_owned();
        let code = r.command(&[
            "example-org/test-model",
            "--backend",
            backend,
            "--publish",
            "--output",
            &out_text,
        ]);
        assert_eq!(code, 1);
        assert_eq!(r.publication.touched, [0, 0, 0]);
        assert!(r.has(benchmark_upload::V2_DISABLED));
        assert!(!r.has("This generates model replies"));
        assert!(!Path::new(&out).exists());
    }
}

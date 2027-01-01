//! Remaining host-safe server benchmark group walks.
//!
//! Mirrors the last three walks of `zig/src/server/benchmark_group_test.zig`
//! (`:128`, `:161`, `:198`). Concurrent branch 287 owns the first four walks
//! and the `benchmark_group_test.rs` filename, so this module is additive.
//! Labelled adaptation: the Zig walks run the full `benchmark.zig` command
//! (spawning a serve stand-in for the managed half); this base has no
//! `benchmark` command port, so the local in-process harness drives the
//! existing fake server, `benchmark_manifest::parse/fetch`,
//! `benchmark_stream::run`, `benchmark_receipt` and core `benchmark_group`
//! APIs directly and models the managed half without a child process. The
//! `:198` walk uses the production `Manager::read_benchmark` copy under the
//! idle-unload lock.

use crate::benchmark_fake::{Fake, Route, json_reply, reply};
use crate::benchmark_manifest;
use crate::benchmark_receipt::{self, Hardware, Model, Runtime, Settings, test_support};
use crate::benchmark_server;
use crate::benchmark_stream::{self, Opts, Target};
use crate::idle_unload::{self, Host, OpenError, Startup};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tensorfold_core::benchmark_group::{MAX_RANKS, Wire, assemble};
use tensorfold_core::benchmark_info::Snapshot;
use tensorfold_engine::{Engine, Info, Memory, Request, Status, SubmitError};

const NOW_MS: i64 = 1_767_225_660_000;
const SERVED: &str = ".tensorfold-benchmark";

/// Synthetic loaded topology shared by the benchmark host walks.
///
/// Mirrors `zig/src/server/benchmark_group_fixture.zig:8  pub fn topology`.
fn topology(world: u32, multi: bool) -> Value {
    let mut all = [Wire::default(); MAX_RANKS];
    for (i, w) in all[..world as usize].iter_mut().enumerate() {
        *w = Wire {
            rank: i as u32,
            world,
            memory: 128u64 << 30,
            gpu_memory: 120u64 << 30,
            device_known: 1,
            ..Wire::default()
        };
        w.node[0] = if multi { i as u8 + 1 } else { 1 };
        w.device[0] = i as u8 + 1;
        w.cpu[..11].copy_from_slice(b"Example CPU");
        w.gpu[..11].copy_from_slice(b"Example GPU");
    }
    let bytes = assemble(&all[..world as usize]).expect("assembled group");
    crate::json_parse::parse(bytes.as_bytes()).expect("group json")
}

/// The server's manifest document for a loaded world.
///
/// Mirrors `zig/src/server/benchmark_group_test.zig:16  pub fn document`.
fn document(world: u32, backend: &str) -> Value {
    let g = topology(world, true);
    let mut rt = Map::new();
    rt.insert("tensorfold_version".into(), "9.8.7".into());
    rt.insert("backend".into(), backend.into());
    rt.insert("python_version".into(), "none".into());
    rt.insert(
        "platform".into(),
        if backend == "mlx" { "macos" } else { "linux" }.into(),
    );
    let mut model = Map::new();
    model.insert(
        "revision".into(),
        "0123456789abcdef0123456789abcdef01234567".into(),
    );
    let hardware = g
        .get("nodes")
        .and_then(Value::as_array)
        .and_then(|nodes| nodes.first())
        .and_then(|node| node.get("hardware"))
        .expect("node hardware")
        .clone();
    let mut o = Map::new();
    o.insert("schema_version".into(), Value::from(1u8));
    o.insert("rank_count".into(), Value::from(world));
    o.insert("group".into(), g);
    o.insert("runtime".into(), Value::Object(rt));
    o.insert("model".into(), Value::Object(model));
    o.insert("hardware".into(), hardware);
    Value::Object(o)
}

fn routes(manifest: &str) -> Vec<Route> {
    vec![
        Route::new(
            "GET",
            "/health",
            vec![json_reply(
                "200 OK",
                "{\"status\":\"ok\",\"warming\":false}",
            )],
        ),
        Route::new(
            "GET",
            "/v1/models",
            vec![json_reply(
                "200 OK",
                "{\"data\":[{\"id\":\".tensorfold-benchmark\"}]}",
            )],
        ),
        Route::new(
            "GET",
            "/v1/benchmark/manifest",
            vec![json_reply("200 OK", manifest)],
        ),
        Route::new("POST", "/v1/completions", vec![reply(false, 4, 15)]),
        Route::new("POST", "/v1/chat/completions", vec![reply(true, 4, 15)]),
    ]
}

/// The receipt note `show` prints for an attached run that is not ranked.
///
/// Mirrors the attached branch of `zig/src/server/benchmark.zig:248`-`:254`.
fn unranked_note(managed: bool, v: &Value) -> Option<&'static str> {
    if managed {
        return None;
    }
    let source = v
        .get("hardware")
        .and_then(|h| h.get("source"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let version = v
        .get("runtime")
        .and_then(|r| r.get("tensorfold_version"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let pinned = v
        .get("settings")
        .and_then(|s| s.get("rank_count"))
        .is_some_and(|r| !r.is_null())
        && v.get("model")
            .and_then(|m| m.get("revision"))
            .is_some_and(|r| !r.is_null());
    if source == "unavailable" || version == "unknown" {
        Some(
            "Attached-server hardware and checkpoint revisions are unknown; this result is unranked.",
        )
    } else if !pinned {
        Some(
            "The attached server's manifest does not attest a rank count and checkpoint revision; this result is unranked.",
        )
    } else {
        None
    }
}

struct GroupRun {
    root: PathBuf,
    env: BTreeMap<String, String>,
    out: String,
}

impl GroupRun {
    fn new(tag: &str) -> GroupRun {
        GroupRun {
            root: test_support::tmp_dir(tag),
            env: BTreeMap::new(),
            out: String::new(),
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    fn has(&self, text: &str) -> bool {
        self.out.contains(text)
    }

    /// One host-safe run from a fake server manifest to a saved and loaded receipt.
    fn command(&mut self, managed: bool, backend: &str, manifest: &str) -> Value {
        self.out.clear();
        let fake = Fake::start(routes(manifest));
        let base = fake.url("");
        if managed {
            // Managed runs wait for their own serve child; in-process this is
            // the fake server's readiness probe.
            assert!(benchmark_server::probe(&base, SERVED, None));
        }
        let target = Target {
            base: base.clone(),
            served: SERVED.into(),
            ..Target::default()
        };
        let facts = benchmark_manifest::fetch(&base, backend).expect("server manifest");
        let thinking = benchmark_stream::discover_thinking(&target);
        let target = Target {
            thinking_switch: thinking.switchable,
            thinking_applicable: thinking.applicable,
            ..target
        };
        let opts = Opts {
            tokens: 4,
            reps: 1,
            temperatures: vec![0.0],
            serial: false,
            timeout_s: 5.0,
            chat_only: false,
        };
        let samples = benchmark_stream::run(&target, &opts, None);
        let model = if managed {
            Model {
                repo_id: None,
                revision: facts.revision.clone(),
                local: true,
                ..Model::default()
            }
        } else {
            Model {
                repo_id: Some("example-org/test-model".into()),
                revision: facts.revision.clone(),
                local: false,
                ..Model::default()
            }
        };
        let settings = Settings {
            thinking_mode: None,
            tokens: 4,
            repetitions: 1,
            temperatures: vec![0.0],
            serial: false,
            context_tokens: None,
            managed,
            rank_count: facts.rank_count,
            group: facts.group.clone(),
            kv_cache: if managed { Some("bf16".into()) } else { None },
        };
        let v = benchmark_receipt::value(
            "00000000-0000-4000-8000-000000000001",
            "2026-01-01T00:00:00Z",
            &model,
            &Runtime {
                tensorfold_version: facts.runtime.tensorfold_version.clone(),
                backend: facts.runtime.backend.clone(),
                python_version: facts.runtime.python_version.clone(),
                platform: facts.runtime.platform.clone(),
                driver: facts.runtime.driver.clone(),
            },
            &Hardware {
                cpu_model: facts.hardware.cpu_model.clone(),
                form_factor: facts.hardware.form_factor,
                system_memory_bytes: facts.hardware.system_memory_bytes,
                memory_type: facts.hardware.memory_type.clone(),
                gpus: facts.hardware.gpus.clone(),
                source: facts.hardware.source.clone(),
            },
            &settings,
            &samples,
        );
        let out = self.path("run.json");
        let mut problem = String::new();
        assert!(
            benchmark_receipt::save(&v, &out, NOW_MS, &mut problem),
            "{problem}"
        );
        let loaded = benchmark_receipt::load(&out, NOW_MS, &mut problem)
            .unwrap_or_else(|| panic!("receipt load: {problem}"));
        if let Some(note) = unranked_note(managed, &loaded) {
            self.out.push_str(note);
            self.out.push('\n');
        }
        fake.stop();
        loaded
    }
}

impl Drop for GroupRun {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// Mirrors `zig/src/server/benchmark_group_test.zig:128  test "benchmark
/// group: both managed and attached CLI runs copy the loaded server count
/// despite client hints"`.
#[test]
fn both_managed_and_attached_cli_runs_copy_the_loaded_server_count_despite_client_hints() {
    let mut r = GroupRun::new("group-hints");
    r.env.insert("TF_NEMOTRON_WORLD".into(), "8".into());
    r.env.insert("TF_BENCHMARK_RANK_COUNT".into(), "1".into());
    for managed in [false, true] {
        let backend = if managed {
            benchmark_server::build_backend()
        } else {
            "cuda"
        };
        let bytes = crate::json::stringify(&document(4, backend), &Default::default());
        let v = r.command(managed, backend, &bytes);
        assert_eq!(
            v.get("settings")
                .and_then(|s| s.get("rank_count"))
                .and_then(Value::as_i64),
            Some(4)
        );
        assert_eq!(
            v.get("group")
                .and_then(|g| g.get("nodes"))
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(4)
        );
    }
    assert_eq!(
        r.env.get("TF_NEMOTRON_WORLD").map(String::as_str),
        Some("8")
    );
    assert_eq!(
        r.env.get("TF_BENCHMARK_RANK_COUNT").map(String::as_str),
        Some("1")
    );
}

/// Mirrors `zig/src/server/benchmark_group_test.zig:161  test "benchmark
/// group: managed and attached CLI runs drop legacy hints without loaded
/// topology"`.
#[test]
fn managed_and_attached_cli_runs_drop_legacy_hints_without_loaded_topology() {
    let mut r = GroupRun::new("group-legacy-hints");
    r.env.insert("TF_NEMOTRON_WORLD".into(), "8".into());
    r.env.insert("TF_BENCHMARK_RANK_COUNT".into(), "1".into());
    for managed in [false, true] {
        for hint in [1u32, 2] {
            let backend = if managed {
                benchmark_server::build_backend()
            } else {
                "cuda"
            };
            let mut doc = document(hint, backend);
            doc.as_object_mut().expect("doc").shift_remove("group");
            let bytes = crate::json::stringify(&doc, &Default::default());
            let v = r.command(managed, backend, &bytes);
            assert!(
                v.get("settings")
                    .and_then(|s| s.get("rank_count"))
                    .is_some_and(Value::is_null)
            );
            assert!(v.get("group").is_none());
            if !managed {
                assert!(r.has("unranked"), "{}", r.out);
            }
            assert!(
                v.get("runtime")
                    .and_then(|rt| rt.get("backend"))
                    .and_then(Value::as_str)
                    .is_some()
            );
        }
    }
}

/// Minimal fake engine for the idle-unload inventory walk.
struct BenchEngine;

struct BenchShared {
    closed: AtomicBool,
}

impl Engine for BenchEngine {
    fn info(&self) -> Info {
        Info::default()
    }

    fn submit(
        &self,
        _id: tensorfold_engine::Id,
        _request: Box<Request<'static>>,
        _sink: Box<dyn tensorfold_engine::EventSink + Send>,
    ) -> Result<(), SubmitError> {
        Err(SubmitError::Closed)
    }

    fn cancel(&self, _id: tensorfold_engine::Id) {}

    fn status(&self, _stream_tokens: &mut [u32]) -> Status {
        Status::default()
    }

    fn memory(&self, _reset_peak: bool) -> Option<Memory> {
        None
    }
}

struct BenchHost {
    shared: Arc<BenchShared>,
    engine: Arc<BenchEngine>,
    info: Mutex<Info>,
    served: Mutex<Arc<dyn Engine>>,
}

impl BenchHost {
    fn new(ranks: Option<u32>, group: Option<&str>) -> Arc<BenchHost> {
        let shared = Arc::new(BenchShared {
            closed: AtomicBool::new(false),
        });
        let engine = Arc::new(BenchEngine);
        Arc::new(BenchHost {
            shared,
            served: Mutex::new(Arc::clone(&engine) as Arc<dyn Engine>),
            engine,
            info: Mutex::new(Info {
                lanes: 1,
                name: "fake".into(),
                benchmark_ranks: ranks,
                benchmark_group: group.map(str::to_string),
                ..Info::default()
            }),
        })
    }
}

impl Host for BenchHost {
    fn info(&self) -> Info {
        self.info.lock().unwrap().clone()
    }

    fn engine(&self) -> Arc<dyn Engine> {
        Arc::clone(&self.served.lock().unwrap())
    }

    fn open(&self, _problem: &mut String) -> Result<Option<Arc<dyn Engine>>, OpenError> {
        self.shared.closed.store(false, Ordering::Release);
        Ok(Some(Arc::clone(&self.engine) as Arc<dyn Engine>))
    }

    fn close_held(&self) {
        self.shared.closed.store(true, Ordering::Release);
        // The closed engine no longer owns its loaded inventory.
        let mut info = self.info.lock().unwrap();
        info.benchmark_ranks = None;
        info.benchmark_group = None;
    }

    fn replace(&self, _engine: Arc<dyn Engine>) {
        self.shared.closed.store(false, Ordering::Release);
    }

    fn attach_recall(&self, _engine: &Arc<dyn Engine>) -> bool {
        false
    }

    fn set_engine(&self, engine: Arc<dyn Engine>) {
        *self.served.lock().unwrap() = engine;
    }

    fn publish(&self, engine: Arc<dyn Engine>, info: Info) {
        *self.served.lock().unwrap() = engine;
        *self.info.lock().unwrap() = info;
    }
}

/// Mirrors `zig/src/server/benchmark_group_test.zig:198  test "benchmark
/// group: the unload lifetime lock copies inventory before a parked engine
/// frees it"`.
#[test]
fn the_unload_lifetime_lock_copies_inventory_before_a_parked_engine_frees_it() {
    let host = BenchHost::new(Some(4), Some("frozen-inventory"));
    let (startup, manager) = idle_unload::start_server(1, Some(Arc::clone(&host) as Arc<dyn Host>));
    assert_eq!(startup, Startup::Enabled);
    let manager = manager.expect("manager");
    let saved = manager.read_benchmark();
    assert_eq!(
        saved,
        Snapshot {
            ranks: Some(4),
            group: Some("frozen-inventory".into()),
        }
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !manager.is_parked() {
        assert!(
            std::time::Instant::now() < deadline,
            "idle unload did not park"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let parked = manager.read_benchmark();
    assert_eq!(parked.ranks, None);
    assert_eq!(parked.group, None);
    assert_eq!(saved.group.as_deref(), Some("frozen-inventory"));
    assert!(host.info().benchmark_group.is_none());
    manager.stop();
}

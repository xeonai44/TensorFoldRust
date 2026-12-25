//! The load ledger in the scrape: this server's identity, parked state and
//! activity, and each group a host fills.
//!
//! Port of `zig/src/server/load_metrics.zig` (178 lines) with its
//! `load_metrics_test.zig` walks (6 tests).

use crate::load_ledger::{Mode, Pool, RouteGroup, Snapshot, ROUTE_GROUPS};
use serde_json::{json, Map, Value};
use tensorfold_core::wait_reason::{self, Failure};

const PREFIX: &str = "tensorfold:";

const WAIT_NAMES: [&str; wait_reason::WAITS] = [
    "engine_busy",
    "engine_unavailable",
    "memory_pressure",
    "kv_pool",
    "memory_floor",
    "prefill_concurrent",
    "prefix_cut",
    "state_read",
    "ledger_bytes",
    "pool_room",
];

const REFUSAL_NAMES: [&str; wait_reason::REFUSALS] = [
    "engine_busy",
    "engine_unavailable",
    "memory_pressure",
    "invalid_request",
    "max_inflight_exceeded",
    "max_inflight_per_key_exceeded",
    "admission_capacity_exceeded",
    "requests_per_second_exceeded",
];

const FAILURE_NAMES: [&str; wait_reason::FAILURES] = [
    "backend_prompt",
    "backend_round",
    "lane_memory_alone",
    "prompt_too_large",
    "planner_refused",
    "engine_stale",
];

const ROUTE_NAMES: [&str; crate::load_ledger::GROUPS] = [
    "chat_completions",
    "completions",
    "responses",
    "messages",
    "embeddings",
    "speech",
    "other",
];

fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::Window => "window",
        Mode::Paged => "paged",
        Mode::Mixed => "mixed",
    }
}

fn route_index(g: RouteGroup) -> usize {
    g as usize
}

const _: () = {
    let mut i = 0;
    while i < ROUTE_GROUPS.len() {
        assert!(ROUTE_GROUPS[i] as usize == i);
        i += 1;
    }
};

/// What `server_info` names: the served model as /health shows it, the backend
/// and the release.
///
/// Upstream: `load_metrics.zig:11  pub const Identity`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Identity<'a> {
    pub model: &'a str,
    pub backend: &'a str,
    pub version: &'a str,
}

fn family(out: &mut String, name: &str, kind: &str, help: &str) {
    use std::fmt::Write as _;
    let _ = writeln!(out, "# HELP {PREFIX}{name} {help}\n# TYPE {PREFIX}{name} {kind}");
}

fn gauge(out: &mut String, name: &str, kind: &str, help: &str, value: u64) {
    use std::fmt::Write as _;
    family(out, name, kind, help);
    let _ = writeln!(out, "{PREFIX}{name} {value}");
}

fn gauge_i(out: &mut String, name: &str, kind: &str, help: &str, value: i64) {
    use std::fmt::Write as _;
    family(out, name, kind, help);
    let _ = writeln!(out, "{PREFIX}{name} {value}");
}

/// A Prometheus label value: backslash, double quote and newline escaped.
///
/// Upstream: `load_metrics.zig:172  fn escaped`.
fn escaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
    out
}

/// The ledger's families. The request counts and preemptions stay with
/// `metrics.rs`, which takes the ledger's values.
///
/// Upstream: `load_metrics.zig:16  pub fn render`.
pub fn render(out: &mut String, s: &Snapshot, id: Identity<'_>) {
    use std::fmt::Write as _;
    family(
        out,
        "server_info",
        "gauge",
        "This server: its served model, backend, release and process instance; always 1.",
    );
    let instance = String::from_utf8_lossy(&s.instance);
    let _ = writeln!(
        out,
        "{PREFIX}server_info{{model=\"{}\",backend=\"{}\",version=\"{}\",instance=\"{}\"}} 1",
        escaped(id.model),
        escaped(id.backend),
        escaped(id.version),
        instance
    );
    gauge_i(
        out,
        "process_start_time_seconds",
        "gauge",
        "Unix time the server process started.",
        s.start_s,
    );
    gauge(
        out,
        "engine_parked",
        "gauge",
        "1 while the idle unload has closed the engine: no engine value is shown then.",
        u64::from(s.parked),
    );
    gauge(
        out,
        "lanes",
        "gauge",
        "Lanes the engine serves at once.",
        u64::from(s.lanes),
    );
    family(
        out,
        "http_requests_active",
        "gauge",
        "Model requests from the end of their headers to the end of their reply, by route group.",
    );
    for g in ROUTE_GROUPS {
        let _ = writeln!(
            out,
            "{PREFIX}http_requests_active{{route=\"{}\"}} {}",
            ROUTE_NAMES[route_index(g)],
            s.active(g)
        );
    }
    family(
        out,
        "request_refusals_total",
        "counter",
        "Requests refused with a client code: capacity, the engine's invalid_request, admission.",
    );
    for (i, name) in REFUSAL_NAMES.iter().enumerate() {
        let _ = writeln!(
            out,
            "{PREFIX}request_refusals_total{{reason=\"{name}\"}} {}",
            s.refusals[i]
        );
    }
    family(
        out,
        "request_failures_total",
        "counter",
        "Requests that ended failed with no refusal code, by fixed reason.",
    );
    for (i, name) in FAILURE_NAMES.iter().enumerate() {
        let _ = writeln!(
            out,
            "{PREFIX}request_failures_total{{reason=\"{name}\"}} {}",
            s.failed(failure(i))
        );
    }
    if let Some(r) = s.requests {
        family(
            out,
            "requests_waiting_by_reason",
            "gauge",
            "Queued requests by the one wait reason each holds; they sum to requests_waiting.",
        );
        for (i, name) in WAIT_NAMES.iter().enumerate() {
            let _ = writeln!(
                out,
                "{PREFIX}requests_waiting_by_reason{{reason=\"{name}\"}} {}",
                r.waiting_by_reason[i]
            );
        }
        gauge(
            out,
            "restore_fallbacks_total",
            "counter",
            "Requests whose saved prefix could not be restored: they prefilled from zero and were served.",
            r.restore_fallbacks,
        );
        gauge(
            out,
            "waiting_prompt_tokens",
            "gauge",
            "Prompt tokens of the queued requests, before any kept prefix restores part of them.",
            r.waiting_prompt_tokens,
        );
        if let Some(left) = r.filling_left {
            gauge(
                out,
                "filling_prompt_tokens_left",
                "gauge",
                "Prompt tokens still to prefill in the foreground passes filling now.",
                left,
            );
        }
        gauge(
            out,
            "requests_started_total",
            "counter",
            "Requests the engine accepted into its queue.",
            r.started,
        );
        gauge(
            out,
            "requests_requeued_total",
            "counter",
            "Admitted requests that lost their lane for memory before a first token and queued again.",
            r.requeued,
        );
        gauge(
            out,
            "background_yields_total",
            "counter",
            "Background prompt passes that gave their lane up because foreground work arrived.",
            r.yields,
        );
    }
    if let Some(k) = s.work {
        family(
            out,
            "scheduler_tokens_total",
            "counter",
            "Tokens the engine computed, restored or committed, by mode, as the work happened.",
        );
        let _ = writeln!(
            out,
            "{PREFIX}scheduler_tokens_total{{mode=\"prefill_compute\"}} {}",
            k.prefill_compute
        );
        let _ = writeln!(
            out,
            "{PREFIX}scheduler_tokens_total{{mode=\"prefill_cache\"}} {}",
            k.prefill_cache
        );
        let _ = writeln!(
            out,
            "{PREFIX}scheduler_tokens_total{{mode=\"decode\"}} {}",
            k.decode
        );
        family(
            out,
            "prefill_busy_seconds_total",
            "counter",
            "Engine seconds in prompt calls whose work was counted in prefill_compute.",
        );
        let _ = writeln!(
            out,
            "{PREFIX}prefill_busy_seconds_total {}",
            k.prefill_busy_ns as f64 / 1e9
        );
    }
    if let Some(c) = s.capacity {
        family(
            out,
            "kv_capacity_mode",
            "gauge",
            "How the engine holds KV state: a window a lane, one page pool, or both; always 1.",
        );
        let _ = writeln!(
            out,
            "{PREFIX}kv_capacity_mode{{mode=\"{}\"}} 1",
            mode_name(c.mode)
        );
        gauge(
            out,
            "lanes_free",
            "gauge",
            "Lanes with no admitted request.",
            u64::from(c.lanes_free),
        );
        if let Some(p) = s.pool {
            pool(out, &p);
        }
    }
}

fn failure(index: usize) -> Failure {
    match index {
        0 => Failure::BackendPrompt,
        1 => Failure::BackendRound,
        2 => Failure::LaneMemoryAlone,
        3 => Failure::PromptTooLarge,
        4 => Failure::PlannerRefused,
        _ => Failure::EngineStale,
    }
}

/// The admitted-client gauge: outside the ledger read, it keeps the scrape's
/// own connection in the count.
///
/// Upstream: `load_metrics.zig:84  pub fn renderConnections`.
pub fn render_connections(out: &mut String, open: u32) {
    gauge(
        out,
        "open_connections",
        "gauge",
        "Client connections admitted and not yet closed, over TCP or the Unix socket, including the one serving this scrape; keep-alive idle connections count.",
        u64::from(open),
    );
}

/// The `/v1/load` object; `now_s` is the read's wall time.
///
/// Upstream: `load_metrics.zig:92  pub fn object`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn object(s: &Snapshot, now_s: f64, model: &str) -> Value {
    let mut o = Map::new();
    o.insert(
        "instance".into(),
        Value::String(String::from_utf8_lossy(&s.instance).into_owned()),
    );
    o.insert("timestamp".into(), json!(now_s));
    o.insert("model".into(), Value::String(model.to_string()));
    o.insert("parked".into(), Value::Bool(s.parked));
    o.insert("lanes".into(), json!(s.lanes));
    let mut http = Map::new();
    for g in ROUTE_GROUPS {
        http.insert(ROUTE_NAMES[route_index(g)].into(), json!(s.active(g)));
    }
    o.insert("http_active".into(), Value::Object(http));
    let mut refusals = Map::new();
    for (i, name) in REFUSAL_NAMES.iter().enumerate() {
        refusals.insert((*name).into(), json!(s.refusals[i]));
    }
    o.insert("refusals".into(), Value::Object(refusals));
    if let Some(r) = s.requests {
        o.insert("running".into(), json!(r.running));
        o.insert("waiting".into(), json!(r.waiting));
        let mut by_reason = Map::new();
        for (i, name) in WAIT_NAMES.iter().enumerate() {
            by_reason.insert((*name).into(), json!(r.waiting_by_reason[i]));
        }
        o.insert("waiting_by_reason".into(), Value::Object(by_reason));
        o.insert("requests_started".into(), json!(r.started));
        o.insert("requests_requeued".into(), json!(r.requeued));
        o.insert("background_yields".into(), json!(r.yields));
        o.insert("waiting_prompt_tokens".into(), json!(r.waiting_prompt_tokens));
        if let Some(left) = r.filling_left {
            o.insert("filling_prompt_tokens_left".into(), json!(left));
        }
        o.insert("fill_unknown".into(), json!(r.fill_unknown));
    }
    if let Some(c) = s.capacity {
        let mut cap = Map::new();
        cap.insert("mode".into(), Value::String(mode_name(c.mode).into()));
        cap.insert("lanes_free".into(), json!(c.lanes_free));
        if let Some(p) = s.pool {
            let mut entry = Map::new();
            entry.insert("name".into(), json!("main"));
            entry.insert("capacity_tokens".into(), json!(p.capacity));
            entry.insert("available_tokens".into(), json!(p.available));
            entry.insert("reclaimable_tokens".into(), json!(p.reclaimable));
            entry.insert("promised_tokens".into(), json!(p.promised));
            if let Some(free) = p.run {
                entry.insert("run_available".into(), json!(free));
            }
            cap.insert("pools".into(), Value::Array(vec![Value::Object(entry)]));
        }
        o.insert("capacity".into(), Value::Object(cap));
    }
    if let Some(k) = s.work {
        let mut tokens = Map::new();
        tokens.insert("prefill_compute".into(), json!(k.prefill_compute));
        tokens.insert("prefill_cache".into(), json!(k.prefill_cache));
        tokens.insert("decode".into(), json!(k.decode));
        o.insert("tokens".into(), Value::Object(tokens));
        let mut busy = Map::new();
        busy.insert("prefill".into(), json!(k.prefill_busy_ns / 1000));
        o.insert("busy_us".into(), Value::Object(busy));
    }
    Value::Object(o)
}

fn pool(out: &mut String, p: &Pool) {
    use std::fmt::Write as _;
    let rows: [(&str, &str, u64); 4] = [
        (
            "kv_pool_capacity_tokens",
            "Tokens the page pool holds, at page granularity.",
            p.capacity,
        ),
        (
            "kv_pool_available_tokens",
            "Tokens of free pages not promised to a stream.",
            p.available,
        ),
        (
            "kv_pool_reclaimable_tokens",
            "Tokens of pages only the prompt store holds, which eviction can free.",
            p.reclaimable,
        ),
        (
            "kv_pool_promised_tokens",
            "Tokens of pages reserved for a stream and not yet taken.",
            p.promised,
        ),
    ];
    for (name, help, value) in rows {
        family(out, name, "gauge", help);
        let _ = writeln!(out, "{PREFIX}{name}{{pool=\"main\"}} {value}");
    }
    if let Some(free) = p.run {
        family(
            out,
            "kv_pool_run_available",
            "gauge",
            "1 when the family's required contiguous run of pages is free.",
        );
        let _ = writeln!(
            out,
            "{PREFIX}kv_pool_run_available{{pool=\"main\"}} {}",
            u64::from(free)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_ledger::{Capacity, Requests, RouteGroup, Snapshot, Work};
    use crate::metrics::{Metrics, Parked};
    use tensorfold_engine::engine::{Engine, Info, Memory, Status};
    use tensorfold_engine::{EventSink, Id, Request, SubmitError};

    fn id() -> Identity<'static> {
        Identity {
            model: "glm \"flash\"",
            backend: "cuda",
            version: "1.2.3",
        }
    }

    fn snapshot(parked: bool) -> Snapshot {
        Snapshot {
            instance: [b'a'; 32],
            start_s: 1_793_200_000,
            parked,
            lanes: 4,
            http: [0; crate::load_ledger::GROUPS],
            refusals: [0; wait_reason::REFUSALS],
            failures: [0; wait_reason::FAILURES],
            requests: None,
            work: None,
            capacity: None,
            pool: None,
        }
    }

    /// Fails when a `# TYPE` line names a family twice.
    fn once(body: &str) {
        let mut seen = std::collections::HashSet::new();
        for line in body.lines() {
            let Some(rest) = line.strip_prefix("# TYPE ") else {
                continue;
            };
            let name = rest.rsplit_once(' ').map_or(rest, |(n, _)| n);
            assert!(seen.insert(name.to_string()), "family {name} twice");
        }
    }

    fn has(body: &str, text: &str) -> bool {
        body.contains(text)
    }

    struct StatusEngine(Status);

    impl Engine for StatusEngine {
        fn info(&self) -> Info {
            Info::default()
        }
        fn submit(
            &self,
            _id: Id,
            _request: Box<Request<'static>>,
            _sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            Err(SubmitError::Busy)
        }
        fn cancel(&self, _id: Id) {}
        fn status(&self, _tokens: &mut [u32]) -> Status {
            self.0
        }
        fn memory(&self, _reset_peak: bool) -> Option<Memory> {
            None
        }
    }

    /// Upstream: `load_metrics_test.zig:31  test "a parked scrape shows the server values and no engine value"`.
    #[test]
    fn a_parked_scrape_shows_the_server_values_and_no_engine_value() {
        let m = Metrics::new();
        let mut out = m.render_parked(Parked {
            parked: true,
            ..Parked::default()
        });
        render(&mut out, &snapshot(true), id());
        let body = out.as_str();
        once(body);
        assert!(has(body, "tensorfold:engine_parked 1\n"));
        assert!(has(body, "tensorfold:lanes 4\n"));
        assert!(has(
            body,
            "tensorfold:http_requests_active{route=\"chat_completions\"} 0\n"
        ));
        assert!(has(body, "tensorfold:http_requests_active{route=\"other\"} 0\n"));
        for name in [
            "requests_running",
            "requests_waiting",
            "num_requests_running",
            "generation_tokens_running",
            "waiting_prompt_tokens",
            "scheduler_tokens_total",
            "kv_capacity_mode",
        ] {
            assert!(!has(body, name), "{name} in {body}");
        }
    }

    /// Upstream: `load_metrics_test.zig:49  test "a live scrape shows each group once, beside the request counts metrics.zig renders"`.
    #[test]
    fn a_live_scrape_shows_each_group_once_beside_the_request_counts_metrics_renders() {
        let m = Metrics::new();
        let mut s = snapshot(false);
        s.http[RouteGroup::Responses as usize] = 2;
        s.requests = Some(Requests {
            running: 3,
            waiting: 2,
            waiting_prompt_tokens: 9000,
            filling_left: Some(512),
            started: 40,
            requeued: 1,
            yields: 2,
            ..Requests::default()
        });
        s.work = Some(Work {
            prefill_compute: 1000,
            prefill_cache: 400,
            decode: 300,
            prefill_busy_ns: 1_500_000_000,
        });
        s.capacity = Some(Capacity {
            mode: Mode::Paged,
            lanes_free: 1,
        });
        s.pool = Some(Pool {
            capacity: 4096,
            available: 1024,
            reclaimable: 512,
            promised: 256,
            run: None,
        });
        let status = Status {
            running: 3,
            waiting: 2,
            preemptions: Some(3),
            ..Status::default()
        };
        let engine = StatusEngine(status);
        let mut out = m.render(Some(&engine), 4096);
        render(&mut out, &s, id());
        let body = out.as_str();
        once(body);
        for line in [
            "tensorfold:engine_parked 0\n",
            "tensorfold:http_requests_active{route=\"responses\"} 2\n",
            "tensorfold:waiting_prompt_tokens 9000\n",
            "tensorfold:filling_prompt_tokens_left 512\n",
            "tensorfold:requests_started_total 40\n",
            "tensorfold:scheduler_tokens_total{mode=\"prefill_compute\"} 1000\n",
            "tensorfold:scheduler_tokens_total{mode=\"decode\"} 300\n",
            "tensorfold:prefill_busy_seconds_total 1.5\n",
            "tensorfold:kv_capacity_mode{mode=\"paged\"} 1\n",
            "tensorfold:lanes_free 1\n",
            "tensorfold:kv_pool_available_tokens{pool=\"main\"} 1024\n",
            "tensorfold:preemptions_total 3\n",
        ] {
            assert!(has(body, line), "missing {line} in {body}");
        }
        assert!(!has(body, "kv_pool_run_available"));
    }

    /// Upstream: `load_metrics_test.zig:87  test "an unknown fill leaves its gauge out; a stale resident engine shows the ledger's counts"`.
    #[test]
    fn an_unknown_fill_leaves_its_gauge_out_a_stale_resident_engine_shows_the_ledgers_counts() {
        let m = Metrics::new();
        let mut s = snapshot(false);
        s.requests = Some(Requests {
            running: 2,
            waiting: 1,
            filling_left: None,
            fill_unknown: true,
            ..Requests::default()
        });
        let mut out = m.render_parked(Parked {
            parked: false,
            running: 2,
            waiting: 1,
            generation: 7,
        });
        render(&mut out, &s, id());
        let body = out.as_str();
        once(body);
        assert!(has(body, "tensorfold:requests_running 2\n"));
        assert!(has(body, "tensorfold:num_requests_waiting 1\n"));
        assert!(has(body, "tensorfold:generation_tokens_running 7\n"));
        assert!(!has(body, "filling_prompt_tokens_left"));
    }

    /// Upstream: `load_metrics_test.zig:104  test "server_info escapes its label values"`.
    #[test]
    fn server_info_escapes_its_label_values() {
        let mut out = String::new();
        render(
            &mut out,
            &snapshot(false),
            Identity {
                model: "a\\b\"c\nd",
                backend: "",
                version: "",
            },
        );
        assert!(has(
            &out,
            "server_info{model=\"a\\\\b\\\"c\\nd\",backend=\"\",version=\"\",instance=\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"} 1\n"
        ));
    }

    fn load_body(s: &Snapshot) -> String {
        serde_json::to_string(&object(s, 1_793_200_001.5, "glm"))
            .unwrap()
            .replace(' ', "")
    }

    /// Upstream: `load_metrics_test.zig:113  test "the /v1/load object carries every group a host fills, and only server values while parked"`.
    #[test]
    fn the_v1_load_object_carries_every_group_a_host_fills_and_only_server_values_while_parked() {
        let mut s = snapshot(false);
        s.http[RouteGroup::ChatCompletions as usize] = 3;
        s.requests = Some(Requests {
            running: 3,
            waiting: 2,
            waiting_prompt_tokens: 9000,
            filling_left: Some(512),
            started: 40,
            requeued: 1,
            yields: 2,
            ..Requests::default()
        });
        s.work = Some(Work {
            prefill_compute: 1000,
            prefill_cache: 400,
            decode: 300,
            prefill_busy_ns: 1_500_000,
        });
        s.capacity = Some(Capacity {
            mode: Mode::Paged,
            lanes_free: 1,
        });
        s.pool = Some(Pool {
            capacity: 4096,
            available: 1024,
            reclaimable: 512,
            promised: 256,
            run: Some(false),
        });
        let live = load_body(&s);
        for key in [
            "\"instance\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"",
            "\"parked\":false",
            "\"chat_completions\":3",
            "\"running\":3",
            "\"waiting_prompt_tokens\":9000",
            "\"filling_prompt_tokens_left\":512",
            "\"mode\":\"paged\"",
            "\"available_tokens\":1024",
            "\"run_available\":false",
            "\"prefill_compute\":1000",
            "\"busy_us\":{\"prefill\":1500}",
        ] {
            assert!(has(&live, key), "missing {key} in {live}");
        }
        let parked = load_body(&snapshot(true));
        assert!(has(&parked, "\"parked\":true") && has(&parked, "\"http_active\""));
        for key in [
            "\"running\":",
            "\"tokens\":",
            "\"capacity\":",
            "\"busy_us\":",
            "\"fill_unknown\":",
        ] {
            assert!(!has(&parked, key), "{key} in {parked}");
        }
    }

    /// Upstream: `load_metrics_test.zig:145  test "open connections exports gauge name, type and admitted count"`.
    #[test]
    fn open_connections_exports_gauge_name_type_and_admitted_count() {
        let mut out = String::new();
        render_connections(&mut out, 3);
        let mut help = false;
        let mut gauge_type = false;
        let mut sample = false;
        for line in out.lines() {
            let help_prefix = "# HELP tensorfold:open_connections ";
            let sample_prefix = "tensorfold:open_connections ";
            if let Some(rest) = line.strip_prefix(help_prefix) {
                help = !rest.trim_matches([' ', '\t']).is_empty();
            }
            if line == "# TYPE tensorfold:open_connections gauge" {
                gauge_type = true;
            }
            if let Some(rest) = line.strip_prefix(sample_prefix) {
                assert_eq!(rest.parse::<f64>().unwrap(), 3.0);
                sample = true;
            }
        }
        assert!(help && gauge_type && sample);
    }
}

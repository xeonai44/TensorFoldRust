//! The dashboard's stats snapshot: live counts, memory, caches and prefill
//! reuse as one JSON document.
//!
//! Port of `zig/src/server/stats_snapshot.zig` (287 lines) with its 6 inline
//! walks. The engine contract's `Status` carries the counters; the optional
//! prompt-cache, disk and FSR snapshots are the core `engine_status` records.

use serde_json::{json, Map, Value};
use tensorfold_core::engine_status::{DiskCache, EntryView, FsrCache, PromptCache};
use tensorfold_core::load_ledger::Work;
use tensorfold_engine::Memory;

/// The status fields stats reads, with the optional cache snapshots.
///
/// Upstream: `api.Status` (stats_snapshot.zig's parameter).
#[derive(Clone, Debug, Default)]
pub struct Status {
    pub running: u32,
    pub waiting: u32,
    pub decode_tokens_per_second: f64,
    pub prefill_tokens_per_second: f64,
    pub generation_tokens: u64,
    pub fill_prompt_tokens: Option<u32>,
    pub fill_tokens_left: Option<u32>,
    pub fill_unknown: bool,
    pub fill_run: u64,
    pub prompt_cache: Option<PromptCache>,
    pub disk: Option<DiskCache>,
    pub fsr: Option<FsrCache>,
}

impl Status {
    /// This status carrying the engine's cache, disk and FSR snapshots.
    /// The engine contract's `Status` has no cache fields, so `/stats` gets
    /// them from the host's `engine_status` records here.
    #[must_use]
    pub fn with_caches(mut self, caches: &tensorfold_core::engine_status::Status) -> Status {
        self.prompt_cache = caches.prompt_cache.clone();
        self.disk = caches.disk.clone();
        self.fsr = caches.fsr;
        self
    }
}

impl From<&tensorfold_engine::Status> for Status {
    fn from(s: &tensorfold_engine::Status) -> Status {
        Status {
            running: s.running,
            waiting: s.waiting,
            decode_tokens_per_second: s.decode_tokens_per_second,
            prefill_tokens_per_second: s.prefill_tokens_per_second,
            generation_tokens: s.generation_tokens,
            fill_prompt_tokens: s.fill_prompt_tokens,
            fill_tokens_left: s.fill_tokens_left,
            fill_unknown: s.fill_unknown,
            fill_run: s.fill_run,
            prompt_cache: None,
            disk: None,
            fsr: None,
        }
    }
}

/// The /stats snapshot.
///
/// Upstream: `stats_snapshot.zig:8  pub fn statsSnapshot`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn stats_snapshot(
    status: &Status,
    memory: Option<Memory>,
    prompt: u64,
    generation: u64,
    drafted: u64,
    accepted: u64,
    rounds: u64,
    cached: u64,
    preemptions: u64,
    requeued: u64,
    work: Option<&Work>,
    model: &str,
    version: &str,
    backend: &str,
    device: &str,
    latency_ms: Option<f64>,
    ttft_ms: Option<f64>,
) -> Value {
    let mut o = Map::new();
    o.insert("running".into(), json!(status.running));
    o.insert("waiting".into(), json!(status.waiting));
    o.insert(
        "decode_tokens_per_second".into(),
        json!(status.decode_tokens_per_second),
    );
    o.insert(
        "prefill_tokens_per_second".into(),
        json!(status.prefill_tokens_per_second),
    );
    o.insert(
        "generation_tokens_running".into(),
        json!(status.generation_tokens),
    );
    if let Some(total) = status.fill_prompt_tokens {
        o.insert("fill_prompt_tokens".into(), json!(total));
        o.insert(
            "fill_tokens_left".into(),
            json!(status.fill_tokens_left.unwrap_or(0)),
        );
        o.insert("fill_run".into(), json!(status.fill_run));
    } else if status.fill_unknown {
        o.insert("fill_unknown".into(), json!(true));
        o.insert("fill_run".into(), json!(status.fill_run));
    }
    o.insert("prompt_tokens_total".into(), json!(prompt));
    o.insert("cached_tokens_total".into(), json!(cached));
    o.insert("preemptions_total".into(), json!(preemptions));
    o.insert("requests_requeued".into(), json!(requeued));
    if let Some(ms) = latency_ms {
        o.insert("latency_p50_ms".into(), json!(ms));
    }
    if let Some(ms) = ttft_ms {
        o.insert("ttft_p50_ms".into(), json!(ms));
    }
    o.insert("model".into(), json!(model));
    o.insert("version".into(), json!(version));
    o.insert("backend".into(), json!(backend));
    o.insert("device".into(), json!(device));
    if let Some(w) = work {
        let mut reuse = Map::new();
        reuse.insert("prefill_cache".into(), json!(w.prefill_cache));
        reuse.insert("prefill_compute".into(), json!(w.prefill_compute));
        let total = w.prefill_cache + w.prefill_compute;
        if total != 0 {
            reuse.insert(
                "ratio".into(),
                json!(w.prefill_cache as f64 / total as f64),
            );
        }
        o.insert("prefill_reuse".into(), Value::Object(reuse));
    }
    if let Some(c) = &status.prompt_cache {
        o.insert("prompt_cache".into(), prompt_cache_value(c));
    }
    if let Some(d) = &status.disk {
        o.insert("disk".into(), disk_cache_value(d));
    }
    if let Some(f) = &status.fsr {
        o.insert("fsr".into(), fsr_cache_value(f));
    }
    o.insert("generation_tokens_total".into(), json!(generation));
    o.insert("mtp_drafted_total".into(), json!(drafted));
    o.insert("mtp_accepted_total".into(), json!(accepted));
    o.insert("decode_rounds_total".into(), json!(rounds));
    let mut mem = Map::new();
    if let Some(m) = memory {
        mem.insert("active".into(), json!(m.active));
        mem.insert("cache".into(), json!(m.cache));
        mem.insert("peak".into(), json!(m.peak));
        if m.pinned != 0 {
            mem.insert("pinned".into(), json!(m.pinned));
        }
        if let Some(limit) = m.limit {
            mem.insert("limit".into(), json!(limit));
        }
    }
    o.insert("memory".into(), Value::Object(mem));
    Value::Object(o)
}

/// Upstream: `stats_snapshot.zig:67  fn promptCacheValue`.
fn prompt_cache_value(c: &PromptCache) -> Value {
    let mut o = Map::new();
    o.insert("states".into(), json!(c.states));
    o.insert("bytes".into(), json!(c.bytes));
    o.insert("budget_bytes".into(), json!(c.budget_bytes));
    o.insert("spare_bytes".into(), json!(c.spare_bytes));
    o.insert("hold".into(), json!(c.hold));
    o.insert("hits".into(), json!(c.hits));
    o.insert("misses".into(), json!(c.misses));
    o.insert("kept".into(), json!(c.kept));
    o.insert("evicted".into(), json!(c.evicted));
    o.insert("refused".into(), json!(c.refused));
    o.insert("failed".into(), json!(c.failed));
    o.insert("last_access_ms".into(), json!(c.last_access_ms));
    let count = (c.entry_count as usize).min(64);
    let entries: Vec<Value> = (0..count)
        .map(|i| entry_value(&c.entries[i]))
        .collect();
    o.insert("entries".into(), Value::Array(entries));
    Value::Object(o)
}

fn entry_value(e: &EntryView) -> Value {
    let hex: String = e.id.iter().map(|b| format!("{b:02x}")).collect();
    let mut entry = Map::new();
    entry.insert("id".into(), json!(hex));
    entry.insert("at".into(), json!(e.at));
    entry.insert("bytes".into(), json!(e.bytes));
    entry.insert("shared".into(), json!(e.shared));
    entry.insert("branched".into(), json!(e.branched));
    entry.insert("borrowers".into(), json!(e.borrowers));
    entry.insert("last_access_ms".into(), json!(e.last_access_ms));
    entry.insert("created_at_ms".into(), json!(e.created_at_ms));
    entry.insert("hits".into(), json!(e.hits));
    Value::Object(entry)
}

/// Upstream: `stats_snapshot.zig:94  fn diskCacheValue`.
fn disk_cache_value(d: &DiskCache) -> Value {
    let mut o = Map::new();
    o.insert("states".into(), json!(d.states));
    o.insert("held_bytes".into(), json!(d.held_bytes));
    o.insert("cap_bytes".into(), json!(d.cap_bytes));
    o.insert("daily_cap_bytes".into(), json!(d.daily_cap_bytes));
    o.insert("queue_len".into(), json!(d.queue_len));
    o.insert("read_rate_bps".into(), json!(d.read_rate_bps));
    o.insert("read_ms_last".into(), json!(d.read_ms_last));
    o.insert("read_ms_ema".into(), json!(d.read_ms_ema));
    o.insert("write_ms_last".into(), json!(d.write_ms_last));
    o.insert("write_ms_ema".into(), json!(d.write_ms_ema));
    o.insert("read_ms_p50".into(), json!(d.read_ms_p50));
    o.insert("read_ms_p95".into(), json!(d.read_ms_p95));
    o.insert("write_ms_p50".into(), json!(d.write_ms_p50));
    o.insert("write_ms_p95".into(), json!(d.write_ms_p95));
    o.insert("last_read_ms".into(), json!(d.last_read_ms));
    o.insert("last_write_ms".into(), json!(d.last_write_ms));
    o.insert("written_bytes".into(), json!(d.written_bytes));
    o.insert("read_bytes".into(), json!(d.read_bytes));
    o.insert("reads".into(), json!(d.reads));
    o.insert("writes".into(), json!(d.writes));
    o.insert("skipped".into(), json!(d.skipped));
    o.insert("failed".into(), json!(d.failed));
    o.insert("evicted".into(), json!(d.evicted));
    o.insert("verified".into(), json!(d.verified));
    o.insert("differed".into(), json!(d.differed));
    o.insert("waited".into(), json!(d.waited));
    o.insert("failure_count".into(), json!(d.failure_count));
    if !d.last_error.is_empty() {
        o.insert("last_error".into(), json!(d.last_error));
    }
    o.insert("admission_retry_at".into(), json!(d.admission_retry_at));
    o.insert("imprint_states".into(), json!(d.imprint_states));
    o.insert("imprint_bytes".into(), json!(d.imprint_bytes));
    o.insert("prefetch_made".into(), json!(d.prefetch_made));
    o.insert("prefetch_used".into(), json!(d.prefetch_used));
    o.insert("prefetch_freed".into(), json!(d.prefetch_freed));
    o.insert("prefetch_failed".into(), json!(d.prefetch_failed));
    o.insert("prefetch_cancelled".into(), json!(d.prefetch_cancelled));
    o.insert("prefetch_timeouts".into(), json!(d.prefetch_timeouts));
    o.insert("prefetch_held_reads".into(), json!(d.prefetch_held_reads));
    o.insert("prefetch_held_bytes".into(), json!(d.prefetch_held_bytes));
    Value::Object(o)
}

/// Upstream: `stats_snapshot.zig:144  fn fsrCacheValue`.
fn fsr_cache_value(f: &FsrCache) -> Value {
    let mut o = Map::new();
    o.insert("io_bytes".into(), json!(f.io_bytes));
    o.insert("io_calls".into(), json!(f.io_calls));
    o.insert("io_size_checks".into(), json!(f.io_size_checks));
    o.insert("io_logical_bytes".into(), json!(f.io_logical_bytes));
    o.insert("demand_misses".into(), json!(f.demand_misses));
    o.insert("forecast_misses".into(), json!(f.forecast_misses));
    o.insert("demand_keys".into(), json!(f.demand_keys));
    o.insert("unique_demand_keys".into(), json!(f.unique_demand_keys));
    o.insert("worker_joins".into(), json!(f.worker_joins));
    o.insert("cancelled_forecasts".into(), json!(f.cancelled_forecasts));
    o.insert("occupancy".into(), json!(f.occupancy));
    o.insert("capacity".into(), json!(f.capacity));
    o.insert("cache_hits".into(), json!(f.cache_hits));
    o.insert("evictions".into(), json!(f.evictions));
    Value::Object(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `stats_snapshot.zig:158  test "stats snapshot exposes counters and omits unknown memory"`.
    #[test]
    fn stats_snapshot_exposes_counters_and_omits_unknown_memory() {
        let status = Status {
            running: 1,
            generation_tokens: 2,
            ..Status::default()
        };
        let value = stats_snapshot(
            &status,
            None,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            None,
            "m",
            "v",
            "b",
            "d",
            None,
            None,
        );
        let object = value.as_object().unwrap();
        for key in [
            "running",
            "waiting",
            "generation_tokens_running",
            "prompt_tokens_total",
            "generation_tokens_total",
            "mtp_drafted_total",
            "mtp_accepted_total",
            "decode_rounds_total",
            "memory",
        ] {
            assert!(object.contains_key(key), "{key}");
        }
        assert_eq!(object["memory"].as_object().unwrap().len(), 0);
        assert!(object.get("fill_prompt_tokens").is_none());
    }

    /// Upstream: `stats_snapshot.zig:170  test "stats snapshot carries the filling prompt's tokens while a prefill runs"`.
    #[test]
    fn stats_snapshot_carries_the_filling_prompts_tokens_while_a_prefill_runs() {
        let status = Status {
            fill_prompt_tokens: Some(900),
            fill_tokens_left: Some(300),
            ..Status::default()
        };
        let value = stats_snapshot(
            &status, None, 0, 0, 0, 0, 0, 0, 0, 0, None, "m", "v", "b", "d", None, None,
        );
        let object = value.as_object().unwrap();
        assert_eq!(object["fill_prompt_tokens"], 900);
        assert_eq!(object["fill_tokens_left"], 300);
    }

    /// Upstream: `stats_snapshot.zig:179  test "stats snapshot marks an unknown-progress fill without counters"`.
    #[test]
    fn stats_snapshot_marks_an_unknown_progress_fill_without_counters() {
        let status = Status {
            fill_unknown: true,
            fill_run: 7,
            ..Status::default()
        };
        let value = stats_snapshot(
            &status, None, 0, 0, 0, 0, 0, 0, 0, 0, None, "m", "v", "b", "d", None, None,
        );
        let object = value.as_object().unwrap();
        assert_eq!(object["fill_unknown"], true);
        assert_eq!(object["fill_run"], 7);
        assert!(object.get("fill_prompt_tokens").is_none());
    }

    /// Upstream: `stats_snapshot.zig:189  test "stats snapshot's memory carries a configured limit and omits none"`.
    #[test]
    fn stats_snapshots_memory_carries_a_configured_limit_and_omits_none() {
        let status = Status::default();
        let with = stats_snapshot(
            &status,
            Some(Memory {
                active: 5,
                cache: 1,
                peak: 9,
                pinned: 2,
                limit: Some(100),
            }),
            0, 0, 0, 0, 0, 0, 0, 0, None, "m", "v", "b", "d", None, None,
        );
        let memory = with["memory"].as_object().unwrap();
        assert_eq!(memory["active"], 5);
        assert_eq!(memory["peak"], 9);
        assert_eq!(memory["limit"], 100);
        let without = stats_snapshot(
            &status,
            Some(Memory {
                active: 5,
                cache: 0,
                peak: 9,
                pinned: 0,
                limit: None,
            }),
            0, 0, 0, 0, 0, 0, 0, 0, None, "m", "v", "b", "d", None, None,
        );
        assert!(without["memory"].get("limit").is_none());
    }

    /// Upstream: `stats_snapshot.zig:213  test "stats snapshot carries cache, reuse, identity, preemptions and medians, and hides absent caches"`.
    #[test]
    fn stats_snapshot_carries_cache_reuse_identity_preemptions_and_medians_and_hides_absent_caches() {
        let mut status = Status {
            running: 1,
            prompt_cache: Some(PromptCache {
                states: 3,
                bytes: 4,
                budget_bytes: 10,
                spare_bytes: 2,
                hits: 5,
                misses: 1,
                kept: 6,
                entry_count: 1,
                ..PromptCache::default()
            }),
            disk: Some(DiskCache {
                states: 2,
                held_bytes: 8,
                read_ms_ema: 3.5,
                read_ms_p50: 5.0,
                read_ms_p95: 100.0,
                last_read_ms: 999,
                failure_count: 1,
                last_error: "WrongRows".into(),
                prefetch_made: 4,
                ..DiskCache::default()
            }),
            fsr: Some(FsrCache {
                io_bytes: 99,
                occupancy: 7,
                capacity: 32,
                cache_hits: 11,
                evictions: 3,
                ..FsrCache::default()
            }),
            ..Status::default()
        };
        status.prompt_cache.as_mut().unwrap().entries[0] = EntryView {
            id: [0xab; 16],
            at: 256,
            bytes: 4,
            last_access_ms: 123456,
            created_at_ms: 111,
            hits: 7,
            ..EntryView::default()
        };
        let work = Work {
            prefill_cache: 30,
            prefill_compute: 70,
            decode: 0,
            prefill_busy_ns: 0,
        };
        let value = stats_snapshot(
            &status,
            Some(Memory {
                active: 1,
                cache: 0,
                peak: 0,
                pinned: 0,
                limit: None,
            }),
            0, 0, 0, 0, 0, 777, 42, 5, Some(&work), "model-a", "v1", "cuda", "gpu",
            Some(250.0), Some(8.0),
        );
        let o = value.as_object().unwrap();
        assert_eq!(o["cached_tokens_total"], 777);
        assert_eq!(o["preemptions_total"], 42);
        assert_eq!(o["requests_requeued"], 5);
        assert_eq!(o["model"], "model-a");
        assert_eq!(o["version"], "v1");
        assert_eq!(o["backend"], "cuda");
        assert_eq!(o["device"], "gpu");
        assert_eq!(o["latency_p50_ms"], 250.0);
        assert_eq!(o["ttft_p50_ms"], 8.0);
        let reuse = o["prefill_reuse"].as_object().unwrap();
        assert_eq!(reuse["prefill_cache"], 30);
        assert_eq!(reuse["prefill_compute"], 70);
        assert_eq!(reuse["ratio"], 0.3);
        let cache = o["prompt_cache"].as_object().unwrap();
        assert_eq!(cache["hits"], 5);
        assert_eq!(cache["budget_bytes"], 10);
        let entries = cache["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["last_access_ms"], 123456);
        assert_eq!(entries[0]["created_at_ms"], 111);
        assert_eq!(entries[0]["hits"], 7);
        assert_eq!(entries[0]["id"], "abababababababababababababababab");
        let disk = o["disk"].as_object().unwrap();
        assert_eq!(disk["states"], 2);
        assert_eq!(disk["read_ms_ema"], 3.5);
        assert_eq!(disk["read_ms_p50"], 5.0);
        assert_eq!(disk["read_ms_p95"], 100.0);
        assert_eq!(disk["last_read_ms"], 999);
        assert_eq!(disk["last_error"], "WrongRows");
        let fsr = o["fsr"].as_object().unwrap();
        assert_eq!(fsr["io_bytes"], 99);
        assert_eq!(fsr["occupancy"], 7);
    }

    /// Upstream: `stats_snapshot.zig:278  test "stats snapshot hides absent caches and the reuse ratio when nothing is counted"`.
    #[test]
    fn stats_snapshot_hides_absent_caches_and_the_reuse_ratio_when_nothing_is_counted() {
        let value = stats_snapshot(
            &Status::default(),
            None,
            0, 0, 0, 0, 0, 0, 0, 0, None, "m", "v", "b", "d", None, None,
        );
        let o = value.as_object().unwrap();
        assert!(o.get("prompt_cache").is_none());
        assert!(o.get("disk").is_none());
        assert!(o.get("fsr").is_none());
        assert!(o.get("prefill_reuse").is_none());
        assert!(o.get("latency_p50_ms").is_none());
        assert!(o.get("ttft_p50_ms").is_none());
    }

    /// Port-added: the engine_status cache records ride onto the snapshot
    /// status and expose every prompt-cache, disk and FSR field, with the
    /// prompt entries capped at 64 and an empty disk error omitted.
    #[test]
    fn stats_snapshot_reads_the_engine_status_cache_disk_and_fsr_records() {
        let mut caches = tensorfold_core::engine_status::Status::default();
        let mut prompt = PromptCache {
            states: 3,
            bytes: 4,
            budget_bytes: 10,
            spare_bytes: 2,
            hold: true,
            hits: 5,
            misses: 1,
            kept: 6,
            evicted: 2,
            refused: 3,
            failed: 4,
            last_access_ms: 321,
            entry_count: 100,
            ..PromptCache::default()
        };
        for (i, e) in prompt.entries.iter_mut().enumerate() {
            *e = EntryView {
                id: [i as u8; 16],
                at: i as u32,
                bytes: i as u64,
                shared: i % 2 == 0,
                branched: i % 3 == 0,
                borrowers: i as u32,
                last_access_ms: 1000 + i as i64,
                created_at_ms: 500 + i as i64,
                hits: i as u64 * 2,
            };
        }
        caches.prompt_cache = Some(prompt);
        caches.disk = Some(DiskCache {
            states: 2,
            held_bytes: 8,
            cap_bytes: 64,
            daily_cap_bytes: 32,
            queue_len: 1,
            read_rate_bps: 9.5,
            read_ms_last: 1.0,
            read_ms_ema: 2.0,
            write_ms_last: 3.0,
            write_ms_ema: 4.0,
            read_ms_p50: 5.0,
            read_ms_p95: 6.0,
            write_ms_p50: 7.0,
            write_ms_p95: 8.0,
            last_read_ms: 999,
            last_write_ms: 1000,
            written_bytes: 10,
            read_bytes: 11,
            reads: 12,
            writes: 13,
            skipped: 14,
            failed: 15,
            evicted: 16,
            verified: 17,
            differed: 18,
            waited: 19,
            failure_count: 1,
            last_error: "WrongRows".into(),
            admission_retry_at: 20,
            imprint_states: 21,
            imprint_bytes: 22,
            prefetch_made: 23,
            prefetch_used: 24,
            prefetch_freed: 25,
            prefetch_failed: 26,
            prefetch_cancelled: 27,
            prefetch_timeouts: 28,
            prefetch_held_reads: 29,
            prefetch_held_bytes: 30,
        });
        caches.fsr = Some(FsrCache {
            io_bytes: 1,
            io_calls: 2,
            io_size_checks: 3,
            io_logical_bytes: 4,
            demand_misses: 5,
            forecast_misses: 6,
            demand_keys: 7,
            unique_demand_keys: 8,
            worker_joins: 9,
            cancelled_forecasts: 10,
            occupancy: 11,
            capacity: 12,
            cache_hits: 13,
            evictions: 14,
        });
        let status = Status::from(&tensorfold_engine::Status::default()).with_caches(&caches);
        let value = stats_snapshot(
            &status, None, 0, 0, 0, 0, 0, 0, 0, 0, None, "m", "v", "b", "d", None, None,
        );
        let o = value.as_object().unwrap();
        let cache = o["prompt_cache"].as_object().unwrap();
        assert_eq!(cache["states"], 3);
        assert_eq!(cache["bytes"], 4);
        assert_eq!(cache["hold"], true);
        assert_eq!(cache["refused"], 3);
        assert_eq!(cache["failed"], 4);
        assert_eq!(cache["last_access_ms"], 321);
        let entries = cache["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 64);
        assert_eq!(entries[0]["at"], 0);
        assert_eq!(entries[63]["at"], 63);
        assert_eq!(entries[63]["hits"], 126);
        assert_eq!(entries[1]["shared"], false);
        assert_eq!(entries[3]["branched"], true);
        assert_eq!(entries[2]["borrowers"], 2);
        let disk = o["disk"].as_object().unwrap();
        assert_eq!(disk.len(), 39);
        assert_eq!(disk["queue_len"], 1);
        assert_eq!(disk["read_rate_bps"], 9.5);
        assert_eq!(disk["write_ms_p95"], 8.0);
        assert_eq!(disk["last_write_ms"], 1000);
        assert_eq!(disk["verified"], 17);
        assert_eq!(disk["waited"], 19);
        assert_eq!(disk["last_error"], "WrongRows");
        assert_eq!(disk["admission_retry_at"], 20);
        assert_eq!(disk["imprint_states"], 21);
        assert_eq!(disk["prefetch_held_bytes"], 30);
        let fsr = o["fsr"].as_object().unwrap();
        assert_eq!(fsr.len(), 14);
        assert_eq!(fsr["io_calls"], 2);
        assert_eq!(fsr["demand_misses"], 5);
        assert_eq!(fsr["cancelled_forecasts"], 10);
        assert_eq!(fsr["cache_hits"], 13);
        assert_eq!(fsr["evictions"], 14);
        // an empty last_error is omitted
        let mut quiet = caches.clone();
        quiet.disk.as_mut().unwrap().last_error.clear();
        let status = Status::from(&tensorfold_engine::Status::default()).with_caches(&quiet);
        let value = stats_snapshot(
            &status, None, 0, 0, 0, 0, 0, 0, 0, 0, None, "m", "v", "b", "d", None, None,
        );
        assert!(value["disk"].get("last_error").is_none());
    }
}

//! The board's receipt rules (tensorfold.dev/benchmarks/protocol.js), plus a save
//! mode that keeps local and rocm runs.
//!
//! Port of `zig/src/server/benchmark_check.zig` (405 lines).

use crate::benchmark_form_factor::FormFactor;
use crate::benchmark_suite::{self, ErrorCode, ID};
use serde_json::Value;

/// ``save``: what a local file may hold; ``publish``: exactly what the board accepts.
///
/// Upstream: `benchmark_check.zig:8  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Save,
    Publish,
}

/// Upstream: `benchmark_check.zig:10  pub const local_label`.
pub const LOCAL_LABEL: &str =
    "Local or private model labels cannot be published; benchmark a public checkpoint ID";
/// Upstream: `benchmark_check.zig:11  pub const over_budget`.
pub const OVER_BUDGET: &str =
    "A sample's output count exceeds the requested budget; this receipt cannot be published";
/// Upstream: `benchmark_check.zig:12  pub const thinking_local`.
pub const THINKING_LOCAL: &str =
    "Server-default thinking samples stay local; the community protocol requires thinking off";
/// Upstream: `benchmark_check.zig:13  pub const rocm_local`.
pub const ROCM_LOCAL: &str =
    "The board accepts mlx and cuda receipts; ROCm receipts stay local until it accepts rocm";

type Bad = &'static str;

const TOP_KEYS: [&str; 9] = [
    "schema_version",
    "suite",
    "run_id",
    "created_at",
    "runtime",
    "model",
    "hardware",
    "settings",
    "samples",
];
const RUNTIME_KEYS: [&str; 5] = [
    "tensorfold_version",
    "backend",
    "python_version",
    "platform",
    "dependencies",
];
const MODEL_KEYS: [&str; 8] = [
    "repo_id",
    "revision",
    "family",
    "config_sha256",
    "tokenizer_sha256",
    "quantization",
    "drafter_repo_id",
    "local",
];
const HARDWARE_KEYS: [&str; 6] = [
    "cpu_model",
    "system_memory_bytes",
    "memory_type",
    "gpus",
    "gpu_count",
    "source",
];
const SETTINGS_KEYS: [&str; 7] = [
    "tokens",
    "repetitions",
    "temperatures",
    "serial",
    "context_tokens",
    "managed",
    "rank_count",
];
const SETTINGS_KEYS_V2: [&str; 8] = [
    "tokens",
    "repetitions",
    "temperatures",
    "serial",
    "context_tokens",
    "managed",
    "rank_count",
    "kv_cache",
];
const SAMPLE_KEYS: [&str; 17] = [
    "fixture_id",
    "temperature",
    "repeat",
    "seed",
    "status",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "delivery_seconds",
    "delivery_tps",
    "ttft_seconds",
    "end_to_end_seconds",
    "server_decode_tps",
    "server_decode_seconds",
    "prefill_seconds",
    "token_sha",
    "error_code",
];

#[derive(Clone, Copy)]
struct Num {
    nullable: bool,
    integer: bool,
    min: f64,
    max: f64,
}

impl Default for Num {
    fn default() -> Num {
        Num {
            nullable: false,
            integer: false,
            min: 0.0,
            max: 1e15,
        }
    }
}

const fn num(nullable: bool, integer: bool, min: f64, max: f64) -> Num {
    Num {
        nullable,
        integer,
        min,
        max,
    }
}

/// True when ``v`` passes; otherwise ``why`` names the field and the rule.
///
/// Upstream: `benchmark_check.zig:18  pub fn receipt`.
pub fn receipt(v: &Value, mode: Mode, now_ms: i64, why: &mut String) -> bool {
    let mut c = Check {
        mode,
        now_ms,
        v2: false,
        grouped: false,
    };
    match c.all(v) {
        Ok(()) => true,
        Err(message) => {
            *why = message.to_string();
            false
        }
    }
}

/// A manifest and its receipt use one topology validator; the caller supplies the loaded rank count.
///
/// Upstream: `benchmark_check.zig:25  pub fn group`.
pub fn group(v: &Value, ranks: Option<u8>, why: &mut String) -> bool {
    let c = Check {
        mode: Mode::Save,
        now_ms: 0,
        v2: false,
        grouped: false,
    };
    let expected = match ranks {
        Some(n) => Value::from(f64::from(n)),
        None => Value::Null,
    };
    match c.group(v, &expected) {
        Ok(()) => true,
        Err(message) => {
            *why = message.to_string();
            false
        }
    }
}

struct Check {
    mode: Mode,
    now_ms: i64,
    v2: bool,
    grouped: bool,
}

impl Check {
    fn need(ok: bool, message: Bad) -> Result<(), Bad> {
        if ok { Ok(()) } else { Err(message) }
    }

    fn all(&mut self, v: &Value) -> Result<(), Bad> {
        let id = json_get(v, "suite").and_then(|s| json_get(s, "id"));
        self.grouped = json_get(v, "group").is_some_and(|_| id.is_some_and(|i| eql_str(i, ID)));
        let keys: Vec<&str> = if self.grouped {
            TOP_KEYS.iter().copied().chain(["group"]).collect()
        } else {
            TOP_KEYS.to_vec()
        };
        Self::need(
            exact(v, &keys),
            "receipt must hold exactly the community receipt fields",
        )?;
        Self::need(
            is_number(need_field(v, "schema_version")?, 1.0),
            "schema_version must be 1",
        )?;
        let s = need_field(v, "suite")?;
        Self::need(
            exact(s, &["id", "sha256"]) && benchmark_suite::protocol(s).is_some(),
            "suite must name a recognized community protocol with its exact manifest digest",
        )?;
        self.v2 = eql_str(need_field(s, "id")?, ID);
        Self::need(
            !self.grouped || self.v2,
            "only community-v2 receipts may hold a loaded group",
        )?;
        Self::need(
            text(need_field(v, "run_id")?, uuid, false),
            "run_id must be a lowercase UUID v4",
        )?;
        Self::need(
            created_at(need_field(v, "created_at")?, self.now_ms),
            "created_at must be a real UTC time like 2026-01-01T00:00:00Z, at most 15 minutes ahead",
        )?;
        self.runtime(need_field(v, "runtime")?)?;
        self.model(need_field(v, "model")?)?;
        self.hardware(need_field(v, "hardware")?)?;
        let st = need_field(v, "settings")?;
        self.settings(st)?;
        if self.grouped {
            self.group(need_field(v, "group")?, need_field(st, "rank_count")?)?;
        }
        let samples = need_field(v, "samples")?;
        let Some(items) = samples.as_array() else {
            return Err("samples must hold 1 to 200 attempts");
        };
        Self::need(
            !items.is_empty() && items.len() <= 200,
            "samples must hold 1 to 200 attempts",
        )?;
        for (i, x) in items.iter().enumerate() {
            self.sample(x, st, &items[..i])?;
        }
        Ok(())
    }

    fn runtime(&self, r: &Value) -> Result<(), Bad> {
        Self::need(
            exact(r, &RUNTIME_KEYS),
            "runtime must hold exactly its fields",
        )?;
        let b = need_field(r, "backend")?;
        let p = need_field(r, "platform")?;
        let board = (eql_str(b, "mlx") && eql_str(p, "macos"))
            || (eql_str(b, "cuda") && eql_str(p, "linux"));
        let rocm = eql_str(b, "rocm") && eql_str(p, "linux");
        if self.mode == Mode::Publish && rocm {
            return Err(ROCM_LOCAL);
        }
        if self.mode == Mode::Publish {
            Self::need(
                board,
                "runtime.backend and platform must be mlx on macos or cuda on linux",
            )?;
        }
        Self::need(
            board || rocm,
            "runtime.backend and platform must be mlx on macos, or cuda or rocm on linux",
        )?;
        Self::need(
            text(need_field(r, "tensorfold_version")?, version, false),
            "runtime.tensorfold_version must be a version string",
        )?;
        Self::need(
            text(need_field(r, "python_version")?, version, false),
            "runtime.python_version must be a version string",
        )?;
        let deps = need_field(r, "dependencies")?;
        let Some(deps_o) = deps.as_object() else {
            return Err("runtime.dependencies must be an object");
        };
        for (k, d) in deps_o {
            let known = ["mlx", "mlx_lm", "torch", "triton", "cuda", "driver"]
                .iter()
                .any(|n| *n == k);
            Self::need(
                known,
                "runtime.dependencies may name only mlx, mlx_lm, torch, triton, cuda and driver",
            )?;
            Self::need(
                text(d, version, true),
                "runtime.dependencies values must be version strings or null",
            )?;
        }
        Ok(())
    }

    fn model(&self, m: &Value) -> Result<(), Bad> {
        Self::need(exact(m, &MODEL_KEYS), "model must hold exactly its fields")?;
        let repo = need_field(m, "repo_id")?;
        let local = need_field(m, "local")?;
        if self.mode == Mode::Publish
            && (repo.is_null() || local.as_bool().is_none() || local.as_bool() == Some(true))
        {
            return Err(LOCAL_LABEL);
        }
        Self::need(
            text(repo, repo_id, self.mode == Mode::Save),
            "model.repo_id must be a public owner/name checkpoint ID",
        )?;
        Self::need(
            text(need_field(m, "drafter_repo_id")?, repo_id, true),
            "model.drafter_repo_id must be a public owner/name checkpoint ID or null",
        )?;
        Self::need(
            local.is_boolean(),
            "model.local must be true or false",
        )?;
        Self::need(
            hex(need_field(m, "revision")?, &[40, 64]),
            "model.revision must be 40 or 64 lowercase hex or null",
        )?;
        Self::need(
            hex(need_field(m, "config_sha256")?, &[64])
                && hex(need_field(m, "tokenizer_sha256")?, &[64]),
            "model checkpoint hashes must be 64 lowercase hex or null",
        )?;
        Self::need(
            text(need_field(m, "family")?, name, true),
            "model.family must be a plain name or null",
        )?;
        Self::need(
            text(need_field(m, "quantization")?, name, true),
            "model.quantization must be a plain name or null",
        )?;
        Ok(())
    }

    fn hardware(&self, h: &Value) -> Result<(), Bad> {
        let has_form = json_get(h, "form_factor").is_some();
        let keys: Vec<&str> = if has_form {
            HARDWARE_KEYS.iter().copied().chain(["form_factor"]).collect()
        } else {
            HARDWARE_KEYS.to_vec()
        };
        Self::need(exact(h, &keys), "hardware must hold exactly its fields")?;
        if let Some(f) = h.get("form_factor") {
            Self::need(
                f.is_null()
                    || f.as_str()
                        .is_some_and(|s| FormFactor::from_label(s).is_some()),
                "hardware.form_factor must be a known Mac family or null",
            )?;
        }
        Self::need(
            text(need_field(h, "cpu_model")?, name, true),
            "hardware.cpu_model must be a plain name or null",
        )?;
        Self::need(
            num_ok(
                need_field(h, "system_memory_bytes")?,
                num(true, true, 0.0, 1e15),
            ),
            "hardware.system_memory_bytes must be a byte count or null",
        )?;
        let count = need_field(h, "gpu_count")?;
        Self::need(
            num_ok(count, num(true, true, 0.0, 256.0)),
            "hardware.gpu_count must be 0 to 256 or null",
        )?;
        Self::need(
            one_of(need_field(h, "memory_type")?, &["unified", "dedicated", "unknown"])
                && one_of(
                    need_field(h, "source")?,
                    &["detected", "partial", "unavailable"],
                ),
            "hardware.memory_type and source must be known values",
        )?;
        let gpus = need_field(h, "gpus")?;
        let Some(gpu_items) = gpus.as_array() else {
            return Err("hardware.gpus must be a list of at most 256");
        };
        Self::need(
            gpu_items.len() <= 256,
            "hardware.gpus must be a list of at most 256",
        )?;
        for g in gpu_items {
            Self::need(
                exact(g, &["name", "memory_bytes", "cores"]),
                "hardware.gpus entries must hold exactly name, memory_bytes and cores",
            )?;
            Self::need(
                text(need_field(g, "name")?, name, false),
                "hardware.gpus name must be a plain name",
            )?;
            Self::need(
                num_ok(
                    need_field(g, "memory_bytes")?,
                    num(true, true, 0.0, 1e15),
                ),
                "hardware.gpus memory_bytes must be a byte count or null",
            )?;
            Self::need(
                num_ok(
                    need_field(g, "cores")?,
                    num(true, true, 0.0, 100000.0),
                ),
                "hardware.gpus cores must be 0 to 100000 or null",
            )?;
        }
        let count_val = to_f64(count);
        Self::need(
            count.is_null() || count_val == Some(gpu_items.len() as f64),
            "hardware.gpu_count must equal the number of GPUs",
        )?;
        Ok(())
    }

    fn group(&self, g: &Value, expected: &Value) -> Result<(), Bad> {
        Self::need(
            exact(
                g,
                &["schema_version", "source", "rank_count", "category", "nodes"],
            ),
            "group must hold exactly the loaded group fields",
        )?;
        Self::need(
            is_number(need_field(g, "schema_version")?, 1.0)
                && eql_str(need_field(g, "source")?, "loaded-group"),
            "group must be schema 1 from the loaded group",
        )?;
        let n = need_field(g, "rank_count")?;
        Self::need(
            num_ok(n, num(false, true, 1.0, 8.0))
                && to_f64(n) == to_f64(expected),
            "group.rank_count must equal settings.rank_count, from 1 to 8",
        )?;
        let nodes = need_field(g, "nodes")?;
        let count = to_f64(n).unwrap_or(0.0) as usize;
        let Some(node_items) = nodes.as_array() else {
            return Err("group.nodes must cover the loaded ranks");
        };
        Self::need(
            !node_items.is_empty() && node_items.len() <= count,
            "group.nodes must cover the loaded ranks",
        )?;
        Self::need(
            eql_str(
                need_field(g, "category")?,
                if node_items.len() == 1 {
                    "single-node"
                } else {
                    "multi-node"
                },
            ),
            "group.category must agree with its node count",
        )?;
        let mut seen = [false; 8];
        let mut first_before: Option<usize> = None;
        for (i, node) in node_items.iter().enumerate() {
            Self::need(
                exact(node, &["id", "ranks", "hardware"]),
                "group nodes must hold exactly id, ranks and hardware",
            )?;
            Self::need(
                is_number(need_field(node, "id")?, i as f64),
                "group node ids must be ordered ordinals",
            )?;
            let ranks = need_field(node, "ranks")?;
            let Some(rank_items) = ranks.as_array() else {
                return Err("group node ranks must be nonempty lists");
            };
            Self::need(
                !rank_items.is_empty() && rank_items.len() <= count,
                "group node ranks must be nonempty lists",
            )?;
            let mut before: Option<usize> = None;
            for (j, rank) in rank_items.iter().enumerate() {
                Self::need(
                    num_ok(rank, num(false, true, 0.0, (count - 1) as f64)),
                    "group ranks must be loaded rank ordinals",
                )?;
                let r = to_f64(rank).unwrap_or(0.0) as usize;
                Self::need(
                    !seen[r] && before.is_none_or(|b| r > b),
                    "group ranks must be distinct and ordered",
                )?;
                if j == 0 {
                    Self::need(
                        first_before.is_none_or(|b| r > b),
                        "group nodes must follow their first rank",
                    )?;
                    first_before = Some(r);
                }
                before = Some(r);
                seen[r] = true;
            }
            let hw = need_field(node, "hardware")?;
            self.hardware(hw)?;
            Self::need(
                !eql_str(need_field(hw, "source")?, "unavailable")
                    && hw
                        .get("gpus")
                        .and_then(Value::as_array)
                        .is_some_and(|g| !g.is_empty()),
                "group nodes need public device hardware",
            )?;
        }
        for hit in &seen[..count] {
            Self::need(*hit, "group nodes must cover every rank exactly once")?;
        }
        Ok(())
    }

    fn settings(&self, s: &Value) -> Result<(), Bad> {
        if let Some(mode) = s.get("thinking_mode") {
            if self.mode == Mode::Publish {
                return Err(THINKING_LOCAL);
            }
            Self::need(
                eql_str(mode, "server_default"),
                "settings.thinking_mode must be server_default",
            )?;
            let mut keys: Vec<&str> = if self.v2 {
                SETTINGS_KEYS_V2.to_vec()
            } else {
                SETTINGS_KEYS.to_vec()
            };
            keys.push("thinking_mode");
            Self::need(
                exact(s, &keys),
                "settings must hold exactly its fields",
            )?;
        } else {
            let keys: &[&str] = if self.v2 {
                &SETTINGS_KEYS_V2
            } else {
                &SETTINGS_KEYS
            };
            Self::need(
                exact(s, keys),
                "settings must hold exactly its fields",
            )?;
        }
        Self::need(
            num_ok(need_field(s, "tokens")?, num(false, true, 2.0, 8192.0)),
            "settings.tokens must be 2 to 8192",
        )?;
        Self::need(
            num_ok(
                need_field(s, "repetitions")?,
                num(false, true, 1.0, 20.0),
            ),
            "settings.repetitions must be 1 to 20",
        )?;
        Self::need(
            num_ok(
                need_field(s, "context_tokens")?,
                num(true, true, 1.0, 10000000.0),
            ),
            "settings.context_tokens must be 1 to 10000000 or null",
        )?;
        if self.grouped {
            Self::need(
                num_ok(
                    need_field(s, "rank_count")?,
                    num(false, true, 1.0, 8.0),
                ),
                "loaded settings.rank_count must be 1 to 8",
            )?;
        } else {
            Self::need(
                num_ok(
                    need_field(s, "rank_count")?,
                    num(true, true, 1.0, 2.0),
                ),
                "settings.rank_count must be 1, 2 or null",
            )?;
        }
        Self::need(
            need_field(s, "serial")?.is_boolean()
                && need_field(s, "managed")?.is_boolean(),
            "settings.serial and managed must be true or false",
        )?;
        if self.v2 {
            let managed = need_field(s, "managed")?.as_bool().unwrap_or(false);
            let Some(kv) = s.get("kv_cache") else {
                return Err("settings must hold exactly its fields");
            };
            if managed {
                Self::need(
                    one_of(kv, &["bf16", "fp8"]),
                    "settings.kv_cache must be bf16 or fp8 for a managed run",
                )?;
            } else {
                Self::need(
                    kv.is_null(),
                    "settings.kv_cache must be null for an attached run: its server's own format is not known here",
                )?;
            }
        }
        let temps = need_field(s, "temperatures")?;
        let Some(temp_items) = temps.as_array() else {
            return Err("settings.temperatures must hold one to four values");
        };
        Self::need(
            !temp_items.is_empty() && temp_items.len() <= 4,
            "settings.temperatures must hold one to four values",
        )?;
        for (i, t) in temp_items.iter().enumerate() {
            Self::need(
                num_ok(t, num(false, false, 0.0, 2.0)),
                "settings.temperatures must be numbers from 0 to 2",
            )?;
            for u in &temp_items[..i] {
                Self::need(
                    to_f64(u) != to_f64(t),
                    "settings.temperatures must be distinct",
                )?;
            }
        }
        Ok(())
    }

    fn sample(&self, x: &Value, s: &Value, before: &[Value]) -> Result<(), Bad> {
        let keys: Vec<&str> = if self.v2 {
            SAMPLE_KEYS
                .iter()
                .copied()
                .chain(["finish_reason", "route"])
                .collect()
        } else {
            SAMPLE_KEYS.to_vec()
        };
        Self::need(
            exact(x, &keys),
            "samples entries must hold exactly their protocol's sample fields",
        )?;
        if self.v2 {
            let fr = need_field(x, "finish_reason")?;
            Self::need(
                fr.is_null() || one_of(fr, &["stop", "length"]),
                "samples finish_reason must be stop, length or null",
            )?;
        }
        let t = to_f64(need_field(x, "temperature")?);
        let in_cell = t.is_some_and(|tv| {
            need_field(s, "temperatures")
                .ok()
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.iter().any(|u| to_f64(u) == Some(tv)))
        });
        Self::need(
            one_of(need_field(x, "fixture_id")?, &["code", "chat"]) && in_cell,
            "samples must belong to a code or chat cell at a requested temperature",
        )?;
        let reps = to_f64(need_field(s, "repetitions")?).unwrap_or(0.0);
        Self::need(
            num_ok(
                need_field(x, "repeat")?,
                num(false, true, -1.0, reps - 1.0),
            ),
            "samples repeat must be -1 to repetitions - 1",
        )?;
        Self::need(
            num_ok(
                need_field(x, "seed")?,
                num(false, true, 0.0, 4294967295.0),
            ),
            "samples seed must be 0 to 2^32 - 1",
        )?;
        for y in before {
            let same = need_field(y, "fixture_id")?.as_str()
                == need_field(x, "fixture_id")?.as_str()
                && to_f64(need_field(y, "temperature")?) == t
                && to_f64(need_field(y, "repeat")?)
                    == to_f64(need_field(x, "repeat")?);
            Self::need(!same, "samples must not repeat a fixture, temperature and repeat")?;
        }
        let status = need_field(x, "status")?;
        Self::need(
            one_of(status, &["ok", "early_eos", "error", "unmeasured"]),
            "samples status must be ok, early_eos, error or unmeasured",
        )?;
        Self::need(
            to_f64(need_field(x, "repeat")?) != Some(-1.0) || eql_str(status, "error"),
            "only a failed warm-up may use repeat -1",
        )?;
        for (k, msg) in [
            ("prompt_tokens", "samples prompt_tokens must be 0 to 10000000 or null"),
            ("completion_tokens", "samples completion_tokens must be 0 to 10000000 or null"),
            ("cached_tokens", "samples cached_tokens must be 0 to 10000000 or null"),
        ] {
            Self::need(
                num_ok(need_field(x, k)?, num(true, true, 0.0, 10000000.0)),
                msg,
            )?;
        }
        for (k, msg) in [
            ("delivery_seconds", "samples delivery_seconds must be 0 to 1e9 or null"),
            ("delivery_tps", "samples delivery_tps must be 0 to 1e9 or null"),
            ("ttft_seconds", "samples ttft_seconds must be 0 to 1e9 or null"),
            ("end_to_end_seconds", "samples end_to_end_seconds must be 0 to 1e9 or null"),
            ("server_decode_tps", "samples server_decode_tps must be 0 to 1e9 or null"),
            ("server_decode_seconds", "samples server_decode_seconds must be 0 to 1e9 or null"),
            ("prefill_seconds", "samples prefill_seconds must be 0 to 1e9 or null"),
        ] {
            Self::need(
                num_ok(need_field(x, k)?, num(true, false, 0.0, 1e9)),
                msg,
            )?;
        }
        Self::need(
            hex(need_field(x, "token_sha")?, &[12, 64]),
            "samples token_sha must be 12 or 64 lowercase hex or null",
        )?;
        let code = need_field(x, "error_code")?;
        let known = code.is_null()
            || code
                .as_str()
                .is_some_and(|s| ErrorCode::parse(s).is_some());
        Self::need(known, "samples error_code must be null or a known code")?;
        let count = to_f64(need_field(x, "completion_tokens")?);
        let seconds = to_f64(need_field(x, "delivery_seconds")?);
        let rate = to_f64(need_field(x, "delivery_tps")?);
        if let Some(r) = rate {
            Self::need(
                count.is_some_and(|c| c >= 2.0) && seconds.is_some_and(|s| s > 0.0),
                "samples delivery_tps needs completion_tokens of 2 or more and a positive delivery_seconds",
            )?;
            let expected = (count.unwrap_or(0.0) - 1.0) / seconds.unwrap_or(1.0);
            Self::need(
                (r - expected).abs() <= f64::max(1e-6, 1e-6 * f64::max(r, expected)),
                "samples delivery_tps must equal (completion_tokens - 1) / delivery_seconds",
            )?;
        }
        let tokens = to_f64(need_field(s, "tokens")?).unwrap_or(0.0);
        let natural = self.v2
            && t.unwrap_or(0.0) > 0.0
            && eql_str(need_field(x, "finish_reason")?, "stop")
            && count.is_some_and(|c| c >= 128.0 && c < tokens);
        if eql_str(status, "ok") {
            Self::need(
                count.is_some_and(|c| c == tokens || natural) && rate.is_some() && code.is_null(),
                "an ok sample needs protocol-complete output, a delivery rate and no error code",
            )?;
            if self.v2 {
                Self::need(
                    !need_field(x, "finish_reason")?.is_null(),
                    "an ok sample must record its stop or length finish_reason",
                )?;
            }
        }
        let cached = to_f64(need_field(x, "cached_tokens")?);
        let prompt = to_f64(need_field(x, "prompt_tokens")?);
        Self::need(
            cached.is_none() || prompt.is_none() || cached <= prompt,
            "samples cached_tokens must not exceed prompt_tokens",
        )?;
        if count.is_some_and(|c| c > tokens) && self.mode == Mode::Publish {
            return Err(OVER_BUDGET);
        }
        if self.v2 {
            let selected_route = need_field(x, "route")?;
            Self::need(
                one_of(selected_route, &["/v1/completions", "/v1/chat/completions"]),
                "samples route must name a v1 completion or chat completion path",
            )?;
            if eql_str(need_field(x, "fixture_id")?, "chat") {
                Self::need(
                    eql_str(selected_route, "/v1/chat/completions"),
                    "samples chat workload must use the chat route",
                )?;
            }
            for prior in before {
                if eql_str(
                    need_field(prior, "fixture_id")?,
                    crate::json::str_or(x.get("fixture_id")),
                ) {
                    Self::need(
                        eql_str(
                            selected_route,
                            crate::json::str_or(prior.get("route")),
                        ),
                        "samples of one fixture must use the same route throughout the run",
                    )?;
                }
            }
        }
        Ok(())
    }
}

/// A field that must exist (upstream's `.?` after the exact-keys check).
fn need_field<'a>(v: &'a Value, key: &str) -> Result<&'a Value, Bad> {
    v.get(key).ok_or("receipt must hold exactly the community receipt fields")
}

fn json_get<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.as_object().and_then(|o| o.get(key))
}

/// A JSON number as JavaScript reads it; bools and other kinds are not numbers.
///
/// Upstream: `benchmark_check.zig:257  fn toF64`.
fn to_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// Upstream: `benchmark_check.zig:265  fn num`.
fn num_ok(v: &Value, o: Num) -> bool {
    if o.nullable && v.is_null() {
        return true;
    }
    let Some(x) = to_f64(v) else {
        return false;
    };
    if !x.is_finite() {
        return false;
    }
    if o.integer && !(x.floor() == x && x.abs() <= 9007199254740991.0) {
        return false;
    }
    x >= o.min && x <= o.max
}

/// Upstream: `benchmark_check.zig:273  fn isNumber`.
fn is_number(v: &Value, want: f64) -> bool {
    to_f64(v) == Some(want)
}

/// Upstream: `benchmark_check.zig:278  fn exact`.
fn exact(v: &Value, keys: &[&str]) -> bool {
    let Some(o) = v.as_object() else {
        return false;
    };
    o.len() == keys.len() && keys.iter().all(|k| o.contains_key(*k))
}

/// Upstream: `benchmark_check.zig:284  fn eqlStr`.
fn eql_str(v: &Value, s: &str) -> bool {
    v.as_str() == Some(s)
}

/// Upstream: `benchmark_check.zig:288  fn oneOf`.
fn one_of(v: &Value, options: &[&str]) -> bool {
    options.iter().any(|o| eql_str(v, o))
}

/// Upstream: `benchmark_check.zig:293  fn text`.
fn text(v: &Value, pattern: fn(&str) -> bool, nullable: bool) -> bool {
    if nullable && v.is_null() {
        return true;
    }
    v.as_str().is_some_and(pattern)
}

/// Upstream: `benchmark_check.zig:298  fn hex`.
fn hex(v: &Value, lengths: &[usize]) -> bool {
    if v.is_null() {
        return true;
    }
    let Some(s) = v.as_str() else {
        return false;
    };
    lengths.contains(&s.len())
        && s.bytes()
            .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
}

/// Upstream: `benchmark_check.zig:305  fn charsIn`.
fn chars_in(s: &str, extra: &str) -> bool {
    s.chars()
        .all(|ch| ch.is_ascii_alphanumeric() || extra.contains(ch))
}

/// The board's VERSION pattern: ``^[A-Za-z0-9][A-Za-z0-9._+ -]{0,79}$``.
///
/// Upstream: `benchmark_check.zig:311  pub fn version`.
pub fn version(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 80
        && bytes[0].is_ascii_alphanumeric()
        && chars_in(&s[1..], "._+ -")
}

/// The board's NAME pattern: ``^[A-Za-z0-9][A-Za-z0-9 ._()+-]{0,119}$``.
///
/// Upstream: `benchmark_check.zig:316  pub fn name`.
pub fn name(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 120
        && bytes[0].is_ascii_alphanumeric()
        && chars_in(&s[1..], " ._()+-")
}

/// The board's REPO pattern: owner of 1 to 96 and name of 1 to 160 ``[A-Za-z0-9._-]``, each starting alphanumeric.
///
/// Upstream: `benchmark_check.zig:321  pub fn repoId`.
pub fn repo_id(s: &str) -> bool {
    let Some((owner, rest)) = s.split_once('/') else {
        return false;
    };
    for (part, max) in [(owner, 96usize), (rest, 160usize)] {
        let bytes = part.as_bytes();
        if bytes.is_empty()
            || bytes.len() > max
            || !bytes[0].is_ascii_alphanumeric()
            || !chars_in(part, "._-")
        {
            return false;
        }
    }
    true
}

/// Upstream: `benchmark_check.zig:331  fn uuid`.
fn uuid(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (i, ch) in bytes.iter().enumerate() {
        let dash = i == 8 || i == 13 || i == 18 || i == 23;
        if dash != (*ch == b'-') {
            return false;
        }
        if !dash && !(ch.is_ascii_digit() || (b'a'..=b'f').contains(ch)) {
            return false;
        }
    }
    bytes[14] == b'4' && b"89ab".contains(&bytes[19])
}

/// ``YYYY-MM-DDTHH:MM:SS[.f{1,6}]Z``, a real calendar time, at most 15 minutes past ``now_ms``.
///
/// Upstream: `benchmark_check.zig:342  fn createdAt`.
fn created_at(v: &Value, now_ms: i64) -> bool {
    let Some(s) = v.as_str() else {
        return false;
    };
    let bytes = s.as_bytes();
    if bytes.len() < 20 || bytes[bytes.len() - 1] != b'Z' {
        return false;
    }
    let shape = b"dddd-dd-ddTdd:dd:dd";
    for (i, want) in shape.iter().enumerate() {
        let ok = if *want == b'd' {
            bytes[i].is_ascii_digit()
        } else {
            bytes[i] == *want
        };
        if !ok {
            return false;
        }
    }
    let rest = &bytes[19..bytes.len() - 1];
    let mut frac_ms: i64 = 0;
    if !rest.is_empty() {
        if rest[0] != b'.' || rest.len() < 2 || rest.len() > 7 {
            return false;
        }
        if !rest[1..].iter().all(u8::is_ascii_digit) {
            return false;
        }
        let mut padded = [b'0'; 3];
        let take = (rest.len() - 1).min(3);
        padded[..take].copy_from_slice(&rest[1..1 + take]);
        let Ok(text) = std::str::from_utf8(&padded) else {
            return false;
        };
        let Ok(n) = text.parse::<i64>() else {
            return false;
        };
        frac_ms = n;
    }
    let field = |at: usize, n: usize| -> i64 {
        s[at..at + n].parse::<i64>().unwrap_or(0)
    };
    let y = field(0, 4);
    let mo = field(5, 2);
    let d = field(8, 2);
    let hh = field(11, 2);
    let mi = field(14, 2);
    let ss = field(17, 2);
    if !(1..=12).contains(&mo)
        || d < 1
        || d > days_in(y, mo)
        || hh > 23
        || mi > 59
        || ss > 59
    {
        return false;
    }
    let ms = ((days_from_civil(y, mo, d) * 24 + hh) * 60 + mi) * 60_000 + ss * 1000 + frac_ms;
    ms <= now_ms + 15 * 60 * 1000
}

/// Upstream: `benchmark_check.zig:373  fn daysIn`.
fn days_in(y: i64, m: i64) -> i64 {
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    match m {
        2 => {
            if leap {
                29
            } else {
                28
            }
        }
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Upstream: `benchmark_check.zig:382  fn daysFromCivil`.
fn days_from_civil(y0: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y0 - 1 } else { y0 };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9).rem_euclid(12);
    let doy = (153 * mp + 2).div_euclid(5) + d - 1;
    let doe = yoe * 365 + yoe.div_euclid(4) - yoe.div_euclid(100) + doy;
    era * 146097 + doe - 719468
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `benchmark_check.zig:392  test "the time rule takes a
    /// real date, at most six fraction digits, Z only, at most 15 minutes ahead"`.
    #[test]
    fn the_time_rule_takes_a_real_date_at_most_six_fraction_digits_z_only_at_most_15_minutes_ahead() {
        let now: i64 = 1767225600000;
        assert_eq!(days_from_civil(2026, 1, 1) * 86_400_000, 1767225600000);
        for ok in [
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:14:59.999999Z",
            "2024-02-29T23:59:59.5Z",
        ] {
            assert!(created_at(&Value::String(ok.into()), now), "{ok}");
        }
        for bad in [
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:00:00.1234567Z",
            "2026-02-30T00:00:00Z",
            "2026-01-01T01:00:00Z",
            "2026-01-01 00:00:00Z",
            "2026-01-01Ownership rollback::00:00Z",
            "2026-01-01T00:00:00",
        ] {
            assert!(!created_at(&Value::String(bad.into()), now), "{bad}");
        }
    }

    /// Upstream: `benchmark_check.zig:400  test "the identifier patterns
    /// follow the board's VERSION, NAME, REPO and run ID patterns"`.
    #[test]
    fn the_identifier_patterns_follow_the_boards_version_name_repo_and_run_id_patterns() {
        assert!(repo_id("example-org/test-model"));
        assert!(!repo_id("/home/x"));
        assert!(!repo_id("a/b/c"));
        assert!(!repo_id("-a/b"));
        assert!(version("none") && version("unknown") && version("1.0.7-benchmark"));
        assert!(!version("") && !version("n/a") && !version("-"));
        assert!(name("Apple M5 Max") && name("mlx-4bit-g64"));
        assert!(!name("a@b") && !name("a,b"));
        assert!(uuid("00000000-0000-4000-8000-000000000001"));
        assert!(!uuid("00000000-0000-4000-8000-00000000000A"));
        assert!(!uuid("00000000-0000-3000-8000-000000000001"));
    }
}

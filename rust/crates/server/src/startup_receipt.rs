//! Emit startup receipts after listening succeeds and after a whole OpenAI
//! reply is written.
//!
//! Port of `zig/src/server/startup_receipt.zig` (66 lines). The receipt
//! state and clock live in `tensorfold_core::startup_receipt`; this module
//! checks the completion's token hash and renders the JSON line.

use crate::process_memory::Snapshot;
use serde_json::{json, Map, Value};
use tensorfold_core::startup_receipt::{self as timing, Event, Phase, Receipt};
use std::sync::Mutex;

static MUTEX: Mutex<()> = Mutex::new(());

const PHASE_NAMES: [&str; 19] = [
    "process_setup",
    "discovery",
    "tokenizer",
    "model_config",
    "checkpoint_headers",
    "read_pack",
    "weight_pipelines",
    "initial_allocation",
    "runtime_setup",
    "runtime_pipelines",
    "runtime_allocation",
    "residency",
    "optional_ane",
    "model_ready",
    "server_setup",
    "server_ready",
    "metal_source_build",
    "metal_pipeline_build",
    "first_completion",
];

fn phase_name(p: Phase) -> &'static str {
    PHASE_NAMES[p as usize]
}

/// Emit the ready receipt once listening bound `port`.
///
/// Upstream: `ready` (startup_receipt.zig:9).
pub fn ready(port: u16) {
    if timing::offset().is_none() {
        return;
    }
    let _guard = MUTEX.lock().expect("startup receipt lock");
    let Some(receipt) = timing::ready() else {
        return;
    };
    emit(&receipt, Some(port), None);
}

/// Emit the first-completion receipt for an OpenAI reply whose runtime
/// carries a valid `token_sha256`.
///
/// Upstream: `complete` (startup_receipt.zig:17).
pub fn complete(start: Option<u64>, payload: &Value) {
    let Some(start) = start else {
        return;
    };
    let Some(runtime) = payload.get("tensorfold") else {
        return;
    };
    let Some(hash) = runtime.get("token_sha256") else {
        return;
    };
    let Some(hash) = hash.as_str().filter(|h| valid_hash(h)) else {
        return;
    };
    let _guard = MUTEX.lock().expect("startup receipt lock");
    let Some(receipt) = timing::complete(Some(start)) else {
        return;
    };
    emit(&receipt, None, Some(hash));
}

/// A 64-lowercase-hex SHA-256 digest: the only token material a receipt
/// carries.
///
/// Upstream: `validHash` (startup_receipt.zig:28).
#[must_use]
pub fn valid_hash(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn emit(receipt: &Receipt, port: Option<u16>, hash: Option<&str>) {
    let text = format_record(receipt, port, hash, &crate::process_memory::read());
    eprintln!("startup-receipt {text}");
}

/// The receipt record as JSON: `{startup, port, token_sha256, resources}`.
///
/// Upstream: `format` (startup_receipt.zig:41).
#[must_use]
pub fn format_record(
    receipt: &Receipt,
    port: Option<u16>,
    hash: Option<&str>,
    resources: &Option<Snapshot>,
) -> String {
    let startup = receipt_value(receipt);
    let resources_value = match resources {
        Some(r) => json!({
            "physical_footprint_bytes": r.physical_footprint_bytes,
            "lifetime_peak_physical_footprint_bytes": r.lifetime_peak_physical_footprint_bytes,
            "disk_io_bytes_read": r.disk_io_bytes_read,
        }),
        None => Value::Null,
    };
    let mut top = Map::new();
    top.insert("startup".into(), startup);
    top.insert("port".into(), json!(port));
    top.insert("token_sha256".into(), json!(hash));
    top.insert("resources".into(), resources_value);
    serde_json::to_string(&Value::Object(top)).unwrap_or_default()
}

fn receipt_value(receipt: &Receipt) -> Value {
    let phases: Vec<Value> = receipt
        .phases
        .iter()
        .map(|r| {
            json!({
                "phase": phase_name(r.phase),
                "start_ns": r.start_ns,
                "end_ns": r.end_ns,
                "total_ns": r.total_ns,
                "calls": r.calls,
            })
        })
        .collect();
    json!({
        "schema": receipt.schema,
        "event": match receipt.event {
            Event::Ready => "ready",
            Event::FirstCompletion => "first_completion",
        },
        "deployment": receipt.deployment,
        "clock": receipt.clock,
        "origin": receipt.origin,
        "units": receipt.units,
        "inclusive": receipt.inclusive,
        "at_ns": receipt.at_ns,
        "phases": phases,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `startup_receipt.zig:45  test "startup receipt: JSON carries
    /// monotonic spans, kernel resources and only a token hash"`.
    #[test]
    fn startup_receipt_json_carries_monotonic_spans_kernel_resources_and_only_a_token_hash() {
        let mut state = timing::State {
            target: true,
            ..timing::State::default()
        };
        state.start(Phase::ReadPack, 10);
        state.end(Phase::ReadPack, 30);
        state.end(Phase::ModelReady, 40);
        let ready_record = state.ready(50).expect("ready");
        let resources = Some(Snapshot {
            physical_footprint_bytes: 10,
            lifetime_peak_physical_footprint_bytes: 20,
            disk_io_bytes_read: 30,
        });
        let text = format_record(&ready_record, Some(12345), None, &resources);
        let value: Value = serde_json::from_str(&text).expect("json");
        assert_eq!(value["startup"]["event"], "ready");
        assert_eq!(value["startup"]["at_ns"], 50);
        assert_eq!(value["startup"]["phases"][5]["phase"], "read_pack");
        assert_eq!(value["startup"]["phases"][5]["total_ns"], 20);
        assert_eq!(value["resources"]["disk_io_bytes_read"], 30);
        assert_eq!(value["port"], 12345);
        assert!(value["token_sha256"].is_null());
        let good = "a".repeat(64);
        let bad = "G".repeat(64);
        assert!(valid_hash(&good));
        assert!(!valid_hash(&good[..63]));
        assert!(!valid_hash(&bad));
    }
}

//! Stage receipts for a single prompt; event intervals overlap their nested
//! stages and are never additive.
//!
//! Host-only port of `zig/src/cuda/prefill_ledger.zig` (69 lines): the stage,
//! memory, resume and row records with their JSON-line writer, and the
//! `/proc/self/status` memory snapshot converter. The CUDA attribution hooks
//! and driver table that fill live rows stay with the unported device runtime.

use serde::Serialize;
use tensorfold_core::platform::process_resident;

/// Upstream: `prefill_ledger.zig:3  pub const Stage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Request,
    CacheAllocate,
    CachePublish,
    Restore,
    Scratch,
    TargetChunk,
    DrafterOpen,
    TapUpload,
    DrafterAbsorb,
    TrailingAbsorb,
    HostSync,
    #[serde(rename = "d2h")]
    D2h,
    #[serde(rename = "h2d")]
    H2d,
    #[serde(rename = "d2d")]
    D2d,
}

/// Upstream: `prefill_ledger.zig:4  pub const Memory`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Memory {
    pub physical_source: &'static str,
    pub physical_peak_scope: &'static str,
    pub rss_bytes: Option<u64>,
    pub physical_peak_bytes: Option<u64>,
    pub device_bytes: u64,
    pub device_peak_bytes: u64,
    pub pinned_bytes: u64,
    pub pinned_peak_bytes: u64,
}

impl Default for Memory {
    fn default() -> Self {
        Memory {
            physical_source: "linux_proc_self_status",
            physical_peak_scope: "process_lifetime_including_trace",
            rss_bytes: None,
            physical_peak_bytes: None,
            device_bytes: 0,
            device_peak_bytes: 0,
            pinned_bytes: 0,
            pinned_peak_bytes: 0,
        }
    }
}

/// Upstream: `prefill_ledger.zig:14  pub const Resume`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResumeKind {
    #[default]
    Unknown,
    Fresh,
    SharedPrefix,
    Snapshot,
}

/// Upstream: `prefill_ledger.zig:15  Resume`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Resume {
    pub kind: ResumeKind,
    pub tokens_restored: u64,
    pub kv_restored: bool,
    pub recurrent_restored: bool,
    pub restore_failed: bool,
}

/// Upstream: `prefill_ledger.zig:22  EventStatus`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EventStatus {
    #[default]
    NotLaunched,
    Pending,
    Complete,
    CaptureOnly,
    Unavailable,
}

/// Upstream: `prefill_ledger.zig:31  GraphMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphMode {
    #[default]
    Eager,
    Capture,
    Replay,
    CaptureAndReplay,
}

/// One prompt-stage receipt. The field order matches upstream's declaration
/// order, which the JSON line writer preserves.
///
/// Upstream: `prefill_ledger.zig:25  pub const Row`.
#[derive(Clone, Debug, Serialize)]
pub struct Row {
    pub schema: String,
    pub request: u64,
    pub sequence: u64,
    pub parent: Option<u64>,
    pub stage: Stage,
    pub wall_begin_ns: u64,
    pub wall_end_ns: u64,
    pub wall_ns: u64,
    pub cuda_event_ns: Option<u64>,
    pub event_status: EventStatus,
    pub complete: bool,
    pub stream: u64,
    pub start_token: u64,
    pub rows: u64,
    pub layers_run: u64,
    pub unread_last_layer: bool,
    pub skipped_last_layer_output_rows: u64,
    pub shape_bucket_rows: u64,
    pub shape_bucket_segments: u32,
    pub graph_captures: u64,
    pub graph_replays: u64,
    pub graph_mode: GraphMode,
    pub launches: u64,
    pub bytes: u64,
    pub operation: String,
    pub result: i32,
    pub scratch_rows: u64,
    pub scratch_bytes: u64,
    pub prompt_tokens: u64,
    pub restoration: Resume,
    pub memory: Memory,
    pub dropped_stages: u64,
}

impl Row {
    /// A receipt for `stage` with upstream's defaults.
    #[must_use]
    pub fn new(stage: Stage) -> Row {
        Row {
            schema: "tensorfold.cuda-prefill-stage.v1".into(),
            request: 1,
            sequence: 0,
            parent: None,
            stage,
            wall_begin_ns: 0,
            wall_end_ns: 0,
            wall_ns: 0,
            cuda_event_ns: None,
            event_status: EventStatus::NotLaunched,
            complete: true,
            stream: 0,
            start_token: 0,
            rows: 0,
            layers_run: 0,
            unread_last_layer: false,
            skipped_last_layer_output_rows: 0,
            shape_bucket_rows: 0,
            shape_bucket_segments: 0,
            graph_captures: 0,
            graph_replays: 0,
            graph_mode: GraphMode::Eager,
            launches: 0,
            bytes: 0,
            operation: String::new(),
            result: 0,
            scratch_rows: 0,
            scratch_bytes: 0,
            prompt_tokens: 0,
            restoration: Resume::default(),
            memory: Memory::default(),
            dropped_stages: 0,
        }
    }
}

/// Writes one JSON receipt line.
///
/// Upstream: `prefill_ledger.zig:62  pub fn write`.
///
/// # Errors
/// The serializer's output error.
pub fn write<W: std::io::Write>(writer: &mut W, row: &Row) -> Result<(), serde_json::Error> {
    serde_json::to_writer(&mut *writer, row)?;
    writer.write_all(b"\n").map_err(serde_json::Error::io)
}

/// Fills the physical fields from `/proc/self/status` text.
///
/// Upstream: `prefill_ledger.zig:66  pub fn procStatus`.
#[must_use]
pub fn proc_status(text: &str) -> Memory {
    let mut m = Memory::default();
    if let Some(physical) = process_resident::parse(text) {
        m.rss_bytes = physical.resident_bytes;
        m.physical_peak_bytes = physical.peak_bytes;
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added (upstream has no walk): the default row serializes its
    /// declaration-order fields as one JSON line, and proc status copies the
    /// resident and peak bytes.
    #[test]
    fn row_json_line_and_proc_status_fields() {
        let mut row = Row::new(Stage::DrafterAbsorb);
        row.sequence = 4;
        row.parent = Some(3);
        row.graph_mode = GraphMode::CaptureAndReplay;
        row.event_status = EventStatus::CaptureOnly;
        row.restoration.kind = ResumeKind::Snapshot;
        row.restoration.tokens_restored = 12;
        row.operation = "absorb".into();
        let mut out = Vec::new();
        write(&mut out, &row).expect("write");
        assert_eq!(out.last().copied(), Some(b'\n'));
        let value: serde_json::Value = serde_json::from_slice(&out).expect("json");
        assert_eq!(value["schema"], "tensorfold.cuda-prefill-stage.v1");
        assert_eq!(value["stage"], "drafter_absorb");
        assert_eq!(value["sequence"], 4);
        assert_eq!(value["parent"], 3);
        assert!(value["cuda_event_ns"].is_null());
        assert_eq!(value["event_status"], "capture_only");
        assert_eq!(value["graph_mode"], "capture_and_replay");
        assert_eq!(value["operation"], "absorb");
        assert_eq!(value["restoration"]["kind"], "snapshot");
        assert_eq!(value["restoration"]["tokens_restored"], 12);
        assert_eq!(value["memory"]["physical_source"], "linux_proc_self_status");
        assert_eq!(
            value["memory"]["physical_peak_scope"],
            "process_lifetime_including_trace"
        );
        let text = "VmHWM:\t 2048 kB\nVmRSS:\t 1024 kB\n";
        let m = proc_status(text);
        assert_eq!(m.rss_bytes, Some(1024 * 1024));
        assert_eq!(m.physical_peak_bytes, Some(2048 * 1024));
        assert_eq!(proc_status("nothing").rss_bytes, None);
        assert_eq!(proc_status("nothing").physical_peak_bytes, None);
    }

    #[test]
    fn every_stage_serializes_its_upstream_tag_name() {
        let cases = [
            (Stage::Request, "\"request\""),
            (Stage::CacheAllocate, "\"cache_allocate\""),
            (Stage::CachePublish, "\"cache_publish\""),
            (Stage::Restore, "\"restore\""),
            (Stage::Scratch, "\"scratch\""),
            (Stage::TargetChunk, "\"target_chunk\""),
            (Stage::DrafterOpen, "\"drafter_open\""),
            (Stage::TapUpload, "\"tap_upload\""),
            (Stage::DrafterAbsorb, "\"drafter_absorb\""),
            (Stage::TrailingAbsorb, "\"trailing_absorb\""),
            (Stage::HostSync, "\"host_sync\""),
            (Stage::D2h, "\"d2h\""),
            (Stage::H2d, "\"h2d\""),
            (Stage::D2d, "\"d2d\""),
        ];
        for (stage, tag) in cases {
            let mut out = Vec::new();
            write(&mut out, &Row::new(stage)).expect("write");
            let text = String::from_utf8(out).expect("utf8");
            assert!(text.contains(&format!("\"stage\":{tag}")), "{text}");
        }
    }
}

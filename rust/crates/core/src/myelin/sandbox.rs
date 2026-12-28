//! Open-Kernel Metal 4 Sandbox: validation, logged compilation, zero-recompile
//! journal, and JSON APIs.
//!
//! Host subset of `zig/src/core/myelin/sandbox.zig` (365 lines): constants,
//! `JournalEntry`/`JournalStack` (without Metal projections/residency),
//! `CustomSpec`, install/uninstall/check result shapes and setters,
//! fail-closed matmul/open source validation, custom kernel persistence, and
//! JSON renderers with upstream field wording. Device compilation/installation
//! (`compileCustomMatmul` and GPU evaluation/install paths) stays a device gap.

use super::genome::Genome;
use super::receipts::{self, TargetKind};

/// `sandbox.zig:11  pub const max_journal_depth`.
pub const MAX_JOURNAL_DEPTH: usize = 8;
/// `sandbox.zig:12  pub const max_custom_source_bytes`.
pub const MAX_CUSTOM_SOURCE_BYTES: usize = 256 * 1024;
/// `sandbox.zig:13  pub const compiler_log_cap`.
pub const COMPILER_LOG_CAP: usize = 1024;

/// One journaled kernel (`sandbox.zig:15  pub const JournalEntry`, Metal
/// projection/residency omitted).
#[derive(Clone, Debug)]
pub struct JournalEntry {
    pub genome: Genome,
    pub source: Option<String>,
    pub code_sha256: [u8; 64],
    pub tx_id: u64,
    pub us: f64,
    pub gain_pct: f64,
    pub tgem_bytes: u32,
    pub max_threads: u32,
    pub bit_exact: bool,
    pub custom: bool,
    pub dna_buf: [u8; 48],
    pub dna_len: u8,
}

impl Default for JournalEntry {
    fn default() -> JournalEntry {
        JournalEntry {
            genome: Genome::default(),
            source: None,
            code_sha256: [b'0'; 64],
            tx_id: 0,
            us: 0.0,
            gain_pct: 0.0,
            tgem_bytes: 0,
            max_threads: 0,
            bit_exact: true,
            custom: false,
            dna_buf: [0; 48],
            dna_len: 0,
        }
    }
}

impl JournalEntry {
    #[must_use]
    pub fn new() -> JournalEntry {
        JournalEntry::default()
    }
    #[must_use]
    pub fn dna(&self) -> &[u8] {
        &self.dna_buf[..usize::from(self.dna_len).min(self.dna_buf.len())]
    }
}

/// Per-shape zero-recompile rollback stack keeping prior compiled Metal 4
/// pipelines resident for <1ms undo (`sandbox.zig:42  pub const JournalStack`).
#[derive(Clone, Debug)]
pub struct JournalStack {
    pub items: [JournalEntry; MAX_JOURNAL_DEPTH],
    pub len: usize,
}

impl Default for JournalStack {
    fn default() -> JournalStack {
        JournalStack {
            items: std::array::from_fn(|_| JournalEntry::new()),
            len: 0,
        }
    }
}

impl JournalStack {
    #[must_use]
    pub fn new() -> JournalStack {
        JournalStack::default()
    }

    /// `sandbox.zig:47  pub fn push` (evicts the oldest entry at capacity).
    pub fn push(&mut self, entry: JournalEntry) {
        if self.len == MAX_JOURNAL_DEPTH {
            for i in 0..MAX_JOURNAL_DEPTH - 1 {
                self.items[i] = self.items[i + 1].clone();
            }
            self.len = MAX_JOURNAL_DEPTH - 1;
        }
        self.items[self.len] = entry;
        self.len += 1;
    }

    /// `sandbox.zig:58  pub fn pop`.
    pub fn pop(&mut self) -> Option<JournalEntry> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        let out = self.items[self.len].clone();
        self.items[self.len] = JournalEntry::new();
        Some(out)
    }

    /// `sandbox.zig:66  pub fn clear`.
    pub fn clear(&mut self) {
        for i in 0..self.len {
            self.items[i] = JournalEntry::new();
        }
        self.len = 0;
    }
}

/// Custom source requested for a matmul/open kernel (`sandbox.zig:75  pub const CustomSpec`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CustomSpec<'a> {
    pub shape_id: u32,
    pub open_id: u32,
    pub source: &'a str,
    pub label: &'a str,
    pub row_mult: u8,
    pub tile_mult: u8,
    pub sg_m: u8,
    pub compact_m1: bool,
    pub inline_sums: bool,
    pub force_if_exact: bool,
}

impl Default for CustomSpec<'_> {
    fn default() -> CustomSpec<'static> {
        CustomSpec {
            shape_id: 0,
            open_id: 0,
            source: "",
            label: "CUSTOM",
            row_mult: 1,
            tile_mult: 1,
            sg_m: 1,
            compact_m1: false,
            inline_sums: false,
            force_if_exact: false,
        }
    }
}

/// `sandbox.zig:90  pub const InstallOutcome`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum InstallOutcome {
    Installed = 0,
    SlowerThanIncumbent = 1,
    ExactnessFailed = 2,
    CompileError = 3,
    #[default]
    ValidationError = 4,
    GpuError = 5,
    NotFound = 6,
    Timeout = 7,
}

impl InstallOutcome {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            InstallOutcome::Installed => "installed",
            InstallOutcome::SlowerThanIncumbent => "slower_than_incumbent",
            InstallOutcome::ExactnessFailed => "exactness_failed",
            InstallOutcome::CompileError => "compile_error",
            InstallOutcome::ValidationError => "validation_error",
            InstallOutcome::GpuError => "gpu_error",
            InstallOutcome::NotFound => "not_found",
            InstallOutcome::Timeout => "timeout",
        }
    }
}

fn copy_trunc<const N: usize>(dst: &mut [u8; N], len: &mut u8, s: &[u8]) {
    let n = s.len().min(N);
    dst[..n].copy_from_slice(&s[..n]);
    *len = n as u8;
}

/// `sandbox.zig:103  pub const InstallResult`.
#[derive(Clone, Debug)]
pub struct InstallResult {
    pub ok: bool,
    pub installed: bool,
    pub outcome: InstallOutcome,
    pub tx_id: u64,
    pub target_id: u32,
    pub target_kind: TargetKind,
    pub target_buf: [u8; 48],
    pub target_len: u8,
    pub label_buf: [u8; 48],
    pub label_len: u8,
    pub code_sha256: [u8; 64],
    pub compile_ms: f64,
    pub total_ms: f64,
    pub baseline_us: f64,
    pub candidate_us: f64,
    pub gain_pct: f64,
    pub bit_exact: bool,
    pub passed_exact: bool,
    pub max_abs_err: f32,
    pub base_tgem: u32,
    pub cand_tgem: u32,
    pub base_occ: u32,
    pub cand_occ: u32,
    pub journal_depth: u32,
    pub log_buf: [u8; COMPILER_LOG_CAP],
    pub log_len: usize,
}

impl Default for InstallResult {
    fn default() -> InstallResult {
        InstallResult {
            ok: false,
            installed: false,
            outcome: InstallOutcome::ValidationError,
            tx_id: 0,
            target_id: 0,
            target_kind: TargetKind::Matmul,
            target_buf: [0; 48],
            target_len: 0,
            label_buf: [0; 48],
            label_len: 0,
            code_sha256: [b'0'; 64],
            compile_ms: 0.0,
            total_ms: 0.0,
            baseline_us: 0.0,
            candidate_us: 0.0,
            gain_pct: 0.0,
            bit_exact: false,
            passed_exact: false,
            max_abs_err: 0.0,
            base_tgem: 0,
            cand_tgem: 0,
            base_occ: 0,
            cand_occ: 0,
            journal_depth: 0,
            log_buf: [0; COMPILER_LOG_CAP],
            log_len: 0,
        }
    }
}

impl InstallResult {
    pub fn set_target(&mut self, s: &str) {
        copy_trunc(&mut self.target_buf, &mut self.target_len, s.as_bytes());
    }
    pub fn set_label(&mut self, s: &str) {
        copy_trunc(&mut self.label_buf, &mut self.label_len, s.as_bytes());
    }
    pub fn set_log(&mut self, s: &str) {
        let n = s.len().min(self.log_buf.len());
        self.log_buf[..n].copy_from_slice(&s.as_bytes()[..n]);
        self.log_len = n;
    }
}

/// `sandbox.zig:136  pub const UninstallResult`.
#[derive(Clone, Debug)]
pub struct UninstallResult {
    pub ok: bool,
    pub target_id: u32,
    pub target_kind: TargetKind,
    pub tx_id: u64,
    pub restored_tx_id: u64,
    pub restored_sha256: [u8; 64],
    pub restored_dna_buf: [u8; 48],
    pub restored_dna_len: u8,
    pub undo_ms: f64,
    pub journal_depth: u32,
    pub msg_buf: [u8; 160],
    pub msg_len: u8,
}

impl Default for UninstallResult {
    fn default() -> UninstallResult {
        UninstallResult {
            ok: false,
            target_id: 0,
            target_kind: TargetKind::Matmul,
            tx_id: 0,
            restored_tx_id: 0,
            restored_sha256: [b'0'; 64],
            restored_dna_buf: [0; 48],
            restored_dna_len: 0,
            undo_ms: 0.0,
            journal_depth: 0,
            msg_buf: [0; 160],
            msg_len: 0,
        }
    }
}

/// `sandbox.zig:152  pub const CheckResult`.
#[derive(Clone, Debug)]
pub struct CheckResult {
    pub found: bool,
    pub target_id: u32,
    pub target_kind: TargetKind,
    pub target_buf: [u8; 48],
    pub target_len: u8,
    pub dna_buf: [u8; 48],
    pub dna_len: u8,
    pub code_sha256: [u8; 64],
    pub custom: bool,
    pub evolved: bool,
    pub bit_exact: bool,
    pub witness_calls: u64,
    pub journal_depth: u32,
    pub baseline_us: f64,
    pub active_us: f64,
    pub gain_pct: f64,
    pub active_tgem: u32,
    pub active_occ: u32,
}

impl Default for CheckResult {
    fn default() -> CheckResult {
        CheckResult {
            found: false,
            target_id: 0,
            target_kind: TargetKind::Matmul,
            target_buf: [0; 48],
            target_len: 0,
            dna_buf: [0; 48],
            dna_len: 0,
            code_sha256: [b'0'; 64],
            custom: false,
            evolved: false,
            bit_exact: true,
            witness_calls: 0,
            journal_depth: 0,
            baseline_us: 0.0,
            active_us: 0.0,
            gain_pct: 0.0,
            active_tgem: 0,
            active_occ: 0,
        }
    }
}

/// Fail-closed pre-compile ABI and tiling check for custom matmul Metal 4
/// source (`sandbox.zig:183  pub fn validateMatmulSource`).
#[must_use]
pub fn validate_matmul_source(src: &str, row_mult: u8, tile_mult: u8, sg_m: u8) -> Option<&'static str> {
    if src.is_empty() {
        return Some("Metal source cannot be empty");
    }
    if src.len() > MAX_CUSTOM_SOURCE_BYTES {
        return Some("Metal source exceeds 256 KiB safety cap");
    }
    if !src.contains("tf_lane_reg") {
        return Some("Custom matmul source must define entry point kernel void tf_lane_reg");
    }
    if row_mult != 1 && row_mult != 2 && row_mult != 4 {
        return Some("row_mult must be 1, 2, or 4");
    }
    if tile_mult != 1 && tile_mult != 2 && tile_mult != 4 {
        return Some("tile_mult must be 1, 2, or 4");
    }
    if sg_m != 1 && sg_m != 2 && sg_m != 4 {
        return Some("sg_m must be 1, 2, or 4");
    }
    None
}

/// Fail-closed pre-compile check for custom non-matmul open kernel Metal 4
/// source (`sandbox.zig:198  pub fn validateOpenSource`).
#[must_use]
pub fn validate_open_source(src: &str, entry_name: &str) -> Option<&'static str> {
    if src.is_empty() {
        return Some("Metal source cannot be empty");
    }
    if src.len() > MAX_CUSTOM_SOURCE_BYTES {
        return Some("Metal source exceeds 256 KiB safety cap");
    }
    if !src.contains(entry_name) {
        return Some("Custom kernel source is missing required entry point symbol");
    }
    None
}

/// Persists an accepted custom `.metal` source beside the Myelin cache for
/// inspection and auditability (`sandbox.zig:247  pub fn persistCustomKernel`).
pub fn persist_custom_kernel(cache_path: Option<&str>, sha: &[u8; 64], src: &str) {
    let Some(cp) = cache_path else { return };
    let Some(dir) = std::path::Path::new(cp).parent() else {
        return;
    };
    let sub = dir.join("custom");
    let _ = std::fs::create_dir_all(&sub);
    let name = String::from_utf8_lossy(&sha[..16]);
    let path = sub.join(format!("{name}.metal"));
    let _ = std::fs::write(path, src.as_bytes());
}

/// `sandbox.zig:264  pub fn renderInstallJson`.
#[must_use]
pub fn render_install_json(r: &InstallResult) -> String {
    let mut o = String::new();
    o.push_str(&format!(
        "{{\"ok\":{},\"installed\":{},\"outcome\":\"{}\",\"tx_id\":{},\"target_kind\":\"{}\",\"target_id\":{},\"target\":",
        r.ok,
        r.installed,
        r.outcome.name(),
        r.tx_id,
        r.target_kind.name(),
        r.target_id
    ));
    receipts::write_json_string(
        &mut o,
        &r.target_buf[..usize::from(r.target_len).min(r.target_buf.len())],
    );
    o.push_str(",\"label\":");
    receipts::write_json_string(
        &mut o,
        &r.label_buf[..usize::from(r.label_len).min(r.label_buf.len())],
    );
    o.push_str(&format!(
        ",\"code_sha256\":\"{}\",\"compile_ms\":{:.1},\"total_ms\":{:.1},\"passed_exact\":{},\"bit_exact\":{},\"max_abs_err\":{:.5},\"baseline_us\":{:.2},\"candidate_us\":{:.2},\"gain_pct\":{:.2},\"base_tgem\":{},\"cand_tgem\":{},\"base_occ\":{},\"cand_occ\":{},\"journal_depth\":{},\"compiler_log\":",
        String::from_utf8_lossy(&r.code_sha256),
        r.compile_ms,
        r.total_ms,
        r.passed_exact,
        r.bit_exact,
        r.max_abs_err,
        r.baseline_us,
        r.candidate_us,
        r.gain_pct,
        r.base_tgem,
        r.cand_tgem,
        r.base_occ,
        r.cand_occ,
        r.journal_depth
    ));
    receipts::write_json_string(&mut o, &r.log_buf[..r.log_len.min(r.log_buf.len())]);
    o.push('}');
    o
}

/// `sandbox.zig:301  pub fn renderUninstallJson`.
#[must_use]
pub fn render_uninstall_json(r: &UninstallResult) -> String {
    let mut o = String::new();
    o.push_str(&format!(
        "{{\"ok\":{},\"target_kind\":\"{}\",\"target_id\":{},\"tx_id\":{},\"restored_tx_id\":{},\"restored_sha256\":\"{}\",\"undo_ms\":{:.3},\"journal_depth\":{},\"restored_dna\":",
        r.ok,
        r.target_kind.name(),
        r.target_id,
        r.tx_id,
        r.restored_tx_id,
        String::from_utf8_lossy(&r.restored_sha256),
        r.undo_ms,
        r.journal_depth
    ));
    receipts::write_json_string(
        &mut o,
        &r.restored_dna_buf[..usize::from(r.restored_dna_len).min(r.restored_dna_buf.len())],
    );
    o.push_str(",\"message\":");
    receipts::write_json_string(
        &mut o,
        &r.msg_buf[..usize::from(r.msg_len).min(r.msg_buf.len())],
    );
    o.push('}');
    o
}

/// `sandbox.zig:318  pub fn renderCheckJson`.
#[must_use]
pub fn render_check_json(r: &CheckResult) -> String {
    let status = if !r.evolved {
        "baseline"
    } else if r.witness_calls > 0 {
        "proven"
    } else {
        "zero_witness"
    };
    let mut o = String::new();
    o.push_str(&format!(
        "{{\"ok\":{},\"target_kind\":\"{}\",\"target_id\":{},\"target\":",
        r.found,
        r.target_kind.name(),
        r.target_id
    ));
    receipts::write_json_string(
        &mut o,
        &r.target_buf[..usize::from(r.target_len).min(r.target_buf.len())],
    );
    o.push_str(",\"active_dna\":");
    receipts::write_json_string(
        &mut o,
        &r.dna_buf[..usize::from(r.dna_len).min(r.dna_buf.len())],
    );
    o.push_str(&format!(
        ",\"code_sha256\":\"{}\",\"custom\":{},\"evolved\":{},\"bit_exact\":{},\"witness_calls\":{},\"witness_status\":\"{status}\",\"proven\":{},\"journal_depth\":{},\"baseline_us\":{:.2},\"active_us\":{:.2},\"gain_pct\":{:.2},\"active_tgem\":{},\"active_occ\":{}}}",
        String::from_utf8_lossy(&r.code_sha256),
        r.custom,
        r.evolved,
        r.bit_exact,
        r.witness_calls,
        r.evolved && r.witness_calls > 0,
        r.journal_depth,
        r.baseline_us,
        r.active_us,
        r.gain_pct,
        r.active_tgem,
        r.active_occ
    ));
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `sandbox.zig:351` test "sandbox fail-closed validation and
    /// journal LIFO eviction".
    #[test]
    fn sandbox_validation_and_journal_lifo_eviction() {
        assert!(validate_matmul_source("", 1, 1, 1).is_some());
        assert!(validate_matmul_source("kernel void bad() {}", 1, 1, 1).is_some());
        assert!(validate_matmul_source("kernel void tf_lane_reg() {}", 3, 1, 1).is_some());
        assert!(validate_matmul_source("kernel void tf_lane_reg() {}", 1, 2, 1).is_none());
        let mut stack = JournalStack::default();
        for i in 1..11u64 {
            let mut e = JournalEntry::new();
            e.tx_id = i;
            e.gain_pct = i as f64;
            stack.push(e);
        }
        assert_eq!(MAX_JOURNAL_DEPTH, stack.len);
        let top = stack.pop().unwrap();
        assert_eq!(10, top.tx_id);
        stack.clear();
        assert_eq!(0, stack.len);
        assert!(stack.pop().is_none());
    }

    /// Port-added: open-source validation, result setters, JSON renderers with
    /// escaping and optional custom kernel persistence.
    #[test]
    fn sandbox_open_validation_json_and_persist() {
        let src = "kernel void my_entry() {}";
        assert!(validate_open_source("", "my_entry").is_some());
        assert!(validate_open_source(src, "other").is_some());
        assert!(validate_open_source(src, "my_entry").is_none());
        assert!(validate_open_source(&"x".repeat(MAX_CUSTOM_SOURCE_BYTES + 1), "x").is_some());
        let mut install = InstallResult {
            ok: true,
            installed: true,
            outcome: InstallOutcome::Installed,
            target_id: 3,
            code_sha256: *b"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            compile_ms: 12.34,
            total_ms: 99.5,
            passed_exact: true,
            bit_exact: true,
            baseline_us: 10.0,
            candidate_us: 9.0,
            gain_pct: 10.0,
            journal_depth: 2,
            ..InstallResult::default()
        };
        install.set_target("layers.0.mlp\"gate");
        install.set_label("my-label");
        install.set_log("ok\nline");
        let j = render_install_json(&install);
        assert!(j.contains("\"installed\":true"));
        assert!(j.contains("\"outcome\":\"installed\""));
        assert!(j.contains("\"target\":\"layers.0.mlp\\\"gate\""));
        assert!(j.contains("\"compiler_log\":\"ok\\nline\""));
        let mut un = UninstallResult {
            ok: true,
            target_id: 4,
            tx_id: 5,
            restored_tx_id: 2,
            undo_ms: 0.5,
            journal_depth: 1,
            ..UninstallResult::default()
        };
        un.restored_sha256 = [b'a'; 64];
        copy_trunc(&mut un.restored_dna_buf, &mut un.restored_dna_len, b"DNA");
        assert!(render_uninstall_json(&un).contains("\"restored_dna\":\"DNA\""));
        let check = CheckResult {
            found: true,
            evolved: true,
            witness_calls: 3,
            active_us: 7.5,
            gain_pct: 2.5,
            ..CheckResult::default()
        };
        let cj = render_check_json(&check);
        assert!(cj.contains("\"witness_status\":\"proven\""));
        assert!(cj.contains("\"proven\":true"));
        let zero = render_check_json(&CheckResult {
            evolved: true,
            ..CheckResult::default()
        });
        assert!(zero.contains("\"witness_status\":\"zero_witness\""));
        assert!(zero.contains("\"proven\":false"));
        // persistence writes sha[..16].metal under the cache's custom folder
        let root = std::env::temp_dir().join(format!("tf-sandbox-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cache = root.join("cache.bin");
        let cache_text = cache.to_string_lossy().into_owned();
        let sha = receipts::sha256_hex(src.as_bytes());
        persist_custom_kernel(Some(&cache_text), &sha, src);
        let name = String::from_utf8_lossy(&sha[..16]);
        let written =
            std::fs::read_to_string(root.join("custom").join(format!("{name}.metal"))).unwrap();
        assert_eq!(src, written);
        persist_custom_kernel(None, &sha, src);
        let _ = std::fs::remove_dir_all(&root);
    }
}

//! SHA-256 hash-chained immutable receipt ledger for TensorFold Myelin kernel
//! mutations and proofs.
//!
//! Port of `zig/src/core/myelin/receipts.zig` (317 lines) and its host test.
//! The policy helpers it calls (`copyTrunc`/`writeJsonString`) are ported
//! locally; optional best-effort JSONL disk append is kept with `std::fs`.

use sha2::{Digest, Sha256};

/// Ring capacity (`receipts.zig:5  pub const max_receipts`).
pub const MAX_RECEIPTS: usize = 64;
/// The all-zero genesis hash (`receipts.zig:6  pub const genesis_hash`).
pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const ZERO_HASH: [u8; 64] = [b'0'; 64];

/// What happened to the kernel (`receipts.zig:8  pub const Action`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Action {
    #[default]
    Promote = 0,
    Install = 1,
    Uninstall = 2,
    Reject = 3,
    CompileFail = 4,
    OpenInstall = 5,
    OpenUndo = 6,
    Reset = 7,
}

impl Action {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Action::Promote => "promote",
            Action::Install => "install",
            Action::Uninstall => "uninstall",
            Action::Reject => "reject",
            Action::CompileFail => "compile_fail",
            Action::OpenInstall => "open_install",
            Action::OpenUndo => "open_undo",
            Action::Reset => "reset",
        }
    }
}

/// What kind of target the action changed (`receipts.zig:19  pub const TargetKind`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum TargetKind {
    #[default]
    Matmul = 0,
    Open = 1,
    Runtime = 2,
}

impl TargetKind {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            TargetKind::Matmul => "matmul",
            TargetKind::Open => "open",
            TargetKind::Runtime => "runtime",
        }
    }
}

/// One retained receipt (`receipts.zig:25  pub const Receipt`).
#[derive(Clone, Copy, Debug)]
pub struct Receipt {
    pub tx_id: u64,
    pub ts_ms: i64,
    pub action: Action,
    pub target_kind: TargetKind,
    pub target_id: u32,
    pub target_buf: [u8; 48],
    pub target_len: u8,
    pub origin_buf: [u8; 24],
    pub origin_len: u8,
    pub dna_buf: [u8; 48],
    pub dna_len: u8,
    pub code_sha256: [u8; 64],
    pub prev_hash: [u8; 64],
    pub hash: [u8; 64],
    pub compile_ms: f64,
    pub baseline_us: f64,
    pub candidate_us: f64,
    pub gain_pct: f64,
    pub bit_exact: bool,
    pub max_abs_err: f32,
    pub witness_calls: u64,
    pub tgem_bytes: u32,
    pub occ: u32,
    pub log_buf: [u8; 320],
    pub log_len: u16,
    pub note_buf: [u8; 160],
    pub note_len: u8,
}

impl Default for Receipt {
    fn default() -> Receipt {
        Receipt {
            tx_id: 0,
            ts_ms: 0,
            action: Action::Promote,
            target_kind: TargetKind::Matmul,
            target_id: 0,
            target_buf: [0; 48],
            target_len: 0,
            origin_buf: [0; 24],
            origin_len: 0,
            dna_buf: [0; 48],
            dna_len: 0,
            code_sha256: ZERO_HASH,
            prev_hash: ZERO_HASH,
            hash: ZERO_HASH,
            compile_ms: 0.0,
            baseline_us: 0.0,
            candidate_us: 0.0,
            gain_pct: 0.0,
            bit_exact: true,
            max_abs_err: 0.0,
            witness_calls: 0,
            tgem_bytes: 0,
            occ: 0,
            log_buf: [0; 320],
            log_len: 0,
            note_buf: [0; 160],
            note_len: 0,
        }
    }
}

impl Receipt {
    #[must_use]
    pub fn target(&self) -> &[u8] {
        &self.target_buf[..usize::from(self.target_len).min(self.target_buf.len())]
    }
    #[must_use]
    pub fn origin(&self) -> &[u8] {
        &self.origin_buf[..usize::from(self.origin_len).min(self.origin_buf.len())]
    }
    #[must_use]
    pub fn dna(&self) -> &[u8] {
        &self.dna_buf[..usize::from(self.dna_len).min(self.dna_buf.len())]
    }
    #[must_use]
    pub fn compiler_log(&self) -> &[u8] {
        &self.log_buf[..(self.log_len as usize).min(self.log_buf.len())]
    }
    #[must_use]
    pub fn note(&self) -> &[u8] {
        &self.note_buf[..usize::from(self.note_len).min(self.note_buf.len())]
    }
}

/// Caller-supplied receipt fields (`receipts.zig:68  pub const EntryInput`).
#[derive(Clone, Copy, Debug)]
pub struct EntryInput<'a> {
    pub ts_ms: i64,
    pub action: Action,
    pub target_kind: TargetKind,
    pub target_id: u32,
    pub target_name: &'a str,
    pub origin: &'a str,
    pub dna: &'a str,
    pub code_sha256: [u8; 64],
    pub compile_ms: f64,
    pub baseline_us: f64,
    pub candidate_us: f64,
    pub gain_pct: f64,
    pub bit_exact: bool,
    pub max_abs_err: f32,
    pub witness_calls: u64,
    pub tgem_bytes: u32,
    pub occ: u32,
    pub compiler_log: &'a str,
    pub note: &'a str,
}

impl Default for EntryInput<'_> {
    fn default() -> EntryInput<'static> {
        EntryInput {
            ts_ms: 0,
            action: Action::Promote,
            target_kind: TargetKind::Matmul,
            target_id: 0,
            target_name: "",
            origin: "",
            dna: "",
            code_sha256: ZERO_HASH,
            compile_ms: 0.0,
            baseline_us: 0.0,
            candidate_us: 0.0,
            gain_pct: 0.0,
            bit_exact: true,
            max_abs_err: 0.0,
            witness_calls: 0,
            tgem_bytes: 0,
            occ: 0,
            compiler_log: "",
            note: "",
        }
    }
}

/// Hex of bytes in lowercase (`const HEX`).
const HEX: &[u8; 16] = b"0123456789abcdef";

fn hex(bytes: &[u8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, b) in bytes.iter().enumerate() {
        out[2 * i] = HEX[(b >> 4) as usize];
        out[2 * i + 1] = HEX[(b & 15) as usize];
    }
    out
}

/// Computes lowercase hex SHA-256 over arbitrary source bytes
/// (`receipts.zig:96  pub fn sha256Hex`).
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> [u8; 64] {
    let digest = Sha256::digest(bytes);
    hex(&digest)
}

/// Computes the cryptographic chain hash linking `r` to `r.prev_hash`
/// (`receipts.zig:101  pub fn computeChainHash`).
#[must_use]
pub fn compute_chain_hash(r: &Receipt) -> [u8; 64] {
    let mut h = Sha256::new();
    h.update(r.prev_hash);
    let head = format!(
        "|{}|{}|{}|{}|{}|",
        r.tx_id,
        r.ts_ms,
        r.action.name(),
        r.target_kind.name(),
        r.target_id
    );
    h.update(head.as_bytes());
    h.update(r.target());
    h.update(b"|");
    h.update(r.dna());
    h.update(b"|");
    h.update(r.code_sha256);
    let tail = format!(
        "|{:.3}|{:.3}|{:.3}|{}|{}|{}",
        r.baseline_us,
        r.candidate_us,
        r.gain_pct,
        r.bit_exact,
        r.tgem_bytes,
        r.occ
    );
    h.update(tail.as_bytes());
    hex(&h.finalize())
}

fn copy_trunc<const N: usize>(dst: &mut [u8; N], len: &mut u8, src: &[u8]) {
    let n = src.len().min(N);
    dst[..n].copy_from_slice(&src[..n]);
    *len = n as u8;
}

fn copy_trunc_u16(dst: &mut [u8; 320], len: &mut u16, src: &[u8]) {
    let n = src.len().min(dst.len());
    dst[..n].copy_from_slice(&src[..n]);
    *len = n as u16;
}

/// The hash-chained receipt ring (`receipts.zig:132  pub const Ledger`).
#[derive(Clone, Debug)]
pub struct Ledger {
    pub items: [Receipt; MAX_RECEIPTS],
    pub head: usize,
    pub count: usize,
    pub next_tx_id: u64,
    pub head_hash: [u8; 64],
    pub jsonl_path: Option<String>,
}

impl Default for Ledger {
    fn default() -> Ledger {
        Ledger {
            items: [Receipt::default(); MAX_RECEIPTS],
            head: 0,
            count: 0,
            next_tx_id: 1,
            head_hash: ZERO_HASH,
            jsonl_path: None,
        }
    }
}

impl Ledger {
    pub fn deinit(&mut self) {
        self.jsonl_path = None;
    }

    /// `receipts.zig:147  pub fn setPathFromCache`.
    pub fn set_path_from_cache(&mut self, cache_path: Option<&str>) {
        let Some(cp) = cache_path else { return };
        let Some(dir) = std::path::Path::new(cp).parent() else {
            return;
        };
        if dir.as_os_str().is_empty() {
            return;
        }
        self.jsonl_path = Some(format!("{}/receipts.jsonl", dir.display()));
    }

    /// Appends a new hash-chained receipt to memory and best-effort to disk
    /// JSONL, returning its `tx_id` (`receipts.zig:154  pub fn append`).
    pub fn append(&mut self, inp: EntryInput<'_>) -> u64 {
        let mut rec = Receipt {
            tx_id: self.next_tx_id,
            ts_ms: inp.ts_ms,
            action: inp.action,
            target_kind: inp.target_kind,
            target_id: inp.target_id,
            code_sha256: inp.code_sha256,
            prev_hash: self.head_hash,
            compile_ms: inp.compile_ms,
            baseline_us: inp.baseline_us,
            candidate_us: inp.candidate_us,
            gain_pct: inp.gain_pct,
            bit_exact: inp.bit_exact,
            max_abs_err: inp.max_abs_err,
            witness_calls: inp.witness_calls,
            tgem_bytes: inp.tgem_bytes,
            occ: inp.occ,
            ..Receipt::default()
        };
        self.next_tx_id += 1;
        copy_trunc(&mut rec.target_buf, &mut rec.target_len, inp.target_name.as_bytes());
        copy_trunc(&mut rec.origin_buf, &mut rec.origin_len, inp.origin.as_bytes());
        copy_trunc(&mut rec.dna_buf, &mut rec.dna_len, inp.dna.as_bytes());
        copy_trunc(&mut rec.note_buf, &mut rec.note_len, inp.note.as_bytes());
        copy_trunc_u16(&mut rec.log_buf, &mut rec.log_len, inp.compiler_log.as_bytes());
        rec.hash = compute_chain_hash(&rec);
        self.head_hash = rec.hash;
        self.items[self.head] = rec;
        self.head = (self.head + 1) % MAX_RECEIPTS;
        if self.count < MAX_RECEIPTS {
            self.count += 1;
        }
        self.append_disk(&rec);
        rec.tx_id
    }

    /// Verifies cryptographic link integrity across every retained receipt in
    /// the ring (`receipts.zig:193  pub fn verifyChain`).
    #[must_use]
    pub fn verify_chain(&self) -> bool {
        if self.count == 0 {
            return self.head_hash == ZERO_HASH;
        }
        let start = if self.count < MAX_RECEIPTS { 0 } else { self.head };
        let mut prev: Option<[u8; 64]> = None;
        for i in 0..self.count {
            let rec = &self.items[(start + i) % MAX_RECEIPTS];
            if let Some(p) = prev {
                if rec.prev_hash != p {
                    return false;
                }
            } else if self.count < MAX_RECEIPTS && rec.prev_hash != ZERO_HASH {
                return false;
            }
            let expect = compute_chain_hash(rec);
            if rec.hash != expect {
                return false;
            }
            prev = Some(rec.hash);
        }
        prev.is_none_or(|p| p == self.head_hash)
    }

    /// `receipts.zig:216  pub fn renderJson`.
    #[must_use]
    pub fn render_json(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "{{\"verified\":{},\"total_tx\":{},\"retained\":{},\"head_hash\":\"{}\",\"receipts\":[",
            self.verify_chain(),
            self.next_tx_id - 1,
            self.count,
            String::from_utf8_lossy(&self.head_hash)
        ));
        let start = if self.count < MAX_RECEIPTS { 0 } else { self.head };
        for i in 0..self.count {
            if i > 0 {
                out.push(',');
            }
            let rec = &self.items[(start + i) % MAX_RECEIPTS];
            write_receipt_json(&mut out, rec);
        }
        out.push_str("]}");
        out
    }

    fn append_disk(&self, rec: &Receipt) {
        let Some(path) = &self.jsonl_path else { return };
        if let Some(dir) = std::path::Path::new(path).parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut line = String::new();
        write_receipt_json(&mut line, rec);
        line.push('\n');
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            use std::io::Write;
            let _ = file.write_all(line.as_bytes());
        }
    }
}

pub(crate) fn write_json_string(out: &mut String, text: &[u8]) {
    // Upstream writes raw bytes; Rust Strings stay UTF-8, so escape ASCII
    // controls/quotes and pass valid UTF-8 bytes through unchanged.
    let mut buf: Vec<u8> = Vec::with_capacity(text.len() + 2);
    buf.push(b'"');
    for &c in text {
        match c {
            b'"' => buf.extend_from_slice(b"\\\""),
            b'\\' => buf.extend_from_slice(b"\\\\"),
            b'\n' => buf.extend_from_slice(b"\\n"),
            b'\r' => buf.extend_from_slice(b"\\r"),
            b'\t' => buf.extend_from_slice(b"\\t"),
            c if c < 0x20 => buf.extend_from_slice(format!("\\u{c:04x}").as_bytes()),
            c => buf.push(c),
        }
    }
    buf.push(b'"');
    out.push_str(&String::from_utf8_lossy(&buf));
}

/// `receipts.zig:250  pub fn writeReceiptJson`.
pub fn write_receipt_json(out: &mut String, r: &Receipt) {
    out.push_str(&format!(
        "{{\"tx_id\":{},\"ts\":{},\"action\":\"{}\",\"target_kind\":\"{}\",\"target_id\":{},\"target\":",
        r.tx_id,
        r.ts_ms,
        r.action.name(),
        r.target_kind.name(),
        r.target_id
    ));
    write_json_string(out, r.target());
    out.push_str(",\"origin\":");
    write_json_string(out, r.origin());
    out.push_str(",\"dna\":");
    write_json_string(out, r.dna());
    out.push_str(&format!(
        ",\"code_sha256\":\"{}\",\"prev_hash\":\"{}\",\"hash\":\"{}\",\"compile_ms\":{:.1},\"baseline_us\":{:.2},\"candidate_us\":{:.2},\"gain_pct\":{:.2},\"bit_exact\":{},\"max_abs_err\":{:.5},\"witness_calls\":{},\"tgem\":{},\"occ\":{},\"compiler_log\":",
        String::from_utf8_lossy(&r.code_sha256),
        String::from_utf8_lossy(&r.prev_hash),
        String::from_utf8_lossy(&r.hash),
        r.compile_ms,
        r.baseline_us,
        r.candidate_us,
        r.gain_pct,
        r.bit_exact,
        r.max_abs_err,
        r.witness_calls,
        r.tgem_bytes,
        r.occ
    ));
    write_json_string(out, r.compiler_log());
    out.push_str(",\"note\":");
    write_json_string(out, r.note());
    out.push('}');
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `receipts.zig:281` test "receipt ledger maintains SHA-256 chain
    /// integrity and detects tampering".
    #[test]
    fn receipt_ledger_chain_integrity_and_tampering() {
        let mut l = Ledger::default();
        let h1 = sha256_hex(b"kernel void tf_lane_reg() {}");
        let h2 = sha256_hex(b"kernel void tf_lane_reg() { int v = 2; }");
        let tx1 = l.append(EntryInput {
            ts_ms: 1000,
            action: Action::Install,
            target_kind: TargetKind::Matmul,
            target_id: 1,
            target_name: "mlp_gate_up",
            origin: "custom",
            dna: "CUSTOM",
            code_sha256: h1,
            baseline_us: 100.0,
            candidate_us: 91.0,
            gain_pct: 9.0,
            bit_exact: true,
            ..EntryInput::default()
        });
        let tx2 = l.append(EntryInput {
            ts_ms: 2000,
            action: Action::Uninstall,
            target_kind: TargetKind::Matmul,
            target_id: 1,
            target_name: "mlp_gate_up",
            origin: "journal",
            dna: "BASELINE",
            code_sha256: h2,
            ..EntryInput::default()
        });
        assert_eq!(1, tx1);
        assert_eq!(2, tx2);
        assert!(l.verify_chain());
        let rendered = l.render_json();
        assert!(rendered.contains("\"verified\":true"));
        l.items[0].gain_pct = 99.9;
        assert!(!l.verify_chain());
    }

    /// Port-added: empty genesis verification, ring eviction keeps a valid
    /// chain, shrinking/truncating fields and JSON escaping/optional disk log.
    #[test]
    fn receipt_ring_wrap_escaping_truncation_and_jsonl() {
        let mut empty = Ledger::default();
        assert!(empty.verify_chain());
        assert!(empty.render_json().contains("\"retained\":0"));
        for i in 0..70u64 {
            let name = format!("target_{i}");
            empty.append(EntryInput {
                ts_ms: i as i64,
                action: Action::OpenInstall,
                target_kind: TargetKind::Open,
                target_id: i as u32,
                target_name: &name,
                origin: "journal",
                dna: "DNA",
                note: "line\n\"quoted\"\\tab\t",
                compiler_log: "ok",
                code_sha256: sha256_hex(name.as_bytes()),
                ..EntryInput::default()
            });
        }
        assert_eq!(MAX_RECEIPTS, empty.count);
        assert_eq!(6, empty.head);
        assert_eq!(71, empty.next_tx_id);
        assert!(empty.verify_chain());
        let rendered = empty.render_json();
        assert!(rendered.contains("\"total_tx\":70"));
        assert!(rendered.contains("\"retained\":64"));
        assert!(rendered.contains("line\\n\\\"quoted\\\"\\\\tab\\t"));
        // old tx 1 was evicted from the ring; the first retained tx is 7
        assert!(rendered.contains("\"tx_id\":7"));
        assert!(!rendered.contains("\"tx_id\":1,"));
        // long names truncate to their buffer lengths and keep NUL-free prefixes
        let long = "x".repeat(80);
        let tx = empty.append(EntryInput {
            target_name: &long,
            dna: &long,
            origin: &long,
            note: &long,
            compiler_log: &"y".repeat(400),
            ..EntryInput::default()
        });
        let rec = &empty.items[(empty.head + MAX_RECEIPTS - 1) % MAX_RECEIPTS];
        assert_eq!(tx, rec.tx_id);
        assert_eq!(48, rec.target().len());
        assert_eq!(48, rec.dna().len());
        assert_eq!(24, rec.origin().len());
        assert_eq!(80, rec.note().len());
        assert_eq!(320, rec.compiler_log().len());
        assert!(empty.verify_chain());
        // optional JSONL path is derived from the cache file's directory
        let root = std::env::temp_dir().join(format!("tf-receipts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cache = root.join("cache.bin");
        let cache_text = cache.to_string_lossy().into_owned();
        let mut disk = Ledger::default();
        disk.set_path_from_cache(Some(&cache_text));
        assert_eq!(
            Some(format!("{}/receipts.jsonl", root.display())),
            disk.jsonl_path
        );
        disk.append(EntryInput {
            target_name: "disk",
            ..EntryInput::default()
        });
        let text = std::fs::read_to_string(root.join("receipts.jsonl")).unwrap();
        assert!(text.contains("\"target\":\"disk\""));
        assert!(text.ends_with('\n'));
        let _ = std::fs::remove_dir_all(&root);
    }
}

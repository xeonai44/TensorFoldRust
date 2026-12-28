//! Synchronous Open-Kernel transaction coordinator: ~150ms custom Metal 4
//! install, <1ms journal undo, witness checks.
//!
//! Host subset of `zig/src/core/myelin/tx.zig` (526 lines): pending
//! transaction records, `TxBridge` open-target table, lock-free open-kernel
//! observe/dispatch registration and counters, open-target reset and source
//! JSON, shape/open lookups, compile-failure receipts, elapsed-time helper,
//! matmul journal entry capture and witness counter flushing. GPU compile,
//! install/uninstall execution and device journal rollback stay runtime gaps.

use super::exact;
use super::genome::{Genome, ShapeKey};
use super::open_kernels::{
    LaunchSpec, MAX_OPEN_KERNELS, OpenKey, OpenKind, OpenTarget,
};
use super::policy::write_json_string;
use super::receipts::{self, Action, EntryInput, TargetKind};
use super::sandbox::{InstallResult, JournalEntry, JournalStack, UninstallResult};
use super::state::{now_ms, State};
use std::sync::atomic::Ordering;

/// `tx.zig:14  pub const PendingKind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum PendingKind {
    #[default]
    Matmul = 0,
    OpenKernel = 1,
}

/// `tx.zig:16  pub const PendingInstall` host fields (compiled projection/open
/// result handles omitted).
#[derive(Clone, Debug)]
pub struct PendingInstall {
    pub seq: u64,
    pub kind: PendingKind,
    pub target_id: u32,
    pub spec_force: bool,
    pub label_buf: [u8; 48],
    pub label_len: u8,
    pub t0_ns: i128,
}

impl Default for PendingInstall {
    fn default() -> PendingInstall {
        PendingInstall {
            seq: 0,
            kind: PendingKind::Matmul,
            target_id: 0,
            spec_force: false,
            label_buf: [0; 48],
            label_len: 0,
            t0_ns: 0,
        }
    }
}

impl PendingInstall {
    /// `tx.zig:27  pub fn label`.
    #[must_use]
    pub fn label(&self) -> &[u8] {
        if usize::from(self.label_len) > 0 {
            &self.label_buf[..usize::from(self.label_len).min(self.label_buf.len())]
        } else {
            b"CUSTOM"
        }
    }
}

/// `tx.zig:45  pub const PendingUninstall`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PendingUninstall {
    pub seq: u64,
    pub kind: PendingKind,
    pub target_id: u32,
    pub t0_ns: i128,
}

/// `tx.zig:52  pub const TxBridge` host state (no Io.Mutex/Condition; open
/// targets stored in a Vec capacity-capped at `MAX_OPEN_KERNELS`).
#[derive(Default)]
pub struct TxBridge {
    pub next_seq: u64,
    pub done_install_seq: u64,
    pub done_uninstall_seq: u64,
    pub pending_install: Option<PendingInstall>,
    pub pending_uninstall: Option<PendingUninstall>,
    pub last_install: InstallResult,
    pub last_uninstall: UninstallResult,
    pub open_targets: Vec<OpenTarget>,
    pub open_count: usize,
    /// Engine-thread-only mirror of open_count for zero-mutex hot-path dispatch.
    pub engine_open_count: usize,
}

impl TxBridge {
    #[must_use]
    pub fn new() -> TxBridge {
        TxBridge {
            next_seq: 1,
            ..TxBridge::default()
        }
    }

    /// `tx.zig:68  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.pending_install = None;
        self.pending_uninstall = None;
        let n = self.open_count.min(self.open_targets.len());
        for ot in &mut self.open_targets[..n] {
            ot.deinit();
        }
        self.open_targets.clear();
        self.open_count = 0;
        self.engine_open_count = 0;
    }

    /// `tx.zig:77  pub fn hasPending`.
    #[must_use]
    pub fn has_pending(&self) -> bool {
        self.pending_install.is_some() || self.pending_uninstall.is_some()
    }

    /// `tx.zig:83  pub fn resetOpenTargets`.
    pub fn reset_open_targets(&mut self) {
        let n = self.open_count.min(self.open_targets.len());
        for ot in &mut self.open_targets[..n] {
            ot.evolved = false;
            ot.active_launch = LaunchSpec::new();
            ot.journal.clear();
            ot.active_source = None;
            ot.active_sha256 = ot.base_sha256;
            ot.active_us = ot.baseline_us;
            ot.active_tgem = ot.base_tgem;
            ot.active_occ = ot.base_occ;
            ot.gain_pct = 0.0;
            ot.custom = false;
            ot.label_len = 0;
            ot.tx_id = 0;
            ot.witness_calls.store(0, Ordering::Relaxed);
        }
    }
}

/// Host dispatch choice returned by `observe_and_dispatch_open` in place of
/// `OpenDispatch { pipe, launch }` (no Metal pipeline handles).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchChoice {
    /// True when the caller should run its baseline pipeline.
    pub baseline: bool,
    /// True when an evolved target's pipeline would be used.
    pub evolved: bool,
    pub launch: LaunchSpec,
}

impl Default for DispatchChoice {
    fn default() -> DispatchChoice {
        DispatchChoice {
            baseline: true,
            evolved: false,
            launch: LaunchSpec::new(),
        }
    }
}

fn baseline_choice() -> DispatchChoice {
    DispatchChoice::default()
}

/// Lock-free hot-path Open-Kernel dispatch (registers only on first sight of
/// a new key) (`tx.zig:108  pub fn observeAndDispatchOpen`; baseline OCC/TGEM
/// are supplied by the caller in place of pipeline queries).
#[allow(clippy::too_many_arguments, reason = "mirrors upstream observeAndDispatchOpen")]
pub fn observe_and_dispatch_open(
    tx: &mut TxBridge,
    mode: super::state::Mode,
    kind: OpenKind,
    k: u32,
    n: u32,
    xs: bool,
    source_text: &str,
    baseline_occ: u32,
    baseline_tgem: u32,
    rows: u32,
) -> DispatchChoice {
    if !exact::open_serves(rows) {
        return baseline_choice();
    }
    let key = OpenKey { kind, k, n, xs };
    let engine_n = tx.engine_open_count.min(tx.open_targets.len());
    for ot in &mut tx.open_targets[..engine_n] {
        if ot.key != key {
            continue;
        }
        ot.calls.fetch_add(1, Ordering::Relaxed);
        if mode == super::state::Mode::Baseline {
            return baseline_choice();
        }
        if ot.evolved {
            ot.witness_calls.fetch_add(1, Ordering::Relaxed);
            return DispatchChoice {
                baseline: false,
                evolved: true,
                launch: ot.active_launch,
            };
        }
        return baseline_choice();
    }
    if tx.open_targets.len() < MAX_OPEN_KERNELS {
        let idx = tx.open_targets.len();
        let sha = receipts::sha256_hex(source_text.as_bytes());
        tx.open_targets.push(OpenTarget {
            id: (idx + 1) as u32,
            key,
            has_baseline: true,
            baseline_source: Some(source_text.to_owned()),
            base_sha256: sha,
            active_sha256: sha,
            calls: std::sync::atomic::AtomicU64::new(1),
            base_tgem: baseline_tgem,
            active_tgem: baseline_tgem,
            base_occ: baseline_occ,
            active_occ: baseline_occ,
            ..OpenTarget::default()
        });
        tx.open_count = idx + 1;
        tx.engine_open_count = idx + 1;
    }
    baseline_choice()
}

/// Lock-free engine-thread check whether `(kind, k, n, xs)` is already
/// registered (`tx.zig:157  pub fn hasOpenTarget`).
#[must_use]
pub fn has_open_target(tx: &TxBridge, kind: OpenKind, k: u32, n: u32, xs: bool) -> bool {
    let key = OpenKey { kind, k, n, xs };
    let n_targets = tx.engine_open_count.min(tx.open_targets.len());
    tx.open_targets[..n_targets]
        .iter()
        .any(|ot| ot.key == key)
}

/// Returns the active or baseline Metal 4 source JSON for a non-matmul Open
/// Kernel target (`tx.zig:334  pub fn sourceOpenJson`).
#[must_use]
pub fn source_open_json(tx: &TxBridge, open_id: u32) -> Option<String> {
    let n_open = tx.open_count.min(tx.open_targets.len());
    let ot = tx.open_targets[..n_open].iter().find(|ot| ot.id == open_id)?;
    let wcalls = ot.witness_calls.load(Ordering::Relaxed);
    let mut o = format!(
        "{{\"id\":{},\"target_kind\":\"open\",\"role\":\"{}\",\"entry\":\"{}\",\"k\":{},\"n\":{},\"xs\":{},\"dna\":",
        ot.id,
        ot.key.kind.name(),
        ot.key.kind.entry_name(),
        ot.key.k,
        ot.key.n,
        ot.key.xs
    );
    write_json_string(&mut o, ot.label());
    o.push_str(&format!(
        ",\"code_sha256\":\"{}\",\"custom\":{},\"evolved\":{},\"witness_calls\":{},\"journal_depth\":{},\"baseline_us\":{:.2},\"active_us\":{:.2},\"base_occ\":{},\"active_occ\":{},\"base_tgem\":{},\"active_tgem\":{},\"launch_tg\":[{},{},{}],\"launch_tgem\":{},\"bit_exact\":{},\"gain_pct\":{:.2},\"lineage\":[],\"source\":",
        String::from_utf8_lossy(&ot.active_sha256),
        ot.custom,
        ot.evolved,
        wcalls,
        ot.journal.len(),
        ot.baseline_us,
        ot.active_us,
        ot.base_occ,
        ot.active_occ,
        ot.base_tgem,
        ot.active_tgem,
        ot.active_launch.tg_x,
        ot.active_launch.tg_y,
        ot.active_launch.tg_z,
        ot.active_launch.tgem_bytes,
        ot.bit_exact,
        ot.gain_pct
    ));
    let src = ot
        .active_source
        .as_deref()
        .or(ot.baseline_source.as_deref())
        .unwrap_or("// Open kernel source unavailable\n");
    write_json_string(&mut o, src.as_bytes());
    o.push('}');
    Some(o)
}

/// Shape lookup view (`tx.zig:449  fn lookupShapeInfo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeLookup {
    pub key: ShapeKey,
    pub base_genome: Genome,
    pub role_buf: [u8; 24],
    pub role_len: u8,
}

impl ShapeLookup {
    #[must_use]
    pub fn role(&self) -> &[u8] {
        &self.role_buf[..usize::from(self.role_len).min(self.role_buf.len())]
    }
}

/// `tx.zig:449  fn lookupShapeInfo`.
#[must_use]
pub fn lookup_shape_info(state: &State, shape_id: u32) -> Option<ShapeLookup> {
    if shape_id == 0 {
        return None;
    }
    let idx = (shape_id - 1) as usize;
    if idx >= state.shape_count {
        return None;
    }
    let s = &state.shapes[idx];
    Some(ShapeLookup {
        key: s.key,
        base_genome: s.baseline_genome,
        role_buf: s.role_buf,
        role_len: s.role_len,
    })
}

/// `tx.zig:459  fn lookupOpenInfo`.
#[must_use]
pub fn lookup_open_info(tx: &TxBridge, open_id: u32) -> Option<OpenKind> {
    if open_id == 0 {
        return None;
    }
    let n_open = tx.open_count.min(tx.open_targets.len());
    tx.open_targets[..n_open]
        .iter()
        .find(|ot| ot.id == open_id)
        .map(|ot| ot.key.kind)
}

/// `tx.zig:467  fn recordCompileFail`.
#[allow(clippy::too_many_arguments, reason = "mirrors upstream recordCompileFail")]
pub fn record_compile_fail(
    state: &mut State,
    kind: TargetKind,
    tid: u32,
    tname: &str,
    lbl: &str,
    sha: [u8; 64],
    cms: f64,
    log: &str,
) -> u64 {
    state.ledger.append(EntryInput {
        ts_ms: now_ms(),
        action: Action::CompileFail,
        target_kind: kind,
        target_id: tid,
        target_name: tname,
        origin: "custom",
        dna: lbl,
        code_sha256: sha,
        compile_ms: cms,
        bit_exact: false,
        compiler_log: log,
        note: "Fail-closed Metal 4 compiler rejection",
        ..EntryInput::default()
    })
}

/// Nanoseconds from the host wall clock for `elapsed_ms`
/// (`tx.zig:486  pub fn elapsedMs` uses the awake monotonic clock).
#[must_use]
pub fn awake_ns() -> i128 {
    use std::time::{SystemTime, UNIX_EPOCH};
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i128,
        Err(_) => 0,
    }
}

/// `tx.zig:486  pub fn elapsedMs`.
#[must_use]
pub fn elapsed_ms(t0_ns: i128) -> f64 {
    (awake_ns() - t0_ns).max(0) as f64 / 1e6
}

/// Pushes a matmul slot's current active pipeline metadata onto its <1ms
/// zero-recompile journal stack (`tx.zig:491  pub fn pushMatmulJournal`;
/// device projection handle omitted; the shape's `active_source` moves into
/// the journal entry as upstream nulls it).
pub fn push_matmul_journal(
    state: &mut State,
    stack: &mut JournalStack,
    shape_idx: usize,
) -> bool {
    if shape_idx >= state.shape_count {
        return false;
    }
    let rec = &mut state.shapes[shape_idx];
    let dna = if rec.custom && rec.custom_label_len > 0 {
        rec.custom_label().to_vec()
    } else {
        rec.active_genome.format_dna().into_bytes()
    };
    let mut entry = JournalEntry {
        genome: rec.active_genome,
        source: rec.active_source.take(),
        code_sha256: rec.code_sha256,
        tx_id: rec.tx_id,
        us: rec.active_us,
        gain_pct: rec.gain_pct,
        tgem_bytes: rec.active_tgem_bytes,
        max_threads: rec.active_max_threads,
        bit_exact: rec.bit_exact,
        custom: rec.custom,
        ..JournalEntry::new()
    };
    let n = dna.len().min(entry.dna_buf.len());
    entry.dna_buf[..n].copy_from_slice(&dna[..n]);
    entry.dna_len = n as u8;
    stack.push(entry);
    true
}

/// Syncs live atomic execution-witness counters from engine slots into
/// telemetry state before JSON rendering (`tx.zig:517  pub fn flushWitnessCounts`;
/// slots are `(shape_idx, witness_calls, journal_len)` triples standing in for
/// engine-slot handles).
pub fn flush_witness_counts(state: &mut State, slots: &[(usize, u64, u32)]) {
    for &(shape_idx, witness_calls, journal_len) in slots {
        if shape_idx < state.shape_count {
            state.shapes[shape_idx].witness_calls = witness_calls;
            state.shapes[shape_idx].journal_depth = journal_len;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::myelin::genome::Phase;
    use crate::myelin::sandbox::JournalStack;
    use crate::myelin::state::{Mode, ShapeState};

    /// Port-added: pending tx flags, open-kernel registration/dispatch counters,
    /// baseline-mode and evolved dispatch choices, reset, lookups, source JSON
    /// and compile-fail receipts.
    #[test]
    fn tx_open_dispatch_registration_choices_reset_and_source_json() {
        let mut tx = TxBridge::new();
        assert!(!tx.has_pending());
        tx.pending_install = Some(PendingInstall {
            kind: PendingKind::OpenKernel,
            target_id: 4,
            ..PendingInstall::default()
        });
        assert!(tx.has_pending());
        assert_eq!(b"CUSTOM", tx.pending_install.as_ref().unwrap().label());
        {
            let p = tx.pending_install.as_mut().unwrap();
            p.label_buf[..3].copy_from_slice(b"MYL");
            p.label_len = 3;
            assert_eq!(b"MYL", p.label());
        }
        tx.pending_install = None;
        tx.pending_uninstall = Some(PendingUninstall {
            kind: PendingKind::OpenKernel,
            target_id: 2,
            ..PendingUninstall::default()
        });
        assert!(tx.has_pending());
        tx.pending_uninstall = None;

        // rows > 1 are not served by a one-row-checked open kernel
        let c = observe_and_dispatch_open(
            &mut tx, Mode::Myelin, OpenKind::AttnRope, 64, 128, false, "src", 128, 4096, 2,
        );
        assert!(c.baseline);
        assert_eq!(0, tx.open_count);
        assert!(!has_open_target(&tx, OpenKind::AttnRope, 64, 128, false));

        // first registration returns baseline and stores source/hash/occ/tgem
        let c = observe_and_dispatch_open(
            &mut tx, Mode::Myelin, OpenKind::AttnRope, 64, 128, false, "kernel void k() {}", 128, 4096, 1,
        );
        assert!(c.baseline);
        assert_eq!(1, tx.open_count);
        assert_eq!(1, tx.engine_open_count);
        assert!(has_open_target(&tx, OpenKind::AttnRope, 64, 128, false));
        assert!(!has_open_target(&tx, OpenKind::AttnRope, 64, 128, true));
        let ot = &tx.open_targets[0];
        assert_eq!(1, ot.id);
        assert_eq!("attn_rope", ot.key.kind.name());
        assert!(ot.has_baseline);
        assert_eq!(Some("kernel void k() {}"), ot.baseline_source.as_deref());
        assert_eq!(128, ot.base_occ);
        assert_eq!(4096, ot.base_tgem);
        assert_eq!(1, ot.calls.load(Ordering::Relaxed));
        assert_eq!(
            receipts::sha256_hex(b"kernel void k() {}"),
            ot.base_sha256
        );

        // baseline mode increments calls but never serves evolved or witnesses
        tx.open_targets[0].evolved = true;
        tx.open_targets[0].active_source = Some("evolved src".to_owned());
        tx.open_targets[0].active_launch = LaunchSpec {
            has_tg: true,
            tg_x: 32,
            tg_y: 2,
            tg_z: 1,
            tgem_bytes: 256,
        };
        tx.open_targets[0].active_us = 10.5;
        tx.open_targets[0].gain_pct = 12.5;
        tx.open_targets[0].custom = true;
        tx.open_targets[0].label_buf[..3].copy_from_slice(b"NEW");
        tx.open_targets[0].label_len = 3;
        let c = observe_and_dispatch_open(
            &mut tx, Mode::Baseline, OpenKind::AttnRope, 64, 128, false, "src", 128, 4096, 1,
        );
        assert!(c.baseline);
        assert_eq!(0, tx.open_targets[0].witness_calls.load(Ordering::Relaxed));
        assert_eq!(2, tx.open_targets[0].calls.load(Ordering::Relaxed));

        // myelin mode with evolved target serves it and counts witnesses
        let c = observe_and_dispatch_open(
            &mut tx, Mode::Myelin, OpenKind::AttnRope, 64, 128, false, "src", 128, 4096, 1,
        );
        assert!(!c.baseline);
        assert!(c.evolved);
        assert_eq!(32, c.launch.tg_x);
        assert_eq!(2, c.launch.tg_y);
        assert_eq!(256, c.launch.tgem_bytes);
        assert_eq!(1, tx.open_targets[0].witness_calls.load(Ordering::Relaxed));
        assert_eq!(3, tx.open_targets[0].calls.load(Ordering::Relaxed));

        // source JSON carries evolved metadata, label and source
        assert_eq!(None, source_open_json(&tx, 99));
        let js = source_open_json(&tx, 1).unwrap();
        let v: serde_json::Value = serde_json::from_str(&js).unwrap();
        assert_eq!(1, v["id"]);
        assert_eq!("open", v["target_kind"]);
        assert_eq!("attn_rope", v["role"]);
        assert_eq!("q27_rope", v["entry"]);
        assert_eq!(64, v["k"]);
        assert_eq!(128, v["n"]);
        assert_eq!(false, v["xs"]);
        assert_eq!("NEW", v["dna"]);
        assert_eq!(true, v["evolved"]);
        assert_eq!(true, v["custom"]);
        assert_eq!(1, v["witness_calls"]);
        assert_eq!(2, v["launch_tg"][1]);
        assert_eq!(256, v["launch_tgem"]);
        assert_eq!(12.5, v["gain_pct"]);
        assert_eq!("evolved src", v["source"]);
        assert_eq!(Some(OpenKind::AttnRope), lookup_open_info(&tx, 1));
        assert_eq!(None, lookup_open_info(&tx, 0));
        assert_eq!(None, lookup_open_info(&tx, 2));

        // reset restores baseline fields and clears source/journal/witness
        tx.open_targets[0].base_sha256 = [b'a'; 64];
        tx.open_targets[0].baseline_us = 12.0;
        tx.open_targets[0].active_us = 10.5;
        tx.open_targets[0].base_occ = 128;
        tx.open_targets[0].active_occ = 64;
        tx.open_targets[0].base_tgem = 4096;
        tx.open_targets[0].active_tgem = 8192;
        tx.open_targets[0].tx_id = 5;
        tx.reset_open_targets();
        let ot = &tx.open_targets[0];
        assert!(!ot.evolved);
        assert_eq!(LaunchSpec::new(), ot.active_launch);
        assert!(ot.journal.is_empty());
        assert_eq!(None, ot.active_source);
        assert_eq!([b'a'; 64], ot.active_sha256);
        assert_eq!(12.0, ot.active_us);
        assert_eq!(128, ot.active_occ);
        assert_eq!(4096, ot.active_tgem);
        assert_eq!(0.0, ot.gain_pct);
        assert!(!ot.custom);
        assert_eq!(0, ot.label_len);
        assert_eq!(0, tx.open_targets[0].tx_id);
        assert_eq!(0, ot.witness_calls.load(Ordering::Relaxed));
        tx.deinit();
        assert_eq!(0, tx.open_count);
        assert_eq!(0, tx.engine_open_count);
        assert!(tx.open_targets.is_empty());
    }

    /// Port-added: shape lookup, compile-fail receipts, elapsed helper,
    /// matmul journal capture (custom label and genome DNA) and witness flush.
    #[test]
    fn tx_lookup_compile_fail_journal_and_witness() {
        let mut st = State::new("chip", "model", true, None);
        let key = ShapeKey {
            n: 100_000,
            k: 4096,
            bits: 4,
            group: 64,
            phase: Phase::Decode,
            ..ShapeKey::default()
        };
        st.find_or_add_locked(key, 4, false).unwrap();
        let info = lookup_shape_info(&st, 1).unwrap();
        assert_eq!(key, info.key);
        assert_eq!(st.shapes[0].baseline_genome, info.base_genome);
        assert_eq!(b"lm_head", info.role());
        assert_eq!(None, lookup_shape_info(&st, 0));
        assert_eq!(None, lookup_shape_info(&st, 2));

        let sha = receipts::sha256_hex(b"bad source");
        let tx = record_compile_fail(
            &mut st,
            TargetKind::Matmul,
            1,
            "lm_head",
            "CUSTOM",
            sha,
            12.5,
            "Metal compiler rejected source",
        );
        assert_eq!(1, tx);
        assert_eq!(1, st.ledger.count);
        let rec = &st.ledger.items[0];
        assert_eq!(Action::CompileFail, rec.action);
        assert_eq!(TargetKind::Matmul, rec.target_kind);
        assert_eq!(b"custom", rec.origin());
        assert_eq!(b"CUSTOM", rec.dna());
        assert_eq!("Metal compiler rejected source", String::from_utf8_lossy(rec.compiler_log()));
        assert_eq!("Fail-closed Metal 4 compiler rejection", String::from_utf8_lossy(rec.note()));
        assert!(!rec.bit_exact);
        assert!(st.ledger.verify_chain());
        let t0 = awake_ns();
        assert!(elapsed_ms(t0) >= 0.0);

        // journal capture: active source moves into entry, metadata copied
        let mut g = st.shapes[0].active_genome;
        g.tn = 2;
        g.inline_sums = true;
        st.shapes[0].active_genome = g;
        st.shapes[0].active_source = Some("custom src".to_owned());
        st.shapes[0].code_sha256 = [b'e'; 64];
        st.shapes[0].tx_id = 7;
        st.shapes[0].active_us = 8.5;
        st.shapes[0].gain_pct = 15.0;
        st.shapes[0].active_tgem_bytes = 8192;
        st.shapes[0].active_max_threads = 64;
        st.shapes[0].bit_exact = false;
        st.shapes[0].journal_depth = 0;
        st.shapes[0].custom = true;
        st.shapes[0].custom_label_buf[..3].copy_from_slice(b"CUS");
        st.shapes[0].custom_label_len = 3;
        st.shapes[0].state = ShapeState::Evolved;
        let mut stack = JournalStack::default();
        assert!(!push_matmul_journal(&mut st, &mut stack, 9));
        assert!(push_matmul_journal(&mut st, &mut stack, 0));
        assert_eq!(1, stack.len);
        let e = &stack.items[0];
        assert_eq!(g, e.genome);
        assert_eq!(Some("custom src"), e.source.as_deref());
        assert_eq!([b'e'; 64], e.code_sha256);
        assert_eq!(7, e.tx_id);
        assert_eq!(8.5, e.us);
        assert_eq!(15.0, e.gain_pct);
        assert_eq!(8192, e.tgem_bytes);
        assert_eq!(64, e.max_threads);
        assert!(!e.bit_exact);
        assert!(e.custom);
        assert_eq!(b"CUS", e.dna());
        assert_eq!(None, st.shapes[0].active_source);
        // second push with custom off uses genome DNA
        st.shapes[0].custom = false;
        assert!(push_matmul_journal(&mut st, &mut stack, 0));
        assert_eq!(2, stack.len);
        assert_eq!(g.format_dna().as_bytes(), stack.items[1].dna());
        assert_eq!(None, stack.items[1].source);

        // witness flush only updates existing shape indices
        flush_witness_counts(&mut st, &[(0, 42, 3), (9, 99, 9)]);
        assert_eq!(42, st.shapes[0].witness_calls);
        assert_eq!(3, st.shapes[0].journal_depth);
    }
}

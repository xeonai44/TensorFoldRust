//! Background Myelin runtime host subset: off-thread compile/swap state,
//! cache restore, open-kernel dispatch, row accounting, commit tuner rounds,
//! telemetry/reset wrappers.
//!
//! Port of the host-observable parts of `zig/src/core/myelin/runtime.zig`
//! (598 lines): `Options`, host `EngineSlot`/`MyelinHost`, `init` cache and
//! checkpoint restore, `observeAndDispatch`/`observeAndDispatchOpen`,
//! `findOrRegisterSlot`/`syncOneSlot`/`flushSlotCounts`, `beginRound`/
//! `endRound` speed + commit tuner + policy events/cache save, `commitEvery`,
//! `hasEngineWork`, `renderStatusJson`/`sourceOpenJson`/`receiptsJson`/
//! `requestProfile`/`graphJson`/`inspectGraphDirJson`/`exportPckgJson`, and
//! host reset. Metal compilation, background compile/swap thread, residency
//! and kernel execution stay device gaps.

use super::block_graph::build_from_checkpoint;
use super::explore;
use super::genome::{CacheEntry, ShapeKey};
use super::hive;
use super::json;
use super::open_kernels::OpenKind;
use super::policy::{self, COMMIT_CANDIDATES, CommitTuner};
use super::sandbox::JournalStack;
use super::state::{EventKind, ShapeState, State, MAX_SHAPES};
use super::tx::{self, DispatchChoice, TxBridge};
use super::widen::{self, EngineSlotHost, HostProjection};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// `runtime.zig:24  const allow_sk` — exact only: the search never changes
/// split-K.
pub const ALLOW_SK: bool = false;

/// `runtime.zig:28  pub const Options` (wake callback omitted).
#[derive(Clone, Debug, Default)]
pub struct Options {
    pub chip_name: String,
    pub model_name: String,
    pub model_dir: String,
    pub cache_path: Option<String>,
}

/// `runtime.zig:38  pub const EngineSlot` host view (journal + sync counters
/// alongside the widen row-rule state).
#[derive(Clone, Debug)]
pub struct EngineSlot {
    pub host: EngineSlotHost,
    pub journal: JournalStack,
    pub synced_calls: u64,
    pub last_rows: u32,
}

impl Default for EngineSlot {
    fn default() -> EngineSlot {
        EngineSlot {
            host: EngineSlotHost::default(),
            journal: JournalStack::default(),
            synced_calls: 0,
            last_rows: 1,
        }
    }
}

/// `runtime.zig:61  pub const Myelin` host state.
pub struct MyelinHost {
    pub state: Box<State>,
    pub slots: Vec<EngineSlot>,
    pub tuner: CommitTuner,
    pub decode_round_ticks: u64,
    pub round_start_ns: i64,
    pub last_infer_ns: i64,
    pub last_forage_ns: i64,
    pub cached_entries: Vec<CacheEntry>,
    pub cached_count: usize,
    pub cached_tried: Vec<bool>,
    pub stopping: AtomicBool,
    pub force_step: AtomicBool,
    pub reset_pending: AtomicBool,
    pub reset_clear_disk: AtomicBool,
    pub rollback_shape_id: AtomicU32,
    pub tx: TxBridge,
}

impl MyelinHost {
    /// `runtime.zig:91  pub fn init` (host view over `State`, block graph,
    /// cache restore and restored-policy event).
    #[must_use]
    pub fn new(opts: &Options) -> MyelinHost {
        let mut state = State::new(
            &opts.chip_name,
            &opts.model_name,
            ALLOW_SK,
            opts.cache_path.clone(),
        );
        if !opts.model_dir.is_empty() {
            if let Ok(graph) = build_from_checkpoint(&opts.model_dir) {
                state.block_graph = graph;
            }
        }
        let mut host = MyelinHost {
            state: Box::new(state),
            slots: Vec::new(),
            tuner: CommitTuner::default(),
            decode_round_ticks: 0,
            round_start_ns: 0,
            last_infer_ns: 0,
            last_forage_ns: 0,
            cached_entries: Vec::new(),
            cached_count: 0,
            cached_tried: vec![false; MAX_SHAPES],
            stopping: AtomicBool::new(false),
            force_step: AtomicBool::new(false),
            reset_pending: AtomicBool::new(false),
            reset_clear_disk: AtomicBool::new(false),
            rollback_shape_id: AtomicU32::new(0),
            tx: TxBridge::new(),
        };
        let mut entries = vec![
            CacheEntry {
                key: ShapeKey::default(),
                genome: Default::default(),
                baseline_us: 0.0,
                evolved_us: 0.0,
                gain_pct: 0.0,
                bit_exact: false,
            };
            MAX_SHAPES
        ];
        let (count, cached_pol) = host.state.load_cache(&mut entries);
        entries.truncate(count);
        host.cached_entries = entries;
        host.cached_count = count;
        if let Some(p) = cached_pol {
            host.tuner.active_every = p.commit_every;
            host.tuner.done = true;
            host.state.policy.commit_every = p.commit_every;
            host.state.policy.commit_gain_pct = p.gain_pct;
            host.state.policy.commit_tested = COMMIT_CANDIDATES.len() as u32;
            let msg = format!(
                "Restored cached commit_every={} (+{:.1}% decode wall)",
                p.commit_every, p.gain_pct
            );
            host.state.push_event_locked(
                EventKind::Cached,
                0,
                b"policy",
                b"CACHED",
                0.0,
                0.0,
                0.0,
                p.gain_pct,
                true,
                msg.as_bytes(),
            );
        }
        host
    }

    /// `runtime.zig:125  pub fn deinit` host teardown (device residency and
    /// background thread omitted).
    pub fn deinit(&mut self) {
        self.stopping.store(true, Ordering::Release);
        for slot in &mut self.slots {
            slot.journal.clear();
            slot.host.evolved = None;
        }
        self.tx.deinit();
        self.state.deinit();
    }

    fn find_or_register_slot(
        &mut self,
        key: ShapeKey,
        rows: u32,
        long_prompt: bool,
        baseline: HostProjection,
    ) -> Option<usize> {
        if let Some(i) = self.slots.iter().position(|sl| sl.host.key == key) {
            let sl = &mut self.slots[i];
            sl.host.local_calls += 1;
            sl.last_rows = if key.phase == super::genome::Phase::Prefill {
                sl.last_rows.max(rows)
            } else {
                rows
            };
            let sync = sl.host.local_calls.saturating_sub(sl.synced_calls) >= 32;
            let last_rows = sl.last_rows;
            if sync {
                self.sync_one_slot(i, last_rows);
            }
            return Some(i);
        }
        let (shape_idx, _is_new) = self.state.find_or_add_locked(key, rows, long_prompt)?;
        if self.slots.len() >= MAX_SHAPES {
            return None;
        }
        self.slots.push(EngineSlot {
            host: EngineSlotHost {
                key,
                shape_idx,
                baseline,
                has_baseline: true,
                local_calls: 1,
                ..EngineSlotHost::default()
            },
            journal: JournalStack::default(),
            synced_calls: 1,
            last_rows: rows,
        });
        Some(self.slots.len() - 1)
    }

    /// Records a weight read on the engine thread and returns the active
    /// (myelinated or baseline) projection (`runtime.zig:142
    /// pub fn observeAndDispatch` host projection view; `WeightPools`
    /// registration is omitted as a device/bench gap).
    pub fn observe_and_dispatch(
        &mut self,
        key: ShapeKey,
        rows: u32,
        long_prompt: bool,
        baseline: HostProjection,
    ) -> HostProjection {
        let Some(i) = self.find_or_register_slot(key, rows, long_prompt, baseline) else {
            return baseline;
        };
        let main_only = self.state.current_mode() == super::state::Mode::Baseline;
        widen::serve(&mut self.slots[i].host, rows, &baseline, main_only)
    }

    /// `runtime.zig:150  pub fn observeAndDispatchOpen`.
    #[allow(clippy::too_many_arguments, reason = "mirrors upstream observeAndDispatchOpen signature")]
    pub fn observe_and_dispatch_open(
        &mut self,
        kind: OpenKind,
        k: u32,
        n: u32,
        xs: bool,
        src: &str,
        baseline_occ: u32,
        baseline_tgem: u32,
        rows: u32,
    ) -> DispatchChoice {
        tx::observe_and_dispatch_open(
            &mut self.tx,
            self.state.current_mode(),
            kind,
            k,
            n,
            xs,
            src,
            baseline_occ,
            baseline_tgem,
            rows,
        )
    }

    /// `runtime.zig:156  pub fn renderStatusJson`.
    #[must_use]
    pub fn render_status_json(&mut self) -> String {
        self.flush_witness_counts();
        let n = self.tx.open_count.min(self.tx.open_targets.len());
        json::render_status_json_with_open(&self.state, &self.tx.open_targets[..n])
    }

    /// `runtime.zig:207  pub fn sourceOpenJson`.
    #[must_use]
    pub fn source_open_json(&self, open_id: u32) -> Option<String> {
        tx::source_open_json(&self.tx, open_id)
    }

    /// `runtime.zig:211  pub fn receiptsJson`.
    #[must_use]
    pub fn receipts_json(&self) -> String {
        self.state.ledger.render_json()
    }

    /// `runtime.zig:217  pub fn requestProfile`.
    pub fn request_profile(&self) {
        self.state.profile_requested.store(true, Ordering::Release);
    }

    /// `runtime.zig:221  pub fn graphJson`.
    #[must_use]
    pub fn graph_json(&self) -> String {
        hive::graph_json(&self.state)
    }

    /// `runtime.zig:224  pub fn inspectGraphDirJson`.
    #[must_use]
    pub fn inspect_graph_dir_json(&self, dir: &str) -> String {
        hive::inspect_graph_dir_json(&self.state, dir)
    }

    /// `runtime.zig:230  pub fn exportPckgJson`.
    #[must_use]
    pub fn export_pckg_json(&self, shape_id: u32, open_id: u32) -> Option<String> {
        hive::export_pckg_json(&self.state, &self.tx, shape_id, open_id)
    }

    /// `runtime.zig:235  pub fn commitEvery`.
    #[must_use]
    pub fn commit_every(&self) -> u32 {
        if self.state.current_mode() == super::state::Mode::Baseline {
            return 4;
        }
        self.tuner.current()
    }

    /// `runtime.zig:240  pub fn beginRound`.
    pub fn begin_round(&mut self, now_ns: i64) -> u32 {
        self.round_start_ns = now_ns;
        self.last_infer_ns = now_ns;
        self.commit_every()
    }

    /// `runtime.zig:247  pub fn endRound` (host nanosecond clock and host
    /// `CommitTuner`/policy event/cache save).
    pub fn end_round(&mut self, rows: u32, is_prompt: bool, gpu_s: f64, now_ns: i64) {
        let _ = gpu_s;
        self.last_infer_ns = now_ns;
        let wall_ns = (now_ns - self.round_start_ns).max(0);
        if wall_ns <= 0 || rows == 0 {
            return;
        }
        let tps = f64::from(rows) / (wall_ns as f64 / 1e9);
        if is_prompt {
            self.state.record_speed(0.0, tps);
            return;
        }
        self.decode_round_ticks += 1;
        if self.decode_round_ticks <= 2 || self.decode_round_ticks % 2 == 0 {
            self.state.record_speed(tps, 0.0);
        }
        if rows == 1
            && self.state.current_mode() == super::state::Mode::Myelin
            && !self.tuner.done
        {
            let mut gain = 0.0f64;
            if self.tuner.record(wall_ns as f64, &mut gain) {
                let chosen = self.tuner.active_every;
                self.state.policy.commit_every = chosen;
                self.state.policy.commit_gain_pct = gain;
                self.state.policy.commit_tested = COMMIT_CANDIDATES.len() as u32;
                let dna = format!("CB={chosen}");
                let msg = if chosen != 4 {
                    format!(
                        "Auto-tuned command buffer cadence: commit_every 4 -> {chosen} (+{gain:.1}% decode wall, 0-ULP)"
                    )
                } else {
                    "Verified command buffer cadence: commit_every=4 optimal on this workload"
                        .to_owned()
                };
                self.state.push_event_locked(
                    EventKind::Policy,
                    0,
                    b"decode_policy",
                    dna.as_bytes(),
                    0.0,
                    0.0,
                    0.0,
                    gain,
                    true,
                    msg.as_bytes(),
                );
                self.state.save_cache_locked();
            }
        }
    }

    /// `runtime.zig:285  pub fn hasEngineWork` (host pending/reset/rollback
    /// flags and widen due scan; ready-slot queue is a device gap).
    #[must_use]
    pub fn has_engine_work(&self, now_ns: i64) -> bool {
        if self.reset_pending.load(Ordering::Acquire)
            || self.rollback_shape_id.load(Ordering::Acquire) > 0
            || self.tx.has_pending()
        {
            return true;
        }
        let hosts: Vec<EngineSlotHost> = self.slots.iter().map(|s| s.host.clone()).collect();
        widen::due_slots(self.last_infer_ns, now_ns, &hosts)
    }

    fn sync_one_slot(&mut self, slot_idx: usize, rows: u32) {
        let Some(slot) = self.slots.get_mut(slot_idx) else {
            return;
        };
        let delta = slot.host.local_calls.saturating_sub(slot.synced_calls);
        if delta == 0 {
            return;
        }
        slot.synced_calls = slot.host.local_calls;
        let shape_idx = slot.host.shape_idx;
        if shape_idx >= self.state.shape_count {
            return;
        }
        let sl = &self.slots[slot_idx].host;
        let s = &mut self.state.shapes[shape_idx];
        let prev_m1 = s.last_rows <= 1;
        s.calls += delta;
        s.total_rows += delta * u64::from(rows);
        s.last_rows = rows;
        widen::publish_locked(s, sl);
        s.space_size = explore::count_reachable(s.key, rows, ALLOW_SK);
        let regime_flip = s.key.phase == super::genome::Phase::Decode && (prev_m1 != (rows <= 1));
        if s.stage >= 3
            && (regime_flip
                || (s.bench_rows > 0
                    && policy::compute_rows(s.key, rows, sl.baseline.max_rows).bench_rows
                        >= s.bench_rows * 3))
        {
            s.stage = 1;
            s.cand_cursor = 0;
            s.transfer_cursor = 0;
            s.state = ShapeState::Discovered;
        }
    }

    fn flush_slot_counts(&mut self) {
        for i in 0..self.slots.len() {
            let (local, synced, rows) = (
                self.slots[i].host.local_calls,
                self.slots[i].synced_calls,
                self.slots[i].last_rows,
            );
            if local > synced {
                self.sync_one_slot(i, rows);
            }
        }
    }

    /// `runtime.zig:475  fn flushSlotCounts` (host helper exposed for tests).
    pub fn flush_counts(&mut self) {
        self.flush_slot_counts();
    }

    /// `runtime.zig:453  pub fn slotByShapeIdx`.
    #[must_use]
    pub fn slot_by_shape_idx(&self, shape_idx: usize) -> Option<&EngineSlot> {
        self.slots.iter().find(|sl| sl.host.shape_idx == shape_idx)
    }

    fn flush_witness_counts(&mut self) {
        let triples: Vec<(usize, u64, u32)> = self
            .slots
            .iter()
            .map(|sl| {
                (
                    sl.host.shape_idx,
                    sl.host.witness_calls,
                    sl.journal.len as u32,
                )
            })
            .collect();
        tx::flush_witness_counts(&mut self.state, &triples);
    }

    /// Host mirror of `applyResetOnEngineThread` (`runtime.zig:422`) minus the
    /// device ready-slot cleanup: clears slot journals/evolved variants and
    /// witnesses, resets open targets, tuner, cache-tried flags and state.
    pub fn reset_on_engine_thread(&mut self) {
        for slot in &mut self.slots {
            slot.journal.clear();
            slot.host.evolved = None;
            slot.host.witness_calls = 0;
        }
        self.tx.reset_open_targets();
        self.tuner.reset();
        let clear_disk = self.reset_clear_disk.swap(false, Ordering::AcqRel);
        if clear_disk {
            self.cached_count = 0;
        }
        self.cached_tried.fill(false);
        self.state.reset_locked(clear_disk);
    }

    /// Sets a slot's evolved projection and widen timing state for host tests
    /// and rollback flows (wraps `widen::install` on the slot's host view).
    pub fn install_slot_variant(
        &mut self,
        slot_idx: usize,
        projection: HostProjection,
        capacity: u32,
        fast: u8,
    ) {
        if let Some(slot) = self.slots.get_mut(slot_idx) {
            widen::install(&mut slot.host, projection, capacity, fast);
        }
    }

    /// Direct slot access for host tests and journal/flush helpers.
    pub fn slot_mut(&mut self, slot_idx: usize) -> Option<&mut EngineSlot> {
        self.slots.get_mut(slot_idx)
    }
}

impl Default for MyelinHost {
    fn default() -> MyelinHost {
        MyelinHost::new(&Options::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::myelin::exact;
    use crate::myelin::genome::{Genome, Phase};
    use crate::myelin::state::{Mode, now_ms};
    use serde_json::Value;

    fn key(n: u32, k: u32) -> ShapeKey {
        ShapeKey {
            n,
            k,
            bits: 4,
            group: 64,
            sk: 2,
            phase: Phase::Decode,
            ..ShapeKey::default()
        }
    }

    /// Port-added: init restores cached policy/entries, builds the block graph
    /// from model_dir and records the restored-policy event.
    #[test]
    fn host_init_restores_policy_cache_and_checkpoint_graph() {
        let root = std::env::temp_dir().join(format!("tf-rt-init-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            root.join("config.json"),
            r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":4096,"num_hidden_layers":32,"num_attention_heads":32}"#,
        )
        .unwrap();
        let cache = root.join("cache.v3");
        // one valid cache line for shape n=64,k=64 baseline.. use write_cache_line
        let ck = ShapeKey {
            n: 4096,
            k: 4096,
            bits: 4,
            group: 64,
            sk: 2,
            phase: Phase::Decode,
            ..ShapeKey::default()
        };
        let cg = Genome::baseline(false);
        let mut line = String::new();
        crate::myelin::genome::write_cache_line(
            &mut line,
            &CacheEntry {
                key: ck,
                genome: cg,
                baseline_us: 10.0,
                evolved_us: 8.0,
                gain_pct: 20.0,
                bit_exact: true,
            },
        )
        .unwrap();
        crate::myelin::genome::write_policy_line(
            &mut line,
            &crate::myelin::genome::PolicyCache {
                commit_every: 16,
                gain_pct: 3.5,
            },
        )
        .unwrap();
        std::fs::write(&cache, line).unwrap();
        let opts = Options {
            chip_name: "Apple M5 Max".to_owned(),
            model_name: "toy".to_owned(),
            model_dir: root.to_string_lossy().into_owned(),
            cache_path: Some(cache.to_string_lossy().into_owned()),
        };
        let rt = MyelinHost::new(&opts);
        assert!(rt.state.block_graph.valid);
        assert_eq!(b"LlamaForCausalLM", rt.state.block_graph.arch());
        assert_eq!(32, rt.state.block_graph.layers);
        assert_eq!(1, rt.cached_count);
        assert_eq!(ck, rt.cached_entries[0].key);
        assert_eq!(16, rt.tuner.active_every);
        assert!(rt.tuner.done);
        assert_eq!(16, rt.state.policy.commit_every);
        assert_eq!(3.5, rt.state.policy.commit_gain_pct);
        assert_eq!(5, rt.state.policy.commit_tested);
        let ev = rt.state.events[0];
        assert_eq!(EventKind::Cached, ev.kind);
        assert_eq!(b"policy", ev.label());
        assert_eq!(b"CACHED", ev.dna());
        assert!(String::from_utf8_lossy(ev.msg()).contains("Restored cached commit_every=16 (+3.5% decode wall)"));
        assert!(!rt.state.policy.allow_sk);
        // no cache and no model dir keeps defaults
        let plain = MyelinHost::new(&Options {
            chip_name: "Apple M5 Pro".to_owned(),
            model_name: "m".to_owned(),
            ..Options::default()
        });
        assert!(!plain.state.block_graph.valid);
        assert_eq!(0, plain.cached_count);
        assert_eq!(4, plain.tuner.active_every);
        assert!(!plain.tuner.done);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Port-added: observeAndDispatch slot registration, per-32-call sync,
    /// evolved row-rule dispatch, baseline mode, open dispatch and reset.
    #[test]
    fn host_observe_dispatch_sync_slots_and_reset() {
        let mut rt = MyelinHost::new(&Options {
            chip_name: "chip".to_owned(),
            model_name: "m".to_owned(),
            ..Options::default()
        });
        let base = HostProjection {
            pipe_id: 1,
            max_rows: 128,
        };
        let k = key(64, 64);
        let p0 = rt.observe_and_dispatch(k, 16, false, base);
        assert_eq!(base, p0);
        assert_eq!(1, rt.slots.len());
        assert_eq!(1, rt.state.shape_count);
        assert_eq!(1, rt.state.shapes[0].calls);
        assert_eq!(16, rt.state.shapes[0].total_rows);
        let sl = rt.slot_by_shape_idx(0).unwrap();
        assert_eq!(1, sl.host.local_calls);
        assert_eq!(1, sl.synced_calls);
        assert_eq!(16, sl.last_rows);
        assert_eq!(16, sl.host.widen.peak_rows);
        // calls 2..33 -> on call 33 local=33 synced=1 delta 32 triggers sync
        for _ in 0..31 {
            assert_eq!(base, rt.observe_and_dispatch(k, 16, false, base));
        }
        assert_eq!(32, rt.slots[0].host.local_calls);
        assert_eq!(1, rt.slots[0].synced_calls);
        let _ = rt.observe_and_dispatch(k, 16, false, base);
        assert_eq!(33, rt.slots[0].host.local_calls);
        assert_eq!(33, rt.slots[0].synced_calls);
        // state had calls=1 initially plus delta 32, total_rows 16+32*16
        assert_eq!(33, rt.state.shapes[0].calls);
        assert_eq!(16 + 32 * 16, rt.state.shapes[0].total_rows);
        assert_eq!(16, rt.state.shapes[0].last_rows);
        assert_eq!(16, rt.state.shapes[0].peak_rows);
        // flush_counts catches unsynced tail calls
        let _ = rt.observe_and_dispatch(k, 16, false, base);
        rt.flush_counts();
        assert_eq!(34, rt.slots[0].synced_calls);
        assert_eq!(34, rt.state.shapes[0].calls);

        // install variant fast at the 16-row block and serve it with witness
        let ev = HostProjection {
            pipe_id: 2,
            max_rows: 64,
        };
        rt.install_slot_variant(0, ev, 64, exact::block_bit(16));
        assert_eq!(ev, rt.observe_and_dispatch(k, 16, false, base));
        assert_eq!(1, rt.slots[0].host.witness_calls);
        // rows 32 not fast yet -> baseline; rows 16 main_only (baseline mode) -> baseline
        assert_eq!(base, rt.observe_and_dispatch(k, 32, false, base));
        rt.state.set_mode(Mode::Baseline);
        assert_eq!(base, rt.observe_and_dispatch(k, 16, false, base));
        assert_eq!(4, rt.commit_every());
        assert_eq!(1, rt.slots[0].host.witness_calls);
        rt.state.set_mode(Mode::Myelin);
        assert_eq!(ev, rt.observe_and_dispatch(k, 16, false, base));
        assert_eq!(2, rt.slots[0].host.witness_calls);

        // open dispatch wrapper registers one target and renders status/source
        let c = rt.observe_and_dispatch_open(
            OpenKind::AttnRope,
            64,
            128,
            false,
            "src",
            128,
            4096,
            1,
        );
        assert!(c.baseline);
        assert_eq!(1, rt.tx.open_count);
        let status: Value = serde_json::from_str(&rt.render_status_json()).unwrap();
        assert_eq!(1, status["open_kernels"].as_array().unwrap().len());
        assert_eq!("attn_rope", status["open_kernels"][0]["kind"]);
        assert!(rt.source_open_json(1).is_some());
        let receipts: Value = serde_json::from_str(&rt.receipts_json()).unwrap();
        assert_eq!(true, receipts["verified"]);
        rt.request_profile();
        assert!(rt.state.profile_requested.load(Ordering::Acquire));
        let g: Value = serde_json::from_str(&rt.graph_json()).unwrap();
        assert_eq!(false, g["valid"]);
        let ig: Value = serde_json::from_str(&rt.inspect_graph_dir_json("/x")).unwrap();
        assert_eq!("graph/inspect reads the served model only", ig["error"]);

        // reset clears slot variant/journal/open targets/tuner/state
        rt.slots[0].journal.push(Default::default());
        rt.slots[0].host.witness_calls = 9;
        rt.state.shapes[0].promotions = 3;
        rt.tuner.done = true;
        rt.reset_clear_disk.store(true, Ordering::Release);
        rt.tx.open_targets[0].evolved = true;
        rt.reset_on_engine_thread();
        assert!(rt.slots[0].host.evolved.is_none());
        assert_eq!(0, rt.slots[0].journal.len);
        assert_eq!(0, rt.slots[0].host.witness_calls);
        assert!(!rt.tx.open_targets[0].evolved);
        assert!(!rt.tuner.done);
        assert_eq!(0, rt.state.shapes[0].promotions);
        assert_eq!(0, rt.cached_count);
        assert!(!rt.reset_clear_disk.load(Ordering::Acquire));

        // has_engine_work wakes on pending tx or due target
        assert!(!rt.has_engine_work(now_ms() * 1_000_000));
        rt.install_slot_variant(0, ev, 64, 0);
        assert!(rt.has_engine_work(now_ms() * 1_000_000 + 1_000_000_000));
        rt.tx.pending_uninstall = Some(Default::default());
        assert!(rt.has_engine_work(now_ms() * 1_000_000));
        rt.tx.pending_uninstall = None;

        // regime flip reopens a converged shape on decode rows moving off 1
        rt.state.shapes[0].stage = 3;
        rt.state.shapes[0].bench_rows = 16;
        rt.state.shapes[0].last_rows = 1;
        for _ in 0..32 {
            let _ = rt.observe_and_dispatch(k, 1, false, base);
        }
        // now sync with rows > 1 flips regime
        rt.slots[0].last_rows = 16;
        rt.slots[0].host.local_calls += 32;
        rt.flush_counts();
        assert_eq!(1, rt.state.shapes[0].stage);
        assert_eq!(0, rt.state.shapes[0].cand_cursor);
        assert_eq!(0, rt.state.shapes[0].transfer_cursor);
        assert_eq!(ShapeState::Discovered, rt.state.shapes[0].state);
        rt.deinit();
    }

    /// Port-added: beginRound/endRound speed curves, commit tuner sweep,
    /// auto-tune policy event and cache save, prompt/decode tick cadence.
    #[test]
    fn host_rounds_tune_commit_policy_and_save_cache() {
        let root = std::env::temp_dir().join(format!("tf-rt-rounds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cache = root.join("cache.v3");
        let mut rt = MyelinHost::new(&Options {
            chip_name: "chip".to_owned(),
            model_name: "m".to_owned(),
            cache_path: Some(cache.to_string_lossy().into_owned()),
            ..Options::default()
        });
        rt.request_profile();
        assert!(rt.state.profile_requested.load(Ordering::Acquire));
        let out = rt.export_pckg_json(1, 0);
        assert!(out.is_none());

        // prompt round records prefill speed only
        assert_eq!(4, rt.begin_round(1_000_000));
        rt.end_round(16, true, 0.0, 1_000_000 + 2_000_000);
        assert_eq!(1, rt.state.prefill_count);
        assert_eq!(0, rt.state.speed_count);
        assert!((rt.state.latest_prefill_tps - 8000.0).abs() < 1e-9);

        // decode rounds: speeds recorded on ticks 1,2,4,6...
        let mut now = 100_000_000i64;
        rt.begin_round(now);
        rt.end_round(1, false, 0.0, now + 1_000_000);
        assert_eq!(1, rt.decode_round_ticks);
        assert_eq!(1, rt.state.speed_count);
        assert!((rt.state.latest_decode_tps - 1000.0).abs() < 1e-9);
        now += 10_000_000;
        rt.begin_round(now);
        rt.end_round(1, false, 0.0, now + 1_000_000);
        assert_eq!(2, rt.state.speed_count);
        now += 10_000_000;
        rt.begin_round(now);
        rt.end_round(1, false, 0.0, now + 1_000_000);
        assert_eq!(2, rt.state.speed_count); // tick 3 skipped
        now += 10_000_000;
        rt.begin_round(now);
        rt.end_round(1, false, 0.0, now + 1_000_000);
        assert_eq!(3, rt.state.speed_count); // tick 4 recorded

        // warmup 8 rounds then mirrored sweep (4 records per slot: warm + 3 samples)
        rt.tuner.reset();
        let mut t = now + 100_000_000;
        let base_wall = 40_000_000i64;
        for _ in 0..crate::myelin::policy::COMMIT_WARMUP_ROUNDS {
            t += 1_000_000;
            rt.begin_round(t);
            rt.end_round(1, false, 0.0, t + base_wall);
        }
        let times = [40_000_000i64, 38_000_000, 34_000_000, 35_000_000, 36_000_000];
        let mut done_seen = false;
        for (si, &ci) in crate::myelin::policy::COMMIT_ORDER.iter().enumerate() {
            let w = times[ci];
            for s in 0..=crate::myelin::policy::COMMIT_SAMPLES_PER_SLOT {
                t += 1_000_000;
                rt.begin_round(t);
                rt.end_round(1, false, 0.0, t + w);
                if s == crate::myelin::policy::COMMIT_SAMPLES_PER_SLOT
                    && si + 1 == crate::myelin::policy::COMMIT_ORDER.len()
                {
                    done_seen = rt.tuner.done;
                }
            }
        }
        assert!(done_seen);
        assert_eq!(16, rt.tuner.active_every);
        assert_eq!(16, rt.state.policy.commit_every);
        assert_eq!(5, rt.state.policy.commit_tested);
        assert!(rt.state.policy.commit_gain_pct > 14.0);
        assert_eq!(16, rt.commit_every());
        let evs: Vec<_> = rt.state.events[..rt.state.event_count].to_vec();
        let pol_ev = evs.iter().find(|e| e.kind == EventKind::Policy).unwrap();
        assert_eq!(b"decode_policy", pol_ev.label());
        assert_eq!(b"CB=16", pol_ev.dna());
        assert!(String::from_utf8_lossy(pol_ev.msg()).contains("Auto-tuned command buffer cadence: commit_every 4 -> 16"));
        // cache saved p1 line
        let saved = std::fs::read_to_string(&cache).unwrap();
        assert!(saved.starts_with("p1 16 "));
        // baseline mode commitEvery fixed to 4
        rt.state.set_mode(Mode::Baseline);
        assert_eq!(4, rt.commit_every());

        // zero wall/rows rounds are ignored
        let before_ticks = rt.decode_round_ticks;
        rt.begin_round(500);
        rt.end_round(0, false, 0.0, 500);
        rt.begin_round(500);
        rt.end_round(1, false, 0.0, 500);
        assert_eq!(before_ticks, rt.decode_round_ticks);
        let _ = std::fs::remove_dir_all(&root);
    }
}

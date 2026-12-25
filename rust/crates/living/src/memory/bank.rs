//! Living-memory bank: compiles text into exact BF16 KV and F32 low-rank recurrent deltas, with gating.
//!
//! Port of the in-memory/routing/persistence-state core of
//! `zig/src/living/memory/bank.zig`. The safetensors/delta-journal persistence
//! (`store.zig`, `journal.zig`, `save.zig`, `load.zig`, `unit_store.zig`,
//! `lesson.zig`) and the CUDA bridge are not ported here.

use super::compose;
use super::gate::{self, BridgeEdge, ClusterIndex, ConflictMatch, RouteConfig, UnitView};
use super::teach;
use super::whitener;
use super::Error;

pub use super::types::{ArchSpec, Backend, CalPrompt, ConsolidateReport, Family, KvLayerData, RawState, RecLayerData, SnapHandle, TeachChunkInput, Unit};

/// A loaded/compiled bank of folded-memory units and its routing index.
///
/// Upstream: `bank.zig:30  pub const Bank`.
pub struct Bank {
    pub dir: String,
    pub backend: Box<dyn Backend>,
    pub calibrated: bool,
    pub w_lex: Option<whitener::LayerWhitener>,
    pub w_sem: Option<whitener::LayerWhitener>,
    pub cal_prompts: Vec<CalPrompt>,
    pub prefix_ids: Vec<u32>,
    pub suffix_ids: Vec<u32>,
    pub prefix_state: Option<RawState>,
    pub units: Vec<Unit>,
    /// A lesson's units until `publish_parent`: no route, index or save sees them.
    pub staged: Vec<Unit>,
    /// Published changes since start: a request routes against one version, its response names it.
    pub version: u64,
    pub bridges: Vec<BridgeEdge>,
    pub cluster_index: ClusterIndex,
    /// Sleep-time spectral-consolidated recurrent steering delta across active standing policies.
    pub skill_rec: Vec<RecLayerData>,
    pub skill_policy_count: u32,
    pub next_unit_id: u32,
    pub next_epoch: u64,
    pub base_saved: bool,
    pub pending_deltas: u32,
    pub unflushed_from: usize,
    /// TF_SLIDE_TRACE, set by the native controller: routes and teaches are logged.
    pub trace: bool,
    /// The base file's generation: only a journal of the same one is replayed onto it.
    pub journal_gen: u64,
    pub last_bytes: u64,
    /// True only when the current error follows an atomic rename.
    pub last_persist_committed: bool,
    pub route_cfg: RouteConfig,
}

impl Bank {
    /// Upstream: `bank.zig:63  pub fn init`.
    pub fn new(dir: &str, backend: Box<dyn Backend>) -> Bank {
        Bank {
            dir: dir.to_string(),
            backend,
            calibrated: false,
            w_lex: None,
            w_sem: None,
            cal_prompts: Vec::new(),
            prefix_ids: Vec::new(),
            suffix_ids: Vec::new(),
            prefix_state: None,
            units: Vec::new(),
            staged: Vec::new(),
            version: 0,
            bridges: Vec::new(),
            cluster_index: ClusterIndex::default(),
            skill_rec: Vec::new(),
            skill_policy_count: 0,
            next_unit_id: 1,
            next_epoch: 1,
            base_saved: false,
            pending_deltas: 0,
            unflushed_from: 0,
            trace: false,
            journal_gen: 0,
            last_bytes: 0,
            last_persist_committed: false,
            route_cfg: RouteConfig::default(),
        }
    }

    pub fn free_skill_rec(&mut self) {
        self.skill_rec.clear();
        self.skill_policy_count = 0;
    }

    /// Upstream: `bank.zig:90  pub fn clearMemory`.
    pub fn clear_memory(&mut self) {
        self.free_skill_rec();
        self.cluster_index.deinit();
        self.bridges.clear();
        self.units.clear();
        self.staged.clear();
        self.version += 1;
        self.cal_prompts.clear();
        self.w_lex = None;
        self.w_sem = None;
        self.prefix_state = None;
        self.prefix_ids.clear();
        self.suffix_ids.clear();
        self.calibrated = false;
        self.base_saved = false;
        self.pending_deltas = 0;
        self.unflushed_from = 0;
    }

    /// Upstream: `bank.zig:120  pub fn hasUnits`.
    pub fn has_units(&self) -> bool {
        if !self.calibrated || self.prefix_state.is_none() {
            return false;
        }
        self.units.iter().any(|u| u.gate.is_active())
    }

    /// Upstream: `bank.zig:126  pub fn activeUnitCount`.
    pub fn active_unit_count(&self) -> u32 {
        self.units.iter().filter(|u| u.gate.is_active()).count() as u32
    }

    /// Upstream: `bank.zig:134  pub fn maxParentId`.
    pub fn max_parent_id(&self) -> u32 {
        self.units.iter().map(|u| u.parent_id).max().unwrap_or(0)
    }

    /// Recomputes both the pure-vector associative bridge graph and the 2-level ClusterIndex (< 2 ms).
    ///
    /// Upstream: `bank.zig:143  pub fn rebuildBridges`.
    pub fn rebuild_bridges(&mut self) {
        self.bridges.clear();
        self.cluster_index.deinit();
        if self.units.is_empty() {
            return;
        }

        let views: Vec<UnitView<'_>> = self
            .units
            .iter()
            .enumerate()
            .map(|(idx, u)| UnitView {
                index: idx,
                parent_id: u.parent_id,
                n_tokens: u.n_tokens,
                gate: &u.gate,
            })
            .collect();
        if self.units.len() >= 2 {
            self.bridges = gate::compute_bridge_edges(&views);
        }
        let mut ci = std::mem::take(&mut self.cluster_index);
        ci.rebuild(&views, self.backend.arch().hidden);
        self.cluster_index = ci;
        if self.trace {
            eprintln!(
                "lw6 index: {} bridges, {} clusters across {} units",
                self.bridges.len(),
                self.cluster_index.n_clusters,
                self.units.len()
            );
            for e in self.bridges.iter().take(12) {
                eprintln!(
                    " [u{}->u{}:{:.2}]",
                    self.units[e.from].unit_id, self.units[e.to].unit_id, e.weight
                );
            }
        }
    }

    /// Calibrates and compiles the shared prefix once; if loaded calibrated, keeps units and rebuilds `cal_prompts`.
    ///
    /// Upstream: `bank.zig:165  pub fn ensureCalibrated`.
    pub fn ensure_calibrated(
        &mut self,
        cal_ids: &[&[u32]],
        prefix_ids: &[u32],
        suffix_ids: &[u32],
    ) -> Result<(), Error> {
        teach::ensure_calibrated(self, cal_ids, prefix_ids, suffix_ids)
    }

    /// Compiles one chunk (fact, doc section, digest or policy) into KV, recurrent deltas, gate prototypes and bridges.
    ///
    /// Upstream: `bank.zig:175  pub fn teachChunk`.
    pub fn teach_chunk(&mut self, inp: TeachChunkInput<'_>) -> Result<u32, Error> {
        teach::teach_chunk(self, inp)
    }

    /// Vector-only entity conflict search: returns up to `max_out` active small-fact parent IDs overlapping `gate_ids`.
    ///
    /// Upstream: `bank.zig:180  pub fn findConflictParents`.
    pub fn find_conflict_parents(
        &mut self,
        gate_ids: &[u32],
        max_out: usize,
    ) -> Result<Vec<ConflictMatch>, Error> {
        compose::find_conflict_parents(self, gate_ids, max_out)
    }

    /// Marks `old_parent_id`'s active units superseded by `new_parent_id`; they stop routing but stay restorable.
    ///
    /// Upstream: `bank.zig:185  pub fn supersedeParent`.
    pub fn supersede_parent(&mut self, old_parent_id: u32, new_parent_id: u32) -> u32 {
        if old_parent_id == 0 || new_parent_id == 0 || old_parent_id == new_parent_id {
            return 0;
        }
        let mut changed: u32 = 0;
        let mut touched_standing = false;
        for u in self.units.iter_mut() {
            if u.parent_id == old_parent_id && u.gate.superseded_by == 0 {
                u.gate.superseded_by = new_parent_id;
                if u.gate.is_standing {
                    touched_standing = true;
                }
                changed += 1;
            }
        }
        if touched_standing {
            self.free_skill_rec();
        }
        if changed > 0 {
            self.rebuild_bridges();
            self.version += 1;
        }
        changed
    }

    /// Increments the reinforcement counter for all active units of `parent_id`.
    ///
    /// Upstream: `bank.zig:205  pub fn reinforceParent`.
    pub fn reinforce_parent(&mut self, parent_id: u32) -> u32 {
        let mut changed: u32 = 0;
        for u in self.units.iter_mut() {
            if u.parent_id == parent_id && u.gate.superseded_by == 0 {
                u.gate.reinforcements = u.gate.reinforcements.saturating_add(1);
                changed += 1;
            }
        }
        if changed > 0 {
            self.version += 1;
        }
        changed
    }

    /// Removes `parent_id`'s units and restores any belief that `parent_id` had superseded.
    ///
    /// Upstream: `bank.zig:216  pub fn forgetParent`.
    pub fn forget_parent(&mut self, parent_id: u32) -> u32 {
        let mut removed: u32 = 0;
        let mut restored: u32 = 0;
        let mut touched_standing = false;
        let mut i: usize = 0;
        while i < self.units.len() {
            if self.units[i].parent_id == parent_id {
                if self.units[i].gate.is_standing {
                    touched_standing = true;
                }
                self.units.remove(i);
                if i < self.unflushed_from {
                    self.unflushed_from -= 1;
                }
                removed += 1;
            } else {
                if self.units[i].gate.superseded_by == parent_id {
                    self.units[i].gate.superseded_by = 0;
                    if self.units[i].gate.is_standing {
                        touched_standing = true;
                    }
                    restored += 1;
                }
                i += 1;
            }
        }
        if touched_standing {
            self.free_skill_rec();
        }
        if removed > 0 || restored > 0 {
            self.rebuild_bridges();
        }
        let mut s: usize = 0; // a lesson still staged goes with it, unseen
        while s < self.staged.len() {
            if self.staged[s].parent_id != parent_id {
                s += 1;
                continue;
            }
            let u = self.staged.remove(s);
            let _ = u;
            removed += 1;
        }
        if removed > 0 || restored > 0 {
            self.version += 1;
        }
        removed
    }

    /// A staged lesson goes live at once: its units join the routed set together and the version moves by one.
    ///
    /// Upstream: `bank.zig:255  pub fn publishParent`.
    pub fn publish_parent(&mut self, parent_id: u32) -> u32 {
        let n = self
            .staged
            .iter()
            .filter(|u| u.parent_id == parent_id)
            .count();
        if n == 0 {
            return 0;
        }
        let mut s: usize = 0;
        while s < self.staged.len() {
            if self.staged[s].parent_id == parent_id {
                let u = self.staged.remove(s);
                self.units.push(u);
            } else {
                s += 1;
            }
        }
        self.rebuild_bridges();
        self.version += 1;
        n as u32
    }

    /// Runs the gate (ClusterIndex, token guard, coverage, 2-hop bridges, policies) on `query_ids`; None on miss.
    ///
    /// Upstream: `bank.zig:284  pub fn routeAndCompose`.
    pub fn route_and_compose(&mut self, query_ids: &[u32]) -> Result<Option<SnapHandle>, Error> {
        compose::route_and_compose(self, query_ids)
    }

    /// Assembles prefix + active-unit KV (K shifted to contiguous offsets) and SVD recurrent state (prefix if rank 0).
    ///
    /// Upstream: `bank.zig:289  pub fn composeRawState`.
    pub fn compose_raw_state(&self, active_indices: &[usize]) -> Result<RawState, Error> {
        compose::compose_raw_state(self, active_indices)
    }
}


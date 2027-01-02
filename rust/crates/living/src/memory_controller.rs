//! Shared native wrapper turning a `living.memory.Bank` into
//! `engine_api.MemoryController`.
//!
//! Port of `zig/src/native/memory_controller.zig` (221 lines): the host
//! adapter (`Holder` + every `MemoryOp` dispatch), the snapshot/route hooks
//! and the `TF_SLIDE_LEGACY` opt-in. The caller-side ownership glue (Zig's
//! raw `adapter_ctx`/`adapter_free` pair) becomes ordinary Rust ownership, so
//! the family adapter context is the host's own value and drops with it.

use tensorfold_core::environment_read;
use tensorfold_core::memory_api::{MemoryController, MemoryOp, MemoryResult, SnapHandle};

use crate::memory::Error;
use crate::memory::bank::Bank;
use crate::memory::gate::ConflictMatch;
use crate::memory::journal::DeltaOp;
use crate::memory::types::{Backend, SnapHandle as BankSnapHandle, TeachChunkInput};

fn error_name(e: &Error) -> &'static str {
    match e {
        Error::EmptyCalibration => "EmptyCalibration",
        Error::BankNotCalibrated => "BankNotCalibrated",
        Error::EmptyChunk => "EmptyChunk",
        Error::UnitIdExhausted => "UnitIdExhausted",
        Error::EpochExhausted => "EpochExhausted",
        Error::BadLivingWeights => "BadLivingWeights",
        Error::LivingWeightsInexact => "LivingWeightsInexact",
        Error::LivingWeightsArchMismatch => "LivingWeightsArchMismatch",
        Error::LivingWeightsUnchecked => "LivingWeightsUnchecked",
        Error::LivingWeightsCorrupt => "LivingWeightsCorrupt",
        Error::BadSafetensors => "BadSafetensors",
        Error::BadTensorShape => "BadTensorShape",
        Error::MissingMetadata => "MissingMetadata",
        Error::MissingTensor => "MissingTensor",
        Error::BadDeltaFrame => "BadDeltaFrame",
        Error::VersionExhausted => "VersionExhausted",
        Error::TooManyRecords => "TooManyRecords",
        Error::PathAlreadyExists => "PathAlreadyExists",
        Error::AccessDenied => "AccessDenied",
        Error::IsDir => "IsDir",
        Error::MissingLessonUnit => "MissingLessonUnit",
        Error::Backend(_) => "Backend",
    }
}

fn err_result(e: &Error) -> MemoryResult {
    MemoryResult {
        err: Some(error_name(e)),
        ..MemoryResult::default()
    }
}

/// The host wrapper owning one loaded bank.
///
/// Upstream: `memory_controller.zig:8  pub const Holder`.
pub struct Holder {
    pub bank: Bank,
}

impl Holder {
    /// Builds the bank, applies the trace opt-in and loads a saved bank when
    /// present.
    ///
    /// Upstream: `memory_controller.zig:15  pub fn init`.
    ///
    /// # Errors
    /// The bank's load error (missing files are not an error).
    pub fn init(dir: &str, backend: Box<dyn Backend>) -> Result<Holder, Error> {
        let mut bank = Bank::new(dir, backend);
        bank.trace = environment_read::read::<bool>("TF_SLIDE_TRACE", false).unwrap_or(false);
        let _ = bank.load_if_present()?;
        Ok(Holder { bank })
    }

    /// Wraps an already-built bank.
    #[must_use]
    pub fn from_bank(bank: Bank) -> Holder {
        Holder { bank }
    }

    /// The controller view (upstream's `controller` vtable; in Rust the holder
    /// itself implements the trait).
    pub fn controller(&mut self) -> &mut Holder {
        self
    }

    /// Upstream: `memory_controller.zig:52  pub fn deinit` is `Drop` here.
    pub fn deinit(self) {}

    fn counts(&self) -> (u32, u64, u32, u32) {
        (
            self.bank.active_unit_count(),
            self.bank.last_bytes,
            self.bank.pending_deltas,
            self.bank.cluster_index.n_clusters as u32,
        )
    }
}

impl MemoryController for Holder {
    fn has_units(&self) -> bool {
        self.bank.has_units()
    }

    fn route_and_compose(
        &mut self,
        query_ids: &[u32],
    ) -> Result<Option<SnapHandle>, Box<dyn std::error::Error + Send + Sync>> {
        match self.bank.route_and_compose(query_ids) {
            Ok(saved) => Ok(saved.map(|h| SnapHandle {
                saved: h.saved,
                at: h.at,
            })),
            Err(e) => Err(Box::new(e)),
        }
    }

    fn drop_snap(&mut self, snap: SnapHandle) {
        self.bank.backend.drop_snap(BankSnapHandle {
            saved: snap.saved,
            at: snap.at,
        });
    }

    fn exec(&mut self, op: &MemoryOp<'_>) -> MemoryResult {
        match op {
            MemoryOp::Init(x) => {
                if let Err(e) = self
                    .bank
                    .ensure_calibrated(x.cal_ids, x.prefix_ids, x.suffix_ids)
                {
                    return err_result(&e);
                }
                MemoryResult {
                    units: self.bank.units.len() as u32,
                    affected: self.bank.max_parent_id() + 1,
                    bytes: self.bank.last_bytes,
                    ..MemoryResult::default()
                }
            }
            MemoryOp::TeachChunk(x) => {
                let inp = TeachChunkInput {
                    parent_id: x.parent_id,
                    body_ids: x.body_ids,
                    gate_ids: x.gate_ids,
                    title_ids: x.title_ids,
                    cue_ids: x.cue_ids,
                    is_small_fact: x.is_small_fact,
                    is_standing: x.is_standing,
                    is_digest: x.is_digest,
                    staged: x.staged,
                };
                if let Err(e) = self.bank.teach_chunk(inp) {
                    return err_result(&e);
                }
                MemoryResult {
                    units: self.bank.units.len() as u32,
                    affected: 1,
                    tokens: x.body_ids.len() as u32,
                    bytes: self.bank.last_bytes,
                    ..MemoryResult::default()
                }
            }
            MemoryOp::FindConflicts(x) => {
                let matches: Vec<ConflictMatch> =
                    match self.bank.find_conflict_parents(x.gate_ids, 4) {
                        Ok(m) => m,
                        Err(e) => return err_result(&e),
                    };
                let (units, bytes, deltas, clusters) = self.counts();
                let mut out = MemoryResult {
                    units,
                    bytes,
                    deltas,
                    clusters,
                    ..MemoryResult::default()
                };
                for (i, m) in matches.iter().take(4).enumerate() {
                    out.conflict_ids[i] = m.parent_id;
                    out.conflict_count += 1;
                }
                out
            }
            MemoryOp::SupersedeParent(x) => {
                let changed = self.bank.supersede_parent(x.old_parent_id, x.new_parent_id);
                let nbytes = if changed > 0 {
                    match self.bank.persist_tombstone(
                        DeltaOp::SupersedeParent,
                        x.old_parent_id,
                        x.new_parent_id,
                    ) {
                        Ok(n) => n,
                        Err(e) => return err_result(&e),
                    }
                } else {
                    self.bank.last_bytes
                };
                let (units, _, deltas, clusters) = self.counts();
                MemoryResult {
                    units,
                    affected: changed,
                    bytes: nbytes,
                    deltas,
                    clusters,
                    ..MemoryResult::default()
                }
            }
            MemoryOp::Consolidate(x) => {
                let rep = match self
                    .bank
                    .consolidate(x.prune_superseded, x.compact_policies)
                {
                    Ok(rep) => rep,
                    Err(e) => return err_result(&e),
                };
                MemoryResult {
                    units: rep.units,
                    affected: rep.consolidated_policies,
                    pruned: rep.pruned_superseded,
                    clusters: rep.clusters,
                    deltas: rep.compacted_deltas,
                    bytes: rep.bytes,
                    ..MemoryResult::default()
                }
            }
            MemoryOp::Save => {
                let nbytes = match self.bank.save() {
                    Ok(n) => n,
                    Err(e) => return err_result(&e),
                };
                let (units, _, deltas, clusters) = self.counts();
                MemoryResult {
                    units,
                    bytes: nbytes,
                    deltas,
                    clusters,
                    ..MemoryResult::default()
                }
            }
            MemoryOp::ForgetParent(pid) => {
                let removed = match self.bank.forget_durable(*pid) {
                    Ok(n) => n,
                    Err(e) => return err_result(&e),
                };
                let (units, bytes, deltas, clusters) = self.counts();
                MemoryResult {
                    units,
                    affected: removed,
                    bytes,
                    deltas,
                    clusters,
                    ..MemoryResult::default()
                }
            }
            MemoryOp::ClearAll => {
                let removed = match self.bank.clear_durable() {
                    Ok(n) => n,
                    Err(e) => return err_result(&e),
                };
                MemoryResult {
                    units: 0,
                    affected: removed,
                    bytes: 0,
                    ..MemoryResult::default()
                }
            }
            MemoryOp::PublishParent(x) => {
                let n = match self
                    .bank
                    .commit_lesson(x.parent_id, x.replace_ids, x.superseded_id)
                {
                    Ok(n) => n,
                    Err(e) => return err_result(&e),
                };
                let (units, bytes, _, _) = self.counts();
                MemoryResult {
                    units,
                    affected: n,
                    bytes,
                    version: self.bank.version,
                    ..MemoryResult::default()
                }
            }
            MemoryOp::Stats => {
                let (units, bytes, deltas, clusters) = self.counts();
                MemoryResult {
                    units,
                    bytes,
                    deltas,
                    clusters,
                    ..MemoryResult::default()
                }
            }
        }
    }

    fn version(&self) -> Option<u64> {
        Some(self.bank.version)
    }
}

/// Legacy pocket slide opt-in (`TF_SLIDE_LEGACY`, checked at startup with
/// `--slide`); folded memory is the default.
///
/// Upstream: `memory_controller.zig:219  pub fn useLegacyPocket`.
#[must_use]
pub fn use_legacy_pocket() -> bool {
    environment_read::read::<bool>("TF_SLIDE_LEGACY", false).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::types::{ArchSpec, Family, RawState};
    use tensorfold_core::memory_api::{Consolidate, FindConflicts, Init, TeachChunk};

    struct NoopBackend {
        arch: ArchSpec,
    }

    impl NoopBackend {
        fn new() -> NoopBackend {
            NoopBackend {
                arch: ArchSpec {
                    family: Family::Qwen35,
                    hidden: 8,
                    num_layers: 1,
                    layer_lex: 0,
                    layer_sem: 0,
                    num_attn: 0,
                    kv_heads: 0,
                    head_dim: 8,
                    rotary_dim: 8,
                    rope_theta: 10_000.0,
                    num_rec: 0,
                    rec_heads: 0,
                    rec_rows: 0,
                    rec_cols: 0,
                    conv_elems: 0,
                },
            }
        }
    }

    impl Backend for NoopBackend {
        fn arch(&self) -> ArchSpec {
            self.arch
        }
        fn extract_hidden(
            &mut self,
            _ids: &[u32],
            _layer_lex: usize,
            _layer_sem: usize,
            _out_lex: &mut [f32],
            _out_sem: &mut [f32],
        ) -> Result<(), String> {
            Err("unused".into())
        }
        fn compile_state(
            &mut self,
            _base: Option<&RawState>,
            _ids: &[u32],
            _out: &mut RawState,
        ) -> Result<(), String> {
            Err("unused".into())
        }
        fn build_snap(
            &mut self,
            _composed: &RawState,
            _suffix_ids: &[u32],
        ) -> Result<BankSnapHandle, String> {
            Err("unused".into())
        }
        fn drop_snap(&mut self, _snap: BankSnapHandle) {}
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tensorfold-memory-controller-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    /// Port-added (upstream has no walk): the controller maps the engine's
    /// memory operations onto a living bank and reports the bank's counts and
    /// named errors.
    #[test]
    fn controller_maps_ops_counts_and_named_refusals() {
        let dir = temp_dir("ops");
        let path = dir.to_string_lossy().into_owned();
        let mut h = Holder::init(&path, Box::new(NoopBackend::new())).expect("holder");
        assert!(!h.has_units());
        assert_eq!(h.controller().version(), Some(0));

        let stats = h.exec(&MemoryOp::Stats);
        assert_eq!(stats.err, None);
        assert_eq!(stats.units, 0);
        assert_eq!(stats.bytes, 0);
        assert_eq!(stats.deltas, 0);
        assert_eq!(stats.clusters, 0);

        // An empty calibration refuses with its Zig error name.
        let empty: [&[u32]; 0] = [];
        let init = h.exec(&MemoryOp::Init(Init {
            cal_ids: &empty,
            prefix_ids: &[],
            suffix_ids: &[],
        }));
        assert_eq!(init.err, Some("EmptyCalibration"));

        // Teaching before calibration refuses without teaching.
        let body = [1u32, 2, 3];
        let teach = h.exec(&MemoryOp::TeachChunk(TeachChunk {
            parent_id: 7,
            body_ids: &body,
            gate_ids: &body,
            ..TeachChunk::default()
        }));
        assert_eq!(teach.err, Some("BankNotCalibrated"));

        // A no-op supersede still reports the active unit count and bytes.
        let sup = h.exec(&MemoryOp::SupersedeParent(
            tensorfold_core::memory_api::SupersedeParent {
                old_parent_id: 0,
                new_parent_id: 1,
            },
        ));
        assert_eq!(sup.err, None);
        assert_eq!(sup.affected, 0);
        assert_eq!(sup.bytes, 0);

        // Consolidating an empty bank reports zeroed counts.
        let con = h.exec(&MemoryOp::Consolidate(Consolidate {
            prune_superseded: true,
            compact_policies: true,
        }));
        assert_eq!(con.err, None);
        assert_eq!(con.units, 0);

        // A conflict search on an uncalibrated empty bank is an empty result.
        let fc = h.exec(&MemoryOp::FindConflicts(FindConflicts { gate_ids: &[1] }));
        assert_eq!(fc.err, None);
        assert_eq!(fc.units, 0);
        assert_eq!(fc.conflict_count, 0);

        // Routing on the empty bank returns no snapshot.
        assert!(h.route_and_compose(&[1]).expect("route").is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn controller_clear_and_version_after_empty_bank() {
        let dir = temp_dir("clear");
        let path = dir.to_string_lossy().into_owned();
        let mut h = Holder::from_bank(Bank::new(&path, Box::new(NoopBackend::new())));
        let cleared = h.exec(&MemoryOp::ClearAll);
        assert_eq!(cleared.err, None);
        assert_eq!(cleared.units, 0);
        assert_eq!(h.version(), Some(1));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

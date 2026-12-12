//! Memory engine-API types: engine-thread teach/save/forget/stats ops and the
//! lane host's memory-controller hook.
//!
//! Port of `zig/src/core/memory_api.zig` (80 lines).

/// A saved snapshot the engine holds.
///
/// Upstream: `memory_api.zig:4  pub const SnapHandle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapHandle {
    pub saved: *mut std::ffi::c_void,
    pub at: u32,
}

/// Calibration texts and framing for the first compile.
///
/// Upstream: `memory_api.zig:11  init`'s payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Init<'a> {
    pub cal_ids: &'a [&'a [u32]],
    pub prefix_ids: &'a [u32],
    pub suffix_ids: &'a [u32],
}

/// Compile one memory chunk (fact, document section, digest, or standing
/// policy) into pure weights.
///
/// Upstream: `memory_api.zig:17  teach_chunk`'s payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TeachChunk<'a> {
    pub parent_id: u32,
    pub body_ids: &'a [u32],
    pub gate_ids: &'a [u32],
    pub title_ids: &'a [u32],
    pub cue_ids: &'a [u32],
    pub is_small_fact: bool,
    pub is_standing: bool,
    pub is_digest: bool,
    /// Unseen by requests until its lesson's publish_parent.
    pub staged: bool,
}

/// Atomically publish and persist `parent_id`'s staged lesson with replacement
/// and supersession tombstones.
///
/// Upstream: `memory_api.zig:29  publish_parent`'s payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PublishParent<'a> {
    pub parent_id: u32,
    pub replace_ids: &'a [u32],
    pub superseded_id: Option<u32>,
}

/// Pure-vector search for active small-fact parent ids overlapping the gates.
///
/// Upstream: `memory_api.zig:35  find_conflicts`'s payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FindConflicts<'a> {
    pub gate_ids: &'a [u32],
}

/// Mark one parent's active units superseded by another.
///
/// Upstream: `memory_api.zig:39  supersede_parent`'s payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SupersedeParent {
    pub old_parent_id: u32,
    pub new_parent_id: u32,
}

/// Sleep-time consolidation switches.
///
/// Upstream: `memory_api.zig:44  consolidate`'s payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Consolidate {
    pub prune_superseded: bool,
    pub compact_policies: bool,
}

impl Default for Consolidate {
    fn default() -> Self {
        Consolidate {
            prune_superseded: true,
            compact_policies: true,
        }
    }
}

/// One memory-engine operation.
///
/// Upstream: `memory_api.zig:9  pub const MemoryOp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryOp<'a> {
    Init(Init<'a>),
    TeachChunk(TeachChunk<'a>),
    PublishParent(PublishParent<'a>),
    FindConflicts(FindConflicts<'a>),
    SupersedeParent(SupersedeParent),
    /// Prune superseded tombstones, fuse standing policies, compact the
    /// journal.
    Consolidate(Consolidate),
    /// Fast incremental delta save (or atomic compaction).
    Save,
    /// Remove one parent's units and restore any unit it superseded.
    ForgetParent(u32),
    /// Remove all units and delete the model's living-weights files.
    ClearAll,
    /// Unit count, cluster count, pending deltas, and saved bytes.
    Stats,
}

/// An operation's outcome.
///
/// Upstream: `memory_api.zig:58  pub const MemoryResult`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryResult {
    pub units: u32,
    pub affected: u32,
    pub tokens: u32,
    pub bytes: u64,
    pub pruned: u32,
    pub clusters: u32,
    pub deltas: u32,
    pub conflict_ids: [u32; 4],
    pub conflict_count: u8,
    /// The published memory version after the op.
    pub version: u64,
    pub err: Option<&'static str>,
}

/// Engine-thread controller owned by a native host (`qwen35`, `nemotron`,
/// `qwen27`).
///
/// Upstream: `memory_api.zig:73  pub const MemoryController` (its function
/// table).
pub trait MemoryController {
    /// Whether any unit is active.
    fn has_units(&self) -> bool;

    /// Route a query and compose its snapshot.
    ///
    /// # Errors
    /// The host's own routing error.
    fn route_and_compose(
        &mut self,
        query_ids: &[u32],
    ) -> Result<Option<SnapHandle>, Box<dyn std::error::Error + Send + Sync>>;

    /// Release a snapshot.
    fn drop_snap(&mut self, snap: SnapHandle);

    /// Run one operation on the engine thread.
    fn exec(&mut self, op: &MemoryOp<'_>) -> MemoryResult;

    /// The published memory version a request routes against.
    fn version(&self) -> Option<u64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A controller that records the ops it runs.
    #[derive(Default)]
    struct Fake {
        ops: Vec<&'static str>,
        units: u32,
    }

    impl MemoryController for Fake {
        fn has_units(&self) -> bool {
            self.units > 0
        }
        fn route_and_compose(
            &mut self,
            _query_ids: &[u32],
        ) -> Result<Option<SnapHandle>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(None)
        }
        fn drop_snap(&mut self, _snap: SnapHandle) {}
        fn exec(&mut self, op: &MemoryOp<'_>) -> MemoryResult {
            self.ops.push(match op {
                MemoryOp::Init(_) => "init",
                MemoryOp::TeachChunk(_) => "teach_chunk",
                MemoryOp::PublishParent(_) => "publish_parent",
                MemoryOp::FindConflicts(_) => "find_conflicts",
                MemoryOp::SupersedeParent(_) => "supersede_parent",
                MemoryOp::Consolidate(_) => "consolidate",
                MemoryOp::Save => "save",
                MemoryOp::ForgetParent(_) => "forget_parent",
                MemoryOp::ClearAll => "clear_all",
                MemoryOp::Stats => "stats",
            });
            if matches!(op, MemoryOp::TeachChunk(_)) {
                self.units += 1;
            }
            MemoryResult {
                units: self.units,
                ..MemoryResult::default()
            }
        }
    }

    /// Upstream has no walk for the schema; this one pins the defaults and a
    /// controller round-trip.
    #[test]
    fn the_schema_defaults_and_a_controller_round_trip() {
        let t = TeachChunk::default();
        assert!(t.title_ids.is_empty());
        assert!(t.cue_ids.is_empty());
        assert!(!t.is_small_fact && !t.is_standing && !t.is_digest && !t.staged);
        assert!(Consolidate::default().prune_superseded);
        assert!(Consolidate::default().compact_policies);
        let result = MemoryResult::default();
        assert_eq!(result.conflict_ids, [0; 4]);
        assert_eq!(result.err, None);

        let mut fake = Fake::default();
        assert!(!fake.has_units());
        let body = [1u32, 2, 3];
        let op = MemoryOp::TeachChunk(TeachChunk {
            parent_id: 7,
            body_ids: &body,
            gate_ids: &body,
            ..TeachChunk::default()
        });
        let got = fake.exec(&op);
        assert_eq!(got.units, 1);
        assert!(fake.has_units());
        assert_eq!(fake.version(), None);
        assert_eq!(fake.ops.len(), 1);
        assert_eq!(
            fake.exec(&MemoryOp::ForgetParent(7)).units,
            1,
            "a forget keeps the count here"
        );
    }
}

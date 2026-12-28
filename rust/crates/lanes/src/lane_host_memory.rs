//! Engine.memoryOp for LaneHost: threads post memory ops; the engine thread
//! runs them idle or between rounds.
//!
//! Port of `zig/src/core/lane_host_memory.zig`. The Zig ask holds the caller's
//! borrowed op pointer on the waiting stack; the port copies the op's slices
//! into owned [OwnedMemoryOp] so the queue is safe without raw pointers.

use std::sync::{Arc, Condvar, Mutex};

use tensorfold_core::memory_api::{
    Consolidate, FindConflicts, Init, MemoryOp, MemoryResult, PublishParent,
    SupersedeParent, TeachChunk,
};

use crate::lane_host::LaneHost;

/// An owned copy of a memory-engine op (`memory_api.zig:9`).
pub enum OwnedMemoryOp {
    Init {
        cal_ids: Vec<Vec<u32>>,
        prefix_ids: Vec<u32>,
        suffix_ids: Vec<u32>,
    },
    TeachChunk {
        parent_id: u32,
        body_ids: Vec<u32>,
        gate_ids: Vec<u32>,
        title_ids: Vec<u32>,
        cue_ids: Vec<u32>,
        is_small_fact: bool,
        is_standing: bool,
        is_digest: bool,
        staged: bool,
    },
    PublishParent {
        parent_id: u32,
        replace_ids: Vec<u32>,
        superseded_id: Option<u32>,
    },
    FindConflicts {
        gate_ids: Vec<u32>,
    },
    SupersedeParent {
        old_parent_id: u32,
        new_parent_id: u32,
    },
    Consolidate(Consolidate),
    Save,
    ForgetParent(u32),
    ClearAll,
    Stats,
}

impl OwnedMemoryOp {
    pub fn from_op(op: &MemoryOp<'_>) -> OwnedMemoryOp {
        match op {
            MemoryOp::Init(x) => OwnedMemoryOp::Init {
                cal_ids: x.cal_ids.iter().map(|c| c.to_vec()).collect(),
                prefix_ids: x.prefix_ids.to_vec(),
                suffix_ids: x.suffix_ids.to_vec(),
            },
            MemoryOp::TeachChunk(x) => OwnedMemoryOp::TeachChunk {
                parent_id: x.parent_id,
                body_ids: x.body_ids.to_vec(),
                gate_ids: x.gate_ids.to_vec(),
                title_ids: x.title_ids.to_vec(),
                cue_ids: x.cue_ids.to_vec(),
                is_small_fact: x.is_small_fact,
                is_standing: x.is_standing,
                is_digest: x.is_digest,
                staged: x.staged,
            },
            MemoryOp::PublishParent(x) => OwnedMemoryOp::PublishParent {
                parent_id: x.parent_id,
                replace_ids: x.replace_ids.to_vec(),
                superseded_id: x.superseded_id,
            },
            MemoryOp::FindConflicts(x) => OwnedMemoryOp::FindConflicts {
                gate_ids: x.gate_ids.to_vec(),
            },
            MemoryOp::SupersedeParent(x) => OwnedMemoryOp::SupersedeParent {
                old_parent_id: x.old_parent_id,
                new_parent_id: x.new_parent_id,
            },
            MemoryOp::Consolidate(x) => OwnedMemoryOp::Consolidate(*x),
            MemoryOp::Save => OwnedMemoryOp::Save,
            MemoryOp::ForgetParent(id) => OwnedMemoryOp::ForgetParent(*id),
            MemoryOp::ClearAll => OwnedMemoryOp::ClearAll,
            MemoryOp::Stats => OwnedMemoryOp::Stats,
        }
    }

    /// Run `f` with the borrowed op the memory controller takes
    /// (`memory_api.zig:9  pub const MemoryOp`).
    pub fn with_op<R>(&self, f: impl FnOnce(&MemoryOp<'_>) -> R) -> R {
        match self {
            OwnedMemoryOp::Init {
                cal_ids,
                prefix_ids,
                suffix_ids,
            } => {
                let cal: Vec<&[u32]> = cal_ids.iter().map(Vec::as_slice).collect();
                f(&MemoryOp::Init(Init {
                    cal_ids: &cal,
                    prefix_ids,
                    suffix_ids,
                }))
            }
            OwnedMemoryOp::TeachChunk {
                parent_id,
                body_ids,
                gate_ids,
                title_ids,
                cue_ids,
                is_small_fact,
                is_standing,
                is_digest,
                staged,
            } => f(&MemoryOp::TeachChunk(TeachChunk {
                parent_id: *parent_id,
                body_ids,
                gate_ids,
                title_ids,
                cue_ids,
                is_small_fact: *is_small_fact,
                is_standing: *is_standing,
                is_digest: *is_digest,
                staged: *staged,
            })),
            OwnedMemoryOp::PublishParent {
                parent_id,
                replace_ids,
                superseded_id,
            } => f(&MemoryOp::PublishParent(PublishParent {
                parent_id: *parent_id,
                replace_ids,
                superseded_id: *superseded_id,
            })),
            OwnedMemoryOp::FindConflicts { gate_ids } => {
                f(&MemoryOp::FindConflicts(FindConflicts { gate_ids }))
            }
            OwnedMemoryOp::SupersedeParent {
                old_parent_id,
                new_parent_id,
            } => f(&MemoryOp::SupersedeParent(SupersedeParent {
                old_parent_id: *old_parent_id,
                new_parent_id: *new_parent_id,
            })),
            OwnedMemoryOp::Consolidate(x) => f(&MemoryOp::Consolidate(*x)),
            OwnedMemoryOp::Save => f(&MemoryOp::Save),
            OwnedMemoryOp::ForgetParent(id) => f(&MemoryOp::ForgetParent(*id)),
            OwnedMemoryOp::ClearAll => f(&MemoryOp::ClearAll),
            OwnedMemoryOp::Stats => f(&MemoryOp::Stats),
        }
    }

    /// Whether the op needs no GPU work and may run between rounds
    /// (`lane_host_memory.zig:22  fn isCpuOnly`).
    pub fn is_cpu_only(&self) -> bool {
        !matches!(
            self,
            OwnedMemoryOp::Init { .. }
                | OwnedMemoryOp::TeachChunk { .. }
                | OwnedMemoryOp::FindConflicts { .. }
        )
    }
}

/// One queued memory op and its result (`lane_host_memory.zig:6  pub const Ask`).
pub struct Ask {
    pub op: OwnedMemoryOp,
    pub result: MemoryResult,
    pub done: bool,
}

/// Memory ops waiting for the engine thread (`lane_host_memory.zig:12`).
pub struct Queue {
    asks: Mutex<Vec<Arc<Mutex<Ask>>>>,
    answered: Condvar,
}

impl Default for Queue {
    fn default() -> Queue {
        Queue {
            asks: Mutex::new(Vec::new()),
            answered: Condvar::new(),
        }
    }
}

impl Queue {
    pub(crate) fn len(&self) -> usize {
        self.asks.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn push(&self, ask: Arc<Mutex<Ask>>) {
        self.asks.lock().unwrap_or_else(|e| e.into_inner()).push(ask);
    }

    fn front(&self) -> Option<Arc<Mutex<Ask>>> {
        self.asks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .first()
            .cloned()
    }

    fn take_at(&self, at: usize) -> Option<Arc<Mutex<Ask>>> {
        let mut g = self.asks.lock().unwrap_or_else(|e| e.into_inner());
        (at < g.len()).then(|| g.remove(at))
    }

    fn take_all(&self) -> Vec<Arc<Mutex<Ask>>> {
        std::mem::take(&mut *self.asks.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

/// How many memory ops wait for the engine thread.
pub fn pending(h: &LaneHost) -> usize {
    h.mem_ops.len()
}

/// Whether a server builds a memory holder at all: only `--slide` with a
/// checkpoint folder (a saved bank alone never).
///
/// Upstream: `lane_host_memory.zig:18  pub fn wanted`.
pub fn wanted(dir: &str, slide: bool) -> bool {
    slide && !dir.is_empty()
}

fn exec_one(h: &LaneHost, ask: &Arc<Mutex<Ask>>) {
    let result = if h.is_closing() {
        MemoryResult {
            err: Some("the engine closed"),
            ..MemoryResult::default()
        }
    } else {
        let mut ctrl = h.folded_memory();
        match ctrl.as_mut() {
            Some(c) => {
                let a = ask.lock().unwrap_or_else(|e| e.into_inner());
                a.op.with_op(|op| c.exec(op))
            }
            None => MemoryResult {
                err: Some("folded memory weights are not attached"),
                ..MemoryResult::default()
            },
        }
    };
    let mut a = ask.lock().unwrap_or_else(|e| e.into_inner());
    a.result = result;
    a.done = true;
}

/// Engine.memoryOp: a thread posts an op and waits for the engine thread
/// (`lane_host_memory.zig:29  pub fn call`).
pub fn call(h: &LaneHost, op: &MemoryOp<'_>) -> MemoryResult {
    if h.is_closing() {
        return MemoryResult {
            err: Some("the engine closed"),
            ..MemoryResult::default()
        };
    }
    if !h.has_folded_memory() {
        return MemoryResult {
            err: Some("folded memory weights are not attached"),
            ..MemoryResult::default()
        };
    }
    let owned = OwnedMemoryOp::from_op(op);
    if !owned.is_cpu_only() && h.restore_work().is_err() {
        return MemoryResult {
            err: Some("weight restoration failed"),
            ..MemoryResult::default()
        };
    }
    let ask = Arc::new(Mutex::new(Ask {
        op: owned,
        result: MemoryResult::default(),
        done: false,
    }));
    h.mem_ops.push(Arc::clone(&ask));
    h.notify_all();
    let mut g = h.mem_ops.asks.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let done = ask.lock().unwrap_or_else(|e| e.into_inner()).done;
        if done {
            return ask.lock().unwrap_or_else(|e| e.into_inner()).result;
        }
        g = h
            .mem_ops
            .answered
            .wait(g)
            .unwrap_or_else(|e| e.into_inner());
    }
}

/// Whether the engine thread has a queued memory op to answer now.
///
/// Upstream: `lane_host_memory.zig:43  pub fn ready`.
pub fn ready(h: &LaneHost) -> bool {
    let shared = h.lock();
    ready_locked(h, &shared)
}

/// `ready` with the host's shared lock already held.
pub(crate) fn ready_locked(h: &LaneHost, shared: &crate::lane_host::Shared) -> bool {
    h.memory_loop() && h.has_folded_memory() && h.mem_ops.len() > 0 && shared.admitted.is_empty()
}

/// Runs at most one queued memory op between rounds; GPU ops (`init`,
/// `teach_chunk`) need idle or a free lane.
///
/// Upstream: `lane_host_memory.zig:48  pub fn answerOneInFlight`.
pub fn answer_one_in_flight(h: &LaneHost) {
    if !h.memory_loop() || !h.has_folded_memory() {
        return; // set before the host starts: without a bank, no lock between rounds
    }
    if h.mem_ops.len() == 0 {
        return;
    }
    let spare_lane = {
        let shared = h.lock();
        shared.admitted.is_empty() || shared.admitted.len() < h.info.lanes as usize
    };
    // arrival order: only the oldest op may run, so no later change is published ahead of an earlier one
    let Some(head) = h.mem_ops.front() else {
        return;
    };
    let cpu_only = head
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .op
        .is_cpu_only();
    if !spare_lane && !cpu_only {
        return;
    }
    let Some(ask) = h.mem_ops.take_at(0) else {
        return;
    };
    exec_one(h, &ask);
    h.mem_ops.answered.notify_all();
}

/// Runs all queued memory ops on the engine thread while idle (zero active streams).
///
/// Upstream: `lane_host_memory.zig:81  pub fn answer`.
pub fn answer(h: &LaneHost) {
    let list = h.mem_ops.take_all();
    if list.is_empty() {
        return;
    }
    for ask in &list {
        exec_one(h, ask);
    }
    h.mem_ops.answered.notify_all();
}

/// The host closes: every queued op is answered with the close's error.
///
/// Upstream: `lane_host_memory.zig:110  pub fn close`.
pub fn close(h: &LaneHost) {
    let list = h.mem_ops.take_all();
    for ask in &list {
        let mut a = ask.lock().unwrap_or_else(|e| e.into_inner());
        a.result = MemoryResult {
            err: Some("the engine closed"),
            ..MemoryResult::default()
        };
        a.done = true;
    }
    h.mem_ops.answered.notify_all();
}

impl LaneHost {
    /// Folded Memory Weights v3 engine-thread op (`engine_api.zig:440  pub fn memoryOp`).
    pub fn memory_op(&self, op: &MemoryOp<'_>) -> MemoryResult {
        call(self, op)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_core::memory_api::MemoryController;

    struct Controller {
        ops: Arc<Mutex<Vec<&'static str>>>,
        execs: Arc<AtomicUsize>,
    }

    impl MemoryController for Controller {
        fn has_units(&self) -> bool {
            true
        }
        fn route_and_compose(
            &mut self,
            _query_ids: &[u32],
        ) -> Result<Option<tensorfold_core::memory_api::SnapHandle>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(None)
        }
        fn drop_snap(&mut self, _snap: tensorfold_core::memory_api::SnapHandle) {}
        fn exec(&mut self, op: &MemoryOp<'_>) -> MemoryResult {
            self.execs.fetch_add(1, Ordering::SeqCst);
            let tag = match op {
                MemoryOp::Init(_) => "init",
                MemoryOp::Stats => "stats",
                MemoryOp::Save => "save",
                _ => "other",
            };
            self.ops.lock().unwrap().push(tag);
            if matches!(op, MemoryOp::Init(_)) {
                // The snapshot taken at init is copied into owned slices and
                // reaches the controller intact.
                if let MemoryOp::Init(init) = op {
                    assert!(init.cal_ids.is_empty());
                }
            }
            MemoryResult {
                units: 9,
                ..MemoryResult::default()
            }
        }
    }

    /// A `LaneHost::test_host` has a leaked fake core; its engine thread answers
    /// queued folded-memory ops when idle (`lane_idle_work_test.zig:76`).
    #[test]
    fn a_folded_memory_op_runs_on_the_engine_thread_and_reports_its_result() {
        let ops = Arc::new(Mutex::new(Vec::new()));
        let execs = Arc::new(AtomicUsize::new(0));
        let host = crate::lane_host::LaneHost::test_host(1)
            .with_folded_memory(Box::new(Controller {
                ops: Arc::clone(&ops),
                execs: Arc::clone(&execs),
            }))
            .start();
        let init = MemoryOp::Init(Init {
            cal_ids: &[],
            prefix_ids: &[],
            suffix_ids: &[],
        });
        let result = host.memory_op(&init);
        assert!(result.err.is_none());
        assert_eq!(9, result.units);
        let stats = host.memory_op(&MemoryOp::Stats);
        assert_eq!(9, stats.units);
        assert_eq!(2, execs.load(Ordering::SeqCst));
        assert_eq!(vec!["init", "stats"], *ops.lock().unwrap());
        host.stop();
    }

    /// CPU ops run without a weight restore; a refused restore refuses the GPU
    /// ops in the upstream words (`lane_idle_work_test.zig:107-120`).
    #[test]
    fn memory_ops_refuse_without_a_controller_and_gpu_ops_require_a_weight_restore() {
        let bare = crate::lane_host::LaneHost::test_host(1);
        let stats = MemoryOp::Stats;
        assert_eq!(
            Some("folded memory weights are not attached"),
            bare.memory_op(&stats).err
        );

        let refused = crate::lane_host::LaneHost::test_host(1)
            .with_weight_release(crate::lane_activity::WeightRelease::new(
                || Err("RestoreFailed".into()),
                || {},
            ))
            .with_folded_memory(Box::new(Controller {
                ops: Arc::new(Mutex::new(Vec::new())),
                execs: Arc::new(AtomicUsize::new(0)),
            }));
        let init = MemoryOp::Init(Init {
            cal_ids: &[],
            prefix_ids: &[],
            suffix_ids: &[],
        });
        assert_eq!(
            Some("weight restoration failed"),
            refused.memory_op(&init).err
        );
    }

    #[test]
    fn wanted_is_only_slide_beside_a_checkpoint_folder() {
        assert!(crate::lane_host_memory::wanted("/tmp/ckpt", true));
        assert!(!crate::lane_host_memory::wanted("/tmp/ckpt", false));
        assert!(!crate::lane_host_memory::wanted("", true));
    }
}

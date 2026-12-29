//! Bank routing, composition and staged-lesson tests.
//!
//! Port of the mock backend from `zig/src/living/memory/safety_test.zig` and
//! the staged-lesson tests of `zig/src/living/memory/lesson_test.zig`; the
//! allocator-failure and save/reload tests wait on the persistence port.

use super::bank::Bank;
use super::journal;
use super::quant;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use super::types::{ArchSpec, Backend, Family, RawState, SnapHandle, TeachChunkInput};
use super::{gate, Error};

/// A deterministic backend: per-token hidden directions and states, snaps that only count.
///
/// Upstream: `safety_test.zig:13  pub const Mock`.
pub struct Mock {
    pub arch: ArchSpec,
    /// When set, each composed state's bytes are appended here.
    pub composed: Option<Rc<RefCell<Vec<u8>>>>,
    /// Snaps built and not yet dropped, shared with the test.
    pub snaps_alive: Rc<Cell<usize>>,
}

impl Mock {
    pub const fn spec() -> ArchSpec {
        ArchSpec {
            family: Family::Qwen35,
            hidden: 64,
            num_layers: 4,
            layer_lex: 1,
            layer_sem: 2,
            num_attn: 2,
            kv_heads: 2,
            head_dim: 32,
            rotary_dim: 16,
            rope_theta: 10_000_000.0,
            num_rec: 2,
            rec_heads: 2,
            rec_rows: 16,
            rec_cols: 16,
            conv_elems: 12,
        }
    }

    pub fn new() -> Mock {
        Mock {
            arch: Mock::spec(),
            composed: None,
            snaps_alive: Rc::new(Cell::new(0)),
        }
    }

    /// A mock with a caller-supplied geometry (e.g. pure-attention Llama).
    pub fn with_arch(arch: ArchSpec) -> Mock {
        Mock {
            arch,
            composed: None,
            snaps_alive: Rc::new(Cell::new(0)),
        }
    }

    /// A mock sharing a composed-byte capture buffer with the caller.
    pub fn with_capture(capture: Rc<RefCell<Vec<u8>>>) -> Mock {
        Mock {
            arch: Mock::spec(),
            composed: Some(capture),
            snaps_alive: Rc::new(Cell::new(0)),
        }
    }
}

impl Backend for Mock {
    fn arch(&self) -> ArchSpec {
        self.arch
    }

    fn extract_hidden(
        &mut self,
        ids: &[u32],
        _layer_lex: usize,
        _layer_sem: usize,
        out_lex: &mut [f32],
        out_sem: &mut [f32],
    ) -> Result<(), String> {
        let d = self.arch.hidden;
        for v in out_lex.iter_mut() {
            *v = 0.0;
        }
        for v in out_sem.iter_mut() {
            *v = 0.0;
        }
        for (k, &id) in ids.iter().enumerate() {
            out_lex[k * d ] = 4.0;
            out_lex[k * d + 1] = -3.0;
            out_lex[k * d + (4 + (id as usize % (d - 4)))] = 5.0;
            out_sem[k * d ] = 3.0;
            out_sem[k * d + 2] = -2.0;
            out_sem[k * d + (4 + (id as usize % (d - 4)))] = 5.0;
        }
        Ok(())
    }

    fn compile_state(
        &mut self,
        base: Option<&RawState>,
        ids: &[u32],
        out: &mut RawState,
    ) -> Result<(), String> {
        let off: usize = if let Some(b) = base { b.len as usize } else { 0 };
        for a in 0..self.arch.num_attn {
            for h in 0..self.arch.kv_heads {
                for (k, &id) in ids.iter().enumerate() {
                    let at = (h * ids.len() + k) * self.arch.head_dim;
                    for c in 0..self.arch.head_dim {
                        out.kv_k[a][at + c] =
                            quant::f32_to_bf16(((id as usize + c) % 17) as f32 * 0.1);
                        out.kv_v[a][at + c] =
                            quant::f32_to_bf16(((id as usize + c + 3) % 19) as f32 * 0.1);
                    }
                }
            }
            quant::rope_rotate_kv_bf16(
                &mut out.kv_k[a],
                self.arch.kv_heads,
                ids.len(),
                self.arch.head_dim,
                off,
                self.arch.rotary_dim,
                self.arch.rope_theta,
                false,
            );
        }
        for r in 0..self.arch.num_rec {
            if let Some(b) = base {
                out.rec_state[r].copy_from_slice(&b.rec_state[r]);
            }
            let first = ids[0] as usize;
            for (idx, v) in out.rec_state[r].iter_mut().enumerate() {
                *v += ((first + idx) % 7) as f32 * 0.05;
            }
            for (idx, v) in out.rec_conv[r].iter_mut().enumerate() {
                *v = quant::f32_to_bf16(((first + idx) % 5) as f32 * 0.1);
            }
        }
        Ok(())
    }

    fn build_snap(
        &mut self,
        composed: &RawState,
        suffix_ids: &[u32],
    ) -> Result<SnapHandle, String> {
        if let Some(out) = &self.composed {
            let mut out = out.borrow_mut();
            for k in &composed.kv_k {
                for v in k {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            for v in &composed.kv_v {
                for x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            for r in &composed.rec_state {
                for x in r {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            for c in &composed.rec_conv {
                for x in c {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        self.snaps_alive.set(self.snaps_alive.get() + 1);
        Ok(SnapHandle {
            saved: std::ptr::null_mut(),
            at: composed.len + suffix_ids.len() as u32,
        })
    }

    fn drop_snap(&mut self, _snap: SnapHandle) {
        self.snaps_alive.set(self.snaps_alive.get().saturating_sub(1));
    }
}

pub const CAL_IDS: [&[u32]; 3] = [
    &[0, 1, 2, 3, 4, 5],
    &[6, 7, 8, 9, 10, 11],
    &[12, 13, 14, 15, 16, 17],
];
pub const PREF_IDS: [u32; 4] = [1, 2, 3, 4];
pub const SUF_IDS: [u32; 2] = [5, 6];
pub const FACT_IDS: [u32; 5] = [30, 31, 32, 33, 34];

/// A calibrated bank with one taught fact (parent 7).
///
/// Upstream: `safety_test.zig:113  pub fn taught`.
pub fn taught() -> Bank {
    let mut b = Bank::new("/tmp/unused-tf-bank", Box::new(Mock::new()));
    b.ensure_calibrated(&CAL_IDS, &PREF_IDS, &SUF_IDS).unwrap();
    b.teach_chunk(TeachChunkInput {
        parent_id: 7,
        body_ids: &FACT_IDS,
        gate_ids: &FACT_IDS,
        is_small_fact: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    b
}

/// A calibrated bank in `dir` with one taught fact (parent 7) and, when `saved`, its file written.
///
/// Upstream: `safety_test.zig:113  pub fn taught`.
pub fn taught_in(dir: &str, saved: bool) -> Bank {
    taught_with(dir, saved, Mock::new())
}

/// `taught_in` with a caller-supplied backend mock.
pub fn taught_with(dir: &str, saved: bool, mock: Mock) -> Bank {
    let mut b = Bank::new(dir, Box::new(mock));
    b.ensure_calibrated(&CAL_IDS, &PREF_IDS, &SUF_IDS).unwrap();
    b.teach_chunk(TeachChunkInput {
        parent_id: 7,
        body_ids: &FACT_IDS,
        gate_ids: &FACT_IDS,
        is_small_fact: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    if saved {
        b.save().unwrap();
    }
    b
}

/// A unique temporary directory removed when dropped.
pub struct TempDir {
    pub path: String,
}

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tensorfold-living-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        TempDir {
            path: path.to_string_lossy().into_owned(),
        }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn hits(b: &mut Bank, q: &[u32]) -> bool {
    match b.route_and_compose(q).unwrap() {
        Some(snap) => {
            b.backend.drop_snap(snap);
            true
        }
        None => false,
    }
}

const MORE: [u32; 4] = [40, 41, 42, 43];
const ASK: [u32; 3] = [40, 41, 42];

// Upstream: `lesson_test.zig:14  test "bank lesson: staged units change no route, index or count until their lesson is published, then one version"`.
#[test]
fn bank_lesson_staged_units_change_no_route_index_or_count_until_their_lesson_is_published_then_one_version() {
    let mut b = taught();
    let v0 = b.version;
    let clusters = b.cluster_index.n_clusters;
    b.teach_chunk(TeachChunkInput {
        parent_id: 8,
        body_ids: &MORE,
        gate_ids: &MORE,
        is_small_fact: true,
        staged: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    b.teach_chunk(TeachChunkInput {
        parent_id: 8,
        body_ids: &MORE,
        gate_ids: &MORE,
        is_small_fact: true,
        staged: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    assert_eq!(v0, b.version);
    assert_eq!(1, b.units.len());
    assert_eq!(clusters, b.cluster_index.n_clusters);
    assert!(!hits(&mut b, &ASK)); // half a lesson, or a whole unpublished one, is never routed
    assert_eq!(2, b.publish_parent(8));
    assert_eq!(v0 + 1, b.version);
    assert_eq!(3, b.units.len());
    assert!(hits(&mut b, &ASK));
    assert_eq!(0, b.publish_parent(8)); // nothing left staged: no new version
    assert_eq!(v0 + 1, b.version);
}

// Upstream: `lesson_test.zig:40  test "bank lesson: a staged lesson forgotten before publication is never seen and frees its units"`.
#[test]
fn bank_lesson_a_staged_lesson_forgotten_before_publication_is_never_seen_and_frees_its_units() {
    let mut b = taught();
    b.teach_chunk(TeachChunkInput {
        parent_id: 8,
        body_ids: &MORE,
        gate_ids: &MORE,
        is_small_fact: true,
        staged: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    assert_eq!(1, b.forget_parent(8));
    assert_eq!(0, b.staged.len());
    assert_eq!(0, b.publish_parent(8));
    assert!(!hits(&mut b, &ASK));
}

// Port-added: bank calibration, teaching, routing and conflict search work end to end.
#[test]
fn port_added_bank_teaches_routes_and_finds_conflicts_without_persistence() {
    let mut b = taught();
    assert!(b.calibrated);
    assert!(b.has_units());
    assert_eq!(1, b.active_unit_count());
    assert_eq!(7, b.max_parent_id());
    assert_eq!(b.units.len(), 1);
    assert_eq!(b.units[0].kv.len(), Mock::spec().num_attn);
    assert_eq!(b.units[0].rec.len(), Mock::spec().num_rec);

    // A small-fact query with the same tokens conflicts with parent 7.
    let conflicts = b.find_conflict_parents(&FACT_IDS, 4).unwrap();
    assert_eq!(conflicts.len(), 1);
    assert_eq!(conflicts[0].parent_id, 7);

    // Routing the taught fact produces a snapshot.
    let snap = b.route_and_compose(&FACT_IDS).unwrap().expect("taught fact routes");
    assert!(snap.at > 0);
    b.backend.drop_snap(snap);

    // Composing the fact alone reproduces the body's recurrent state exactly.
    let mut body = RawState::new(Mock::spec(), FACT_IDS.len() as u32);
    let arch = Mock::spec();
    let mut mock = Mock::new();
    mock.compile_state(Some(b.prefix_state.as_ref().unwrap()), &FACT_IDS, &mut body)
        .unwrap();
    let out = b.compose_raw_state(&[0]).unwrap();
    let pref = b.prefix_state.as_ref().unwrap();
    for r in 0..arch.num_rec {
        for ((&got, &p), &s) in out.rec_state[r]
            .iter()
            .zip(pref.rec_state[r].iter())
            .zip(body.rec_state[r].iter())
        {
            assert_eq!((1.0f32.mul_add(s - p, p)).to_bits(), got.to_bits());
        }
        assert_eq!(out.rec_conv[r], body.rec_conv[r]);
    }

    // Supersede, reinforce and forget update the active set and version.
    let v = b.version;
    assert_eq!(1, b.supersede_parent(7, 9));
    assert_eq!(b.version, v + 1);
    assert_eq!(0, b.active_unit_count());
    assert_eq!(0, b.reinforce_parent(7));
    assert_eq!(1, b.forget_parent(7));
    assert_eq!(0, b.units.len());
}

// Port-added: errors mirror the Zig error names.
#[test]
fn port_added_bank_errors_match_upstream_names() {
    let mut b = Bank::new("/tmp/unused-tf-bank", Box::new(Mock::new()));
    assert_eq!(
        b.teach_chunk(TeachChunkInput {
            parent_id: 1,
            body_ids: &[1],
            gate_ids: &[1],
            ..TeachChunkInput::default()
        }),
        Err(Error::BankNotCalibrated)
    );
    b.ensure_calibrated(&[], &PREF_IDS, &SUF_IDS).unwrap_err();
    assert_eq!(Error::EmptyCalibration.to_string(), "EmptyCalibration");
    let _ = gate::RouteConfig::default();
}

/// Mirrors `memory/memory.zig:105` "memory bank: end-to-end teach, route,
/// compose, safetensors save/reload (zero plaintext), and forget".
#[test]
fn memory_bank_end_to_end_teach_route_compose_save_reload_and_forget() {
    let tmp = TempDir::new("memory-bank");
    let mock = Mock::new();
    let snaps = mock.snaps_alive.clone();
    let mut b = Bank::new(&tmp.path, Box::new(mock));
    b.ensure_calibrated(&CAL_IDS, &PREF_IDS, &SUF_IDS).unwrap();
    let fact = [30u32, 31, 32, 33, 34];
    b.teach_chunk(TeachChunkInput {
        parent_id: 7,
        body_ids: &fact,
        gate_ids: &fact,
        is_small_fact: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    let written = b.save().unwrap();
    assert!(written > 0);

    // Reload cleanly into a brand new Bank purely from living-weights.safetensors.
    let mut b2 = Bank::new(&tmp.path, Box::new(Mock::new()));
    assert!(b2.load_if_present().unwrap());
    assert_eq!(1, b2.units.len());

    // Matching query triggers and builds Snap of length prefix(4) + unit(5) + suffix(2) = 11.
    let q_hit = [30u32, 31, 32];
    let snap = b2.route_and_compose(&q_hit).unwrap().expect("memory hit");
    assert_eq!(11, snap.at);
    b2.backend.drop_snap(snap);
    assert_eq!(0, snaps.get());

    // Unrelated query does NOT trigger -> None (zero drift).
    let q_miss = [45u32, 46, 47];
    assert!(b2.route_and_compose(&q_miss).unwrap().is_none());

    // Standing policy activates EVEN on unrelated queries, survives save/reload, and reverts on forget.
    let pol = [50u32, 51, 52];
    b2.teach_chunk(TeachChunkInput {
        parent_id: 9,
        body_ids: &pol,
        gate_ids: &[],
        is_standing: true,
        ..TeachChunkInput::default()
    })
    .unwrap();
    b2.save().unwrap();
    let mut b3 = Bank::new(&tmp.path, Box::new(Mock::new()));
    assert!(b3.load_if_present().unwrap());
    let snap_pol = b3
        .route_and_compose(&q_miss)
        .unwrap()
        .expect("standing hit");
    assert_eq!(4 + 3 + 2, snap_pol.at);
    b3.backend.drop_snap(snap_pol);
    assert_eq!(1, b3.forget_parent(9));
    assert!(b3.route_and_compose(&q_miss).unwrap().is_none());

    // Exact deletion removes unit and deletes living-weights.safetensors.
    assert_eq!(1, b3.forget_parent(7));
    assert_eq!(0, b3.save().unwrap());
    assert!(!b3.has_units());
}

/// Mirrors `memory/memory.zig:218` "memory bank(v6): delta journal replay,
/// temporal belief revision + undo restore, sleep-time consolidation, and
/// pure-attention (num_rec=0)".
#[test]
fn memory_bank_v6_delta_journal_revision_consolidation_and_pure_attention() {
    let cal_a = [0u32, 1, 2, 3, 4, 5];
    let cal_b = [6u32, 7, 8, 9, 10, 11];
    let cal_c = [12u32, 13, 14, 15, 16, 17];
    let cal_ids = [&cal_a[..], &cal_b[..], &cal_c[..]];

    // Part A: hybrid bank: save, delta, supersession, reload replay, undo restore, consolidation.
    {
        let tmp = TempDir::new("memory-bank-v6");
        let mut b = Bank::new(&tmp.path, Box::new(Mock::new()));
        b.ensure_calibrated(&cal_ids, &PREF_IDS, &SUF_IDS).unwrap();

        // 1. Teach old belief (pid=1, 5 tokens) and write base safetensors.
        let old_ids = [30u32, 31, 32, 33, 34];
        b.teach_chunk(TeachChunkInput {
            parent_id: 1,
            body_ids: &old_ids,
            gate_ids: &old_ids,
            is_small_fact: true,
            ..TeachChunkInput::default()
        })
        .unwrap();
        b.save().unwrap();
        assert!(b.base_saved);
        assert_eq!(0, b.pending_deltas);

        // 2. Teach new belief (pid=2, 7 tokens) on overlapping entities -> conflict detector finds pid=1.
        let new_ids = [30u32, 31, 32, 35, 36, 37, 38];
        let conflicts = b.find_conflict_parents(&new_ids, 4).unwrap();
        assert_eq!(1, conflicts.len());
        assert_eq!(1, conflicts[0].parent_id);
        b.teach_chunk(TeachChunkInput {
            parent_id: 2,
            body_ids: &new_ids,
            gate_ids: &new_ids,
            is_small_fact: true,
            ..TeachChunkInput::default()
        })
        .unwrap();
        b.save().unwrap(); // appends to living-weights.delta
        assert_eq!(1, b.pending_deltas);

        assert_eq!(1, b.supersede_parent(1, 2));
        b.persist_tombstone(journal::DeltaOp::SupersedeParent, 1, 2)
            .unwrap();
        assert_eq!(2, b.pending_deltas);

        // 3. Reload into fresh Bank -> replays delta journal and activates ONLY pid=2 (len = 4 + 7 + 2 = 13).
        let mut b2 = Bank::new(&tmp.path, Box::new(Mock::new()));
        assert!(b2.load_if_present().unwrap());
        assert_eq!(1, b2.active_unit_count());
        let q = [30u32, 31, 32];
        let s_new = b2.route_and_compose(&q).unwrap().expect("new belief");
        assert_eq!(4 + 7 + 2, s_new.at);
        b2.backend.drop_snap(s_new);

        // 4. Undo/delete pid=2 -> automatically restores pid=1 (len = 4 + 5 + 2 = 11).
        assert_eq!(1, b2.forget_parent(2));
        let s_old = b2.route_and_compose(&q).unwrap().expect("restored belief");
        assert_eq!(4 + 5 + 2, s_old.at);
        b2.backend.drop_snap(s_old);

        // 5. Teach 2 standing policies -> consolidation builds spectral skill_rec and compacts deltas.
        let pol1 = [50u32, 51, 52];
        let pol2 = [53u32, 54, 55];
        b2.teach_chunk(TeachChunkInput {
            parent_id: 10,
            body_ids: &pol1,
            gate_ids: &[],
            is_standing: true,
            ..TeachChunkInput::default()
        })
        .unwrap();
        b2.teach_chunk(TeachChunkInput {
            parent_id: 11,
            body_ids: &pol2,
            gate_ids: &[],
            is_standing: true,
            ..TeachChunkInput::default()
        })
        .unwrap();
        let rep = b2.consolidate(true, true).unwrap();
        assert_eq!(2, rep.consolidated_policies);
        assert_eq!(2, b2.skill_rec.len());
        assert_eq!(0, b2.pending_deltas);

        // Reload after consolidation -> skill_rec survives pure-safetensors reload.
        let mut b3 = Bank::new(&tmp.path, Box::new(Mock::new()));
        assert!(b3.load_if_present().unwrap());
        assert_eq!(2, b3.skill_rec.len());
        assert_eq!(2, b3.skill_policy_count);
    }

    // Part B: pure-attention Transformer (family = Llama, num_rec = 0) end-to-end save/reload/route.
    {
        let llama = ArchSpec {
            family: Family::Llama,
            hidden: 64,
            num_layers: 4,
            layer_lex: 1,
            layer_sem: 2,
            num_attn: 4,
            kv_heads: 2,
            head_dim: 32,
            rotary_dim: 32,
            rope_theta: 500_000.0,
            num_rec: 0,
            rec_heads: 0,
            rec_rows: 0,
            rec_cols: 0,
            conv_elems: 0,
        };
        let tmp = TempDir::new("memory-bank-llama");
        let mut bl = Bank::new(&tmp.path, Box::new(Mock::with_arch(llama)));
        bl.ensure_calibrated(&cal_ids, &PREF_IDS, &SUF_IDS).unwrap();
        let f_ids = [30u32, 31, 32, 33];
        bl.teach_chunk(TeachChunkInput {
            parent_id: 1,
            body_ids: &f_ids,
            gate_ids: &f_ids,
            is_small_fact: true,
            ..TeachChunkInput::default()
        })
        .unwrap();
        assert!(bl.save().unwrap() > 0);

        let mut bl2 = Bank::new(&tmp.path, Box::new(Mock::with_arch(llama)));
        assert!(bl2.load_if_present().unwrap());
        let s = bl2
            .route_and_compose(&[30u32, 31, 32])
            .unwrap()
            .expect("llama hit");
        assert_eq!(4 + 4 + 2, s.at);
        bl2.backend.drop_snap(s);
    }
}

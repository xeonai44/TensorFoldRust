//! Bank routing, composition and staged-lesson tests.
//!
//! Port of the mock backend from `zig/src/living/memory/safety_test.zig` and
//! the staged-lesson tests of `zig/src/living/memory/lesson_test.zig`; the
//! allocator-failure and save/reload tests wait on the persistence port.

use super::bank::Bank;
use super::quant;
use std::cell::RefCell;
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
        }
    }

    /// A mock sharing a composed-byte capture buffer with the caller.
    pub fn with_capture(capture: Rc<RefCell<Vec<u8>>>) -> Mock {
        Mock {
            arch: Mock::spec(),
            composed: Some(capture),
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
        Ok(SnapHandle {
            saved: std::ptr::null_mut(),
            at: composed.len + suffix_ids.len() as u32,
        })
    }

    fn drop_snap(&mut self, _snap: SnapHandle) {}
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

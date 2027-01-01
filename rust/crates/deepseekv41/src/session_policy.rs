//! Bounded-state host policy for parked DeepSeek V4.1 snapshots.
//!
//! Port of the host-device-free slices left around
//! `zig/src/families/deepseek_v41/session_snapshot.zig:22-24` (`Snap.bounded`
//! over `kv.sessions.store.Bounded`) and `sessions_gpu.zig:345-361`
//! (`Sessions.uploadBlobs` validation/publication order), plus the non-device
//! walks of `review_session_test.zig:5` (bounded restore refusal) and
//! `review_session_test.zig:44` (physical snapshot policy count).
//!
//! Labelled adaptations:
//! - Upstream's `*Snap` + `store.Bounded` vtable pointer becomes an owned
//!   [`ParkedSnap`] implementing the safe core [`Bounded`] trait; `release`
//!   clears the owned byte buffer instead of freeing through `owner.gpa`.
//! - The device upload loop (`sessions_gpu.zig:348-353`) and `dsRestored`
//!   (`:339-343`) are not part of this host plan: [`plan_upload`] validates the
//!   complete image first and only then resolves each piece blob and the slot
//!   metadata a publication would write. No state is mutated on refusal.
//! - `uploadSnap`'s GPU copy loop (`:322-328`) and `snapshot`'s device
//!   downloads (`:300-320`) stay CUDA/Sessions gaps.

use tensorfold_core::session_disk::OwnedBlob;
use tensorfold_core::session_store::{Bounded, BoundedError};

use crate::session_codec::{self, Blob, Metadata, Piece, SessionView, Stash};
use crate::session_snapshot::Snap;

/// A parked snapshot bound to the store's bounded-state policy
/// (`session_snapshot.zig:22  pub fn bounded`).
///
/// `logical_bytes` is `None` for a raw `bounded()` and `Some(snap.measure)`
/// after `save` sets it (`sessions_gpu.zig:372-374`/`:392-394`).
pub struct ParkedSnap {
    pub snap: Snap,
    /// `(role, byte length)` in the owner's piece order
    /// (`sessions_gpu.zig:81  Piece`).
    pub pieces: Vec<(String, usize)>,
    pub logical_bytes: Option<u64>,
    pub released: bool,
}

impl ParkedSnap {
    /// `Snap.bounded` without a store save: no logical size hint yet.
    #[must_use]
    pub fn bounded(snap: Snap, pieces: Vec<(String, usize)>) -> ParkedSnap {
        ParkedSnap {
            snap,
            pieces,
            logical_bytes: None,
            released: false,
        }
    }

    /// The policy `Sessions.save` stores: `logical_bytes = snap.measure`.
    #[must_use]
    pub fn saved(snap: Snap, pieces: Vec<(String, usize)>) -> ParkedSnap {
        let logical_bytes = Some(snap.measure);
        ParkedSnap {
            snap,
            pieces,
            logical_bytes,
            released: false,
        }
    }

    /// `Snap.nbytes` (`session_snapshot.zig:26-29`): the struct's own size plus
    /// its complete byte payload, independent of the logical `measure`.
    #[must_use]
    pub fn physical_nbytes(&self) -> u64 {
        self.snap.nbytes()
    }
}

impl Bounded for ParkedSnap {
    fn nbytes(&self) -> u64 {
        self.physical_nbytes()
    }

    fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
        let blobs = self
            .snap
            .blobs(&self.pieces)
            .map_err(|e| BoundedError(e.to_string()))?;
        Ok(blobs
            .into_iter()
            .map(|b| OwnedBlob {
                name: b.name,
                bytes: b.bytes,
            })
            .collect())
    }

    fn release(&mut self) {
        // Ownership replaces `gpa.free(p.bytes); gpa.destroy(p)`
        // (`session_snapshot.zig:68-73`): clear the payload and mark released.
        self.snap.bytes.clear();
        self.snap.bytes.shrink_to_fit();
        self.released = true;
    }

    fn logical_bytes(&self) -> Option<u64> {
        self.logical_bytes
    }
}

/// Why a bounded-state upload plan was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// `session_codec.validate` refused the image (`error.BadBlob`).
    BadBlob,
    /// A declared piece had no blob in the validated image (upstream's
    /// `unreachable` at `sessions_gpu.zig:351`; unreachable after `validate`,
    /// returned safely here).
    MissingPiece,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PlanError::BadBlob => "BadBlob",
            PlanError::MissingPiece => "MissingPiece",
        })
    }
}

impl std::error::Error for PlanError {}

/// The host effect of `Sessions.uploadBlobs` (`sessions_gpu.zig:345-361`)
/// after the device address/copy step is removed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UploadPlan {
    /// `(role, bytes)` for each declared piece, in declaration order: the
    /// copies the runner would upload.
    pub pieces: Vec<(String, Vec<u8>)>,
    /// Slot state the validated metadata publishes (`:355-358`).
    pub pos: u64,
    pub tail: [u32; session_codec::MAX_NGRAM],
    pub tail_len: usize,
    pub stash: Stash,
    /// The drafter's restored context start, `pos - ds` (`:359`).
    pub ds_valid: u64,
}

/// Validate a complete bounded-state image and resolve what publication would
/// write. Refusals happen before any plan is produced, mirroring
/// `session_codec.validate` before the `upload` loop (`sessions_gpu.zig:346`).
///
/// # Errors
/// [`PlanError::BadBlob`] for any refusal from [`session_codec::validate`].
pub fn plan_upload(view: &SessionView<'_>, blobs: &[Blob<'_>]) -> Result<UploadPlan, PlanError> {
    let m: Metadata = session_codec::validate(view, blobs).map_err(|_| PlanError::BadBlob)?;
    let mut pieces = Vec::with_capacity(view.pieces.len());
    for pc in view.pieces {
        let blob = blobs
            .iter()
            .find(|b| b.name == pc.role)
            .ok_or(PlanError::MissingPiece)?;
        pieces.push((pc.role.to_owned(), blob.bytes.to_vec()));
    }
    Ok(UploadPlan {
        pieces,
        pos: m.pos,
        tail: m.tail,
        tail_len: m.tail_len,
        stash: m.stash,
        ds_valid: m.pos.saturating_sub(m.ds),
    })
}

/// A convenience wrapper over a piece list resolved for a snapshot owner.
///
/// # Errors
/// [`PlanError`] as [`plan_upload`].
pub fn plan_restore(view: &SessionView<'_>, blobs: &[Blob<'_>]) -> Result<UploadPlan, PlanError> {
    plan_upload(view, blobs)
}

/// Role/len pairs from the session codec's [`Piece`] list.
#[must_use]
pub fn piece_lengths(pieces: &[Piece<'_>]) -> Vec<(String, usize)> {
    pieces.iter().map(|p| (p.role.to_owned(), p.len)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::session_codec::{CED_AT, DS_AT, MAX_NGRAM, RING, SLOT_BYTES};

    fn snap_with(bytes: Vec<u8>, measure: u64) -> Snap {
        Snap {
            bytes,
            pos: 0,
            tail: [0; MAX_NGRAM],
            tail_len: 0,
            stash: Stash::default(),
            ds_rows: 0,
            measure,
        }
    }

    /// Mirrors `review_session_test.zig:44 test "Completion ownership:
    /// physical snapshot policy counts its complete payload and metadata"`:
    /// `Snap.bounded().vtable.nbytes` is `@sizeOf(Snap) + bytes.len`, not the
    /// logical `measure`.
    #[test]
    fn physical_snapshot_policy_counts_its_complete_payload_and_metadata() {
        let len = 5_992_448usize;
        let measure = 3_002_712u64;
        let p = snap_with(vec![0; len], measure);
        let mut bound = ParkedSnap::bounded(p, Vec::new());
        assert_eq!(
            Bounded::nbytes(&bound),
            len as u64 + std::mem::size_of::<Snap>() as u64
        );
        assert_eq!(Bounded::logical_bytes(&bound), None);
        // `Sessions.save` sets logical_bytes = measure without changing the
        // physical count (`sessions_gpu.zig:373`).
        bound.logical_bytes = Some(measure);
        assert_eq!(Bounded::logical_bytes(&bound), Some(measure));
        assert_eq!(
            Bounded::nbytes(&bound),
            len as u64 + std::mem::size_of::<Snap>() as u64
        );
        let saved = ParkedSnap::saved(snap_with(vec![0; len], measure), Vec::new());
        assert_eq!(Bounded::logical_bytes(&saved), Some(measure));
        assert_eq!(
            Bounded::nbytes(&saved),
            len as u64 + std::mem::size_of::<Snap>() as u64
        );
    }

    /// Mirrors `review_session_test.zig:5 test "Completion ownership: bounded
    /// restore rejects missing duplicate and impossible metadata before
    /// publication"`: every refusal produces no plan, so slot state (here the
    /// candidate publication) is never reached.
    #[test]
    fn bounded_restore_rejects_missing_duplicate_and_impossible_metadata_before_publication() {
        let cfg = Config::default();
        let pieces = [Piece {
            role: "s.L0.swa.s",
            len: 8,
            stride: 0,
        }];
        let view = SessionView {
            vocab: cfg.vocab,
            capacity: 64,
            replay: false,
            window: u64::from(cfg.window),
            pieces: &pieces,
        };
        let mut bytes = [0u8; SLOT_BYTES];
        bytes[0..8].copy_from_slice(&8u64.to_le_bytes());
        // missing piece: only `slot`, while the session declares `s.L0.swa.s`
        fn slot_blob(bytes: &[u8]) -> Blob<'_> {
            Blob {
                name: "slot",
                bytes,
            }
        }
        assert_eq!(
            plan_upload(&view, &[slot_blob(&bytes)]),
            Err(PlanError::BadBlob)
        );
        // duplicate blob with no pieces declared
        let empty_view = SessionView {
            pieces: &[],
            ..view
        };
        assert_eq!(
            plan_upload(&empty_view, &[slot_blob(&bytes), slot_blob(&bytes)]),
            Err(PlanError::BadBlob)
        );
        // drafter rows past the position
        bytes[DS_AT..DS_AT + 8].copy_from_slice(&9u64.to_le_bytes());
        assert_eq!(
            plan_upload(&empty_view, &[slot_blob(&bytes)]),
            Err(PlanError::BadBlob)
        );
        bytes[DS_AT..DS_AT + 8].copy_from_slice(&0u64.to_le_bytes());
        // stash from ahead of hi
        bytes[CED_AT..CED_AT + 8].copy_from_slice(&9u64.to_le_bytes());
        bytes[CED_AT + 8..CED_AT + 16].copy_from_slice(&8u64.to_le_bytes());
        assert_eq!(
            plan_upload(&empty_view, &[slot_blob(&bytes)]),
            Err(PlanError::BadBlob)
        );
    }

    /// Port-added: a valid bounded image resolves the piece copies and the
    /// published slot fields in declaration order (`sessions_gpu.zig:345-360`).
    #[test]
    fn valid_bounded_image_plan_publishes_piece_copies_and_slot_fields() {
        let mut bytes = [0u8; SLOT_BYTES];
        bytes[0..8].copy_from_slice(&13u64.to_le_bytes());
        bytes[8..16].copy_from_slice(&1u64.to_le_bytes());
        bytes[16..20].copy_from_slice(&7u32.to_le_bytes());
        bytes[CED_AT..CED_AT + 8].copy_from_slice(&5u64.to_le_bytes());
        bytes[CED_AT + 8..CED_AT + 16].copy_from_slice(&13u64.to_le_bytes());
        for i in 0..RING as usize {
            let off = CED_AT + 16 + 4 * i;
            bytes[off..off + 4].copy_from_slice(&7u32.to_le_bytes());
        }
        bytes[DS_AT..DS_AT + 8].copy_from_slice(&4u64.to_le_bytes());
        let pieces = [
            Piece {
                role: "s.a",
                len: 3,
                stride: 0,
            },
            Piece {
                role: "s.b",
                len: 2,
                stride: 0,
            },
        ];
        let view = SessionView {
            vocab: 100,
            capacity: 64,
            replay: true,
            window: 128,
            pieces: &pieces,
        };
        let a = [1u8, 2, 3];
        let b = [4u8, 5];
        let blobs = [
            Blob {
                name: "slot",
                bytes: &bytes,
            },
            Blob {
                name: "s.b",
                bytes: &b,
            },
            Blob {
                name: "s.a",
                bytes: &a,
            },
        ];
        let plan = plan_upload(&view, &blobs).unwrap();
        assert_eq!(
            plan.pieces,
            vec![
                ("s.a".to_owned(), vec![1, 2, 3]),
                ("s.b".to_owned(), vec![4, 5]),
            ]
        );
        assert_eq!(plan.pos, 13);
        assert_eq!(plan.tail_len, 1);
        assert_eq!(plan.tail[0], 7);
        assert_eq!(plan.stash.from, 5);
        assert_eq!(plan.stash.hi, 13);
        assert_eq!(plan.ds_valid, 9);
    }

    /// Port-added: the bounded policy blobs match `Snap.blobs` (each piece in
    /// order, then the fixed-size `slot` blob) and `release` clears the owned
    /// payload.
    #[test]
    fn bounded_policy_exposes_snapshot_blobs_and_release_clears_payload() {
        let mut snap = snap_with(vec![7; 8], 8);
        snap.pos = 9;
        let pieces = vec![("s.L2.carry".to_owned(), 8usize)];
        let mut bound = ParkedSnap::bounded(snap, pieces.clone());
        let before = bound.snap.blobs(&pieces).unwrap();
        let got = bound.blobs().unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].name, before[0].name);
        assert_eq!(got[0].bytes, before[0].bytes);
        assert_eq!(got[1].name, "slot");
        assert_eq!(got[1].bytes.len(), SLOT_BYTES);
        assert_eq!(got[1].bytes, before[1].bytes);
        assert_eq!(
            piece_lengths(&[Piece {
                role: "s.L2.carry",
                len: 8,
                stride: 0,
            }]),
            pieces
        );
        bound.release();
        assert!(bound.released);
        assert!(bound.snap.bytes.is_empty());
        assert_eq!(Bounded::nbytes(&bound), std::mem::size_of::<Snap>() as u64);
    }
}

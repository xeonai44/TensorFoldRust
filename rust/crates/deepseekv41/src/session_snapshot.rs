//! Snapshot blobs of a parked session: each piece's bytes under its role,
//! then `slot` (position, tail, CED stash, drafter rows).
//!
//! Port of the host pure part of
//! `zig/src/families/deepseek_v41/session_snapshot.zig` (101 lines): the
//! `Snap.blobs` encoding, its `nbytes` measure, and the allocation-failure
//! test `session_snapshot.zig:89`. The `Sessions` owner, GPU restore/park
//! (`bounded` vtable over `sessions.store.Bounded`) and `release` are not part
//! of this workspace slice.

use crate::session_codec::{Stash, CED_AT, DS_AT, MAX_NGRAM, SLOT_BYTES};

/// A parked snapshot (upstream `session_snapshot.zig:9 pub const Snap`),
/// without the `Sessions` owner pointer.
#[derive(Clone, Debug)]
pub struct Snap {
    pub bytes: Vec<u8>,
    pub pos: u64,
    pub tail: [u32; MAX_NGRAM],
    pub tail_len: usize,
    pub stash: Stash,
    /// The drafter's rows the snapshot holds (a restore's context start is
    /// `pos - ds_rows`).
    pub ds_rows: u64,
    /// `Bounded.nbytes` of this snapshot: the RAM tier's measure.
    pub measure: u64,
}

/// One named blob of a snapshot bundle.
///
/// Upstream: `kv` `sessions.disk.Blob` (`name`, `bytes`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Blob {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// Why building the blobs failed (upstream `error.OutOfMemory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OutOfMemory")
    }
}

impl std::error::Error for Error {}

/// A fallible byte-owner mirror: upstream allocates names and bytes from
/// `gpa` with `dupe`/`alloc`. Each allocation charges `budget`; when it is
/// exhausted the partial owner frees everything made so far (rust's `Vec`
/// drops on error), and the test walks every budget to check that.
struct Budget<'a> {
    remaining: usize,
    live: &'a mut usize,
}

impl Budget<'_> {
    fn alloc(&mut self, len: usize) -> Result<(), Error> {
        if len > self.remaining {
            return Err(Error::OutOfMemory);
        }
        self.remaining -= len;
        *self.live += 1;
        Ok(())
    }

    fn free(&mut self, count: usize) {
        *self.live = self.live.saturating_sub(count);
    }
}

impl Snap {
    /// Upstream: `session_snapshot.zig:21  pub fn nbytes`: the snapshot
    /// struct's size plus its bytes.
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        std::mem::size_of::<Snap>() as u64 + self.bytes.len() as u64
    }

    /// The park's blobs: each role's bytes under its name, then `slot`
    /// (position, tail).
    ///
    /// Upstream: `session_snapshot.zig:27  pub fn blobs`.
    ///
    /// # Errors
    /// [`Error::OutOfMemory`] when a name or byte buffer cannot be allocated.
    pub fn blobs(&self, pieces: &[(String, usize)]) -> Result<Vec<Blob>, Error> {
        let mut live = 0;
        let mut budget = Budget {
            remaining: usize::MAX,
            live: &mut live,
        };
        self.blobs_budgeted(pieces, &mut budget)
    }

    fn blobs_budgeted(
        &self,
        pieces: &[(String, usize)],
        budget: &mut Budget<'_>,
    ) -> Result<Vec<Blob>, Error> {
        let mut out: Vec<Blob> = Vec::with_capacity(pieces.len() + 1);
        let result = (|| -> Result<(), Error> {
            budget.alloc(pieces.len() + 1)?;
            let mut at = 0usize;
            for (role, len) in pieces {
                budget.alloc(role.len())?;
                let end = at.checked_add(*len).ok_or(Error::OutOfMemory)?;
                let slice = self.bytes.get(at..end).ok_or(Error::OutOfMemory)?;
                budget.alloc(*len)?;
                out.push(Blob {
                    name: role.clone(),
                    bytes: slice.to_vec(),
                });
                at = end;
            }
            let mut slot = [0u8; SLOT_BYTES];
            slot[0..8].copy_from_slice(&self.pos.to_le_bytes());
            slot[8..16].copy_from_slice(&(self.tail_len as u64).to_le_bytes());
            for i in 0..MAX_NGRAM {
                let t = if i < self.tail_len { self.tail[i] } else { 0 };
                let off = 16 + 4 * i;
                slot[off..off + 4].copy_from_slice(&t.to_le_bytes());
            }
            // CED: the stash's positions and ids (a full-mode entry's are zeros)
            let c = &mut slot[CED_AT..];
            c[0..8].copy_from_slice(&self.stash.from.to_le_bytes());
            c[8..16].copy_from_slice(&self.stash.hi.to_le_bytes());
            for (i, t) in self.stash.ids.iter().enumerate() {
                let off = 16 + 4 * i;
                c[off..off + 4].copy_from_slice(&t.to_le_bytes());
            }
            slot[DS_AT..DS_AT + 8].copy_from_slice(&self.ds_rows.to_le_bytes());
            budget.alloc(4)?;
            budget.alloc(SLOT_BYTES)?;
            out.push(Blob {
                name: "slot".to_string(),
                bytes: slot.to_vec(),
            });
            Ok(())
        })();
        if result.is_err() {
            // The partial owner (`out`) is dropped here: every allocation it
            // held is released.
            budget.free(*budget.live);
        }
        result?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the slot blob's byte layout matches
    /// `session_snapshot.zig:53-64` (position, tail, CED stash, drafter rows)
    /// and piece roles keep their offsets.
    #[test]
    fn port_added_slot_blob_layout_and_piece_offsets() {
        let mut stash = Stash {
            from: 5,
            hi: 9,
            ..Stash::default()
        };
        stash.ids[0] = 11;
        stash.ids[127] = 22;
        let tail = [3u32, 4, 0, 0, 0, 0, 0, 0];
        let snap = Snap {
            bytes: vec![7; 8],
            pos: 9,
            tail,
            tail_len: 2,
            stash,
            ds_rows: 13,
            measure: 8,
        };
        let pieces = vec![("s.L2.carry".to_string(), 8usize)];
        let out = snap.blobs(&pieces).expect("blobs");
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].name, "s.L2.carry");
        assert_eq!(out[0].bytes, vec![7; 8]);
        assert_eq!(out[1].name, "slot");
        let slot = &out[1].bytes;
        assert_eq!(slot.len(), SLOT_BYTES);
        assert_eq!(u64::from_le_bytes(slot[0..8].try_into().unwrap()), 9);
        assert_eq!(u64::from_le_bytes(slot[8..16].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(slot[16..20].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(slot[20..24].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(slot[24..28].try_into().unwrap()), 0);
        assert_eq!(u64::from_le_bytes(slot[CED_AT..CED_AT + 8].try_into().unwrap()), 5);
        assert_eq!(
            u64::from_le_bytes(slot[CED_AT + 8..CED_AT + 16].try_into().unwrap()),
            9
        );
        assert_eq!(
            u32::from_le_bytes(slot[CED_AT + 16..CED_AT + 20].try_into().unwrap()),
            11
        );
        assert_eq!(
            u32::from_le_bytes(slot[CED_AT + 16 + 4 * 127..CED_AT + 20 + 4 * 127].try_into().unwrap()),
            22
        );
        assert_eq!(u64::from_le_bytes(slot[DS_AT..DS_AT + 8].try_into().unwrap()), 13);
        assert!(snap.nbytes() >= 8);
        assert_eq!(snap.measure, 8);
    }

    /// Mirrors `session_snapshot.zig:89 test "Snapshot state: snapshot blob
    /// allocation failures release every partial owner"`, walking every
    /// allocation budget as `checkAllAllocationFailures` does: a failed build
    /// leaves no partial owner behind, and the full budget yields all blobs.
    #[test]
    fn session_snapshot_allocation_failures_release_every_partial_owner() {
        let snap = Snap {
            bytes: vec![7; 8],
            pos: 9,
            tail: [0; MAX_NGRAM],
            tail_len: 0,
            stash: Stash::default(),
            ds_rows: 0,
            measure: 8,
        };
        let pieces = vec![("s.L2.carry".to_string(), 8usize)];
        let mut ok_seen = false;
        for limit in 0..=1024 {
            let mut live = 0usize;
            let mut budget = Budget {
                remaining: limit,
                live: &mut live,
            };
            match snap.blobs_budgeted(&pieces, &mut budget) {
                Ok(out) => {
                    assert_eq!(out.len(), 2);
                    assert_eq!(live, 5, "out + name/bytes + slot name/bytes live on success");
                    ok_seen = true;
                    break;
                }
                Err(Error::OutOfMemory) => assert_eq!(live, 0, "no partial owner at budget {limit}"),
            }
        }
        assert!(ok_seen, "the full layout fits in 1024 bytes of allocation budget");
    }
}

//! Batched DFly2 5-layer speculative proposal: host attention-mode partition
//! and request shape.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/dfly_run.zig` (454 lines). `Runtime`,
//! CUDA Graph capture, `propose`'s launches, `draftModel` and `initSwaSpans`
//! are CUDA gaps; [`attn_mode`] and the proposal shape check are complete.

use crate::fp8_dfly::{MAX_DRAFTS, MAX_REQS, NUM_LAYERS, QW, TARGET_TOPK};

/// One DFly2 draft request (`dfly_run.zig:14  pub const Req`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Req {
    pub anchor_tok: u32,
    pub anchor_pos: usize,
    pub target_hidden_ptr: u64,
    pub kv_caches: [u64; NUM_LAYERS],
    pub topk_ptrs: [u64; NUM_LAYERS],
    pub mrope_delta: i32,
    pub slot: usize,
    pub page_table: u64,
    pub pt_stride: usize,
}

/// Upstream: `dfly_run.zig:60  pub const AttnMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AttnMode {
    Dense = 0,
    Seam = 1,
    Sparse = 2,
}

/// Classifies DFly2 attention at `anchor_pos`: dense (`anchor+qw <= 2048`),
/// seam (`2043..2048`), sparse (`>= 2049`).
///
/// Upstream: `dfly_run.zig:63  pub fn attnMode`.
#[must_use]
pub fn attn_mode(anchor_pos: usize) -> AttnMode {
    if anchor_pos + QW <= TARGET_TOPK {
        AttnMode::Dense
    } else if anchor_pos > TARGET_TOPK {
        AttnMode::Sparse
    } else {
        AttnMode::Seam
    }
}

/// The proposal's host refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDraftShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadDraftShape")
    }
}

impl std::error::Error for Error {}

/// The `propose` batch/depth precondition (`dfly_run.zig:71`).
///
/// # Errors
/// [`Error::BadDraftShape`] for an empty or oversized batch, or depth 0 or
/// past [`MAX_DRAFTS`].
pub fn check_draft_shape(batch: usize, depth: usize) -> Result<(), Error> {
    if batch == 0 || batch > MAX_REQS || depth == 0 || depth > MAX_DRAFTS {
        return Err(Error::BadDraftShape);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `dfly_run.zig:365` "attnMode partitions dense (<2043), seam
    /// (2043..2048), and graphable sparse (>=2049)".
    #[test]
    fn attn_mode_partitions_dense_seam_and_graphable_sparse() {
        assert_eq!(attn_mode(0), AttnMode::Dense);
        assert_eq!(attn_mode(2042), AttnMode::Dense);
        assert_eq!(attn_mode(2043), AttnMode::Seam);
        assert_eq!(attn_mode(2047), AttnMode::Seam);
        assert_eq!(attn_mode(2048), AttnMode::Seam);
        assert_eq!(attn_mode(2049), AttnMode::Sparse);
    }

    /// Port-added: pins the proposal shape check at the head of `propose`
    /// (`dfly_run.zig:71`) and the request declaration.
    #[test]
    fn port_added_propose_shape_check() {
        assert_eq!(check_draft_shape(1, 1), Ok(()));
        assert_eq!(check_draft_shape(16, 5), Ok(()));
        assert_eq!(check_draft_shape(0, 1), Err(Error::BadDraftShape));
        assert_eq!(check_draft_shape(17, 1), Err(Error::BadDraftShape));
        assert_eq!(check_draft_shape(1, 0), Err(Error::BadDraftShape));
        assert_eq!(check_draft_shape(1, 6), Err(Error::BadDraftShape));
        let r = Req {
            anchor_tok: 7,
            anchor_pos: 2049,
            target_hidden_ptr: 0,
            kv_caches: [0; NUM_LAYERS],
            topk_ptrs: [0; NUM_LAYERS],
            mrope_delta: 0,
            slot: 0,
            page_table: 0,
            pt_stride: 0,
        };
        assert_eq!(r.kv_caches.len(), 5);
        assert_eq!(attn_mode(r.anchor_pos), AttnMode::Sparse);
    }
}

//! Hy4-flash's absorbed gated MLA on CUDA: host geometry and cache-run
//! arithmetic.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/mla.zig` (382 lines). Kernel launches and
//! device scratch (`Kernels`, `Scratch`, `qkvPrep`, `attendCore`,
//! `attendOut`, `finish`) are CUDA gaps; [`runs`], [`check_attend_shape`] and
//! the shared-memory constant are complete.

/// Upstream: `mla.zig:15  pub const latent`.
pub const LATENT: usize = 512;
/// Upstream: `mla.zig:16  pub const rope`.
pub const ROPE: usize = 64;
/// Upstream: `mla.zig:17  pub const row`.
pub const ROW: usize = LATENT + ROPE;
/// Upstream: `mla.zig:18  pub const heads_tile`.
pub const HEADS_TILE: usize = 8;
/// Upstream: `mla.zig:19  pub const scale`.
pub const SCALE: f32 = 0.0625;
/// Upstream: `mla.zig:21  pub const attn_smem` (`tf_hy4::kAttnSmem`).
pub const ATTN_SMEM: u32 =
    (HEADS_TILE * ROW * 4 + 32 * (ROW + 2) * 2 + HEADS_TILE * 32 * 4 + 32 * 4 + 3 * HEADS_TILE * 4)
        as u32;
/// Upstream: `mla.zig:23  pub const post_most`.
pub const POST_MOST: usize = 4096;

/// The module's host-reachable refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ScratchShape,
    RingShape,
    MlaWindow,
    IndexList,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ScratchShape => "ScratchShape",
            Error::RingShape => "RingShape",
            Error::MlaWindow => "MlaWindow",
            Error::IndexList => "IndexList",
        })
    }
}

impl std::error::Error for Error {}

/// Cache rows of `n` consecutive positions from `first`: at most two runs of
/// slots, the second from slot 0 of a ring.
///
/// Upstream: `mla.zig:190  pub fn runs`.
#[must_use]
pub fn runs(first: usize, n: usize, ring: usize) -> [[usize; 2]; 2] {
    if ring == 0 {
        return [[first, n], [0, 0]];
    }
    let s0 = first % ring;
    let n0 = n.min(ring - s0);
    [[s0, n0], [0, n - n0]]
}

/// One sequence's host-visible segment shape (`mla.zig:233  pub const Seg`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegShape {
    pub row0: usize,
    pub rows: usize,
    pub first: usize,
    pub ring: usize,
    pub list_from: Option<usize>,
}

/// The shape/refusal checks at the head of `attendCore` (`mla.zig:260-271`,
/// `mla.zig:337-338`), with the device pointers lifted out.
///
/// # Errors
/// [`Error::ScratchShape`], [`Error::RingShape`], or [`Error::MlaWindow`]
/// for a sliding window other than 0 or 512.
pub fn check_attend_shape(
    rows: usize,
    scratch_rows: usize,
    weight_heads: usize,
    scratch_heads: usize,
    segs: &[SegShape],
    window: usize,
) -> Result<(), Error> {
    if rows > scratch_rows || weight_heads != scratch_heads {
        return Err(Error::ScratchShape);
    }
    let mut covered: usize = 0;
    for g in segs {
        if g.row0 != covered || (g.ring != 0 && g.rows > g.ring) {
            return Err(Error::RingShape);
        }
        covered += g.rows;
    }
    if covered != rows {
        return Err(Error::ScratchShape);
    }
    if window != 0 && window != 512 {
        return Err(Error::MlaWindow);
    }
    Ok(())
}

/// Whether one segmented attention launch can take all segments
/// (`mla.zig:350  fn oneLaunch`).
#[must_use]
pub fn one_launch(segs: &[SegShape]) -> bool {
    segs.iter()
        .all(|g| g.list_from.is_none() && g.ring == segs[0].ring)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `mla.zig:373` "runs: a ring's slots wrap once, a linear cache's
    /// never".
    #[test]
    fn runs_a_rings_slots_wrap_once_a_linear_caches_never() {
        assert_eq!(runs(700, 9, 0), [[700, 9], [0, 0]]);
        assert_eq!(runs(2044, 9, 1024), [[1020, 4], [0, 5]]);
        assert_eq!(runs(1027, 9, 1024), [[3, 9], [0, 0]]);
    }

    /// Mirrors `mla.zig:379` "the attention's shared bytes are
    /// tf_hy4::kAttnSmem's".
    #[test]
    fn the_attentions_shared_bytes_are_tf_hy4_k_attn_smem() {
        assert_eq!(ATTN_SMEM, 56_672);
        assert_eq!(SCALE, 0.0625);
        assert_eq!(ROW, 576);
    }

    /// Port-added: pins the segment shape and window refusals lifted from
    /// `attendCore` and the one-launch predicate.
    #[test]
    fn port_added_attend_shape_and_window_refusals() {
        let a = SegShape {
            row0: 0,
            rows: 4,
            first: 0,
            ring: 0,
            list_from: None,
        };
        let b = SegShape {
            row0: 4,
            rows: 2,
            first: 10,
            ring: 0,
            list_from: None,
        };
        assert_eq!(check_attend_shape(6, 8, 2, 2, &[a, b], 0), Ok(()));
        assert!(one_launch(&[a, b]));
        assert_eq!(
            check_attend_shape(6, 4, 2, 2, &[a, b], 0),
            Err(Error::ScratchShape)
        );
        assert_eq!(
            check_attend_shape(6, 8, 2, 4, &[a, b], 0),
            Err(Error::ScratchShape)
        );
        let gap = SegShape { row0: 1, ..b };
        assert_eq!(
            check_attend_shape(6, 8, 2, 2, &[a, gap], 0),
            Err(Error::RingShape)
        );
        let ring = SegShape {
            rows: 5,
            ring: 4,
            ..a
        };
        assert_eq!(
            check_attend_shape(5, 8, 2, 2, &[ring], 0),
            Err(Error::RingShape)
        );
        assert_eq!(
            check_attend_shape(6, 8, 2, 2, &[a, b], 256),
            Err(Error::MlaWindow)
        );
        let sparse = SegShape {
            list_from: Some(1),
            ..b
        };
        assert!(!one_launch(&[a, sparse]));
    }
}

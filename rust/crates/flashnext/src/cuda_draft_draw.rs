//! Draft lanes reduce the same gathered rows once, then draw with each
//! lane's original seed and position.
//!
//! Port of the host-pure byte accounting of
//! `zig/src/families/flashnext/cuda_draft_draw.zig`: `lanes_max` (`:5`) and
//! `scoreBytes` (`:8`), plus the `Ready` buffer map it reads from
//! `cuda_mtp_draft.zig:12-22` (`bestBytes`, `valsAt`, `colsAt`) and the load
//! span `Ready.load` (`cuda_draft_draw.zig:35-38`) bounds-checks.
//!
//! Device gaps: `Ready::pick` (`:14`), `Ready::load` (`:34`), `single`
//! (`:41`) and `gather` (`:52`) drive CUDA streams/head buffers and the MTP
//! draft; those launches and copies stay unported.

use crate::cuda_mtp::MtpError;
use crate::cuda_mtp_draw::TOPK_MAX;

/// Upstream: `cuda_draft_draw.zig:5  pub const lanes_max`.
pub const LANES_MAX: usize = 16;

/// Upstream: `cuda_draft_draw.zig:8  pub fn scoreBytes` — `lanes_max * v`
/// bf16 scores.
#[must_use]
pub const fn score_bytes(v: usize) -> usize {
    LANES_MAX * v * 2
}

/// Where `best` holds the window rows' `[rows, 4]` fp32 best values, the
/// candidates after it and their columns after those.
///
/// Upstream: `cuda_mtp_draft.zig:13  pub fn valsAt`.
#[must_use]
pub fn vals_at(rows: usize) -> usize {
    rows * 16
}

/// Upstream: `cuda_mtp_draft.zig:17  pub fn colsAt`.
#[must_use]
pub fn cols_at(rows: usize) -> usize {
    vals_at(rows) + rows * TOPK_MAX * 2
}

/// Upstream: `cuda_mtp_draft.zig:12  pub fn bestBytes`.
#[must_use]
pub fn best_bytes(rows: usize) -> usize {
    cols_at(rows) + rows * TOPK_MAX * 4
}

/// Bytes `Ready.load` downloads for `rows` active draft rows with `k`
/// candidate columns at `window_rows` window rows.
///
/// Upstream: `cuda_draft_draw.zig:35-36` (`const n = if (r.k == 0) rows * 16
/// else mtp_draft.colsAt(r.rows) + rows * r.k * 4`).
#[must_use]
pub fn ready_load_bytes(k: usize, window_rows: usize, rows: usize) -> usize {
    if k == 0 {
        rows * 16
    } else {
        cols_at(window_rows) + rows * k * 4
    }
}

/// The checked `Ready.load` span: refuses `ProposalScoreShape` when the
/// download would pass `bestBytes(window_rows)`.
///
/// Upstream: `cuda_draft_draw.zig:37-38`.
///
/// # Errors
/// [`MtpError::ProposalScoreShape`] when the span exceeds the best buffer.
pub fn ready_load_span(k: usize, window_rows: usize, rows: usize) -> Result<usize, MtpError> {
    let n = if k == 0 {
        rows.checked_mul(16).ok_or(MtpError::ProposalScoreShape)?
    } else {
        k.checked_mul(rows)
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| cols_at(window_rows).checked_add(v))
            .ok_or(MtpError::ProposalScoreShape)?
    };
    if n > best_bytes(window_rows) {
        return Err(MtpError::ProposalScoreShape);
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the score buffer is `lanes_max` rows of bf16 scores, and
    /// the 79,591-row head fits its vertical rows.
    #[test]
    fn score_bytes_is_sixteen_lanes_of_bf16_scores() {
        assert_eq!(LANES_MAX, 16);
        assert_eq!(score_bytes(0), 0);
        assert_eq!(score_bytes(1), 32);
        assert_eq!(score_bytes(17), 17 * 16 * 2);
        assert_eq!(score_bytes(79_591), 2_546_912);
        for v in [0usize, 1, 2, 63, 79_591, 248_320] {
            assert_eq!(score_bytes(v), LANES_MAX * v * 2);
        }
    }

    /// Port-added: the Ready buffer's three regions are disjoint and in
    /// order (fp32 bests, bf16 candidates, i32 columns).
    #[test]
    fn ready_buffer_map_places_bests_candidates_and_columns_in_order() {
        assert_eq!(vals_at(0), 0);
        assert_eq!(cols_at(0), 0);
        assert_eq!(best_bytes(0), 0);
        assert_eq!(vals_at(3), 3 * 16);
        assert_eq!(cols_at(3), 3 * 16 + 3 * TOPK_MAX * 2);
        assert_eq!(best_bytes(3), cols_at(3) + 3 * TOPK_MAX * 4);
        assert_eq!((vals_at(3), cols_at(3), best_bytes(3)), (48, 432, 1200));
        // per-row candidate and column lookups stay inside bestBytes
        for rows in [1usize, 3, 48] {
            for k in [1usize, 20, TOPK_MAX] {
                for row in 0..rows {
                    let vals_end = vals_at(rows) + row * k * 2 + k * 2;
                    let cols_end = cols_at(rows) + row * k * 4 + k * 4;
                    assert!(vals_end <= cols_at(rows));
                    assert!(cols_end <= best_bytes(rows));
                }
            }
        }
    }

    /// Port-added: `Ready.load`'s span and its best-buffer bound.
    #[test]
    fn ready_load_span_matches_the_best_buffer_bound() {
        assert_eq!(ready_load_bytes(0, 3, 3), 48);
        assert_eq!(ready_load_span(0, 3, 3), Ok(48));
        assert_eq!(ready_load_bytes(20, 8, 4), cols_at(8) + 4 * 20 * 4);
        assert_eq!(ready_load_span(20, 8, 4), Ok(cols_at(8) + 4 * 20 * 4));
        assert_eq!(ready_load_span(TOPK_MAX, 3, 3), Ok(best_bytes(3)));
        assert_eq!(
            ready_load_span(TOPK_MAX + 1, 3, 3),
            Err(MtpError::ProposalScoreShape)
        );
        // a candidate span over a full window refuses even for fewer bytes
        assert_eq!(
            ready_load_span(TOPK_MAX, 3, 4),
            Err(MtpError::ProposalScoreShape)
        );
        assert_eq!(
            ready_load_span(usize::MAX, 3, 3),
            Err(MtpError::ProposalScoreShape)
        );
    }
}

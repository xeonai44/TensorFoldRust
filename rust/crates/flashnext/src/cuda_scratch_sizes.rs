//! The prompt scratch's buffers sized by use (`Scratch.bytes` / `alloc`):
//! `head_local`, `native_part`, `hc_part` and `part`.
//!
//! Port of `zig/src/families/flashnext/cuda_scratch_sizes.zig` (53 lines) and
//! its 6-test suite `cuda_scratch_sizes_test.zig`: pure scratch-size
//! arithmetic. The buffers' device allocation stays device-bound.

use crate::cuda_prompt_wt::{HC_SK, INDEX_RATIO, LOW, MOE_W, OUT_SK, SLOTS, STREAMS};

/// `head_local`'s rows on one GPU: the draft head's lanes (<= 16) times its
/// ids; a split head needs a pass's rows.
///
/// Upstream: `cuda_scratch_sizes.zig:9  pub const head_rows_one`.
pub const HEAD_ROWS_ONE: usize = 32;

/// The widest pass the head's lane itself admits, from the MTP's rows
/// (upstream `mtp.piece_rows`, `cuda_mtp.zig:141`).
///
/// Upstream: `cuda_mtp.zig:141  pub const piece_rows`.
pub const MTP_PIECE_ROWS: usize = 256;
/// The widest grouped lane's rows (`mtp.max_rows = batch.late_rows`,
/// `cuda_mtp.zig:86`, `cuda_batch_state.zig:161`).
///
/// Upstream: `cuda_mtp.zig:86  pub const max_rows`.
pub const MTP_MAX_ROWS: usize = 48;
/// The head's `fc_h` lane `sk` (`cuda_mtp.zig:139`).
///
/// Upstream: `cuda_mtp.zig:139  pub const fc_sk`.
pub const FC_SK: usize = 4;
/// Prompt rows one fused attention launch takes
/// (`cuda_batch_state.zig:47 att_rows`).
///
/// Upstream: `cuda_batch_state.zig:47  pub const att_rows`.
pub const ATTN_ROWS: usize = 256;

/// `head_local`'s rows, the lane's K-slice reduce, expert slots, the widest
/// shared expert, a training pass's rows.
///
/// Upstream: `cuda_scratch_sizes.zig:12  pub const Sizes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub head_rows: usize,
    pub lane_reduce: bool,
    pub slots: usize,
    pub shared: usize,
    pub keep_rows: usize,
}

impl Default for Sizes {
    fn default() -> Sizes {
        Sizes {
            head_rows: HEAD_ROWS_ONE,
            lane_reduce: true,
            slots: SLOTS,
            shared: MOE_W,
            keep_rows: 0,
        }
    }
}

/// `hc_part`'s rows of (low + 4) floats: `hc_sk` slices below 64 rows, <= 8
/// below 256, one beyond; `hc_sk` of each kept row.
///
/// Upstream: `cuda_scratch_sizes.zig:15  pub fn hcPartRows`.
#[must_use]
pub fn hc_part_rows(cap: usize, keep_rows: usize) -> usize {
    (cap.max(HC_SK * keep_rows))
        .max(HC_SK * cap.min(63))
        .max(8 * cap.min(255))
}

/// `hc_part`'s bytes: a kept read-out (a training pass, `Pass.readoutKeep`)
/// writes `hc_sk` slices of each of its rows.
///
/// Upstream: `cuda_scratch_sizes.zig:20  pub fn hcPartBytes`.
#[must_use]
pub fn hc_part_bytes(cap: usize, keep_rows: usize) -> usize {
    hc_part_rows(cap, keep_rows) * (LOW + 4) * 4
}

/// `Engine.reserve` keeps a scratch of `cap` rows and `hc_part_bytes`: the rows
/// fit, and a trainer's kept rows.
///
/// Upstream: `cuda_scratch_sizes.zig:25  pub fn fits`.
#[must_use]
pub fn fits(cap: usize, hc_part_bytes_value: usize, rows: usize, keep_rows: usize) -> bool {
    cap >= rows && hc_part_bytes_value >= hc_part_bytes(cap, keep_rows)
}

/// `part`'s rows of dims: an out projection's two cap-stride slices or a legacy
/// lane tile's `out_sk`, or the head's lane.
///
/// Upstream: `cuda_scratch_sizes.zig:30  pub fn partRows`.
#[must_use]
pub fn part_rows(cap: usize) -> usize {
    (2 * cap)
        .max(OUT_SK * cap.min(63))
        .max(head_rows(cap))
}

/// The head's `fc_h` lane: streams * rows fp32 plus the zero slice after it,
/// for a pass of at most `piece_rows` rows.
///
/// Upstream: `cuda_scratch_sizes.zig:35  fn headRows`.
fn head_rows(cap: usize) -> usize {
    2 * STREAMS * cap.min(MTP_PIECE_ROWS)
}

/// The block scores' row stride for a cache of `cap` tokens: its blocks
/// rounded up to 16 (the captured `_scores`').
///
/// Upstream: `cuda_scratch_sizes.zig:40  pub fn scoreStride`.
#[must_use]
pub fn score_stride(cap: usize) -> usize {
    cap.div_ceil(INDEX_RATIO).div_ceil(16) * 16
}

/// Bytes of block scores a pass over a cache of `cap` tokens needs for chunks
/// of up to `rows` rows.
///
/// Upstream: `cuda_scratch_sizes.zig:45  pub fn scoreBytes`.
#[must_use]
pub fn score_bytes(cap: usize, rows: usize) -> usize {
    rows.min(ATTN_ROWS) * score_stride(cap) * 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_mtp_plan;

    const FAR_CAPS: [usize; 7] = [4096, 8192, 16384, 32768, 65536, 131072, 262144];

    /// `part`'s rows a lane over `m` rows writes (`cuda_tiles.matmul`): two of
    /// the native lane, `sk` below 64, one when K folds.
    ///
    /// Upstream: `cuda_scratch_sizes_test.zig:12  fn laneRows`.
    fn lane_rows(native: bool, m: usize, sk: usize) -> usize {
        if sk == 1 {
            return 0;
        }
        if native {
            return 2 * m;
        }
        if m >= 64 { m } else { sk * m }
    }

    /// An out projection over a pass of `n` rows: its own slices, and the
    /// writeback reading the zero slice at `cap` rows.
    ///
    /// Upstream: `cuda_scratch_sizes_test.zig:19  fn outRows`.
    fn out_rows(cap: usize, native: bool, n: usize) -> usize {
        lane_rows(native, n, OUT_SK).max(cap + n)
    }

    /// The head's widest reachable pass at `cap` rows: the plan's piece, or one
    /// grouped lane's rows (a verify window).
    ///
    /// Upstream: `cuda_scratch_sizes_test.zig:24  fn headPass`.
    fn head_pass(cap: usize) -> usize {
        cap.min(cuda_mtp_plan::plan(cap, cap).piece.max(MTP_MAX_ROWS))
    }

    /// The head's `fc_h` lane over streams * rows rows, whichever lane the
    /// projection gets.
    ///
    /// Upstream: `cuda_scratch_sizes_test.zig:29  fn headNeed`.
    fn head_need(cap: usize) -> usize {
        let m = STREAMS * head_pass(cap);
        lane_rows(true, m, FC_SK).max(lane_rows(false, m, FC_SK))
    }

    /// The head's widest pass the lane itself admits: `forwardHeadMany` refuses
    /// only a lane over `piece_rows` rows.
    ///
    /// Upstream: `cuda_scratch_sizes_test.zig:35  fn headWidest`.
    fn head_widest(cap: usize) -> usize {
        let m = STREAMS * cap.min(MTP_PIECE_ROWS);
        lane_rows(true, m, FC_SK).max(lane_rows(false, m, FC_SK))
    }

    /// Caps at or above this one carry a head pass: the plan's `reserveRows`
    /// floors the scratch at 32 rows.
    ///
    /// Upstream: `cuda_scratch_sizes_test.zig:43  const head_floor`.
    const HEAD_FLOOR: usize = 32;

    /// A sweep's record of the caps whose requirement left `part`.
    ///
    /// Upstream: `cuda_scratch_sizes_test.zig:46  const Short`.
    #[derive(Default)]
    struct Short {
        caps: usize,
        first: usize,
        last: usize,
        need: usize,
        have: usize,
    }

    fn one(s: &mut Short, cap: usize, need: usize, have: usize) {
        if need <= have {
            return;
        }
        s.caps += 1;
        if s.caps == 1 {
            s.first = cap;
            s.need = need;
            s.have = have;
        }
        s.last = cap;
    }

    fn sweep(need: fn(usize) -> usize, from: usize) -> Short {
        let mut s = Short::default();
        let mut cap = from;
        while cap < FAR_CAPS[0] {
            one(&mut s, cap, need(cap), part_rows(cap));
            cap += 1;
        }
        for c in FAR_CAPS {
            one(&mut s, c, need(c), part_rows(c));
        }
        s
    }

    fn one_out(s: &mut Short, cap: usize) {
        let have = part_rows(cap);
        for n in [1usize, cap.min(63), cap.min(64), cap] {
            one(s, cap, out_rows(cap, true, n), have);
            one(s, cap, out_rows(cap, false, n), have);
        }
    }

    fn expect_lean_part_fits(admitted: usize, prompt_tokens: usize) -> usize {
        let cap = admitted.max(cuda_mtp_plan::reserve_prefill_rows(prompt_tokens - 1));
        let piece = (prompt_tokens - 1).min(cuda_mtp_plan::prefill_piece(cap));
        let have = part_rows(cap);
        let need = 2 * STREAMS * piece;
        assert!(need <= have, "prompt {prompt_tokens} cap {cap} piece {piece}: need {need}, have {have}");
        piece
    }

    /// Upstream: `cuda_scratch_sizes_test.zig:83  test "Flash Next part rows: the out projection and a legacy out lane fit at every cap"`.
    #[test]
    fn part_rows_out_projection_and_legacy_out_lane_fit_at_every_cap() {
        let mut s = Short::default();
        let mut cap = 1usize;
        while cap < FAR_CAPS[0] {
            one_out(&mut s, cap);
            cap += 1;
        }
        for c in FAR_CAPS {
            one_out(&mut s, c);
        }
        assert_eq!(0, s.caps, "first short cap {} needs {} have {}", s.first, s.need, s.have);
    }

    /// Upstream: `cuda_scratch_sizes_test.zig:95  test "Flash Next part rows: the MTP head's fc_h lane fits part at every cap it runs"`.
    #[test]
    fn mtp_head_fc_h_lane_fits_part_at_every_cap_it_runs() {
        assert_eq!(HEAD_FLOOR, cuda_mtp_plan::reserve_rows(1));
        assert_eq!(HEAD_FLOOR, cuda_mtp_plan::reserve_rows(HEAD_FLOOR / 4));
        assert_eq!(HEAD_FLOOR, head_pass(HEAD_FLOOR));
        assert_eq!(2 * HEAD_FLOOR, head_pass(4 * HEAD_FLOOR));
        let reachable = sweep(head_need, HEAD_FLOOR);
        assert_eq!(0, reachable.caps, "reachable short at {}", reachable.first);
        let widest = sweep(head_widest, HEAD_FLOOR);
        assert_eq!(0, widest.caps, "widest short at {}", widest.first);
    }

    /// Upstream: `cuda_scratch_sizes_test.zig:116  test "Flash Next MTP lean prefill: part fits long prompts at one stream"`.
    #[test]
    fn mtp_lean_prefill_part_fits_long_prompts_at_one_stream() {
        for prompt in [1367usize, 3461, 14327] {
            let _ = expect_lean_part_fits(8192, prompt);
        }
    }

    /// Upstream: `cuda_scratch_sizes_test.zig:120  test "Flash Next MTP lean prefill: part fits long prompts at five streams"`.
    #[test]
    fn mtp_lean_prefill_part_fits_long_prompts_at_five_streams() {
        for prompt in [909usize, 1367, 3461, 14327] {
            let _ = expect_lean_part_fits(3072, prompt);
        }
    }

    /// Upstream: `cuda_scratch_sizes_test.zig:124  test "Flash Next MTP lean prefill: sufficient capacity keeps a piece wider than 256 rows"`.
    #[test]
    fn mtp_lean_prefill_sufficient_capacity_keeps_piece_wider_than_256() {
        let piece = expect_lean_part_fits(8192, 3461);
        assert_eq!(2048, piece);
        assert!(piece > MTP_PIECE_ROWS);
    }

    /// Upstream: `cuda_scratch_sizes_test.zig:130  test "Flash Next part rows: a long cache's part is still two cap-stride slices"`.
    #[test]
    fn long_cache_part_is_still_two_cap_stride_slices() {
        assert_eq!(2 * 32768, part_rows(32768));
        assert_eq!(2 * 131072, part_rows(131072));
        // the head's term does not grow it: the piece stops at piece_rows
        assert_eq!(2 * 262144, part_rows(262144));
    }

    /// Port-added: hc_part and block-score arithmetic from the same file
    /// (`cuda_scratch_sizes.zig:15-50`) carry no isolated upstream test.
    #[test]
    fn hc_part_and_score_bytes_arithmetic_pins() {
        assert_eq!(HC_SK * 63, hc_part_rows(63, 0));
        assert_eq!(8 * 255, hc_part_rows(255, 0));
        assert_eq!(8 * 255, hc_part_rows(300, 0));
        assert_eq!(HC_SK * 5, hc_part_rows(2, 5));
        assert_eq!(hc_part_rows(64, 0) * (LOW + 4) * 4, hc_part_bytes(64, 0));
        assert!(fits(64, hc_part_bytes(64, 0), 32, 0));
        assert!(!fits(64, hc_part_bytes(64, 0) - 1, 32, 0));
        assert!(!fits(64, hc_part_bytes(64, 0), 65, 0));
        assert_eq!(score_stride(1), 16);
        assert_eq!(score_stride(64), 16);
        assert_eq!(score_stride(65), 32);
        assert_eq!(score_bytes(64, 10), 10 * 16 * 4);
        assert_eq!(score_bytes(64, 1000), 256 * 16 * 4);
    }
}

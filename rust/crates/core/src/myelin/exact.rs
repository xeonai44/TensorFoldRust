//! Myelin's exactness gate: what a candidate is fed, at which row counts it
//! is checked, and what it may then serve.
//!
//! Port of `zig/src/core/myelin/exact.zig` (163 lines).

/// A lane projection candidate is checked at every row count from 1 to this
/// (or its test rows) and serves no more.
///
/// Upstream: `exact.zig:5  pub const gate_rows`.
pub const GATE_ROWS: u32 = 64;

/// An open kernel is checked at one row (`open_verify.zig`), so it serves
/// one-row dispatches only.
///
/// Upstream: `exact.zig:7  pub const open_rows`.
pub const OPEN_ROWS: u32 = 1;

/// The row counts a candidate is checked at, 1 through this, and the most
/// rows it may then serve.
///
/// Upstream: `exact.zig:10  pub fn checkedRows`.
pub fn checked_rows(test_rows: u32, capacity: u32) -> u32 {
    test_rows.min(capacity).clamp(1, GATE_ROWS)
}

/// Whether an open kernel may replace main's at a dispatch of `rows` rows.
///
/// Upstream: `exact.zig:15  pub fn openServes`.
pub fn open_serves(rows: u32) -> bool {
    rows == OPEN_ROWS
}

/// A dispatch of more rows than this, one 16-row block, takes its shape's
/// wide slot whatever pass it belongs to.
///
/// Upstream: `exact.zig:20  pub const block_rows`.
pub const BLOCK_ROWS: u32 = 16;

/// A promoted variant is checked on to its slot's widest dispatch, at most
/// this: the rows of one short reg key.
///
/// Upstream: `exact.zig:22  pub const wide_rows`.
pub const WIDE_ROWS: u32 = 128;

/// Whether a dispatch belongs to its shape's wide slot: a prompt pass's, or a
/// decode round's past one block.
///
/// Upstream: `exact.zig:25  pub fn wideSlot`.
pub fn wide_slot(prompt: bool, rows: u32) -> bool {
    prompt || rows > BLOCK_ROWS
}

/// Whether a variant checked to `checked` rows may run a dispatch of `rows`
/// where main's key holds `main_rows`.
///
/// Upstream: `exact.zig:30  pub fn serves`.
pub fn serves(rows: u32, checked: u32, main_rows: u32) -> bool {
    rows <= checked || checked >= main_rows
}

/// Failed checks a variant may have at one block count before it is left to
/// main's kernel from there up.
///
/// Upstream: `exact.zig:35  pub const max_check_errors`.
pub const MAX_CHECK_ERRORS: u8 = 3;

/// The timed block counts after a check at `bit` failed for the `errors`-th
/// time: unchanged until the last allowed.
///
/// Upstream: `exact.zig:38  pub fn afterError`.
pub fn after_error(timed: u8, bit: u8, errors: u8) -> u8 {
    if errors >= MAX_CHECK_ERRORS {
        timed | !(bit - 1)
    } else {
        timed
    }
}

/// A dispatch's count of 16-row blocks as a bit: a variant is timed, and
/// served, one block count at a time.
///
/// Upstream: `exact.zig:43  pub fn blockBit`.
pub fn block_bit(rows: u32) -> u8 {
    1u8 << ((rows.max(1) - 1) / BLOCK_ROWS).min(7)
}

/// The top row of the lowest block count not yet in `timed` that a slot of
/// `peak` rows dispatches; none: no block left.
///
/// Upstream: `exact.zig:48  pub fn nextBlock`.
pub fn next_block(timed: u8, peak: u32, capacity: u32) -> Option<u32> {
    let most = peak.min(capacity).min(WIDE_ROWS);
    let mut top: u32 = BLOCK_ROWS;
    while top - BLOCK_ROWS < most {
        if timed & block_bit(top) == 0 {
            return Some(top.min(capacity).min(WIDE_ROWS));
        }
        top += BLOCK_ROWS;
    }
    None
}

/// A gate activation: BF16 of either sign with exponents from 2^-12 to 2^12,
/// so an f32 sum of 64 depends on its order.
///
/// Upstream: `exact.zig:58  pub fn wideBf16`.
pub fn wide_bf16(seed: &mut u64) -> u16 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let r: u32 = (*seed >> 32) as u32;
    let exponent: u32 = 127 - 12 + r % 25;
    (((r >> 31) << 15) | (exponent << 7) | ((r >> 8) & 0x7f)) as u16
}

/// The f32 of bf16 bits.
///
/// Upstream: `exact.zig:65  pub fn bf16`.
pub fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors exact.zig:69: a candidate serves only the rows it was checked
    /// at.
    #[test]
    fn a_candidate_serves_only_the_rows_it_was_checked_at() {
        assert_eq!(checked_rows(16, 128), 16);
        assert_eq!(checked_rows(2048, 2048), GATE_ROWS);
        // compact_m1.
        assert_eq!(checked_rows(64, 1), 1);
        assert_eq!(checked_rows(0, 128), 1);
        assert!(open_serves(1) && !open_serves(2) && !open_serves(16) && !open_serves(0));
    }

    /// Mirrors exact.zig:77: decode rounds of one block keep their own slot;
    /// wider rounds and every prompt dispatch share the wide one.
    #[test]
    fn one_block_decode_rounds_keep_their_slot() {
        for rows in [1u32, 2, 15, 16] {
            assert!(!wide_slot(false, rows) && wide_slot(true, rows));
        }
        for rows in [17u32, 32, 64, 128, 2048] {
            assert!(wide_slot(false, rows) && wide_slot(true, rows));
        }
    }

    /// Mirrors exact.zig:82: a dispatch past a variant's checked rows runs
    /// main's kernel, unless main's key holds no more.
    #[test]
    fn a_dispatch_past_the_checked_rows_runs_mains_kernel() {
        assert!(serves(1, 16, 128) && serves(16, 16, 128));
        assert!(!serves(17, 16, 128) && !serves(128, 64, 128));
        // 128-row steps, each a checked count.
        assert!(serves(128, 128, 128) && serves(256, 128, 128));
        // compact_m1.
        assert!(!serves(2, 1, 128) && serves(1, 1, 128));
        // An Ultra's long prompt key.
        assert!(!serves(129, 128, 2048) && serves(128, 128, 2048));
        // Main's key holds 16 rows too: 16-row steps.
        assert!(serves(40, 16, 16));
    }

    /// Mirrors exact.zig:91: a failed check is retried, and only the last
    /// allowed failure settles that block count and those above it.
    #[test]
    fn a_failed_check_is_retried_until_the_last_allowed() {
        assert_eq!(after_error(0x03, 0x04, 1), 0x03);
        assert_eq!(after_error(0x03, 0x04, MAX_CHECK_ERRORS - 1), 0x03);
        assert_eq!(after_error(0x03, 0x04, MAX_CHECK_ERRORS), 0xff);
        // Only the top count.
        assert_eq!(after_error(0x00, 0x80, MAX_CHECK_ERRORS), 0x80);
        // Retried next step.
        assert_eq!(next_block(after_error(0x03, 0x04, 1), 128, 128), Some(48));
    }

    /// Mirrors exact.zig:99: a variant is timed a block count at a time,
    /// lowest first, up to its slot's widest dispatch and 128 rows.
    #[test]
    fn a_variant_is_timed_one_block_count_at_a_time() {
        assert_eq!(block_bit(1), 1);
        assert_eq!(block_bit(16), 1);
        assert_eq!(block_bit(17), 2);
        assert_eq!(block_bit(64), 8);
        assert_eq!(block_bit(128), 0x80);
        // 128-row steps of a longer dispatch.
        assert_eq!(block_bit(2048), 0x80);
        assert_eq!(block_bit(0), 1);
        assert_eq!(next_block(0, 256, 128), Some(16));
        // Promoted at 64 rows: 16 next.
        assert_eq!(next_block(block_bit(64), 256, 128), Some(16));
        // Then on past its checked rows.
        assert_eq!(next_block(0x0f, 256, 128), Some(80));
        assert_eq!(next_block(0x7f, 256, 128), Some(128));
        // Past one short key: main's kernel.
        assert_eq!(next_block(0xff, 2048, 2048), None);
        // A decode slot never leaves one block.
        assert_eq!(next_block(1, 16, 128), None);
        // compact_m1 holds one row.
        assert_eq!(next_block(1, 64, 1), None);
        assert_eq!(next_block(0, 64, 1), Some(1));
        // A prompt of 89 rows: its whole sixth block.
        assert_eq!(next_block(0x1f, 89, 128), Some(96));
        assert_eq!(next_block(0x3f, 89, 128), None);

        let mut timed = block_bit(30);
        let mut steps: u32 = 0;
        while let Some(top) = next_block(timed, 2048, 128) {
            assert!(top % BLOCK_ROWS == 0 && top <= WIDE_ROWS && timed & block_bit(top) == 0);
            timed |= block_bit(top);
            steps += 1;
        }
        assert_eq!(timed, 0xff);
        assert_eq!(steps, 7);
    }

    /// The gate's former activations: int8 / 256, whose 64-value sums are
    /// exact in f32 in any order.
    fn int8_bf16(seed: &mut u64) -> u16 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((((*seed >> 40) & 0xff) as i32) - 128) as f32 * (1.0 / 256.0);
        (unit.to_bits() >> 16) as u16
    }

    /// Of `groups` 64-value groups from `gen`, how many sum differently in
    /// f32 forward, backward and pairwise.
    fn order_sensitive(next: fn(&mut u64) -> u16, groups: usize) -> usize {
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut differ = 0;
        for _ in 0..groups {
            let mut v = [0f32; 64];
            for x in &mut v {
                *x = bf16(next(&mut seed));
            }
            let mut fwd: f32 = 0.0;
            for x in v {
                fwd += x;
            }
            let mut back: f32 = 0.0;
            let mut i: usize = 64;
            while i > 0 {
                back += v[i - 1];
                i -= 1;
            }
            let mut width: usize = 64;
            while width > 1 {
                for j in 0..width / 2 {
                    v[j] = v[2 * j] + v[2 * j + 1];
                }
                width /= 2;
            }
            if fwd != back || fwd != v[0] {
                differ += 1;
            }
        }
        differ
    }

    /// Mirrors exact.zig:155: the gate's activations make a change of
    /// summation order visible; int8 / 256 hid it.
    #[test]
    fn the_gates_activations_make_the_order_visible() {
        assert_eq!(order_sensitive(int8_bf16, 4096), 0);
        assert!(order_sensitive(wide_bf16, 4096) > 4096 * 9 / 10);
        let mut seed: u64 = 1;
        for _ in 0..4096 {
            let x = bf16(wide_bf16(&mut seed));
            assert!(x.is_finite() && x.abs() >= 1.0 / 4096.0 && x.abs() < 8192.0);
        }
    }
}

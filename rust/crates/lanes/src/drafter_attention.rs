//! Drafter key-window planning and the ordered score replay used by its
//! split-grid contract.
//!
//! Port of `zig/src/xpu/drafter_attention.zig` (81 lines), in the lane core.

/// The key window in positions.
///
/// Upstream: `drafter_attention.zig:4  pub const window`.
pub const WINDOW: u32 = 2047;

/// The most rows one draft takes.
///
/// Upstream: `drafter_attention.zig:5  pub const max_rows`.
pub const MAX_ROWS: u32 = 16;

/// The ring's capacity.
///
/// Upstream: `drafter_attention.zig:6  pub const capacity`.
pub const CAPACITY: u32 = WINDOW + MAX_ROWS + 17;

/// The score staging stride.
///
/// Upstream: `drafter_attention.zig:7  pub const score_stride`.
pub const SCORE_STRIDE: u32 = WINDOW + MAX_ROWS;

/// A visible key window.
///
/// Upstream: `drafter_attention.zig:9  pub const Window`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub first: u32,
    pub end: u32,
}

/// A draft window that cannot be planned or replayed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidDraftWindow;

impl std::fmt::Display for InvalidDraftWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("invalid draft window")
    }
}

impl std::error::Error for InvalidDraftWindow {}

/// The visible key window for a position in a block: rows nonzero and at most
/// the maximum, the context start no later than the block, the position
/// inside the block, the end not overflowing, and the window no wider than
/// the score stride.
///
/// Upstream: `drafter_attention.zig:11  pub fn keys`.
///
/// # Errors
/// [`InvalidDraftWindow`] for any of those violations.
pub fn keys(
    position: u32,
    context_start: u32,
    block_start: u32,
    rows: u32,
) -> Result<Window, InvalidDraftWindow> {
    if rows == 0
        || rows > MAX_ROWS
        || context_start > block_start
        || position < block_start
        || position - block_start >= rows
    {
        return Err(InvalidDraftWindow);
    }
    let end = block_start.checked_add(rows).ok_or(InvalidDraftWindow)?;
    let first = context_start.max(position.saturating_sub(WINDOW));
    if end - first > SCORE_STRIDE {
        return Err(InvalidDraftWindow);
    }
    Ok(Window { first, end })
}

/// The weighted value of the scores and values in serial key order: an
/// online softmax that keeps the running maximum.
///
/// Upstream: `drafter_attention.zig:21  pub fn replay`.
///
/// # Errors
/// [`InvalidDraftWindow`] for an empty or mismatched pair of slices.
pub fn replay(scores: &[f32], values: &[f32]) -> Result<f32, InvalidDraftWindow> {
    if scores.is_empty() || scores.len() != values.len() {
        return Err(InvalidDraftWindow);
    }
    let mut top: f32 = f32::NEG_INFINITY;
    let mut total: f32 = 0.0;
    let mut out: f32 = 0.0;
    for (&score, &value) in scores.iter().zip(values) {
        let next = top.max(score);
        let old = (top - next).exp();
        let probability = (score - next).exp();
        total = total * old + probability;
        out = out * old + probability * value;
        top = next;
    }
    Ok(out / total)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors drafter_attention.zig:37: ring wrap and every block row
    /// preserve the visible key window.
    #[test]
    fn ring_wrap_and_every_block_row_preserve_the_visible_key_window() {
        for base in [0u32, 31, 2047, 2080, 8192, 32768] {
            for rows in 1..=MAX_ROWS {
                for r in 0..rows {
                    let pos = base + r;
                    let w = keys(pos, 0, base, rows).expect("window");
                    assert_eq!(w.first, pos.saturating_sub(WINDOW));
                    assert_eq!(w.end, base + rows);
                    assert!(w.end - w.first <= SCORE_STRIDE);
                }
            }
        }
        assert_eq!(keys(0, 0, 0, 0), Err(InvalidDraftWindow));
        assert_eq!(keys(0, 1, 0, 1), Err(InvalidDraftWindow));
        assert_eq!(keys(8, 0, 9, 1), Err(InvalidDraftWindow));
        assert_eq!(keys(u32::MAX, 0, u32::MAX, 1), Err(InvalidDraftWindow));
    }

    /// Mirrors drafter_attention.zig:53: a fixed partial-sum merge still
    /// loses serial bits.
    #[test]
    fn a_fixed_partial_sum_merge_still_loses_serial_bits() {
        let scores = [0f32; 4];
        let values = [16777216.0, 1.0, -16777216.0, -1.0];
        let serial = replay(&scores, &values).expect("serial");
        let merged = (values[0] + values[1] + (values[2] + values[3])) / 4.0;
        assert_eq!(serial, -0.25);
        assert_ne!(serial.to_bits(), merged.to_bits());
    }

    /// Mirrors drafter_attention.zig:62: score staging in any grid order
    /// preserves serial bits.
    #[test]
    fn score_staging_in_any_grid_order_preserves_serial_bits() {
        let n_max = SCORE_STRIDE as usize;
        let mut scores = [0f32; SCORE_STRIDE as usize];
        let mut values = [0f32; SCORE_STRIDE as usize];
        let mut staged = [0f32; SCORE_STRIDE as usize];
        for j in 0..n_max {
            scores[j] = (j % 19) as f32 / 16.0 - 0.5;
            values[j] = (j % 41) as f32 - 20.0;
        }
        for n in [1usize, 31, 32, 33, 2047, n_max] {
            for groups in [1usize, 2, 4, 16, 32] {
                for group in 0..groups {
                    let mut j = group;
                    while j < n {
                        staged[j] = scores[j];
                        j += groups;
                    }
                }
                let want = replay(&scores[..n], &values[..n]).expect("want");
                let got = replay(&staged[..n], &values[..n]).expect("got");
                assert_eq!(want.to_bits(), got.to_bits(), "n {n}, groups {groups}");
            }
        }
    }
}

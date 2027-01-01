//! Drafter key-window planning and the ordered score replay used by its
//! split-grid contract.
//!
//! Port of `zig/src/xpu/drafter_attention.zig` (81 lines). Both functions are
//! pure host arithmetic; the split-grid device path stays in the XPU runtime.
//!
//! Upstream: `drafter_attention.zig:1`.

/// Upstream: `drafter_attention.zig:4  pub const window`.
pub const WINDOW: u32 = 2047;
/// Upstream: `drafter_attention.zig:5  pub const max_rows`.
pub const MAX_ROWS: u32 = 16;
/// Upstream: `drafter_attention.zig:6  pub const capacity`.
pub const CAPACITY: u32 = WINDOW + MAX_ROWS + 17;
/// Upstream: `drafter_attention.zig:7  pub const score_stride`.
pub const SCORE_STRIDE: u32 = WINDOW + MAX_ROWS;

/// A draft block's visible key window.
///
/// Upstream: `drafter_attention.zig:9  pub const Window`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub first: u32,
    pub end: u32,
}

/// The window refusal (upstream's inferred `error.InvalidDraftWindow`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftWindowError {
    InvalidDraftWindow,
}

impl std::fmt::Display for DraftWindowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidDraftWindow")
    }
}

impl std::error::Error for DraftWindowError {}

/// The visible key window of a block of `rows` starting at `block_start`,
/// with row `position` and context starting at `context_start`.
///
/// Upstream: `drafter_attention.zig:11  pub fn keys`.
pub fn keys(
    position: u32,
    context_start: u32,
    block_start: u32,
    rows: u32,
) -> Result<Window, DraftWindowError> {
    if rows == 0
        || rows > MAX_ROWS
        || context_start > block_start
        || position < block_start
        || position - block_start >= rows
    {
        return Err(DraftWindowError::InvalidDraftWindow);
    }
    let end = block_start
        .checked_add(rows)
        .ok_or(DraftWindowError::InvalidDraftWindow)?;
    let first = context_start.max(position.saturating_sub(WINDOW));
    if end - first > SCORE_STRIDE {
        return Err(DraftWindowError::InvalidDraftWindow);
    }
    Ok(Window { first, end })
}

/// Scores may be computed in parallel; each value update keeps the serial
/// key order.
///
/// Upstream: `drafter_attention.zig:21  pub fn replay`.
pub fn replay(scores: &[f32], values: &[f32]) -> Result<f32, DraftWindowError> {
    if scores.is_empty() || scores.len() != values.len() {
        return Err(DraftWindowError::InvalidDraftWindow);
    }
    let mut top: f32 = f32::NEG_INFINITY;
    let mut total: f32 = 0.0;
    let mut out: f32 = 0.0;
    for (&score, &value) in scores.iter().zip(values.iter()) {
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

    /// Mirrors `drafter_attention.zig:37` "ring wrap and every block row
    /// preserve the visible key window".
    #[test]
    fn ring_wrap_and_every_block_row_preserve_the_visible_key_window() {
        for base in [0u32, 31, 2047, 2080, 8192, 32768] {
            for rows in 1..=MAX_ROWS {
                for r in 0..rows {
                    let pos = base + r;
                    let w = keys(pos, 0, base, rows).expect("block row");
                    assert_eq!(w.first, pos.saturating_sub(WINDOW));
                    assert_eq!(w.end, base + rows);
                    assert!(w.end - w.first <= SCORE_STRIDE);
                }
            }
        }
        assert_eq!(keys(0, 0, 0, 0), Err(DraftWindowError::InvalidDraftWindow));
        assert_eq!(keys(0, 1, 0, 1), Err(DraftWindowError::InvalidDraftWindow));
        assert_eq!(keys(8, 0, 9, 1), Err(DraftWindowError::InvalidDraftWindow));
        assert_eq!(
            keys(u32::MAX, 0, u32::MAX, 1),
            Err(DraftWindowError::InvalidDraftWindow)
        );
    }

    /// Mirrors `drafter_attention.zig:53` "a fixed partial-sum merge still
    /// loses serial bits".
    #[test]
    fn a_fixed_partial_sum_merge_still_loses_serial_bits() {
        let scores = [0.0f32; 4];
        let values = [16777216.0f32, 1.0, -16777216.0, -1.0];
        let serial = replay(&scores, &values).expect("serial replay");
        let merged = (values[0] + values[1] + (values[2] + values[3])) / 4.0;
        assert_eq!(serial, -0.25);
        assert_ne!(serial.to_bits(), merged.to_bits());
    }

    /// Mirrors `drafter_attention.zig:62` "score staging in any grid order
    /// preserves serial bits".
    #[test]
    fn score_staging_in_any_grid_order_preserves_serial_bits() {
        let mut scores = [0.0f32; SCORE_STRIDE as usize];
        let mut values = [0.0f32; SCORE_STRIDE as usize];
        let mut staged = [0.0f32; SCORE_STRIDE as usize];
        for (j, (score, value)) in scores.iter_mut().zip(values.iter_mut()).enumerate() {
            *score = (j % 19) as f32 / 16.0 - 0.5;
            *value = (j % 41) as f32 - 20.0;
        }
        for n in [1usize, 31, 32, 33, 2047, SCORE_STRIDE as usize] {
            for groups in [1usize, 2, 4, 16, 32] {
                for group in 0..groups {
                    let mut j = group;
                    while j < n {
                        staged[j] = scores[j];
                        j += groups;
                    }
                }
                let want = replay(&scores[..n], &values[..n]).expect("serial");
                let got = replay(&staged[..n], &values[..n]).expect("staged");
                assert_eq!(want.to_bits(), got.to_bits());
            }
        }
    }
}

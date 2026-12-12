//! ERNIE 5.5's sparse-attention key lists: each row's indexer picks, then its
//! sliding window (vLLM's merge_swa_topk).
//!
//! Port of `zig/src/families/ernie5_5/window.zig` (33 lines).

/// The released config's sliding_window and index_topk.
pub const WINDOW: usize = 128;
pub const TOPK: usize = 2048;

/// A merge's shape: `rows` rows, row r at position pos0 + r; k picks a row in,
/// lists w wide out (at least k + window).
///
/// Upstream: `window.zig:9  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub k: usize,
    pub w: usize,
    pub window: usize,
}

impl Default for Shape {
    fn default() -> Self {
        Shape {
            rows: 0,
            k: 0,
            w: 0,
            window: WINDOW,
        }
    }
}

/// The shape's refusal (upstream's `error.WindowShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowShape;

impl std::fmt::Display for WindowShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WindowShape")
    }
}

impl std::error::Error for WindowShape {}

/// Sizes the kernel holds in i32, and lists wide enough for every pick and the
/// window.
///
/// Upstream: `window.zig:12  pub fn check`.
///
/// # Errors
/// [`WindowShape`] for a zero window, i32 overflow, a list too narrow, or too
/// many rows.
pub fn check(sh: Shape) -> Result<(), WindowShape> {
    let most = i32::MAX as usize;
    if sh.window == 0 {
        return Err(WindowShape);
    }
    let need = sh.k.checked_add(sh.window).ok_or(WindowShape)?;
    if sh.k > most || sh.window > most || sh.w < need || sh.rows > most / sh.w {
        return Err(WindowShape);
    }
    Ok(())
}

/// Row r: picks to `picked[r]` (in [0, k]) and the first negative, then
/// `seq - min(seq, window) .. seq - 1`, -1, its count.
///
/// Upstream: `window.zig:19  pub fn merge`.
pub fn merge(
    sh: Shape,
    picks: &[i32],
    picked: &[i32],
    pos0: i64,
    tok: &mut [i32],
    cnt: &mut [i32],
) {
    for r in 0..sh.rows {
        let seq = pos0 + r as i64 + 1;
        let held = picked[r].clamp(0, sh.k as i32) as usize;
        let row_picks = &picks[r * sh.k..][..held];
        let mut n = held;
        for (i, &v) in row_picks.iter().enumerate() {
            if v < 0 {
                // a negative pick inside the count ends the picks
                n = i;
                break;
            }
        }
        let sw = seq.min(sh.window as i64) as usize;
        let row = &mut tok[r * sh.w..][..sh.w];
        row[..n].copy_from_slice(&row_picks[..n]);
        for (i, t) in row[n..][..sw].iter_mut().enumerate() {
            *t = (seq - sw as i64 + i as i64) as i32;
        }
        row[n + sw..].fill(-1);
        cnt[r] = (n + sw) as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for this file; this one pins the shape checks and
    /// a two-row merge.
    #[test]
    fn the_shape_is_checked_and_rows_merge() {
        let sh = Shape {
            rows: 2,
            k: 2,
            w: 6,
            window: 3,
        };
        check(sh).expect("a valid shape");
        assert!(check(Shape { window: 0, ..sh }).is_err());
        assert!(check(Shape { w: 4, ..sh }).is_err());
        assert!(
            check(Shape {
                rows: i32::MAX as usize,
                ..sh
            })
            .is_err()
        );
        let picks = [3, 4, -1, 5];
        let picked = [2, 1];
        let mut tok = [0i32; 12];
        let mut cnt = [0i32; 2];
        merge(sh, &picks, &picked, 1, &mut tok, &mut cnt);
        assert_eq!(tok[0..6], [3, 4, 0, 1, -1, -1]);
        assert_eq!(tok[6..12], [0, 1, 2, -1, -1, -1]);
        assert_eq!(cnt, [4, 3]);
        // a count past the picks is clamped to k, and a negative count clamps to 0
        let mut tok = [0i32; 12];
        let mut cnt = [0i32; 2];
        merge(sh, &picks, &[9, -3], 0, &mut tok, &mut cnt);
        assert_eq!(tok[0..6], [3, 4, 0, -1, -1, -1]);
        assert_eq!(tok[6..12], [0, 1, -1, -1, -1, -1]);
        assert_eq!(cnt, [3, 2]);
    }
}

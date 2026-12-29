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

    /// `merge_swa_topk` as the vendor's Triton kernel writes a column: its n
    /// from the position, not from picked.
    ///
    /// Upstream: `window_test.zig:6  fn vendor`.
    fn vendor(topk: &[i32], k: usize, window: usize, seq: i64, col: usize) -> i32 {
        let n = (seq - window as i64).clamp(0, k as i64);
        let sw = seq.min(window as i64);
        let c = col as i64;
        if c < n {
            return topk[col];
        }
        if c < n + sw {
            (seq - sw + c - n) as i32
        } else {
            -1
        }
    }

    /// Upstream: `window_test.zig:14  fn run` with owned Rust vectors in place
    /// of the test allocator's slices.
    fn run(sh: Shape, pos0: i64, picks: &[i32], picked: &[i32]) -> (Vec<i32>, Vec<i32>) {
        let mut tok = vec![0i32; sh.rows * sh.w];
        let mut cnt = vec![0i32; sh.rows];
        merge(sh, picks, picked, pos0, &mut tok, &mut cnt);
        (tok, cnt)
    }

    /// Upstream: `window_test.zig:22  test "with picked as top-k gives it, each
    /// list is the vendor's, across the window's and the picks' edges"`.
    #[test]
    fn with_picked_as_top_k_each_list_is_the_vendors_across_window_and_pick_edges() {
        for (k, window, w) in [(4usize, 3usize, 9usize), (TOPK, WINDOW, TOPK + WINDOW + 64)] {
            let sh = Shape {
                rows: 2 * (k + window) + 3,
                k,
                w,
                window,
            };
            let mut picks = vec![0i32; sh.rows * k];
            let mut picked = vec![0i32; sh.rows];
            for r in 0..sh.rows {
                let seq = (r + 1) as i64;
                let n = (seq - window as i64).clamp(0, k as i64);
                picked[r] = n as i32;
                // n ascending picks spread below seq - window, as topk_rows
                // leaves them, then -1
                let older = seq - window as i64;
                for (i, p) in picks[r * k..r * k + k].iter_mut().enumerate() {
                    *p = if (i as i64) < n {
                        ((i as i64) * older).div_euclid(n) as i32
                    } else {
                        -1
                    };
                }
            }
            let (tok, cnt) = run(sh, 0, &picks, &picked);
            for r in 0..sh.rows {
                let seq = (r + 1) as i64;
                let mut valid = 0i32;
                for c in 0..sh.w {
                    let want = vendor(&picks[r * k..r * k + k], k, sh.window, seq, c);
                    assert_eq!(want, tok[r * sh.w + c]);
                    valid += i32::from(want != -1);
                }
                assert_eq!(valid, cnt[r]);
                assert_eq!((seq - 1) as i32, tok[r * sh.w + cnt[r] as usize - 1]);
            }
        }
    }

    /// Upstream: `window_test.zig:56  test "rows from a later position: the
    /// window ends at each row's own position"`.
    #[test]
    fn rows_from_a_later_position_the_window_ends_at_each_rows_own_position() {
        let sh = Shape {
            rows: 3,
            k: 2,
            w: 6,
            window: 3,
        };
        let picks = [5, 90, 7, 91, 8, 92];
        let (tok, cnt) = run(sh, 99, &picks, &[2, 2, 2]);
        assert_eq!(
            tok.as_slice(),
            &[
                5, 90, 97, 98, 99, -1, 7, 91, 98, 99, 100, -1, 8, 92, 99, 100, 101, -1
            ]
        );
        assert_eq!(cnt.as_slice(), &[5, 5, 5]);
    }

    /// Upstream: `window_test.zig:67  test "picked is held to [0, k]: a
    /// negative one lists the window alone, one past k lists k picks"`.
    #[test]
    fn picked_is_held_to_zero_through_k_negative_lists_window_alone_past_k_lists_k() {
        let sh = Shape {
            rows: 2,
            k: 2,
            w: 5,
            window: 2,
        };
        let (tok, cnt) = run(sh, 9, &[1, 2, 3, 4], &[-3, 7]);
        assert_eq!(tok.as_slice(), &[8, 9, -1, -1, -1, 3, 4, 9, 10, -1]);
        assert_eq!(cnt.as_slice(), &[2, 4]);
    }

    /// Upstream: `window_test.zig:77  test "a count past the picks' nonnegative
    /// prefix stops at the first -1: no -1 before a list's count"`.
    #[test]
    fn a_count_past_the_picks_nonnegative_prefix_stops_at_the_first_negative_pick() {
        let sh = Shape {
            rows: 2,
            k: 2,
            w: 5,
            window: 3,
        };
        // picks [5, -1] told 7 at seq 10 (the review's case), then a row whose
        // first pick is -1
        let (tok, cnt) = run(sh, 9, &[5, -1, -1, 4], &[7, 2]);
        assert_eq!(tok.as_slice(), &[5, 7, 8, 9, -1, 8, 9, 10, -1, -1]);
        assert_eq!(cnt.as_slice(), &[4, 3]);
        for r in 0..sh.rows {
            for &v in &tok[r * sh.w..r * sh.w + cnt[r] as usize] {
                assert!(v >= 0);
            }
        }
    }

    /// Upstream: `window_test.zig:89  test "check refuses lists narrower than
    /// k + window, no window, and sizes past i32"`.
    #[test]
    fn check_refuses_lists_narrower_than_k_plus_window_no_window_and_sizes_past_i32() {
        check(Shape {
            rows: 16,
            k: TOPK,
            w: TOPK + WINDOW,
            window: WINDOW,
        })
        .expect("wide enough");
        assert_eq!(
            check(Shape {
                rows: 1,
                k: 4,
                w: 6,
                window: 3
            }),
            Err(WindowShape)
        );
        assert_eq!(
            check(Shape {
                rows: 1,
                k: 4,
                w: 6,
                window: 0
            }),
            Err(WindowShape)
        );
        assert_eq!(
            check(Shape {
                rows: 1 << 20,
                k: TOPK,
                w: 4096,
                window: WINDOW
            }),
            Err(WindowShape)
        );
    }

    /// Upstream: `window_test.zig:96  test "check refuses a row count whose
    /// rows * w would wrap, before multiplying"`.
    #[test]
    fn check_refuses_a_row_count_whose_rows_times_width_would_wrap_before_multiplying() {
        // 2^63 + 1 rows of 2 on a 64-bit host (the review's case), 2^31 + 1 on
        // a 32-bit one
        let rows = (1usize << (usize::BITS - 1)) | 1;
        assert_eq!(
            check(Shape {
                rows,
                k: 0,
                w: 2,
                window: 1
            }),
            Err(WindowShape)
        );
    }

    /// Port-added: the earlier shape-check and two-row merge spot checks.
    /// Upstream's six walks in `window_test.zig` are mirrored above.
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

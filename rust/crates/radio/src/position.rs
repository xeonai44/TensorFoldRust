//! RADIO's position rows on the host: the position-add kernel's reference
//! (the table resized to the longer side, cropped).
//!
//! Port of `zig/src/families/radio/position.zig` (53 lines).

/// An output index's two source indices and weights (bilinear, half-pixel
/// centres, clamped at the edges), float32.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tap {
    lo: usize,
    hi: usize,
    l0: f32,
    l1: f32,
}

fn tap(input: usize, out: usize, i: usize) -> Tap {
    if input == out {
        return Tap {
            lo: i,
            hi: i,
            l0: 1.0,
            l1: 0.0,
        };
    }
    let scale = input as f32 / out as f32;
    let src = (scale * (i as f32 + 0.5) - 0.5).max(0.0);
    let lo = (src.floor() as usize).min(input - 1);
    let l1 = (src - lo as f32).clamp(0.0, 1.0);
    Tap {
        lo,
        hi: lo + usize::from(lo < input - 1),
        l0: 1.0 - l1,
        l1,
    }
}

/// Rows `[gh * gw, c]` in grid order: `table` resized to `max(gh, gw)` a side
/// in float32, its first `gh` rows and `gw` columns.
///
/// Upstream: `position.zig:17  pub fn rows`.
pub fn rows(table: &[f32], side: usize, c: usize, gh: usize, gw: usize, out: &mut [f32]) {
    debug_assert!(table.len() == side * side * c && out.len() == gh * gw * c);
    let m = gh.max(gw);
    for y in 0..gh {
        let ty = tap(side, m, y);
        for x in 0..gw {
            let tx = tap(side, m, x);
            let w = [ty.l0 * tx.l0, ty.l0 * tx.l1, ty.l1 * tx.l0, ty.l1 * tx.l1];
            let t00 = &table[(ty.lo * side + tx.lo) * c..][..c];
            let t01 = &table[(ty.lo * side + tx.hi) * c..][..c];
            let t10 = &table[(ty.hi * side + tx.lo) * c..][..c];
            let t11 = &table[(ty.hi * side + tx.hi) * c..][..c];
            for ((((o, &a), &b), &d), &e) in out[(y * gw + x) * c..][..c]
                .iter_mut()
                .zip(t00)
                .zip(t01)
                .zip(t10)
                .zip(t11)
            {
                *o = a * w[0] + (b * w[1] + (d * w[2] + e * w[3]));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors position.zig:36: the table's own size copies it; a grid is the
    /// first rows and columns of its square's resize.
    #[test]
    fn the_table_copies_at_its_own_size_and_crops_from_the_square() {
        let side = 4;
        let c = 2;
        let table: Vec<f32> = (0..side * side * c).map(|i| i as f32).collect();
        let mut same = vec![0f32; side * side * c];
        rows(&table, side, c, side, side, &mut same);
        assert_eq!(same, table);
        let mut big = vec![0f32; 8 * 8 * c];
        let mut crop = vec![0f32; 8 * 3 * c];
        rows(&table, side, c, 8, 8, &mut big);
        rows(&table, side, c, 8, 3, &mut crop);
        for y in 0..8 {
            for x in 0..3 {
                for k in 0..c {
                    assert_eq!(big[(y * 8 + x) * c + k], crop[(y * 3 + x) * c + k]);
                }
            }
        }
        // output row 1 of 8 sits a quarter of the way from source row 0 to row
        // 1 (value 8 at column 0)
        assert_eq!(big[8 * c], 0.25 * 8.0);
    }
}

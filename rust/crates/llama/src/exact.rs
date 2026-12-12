//! The exactness check's comparison: one-row steps' logits against the same
//! rows' from windows, bit for bit.
//!
//! Port of `zig/src/families/llama/exact.zig` (33 lines).

/// How many rows of `vocab` bf16 logits differ in any bit between `a` and `b`;
/// the first ones' indices go to `first`.
///
/// Upstream: `exact.zig:5  pub fn differing`.
pub fn differing(a: &[u16], b: &[u16], vocab: usize, first: &mut [usize]) -> usize {
    debug_assert!(vocab > 0 && a.len() == b.len() && a.len() % vocab == 0);
    let mut n: usize = 0;
    for r in 0..a.len() / vocab {
        if a[r * vocab..][..vocab] == b[r * vocab..][..vocab] {
            continue;
        }
        if n < first.len() {
            first[n] = r;
        }
        n += 1;
    }
    n
}

/// Flips the lowest bit of one logit in row `row`: the planted difference the
/// check must report.
///
/// Upstream: `exact.zig:17  pub fn plant`.
pub fn plant(rows: &mut [u16], vocab: usize, row: usize) {
    rows[row * vocab + vocab / 2] ^= 1;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors exact.zig:21: equal rows pass, a planted row is reported by
    /// index, and only it.
    #[test]
    fn a_planted_row_is_reported_by_index() {
        let vocab = 8;
        let mut a = [0u16; 4 * 8];
        for (i, x) in a.iter_mut().enumerate() {
            *x = (0x3f80 + i) as u16;
        }
        let mut b = a;
        let mut first = [0usize; 4];
        assert_eq!(differing(&a, &b, vocab, &mut first), 0);
        plant(&mut b, vocab, 2);
        assert_eq!(differing(&a, &b, vocab, &mut first), 1);
        assert_eq!(first[0], 2);
        plant(&mut b, vocab, 2);
        assert_eq!(differing(&a, &b, vocab, &mut first), 0);
    }
}

//! A tensor's bf16 (scale, bias) pairs as one 16-bit index a group into a
//! table of its distinct pairs.
//!
//! Port of `zig/src/families/flashnext/scale_pairs.zig` (45 lines).

/// Distinct pairs a table holds at most: what a 16-bit index reaches.
pub const MOST: usize = 1 << 16;
/// The open-addressing slots (four times the table).
pub const SLOTS: usize = 1 << 18;

/// The pair table overflowed (upstream's `error.TooManyPairs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TooManyPairs;

impl std::fmt::Display for TooManyPairs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TooManyPairs")
    }
}

impl std::error::Error for TooManyPairs {}

/// `groups` (scale, bias) pairs as indices into `table` (pairs in
/// first-seen order); the count of distinct pairs (upstream
/// scale_pairs.zig:8 index). `seen` is the open-addressed slot array, zero
/// cleared first.
pub fn index(
    scales: &[u16],
    biases: &[u16],
    out: &mut [u16],
    table: &mut [u32; MOST],
    seen: &mut [u32; SLOTS],
) -> Result<usize, TooManyPairs> {
    seen.fill(0);
    let mut n: usize = 0;
    for ((s, b), o) in scales.iter().zip(biases).zip(out.iter_mut()) {
        let pair = (*b as u32) << 16 | *s as u32;
        let mut h = ((pair.wrapping_mul(2654435761)) >> 14) as usize;
        loop {
            let at = seen[h];
            if at == 0 {
                if n == MOST {
                    return Err(TooManyPairs);
                }
                table[n] = pair;
                n += 1;
                seen[h] = n as u32;
                *o = (n - 1) as u16;
                break;
            }
            if table[at as usize - 1] == pair {
                *o = at as u16 - 1;
                break;
            }
            h = (h + 1) & (SLOTS - 1);
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_index_in_first_seen_order_and_give_back_each_groups_scale_and_bias() {
        // upstream scale_pairs.zig:30's test
        let s = [7u16, 9, 7, 7, 1];
        let b = [3u16, 3, 3, 4, 0];
        let mut out = [0u16; 5];
        let mut table = [0u32; MOST];
        let mut seen = [0u32; SLOTS];
        assert_eq!(index(&s, &b, &mut out, &mut table, &mut seen), Ok(4));
        assert_eq!(out, [0, 1, 0, 2, 3]);
        for i in 0..s.len() {
            assert_eq!((b[i] as u32) << 16 | s[i] as u32, table[out[i] as usize]);
        }
    }
}

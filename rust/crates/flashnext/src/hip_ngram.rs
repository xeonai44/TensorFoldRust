//! The n-gram table rows of a window on the host, where the tables live:
//! the HIP engine gathers these rows' bytes.
//!
//! Port of `zig/src/families/flashnext/hip/ngram.zig` (72 lines) and its
//! test.

use crate::config::{self, PleRef};

/// Upstream: `ngram.zig:5  pub const heads`.
pub const HEADS: usize = 16;
/// Upstream: `ngram.zig:6  pub const n`.
pub const N: usize = 3;
/// Tokens before a window the hashes read.
///
/// Upstream: `ngram.zig:8  pub const context`.
pub const CONTEXT: usize = N - 1;

/// Upstream: `ngram.zig:10  pub const Hasher`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hasher {
    pub reference: PleRef,
    pub per: usize,
}

impl Hasher {
    /// Upstream: `ngram.zig:14  pub fn init`.
    pub fn init(c: &config::Config) -> Result<Hasher, config::Error> {
        Ok(Hasher {
            reference: config::ple_ref(c)?,
            per: c.ngram_heads,
        })
    }

    /// Row ids `[tokens.len()][heads]` for `tokens` after `history` (oldest
    /// first); eos starts a new segment.
    ///
    /// Upstream: `ngram.zig:19  pub fn ids`.
    ///
    /// # Panics
    ///
    /// Panics when `out.len() != tokens.len()` or a row is shorter than
    /// [`HEADS`].
    pub fn ids(&self, history: [i64; CONTEXT], tokens: &[u32], out: &mut [[u32; HEADS]]) {
        assert_eq!(out.len(), tokens.len());
        let mut seq = [0i64; CONTEXT + 1];
        seq[..CONTEXT].copy_from_slice(&history);
        let mut run = 0usize;
        for &t in &history {
            run = if t == self.reference.eos {
                0
            } else {
                (run + 1).min(CONTEXT)
            };
        }
        for (&tok, row) in tokens.iter().zip(out.iter_mut()) {
            seq[CONTEXT] = i64::from(tok);
            for (head, id) in row.iter_mut().enumerate() {
                let mut mixed: u64 = 0;
                let terms = 2 + head / self.per;
                for q in 0..terms {
                    let t = if run >= q {
                        seq[CONTEXT - q]
                    } else {
                        self.reference.eos
                    };
                    let term = (t as u64).wrapping_mul(self.reference.multipliers[q] as u64);
                    mixed = if q == 0 { term } else { mixed ^ term };
                }
                let mixed_i = mixed as i64;
                let size = self.reference.sizes[head];
                let offset = self.reference.offsets[head];
                *id = u32::try_from(mixed_i.rem_euclid(size) + offset)
                    .expect("ngram row id fits u32");
            }
            run = if i64::from(tok) == self.reference.eos {
                0
            } else {
                (run + 1).min(CONTEXT)
            };
            seq.copy_within(1..CONTEXT + 1, 0);
        }
    }
}

/// The history after `tokens`: their last `context` tokens, the older
/// history before them.
///
/// Upstream: `ngram.zig:42  pub fn after`.
#[must_use]
pub fn after(history: [i64; CONTEXT], tokens: &[u32]) -> [i64; CONTEXT] {
    let mut out = history;
    for &t in tokens {
        out.copy_within(1..CONTEXT, 0);
        out[CONTEXT - 1] = i64::from(t);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../fixtures/config.json");

    /// Mirrors `ngram.zig:51  test "the hashes of a window with eos inside equal the reference's rows"`.
    #[test]
    fn hashes_of_a_window_with_eos_inside_match_reference_rows() {
        let c = config::parse(FIXTURE).unwrap();
        let h = Hasher::init(&c).unwrap();
        let tokens = [
            5u32, 248044, 77, 90000, 248044, 248044, 3, 4, 248319, 0, 12,
        ];
        let mut rows = [[0u32; HEADS]; 11];
        h.ids([11, 248044], &tokens, &mut rows);
        // the Python embedding's ids() on the same history and tokens
        let first = [
            15389869u32, 18392917, 16611476, 15060967, 3987706, 9663979, 5318554, 11040574,
            12308622, 3745007, 15226805,
        ];
        let last = [
            315720898u32, 301167364, 315908561, 316215863, 315670648, 300986548, 306094789,
            314073144, 315610311, 302201836, 314647527,
        ];
        for (row, (&a, &b)) in rows.iter().zip(first.iter().zip(last.iter())) {
            assert_eq!(a, row[0]);
            assert_eq!(b, row[HEADS - 1]);
        }
        assert_eq!(&rows[0][0..4], &[15389869, 39778609, 55713969, 62213332]);
        assert_eq!(
            &rows[3][8..12],
            &[160450612, 188182008, 207605318, 236922708]
        );
        // a window cut in two hashes the same rows when the second part starts
        // from the first part's history
        let mut split = [[0u32; HEADS]; 11];
        h.ids([11, 248044], &tokens[0..4], &mut split[0..4]);
        h.ids(
            after([11, 248044], &tokens[0..4]),
            &tokens[4..],
            &mut split[4..],
        );
        assert_eq!(rows, split);
    }
}

//! A finite BF16 row's bounded top-k, ordered by value then id, with scratch
//! owned by the draw.
//!
//! Port of `zig/src/core/lanes/sampling_row_topk.zig` (124 lines). Zig's SIMD
//! block tests are the equivalent scalar walk; the mirrored walk pins it.

use crate::grammar;
use crate::sampling::{self, Candidate, Sampling};
use crate::sampling_row::{self as row_draw, Error, key};

/// The bounded selection's capacity.
const CAPACITY: usize = 128;

/// One selected word: its order key, its bf16 bits and its id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    key: u16,
    word: u16,
    id: u64,
}

/// Inserts a finite allowed word that beats the k-th key, after equal keys so
/// ties keep id order.
///
/// Upstream: `sampling_row_topk.zig:14  inline fn consider`.
fn consider(
    selected: &mut [Entry; CAPACITY],
    filled: &mut usize,
    k: usize,
    word: u16,
    id: usize,
    mask: &[u32],
) {
    if !mask.is_empty() && !grammar::allows(mask, id) {
        return;
    }
    let rank = key(word);
    if *filled == k && rank <= selected[k - 1].key {
        return;
    }
    let mut at = (*filled).min(k - 1);
    while at > 0 && rank > selected[at - 1].key {
        selected[at] = selected[at - 1];
        at -= 1;
    }
    selected[at] = Entry {
        key: rank,
        word,
        id: id as u64,
    };
    *filled = (*filled + 1).min(k);
}

/// The k best allowed words of a finite row, ordered by key then id; skips
/// blocks that allow nothing or cannot win.
///
/// Upstream: `sampling_row_topk.zig:28  fn select`.
fn select(
    logits: &[u16],
    k: usize,
    mask: &[u32],
    selected: &mut [Entry; CAPACITY],
) -> Result<usize, Error> {
    /// One mask word's logits.
    const BLOCK: usize = 32;
    let mut filled: usize = 0;
    let mut at: usize = 0;
    while at + BLOCK <= logits.len() {
        let row: [u16; BLOCK] = logits[at..at + BLOCK].try_into().expect("32 words");
        if row.iter().any(|w| w & 0x7f80 == 0x7f80) {
            return Err(Error::NonfiniteLogits);
        }
        let bits = row_draw::mask_word(mask, at / BLOCK);
        if bits != 0 {
            let mut ranks = row_draw::keys(row);
            if bits != u32::MAX {
                for (rank, allow) in ranks
                    .iter_mut()
                    .zip(row_draw::spread::<BLOCK>(u64::from(bits)))
                {
                    if !allow {
                        *rank = 0;
                    }
                }
            }
            if filled != k || *ranks.iter().max().expect("32 words") > selected[k - 1].key {
                let mut left = bits;
                while left != 0 {
                    let lane = left.trailing_zeros() as usize;
                    consider(selected, &mut filled, k, logits[at + lane], at + lane, mask);
                    left &= left - 1;
                }
            }
        }
        at += BLOCK;
    }
    for (id, &word) in logits.iter().enumerate().skip(at) {
        if word & 0x7f80 == 0x7f80 {
            return Err(Error::NonfiniteLogits);
        }
        consider(selected, &mut filled, k, word, id, mask);
    }
    Ok(filled)
}

/// None retains the general draw for unbounded or larger top-k and greedy
/// requests.
///
/// Upstream: `sampling_row_topk.zig:57  pub fn draw`.
///
/// # Errors
/// [`Error::NonfiniteLogits`], [`Error::NoAllowedToken`] when nothing is
/// allowed, or the keyed sampler's refusal.
pub fn draw(
    logits: &[u16],
    settings: Sampling,
    position: u64,
    mask: &[u32],
) -> Result<Option<u32>, Error> {
    if settings.temperature <= 0.0 || settings.top_k == 0 || settings.top_k as usize > CAPACITY {
        return Ok(None);
    }
    let mut selected = [Entry {
        key: 0,
        word: 0,
        id: 0,
    }; CAPACITY];
    // Validate the whole row, including masked tokens and candidates below the cut.
    let filled = select(logits, settings.top_k as usize, mask, &mut selected)?;
    if filled == 0 {
        return Err(Error::NoAllowedToken);
    }
    let mut candidates = [Candidate { value: 0.0, id: 0 }; CAPACITY];
    for (out, entry) in candidates[..filled].iter_mut().zip(&selected[..filled]) {
        *out = Candidate {
            value: row_draw::value(entry.word),
            id: entry.id,
        };
    }
    // The canonical fp64 sampler needs only its scaled values and optional
    // probabilities for this ordered cut.
    let chosen = sampling::choose_ordered(&candidates[..filled], position, settings)
        .map_err(Error::Sampling)?;
    Ok(Some(chosen as u32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::test_rng::Rng;

    fn rand_u16(r: &mut Rng) -> u16 {
        r.less_than(u16::MAX as u32 + 1) as u16
    }

    fn rand_u32(r: &mut Rng) -> u32 {
        ((r.less_than(u16::MAX as u32 + 1)) << 16) | r.less_than(u16::MAX as u32 + 1)
    }

    /// The scalar walk `select` replaces: every word validated, then inserted
    /// after its equal keys (sampling_row_topk.zig:78).
    fn select_scalar(
        logits: &[u16],
        k: usize,
        mask: &[u32],
        selected: &mut [Entry; CAPACITY],
    ) -> Result<usize, Error> {
        let mut filled: usize = 0;
        for (id, &word) in logits.iter().enumerate() {
            if word & 0x7f80 == 0x7f80 {
                return Err(Error::NonfiniteLogits);
            }
            consider(selected, &mut filled, k, word, id, mask);
        }
        Ok(filled)
    }

    /// Mirrors sampling_row_topk.zig:96: the blocked selection equals the
    /// scalar walk over ties, zeros, masks, tails and non-finite words.
    #[test]
    fn the_blocked_selection_equals_the_scalar_walk() {
        let mut rng = Rng::new(0x5eed);
        let mut words = vec![0u16; 4099];
        let mut mask = vec![0u32; 4099usize.div_ceil(32)];
        for case in 0..400 {
            let n = 1 + rng.less_than(words.len() as u32) as usize;
            let narrow = case % 2 == 1; // eight adjacent words: k-th keys and block maxima often differ by one
            for w in &mut words[..n] {
                *w = if narrow {
                    0x3f80 + rng.less_than(8) as u16
                } else {
                    match rng.less_than(8) {
                        0 => 0, // +0 and -0 share a key
                        1 => 0x8000,
                        2 => 0x4000 | rng.less_than(4) as u16, // a few tied values
                        _ => rand_u16(&mut rng) & !0x0080,     // never all-ones exponents here
                    }
                };
            }
            if case % 3 == 0 {
                // big values late in the row, so early blocks are full and later skipped
                for _ in 0..n / 64 + 1 {
                    let back = rng.less_than(n.min(64) as u32) as usize;
                    words[n - 1 - back] = 0x4700;
                }
            }
            let shape = (case / 2) % 8; // no mask, dense, mostly zero words, one id, none allowed, short, dense, no mask
            let zero = shape == 3 || shape == 4;
            for m in &mut mask {
                *m = if zero || (shape == 2 && rng.less_than(8) != 0) {
                    0
                } else {
                    rand_u32(&mut rng)
                };
            }
            if shape == 3 {
                let id = rng.less_than(n as u32) as usize;
                mask[id / 32] = 1 << (rng.less_than(32) as usize);
            }
            let width = if shape == 5 {
                1 + rng.less_than((n.div_ceil(32)) as u32) as usize
            } else {
                n.div_ceil(32)
            };
            let m: &[u32] = if shape == 0 || shape == 7 {
                &[]
            } else {
                &mask[..width]
            };
            if case % 5 == 2 {
                let at = rng.less_than(n as u32) as usize;
                words[at] = if case % 2 == 0 { 0x7fc0 } else { 0xff80 }; // NaN or -inf
            }
            let k = 1 + rng.less_than(CAPACITY as u32) as usize;
            let mut a = [Entry {
                key: 0,
                word: 0,
                id: 0,
            }; CAPACITY];
            let mut b = a;
            let want = select_scalar(&words[..n], k, m, &mut a);
            let got = select(&words[..n], k, m, &mut b);
            match want {
                Ok(filled) => {
                    assert_eq!(filled, got.expect("a finite row"));
                    for (x, y) in a[..filled].iter().zip(&b[..filled]) {
                        assert_eq!(x.id, y.id);
                        assert_eq!(x.word, y.word);
                    }
                }
                Err(e) => assert_eq!(got, Err(e)),
            }
        }
    }

    /// Mirrors sampling_row_topk.zig:132: a non-finite word inside a block the
    /// selection skips is still refused.
    #[test]
    fn a_non_finite_word_inside_a_skipped_block_is_still_refused() {
        let mut words = [0x3f80u16; 96]; // 1.0
        for w in &mut words[..32] {
            *w = 0x4000; // 2.0 fills k = 4 in the first block
        }
        words[70] = 0xff80; // -inf in the third block, whose largest key is below the selection's
        let mut selected = [Entry {
            key: 0,
            word: 0,
            id: 0,
        }; CAPACITY];
        assert_eq!(
            select(&words, 4, &[], &mut selected),
            Err(Error::NonfiniteLogits)
        );
    }
}

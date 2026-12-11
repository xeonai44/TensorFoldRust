//! The host draw over a row of bf16 logits: greedy, the keyed fp64 sampler
//! over the top_k, or a grammar mask's tokens.
//!
//! Port of `zig/src/core/lanes/sampling_row.zig` (237 lines). Zig's SIMD
//! (`@Vector`) is written as the equivalent scalar walk over the same blocks;
//! the mirrored walks pin that both agree.

use crate::grammar;
use crate::sampling::{self, Sampling};
use crate::sampling_row_topk as topk;

/// A bf16 word as the f64 the keyed sampler reads.
///
/// Upstream: `sampling_row.zig:9  pub fn value`.
pub fn value(word: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(word) << 16))
}

/// A finite bf16 word's order key: numeric order as unsigned order, both zeros
/// 0x8000, every finite key above zero.
///
/// Upstream: `sampling_row.zig:14  pub fn key`.
pub fn key(word: u16) -> u16 {
    if word & 0x8000 != 0 {
        word.wrapping_neg()
    } else {
        word ^ 0x8000
    }
}

/// [`key`] over a row of finite words.
///
/// Upstream: `sampling_row.zig:19  pub fn keys`.
pub fn keys<const N: usize>(words: [u16; N]) -> [u16; N] {
    words.map(key)
}

/// The allowed bits of mask word `w`: all without a mask, none past its end.
///
/// Upstream: `sampling_row.zig:26  pub fn maskWord`.
pub fn mask_word(mask: &[u32], w: usize) -> u32 {
    if mask.is_empty() {
        u32::MAX
    } else {
        mask.get(w).copied().unwrap_or(0)
    }
}

/// Lane i is bit i of `bits`.
///
/// Upstream: `sampling_row.zig:32  pub fn spread`.
pub fn spread<const N: usize>(bits: u64) -> [bool; N] {
    assert!(N <= 64);
    std::array::from_fn(|i| (bits >> i) & 1 == 1)
}

/// The scan's block width.
const BLOCK: usize = 64;

/// A row's first largest allowed id (None when none is allowed) and how many
/// ids are allowed.
///
/// Upstream: `sampling_row.zig:52  pub const Scan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scan {
    pub best: Option<usize>,
    pub allowed: usize,
}

/// The row's first largest allowed id and the allowed count.
///
/// Upstream: `sampling_row.zig:57  pub fn scan`.
///
/// # Errors
/// [`Error::NonfiniteLogits`] when any word is a NaN or infinity, allowed or
/// not.
pub fn scan(logits: &[u16], mask: &[u32]) -> Result<Scan, Error> {
    scan_row(!mask.is_empty(), logits, mask)
}

/// [`scan`] with the mask's presence fixed: an unmasked row reads no mask
/// words.
///
/// Upstream: `sampling_row.zig:62  fn scanRow`.
fn scan_row(masked: bool, logits: &[u16], mask: &[u32]) -> Result<Scan, Error> {
    let mut nonfinite = false;
    let mut top: u16 = 0;
    let mut best: Option<usize> = None;
    let mut allowed: usize = 0;
    let mut at: usize = 0;
    while at + BLOCK <= logits.len() {
        let row: [u16; BLOCK] = logits[at..at + BLOCK].try_into().expect("64 words");
        nonfinite |= row.iter().any(|w| w & 0x7f80 == 0x7f80);
        let bits: u64 = if masked {
            u64::from(mask_word(mask, at / 32)) | (u64::from(mask_word(mask, at / 32 + 1)) << 32)
        } else {
            u64::MAX
        };
        if bits != 0 {
            allowed += bits.count_ones() as usize;
            let mut ranks = keys(row);
            if bits != u64::MAX {
                for (rank, allow) in ranks.iter_mut().zip(spread::<BLOCK>(bits)) {
                    if !allow {
                        *rank = 0;
                    }
                }
            }
            let most = *ranks.iter().max().expect("64 words");
            if most > top {
                top = most;
                let first = ranks.iter().position(|&r| r == most).expect("the max");
                best = Some(at + first);
            }
        }
        at += BLOCK;
    }
    if nonfinite {
        return Err(Error::NonfiniteLogits);
    }
    for (id, &word) in logits.iter().enumerate().skip(at) {
        if word & 0x7f80 == 0x7f80 {
            return Err(Error::NonfiniteLogits);
        }
        if masked && !grammar::allows(mask, id) {
            continue;
        }
        allowed += 1;
        if key(word) > top {
            top = key(word);
            best = Some(id);
        }
    }
    Ok(Scan { best, allowed })
}

/// Inserts an allowed candidate among the best `values.len` after equal
/// values, or appends it when all are kept.
///
/// Upstream: `sampling_row.zig:104  inline fn keep`.
fn keep(values: &mut [f64], ids: &mut [u64], filled: &mut usize, all: bool, x: f64, id: usize) {
    let k = values.len();
    if all {
        values[*filled] = x;
        ids[*filled] = id as u64;
        *filled += 1;
        return;
    }
    if *filled == k && x <= values[k - 1] {
        return;
    }
    let mut at = (*filled).min(k - 1);
    while at > 0 && x > values[at - 1] {
        values[at] = values[at - 1];
        ids[at] = ids[at - 1];
        at -= 1;
    }
    values[at] = x;
    ids[at] = id as u64;
    *filled = (*filled + 1).min(k);
}

/// The row's draw: the bounded top-k when it applies, else the unchanged
/// keyed sampler over the allowed candidates; a mask keeps its allowed ones.
///
/// Upstream: `sampling_row.zig:125  pub fn draw`.
///
/// # Errors
/// [`Error::NonfiniteLogits`], [`Error::NoAllowedToken`] when the mask allows
/// nothing, or the keyed sampler's refusal.
pub fn draw(
    logits: &[u16],
    settings: Option<Sampling>,
    position: u64,
    mask: &[u32],
) -> Result<u32, Error> {
    if let Some(s) = settings {
        if let Some(token) = topk::draw(logits, s, position, mask)? {
            return Ok(token);
        }
    }
    let row = scan(logits, mask)?;
    let best = row.best.ok_or(Error::NoAllowedToken)?;
    let Some(s) = settings else {
        return Ok(best as u32);
    };
    if s.temperature <= 0.0 {
        return Ok(best as u32);
    }
    let k = if s.top_k == 0 {
        row.allowed
    } else {
        row.allowed.min(s.top_k as usize)
    };
    let mut values = vec![0f64; k];
    let mut ids = vec![0u64; k];
    let mut filled: usize = 0;
    if mask.is_empty() {
        for (id, &word) in logits.iter().enumerate() {
            keep(
                &mut values,
                &mut ids,
                &mut filled,
                k == row.allowed,
                value(word),
                id,
            );
        }
    } else {
        for (w, &bits) in mask
            .iter()
            .take(mask.len().min(logits.len().div_ceil(32)))
            .enumerate()
        {
            let mut left = bits;
            while left != 0 {
                let id = w * 32 + left.trailing_zeros() as usize;
                if id >= logits.len() {
                    break;
                }
                keep(
                    &mut values,
                    &mut ids,
                    &mut filled,
                    k == row.allowed,
                    value(logits[id]),
                    id,
                );
                left &= left - 1;
            }
        }
    }
    Ok(sampling::choose(&values, &ids, position, s).map_err(Error::Sampling)? as u32)
}

/// The row draw's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NonfiniteLogits,
    NoAllowedToken,
    Sampling(sampling::SamplingError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NonfiniteLogits => f.write_str("NonfiniteLogits"),
            Error::NoAllowedToken => f.write_str("NoAllowedToken"),
            Error::Sampling(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling_row_topk;
    use tensorfold_core::test_rng::Rng;

    const TEST_VOCAB: usize = 4099;
    /// The wide row the blocked walks are measured on (sampling_row_test.zig:8).
    const VOCAB: usize = 248320;

    fn rand_u32(r: &mut Rng) -> u32 {
        ((r.less_than(u16::MAX as u32 + 1)) << 16) | r.less_than(u16::MAX as u32 + 1)
    }

    fn rand_u64(r: &mut Rng) -> u64 {
        (u64::from(rand_u32(r)) << 32) | u64::from(rand_u32(r))
    }

    fn rand_u16(r: &mut Rng) -> u16 {
        r.less_than(u16::MAX as u32 + 1) as u16
    }

    fn bool_of(r: &mut Rng) -> bool {
        r.less_than(2) == 0
    }

    /// The scalar first pass the scan replaces: every word checked finite, then
    /// the first strictly larger allowed value (sampling_row_test.zig:11).
    fn walk_scan(logits: &[u16], mask: &[u32]) -> Result<Scan, Error> {
        let mut best: Option<usize> = None;
        let mut allowed: usize = 0;
        for (id, &word) in logits.iter().enumerate() {
            let x = value(word);
            if !x.is_finite() {
                return Err(Error::NonfiniteLogits);
            }
            if !mask.is_empty() && !grammar::allows(mask, id) {
                continue;
            }
            allowed += 1;
            if best.is_none() || x > value(logits[best.expect("a best")]) {
                best = Some(id);
            }
        }
        Ok(Scan { best, allowed })
    }

    /// The whole scalar draw the blocked one replaces, kept as the oracle
    /// (sampling_row_test.zig:27).
    fn walk(
        logits: &[u16],
        settings: Option<Sampling>,
        position: u64,
        mask: &[u32],
    ) -> Result<u32, Error> {
        let first = walk_scan(logits, mask)?;
        let best = first.best.ok_or(Error::NoAllowedToken)?;
        let allowed = first.allowed;
        let Some(s) = settings else {
            return Ok(best as u32);
        };
        if s.temperature <= 0.0 {
            return Ok(best as u32);
        }
        let k = if s.top_k == 0 {
            allowed
        } else {
            allowed.min(s.top_k as usize)
        };
        let mut values = vec![0f64; k];
        let mut ids = vec![0u64; k];
        let mut filled: usize = 0;
        for (id, &word) in logits.iter().enumerate() {
            if !mask.is_empty() && !grammar::allows(mask, id) {
                continue;
            }
            let x = value(word);
            if k == allowed {
                values[filled] = x;
                ids[filled] = id as u64;
                filled += 1;
                continue;
            }
            if filled == k && x <= values[k - 1] {
                continue;
            }
            let mut at = filled.min(k - 1);
            while at > 0 && x > values[at - 1] {
                values[at] = values[at - 1];
                ids[at] = ids[at - 1];
                at -= 1;
            }
            values[at] = x;
            ids[at] = id as u64;
            filled = (filled + 1).min(k);
        }
        Ok(sampling::choose(&values, &ids, position, s).map_err(Error::Sampling)? as u32)
    }

    fn expect_scan(logits: &[u16], mask: &[u32]) {
        assert_eq!(scan(logits, mask), walk_scan(logits, mask));
    }

    fn expect_draw(logits: &[u16], s: Option<Sampling>, position: u64, mask: &[u32]) {
        assert_eq!(
            draw(logits, s, position, mask),
            walk(logits, s, position, mask)
        );
    }

    /// A finite word of one of several shapes: wide, a few tied values, zeros
    /// and subnormals, or near one (sampling_row_test.zig:107).
    fn random_word(r: &mut Rng, style: usize) -> u16 {
        let w: u16 = match style {
            0 => rand_u16(r),
            1 => 0x4000 | r.less_than(3) as u16,
            2 => match r.less_than(4) {
                0 => 0,
                1 => 0x8000,
                2 => r.less_than(0x80) as u16,
                _ => 0x8000 | r.less_than(0x80) as u16,
            },
            _ => 0x3f80 + r.less_than(8) as u16,
        };
        if w & 0x7f80 == 0x7f80 { w ^ 0x0080 } else { w }
    }

    /// A mask of one of several shapes, possibly shorter or longer than the
    /// row's words, with bits past the row set (sampling_row_test.zig:100).
    fn fill_mask<'a>(r: &mut Rng, mask: &'a mut [u32], n: usize, shape: usize) -> &'a [u32] {
        let words = n.div_ceil(32);
        mask.fill(0);
        match shape {
            0 => return &[],
            1 => return &mask[..words], // nothing allowed
            2 => mask[..words].fill(u32::MAX),
            3 => {
                let id = r.less_than(n as u32) as usize;
                mask[id / 32] = 1 << (id % 32);
            }
            4 => {
                let w = r.less_than(words as u32) as usize;
                mask[w] = 0x8000_0000; // bit 31 alone, maybe past the row
            }
            5 => {
                for m in &mut mask[..words] {
                    *m = rand_u32(r);
                }
            }
            6 => {
                for _ in 0..1 + r.less_than(24) {
                    let id = r.less_than(n as u32) as usize;
                    mask[id / 32] |= 1 << (id % 32);
                }
            }
            7 => {
                for m in &mut mask[..words] {
                    *m = rand_u32(r);
                }
                let short = 1 + r.less_than(words as u32) as usize;
                return &mask[..short]; // short: ids past it are not allowed
            }
            _ => {
                for m in &mut mask[..words] {
                    *m = if bool_of(r) { 0 } else { rand_u32(r) };
                }
                for m in &mut mask[words..] {
                    *m = u32::MAX; // long: words past the row change nothing
                }
                return mask;
            }
        }
        if n % 32 != 0 && bool_of(r) {
            mask[words - 1] |= !0u32 << (n % 32); // bits past the row
        }
        &mask[..words]
    }

    /// Plants a largest value at several ids (often tied, often masked) and
    /// sometimes a non-finite word (sampling_row_test.zig:127).
    fn plant(r: &mut Rng, logits: &mut [u16], case: usize) {
        let n = logits.len();
        for _ in 0..r.less_than(4) {
            let at = r.less_than(n as u32) as usize;
            logits[at] = if bool_of(r) { 0x4700 } else { 0x46ff };
        }
        if case % 3 == 0 {
            logits[n - 1] = 0x4700; // the tail's last id
        }
        if case % 7 == 2 {
            const NONFINITE: [u16; 5] = [0x7f80, 0xff80, 0x7fc0, 0xffc1, 0x7f81];
            let at = r.less_than(n as u32) as usize;
            logits[at] = NONFINITE[r.less_than(5) as usize];
        }
    }

    /// A row with its values and ids (sampling_row.zig:206).
    fn test_row(words: &mut [u16], values: &mut [f64], ids: &mut [u64]) {
        for i in 0..words.len() {
            let x: f32 = ((i * 37) % 257) as f32 / 8.0 - 16.0;
            words[i] = (x.to_bits() >> 16) as u16;
            values[i] = value(words[i]);
            ids[i] = i as u64;
        }
    }

    /// Mirrors sampling_row.zig:212: candidate selection preserves
    /// full-vocabulary keyed draws and tie order.
    #[test]
    fn candidate_selection_preserves_full_vocabulary_keyed_draws_and_tie_order() {
        let mut words = [0u16; TEST_VOCAB];
        let mut values = [0f64; TEST_VOCAB];
        let mut ids = [0u64; TEST_VOCAB];
        test_row(&mut words, &mut values, &mut ids);
        for k in [0u32, 1, 20, 257, TEST_VOCAB as u32] {
            for position in [0u64, 128, 65536] {
                let s = Sampling {
                    seed: 1234,
                    top_k: k,
                    temperature: 0.7,
                    top_p: 0.95,
                    min_p: 0.1,
                };
                let want = sampling::choose(&values, &ids, position, s).expect("a draw");
                assert_eq!(
                    u64::from(draw(&words, Some(s), position, &[]).expect("a row draw")),
                    want
                );
            }
        }
        let greedy = draw(
            &words,
            Some(Sampling {
                seed: 7,
                temperature: 0.0,
                ..Sampling::default()
            }),
            99,
            &[],
        )
        .expect("greedy");
        assert_eq!(draw(&words, None, 0, &[]).expect("greedy"), greedy);
        words[0] = 0x7fc0;
        assert_eq!(draw(&words, None, 0, &[]), Err(Error::NonfiniteLogits));
    }

    /// Mirrors sampling_row.zig:232: a masked draw is the full-vocabulary draw
    /// with the other tokens at -inf.
    #[test]
    fn a_masked_draw_is_the_full_vocabulary_draw_with_other_tokens_at_neg_inf() {
        let mut words = [0u16; TEST_VOCAB];
        let mut values = [0f64; TEST_VOCAB];
        let mut ids = [0u64; TEST_VOCAB];
        test_row(&mut words, &mut values, &mut ids);
        let mut mask = [0u32; TEST_VOCAB.div_ceil(32)];
        for (i, v) in values.iter_mut().enumerate() {
            let on = i % 7 == 3 || i % 1000 == 1;
            if on {
                mask[i / 32] |= 1 << (i % 32);
            } else {
                *v = f64::NEG_INFINITY;
            }
        }
        for k in [0u32, 1, 20, 257, TEST_VOCAB as u32] {
            for position in [0u64, 128, 65536] {
                let s = Sampling {
                    seed: 99,
                    top_k: k,
                    temperature: 0.8,
                    top_p: 0.9,
                    min_p: 0.05,
                };
                let want = sampling::choose(&values, &ids, position, s).expect("a draw");
                assert_eq!(
                    u64::from(draw(&words, Some(s), position, &mask).expect("a row draw")),
                    want
                );
            }
        }
        let greedy = sampling::choose(
            &values,
            &ids,
            0,
            Sampling {
                seed: 1,
                temperature: 0.0,
                ..Sampling::default()
            },
        )
        .expect("greedy");
        assert_eq!(
            u64::from(draw(&words, None, 0, &mask).expect("greedy")),
            greedy
        );
        mask.fill(0);
        assert_eq!(draw(&words, None, 0, &mask), Err(Error::NoAllowedToken));
    }

    /// Mirrors sampling_row.zig:246: bf16 keys preserve numeric order over
    /// every finite word and both zero encodings.
    #[test]
    fn bf16_keys_preserve_numeric_order_over_every_finite_word_and_both_zeros() {
        for bits in 0..=u16::MAX {
            let a = bits;
            if a & 0x7f80 == 0x7f80 {
                continue;
            }
            assert!(key(a) > 0);
            assert_eq!(key(a), keys([a])[0]);
            for b in [
                a ^ 0x8000,
                a.wrapping_add(1),
                a.wrapping_sub(1),
                0,
                0x8000,
                0x7f7f,
                0xff7f,
            ] {
                if b & 0x7f80 == 0x7f80 {
                    continue;
                }
                assert_eq!(value(a) < value(b), key(a) < key(b));
                assert_eq!(value(a) == value(b), key(a) == key(b));
            }
        }
    }

    /// Mirrors sampling_row.zig:264: spread puts bit i of a mask word in lane i.
    #[test]
    fn spread_puts_bit_i_of_a_mask_word_in_lane_i() {
        let mut rng = Rng::new(64);
        for case in 0..512 {
            let wide: u64 = if case < 64 {
                1u64 << case
            } else {
                rand_u64(&mut rng)
            };
            let lanes64: [bool; 64] = spread(wide);
            let lanes32: [bool; 32] = spread(wide & 0xffff_ffff);
            for (i, on) in lanes64.iter().enumerate() {
                assert_eq!(wide >> i & 1 == 1, *on);
            }
            for (i, on) in lanes32.iter().enumerate() {
                assert_eq!(wide >> i & 1 == 1, *on);
            }
        }
    }

    /// Mirrors sampling_row.zig:275: a sampled top_k up to 128 picks the
    /// full-row token. (Upstream also proves the heap is untouched with a
    /// failing allocator; Rust allocation failure aborts, so that half has no
    /// counterpart.)
    #[test]
    fn a_sampled_top_k_up_to_128_picks_the_full_row_token() {
        let mut words = [0u16; TEST_VOCAB];
        let mut values = [0f64; TEST_VOCAB];
        let mut ids = [0u64; TEST_VOCAB];
        test_row(&mut words, &mut values, &mut ids);
        for k in [1u32, 20, 128] {
            for position in [0u64, 191] {
                let s = Sampling {
                    seed: 1234,
                    temperature: 1.0,
                    top_p: 0.95,
                    top_k: k,
                    min_p: 0.0,
                };
                let want = sampling::choose(&values, &ids, position, s).expect("a draw");
                assert_eq!(
                    u64::from(draw(&words, Some(s), position, &[]).expect("a row draw")),
                    want
                );
            }
        }
    }

    /// Mirrors sampling_row_test.zig:136: the blocked row scan equals the
    /// scalar walk over sizes, ties, zeros, masks, tails and non-finite words.
    #[test]
    fn the_blocked_row_scan_equals_the_scalar_walk() {
        let mut rng = Rng::new(0x2832);
        let mut logits = vec![0u16; VOCAB + 97];
        let mut mask = vec![0u32; (VOCAB + 97).div_ceil(32) + 3];
        let sizes = [
            1usize,
            2,
            31,
            32,
            33,
            63,
            64,
            65,
            127,
            128,
            129,
            191,
            4099,
            4096,
            VOCAB - 1,
            VOCAB,
            VOCAB + 97,
        ];
        for n in sizes {
            let cases = if n > 5000 { 36 } else { 360 };
            for case in 0..cases {
                let style = case % 4;
                for w in &mut logits[..n] {
                    *w = random_word(&mut rng, style);
                }
                plant(&mut rng, &mut logits[..n], case);
                let extra = n.div_ceil(32) + 3;
                let m = fill_mask(&mut rng, &mut mask[..extra], n, (case / 4) % 9);
                expect_scan(&logits[..n], m);
                expect_draw(&logits[..n], None, 0, m);
                expect_draw(
                    &logits[..n],
                    Some(Sampling {
                        seed: 3,
                        temperature: 0.0,
                        ..Sampling::default()
                    }),
                    5,
                    m,
                );
            }
        }
    }

    /// Mirrors sampling_row_test.zig:163: the mask-word draw keeps the walk's
    /// candidates and sampled tokens.
    #[test]
    fn the_mask_word_draw_keeps_the_walks_candidates_and_sampled_tokens() {
        let mut rng = Rng::new(0x0028_325a);
        let mut logits = vec![0u16; VOCAB];
        let mut mask = vec![0u32; VOCAB.div_ceil(32) + 3];
        for n in [1usize, 33, 64, 65, 4099, VOCAB] {
            let cases = if n > 5000 { 27 } else { 81 };
            for case in 0..cases {
                for w in &mut logits[..n] {
                    *w = random_word(&mut rng, case % 4);
                }
                plant(&mut rng, &mut logits[..n], case);
                let shape = (case / 3) % 9;
                let m = fill_mask(&mut rng, &mut mask[..n.div_ceil(32) + 3], n, shape);
                // a wide row samples all allowed ids (top_k 0) only under a sparse mask
                let ks = [0u32, 1, 7, 20, 300];
                let sparse = shape == 1 || shape == 3 || shape == 4 || shape == 6;
                let ks: &[u32] = if n > 5000 && !sparse { &ks[1..] } else { &ks };
                for &k in ks {
                    let s = Sampling {
                        seed: 41 + case as u64,
                        top_k: k,
                        temperature: 0.8,
                        top_p: 0.9,
                        min_p: 0.02,
                    };
                    expect_draw(&logits[..n], Some(s), 1000 + case as u64, m);
                }
            }
        }
    }

    /// Mirrors sampling_row_test.zig:189: the blocked scan keeps the first of
    /// two equal or adjacent words in a block, the next block or the tail.
    #[test]
    fn the_blocked_scan_keeps_the_first_of_equal_or_adjacent_words() {
        let mut logits = [0xff7fu16; 136];
        for bits in 0..=u16::MAX {
            let a = bits;
            if a & 0x7f80 == 0x7f80 {
                continue;
            }
            for b in [a, a ^ 0x8000, a.wrapping_add(1)] {
                if b & 0x7f80 == 0x7f80 {
                    continue;
                }
                for at in [40usize, 100, 130] {
                    logits[3] = a;
                    logits[at] = b;
                    expect_scan(&logits, &[]);
                    logits[3] = 0xff7f;
                    logits[at] = 0xff7f;
                }
            }
        }
    }

    /// Mirrors sampling_row_test.zig:207: the blocked scan refuses every
    /// non-finite encoding in a block nothing is allowed from.
    #[test]
    fn the_blocked_scan_refuses_non_finite_words_even_where_nothing_is_allowed() {
        let mut logits = [0x3f80u16; 200];
        let mut mask = [0u32; 7];
        mask[6] = 1; // id 192 alone is allowed; ids 0..191 are three blocks without an allowed id
        for bits in 0..=u16::MAX {
            let w = bits;
            if w & 0x7f80 != 0x7f80 {
                continue;
            }
            for at in [0usize, 63, 64, 130, 199] {
                logits[at] = w;
                assert_eq!(scan(&logits, &mask), Err(Error::NonfiniteLogits));
                assert_eq!(scan(&logits, &mask[..1]), Err(Error::NonfiniteLogits));
                logits[at] = 0x3f80;
            }
        }
        assert_eq!(scan(&logits, &mask).expect("allowed").best, Some(192));
        assert_eq!(scan(&logits, &mask[..6]).expect("allowed").best, None);
        assert_eq!(
            draw(&logits, None, 0, &mask[..6]),
            Err(Error::NoAllowedToken)
        );
        assert_eq!(draw(&[], None, 0, &[]), Err(Error::NoAllowedToken));
        let _ = sampling_row_topk::draw;
    }
}

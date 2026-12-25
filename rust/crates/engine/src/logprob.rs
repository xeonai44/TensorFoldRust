//! A committed token's log probability under the target's raw distribution, with its
//! best tokens (OpenAI logprobs).
//!
//! Port of `zig/src/core/lanes/logprob.zig`.

/// The most alternatives a row carries (OpenAI's `top_logprobs` limit).
///
/// Upstream: `logprob.zig:4  pub const max_top = 20;`
pub const MAX_TOP: usize = 20;

/// The words a backend writes for one row: the log normalizer, the pick's logit,
/// the best ids, their logits, the rank.
///
/// Upstream: `logprob.zig:7  pub const words = 3 + 2 * max_top;`
pub const ROW_WORDS: usize = 3 + 2 * MAX_TOP;

/// The words a backend writes for one row.
///
/// Upstream: `logprob.zig:9  pub const Row = struct { ... }`.
#[derive(Clone, Copy, Debug, Default)]
pub struct LogprobRow {
    /// The committed token.
    pub token: u32,
    /// Its log probability; NaN when it was forced and is not among the best `count`.
    pub logprob: f32,
    /// How many of the `ids`/`logprobs` entries are meaningful.
    pub count: u8,
    /// Best ids, logit descending, ties by the lower id.
    pub ids: [u32; MAX_TOP],
    /// Their log probabilities.
    pub logprobs: [f32; MAX_TOP],
    /// vLLM's: the vocabulary's tokens at or above it, itself included, when the
    /// backend was asked for it.
    pub rank: u32,
}

fn bf16_word(word: u16) -> f32 {
    f32::from_bits((word as u32) << 16)
}

impl LogprobRow {
    /// One row from a backend's words: `pick` is the token whose logit the backend
    /// gathered, `count` best ids follow.
    ///
    /// Upstream: `logprob.zig:16  Row.fromWords`.
    pub fn from_words(w: &[u32], pick: u32, count: u8) -> LogprobRow {
        assert!(count as usize <= MAX_TOP && w.len() >= ROW_WORDS);
        let lse = f32::from_bits(w[0]);
        let mut r = LogprobRow {
            token: pick,
            logprob: f32::from_bits(w[1]) - lse,
            count,
            ids: [0; MAX_TOP],
            logprobs: [0.0; MAX_TOP],
            rank: w[2 + 2 * MAX_TOP],
        };
        for i in 0..count as usize {
            r.ids[i] = w[2 + i];
            r.logprobs[i] = f32::from_bits(w[2 + MAX_TOP + i]) - lse;
        }
        r
    }

    /// A forced token's row at this position: its log probability among the best, else NaN.
    ///
    /// Upstream: `logprob.zig:28  Row.forToken`.
    pub fn for_token(&self, token: u32) -> LogprobRow {
        if token == self.token {
            return *self;
        }
        let mut out = *self;
        out.token = token;
        out.logprob = f32::NAN;
        for i in 0..self.count as usize {
            if self.ids[i] == token {
                out.logprob = self.logprobs[i];
            }
        }
        out
    }

    /// The row of bf16 logits `l` for `pick`: an fp64 normalizer, `count` best ids,
    /// ties to the lower id.
    ///
    /// Upstream: `logprob.zig:42  pub fn bf16Row`.
    pub fn bf16_row(l: &[u16], pick: u32, count: u8) -> LogprobRow {
        bf16_row(l, pick, count)
    }
}

/// The row of bf16 logits `l` for `pick`: an fp64 normalizer, `count` best ids,
/// ties to the lower id.
///
/// Upstream: `logprob.zig:42  pub fn bf16Row`.
pub fn bf16_row(l: &[u16], pick: u32, count: u8) -> LogprobRow {
    let mut most: f64 = f64::NEG_INFINITY;
    for &w in l {
        most = most.max(f64::from(bf16_word(w)));
    }
    let mut sum: f64 = 0.0;
    for &w in l {
        sum += (f64::from(bf16_word(w)) - most).exp();
    }
    let lse: f32 = (most + sum.ln()) as f32;
    let mut r = LogprobRow {
        token: pick,
        logprob: bf16_word(l[pick as usize]) - lse,
        count: MAX_TOP as u8,
        ids: [0; MAX_TOP],
        logprobs: [0.0; MAX_TOP],
        rank: 0,
    };
    let mut filled: usize = 0;
    for (id, &w) in l.iter().enumerate() {
        let x = bf16_word(w);
        if filled == MAX_TOP && x <= r.logprobs[MAX_TOP - 1] + lse {
            continue;
        }
        let mut at = filled.min(MAX_TOP - 1);
        while at > 0 && x > r.logprobs[at - 1] + lse {
            r.ids[at] = r.ids[at - 1];
            r.logprobs[at] = r.logprobs[at - 1];
            at -= 1;
        }
        r.ids[at] = id as u32;
        r.logprobs[at] = x - lse;
        filled = (filled + 1).min(MAX_TOP);
    }
    r.count = count.min(MAX_TOP as u8);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `logprob.zig:75` test "a row reads the normalizer, the pick and the best
    /// ids from the backend's words".
    #[test]
    fn a_row_reads_the_normalizer_the_pick_and_the_best_ids_from_the_backend_words() {
        let mut w = [0u32; ROW_WORDS];
        w[0] = 2.5f32.to_bits();
        w[1] = 2.0f32.to_bits();
        w[2] = 7;
        w[3] = 9;
        w[2 + MAX_TOP] = 2.0f32.to_bits();
        w[3 + MAX_TOP] = 1.0f32.to_bits();
        let r = LogprobRow::from_words(&w, 7, 2);
        assert_eq!(r.logprob, -0.5);
        assert_eq!(&r.ids[0..2], &[7, 9]);
        assert_eq!(r.logprobs[1], -1.5);
        assert_eq!(r.for_token(9).logprob, -1.5);
        assert!(r.for_token(3).logprob.is_nan());
    }

    /// Mirrors `logprob.zig:90` test "a bf16 row: the normalizer, the best ids in order,
    /// ties to the lower id".
    #[test]
    fn a_bf16_row_orders_best_ids_with_ties_to_the_lower_id() {
        let mut l = [0u16; 40];
        for (i, w) in l.iter_mut().enumerate() {
            *w = (((i % 7) as u32 as f32).to_bits() >> 16) as u16;
        }
        let r = bf16_row(&l, 6, 20);
        assert_eq!(r.ids[0], 6);
        assert_eq!(r.ids[1], 13);
        assert!(r.logprobs[0] == r.logprob && r.logprobs[19] <= r.logprobs[18]);
    }

    // Private oracle copied verbatim from main 920fe22c97995d3dae9bed3e320f08aaa64c25ae's
    // step5/backend.zig, mirrored in Rust so the bit oracle crosses the row builder.
    mod oracle {
        pub const MAX_TOP: usize = 20;

        #[derive(Clone, Copy, Default)]
        pub struct Row {
            pub token: u32,
            pub logprob: f32,
            pub count: u8,
            pub ids: [u32; MAX_TOP],
            pub logprobs: [f32; MAX_TOP],
            pub rank: u32,
        }

        fn logit(word: u16) -> f32 {
            f32::from_bits((word as u32) << 16)
        }

        pub fn row(l: &[u16], pick: u32, count: u8) -> Row {
            let top = MAX_TOP;
            let mut most: f64 = f64::NEG_INFINITY;
            for &w in l {
                most = most.max(f64::from(logit(w)));
            }
            let mut sum: f64 = 0.0;
            for &w in l {
                sum += (f64::from(logit(w)) - most).exp();
            }
            let lse: f32 = (most + sum.ln()) as f32;
            let mut r = Row {
                token: pick,
                logprob: logit(l[pick as usize]) - lse,
                count: top as u8,
                ..Row::default()
            };
            let mut filled: usize = 0;
            for (id, &w) in l.iter().enumerate() {
                let x = logit(w);
                if filled == top && x <= r.logprobs[top - 1] + lse {
                    continue;
                }
                let mut at = filled.min(top - 1);
                while at > 0 && x > r.logprobs[at - 1] + lse {
                    r.ids[at] = r.ids[at - 1];
                    r.logprobs[at] = r.logprobs[at - 1];
                    at -= 1;
                }
                r.ids[at] = id as u32;
                r.logprobs[at] = x - lse;
                filled = (filled + 1).min(top);
            }
            r.count = count.min(top as u8);
            r
        }
    }

    fn expect_oracle_bits(l: &[u16], count: u8) {
        let pick = (l.len() / 3) as u32;
        let want = oracle::row(l, pick, count);
        let got = bf16_row(l, pick, count);
        assert_eq!(want.token, got.token);
        assert_eq!(want.logprob.to_bits(), got.logprob.to_bits());
        assert_eq!(want.count, got.count);
        assert_eq!(want.rank, got.rank);
        for i in 0..l.len().min(MAX_TOP) {
            assert_eq!(want.ids[i], got.ids[i]);
            assert_eq!(want.logprobs[i].to_bits(), got.logprobs[i].to_bits());
        }
    }

    fn next_pattern(state: &mut u32) -> u32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *state = x;
        x
    }

    fn fill_random_bits(l: &mut [u16], seed: u32) {
        let mut state = seed;
        for w in l.iter_mut() {
            let sign = (next_pattern(&mut state) & 0x8000) as u16;
            let exponent = (next_pattern(&mut state) % 255) as u16;
            let mantissa = (next_pattern(&mut state) & 0x7f) as u16;
            *w = sign | (exponent << 7) | mantissa;
        }
    }

    fn expect_random_bits(width: usize, count: u8, seed: u32) {
        let mut l = vec![0u16; width];
        fill_random_bits(&mut l, seed);
        expect_oracle_bits(&l, count);
    }

    /// Mirrors `logprob.zig:125` test "bit oracle: every alternatives count on one odd row".
    #[test]
    fn bit_oracle_every_alternatives_count_on_one_odd_row() {
        let mut l = [0u16; 33];
        fill_random_bits(&mut l, 0x92d6_8ca2);
        for count in 0..=MAX_TOP as u8 {
            expect_oracle_bits(&l, count);
        }
    }

    /// Mirrors `logprob.zig:133` test "bit oracle: random small, boundary and odd widths".
    #[test]
    fn bit_oracle_random_small_boundary_and_odd_widths() {
        for (i, width) in [1usize, 2, 3, 7, 19, 20, 21, 31, 33, 127].into_iter().enumerate() {
            expect_random_bits(
                width,
                (i % (MAX_TOP + 1)) as u8,
                0x6c8e_9cf5 ^ (i as u32 + 1),
            );
        }
    }

    /// Mirrors `logprob.zig:140` test "bit oracle: ties and signed zeros keep identical
    /// ids and float bits".
    #[test]
    fn bit_oracle_ties_and_signed_zeros_keep_identical_ids_and_bits() {
        let patterns = [0x3f80u16, 0x3f80, 0x0000, 0x8000, 0xbf80, 0xbf80, 0x3f00, 0x3f00];
        let mut l = [0u16; 64];
        for (i, w) in l.iter_mut().enumerate() {
            *w = patterns[i % patterns.len()];
        }
        for count in [0u8, 1, 3, 20] {
            expect_oracle_bits(&l, count);
        }
    }

    /// Mirrors `logprob.zig:148` test "bit oracle: subnormals, infinities and NaN payloads".
    #[test]
    fn bit_oracle_subnormals_infinities_and_nan_payloads() {
        let subnormal = [
            0x0000u16, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x0002, 0x8002,
            0x007e, 0x807e,
        ];
        let infinities = [0x7f80u16, 0xff80, 0x3f80, 0x7f80, 0xff80, 0xbf80, 0x0000, 0x8000];
        let nans = [
            0x7fc1u16, 0x7fff, 0xffc1, 0x7f81, 0xff81, 0x7fc0, 0xfffe, 0x3f80, 0x7fc1, 0xffc1,
            0x0000, 0x8000,
        ];
        for count in [0u8, 1, 5, 20] {
            expect_oracle_bits(&subnormal, count);
            expect_oracle_bits(&infinities, count);
            expect_oracle_bits(&nans, count);
        }
    }

    /// Mirrors `logprob.zig:159` test "bit oracle: every direct caller vocabulary width".
    #[test]
    fn bit_oracle_every_direct_caller_vocabulary_width() {
        for (i, width) in [100352usize, 120832, 128896, 131072, 150144, 166912, 200064]
            .into_iter()
            .enumerate()
        {
            expect_random_bits(
                width,
                ((i * 3) % (MAX_TOP + 1)) as u8,
                0x9e37_79b9 ^ (i as u32 + 17),
            );
        }
    }
}

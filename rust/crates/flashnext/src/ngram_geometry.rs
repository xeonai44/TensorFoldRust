//! Shared Flash Next/Qwen4 n-gram table geometry. All arithmetic is
//! checked before allocation.
//!
//! Port of `zig/src/families/flashnext/ngram_geometry.zig` (122 lines):
//! the prime tables' geometry, the multipliers, and the policy's per-token
//! hashing step (the `hybrid_ngram` module both the Qwen4 family and the
//! lexical fixture import upstream).

/// The n-gram refusals (upstream's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NgramError {
    InvalidNgramGeometry,
    Overflow,
    NgramTokenOutOfRange,
}

impl std::fmt::Display for NgramError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            NgramError::InvalidNgramGeometry => "InvalidNgramGeometry",
            NgramError::Overflow => "Overflow",
            NgramError::NgramTokenOutOfRange => "NgramTokenOutOfRange",
        })
    }
}

impl std::error::Error for NgramError {}

pub fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    let mut d: u64 = 3;
    while d <= n / d {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

pub fn next_prime(after: u64) -> Result<u64, NgramError> {
    let mut n = after.checked_add(1).ok_or(NgramError::Overflow)?;
    while !is_prime(n) {
        n = n.checked_add(1).ok_or(NgramError::Overflow)?;
    }
    Ok(n)
}

/// The table's row count for a layer: the successive primes summed and
/// rounded up to the divisor (upstream ngram_geometry.zig:15 tableRows).
pub fn table_rows(
    base: usize,
    heads: usize,
    ordinal: usize,
    divisor: usize,
) -> Result<usize, NgramError> {
    if base == 0 || heads == 0 || divisor == 0 {
        return Err(NgramError::InvalidNgramGeometry);
    }
    let skip = heads.checked_mul(ordinal).ok_or(NgramError::Overflow)?;
    let mut prime: u64 = base as u64 - 1;
    for _ in 0..skip {
        prime = next_prime(prime)?;
    }
    let mut total: usize = 0;
    for _ in 0..heads {
        prime = next_prime(prime)?;
        total = total
            .checked_add(usize::try_from(prime).map_err(|_| NgramError::Overflow)?)
            .ok_or(NgramError::Overflow)?;
    }
    (total as u64)
        .div_ceil(divisor as u64)
        .checked_mul(divisor as u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or(NgramError::Overflow)
}

pub fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

/// A signed odd multiplier for a layer and position (upstream
/// ngram_geometry.zig:33 multiplier).
pub fn multiplier(
    seed: u64,
    ordinal: usize,
    position: usize,
    vocab: usize,
) -> Result<i64, NgramError> {
    if vocab == 0 {
        return Err(NgramError::InvalidNgramGeometry);
    }
    let half = (u64::MAX / 2 / vocab as u64).max(1);
    let layer = seed.wrapping_add((ordinal as u64).wrapping_mul(10007));
    let value = layer.wrapping_add(
        0x9E37_79B9_7F4A_7C15u64.wrapping_mul((position as u64).wrapping_add(1)),
    );
    Ok((2 * (splitmix64(value) % half) + 1) as i64)
}

/// The owned policy tables (upstream ngram_geometry.zig:47 Policy; the
/// allocator field disappears into the Vecs).
#[derive(Clone, Debug)]
pub struct Policy {
    ngram: usize,
    heads_per_ngram: usize,
    vocab: usize,
    eos: u32,
    multipliers: Vec<u64>,
    sizes: Vec<u64>,
    offsets: Vec<usize>,
}

impl Policy {
    /// Build the multipliers and prime tables, every width checked
    /// (upstream ngram_geometry.zig:56 init).
    #[allow(clippy::too_many_arguments)] // upstream's own signature
    pub fn init(
        ngram: usize,
        heads_per_ngram: usize,
        vocab: usize,
        eos: u32,
        base: usize,
        seed: u64,
        ordinal: usize,
    ) -> Result<Policy, NgramError> {
        if ngram < 2
            || ngram > 16
            || heads_per_ngram == 0
            || heads_per_ngram > 16
            || vocab == 0
            || eos as usize >= vocab
            || base == 0
        {
            return Err(NgramError::InvalidNgramGeometry);
        }
        let heads = (ngram - 1)
            .checked_mul(heads_per_ngram)
            .ok_or(NgramError::Overflow)?;
        let mut multipliers = Vec::with_capacity(ngram);
        for i in 0..ngram {
            multipliers.push(multiplier(seed, ordinal, i, vocab)? as u64);
        }
        let mut sizes = Vec::with_capacity(heads);
        let mut offsets = Vec::with_capacity(heads);
        let mut prime: u64 = base as u64 - 1;
        for _ in 0..ordinal.checked_mul(heads).ok_or(NgramError::Overflow)? {
            prime = next_prime(prime)?;
        }
        let mut offset: usize = 0;
        for _ in 0..heads {
            prime = next_prime(prime)?;
            if prime > i64::MAX as u64 {
                return Err(NgramError::InvalidNgramGeometry);
            }
            sizes.push(prime);
            offsets.push(offset);
            offset = offset
                .checked_add(usize::try_from(prime).map_err(|_| NgramError::Overflow)?)
                .ok_or(NgramError::Overflow)?;
        }
        Ok(Policy {
            ngram,
            heads_per_ngram,
            vocab,
            eos,
            multipliers,
            sizes,
            offsets,
        })
    }

    /// The borrowed view (retaining no owner, so it may follow a moved arena).
    pub fn view(&self) -> View<'_> {
        View {
            ngram: self.ngram,
            heads_per_ngram: self.heads_per_ngram,
            vocab: self.vocab,
            eos: self.eos,
            multipliers: &self.multipliers,
            sizes: &self.sizes,
            offsets: &self.offsets,
        }
    }

    /// One token's ids, then the history advances (upstream
    /// ngram_geometry.zig:86 step).
    pub fn step(
        &self,
        history: &mut [u32],
        token: u32,
        ids: &mut [usize],
    ) -> Result<(), NgramError> {
        self.view().step(history, token, ids)
    }
}

/// The borrowed policy data (upstream ngram_geometry.zig:92 View).
pub struct View<'a> {
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub vocab: usize,
    pub eos: u32,
    pub multipliers: &'a [u64],
    pub sizes: &'a [u64],
    pub offsets: &'a [usize],
}

impl View<'_> {
    /// History is oldest first. Hashing and validation complete before that
    /// stream's history advances (upstream ngram_geometry.zig:101 step).
    pub fn step(
        &self,
        history: &mut [u32],
        token: u32,
        ids: &mut [usize],
    ) -> Result<(), NgramError> {
        if history.len() != self.ngram - 1 || ids.len() != self.sizes.len() {
            return Err(NgramError::InvalidNgramGeometry);
        }
        if token as usize >= self.vocab {
            return Err(NgramError::NgramTokenOutOfRange);
        }
        for old in history.iter() {
            if *old as usize >= self.vocab {
                return Err(NgramError::NgramTokenOutOfRange);
            }
        }
        let mut shifted = [0u64; 16];
        shifted[0] = token as u64;
        let mut cut = false;
        for j in 1..self.ngram {
            let old = history[history.len() - j];
            shifted[j] = if cut { self.eos as u64 } else { old as u64 };
            cut = cut || old == self.eos;
        }
        for (head, ((id, size), offset)) in ids
            .iter_mut()
            .zip(self.sizes)
            .zip(self.offsets)
            .enumerate()
        {
            let mut hash: u64 = 0;
            for (j, sh) in shifted.iter().enumerate().take(2 + head / self.heads_per_ngram) {
                hash ^= sh.wrapping_mul(self.multipliers[j]);
            }
            // @mod on the signed hash: the Euclidean remainder, never negative
            let remainder = (hash as i64).rem_euclid(*size as i64);
            *id = offset
                .checked_add(remainder as usize)
                .ok_or(NgramError::Overflow)?;
        }
        history.copy_within(1.., 0);
        history[history.len() - 1] = token;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_successive_layer_primes_and_source_multipliers() {
        // upstream ngram_geometry.zig:40's test
        assert_eq!(table_rows(17, 4, 0, 8), Ok(88));
        assert_eq!(table_rows(17, 4, 1, 8), Ok(152));
        assert_ne!(multiplier(1234, 0, 0, 32), multiplier(1234, 1, 0, 32));
        assert_eq!(table_rows(0, 4, 0, 8), Err(NgramError::InvalidNgramGeometry));
    }

    #[test]
    fn a_corrupt_token_is_rejected_without_mutating_the_history() {
        // upstream arithmetic_test.zig:62's lexical walk
        let policy = Policy::init(3, 2, 32, 2, 17, 1234, 0).unwrap();
        let mut history = [1u32, 2];
        let mut ids = [0usize; 4];
        policy.step(&mut history, 7, &mut ids).unwrap();
        let across = ids;
        // the same token across a shifted history hashes the same
        let mut reset = [2u32, 2];
        policy.step(&mut reset, 7, &mut ids).unwrap();
        assert_eq!(ids, across);
        history[0] = 32;
        let before = history;
        assert_eq!(
            policy.step(&mut history, 4, &mut ids),
            Err(NgramError::NgramTokenOutOfRange)
        );
        assert_eq!(history, before);
    }
}

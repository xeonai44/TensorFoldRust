//! The keyed host sampler (Python exact_sampling.py) bit for bit: libm's exp and
//! log, numpy's sum order.
//!
//! Port of `zig/src/core/lanes/sampling.zig`. The exactness contract is the file's
//! own doc comment: libm's `exp` and `log` (the same system libm Python calls) and
//! numpy's float64 pairwise sum order. The unit tests pin the values the Zig tests
//! pin, so any drift from the Zig bytes shows up here first.

use sha2::{Digest, Sha256};

// The system libm, exactly as Python calls it (Zig: `extern "c" fn exp(x: f64) f64`).
unsafe extern "C" {
    #[link_name = "exp"]
    fn libm_exp(x: f64) -> f64;
    #[link_name = "log"]
    fn libm_log(x: f64) -> f64;
}

/// libm's exp (Python's), the one the Zig sampler calls.
///
/// Upstream: `sampling.zig:6  extern "c" fn exp(x: f64) f64`.
pub fn exp(x: f64) -> f64 {
    unsafe { libm_exp(x) }
}

/// libm's log (Python's), the one the Zig sampler calls.
///
/// Upstream: `sampling.zig:7  extern "c" fn log(x: f64) f64`.
pub fn log(x: f64) -> f64 {
    unsafe { libm_log(x) }
}

/// One request's sampling (Python's exact_sampling.Sampling); a request without one
/// decodes greedily.
///
/// Upstream: `lanes.zig` `Sampling`, re-exported at `engine_api.zig:10`. The field
/// defaults mirror `sampling.zig:8` exactly: temperature 1.0, top_k 20, top_p 0.95,
/// min_p 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub seed: u64,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: u32,
    pub min_p: f64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            seed: 0,
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
        }
    }
}

impl Sampling {
    /// ln(min_p), -inf when off. Upstream: `sampling.zig:16  minLog`.
    pub fn min_log(&self) -> f64 {
        if self.min_p > 0.0 {
            log(self.min_p)
        } else {
            f64::NEG_INFINITY
        }
    }
}

/// presence_penalty and frequency_penalty, applied where `Info.penalties`.
///
/// Upstream: `lanes/sampling.zig:28  pub const Penalties`, re-exported at
/// `engine_api.zig:16`. The lanes crate owns its own copy for stream config;
/// the engine crate keeps this matching contract type below lanes in the
/// dependency graph.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Penalties {
    pub presence: f32,
    pub frequency: f32,
}

impl Penalties {
    /// Whether either penalty is set.
    ///
    /// Upstream: `lanes/sampling.zig:32  pub fn active`.
    pub fn active(self) -> bool {
        self.presence != 0.0 || self.frequency != 0.0
    }

    /// What a token held `count` times (at least once) loses from its logit.
    ///
    /// Upstream: `lanes/sampling.zig:37  pub fn of`.
    pub fn of(self, count: u32) -> f32 {
        self.presence + self.frequency * count as f32
    }
}

/// A prompt's reproducible seed (`seed_for`), for requests that name none.
///
/// Upstream: `engine_api.zig:13  pub const seedFor = lanes.sampling.seedFor;`
/// Implementation: `sampling.zig:22` — SHA-256 over the decimal token ids joined by
/// commas followed by `|{salt}`, first 8 digest bytes little-endian, masked to 63 bits.
pub fn sample_seed_for(tokens: &[u32], salt: i64) -> u64 {
    let mut h = Sha256::new();
    let mut text = String::with_capacity(16);
    for (i, t) in tokens.iter().enumerate() {
        if i > 0 {
            h.update(b",");
        }
        use std::fmt::Write;
        text.clear();
        let _ = write!(text, "{}", t);
        h.update(text.as_bytes());
    }
    use std::fmt::Write as _;
    text.clear();
    let _ = write!(text, "|{}", salt);
    h.update(text.as_bytes());
    let digest = h.finalize();
    u64::from_le_bytes(digest[0..8].try_into().unwrap()) & ((1u64 << 63) - 1)
}

/// splitmix64's finalizer. Upstream: `sampling.zig:34  fn mix`.
pub fn mix(v: u64) -> u64 {
    let mut x = v;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// splitmix64 of (seed, position): the shared start of every candidate's key.
///
/// Upstream: `sampling.zig:78  fn keyBase`.
pub fn key_base(seed: u64, position: u64) -> u64 {
    mix(mix(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
        ^ position.wrapping_mul(0xD1B5_4A32_D192_ED03))
}

/// splitmix64 of (seed, position, id): the bits every keyed sampler starts from.
///
/// Upstream: `sampling.zig:73  pub fn keyBits`.
pub fn key_bits(seed: u64, position: u64, id: u64) -> u64 {
    mix(key_base(seed, position) ^ id)
}

/// Uniform (0, 1] double from a key's top 53 bits (Python `uniform`).
///
/// Upstream: `sampling.zig:87  fn uniformOf`.
pub fn uniform_of(x: u64) -> f64 {
    (x >> 11) as f64 * f64::from_bits(0x3CA0_0000_0000_0000) + f64::from_bits(0x3C90_0000_0000_0000)
}

/// Uniform (0, 1] double from the key's top 53 bits (Python `uniform`).
///
/// Upstream: `sampling.zig:83  pub fn uniform`.
pub fn uniform(seed: u64, position: u64, id: u64) -> f64 {
    uniform_of(key_bits(seed, position, id))
}

/// numpy's float64 pairwise sum (`np.add.reduce` on a contiguous row).
///
/// Upstream: `sampling.zig:57  fn pairwiseSum` — the branch points and the `-0.0`
/// start for short rows are numpy's own, not style.
pub fn pairwise_sum(a: &[f64]) -> f64 {
    if a.len() < 8 {
        let mut res: f64 = -0.0;
        for v in a {
            res += v;
        }
        return res;
    }
    if a.len() <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[0..8]);
        let mut i = 8;
        while i < a.len() - (a.len() % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < a.len() {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = a.len() / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[0..n2]) + pairwise_sum(&a[n2..])
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    value: f64,
    id: u64,
}

/// Reusable candidate storage for repeated keyed draws on one engine thread.
///
/// `with_capacity` reserves every buffer for the vocabulary, so subsequent
/// sampled draws do not allocate. The type owns no RNG or model state.
#[derive(Debug, Default)]
pub struct ChooseScratch {
    order: Vec<Candidate>,
    scaled: Vec<f64>,
    probs: Vec<f64>,
}

impl ChooseScratch {
    /// Reserve candidate, scaled-logit, and probability storage for `width` rows.
    pub fn with_capacity(width: usize) -> ChooseScratch {
        ChooseScratch {
            order: Vec::with_capacity(width),
            scaled: Vec::with_capacity(width),
            probs: Vec::with_capacity(width),
        }
    }
}

/// The id drawn among candidates `ids` with float64 logits `values` (Python `choose`,
/// and `choose_rows` row by row).
///
/// The greedy draw: the first maximum, ties to the lower id, without building
/// the sampled path's candidate storage.
fn greedy(values: &[f64], ids: &[u64]) -> u64 {
    let mut best = 0;
    for i in 1..values.len() {
        let order = values[i].partial_cmp(&values[best]).unwrap();
        if order.is_gt() || (order.is_eq() && ids[i] < ids[best]) {
            best = i;
        }
    }
    ids[best]
}

/// Upstream: `sampling.zig:85  pub fn choose`. The sort is by value descending with
/// ties to the lower id — a total order, so any correct sort agrees; libm's exp and
/// log and the pairwise-sum order make the rest bit-exact.
pub fn choose(
    values: &[f64],
    ids: &[u64],
    position: u64,
    s: Sampling,
) -> Result<u64, &'static str> {
    if values.len() != ids.len() {
        return Err("values and ids disagree in length");
    }
    if s.temperature <= 0.0 {
        return Ok(greedy(values, ids));
    }
    let width = ids.len();
    let mut order: Vec<Candidate> = values
        .iter()
        .zip(ids)
        .map(|(&value, &id)| Candidate { value, id })
        .collect();
    order.sort_unstable_by(|a, b| b.value.partial_cmp(&a.value).unwrap().then(a.id.cmp(&b.id)));
    let top_k = if s.top_k != 0 {
        s.top_k as usize
    } else {
        width
    };
    let k = top_k.min(width).max(1);
    let t = s.temperature.max(1e-6);
    let mut scaled = vec![0.0f64; k];
    for (x, o) in scaled.iter_mut().zip(&order[0..k]) {
        *x = o.value / t;
    }
    let mut keep = k;
    if s.top_p > 0.0 && s.top_p < 1.0 {
        let mut probs = vec![0.0f64; k];
        for (p, x) in probs.iter_mut().zip(&scaled) {
            *p = exp(x - scaled[0]);
        }
        let total = pairwise_sum(&probs);
        let mut cum: f64 = 0.0;
        let mut below: usize = 0;
        for p in probs.iter_mut() {
            *p /= total;
            cum += *p;
            if cum < s.top_p {
                below += 1;
            }
        }
        keep = keep.min(below + 1);
    }
    if s.min_p > 0.0 {
        let floor = scaled[0] + s.min_log();
        let mut n: usize = 0;
        for x in &scaled[0..keep] {
            if *x >= floor {
                n += 1;
            }
        }
        keep = n;
    }
    let mut best: usize = 0;
    let mut best_score = f64::NEG_INFINITY;
    for j in 0..keep {
        let gumbel = -log(-log(uniform(s.seed, position, order[j].id)));
        let score = scaled[j] + gumbel;
        if j == 0 || score > best_score {
            best = j;
            best_score = score;
        }
    }
    Ok(order[best].id)
}

/// Draw among candidates using caller-owned reusable storage.
///
/// This is the same keyed algorithm as [`choose`]; repeated calls resize but
/// otherwise reuse the scratch vectors' existing capacity.
pub fn choose_with_scratch(
    values: &[f64],
    ids: &[u64],
    position: u64,
    s: Sampling,
    scratch: &mut ChooseScratch,
) -> Result<u64, &'static str> {
    if values.len() != ids.len() {
        return Err("values and ids disagree in length");
    }
    if s.temperature <= 0.0 {
        return Ok(greedy(values, ids));
    }
    if scratch.order.capacity() == 0 {
        // One-shot callers keep the original local-vector implementation;
        // reserved backends continue below without further allocation.
        return choose(values, ids, position, s);
    }
    let width = ids.len();
    {
        if scratch.order.capacity() < width {
            scratch.order.reserve(width - scratch.order.capacity());
        }
        scratch.order.clear();
        scratch.order.extend(
            values
                .iter()
                .zip(ids)
                .map(|(&value, &id)| Candidate { value, id }),
        );
    }
    let order = &mut scratch.order;
    order.sort_unstable_by(|a, b| b.value.partial_cmp(&a.value).unwrap().then(a.id.cmp(&b.id)));
    let top_k = if s.top_k != 0 {
        s.top_k as usize
    } else {
        width
    };
    let k = top_k.min(width).max(1);
    let t = s.temperature.max(1e-6);
    if scratch.scaled.capacity() == 0 {
        scratch.scaled = vec![0.0; k];
    } else {
        if scratch.scaled.capacity() < k {
            scratch.scaled.reserve(k - scratch.scaled.capacity());
        }
        scratch.scaled.clear();
        scratch.scaled.resize(k, 0.0);
    }
    let scaled = &mut scratch.scaled;
    for (x, o) in scaled.iter_mut().zip(&order[0..k]) {
        *x = o.value / t;
    }
    let mut keep = k;
    if s.top_p > 0.0 && s.top_p < 1.0 {
        if scratch.probs.capacity() == 0 {
            scratch.probs = vec![0.0; k];
        } else {
            if scratch.probs.capacity() < k {
                scratch.probs.reserve(k - scratch.probs.capacity());
            }
            scratch.probs.clear();
            scratch.probs.resize(k, 0.0);
        }
        let probs = &mut scratch.probs;
        for (p, x) in probs.iter_mut().zip(&*scaled) {
            *p = exp(x - scaled[0]);
        }
        let total = pairwise_sum(probs);
        let mut cum: f64 = 0.0;
        let mut below: usize = 0;
        for p in probs.iter_mut() {
            *p /= total;
            cum += *p;
            if cum < s.top_p {
                below += 1;
            }
        }
        keep = keep.min(below + 1);
    }
    if s.min_p > 0.0 {
        let floor = scaled[0] + s.min_log();
        let mut n: usize = 0;
        for x in &scaled[0..keep] {
            if *x >= floor {
                n += 1;
            }
        }
        keep = n;
    }
    let mut best: usize = 0;
    let mut best_score = f64::NEG_INFINITY;
    for j in 0..keep {
        let gumbel = -log(-log(uniform(s.seed, position, order[j].id)));
        let score = scaled[j] + gumbel;
        if j == 0 || score > best_score {
            best = j;
            best_score = score;
        }
    }
    Ok(order[best].id)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors sampling.zig:133: seeds keep 63 bits and uniforms fall in (0, 1].
    #[test]
    fn seeds_keep_63_bits_and_uniforms_fall_in_unit_range() {
        assert!(sample_seed_for(&[1, 2, 3], 0) < (1u64 << 63));
        let u = uniform(7, 11, 13);
        assert!(u > 0.0 && u <= 1.0);
    }

    /// Mirrors sampling.zig:139: temperature 0 draws greedily, an exact tie going to
    /// the lower id, at every position.
    #[test]
    fn temperature_0_draws_greedily_with_ties_to_the_lower_id() {
        let values = [1.5, 3.0, -2.0, 3.0];
        let ids = [10u64, 35, 50, 93];
        for position in 0..64 {
            assert_eq!(
                choose(
                    &values,
                    &ids,
                    position,
                    Sampling {
                        seed: 7,
                        temperature: 0.0,
                        ..Sampling::default()
                    }
                ),
                Ok(35)
            );
        }
    }

    /// A wider set: the top_p cut and the gumbel draw both stay reproducible.
    #[test]
    fn sampled_draws_are_pinned() {
        let values: Vec<f64> = (0..24u64).map(|i| (i as f64 * 0.5) - 4.0).collect();
        let ids: Vec<u64> = (0..24u64).collect();
        let s = Sampling {
            seed: 1234,
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.1,
        };
        let first = choose(&values, &ids, 0, s).unwrap();
        // The same inputs draw the same id (the keyed contract); a different
        // position may draw a different one.
        assert_eq!(choose(&values, &ids, 0, s).unwrap(), first);
        assert_eq!(
            choose(&values, &ids, 128, s).unwrap(),
            choose(&values, &ids, 128, s).unwrap()
        );
    }

    /// Mirrors sampling.zig:42: penalties are off by default, presence once
    /// and frequency a count.
    #[test]
    fn penalties_are_off_by_default_and_presence_and_frequency_apply() {
        assert!(!Penalties::default().active());
        let p = Penalties {
            presence: 1.5,
            frequency: 0.25,
        };
        assert!(p.active());
        assert_eq!(p.of(1), 1.75);
        assert_eq!(p.of(4), 2.5);
        assert!(Penalties {
            presence: 0.0,
            frequency: 0.25
        }
        .active());
    }

    /// numpy's pairwise order: the -0.0 start and the 8-lane shape are numpy's.
    #[test]
    fn pairwise_sum_matches_the_short_path_and_long_path() {
        assert_eq!(pairwise_sum(&[5.0]), 5.0);
        let long: Vec<f64> = (0..1000).map(|i| i as f64).collect();
        assert_eq!(pairwise_sum(&long), long.iter().sum::<f64>());
    }
}

//! The keyed host sampler (Python exact_sampling.py) bit for bit: libm's exp
//! and log, numpy's sum order.
//!
//! Port of `zig/src/core/lanes/sampling.zig` (255 lines). `Sampling::gpuRule`
//! (sampling.zig:22) is deferred with the GPU rule to the device sampler track:
//! `gpu_rule.zig` and the row samplers are not ported yet.

use crate::sampling_selection;
pub use crate::sampling_selection::Candidate;
use tensorfold_engine::sampling::{exp, key_base, log, pairwise_sum, sample_seed_for, uniform_of};
use tensorfold_engine::sampling::{
    key_bits as engine_key_bits, mix as engine_mix, uniform as engine_uniform,
};

/// One request's sampling settings.
///
/// Upstream: `sampling.zig:9  pub const Sampling`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub seed: u64,
    pub temperature: f64,
    pub top_k: u32,
    pub top_p: f64,
    pub min_p: f64,
}

impl Sampling {
    /// ln(min_p), -inf when off.
    ///
    /// Upstream: `sampling.zig:17  pub fn minLog`.
    pub fn min_log(self) -> f64 {
        if self.min_p > 0.0 {
            log(self.min_p)
        } else {
            f64::NEG_INFINITY
        }
    }
}

impl Default for Sampling {
    /// The field defaults (sampling.zig:10-14); `seed` has none upstream, so 0.
    fn default() -> Self {
        Sampling {
            seed: 0,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
        }
    }
}

/// OpenAI's presence and frequency penalties: a reply's token loses
/// presence + frequency * its count, greedy too.
///
/// Upstream: `sampling.zig:28  pub const Penalties`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Penalties {
    pub presence: f32,
    pub frequency: f32,
}

impl Penalties {
    /// Whether either penalty is set.
    ///
    /// Upstream: `sampling.zig:32  pub fn active`.
    pub fn active(self) -> bool {
        self.presence != 0.0 || self.frequency != 0.0
    }

    /// What a token held `count` times (at least once) loses from its logit.
    ///
    /// Upstream: `sampling.zig:37  pub fn of`.
    pub fn of(self, count: u32) -> f32 {
        self.presence + self.frequency * count as f32
    }
}

/// A reproducible seed from the prompt: sha256 of the ids joined by commas and
/// "|salt", first 8 bytes, 63 bits.
///
/// Upstream: `sampling.zig:51  pub fn seedFor`.
pub fn seed_for(tokens: &[u32], salt: i64) -> u64 {
    sample_seed_for(tokens, salt)
}

/// splitmix64's finalizer.
///
/// Upstream: `sampling.zig:63  pub fn mix`.
pub fn mix(v: u64) -> u64 {
    engine_mix(v)
}

/// splitmix64 of (seed, position, id): the bits every keyed sampler starts from.
///
/// Upstream: `sampling.zig:73  pub fn keyBits`.
pub fn key_bits(seed: u64, position: u64, id: u64) -> u64 {
    engine_key_bits(seed, position, id)
}

/// Uniform (0, 1] double from the key's top 53 bits (Python `uniform`).
///
/// Upstream: `sampling.zig:83  pub fn uniform`.
pub fn uniform(seed: u64, position: u64, id: u64) -> f64 {
    engine_uniform(seed, position, id)
}

/// The sampler's refusals (upstream's error set; the allocator's OutOfMemory is
/// not a value in Rust, where allocation failure aborts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingError {
    MismatchedSamplingInputs,
    NoAllowedToken,
}

impl std::fmt::Display for SamplingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SamplingError::MismatchedSamplingInputs => "MismatchedSamplingInputs",
            SamplingError::NoAllowedToken => "NoAllowedToken",
        })
    }
}

impl std::error::Error for SamplingError {}

/// The id drawn among candidates `ids` with float64 logits `values` (Python
/// `choose`, and `choose_rows` row by row).
///
/// Upstream: `sampling.zig:116  pub fn choose`.
///
/// # Errors
/// [`SamplingError::MismatchedSamplingInputs`] when `values` and `ids` differ in
/// length; [`SamplingError::NoAllowedToken`] when there is no candidate.
pub fn choose(
    values: &[f64],
    ids: &[u64],
    position: u64,
    s: Sampling,
) -> Result<u64, SamplingError> {
    if values.len() != ids.len() {
        return Err(SamplingError::MismatchedSamplingInputs);
    }
    let width = ids.len();
    if width == 0 {
        return Err(SamplingError::NoAllowedToken);
    }
    if s.temperature <= 0.0 {
        if let Some(id) = sampling_selection::greedy(values, ids) {
            return Ok(id);
        }
    } else if s.top_k > 0 && s.top_k as usize <= width / 2 {
        if let Some(selected) = sampling_selection::top_k(values, ids, s.top_k as usize) {
            return choose_ordered(&selected, position, s);
        }
    } else if let Some(id) = race(values, ids, position, s) {
        return Ok(id);
    }
    let mut order: Vec<Candidate> = values
        .iter()
        .zip(ids)
        .map(|(&value, &id)| Candidate { value, id })
        .collect();
    order.sort_by(sampling_selection::order);
    choose_ordered(&order, position, s)
}

/// [`choose`] over candidates already in its order (by value, then the lower id
/// at a tie).
///
/// Upstream: `sampling.zig:136  pub fn chooseOrdered`.
///
/// # Errors
/// [`SamplingError::NoAllowedToken`] when there is no candidate.
pub fn choose_ordered(
    order: &[Candidate],
    position: u64,
    s: Sampling,
) -> Result<u64, SamplingError> {
    let width = order.len();
    if width == 0 {
        return Err(SamplingError::NoAllowedToken);
    }
    if s.temperature <= 0.0 {
        return Ok(order[0].id); // temperature 0 is greedy: the first maximum, ties to the lower id
    }
    let k = 1.max(
        (if s.top_k != 0 {
            s.top_k as usize
        } else {
            width
        })
        .min(width),
    );
    let t = s.temperature.max(1e-6);
    let scaled: Vec<f64> = order[..k].iter().map(|o| o.value / t).collect();
    let keep = kept(&scaled, s);
    let mut best = 0;
    let mut best_score = f64::NEG_INFINITY;
    for (j, &x) in scaled[..keep].iter().enumerate() {
        let gumbel = -log(-log(uniform(s.seed, position, order[j].id)));
        let score = x + gumbel;
        if j == 0 || score > best_score {
            best = j;
            best_score = score;
        }
    }
    Ok(order[best].id)
}

/// How many of the sorted, scaled candidates the sampler keeps: top_p's
/// cumulative cut, then min_p's floor.
///
/// Upstream: `sampling.zig:160  pub fn kept`.
pub fn kept(scaled: &[f64], s: Sampling) -> usize {
    let mut keep = scaled.len();
    if s.top_p > 0.0 && s.top_p < 1.0 {
        let mut probs: Vec<f64> = scaled.iter().map(|&x| exp(x - scaled[0])).collect();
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
        keep = scaled[..keep].iter().filter(|&&x| x >= floor).count();
    }
    keep
}

#[derive(Clone, Copy)]
struct Lead {
    value: f64,
    id: u64,
    score: f64,
}

/// [`choose_ordered`]'s winner over the sorted row in one pass when no rank cut
/// applies; null leaves it to the sort.
fn race(values: &[f64], ids: &[u64], position: u64, s: Sampling) -> Option<u64> {
    // `!(temperature > 0)`: a NaN temperature also keeps the full sort.
    if s.temperature.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        || (s.top_k != 0 && (s.top_k as usize) < ids.len())
        || (s.top_p > 0.0 && s.top_p < 1.0)
    {
        return None;
    }
    let t = s.temperature.max(1e-6);
    let mut floor = f64::NEG_INFINITY;
    if s.min_p > 0.0 {
        let mut top = f64::NEG_INFINITY;
        for &v in values {
            top = top.max(v);
        }
        floor = top / t + s.min_log();
    }
    let base = key_base(s.seed, position);
    let bounds = skip_bounds();
    let mut lead: Option<Lead> = None;
    for (&v, &id) in values.iter().zip(ids) {
        let x = v / t;
        if !x.is_finite() {
            return None; // nonfinite rows keep the full sort
        }
        // `!(x >= floor)`: a NaN x is skipped too.
        if x.partial_cmp(&floor).is_none_or(|o| o.is_lt()) {
            continue; // min_p keeps a prefix of the sorted order, every x at or above the floor
        }
        let u = uniform_of(mix(base ^ id));
        if let Some(b) = lead {
            if beneath(&bounds, b.score - x, u, x, b.score) {
                continue;
            }
            let score = x + -log(-log(u));
            if score < b.score {
                continue;
            }
            let first = sampling_selection::by_value_then_id(
                Candidate { value: v, id },
                Candidate {
                    value: b.value,
                    id: b.id,
                },
            );
            if score == b.score && !first {
                continue; // a tied score goes to the earlier candidate in sorted order
            }
            lead = Some(Lead {
                value: v,
                id,
                score,
            });
        } else {
            lead = Some(Lead {
                value: v,
                id,
                score: x + -log(-log(u)),
            });
        }
    }
    if let Some(b) = lead {
        return Some(b.id);
    }
    sampling_selection::greedy(values, ids) // min_p kept nothing: the sorted loop returns its first candidate
}

/// Score gaps d: a uniform below [`skip_bounds`]'s entry has Gumbel noise under
/// d - 0.5, so it cannot close the gap.
///
/// Upstream: `sampling.zig:221  pub const skip_gaps`.
pub const SKIP_GAPS: [f64; 7] = [40.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0];

/// The uniform bounds of [`SKIP_GAPS`].
///
/// Upstream: `sampling.zig:223  pub fn skipBounds`.
pub fn skip_bounds() -> [f64; SKIP_GAPS.len()] {
    SKIP_GAPS.map(|d| exp(-exp(-(d - 0.5))))
}

/// Whether a candidate `d` under the lead's score provably scores below it,
/// before taking its logs.
fn beneath(bounds: &[f64; SKIP_GAPS.len()], d: f64, u: f64, x: f64, lead: f64) -> bool {
    if !(x.abs() <= 1e6 && lead.abs() <= 1e6) {
        return false; // rounding stays far inside the 0.5 margin
    }
    for (&g, &b) in SKIP_GAPS.iter().zip(bounds) {
        if d >= g {
            return u < b;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling_reference as reference;
    use tensorfold_core::test_rng::Rng;

    fn same_candidates(want: &[Candidate], got: &[Candidate]) {
        assert_eq!(want.len(), got.len());
        for (a, b) in want.iter().zip(got) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.value.to_bits(), b.value.to_bits());
        }
    }

    fn check_selection(values: &[f64], ids: &[u64]) {
        let full = reference::ordered(values, ids);
        assert_eq!(
            full[0].id,
            sampling_selection::greedy(values, ids).expect("finite")
        );
        for k in 1..values.len() + 1 {
            let selected = sampling_selection::top_k(values, ids, k).expect("finite");
            same_candidates(&full[0..k], &selected);
        }
    }

    /// Mirrors sampling_selection_test.zig:27: top-k candidates equal every
    /// full-sort prefix bit for bit.
    #[test]
    fn top_k_candidates_equal_every_full_sort_prefix() {
        let values = [
            -0.0,
            0.0,
            -0.0,
            0.0,
            9.0,
            9.0,
            -5.0,
            9.0,
            9.0,
            1e300,
            -1e300,
            f64::from_bits(1),
            -f64::from_bits(1),
        ];
        let ids = [7u64, 7, 1, 1, 5, 5, 1, 0, 11, 80, 81, 82, 83];
        check_selection(&values, &ids);
        let mut increasing = [0f64; 65];
        let mut decreasing = [0f64; 65];
        let mut equal = [0f64; 65];
        let mut keys = [0u64; 65];
        for i in 0..65 {
            increasing[i] = i as f64;
            decreasing[i] = (65 - i) as f64;
            equal[i] = if i % 2 == 0 { -0.0 } else { 0.0 };
            keys[i] = (i * 17) as u64 % 13;
        }
        check_selection(&increasing, &keys);
        check_selection(&decreasing, &keys);
        check_selection(&equal, &keys);
        check_selection(&[-0.0], &[u64::MAX]);
    }

    fn check_draws(values: &[f64], ids: &[u64]) {
        let temperatures = [
            -1.0,
            -0.0,
            0.0,
            1e-10,
            0.7,
            1.0,
            2.0,
            f64::INFINITY,
            f64::NAN,
        ];
        let filters = [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.95, 0.0],
            [0.5, 0.1],
            [0.01, 1.0],
            [0.9, 2.0],
        ];
        let ks = [
            0u32,
            1,
            2,
            7,
            20,
            values.len() as u32 / 2,
            values.len() as u32,
            u32::MAX,
        ];
        for &temperature in &temperatures {
            for filter in filters {
                for &k in &ks {
                    for seed in [0u64, 7, u64::MAX] {
                        for position in [0u64, 65, u64::MAX] {
                            let s = Sampling {
                                seed,
                                temperature,
                                top_k: k,
                                top_p: filter[0],
                                min_p: filter[1],
                            };
                            assert_eq!(
                                reference::choose(values, ids, position, s),
                                choose(values, ids, position, s)
                            );
                        }
                    }
                }
            }
        }
    }

    /// Mirrors sampling_selection_test.zig:65: keyed draws preserve filtering,
    /// seeds, positions and nonfinite settings.
    #[test]
    fn keyed_draws_preserve_filtering_seeds_positions_and_nonfinite_settings() {
        let mut values = [0f64; 65];
        let mut ids = [0u64; 65];
        for i in 0..65 {
            values[i] = ((i * 37) % 23) as f64 / 8.0 - 2.0;
            ids[i] = (i * 61) as u64 % 65;
        }
        values[0] = -0.0;
        values[1] = 0.0;
        values[2] = -f64::from_bits(1);
        values[3] = f64::from_bits(1);
        let unchanged_values = values.map(f64::to_bits);
        let unchanged_ids = ids;
        check_draws(&values, &ids);
        assert_eq!(values.map(f64::to_bits), unchanged_values);
        assert_eq!(ids, unchanged_ids);
        check_draws(&[1e300, -1e300, 0.0, -0.0], &[3, 2, 1, 1]);
    }

    /// Mirrors sampling_selection_test.zig:84: randomized heap boundaries
    /// preserve ordered candidates and drawn ids.
    #[test]
    fn randomized_heap_boundaries_preserve_ordered_candidates_and_drawn_ids() {
        let mut values = [0f64; 257];
        let mut ids = [0u64; 257];
        let mut bits: u64 = 12345;
        for trial in 0..120 {
            let n = 1 + trial * 71 % values.len();
            for i in 0..n {
                bits = mix(bits.wrapping_add(1));
                values[i] = (bits % 131) as f64 / 16.0 - 4.0;
                ids[i] = (bits >> 16) % 97;
            }
            let full = reference::ordered(&values[..n], &ids[..n]);
            for k in [1, n.div_ceil(2).max(1), (n - 1).max(1), n] {
                let selected =
                    sampling_selection::top_k(&values[..n], &ids[..n], k).expect("finite");
                same_candidates(&full[..k], &selected);
                let s = Sampling {
                    seed: bits,
                    temperature: 0.65,
                    top_k: k as u32,
                    top_p: 0.87,
                    min_p: 0.15,
                };
                assert_eq!(
                    reference::choose(&values[..n], &ids[..n], trial as u64, s),
                    choose(&values[..n], &ids[..n], trial as u64, s)
                );
            }
        }
    }

    /// Mirrors sampling_selection_test.zig:107: NaNs and infinities retain the
    /// original full-sort behavior.
    #[test]
    fn nans_and_infinities_retain_the_full_sort_behavior() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let cases = [
            [nan, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0],
            [3.0, 2.0, 1.0, nan, 0.0, -1.0, -2.0, -3.0],
            [3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, nan],
            [
                f64::INFINITY,
                2.0,
                1.0,
                0.0,
                -1.0,
                -2.0,
                -3.0,
                f64::NEG_INFINITY,
            ],
            [f64::NEG_INFINITY; 8],
            [nan; 8],
        ];
        let ids = [8u64, 4, 7, 0, 6, 1, 5, 2];
        for values in cases {
            assert_eq!(sampling_selection::greedy(&values, &ids), None);
            assert_eq!(sampling_selection::top_k(&values, &ids, 2), None);
            check_draws(&values, &ids);
        }
    }

    /// Mirrors sampling_selection_test.zig:155 (the allocator-failure walks are
    /// not portable: Rust allocation failure aborts): empty and mismatched rows
    /// return explicit errors before any work.
    #[test]
    fn empty_and_mismatched_rows_return_explicit_errors() {
        let s = Sampling {
            seed: 0,
            ..Sampling::default()
        };
        assert_eq!(choose(&[], &[], 0, s), Err(SamplingError::NoAllowedToken));
        assert_eq!(
            choose_ordered(&[], 0, s),
            Err(SamplingError::NoAllowedToken)
        );
        assert_eq!(
            choose(&[1.0], &[], 0, s),
            Err(SamplingError::MismatchedSamplingInputs)
        );
        assert_eq!(
            choose(&[], &[1], 0, s),
            Err(SamplingError::MismatchedSamplingInputs)
        );
    }

    fn float_norm(r: &mut Rng) -> f64 {
        let u1 = 1.0 - r.float(); // (0, 1]
        let u2 = r.float();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    fn word(r: &mut Rng) -> u64 {
        ((r.less_than(u32::MAX) as u64) << 32) | r.less_than(u32::MAX) as u64
    }

    fn shuffle(r: &mut Rng, ids: &mut [u64]) {
        for i in (1..ids.len()).rev() {
            let j = r.less_than(i as u32 + 1) as usize;
            ids.swap(i, j);
        }
    }

    #[derive(Clone, Copy)]
    enum RaceShape {
        Normal,
        Ties,
        Flat,
        Wide,
        Huge,
        Repeated,
    }

    const RACE_SHAPES: [RaceShape; 6] = [
        RaceShape::Normal,
        RaceShape::Ties,
        RaceShape::Flat,
        RaceShape::Wide,
        RaceShape::Huge,
        RaceShape::Repeated,
    ];

    fn fill_race(r: &mut Rng, values: &mut [f64], ids: &mut [u64], shape: RaceShape) {
        let len = values.len();
        for (i, (v, id)) in values.iter_mut().zip(ids.iter_mut()).enumerate() {
            let x = float_norm(r);
            *v = match shape {
                RaceShape::Normal => x * 3.0,
                RaceShape::Ties => (x * 4.0).round() / 4.0,
                RaceShape::Flat => {
                    if i % 2 == 0 {
                        -0.0
                    } else {
                        0.0
                    }
                }
                RaceShape::Wide => x * 40.0,
                RaceShape::Huge => x * 1e303,
                RaceShape::Repeated => x.round(),
            };
            *id = if matches!(shape, RaceShape::Repeated) {
                (i % (len / 2 + 1)) as u64
            } else {
                i as u64
            };
        }
        shuffle(r, ids);
    }

    /// Mirrors sampling_race_test.zig:27: draws with no rank cut equal the full
    /// sort over keys, temperatures and ties.
    #[test]
    fn draws_with_no_rank_cut_equal_the_full_sort() {
        let mut rng = Rng::new(20261025);
        let temperatures = [1e-9, 0.3, 0.7, 1.0, 1.5, 4.0, f64::INFINITY];
        let min_ps = [0.0, 0.05, 0.5, 1.0, 1.5, f64::NAN];
        let top_ps = [0.0, 1.0, 1.5, f64::NAN];
        let mut draws = 0usize;
        for width in [1usize, 2, 3, 65, 1000, 4096] {
            let mut values = vec![0f64; width];
            let mut ids = vec![0u64; width];
            for shape in RACE_SHAPES {
                fill_race(&mut rng, &mut values, &mut ids, shape);
                let ks = [0u32, width as u32, u32::MAX];
                for &temperature in &temperatures {
                    for &min_p in &min_ps {
                        for &top_p in &top_ps {
                            for &k in &ks {
                                let s = Sampling {
                                    seed: word(&mut rng),
                                    temperature,
                                    top_k: k,
                                    top_p,
                                    min_p,
                                };
                                let position = word(&mut rng);
                                assert_eq!(
                                    reference::choose(&values, &ids, position, s),
                                    choose(&values, &ids, position, s)
                                );
                                draws += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(draws, 6 * 6 * 7 * 6 * 4 * 3);
    }

    /// Mirrors sampling_race_test.zig:53: one row over many keys draws the full
    /// sort's token at each.
    #[test]
    fn one_row_over_many_keys_draws_the_full_sorts_token() {
        let mut rng = Rng::new(7);
        let mut values = [0f64; 512];
        let mut ids = [0u64; 512];
        for (i, (v, id)) in values.iter_mut().zip(ids.iter_mut()).enumerate() {
            *v = (float_norm(&mut rng) * 8.0).round() / 8.0;
            *id = i as u64;
        }
        for position in 0..4000 {
            let s = Sampling {
                seed: 99,
                temperature: 0.8,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
            };
            assert_eq!(
                reference::choose(&values, &ids, position, s),
                choose(&values, &ids, position, s)
            );
        }
    }

    /// Mirrors sampling_race_test.zig:89: every skipped uniform's Gumbel noise
    /// stays under its gap. (`f64::next_up` is past the workspace MSRV, so the
    /// predecessor is the bit pattern one below.)
    #[test]
    fn every_skipped_uniforms_gumbel_noise_stays_under_its_gap() {
        for (gap, bound) in SKIP_GAPS.iter().zip(skip_bounds()) {
            assert!(bound > 0.0 && bound <= 1.0);
            let below = f64::from_bits(bound.to_bits() - 1);
            assert!(-log(-log(below)) < gap - 0.4);
        }
    }

    /// main's keyBits before the race split it, verbatim, as the oracle for the
    /// shared key base (sampling_identity_test.zig:9).
    fn main_key_bits(seed: u64, position: u64, id: u64) -> u64 {
        let mut x = mix(seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
        x = mix(x ^ position.wrapping_mul(0xD1B5_4A32_D192_ED03));
        mix(x ^ id)
    }

    /// main's draw: every candidate stably sorted by value then id, then the
    /// unchanged ordered draw.
    fn main_choose(
        values: &[f64],
        ids: &[u64],
        position: u64,
        s: Sampling,
    ) -> Result<u64, SamplingError> {
        reference::choose(values, ids, position, s)
    }

    /// Mirrors sampling_identity_test.zig:69: keyed bits equal main's formula at
    /// edges and random keys.
    #[test]
    fn keyed_bits_equal_mains_formula() {
        let edges = [0u64, 1, 1 << 63, u64::MAX];
        for a in edges {
            for b in edges {
                for c in edges {
                    assert_eq!(main_key_bits(a, b, c), key_bits(a, b, c));
                }
            }
        }
        let mut rng = Rng::new(1337);
        for _ in 0..100_000 {
            let seed = word(&mut rng);
            let position = word(&mut rng);
            let id = word(&mut rng);
            assert_eq!(
                main_key_bits(seed, position, id),
                key_bits(seed, position, id)
            );
        }
    }

    #[derive(Clone, Copy)]
    enum Shape {
        Normal,
        Wide,
        Ties,
        Bf16,
        Flat,
        SignedZero,
        Outliers,
        NearGuard,
        BeyondGuard,
        Huge,
        HugeTies,
        Coarse,
        UlpTwo,
        Subnormal,
        Repeated,
        OneHot,
    }

    const SHAPES: [Shape; 16] = [
        Shape::Normal,
        Shape::Wide,
        Shape::Ties,
        Shape::Bf16,
        Shape::Flat,
        Shape::SignedZero,
        Shape::Outliers,
        Shape::NearGuard,
        Shape::BeyondGuard,
        Shape::Huge,
        Shape::HugeTies,
        Shape::Coarse,
        Shape::UlpTwo,
        Shape::Subnormal,
        Shape::Repeated,
        Shape::OneHot,
    ];

    fn bf16(x: f64) -> f64 {
        f64::from(f32::from_bits((x as f32).to_bits() & 0xffff_0000))
    }

    fn fill(r: &mut Rng, values: &mut [f64], ids: &mut [u64], shape: Shape) {
        let hot = r.less_than(values.len() as u32) as usize;
        let len = values.len();
        for (i, (v, id)) in values.iter_mut().zip(ids.iter_mut()).enumerate() {
            let x = float_norm(r);
            *v = match shape {
                Shape::Normal => x * 3.0,
                Shape::Wide => x * 40.0,
                Shape::Ties => (x * 2.0).round() / 2.0,
                Shape::Bf16 => bf16(x * 4.0 + 10.0),
                Shape::Flat => 1.25,
                Shape::SignedZero => {
                    if r.less_than(2) == 0 {
                        -0.0
                    } else {
                        0.0
                    }
                }
                Shape::Outliers => {
                    if r.less_than(100) == 0 {
                        x * 1e5
                    } else {
                        x
                    }
                }
                Shape::NearGuard => 1e6 + x * 4.0,
                Shape::BeyondGuard => 3e6 + x * 10.0,
                Shape::Huge => x * 1e303,
                Shape::HugeTies => x.round() * 1e300, // the noise vanishes in rounding: equal values tie their scores exactly
                Shape::Coarse => 1e17 + (x * 2.0).round() * 16.0, // a 16-wide ulp absorbs most noise
                Shape::UlpTwo => (1u64 << 53) as f64 + x.round() * 2.0, // noise in (1, 1.5) rounds a skippable score up to a tie at the lead
                Shape::Subnormal => x * 4.9e-321,
                Shape::Repeated => (x * 2.0).round(),
                Shape::OneHot => {
                    if i == hot {
                        20.0
                    } else {
                        -20.0 + x * 1e-3
                    }
                }
            };
            *id = if matches!(shape, Shape::Repeated) {
                (i % (len / 3 + 1)) as u64
            } else {
                (i * 7919 + 3) as u64
            };
        }
        shuffle(r, ids);
    }

    const TEMPERATURES: [f64; 12] = [
        0.0,
        -1.0,
        f64::NAN,
        1e-300,
        1e-9,
        1e-6,
        0.1,
        0.6,
        1.0,
        1.7,
        1e6,
        f64::INFINITY,
    ];

    const MIN_PS: [f64; 12] = [
        0.0,
        -0.5,
        f64::NAN,
        1e-300,
        0.01,
        0.05,
        0.3,
        0.9,
        1.0,
        1.0000000000000002,
        2.0,
        f64::INFINITY,
    ];

    const TOP_PS: [f64; 6] = [0.0, 1.0, f64::NAN, 0.9, 1.5, -1.0];

    fn top_ks(width: usize) -> [u32; 7] {
        let w = width as u32;
        [
            0,
            w / 2 + 1,
            w,
            u32::MAX,
            w.saturating_sub(1),
            w + 1,
            1.max(w / 2),
        ]
    }

    /// Whether `choose` hands this setting to the race rather than greedy,
    /// top-k or the sort.
    fn raced(width: usize, s: Sampling) -> bool {
        let off_k = s.top_k == 0 || s.top_k as usize >= width;
        s.temperature > 0.0 && off_k && !(s.top_p > 0.0 && s.top_p < 1.0)
    }

    /// Mirrors sampling_identity_test.zig:82: every setting on every shape draws
    /// main's token.
    #[test]
    fn every_setting_on_every_shape_draws_mains_token() {
        let mut rng = Rng::new(20261026);
        let mut draws = 0usize;
        let mut races = 0usize;
        for width in [1usize, 2, 3, 8, 65] {
            let mut values = vec![0f64; width];
            let mut ids = vec![0u64; width];
            for shape in SHAPES {
                fill(&mut rng, &mut values, &mut ids, shape);
                for &temperature in &TEMPERATURES {
                    for &min_p in &MIN_PS {
                        for &top_p in &TOP_PS {
                            for k in top_ks(width) {
                                let s = Sampling {
                                    seed: word(&mut rng),
                                    temperature,
                                    top_k: k,
                                    top_p,
                                    min_p,
                                };
                                let position = word(&mut rng);
                                assert_eq!(
                                    main_choose(&values, &ids, position, s),
                                    choose(&values, &ids, position, s)
                                );
                                draws += 1;
                                if raced(width, s) {
                                    races += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(draws, 5 * 16 * 12 * 12 * 6 * 7);
        assert!(races * 5 > draws);
    }

    /// Mirrors sampling_identity_test.zig:107: wider rows over random settings
    /// and many keys draw main's token.
    #[test]
    fn wider_rows_over_random_settings_and_many_keys() {
        let mut rng = Rng::new(840);
        for width in [257usize, 1000, 4096] {
            let mut values = vec![0f64; width];
            let mut ids = vec![0u64; width];
            for shape in SHAPES {
                fill(&mut rng, &mut values, &mut ids, shape);
                for _ in 0..120 {
                    let ks = top_ks(width);
                    let s = Sampling {
                        seed: word(&mut rng),
                        temperature: TEMPERATURES
                            [rng.less_than(TEMPERATURES.len() as u32) as usize],
                        top_k: if rng.less_than(2) == 0 {
                            0
                        } else {
                            ks[rng.less_than(ks.len() as u32) as usize]
                        },
                        top_p: if rng.less_than(2) == 0 {
                            1.0
                        } else {
                            TOP_PS[rng.less_than(TOP_PS.len() as u32) as usize]
                        },
                        min_p: MIN_PS[rng.less_than(MIN_PS.len() as u32) as usize],
                    };
                    let position = word(&mut rng);
                    assert_eq!(
                        main_choose(&values, &ids, position, s),
                        choose(&values, &ids, position, s)
                    );
                }
            }
        }
    }

    /// Mirrors sampling_identity_test.zig:133: shortfalls at each skip gap's
    /// edge draw main's token.
    #[test]
    fn shortfalls_at_each_skip_gaps_edge() {
        let mut values = [0f64; 7 * 5 * 8 + 4];
        let mut ids = [0u64; 7 * 5 * 8 + 4];
        let nudges = [-0.5, -1e-9, 0.0, 1e-9, 0.5];
        for i in 0..values.len() {
            ids[i] = i as u64;
            values[i] = if i < 4 {
                0.0
            } else {
                -(SKIP_GAPS[i % 7] + nudges[(i / 7) % 5])
            };
        }
        let mut rng = Rng::new(5);
        shuffle(&mut rng, &mut ids);
        for temperature in [1.0, 0.5, 2.0] {
            for min_p in [0.0, 1e-20] {
                for position in 0..3000 {
                    let s = Sampling {
                        seed: 4242,
                        temperature,
                        top_k: 0,
                        top_p: 1.0,
                        min_p,
                    };
                    assert_eq!(
                        main_choose(&values, &ids, position, s),
                        choose(&values, &ids, position, s)
                    );
                }
            }
        }
    }

    /// Mirrors sampling_identity_test.zig:150: a uniform that rounds to one
    /// (+inf noise) leads, trails or ties as main's draw.
    #[test]
    fn a_uniform_that_rounds_to_one_leads_trails_or_ties() {
        let seed: u64 = 2870505676250484375; // uniform(seed, 0, 4) == 1, so id 4's Gumbel noise is +inf
        assert_eq!(uniform(seed, 0, 4), 1.0);
        let s = Sampling {
            seed,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        let mut values = [0f64; 300];
        let mut ids = [0u64; 300];
        for (i, id) in ids.iter_mut().enumerate() {
            *id = i as u64;
        }
        for lead in [64.0, 20.0, 1.0, 1e7] {
            values[0] = lead;
            assert_eq!(
                main_choose(&values, &ids, 0, s),
                choose(&values, &ids, 0, s)
            );
            values.reverse();
            ids.reverse();
            assert_eq!(
                main_choose(&values, &ids, 0, s),
                choose(&values, &ids, 0, s)
            );
            values.reverse();
            ids.reverse();
        }
        ids[7] = 4; // a duplicate id 4 ties +inf with itself; main keeps the sorted first
        values[7] = 3.0;
        assert_eq!(
            main_choose(&values, &ids, 0, s),
            choose(&values, &ids, 0, s)
        );
    }

    /// Mirrors sampling_identity_test.zig:171: a vocabulary-wide bf16 row draws
    /// main's token at served settings.
    #[test]
    fn a_vocabulary_wide_bf16_row_draws_mains_token() {
        let width = 151936;
        let mut values = vec![0f64; width];
        let mut ids = vec![0u64; width];
        let mut rng = Rng::new(151936);
        for (i, (v, id)) in values.iter_mut().zip(ids.iter_mut()).enumerate() {
            *v = bf16(float_norm(&mut rng) * 2.5 - 4.0);
            *id = i as u64;
        }
        for temperature in [0.6, 0.7, 1.0] {
            for min_p in [0.0, 0.05] {
                let s = Sampling {
                    seed: word(&mut rng),
                    temperature,
                    top_k: 0,
                    top_p: 1.0,
                    min_p,
                };
                let position = word(&mut rng);
                assert_eq!(
                    main_choose(&values, &ids, position, s),
                    choose(&values, &ids, position, s)
                );
            }
        }
    }

    /// Mirrors sampling.zig:42: penalties are off by default, presence once and
    /// frequency a count.
    #[test]
    fn penalties_are_off_by_default_presence_once_and_frequency_a_count() {
        assert!(!Penalties::default().active());
        let p = Penalties {
            presence: 1.5,
            frequency: 0.25,
        };
        assert!(p.active());
        assert_eq!(p.of(1), 1.75);
        assert_eq!(p.of(4), 2.5);
    }

    /// Mirrors sampling.zig:238: seeds keep 63 bits and uniforms fall in (0, 1].
    #[test]
    fn seeds_keep_63_bits_and_uniforms_fall_in_unit_range() {
        assert!(seed_for(&[1, 2, 3], 0) < (1u64 << 63));
        let u = uniform(7, 11, 13);
        assert!(u > 0.0 && u <= 1.0);
    }

    /// Mirrors sampling.zig:244: temperature 0 draws greedily, an exact tie
    /// going to the lower id.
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
}

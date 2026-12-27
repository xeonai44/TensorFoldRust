//! DeepSeek-V4.1's host token choice: rank 0 picks each row keyed by (seed,
//! position, id), so drafted == serial.
//!
//! Port of `zig/src/families/deepseek_v41/serve/sampling.zig` (243 lines).

pub use tensorfold_engine::sampling::{exp, log, pairwise_sum};
use tensorfold_lanes::sampling::{uniform, Sampling};

/// Candidates read beyond top_k, so tied values resolve by id on the host.
///
/// Upstream: `sampling.zig:13  pub const margin`.
pub const MARGIN: u32 = 8;
/// Candidates a nucleus row asks for (`TF_DSV41_NUCLEUS`'s default; 0 turns the
/// nucleus path off).
///
/// Upstream: `sampling.zig:15  pub const nucleus_count`.
pub const NUCLEUS_COUNT: u32 = 512;
/// A cumulative sum this close to top_p is decided on the whole row.
const GUARD: f64 = 1e-9;

fn greedy(s: Option<&Sampling>) -> bool {
    match s {
        None => true,
        Some(x) => x.temperature <= 0.0,
    }
}

/// Top-p sampling without top-k, decided from candidates and the ranks'
/// statistics.
///
/// Upstream: `sampling.zig:26  pub fn isNucleus`.
#[must_use]
pub fn is_nucleus(s: Option<&Sampling>) -> bool {
    let Some(x) = s else { return false };
    x.temperature > 0.0 && x.top_k == 0 && x.top_p > 0.0 && x.top_p < 1.0
}

/// Candidates a row of this sampling needs gathered; `nucleus` 0: no nucleus
/// path.
///
/// Upstream: `sampling.zig:32  pub fn candidateCount`.
#[must_use]
pub fn candidate_count(s: Option<&Sampling>, vocab: u32, nucleus: u32) -> u32 {
    let k: u32 = if greedy(s) {
        1 + MARGIN
    } else {
        let x = s.expect("non-greedy sampling");
        if x.top_k > 0 {
            x.top_k.saturating_add(MARGIN)
        } else if is_nucleus(s) && nucleus > 0 {
            nucleus
        } else {
            vocab
        }
    };
    k.min(vocab)
}

/// One row's candidates, any order: fp32 logits and their vocabulary ids.
///
/// Upstream: `sampling.zig:40  pub const Row`.
#[derive(Clone, Copy, Debug)]
pub struct Row<'a> {
    pub values: &'a [f32],
    pub ids: &'a [u32],
    /// Nucleus rows: each rank's (max logit, sum exp(v/T - max/T)) as f64, rank
    /// order; empty: whole row or a top_k cut.
    pub stats: &'a [[f64; 2]],
    /// The merged candidates kept (`candidate_count`); 0: all of them.
    pub count: usize,
}

/// A gathered candidate buffer: fp32 [world, rows, 2k], each rank's top k
/// values then its ids as int32 bits.
///
/// Upstream: `sampling.zig:51  pub const Candidates`.
#[derive(Clone, Copy, Debug)]
pub struct Candidates<'a> {
    pub data: &'a [f32],
    pub world: u32,
    pub rows: u32,
    pub k: u32,
}

impl Candidates<'_> {
    /// Row `r`'s candidates from every rank, rank order (unsorted).
    ///
    /// Upstream: `sampling.zig:59  Candidates.row`.
    pub fn row(&self, r: u32, values: &mut [f32], ids: &mut [u32]) -> usize {
        let mut n: usize = 0;
        for w in 0..self.world as usize {
            let base = (w * self.rows as usize + r as usize) * 2 * self.k as usize;
            for j in 0..self.k as usize {
                values[n] = self.data[base + j];
                ids[n] = self.data[base + self.k as usize + j].to_bits();
                n += 1;
            }
        }
        n
    }
}

/// Upstream: `sampling.zig:73  pub const Pick`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    Token(u32),
    /// The candidates cannot decide this nucleus row: gather its whole
    /// vocabulary and pick again without stats.
    FullRow,
}

/// The sort key: larger value first (-0.0 as +0.0), then the lower id.
///
/// Upstream: `sampling.zig:82  fn key`.
#[must_use]
pub fn key(v: f32, id: u32) -> u64 {
    let bits: u32 = (v + 0.0).to_bits();
    let mono: u32 = if bits & 0x8000_0000 == 0 {
        bits | 0x8000_0000
    } else {
        !bits
    };
    (u64::from(mono) << 32) | u64::from(0xFFFF_FFFF - id)
}

fn value_of(k: u64) -> f32 {
    let mono: u32 = (k >> 32) as u32;
    let bits: u32 = if mono & 0x8000_0000 != 0 {
        mono & 0x7FFF_FFFF
    } else {
        !mono
    };
    f32::from_bits(bits)
}

fn id_of(k: u64) -> u32 {
    0xFFFF_FFFF - (k as u32)
}

/// A thread's sampling scratch for rows up to `capacity` candidates (the
/// vocabulary, for full rows).
///
/// Upstream: `sampling.zig:89  pub const Picker`.
pub struct Picker {
    keys: Vec<u64>,
    scaled: Vec<f64>,
    work: Vec<f64>,
}

impl Picker {
    /// A picker with scratch for `capacity` candidates.
    ///
    /// Upstream: `sampling.zig:94  Picker.init`.
    #[must_use]
    pub fn new(capacity: usize) -> Picker {
        Picker {
            keys: vec![0; capacity],
            scaled: vec![0.0; capacity],
            work: vec![0.0; capacity],
        }
    }

    /// Orders a row's candidates: `keys` holds them sorted, value and id
    /// recoverable.
    fn merge(&mut self, r: Row<'_>) -> Vec<u64> {
        let n = r.values.len();
        for i in 0..n {
            self.keys[i] = key(r.values[i], r.ids[i]);
        }
        self.keys[..n].sort_unstable_by(|a, b| b.cmp(a));
        let len = if r.count > 0 && r.count < n { r.count } else { n };
        self.keys[..len].to_vec()
    }

    /// The token row `r` samples at absolute `position`.
    ///
    /// Upstream: `sampling.zig:121  Picker.pick`.
    #[must_use]
    pub fn pick(&mut self, r: Row<'_>, position: u64, s: Option<&Sampling>) -> Pick {
        assert!(!r.values.is_empty() && r.values.len() == r.ids.len() && r.values.len() <= self.keys.len());
        if greedy(s) {
            // the first merged candidate, without a sort
            let mut best = key(r.values[0], r.ids[0]);
            for i in 1..r.values.len() {
                best = best.max(key(r.values[i], r.ids[i]));
            }
            return Pick::Token(id_of(best));
        }
        let x = *s.expect("non-greedy sampling");
        let keys = self.merge(r);
        if !r.stats.is_empty() && is_nucleus(s) {
            let Some(n) = self.keep_count(&keys, &x, r.stats) else {
                return Pick::FullRow;
            };
            return Pick::Token(self.keyed(&keys[..n], &x, position));
        }
        Pick::Token(self.choose_row(&keys, &x, position))
    }

    /// The keyed choice on one merged row.
    fn choose_row(&mut self, keys: &[u64], s: &Sampling, position: u64) -> u32 {
        let width = keys.len();
        let k = 1.max(if s.top_k != 0 {
            (s.top_k as usize).min(width)
        } else {
            width
        });
        let t = s.temperature.max(1e-6);
        for i in 0..k {
            self.scaled[i] = f64::from(value_of(keys[i])) / t;
        }
        let mut keep = k;
        if s.top_p > 0.0 && s.top_p < 1.0 {
            let top = self.scaled[0];
            for (i, q) in self.work[..k].iter_mut().enumerate() {
                *q = exp(self.scaled[i] - top);
            }
            let total = pairwise_sum(&self.work[..k]);
            let mut cum: f64 = 0.0;
            let mut below: usize = 0;
            for q in &self.work[..k] {
                cum += q / total;
                if cum < s.top_p {
                    below += 1;
                }
            }
            keep = below + 1;
        }
        let floor = self.scaled[0] + s.min_log();
        let mut best: usize = 0;
        let mut best_score = f64::NEG_INFINITY;
        let upto = keep.min(k);
        for j in 0..upto {
            let x = self.scaled[j];
            let kk = keys[j];
            if s.min_p > 0.0 && x < floor {
                continue; // `choose`'s min_p cut
            }
            let score = x - log(-log(uniform(s.seed, position, u64::from(id_of(kk)))));
            if j == 0 || score > best_score {
                best = j;
                best_score = score;
            }
        }
        id_of(keys[best])
    }

    /// Tokens the nucleus row may sample, or null when its candidates cannot
    /// decide it.
    fn keep_count(&mut self, keys: &[u64], s: &Sampling, stats: &[[f64; 2]]) -> Option<usize> {
        let n = keys.len();
        let t = s.temperature.max(1e-6);
        let mut m: f64 = f64::NEG_INFINITY;
        for st in stats {
            m = m.max(st[0]);
        }
        let mut z: f64 = 0.0;
        // a rank whose every logit is -inf (a grammar masked its whole slice) adds
        // nothing; its own sum is NaN
        for st in stats {
            if st[0] != f64::NEG_INFINITY {
                z += st[1] * exp(st[0] / t - m / t);
            }
        }
        let top: f64 = f64::from(value_of(keys[0]));
        if n < 2 || !top.is_finite() || !z.is_finite() || z <= 0.0 {
            return None;
        }
        if top != m {
            return None; // the candidates' best is not the row's max
        }
        for (x, kk) in self.scaled[..n].iter_mut().zip(keys[..n].iter()) {
            *x = f64::from(value_of(*kk)) / t;
        }
        let mut cum: f64 = 0.0;
        let mut below: usize = 0;
        let top_scaled = self.scaled[0];
        for x in &self.scaled[..n] {
            cum += exp(x - top_scaled) / z;
            if (cum - s.top_p).abs() <= GUARD {
                return None;
            }
            if cum < s.top_p {
                below += 1;
            }
        }
        let mut keep = below + 1;
        if keep >= n
            || value_of(keys[keep - 1]).partial_cmp(&value_of(keys[n - 1]))
                != Some(std::cmp::Ordering::Greater)
        {
            return None;
        }
        if s.min_p > 0.0 {
            let floor = self.scaled[0] + log(s.min_p);
            let mut ok: usize = 0;
            for x in &self.scaled[..n] {
                if *x >= floor {
                    ok += 1;
                }
            }
            keep = keep.min(ok);
        }
        Some(keep.max(1))
    }

    /// The nucleus keyed draw over a kept prefix.
    fn keyed(&self, keys: &[u64], s: &Sampling, position: u64) -> u32 {
        let t = s.temperature.max(1e-6);
        let mut best: usize = 0;
        let mut best_score = f64::NEG_INFINITY;
        for (j, &kk) in keys.iter().enumerate() {
            let score = f64::from(value_of(kk)) / t
                - log(-log(uniform(s.seed, position, u64::from(id_of(kk)))));
            if j == 0 || score > best_score {
                best = j;
                best_score = score;
            }
        }
        id_of(keys[best])
    }

    /// Every row of a window: `positions[i]` is row i's absolute position;
    /// `out[i]` its pick.
    ///
    /// Upstream: `sampling.zig:211  Picker.pickRows`.
    pub fn pick_rows(
        &mut self,
        rows: &[Row<'_>],
        positions: &[u64],
        s: Option<&Sampling>,
        out: &mut [Pick],
    ) {
        for i in 0..rows.len() {
            out[i] = self.pick(rows[i], positions[i], s);
        }
    }
}

/// Drafts kept from chain window `[pending, d1, ...]`: d_i stays while it equals
/// chosen[i - 1]; emits accepted + 1.
///
/// Upstream: `sampling.zig:221  pub fn accept`.
#[must_use]
pub fn accept(window: &[u32], chosen: &[u32]) -> usize {
    let start = 1.min(window.len());
    let drafts = &window[start..];
    let n = drafts.len().min(chosen.len());
    for i in 0..n {
        if drafts[i] != chosen[i] {
            return i;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `sampling.zig:227`: greedy ties go to the lower id and keys
    /// order -0.0 with +0.0.
    #[test]
    fn greedy_ties_and_key_order() {
        let mut p = Picker::new(8);
        let got = p.pick(
            Row {
                values: &[1.0, 3.0, 3.0, -0.0],
                ids: &[9, 7, 5, 1],
                stats: &[],
                count: 0,
            },
            0,
            None,
        );
        assert_eq!(got, Pick::Token(5));
        assert!(key(-0.0, 4) > key(0.0, 6) && key(0.0, 4) == key(-0.0, 4));
        assert_eq!(accept(&[10, 11, 12, 13], &[11, 12, 99, 0]), 2);
    }

    /// Port-added: candidate counts pick the targeted width and clamp to vocab.
    #[test]
    fn candidate_count_widths() {
        let greedy = Sampling {
            seed: 1,
            temperature: 0.0,
            top_k: 0,
            top_p: 0.9,
            min_p: 0.0,
        };
        assert_eq!(candidate_count(Some(&greedy), 100, 512), 9);
        assert_eq!(candidate_count(None, 4, 512), 4);
        let topk = Sampling {
            seed: 1,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.9,
            min_p: 0.0,
        };
        assert_eq!(candidate_count(Some(&topk), 100, 512), 28);
        let nucleus = Sampling {
            seed: 1,
            temperature: 1.0,
            top_k: 0,
            top_p: 0.9,
            min_p: 0.0,
        };
        assert!(is_nucleus(Some(&nucleus)));
        assert_eq!(candidate_count(Some(&nucleus), 1000, 512), 512);
        assert_eq!(candidate_count(Some(&nucleus), 100, 512), 100);
        assert_eq!(candidate_count(Some(&nucleus), 1000, 0), 1000);
        assert!(!is_nucleus(Some(&topk)));
        assert!(!is_nucleus(None));
    }
}

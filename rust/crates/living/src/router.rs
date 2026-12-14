//! A lesson's router: Fisher scores per layer, the best averaged; it acts
//! past a bar read off left-out questions.
//!
//! Port of `zig/src/living/router.zig` (260 lines). The allocator is gone
//! (Rust owns the buffers) and the layer workers share them through
//! `std::thread::scope`.

use std::fmt;

use crate::learn_shape::CANDIDATES;
use crate::subspace::{self, SubspaceError};

const N: usize = CANDIDATES;

/// Of the scatter's mean diagonal: questions are few against 64 directions.
///
/// Upstream: `router.zig:8  const ridge`.
const RIDGE: f64 = 0.1;

/// Layers a router averages: past the best dozen, weaker layers blur the
/// fact's questions back in.
///
/// Upstream: `router.zig:9  const most_reads`.
const MOST_READS: usize = 12;

/// One fact question in this many may word itself apart from the rest and go
/// untaken.
///
/// Upstream: `router.zig:10  const odd_share`.
const ODD_SHARE: usize = 4;

/// Why a router fit failed.
///
/// Upstream: `router.zig`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterError {
    /// Fewer than two fact or three steady questions.
    TooFewQuestions,
    /// A scatter that is not solvable.
    Subspace(SubspaceError),
}

impl fmt::Display for RouterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RouterError::TooFewQuestions => f.write_str("too few questions"),
            RouterError::Subspace(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for RouterError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RouterError::Subspace(e) => Some(e),
            RouterError::TooFewQuestions => None,
        }
    }
}

impl From<SubspaceError> for RouterError {
    fn from(e: SubspaceError) -> RouterError {
        RouterError::Subspace(e)
    }
}

/// A fitted router.
///
/// Upstream: `router.zig:12  pub const Fit`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fit {
    /// [layers, n]: each layer's direction, unit, in its candidates' terms.
    pub dir: Vec<f32>,
    /// [layers]: each layer's share of the average over the other prompts'
    /// spread there (0: unread).
    pub weight: Vec<f32>,
    /// [layers]: the other prompts' mean score there.
    pub mean: Vec<f32>,
    /// The average a reply's decision row must reach for the lesson to act.
    pub need: f32,
    /// Layers with a share.
    pub reads: u32,
    /// The average most fact questions left out of the fit reached (all but
    /// the oddest quarter).
    pub fact_low: f32,
    /// The lowest any of them reached.
    pub fact_least: f32,
    /// The highest a steady prompt left out of the fit reached.
    pub steady_high: f32,
}

impl Fit {
    /// Whether a fact question the fit never saw still scores above every
    /// steady prompt it never saw.
    ///
    /// Upstream: `router.zig:29  pub fn apart`.
    pub fn apart(&self) -> bool {
        self.fact_low > self.steady_high
    }

    /// Router row `i` of `rows` (rows[l]: layer l's decision rows along its
    /// candidates) as the lesson scores it.
    ///
    /// Upstream: `router.zig:34  pub fn score`.
    pub fn score(&self, rows: &[&[f32]], i: usize) -> f32 {
        let mut s: f32 = 0.0;
        for (r, l) in rows.iter().zip(0..) {
            if self.weight[l] == 0.0 {
                continue;
            }
            s += self.weight[l]
                * (subspace::dot(&self.dir[l * N..][..N], &r[i * N..][..N]) - self.mean[l]);
        }
        s
    }
}

/// Sums over a set of rows, from which a mean and scatter come with any one
/// row left out.
///
/// Upstream: `router.zig:45  const Stats`.
#[derive(Clone, Debug, PartialEq)]
struct Stats {
    count: f64,
    sum: [f64; N],
    sq: [f64; N * N],
}

impl Default for Stats {
    fn default() -> Stats {
        Stats {
            count: 0.0,
            sum: [0.0; N],
            sq: [0.0; N * N],
        }
    }
}

impl Stats {
    fn of(rows: &[f32]) -> Stats {
        let mut s = Stats::default();
        for r in 0..rows.len() / N {
            s.add(&rows[r * N..][..N], 1.0);
        }
        s
    }

    fn add(&mut self, p: &[f32], w: f64) {
        self.count += w;
        for i in 0..N {
            self.sum[i] += w * p[i] as f64;
            for j in 0..N {
                self.sq[i * N + j] += w * p[i] as f64 * p[j] as f64;
            }
        }
    }
}

/// Fisher's direction (unit) between two sets: (scatter + ridge)^-1 (mean
/// difference).
fn fisher(pos: &Stats, neg: &Stats, out: &mut [f32]) -> Result<(), SubspaceError> {
    let mut mean = [[0f64; N]; 2];
    let mut a = [0f64; N * N];
    for (k, s) in [pos, neg].into_iter().enumerate() {
        for i in 0..N {
            mean[k][i] = s.sum[i] / s.count;
        }
        for i in 0..N {
            for j in 0..N {
                a[i * N + j] += s.sq[i * N + j] / s.count - mean[k][i] * mean[k][j];
            }
        }
    }
    let mut trace: f64 = 0.0;
    for i in 0..N {
        trace += a[i * N + i];
    }
    for i in 0..N {
        a[i * N + i] += RIDGE * trace / N as f64 + 1e-12;
    }
    let mut d = [0f64; N];
    for i in 0..N {
        d[i] = mean[0][i] - mean[1][i];
    }
    subspace::solve(&mut a, N, &mut d)?;
    let mut size: f64 = 0.0;
    for x in d {
        size += x * x;
    }
    let scale = size.max(1e-30).sqrt();
    for (o, x) in out.iter_mut().zip(d) {
        *o = (x / scale) as f32;
    }
    Ok(())
}

/// One layer's direction from every row, and each row's score along the
/// direction fitted without it.
fn layer(
    facts: &[f32],
    steady: &[f32],
    dir: &mut [f32],
    fact_s: &mut [f32],
    steady_s: &mut [f32],
) -> Result<(), SubspaceError> {
    let pos = Stats::of(facts);
    let neg = Stats::of(steady);
    fisher(&pos, &neg, dir)?;
    let mut d = [0f32; N];
    for (i, s) in fact_s.iter_mut().enumerate() {
        let p = &facts[i * N..][..N];
        let mut less = pos.clone();
        less.add(p, -1.0);
        fisher(&less, &neg, &mut d)?;
        *s = subspace::dot(&d, p);
    }
    for (j, s) in steady_s.iter_mut().enumerate() {
        let p = &steady[j * N..][..N];
        let mut less = neg.clone();
        less.add(p, -1.0);
        fisher(&pos, &less, &mut d)?;
        *s = subspace::dot(&d, p);
    }
    Ok(())
}

/// The steady rows' mean and spread of `s`, with row `skip` left out.
fn spread(s: &[f32], skip: Option<usize>) -> [f32; 2] {
    let mut sum: f64 = 0.0;
    let mut sq: f64 = 0.0;
    let mut count: f64 = 0.0;
    for (j, x) in s.iter().enumerate() {
        if Some(j) != skip {
            sum += *x as f64;
            sq += *x as f64 * *x as f64;
            count += 1.0;
        }
    }
    let m = sum / count;
    [
        m as f32,
        (((sq / count - m * m).max(0.0)).sqrt() + 1e-9) as f32,
    ]
}

/// Each layer's share from fact scores `z` [layers, facts] less `skip`: top
/// layers by median, above the steady mean.
fn shares(z: &[f32], layers: usize, nf: usize, skip: Option<usize>, out: &mut [f32]) {
    let mut col = vec![0f32; nf];
    let mut sep = vec![0f32; layers];
    for l in 0..layers {
        let mut m = 0;
        for i in 0..nf {
            if Some(i) != skip {
                col[m] = z[l * nf + i];
                m += 1;
            }
        }
        col[..m].sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        sep[l] = col[m / 2];
    }
    let mut sorted = sep.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let bar = sorted[MOST_READS.min(layers) - 1];
    let mut total: f32 = 0.0;
    for (w, x) in out.iter_mut().zip(&sep) {
        *w = if *x >= bar && *x > 0.0 { *x } else { 0.0 };
        total += *w;
    }
    for w in out.iter_mut() {
        *w = if total > 0.0 { *w / total } else { 0.0 };
    }
}

/// The router from each layer's decision rows: `facts[l]` and `steady[l]` the
/// same questions at every layer, [count, n].
///
/// Upstream: `router.zig:151  pub fn fit`.
///
/// # Errors
/// Fewer than two fact or three steady questions, or an unsolvable scatter.
pub fn fit(facts: &[&[f32]], steady: &[&[f32]]) -> Result<Fit, RouterError> {
    let layers = facts.len();
    let nf = facts[0].len() / N;
    let ns = steady[0].len() / N;
    if nf < 2 || ns < 3 {
        return Err(RouterError::TooFewQuestions);
    }
    let mut dir = vec![0f32; layers * N];
    let mut weight = vec![0f32; layers];
    let mut mean = vec![0f32; layers];
    let mut fact_s = vec![0f32; layers * nf];
    let mut steady_s = vec![0f32; layers * ns];
    let k = 16.min(layers);
    if k > 0 {
        let chunk = layers.div_ceil(k);
        let mut failed: Option<SubspaceError> = None;
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            let mut dirs = dir.chunks_mut(chunk * N);
            let mut fact_outs = fact_s.chunks_mut(chunk * nf);
            let mut steady_outs = steady_s.chunks_mut(chunk * ns);
            let mut fact_rows = facts.chunks(chunk);
            let mut steady_rows = steady.chunks(chunk);
            while let (Some(d), Some(fo), Some(so), Some(fr), Some(sr)) = (
                dirs.next(),
                fact_outs.next(),
                steady_outs.next(),
                fact_rows.next(),
                steady_rows.next(),
            ) {
                handles.push(s.spawn(move || -> Result<(), SubspaceError> {
                    for l in 0..fr.len() {
                        layer(
                            fr[l],
                            sr[l],
                            &mut d[l * N..][..N],
                            &mut fo[l * nf..][..nf],
                            &mut so[l * ns..][..ns],
                        )?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                if let Err(e) = h.join().expect("a router worker") {
                    failed.get_or_insert(e);
                }
            }
        });
        if let Some(e) = failed {
            return Err(e.into());
        }
    }
    // every score standardised by the steady prompts' at its layer: a
    // steady prompt's without its own
    let mut z_fact = vec![0f32; layers * nf];
    let mut z_steady = vec![0f32; layers * ns];
    let mut spread_all = vec![[0f32; 2]; layers];
    for l in 0..layers {
        let s = &steady_s[l * ns..][..ns];
        spread_all[l] = spread(s, None);
        for i in 0..nf {
            z_fact[l * nf + i] =
                (fact_s[l * nf + i] - spread_all[l][0]) / spread_all[l][1];
        }
        for j in 0..ns {
            let own = spread(s, Some(j));
            z_steady[l * ns + j] = (s[j] - own[0]) / own[1];
        }
    }
    // each left-out question's average over the layers chosen without it
    let mut w = vec![0f32; layers];
    let mut fact_avg = vec![0f32; nf];
    for (i, avg) in fact_avg.iter_mut().enumerate() {
        shares(&z_fact, layers, nf, Some(i), &mut w);
        *avg = 0.0;
        for l in 0..layers {
            *avg += w[l] * z_fact[l * nf + i];
        }
    }
    shares(&z_fact, layers, nf, None, &mut w);
    let mut high: f32 = f32::NEG_INFINITY;
    for j in 0..ns {
        let mut avg: f32 = 0.0;
        for l in 0..layers {
            avg += w[l] * z_steady[l * ns + j];
        }
        high = high.max(avg);
    }
    fact_avg.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let low = fact_avg[nf / ODD_SHARE];
    let mut reads: u32 = 0;
    for l in 0..layers {
        weight[l] = w[l] / spread_all[l][1];
        mean[l] = spread_all[l][0];
        reads += (w[l] > 0.0) as u32;
    }
    // half way across the gap between left-out facts and steady prompts; on
    // overlap, what most facts reach
    let need = if low > high { (low + high) / 2.0 } else { low };
    Ok(Fit {
        dir,
        weight,
        mean,
        need,
        reads,
        fact_low: low,
        fact_least: fact_avg[0],
        steady_high: high,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic stand-in for Zig's seeded PRNG: a uniform generator
    /// and a Box-Muller normal.
    struct Rng(u64);

    impl Rng {
        fn float(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32
        }

        fn normal(&mut self) -> f32 {
            let u1 = self.float().max(f32::MIN_POSITIVE);
            let u2 = self.float();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }
    }

    /// Upstream: `router.zig:227  test "a router clears questions it never
    /// saw about its fact, and steady prompts it never saw stay below it"`.
    #[test]
    fn the_router_clears_unseen_fact_questions() {
        let mut rng = Rng(11);
        let layers = 6;
        let nf = 8;
        let ns = 60;
        let mut facts = vec![vec![0f32; nf * N]; layers];
        let mut steady = vec![vec![0f32; ns * N]; layers];
        // facts share a direction the steady rows lack; every row then
        // made unit
        for l in 0..layers {
            for (i, x) in facts[l].iter_mut().enumerate() {
                *x = rng.normal() * 0.3 + if i % N == l { 3.0 } else { 0.0 };
            }
            for x in steady[l].iter_mut() {
                *x = rng.normal() * 0.3;
            }
            for rows in [&mut facts[l], &mut steady[l]] {
                for q in 0..rows.len() / N {
                    let row = &mut rows[q * N..][..N];
                    let size = subspace::dot(row, row).sqrt();
                    for x in row.iter_mut() {
                        *x /= size;
                    }
                }
            }
        }
        let fact_rows: Vec<&[f32]> = facts.iter().map(|r| r.as_slice()).collect();
        let steady_rows: Vec<&[f32]> = steady.iter().map(|r| r.as_slice()).collect();
        let f = fit(&fact_rows, &steady_rows).expect("a router");
        assert!(f.apart());
        assert!(f.need > f.steady_high && f.need < f.fact_low);
        assert_eq!(f.reads, layers as u32);
        // the fit's own rows: every fact above the bar, every steady prompt
        // below it
        for i in 0..nf {
            assert!(f.score(&fact_rows, i) >= f.need, "fact {i}");
        }
        for j in 0..ns {
            assert!(f.score(&steady_rows, j) < f.need, "steady {j}");
        }
    }
}

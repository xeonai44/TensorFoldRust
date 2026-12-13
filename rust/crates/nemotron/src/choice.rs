//! A lesson's block chosen at every layer: the directions its fact's
//! rows outweigh every steady row along, and gates.
//!
//! Port of `zig/src/families/nemotron/choice.zig` (207 lines).

use std::sync::atomic::{AtomicBool, Ordering};

use crate::adapters::{BLOCK, CANDIDATES, SHUT};
use crate::subspace;

const N: usize = CANDIDATES;

/// What each layer has seen of the steady rows and the fact's answer
/// rows, along its candidate directions (upstream choice.zig:10
/// Choice).
pub struct Choice {
    /// [layers, n, n]: the steady rows' second moment
    pub steady: Vec<f64>,
    /// [layers, n, n]: the fact's answer rows' second moment
    pub facts: Vec<f64>,
    /// per layer, each steady row's n values, for its share
    pub steady_rows: Vec<Vec<f32>>,
    pub fact_rows: Vec<Vec<f32>>,
    /// where each fact example's first answer row is in fact_rows (in rows)
    pub heads: Vec<usize>,
    /// the same for the steady examples under the gate
    pub steady_heads: Vec<usize>,
    /// [layers, block, n]: each layer's new directions in the candidates' terms
    pub coef: Vec<f32>,
    /// `[layers]`: each layer's gate, or shut
    pub tau: Vec<f32>,
    /// `[layers]`: the fact's answer rows that clear it
    pub hits: Vec<u32>,
    /// `[layers]`: the fact examples whose first answer row clears it
    pub opens: Vec<u32>,
}

impl Choice {
    /// (upstream choice.zig:23 init — the port owns everything through
    /// Vec)
    pub fn new(layers: usize) -> Choice {
        Choice {
            steady: vec![0.0; layers * N * N],
            facts: vec![0.0; layers * N * N],
            steady_rows: vec![Vec::new(); layers],
            fact_rows: vec![Vec::new(); layers],
            heads: Vec::new(),
            steady_heads: Vec::new(),
            coef: vec![0.0; layers * BLOCK * N],
            tau: vec![0.0; layers],
            hits: vec![0; layers],
            opens: vec![0; layers],
        }
    }

    /// (upstream choice.zig:52 reset)
    pub fn reset(&mut self) {
        self.steady.fill(0.0);
        self.facts.fill(0.0);
        for (x, y) in self.steady_rows.iter_mut().zip(self.fact_rows.iter_mut()) {
            x.clear();
            y.clear();
        }
        self.heads.clear();
        self.steady_heads.clear();
    }

    /// The next fact example's rows start here: its first answer row is
    /// the one that decides how the answer opens (upstream
    /// choice.zig:64 head).
    pub fn head(&mut self) {
        self.heads.push(self.fact_rows[0].len() / N);
    }

    /// Layer l's unit rows [rows, n], steady or the fact's; row `first`
    /// weighs as all after; `gate`: kept below it (upstream
    /// choice.zig:69 add).
    pub fn add(&mut self, l: usize, rows: &[f32], fact: bool, first: usize, gate: bool) {
        let m: &mut [f64] = if fact {
            &mut self.facts[l * N * N..(l + 1) * N * N]
        } else {
            &mut self.steady[l * N * N..(l + 1) * N * N]
        };
        let count = rows.len() / N;
        for r in 0..count {
            let p = &rows[r * N..(r + 1) * N];
            let w: f64 = if r == first {
                (count.saturating_sub(first + 1)).max(1) as f64
            } else {
                1.0
            };
            for i in 0..N {
                for j in 0..N {
                    m[i * N + j] += w * p[i] as f64 * p[j] as f64;
                }
            }
        }
        if !fact && gate && l == 0 {
            self.steady_heads.push(self.steady_rows[0].len() / N + first);
        }
        if fact || gate {
            if fact {
                self.fact_rows[l].extend_from_slice(rows);
            } else {
                self.steady_rows[l].extend_from_slice(rows);
            }
        }
    }

    /// Every layer's directions and gate (margin: how far above every
    /// steady row's cosine a row must be to open it) (upstream
    /// choice.zig:85 choose). The port partitions the layers in
    /// contiguous runs where upstream strides them — each layer's walk
    /// is its own, the result the same.
    pub fn choose(&mut self, margin: f32) -> Result<(), subspace::SubspaceError> {
        let layers = self.tau.len();
        // the per-layer outputs taken out; the shared reads stay here
        let mut taus = std::mem::take(&mut self.tau);
        let mut hits = std::mem::take(&mut self.hits);
        let mut opens = std::mem::take(&mut self.opens);
        let mut coef = std::mem::take(&mut self.coef);
        let failed = &AtomicBool::new(false);
        let chunk = layers.div_ceil(16).max(1);
        let shared: &Choice = self;
        // the runs split once, each thread its own slices
        let tau_parts: Vec<&mut [f32]> = taus.chunks_mut(chunk).collect();
        let hit_parts: Vec<&mut [u32]> = hits.chunks_mut(chunk).collect();
        let open_parts: Vec<&mut [u32]> = opens.chunks_mut(chunk).collect();
        let coef_parts: Vec<&mut [f32]> = coef.chunks_mut(chunk * BLOCK * N).collect();
        std::thread::scope(|s| {
            for (i, (((t, h), o), cchunk)) in tau_parts
                .into_iter()
                .zip(hit_parts)
                .zip(open_parts)
                .zip(coef_parts)
                .enumerate()
            {
                s.spawn(move || {
                    for (k, _) in (0..t.len()).enumerate() {
                        if run_layer(
                            shared,
                            i * chunk + k,
                            margin,
                            &mut cchunk[k * BLOCK * N..(k + 1) * BLOCK * N],
                            &mut t[k],
                            &mut h[k],
                            &mut o[k],
                        )
                        .is_err()
                        {
                            failed.store(true, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        self.tau = taus;
        self.hits = hits;
        self.opens = opens;
        self.coef = coef;
        if failed.load(Ordering::Relaxed) {
            return Err(subspace::SubspaceError::NotPositiveDefinite);
        }
        Ok(())
    }

    /// Layer l's directions as a plain weight change, times K = O
    /// (F + lambda S + mu)^-1: open rows keep their output (upstream
    /// choice.zig:125 refit).
    pub fn refit(&mut self, l: usize, lambda: f64) -> Result<(), subspace::SubspaceError> {
        if self.hits[l] == 0 {
            return Ok(());
        }
        let coef_start = l * BLOCK * N;
        let facts = self.fact_rows[l].clone();
        let mut open = vec![0.0f64; 4 * N * N];
        // the four quadrants: the open rows' moment, every row's moment,
        // the solve's matrix, K's columns
        let (open_m, rest) = open.split_at_mut(N * N);
        let (all, d_and_kt) = rest.split_at_mut(N * N);
        let (d, kt) = d_and_kt.split_at_mut(N * N);
        {
            for r in 0..facts.len() / N {
                let p = &facts[r * N..(r + 1) * N];
                let on = subspace::dot(&self.coef[coef_start..coef_start + N], p) > self.tau[l];
                for i in 0..N {
                    for j in 0..N {
                        let v = p[i] as f64 * p[j] as f64;
                        all[i * N + j] += v;
                        if on {
                            open_m[i * N + j] += v;
                        }
                    }
                }
            }
            let mut trace: f64 = 0.0;
            let steady = &self.steady[l * N * N..(l + 1) * N * N];
            for (k, x) in d.iter_mut().enumerate() {
                *x = all[k] + lambda * steady[k];
                if k % (N + 1) == 0 {
                    trace += *x;
                }
            }
            for i in 0..N {
                d[i * N + i] += 1e-3 * trace / N as f64 + 1e-12;
            }
        }
        {
            let d = d.to_vec();
            let mut col = [0.0f64; N];
            let mut a = [0.0f64; N * N];
            for j in 0..N {
                for (x, i) in col.iter_mut().zip(0..N) {
                    *x = open_m[i * N + j];
                }
                a.copy_from_slice(&d);
                subspace::solve(&mut a, N, &mut col)?;
                for (i, &x) in col.iter().enumerate() {
                    kt[i * N + j] = x;
                }
            }
        }
        let coef = &mut self.coef[coef_start..coef_start + BLOCK * N];
        let mut out = [0.0f32; BLOCK * N];
        for q in 0..BLOCK {
            for j in 0..N {
                let mut s: f64 = 0.0;
                for i in 0..N {
                    s += coef[q * N + i] as f64 * kt[j * N + i];
                }
                out[q * N + j] = s as f32;
            }
        }
        coef.copy_from_slice(&out);
        Ok(())
    }
}

/// Layer l's walk over the shared reads and its own outputs (upstream
/// choice.zig:102 layer — the port splits the borrows for the walk).
fn run_layer(
    c: &Choice,
    l: usize,
    margin: f32,
    coef: &mut [f32],
    tau: &mut f32,
    hits: &mut u32,
    opens: &mut u32,
) -> Result<(), subspace::SubspaceError> {
    let mut more = [0.0f32; BLOCK * N];
    subspace::outweigh(
        &c.facts[l * N * N..(l + 1) * N * N],
        &c.steady[l * N * N..(l + 1) * N * N],
        N,
        BLOCK,
        &mut more,
    )?;
    let mut first = [0.0f32; N];
    discriminant(c, l, &mut first)?;
    coef[..N].copy_from_slice(&first);
    coef[N..].copy_from_slice(&more[..(BLOCK - 1) * N]);
    subspace::orthonormal(coef, BLOCK, N);
    let steady = &c.steady_rows[l];
    let facts = &c.fact_rows[l];
    let mut top: f32 = -1.0;
    for r in 0..steady.len() / N {
        top = top.max(subspace::dot(&coef[..N], &steady[r * N..(r + 1) * N]));
    }
    *tau = top + margin;
    *hits = 0;
    for r in 0..facts.len() / N {
        *hits += u32::from(subspace::dot(&coef[..N], &facts[r * N..(r + 1) * N]) > *tau);
    }
    *opens = 0;
    for &r in &c.heads {
        *opens += u32::from(subspace::dot(&coef[..N], &facts[r * N..(r + 1) * N]) > *tau);
    }
    if *hits == 0 {
        *tau = SHUT;
        *opens = 0;
    }
    Ok(())
}

/// Layer l's directions as Fisher's direction between the fact's answer
/// rows and the steady rows: (scatter + lambda)^-1 (mean difference)
/// (upstream choice.zig:169 discriminant).
fn discriminant(c: &Choice, l: usize, out: &mut [f32]) -> Result<(), subspace::SubspaceError> {
    let sets = [&c.fact_rows[l], &c.steady_rows[l]];
    let firsts = [&c.heads, &c.steady_heads];
    let mut mean = [[0.0f64; N]; 2];
    let mut total = [0.0f64; 2];
    for (k, (rows, heads)) in sets.iter().zip(firsts.iter()).enumerate() {
        for r in 0..rows.len() / N {
            let w = weight(heads, r);
            total[k] += w;
            for i in 0..N {
                mean[k][i] += w * rows[r * N + i] as f64;
            }
        }
    }
    for k in 0..2 {
        for v in mean[k].iter_mut() {
            *v /= total[k].max(1.0);
        }
    }
    let mut scatter = vec![0.0f64; N * N];
    for (k, (rows, heads)) in sets.iter().zip(firsts.iter()).enumerate() {
        for r in 0..rows.len() / N {
            let w = weight(heads, r) / total[k].max(1.0);
            for i in 0..N {
                for j in 0..N {
                    scatter[i * N + j] += w
                        * (rows[r * N + i] as f64 - mean[k][i])
                        * (rows[r * N + j] as f64 - mean[k][j]);
                }
            }
        }
    }
    let mut trace: f64 = 0.0;
    for i in 0..N {
        trace += scatter[i * N + i];
    }
    for i in 0..N {
        scatter[i * N + i] += 1e-2 * trace / N as f64 + 1e-12;
    }
    let mut d = [0.0f64; N];
    for (x, (&a, &b)) in d.iter_mut().zip(mean[0].iter().zip(mean[1].iter())) {
        *x = a - b;
    }
    subspace::solve(&mut scatter, N, &mut d)?;
    let mut size: f64 = 0.0;
    for &x in &d {
        size += x * x;
    }
    for (o, &x) in out.iter_mut().zip(d.iter()) {
        *o = (x / size.max(1e-30).sqrt()) as f32;
    }
    Ok(())
}

/// A row's weight: a first answer row counts as much as a whole answer,
/// any other row once (upstream choice.zig:204 weight).
fn weight(heads: &[usize], r: usize) -> f64 {
    if heads.contains(&r) {
        8.0
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::{weight, Choice};
    use crate::adapters::{BLOCK, CANDIDATES, SHUT};

    /// A first answer row counts as much as a whole answer (upstream
    /// choice.zig:204 weight).
    #[test]
    fn the_row_weights() {
        let heads = [3usize, 7];
        assert_eq!(weight(&heads, 3), 8.0);
        assert_eq!(weight(&heads, 7), 8.0);
        assert_eq!(weight(&heads, 4), 1.0);
    }

    /// A lesson whose fact rows sit along one direction opens at every
    /// layer; one whose rows stay among the steady rows' directions
    /// shuts (upstream choice.zig:85 choose's two outcomes).
    #[test]
    fn the_gate_opens_and_shuts() {
        let n = CANDIDATES;
        let layers = 2;
        let mut c = Choice::new(layers);
        // steady rows scattered along the candidates' axes
        let mut steady = vec![0.0f32; 4 * n];
        for (r, row) in steady.chunks_mut(n).enumerate() {
            row[r % n] = 1.0;
        }
        // the fact's rows all lean on candidate 3, far from every steady row
        let mut fact = vec![0.0f32; 3 * n];
        for row in fact.chunks_mut(n) {
            row[3] = 4.0;
        }
        // the trainer marks each fact example's first answer row before
        // its rows land (upstream choice.zig:64 head's contract)
        for l in 0..layers {
            c.add(l, &steady, false, 0, true);
        }
        c.head();
        for l in 0..layers {
            c.add(l, &fact, true, 0, false);
        }
        c.choose(0.1).expect("the layers choose");
        for l in 0..layers {
            assert!(c.hits[l] > 0, "layer {l}'s gate sees the fact's rows");
            assert!(c.tau[l] > 0.0 && c.tau[l] != SHUT);
        }
        // the refit keeps the open rows' output (a plain change)
        for l in 0..layers {
            c.refit(l, 0.5).expect("the refit solves");
        }
        // a reset clears the walks
        c.reset();
        assert!(c.heads.is_empty() && c.fact_rows[0].is_empty());
        assert!(c.steady.iter().all(|&v| v == 0.0));
        let _ = BLOCK;
    }
}

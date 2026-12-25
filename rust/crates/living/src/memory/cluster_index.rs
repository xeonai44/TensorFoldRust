//! Two-level spherical ClusterIndex for coarse unit routing, plus the shared L2 normalization helper.
//!
//! Port of `zig/src/living/memory/cluster_index.zig`.

use super::gate::UnitView;
use super::quant;
use super::whitener;

/// Upstream: `cluster_index.zig:9  pub fn normalizeInPlace`.
pub fn normalize_in_place(v: &mut [f32]) {
    let mut sq: f32 = 0.0;
    for &x in v.iter() {
        sq += x * x;
    }
    let inv: f32 = if sq > 1e-12 { 1.0 / sq.sqrt() } else { 0.0 };
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Two-level spherical cluster index: score `K = clamp(isqrt(N), 8, 128)` centroids, then exact-score top clusters.
///
/// Upstream: `cluster_index.zig:15  pub const ClusterIndex`.
#[derive(Clone, Debug, Default)]
pub struct ClusterIndex {
    pub dim: usize,
    pub n_clusters: usize,
    /// Flat centroid arrays `[n_clusters * dim]` (L2-normalized pooled lexical & semantic cluster means).
    pub lex_centroids: Vec<f32>,
    pub sem_centroids: Vec<f32>,
    /// CSR member list storing `UnitView` positions belonging to each cluster.
    pub offsets: Vec<usize>,
    pub members: Vec<usize>,
}

impl ClusterIndex {
    /// Upstream: `cluster_index.zig:28  pub fn deinit`.
    pub fn deinit(&mut self) {
        *self = ClusterIndex::default();
    }

    /// Upstream: `cluster_index.zig:38  pub fn isReady`.
    pub fn is_ready(&self) -> bool {
        self.n_clusters > 0 && !self.members.is_empty()
    }

    /// Rebuilds the cluster index over active non-standing, non-digest units; stays empty below 32 units.
    ///
    /// Upstream: `cluster_index.zig:44  pub fn rebuild`.
    pub fn rebuild(&mut self, units: &[UnitView<'_>], dim: usize) {
        self.deinit();
        if dim == 0 {
            return;
        }

        let mut active_pos: Vec<usize> = Vec::new();
        for (pos, u) in units.iter().enumerate() {
            if !u.gate.is_active() || u.gate.is_standing || u.gate.is_digest {
                continue;
            }
            if u.gate.lex_summary.len() != dim || u.gate.sem_summary.len() != dim {
                continue;
            }
            active_pos.push(pos);
        }
        let n = active_pos.len();
        if n < 32 {
            return;
        }

        let k_raw = (n as f64).sqrt() as usize;
        let k: usize = k_raw.clamp(8, 128.min(n));

        let mut lex_c = vec![0f32; k * dim];
        let mut sem_c = vec![0f32; k * dim];

        // Deterministic farthest-first / strided initialization for well-spread centroids
        let stride = (n / k).max(1);
        for ci in 0..k {
            let u = units[active_pos[(ci * stride) % n]];
            lex_c[ci * dim..ci * dim + dim].copy_from_slice(&u.gate.lex_summary);
            sem_c[ci * dim..ci * dim + dim].copy_from_slice(&u.gate.sem_summary);
        }

        let mut assign = vec![0usize; n];
        let mut counts = vec![0usize; k];

        // 2 spherical k-means iterations (fast & well-converged on unit-norm hidden-state summaries)
        for _ in 0..2 {
            for (idx, &pos) in active_pos.iter().enumerate() {
                let u = units[pos];
                let mut best_c: usize = 0;
                let mut best_s: f32 = -1e9;
                for ci in 0..k {
                    let dl = quant::dot_f32(
                        &u.gate.lex_summary,
                        &lex_c[ci * dim..ci * dim + dim],
                    );
                    let ds = quant::dot_f32(
                        &u.gate.sem_summary,
                        &sem_c[ci * dim..ci * dim + dim],
                    );
                    let s = 0.55 * dl + 0.45 * ds;
                    if s > best_s {
                        best_s = s;
                        best_c = ci;
                    }
                }
                assign[idx] = best_c;
            }
            for v in lex_c.iter_mut() {
                *v = 0.0;
            }
            for v in sem_c.iter_mut() {
                *v = 0.0;
            }
            for v in counts.iter_mut() {
                *v = 0;
            }
            for (idx, &pos) in active_pos.iter().enumerate() {
                let ci = assign[idx];
                let u = units[pos];
                let lc = &mut lex_c[ci * dim..ci * dim + dim];
                let sc = &mut sem_c[ci * dim..ci * dim + dim];
                for (dst, x) in lc.iter_mut().zip(u.gate.lex_summary.iter()) {
                    *dst += *x;
                }
                for (dst, x) in sc.iter_mut().zip(u.gate.sem_summary.iter()) {
                    *dst += *x;
                }
                counts[ci] += 1;
            }
            for ci in 0..k {
                if counts[ci] > 0 {
                    normalize_in_place(&mut lex_c[ci * dim..ci * dim + dim]);
                    normalize_in_place(&mut sem_c[ci * dim..ci * dim + dim]);
                }
            }
        }

        // Pack CSR member list
        let mut offsets = vec![0usize; k + 1];
        offsets[0] = 0;
        for ci in 0..k {
            offsets[ci + 1] = offsets[ci] + counts[ci];
        }
        let mut members = vec![0usize; n];
        let mut cursor = offsets[0..k].to_vec();
        for (idx, &pos) in active_pos.iter().enumerate() {
            let ci = assign[idx];
            members[cursor[ci]] = pos;
            cursor[ci] += 1;
        }

        self.dim = dim;
        self.n_clusters = k;
        self.lex_centroids = lex_c;
        self.sem_centroids = sem_c;
        self.offsets = offsets;
        self.members = members;
    }

    /// Stage-1 shortlist: scores the query against all centroids, keeps top clusters covering `min_shortlist` units.
    ///
    /// Upstream: `cluster_index.zig:156  pub fn shortlist`.
    pub fn shortlist(
        &self,
        ql: &whitener::Transformed,
        qs: &whitener::Transformed,
        min_shortlist: usize,
    ) -> Vec<usize> {
        let k = self.n_clusters;
        let dim = self.dim;
        let q_len = ql.norms.len();

        // Build pooled query summary vectors [dim]
        let mut q_lex_mean = vec![0f32; dim];
        let mut q_sem_mean = vec![0f32; dim];

        for i in 0..q_len {
            let wl = ql.spec[i].max(0.05);
            let ws = qs.spec[i].max(0.05);
            let vl = &ql.unit[i * dim..i * dim + dim];
            let vs = &qs.unit[i * dim..i * dim + dim];
            for (dst, x) in q_lex_mean.iter_mut().zip(vl.iter()) {
                *dst += wl * *x;
            }
            for (dst, x) in q_sem_mean.iter_mut().zip(vs.iter()) {
                *dst += ws * *x;
            }
        }
        normalize_in_place(&mut q_lex_mean);
        normalize_in_place(&mut q_sem_mean);

        // Also grab top-3 highest-specificity lexical query tokens so rare entities hit their cluster directly!
        let mut top_toks: [usize; 3] = [0, 0, 0];
        let mut top_specs: [f32; 3] = [-1.0, -1.0, -1.0];
        let mut n_top: usize = 0;
        for (i, &sp) in ql.spec.iter().enumerate() {
            if sp < 0.35 {
                continue;
            }
            let mut slot: Option<usize> = None;
            if n_top < 3 {
                slot = Some(n_top);
                n_top += 1;
            } else {
                let mut min_i: usize = 0;
                if top_specs[1] < top_specs[min_i] {
                    min_i = 1;
                }
                if top_specs[2] < top_specs[min_i] {
                    min_i = 2;
                }
                if sp > top_specs[min_i] {
                    slot = Some(min_i);
                }
            }
            if let Some(s) = slot {
                top_toks[s] = i;
                top_specs[s] = sp;
            }
        }

        #[derive(Clone, Copy)]
        struct CScore {
            ci: usize,
            score: f32,
        }
        let mut cscores: Vec<CScore> = Vec::with_capacity(k);
        for ci in 0..k {
            let lc = &self.lex_centroids[ci * dim..ci * dim + dim];
            let sc = &self.sem_centroids[ci * dim..ci * dim + dim];
            let mut max_tok: f32 = 0.0;
            for &ti in top_toks.iter().take(n_top) {
                let d = quant::dot_f32(&ql.unit[ti * dim..ti * dim + dim], lc);
                if d > max_tok {
                    max_tok = d;
                }
            }
            let ml = quant::dot_f32(&q_lex_mean, lc);
            let ms = quant::dot_f32(&q_sem_mean, sc);
            cscores.push(CScore {
                ci,
                score: 0.45 * ml + 0.35 * ms + 0.45 * max_tok,
            });
        }
        cscores.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut out: Vec<usize> = Vec::new();
        for cs in &cscores {
            let start = self.offsets[cs.ci];
            let end = self.offsets[cs.ci + 1];
            out.extend_from_slice(&self.members[start..end]);
            if out.len() >= min_shortlist {
                break;
            }
        }
        out
    }
}

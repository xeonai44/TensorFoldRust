//! Dual-layer neural gate: lexical + semantic scoring, ClusterIndex, coverage, bridges, conflicts, standing policies.
//!
//! Port of `zig/src/living/memory/gate.zig`.

pub use super::bridges::{compute_bridge_edges, BridgeEdge};
pub use super::cluster_index::ClusterIndex;
use super::cluster_index::normalize_in_place;
use super::quant;
use super::whitener;


/// Upstream: `gate.zig:12  pub const UnitGate`.
#[derive(Clone, Debug)]
pub struct UnitGate {
    pub dim: usize,
    /// `[n_lex, dim]`
    pub lex_protos: Vec<f32>,
    /// `[n_lex]` (specificity, 0.72x on repeated doc title, 0.90x on cues)
    pub lex_weights: Vec<f32>,
    pub n_lex: usize,
    /// Number of leading `lex_protos` coming from the chunk's unique body (before title/cue protos).
    pub n_body_lex: usize,
    /// `[n_sem, dim]`
    pub sem_protos: Vec<f32>,
    /// `[n_sem]`
    pub sem_weights: Vec<f32>,
    pub n_sem: usize,
    pub neg_lex_max: f32,
    pub neg_sem_max: f32,
    pub is_small_fact: bool,
    pub is_standing: bool,
    pub is_digest: bool,
    /// Temporal belief lifecycle: creation epoch, superseding parent_id (0 = active), reinforcement count.
    pub epoch: u64,
    pub superseded_by: u32,
    pub reinforcements: u16,
    /// L2-normalized pooled unit signatures `[dim]` for ClusterIndex coarse routing (computed lazily or on teach).
    pub lex_summary: Vec<f32>,
    pub sem_summary: Vec<f32>,
}

impl Default for UnitGate {
    fn default() -> Self {
        UnitGate {
            dim: 0,
            lex_protos: Vec::new(),
            lex_weights: Vec::new(),
            n_lex: 0,
            n_body_lex: 0,
            sem_protos: Vec::new(),
            sem_weights: Vec::new(),
            n_sem: 0,
            neg_lex_max: 0.0,
            neg_sem_max: 0.0,
            is_small_fact: false,
            is_standing: false,
            is_digest: false,
            epoch: 0,
            superseded_by: 0,
            reinforcements: 1,
            lex_summary: Vec::new(),
            sem_summary: Vec::new(),
        }
    }
}

impl UnitGate {
    pub fn body_lex_count(&self) -> usize {
        if self.n_body_lex > 0 && self.n_body_lex <= self.n_lex {
            self.n_body_lex
        } else {
            self.n_lex
        }
    }

    pub fn is_active(&self) -> bool {
        self.superseded_by == 0
    }

    /// Computes L2-normalized specificity-weighted pooled lexical & semantic summary vectors for ClusterIndex.
    ///
    /// Upstream: `gate.zig:48  pub fn computeSummaries`.
    pub fn compute_summaries(&mut self) {
        self.lex_summary.clear();
        self.sem_summary.clear();
        if self.n_lex > 0 {
            let mut s = vec![0f32; self.dim];
            for p in 0..self.n_lex {
                let w = self.lex_weights[p].max(0.1);
                let v = &self.lex_protos[p * self.dim..p * self.dim + self.dim];
                for (dst, x) in s.iter_mut().zip(v.iter()) {
                    *dst += w * *x;
                }
            }
            normalize_in_place(&mut s);
            self.lex_summary = s;
        }
        if self.n_sem > 0 {
            let mut s = vec![0f32; self.dim];
            for p in 0..self.n_sem {
                let w = self.sem_weights[p].max(0.1);
                let v = &self.sem_protos[p * self.dim..p * self.dim + self.dim];
                for (dst, x) in s.iter_mut().zip(v.iter()) {
                    *dst += w * *x;
                }
            }
            normalize_in_place(&mut s);
            self.sem_summary = s;
        }
    }
}

/// Upstream: `gate.zig:79  pub const DualScore`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DualScore {
    pub lex_gate: f32,
    pub lex_rank: f32,
    pub sem_score: f32,
    pub n_strong_lex: u32,
    pub best_lex: f32,
}

/// Upstream: `gate.zig:87  pub const RouteConfig`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouteConfig {
    pub lex_floor: f32,
    pub sem_margin: f32,
    pub sem_floor: f32,
    pub top_k: usize,
    pub max_per_parent: usize,
    pub min_ratio: f32,
    /// Minimum IDF-weighted pure-vector bridge strength for Hop-2 associative spreading activation.
    pub same_parent_bridge_min: f32,
    pub cross_parent_bridge_min: f32,
}

impl Default for RouteConfig {
    fn default() -> Self {
        RouteConfig {
            lex_floor: 0.44,
            sem_margin: 0.095,
            sem_floor: 0.31,
            top_k: 4,
            max_per_parent: 3,
            min_ratio: 0.40,
            same_parent_bridge_min: 0.52,
            cross_parent_bridge_min: 0.85,
        }
    }
}

/// Upstream: `gate.zig:99  pub const UnitView`.
#[derive(Clone, Copy, Debug)]
pub struct UnitView<'a> {
    pub index: usize,
    pub parent_id: u32,
    pub n_tokens: u32,
    pub gate: &'a UnitGate,
}

/// Dual-layer score of a query against one unit; optional `out_tok_scores` gets per-query-token lexical scores.
///
/// Upstream: `gate.zig:107  pub fn scoreUnitDualDetailed`.
pub fn score_unit_dual_detailed(
    unit: &UnitGate,
    ql: &whitener::Transformed,
    qs: &whitener::Transformed,
    lex_norm_floor: f32,
    sem_norm_floor: f32,
    out_tok_scores: Option<&mut [f32]>,
) -> DualScore {
    let dim = unit.dim;
    let q_len = ql.norms.len();
    assert!(q_len == qs.norms.len() && q_len > 0);
    let mut out_tok_scores = out_tok_scores;
    if let Some(buf) = out_tok_scores.as_deref_mut() {
        assert_eq!(buf.len(), q_len);
        for v in buf.iter_mut() {
            *v = 0.0;
        }
    }
    if unit.n_lex == 0 || unit.n_sem == 0 {
        return DualScore::default();
    }

    // 1. Lexical layer (two-regime gate + additive multi-token evidence rank)
    let mut tok_lex: Vec<f32> = Vec::new();
    for i in 0..q_len {
        if ql.spec[i] < 0.35 || ql.norms[i] < lex_norm_floor * 0.65 {
            continue;
        }
        let qv = &ql.unit[i * dim..i * dim + dim];
        let mut best_cos: f32 = -1.0;
        let mut best_idx: usize = 0;
        for p in 0..unit.n_lex {
            let c = quant::dot_f32(qv, &unit.lex_protos[p * dim..p * dim + dim]);
            if c > best_cos {
                best_cos = c;
                best_idx = p;
            }
        }
        let matched_w = unit.lex_weights[best_idx];
        let joint_spec = (ql.spec[i] * matched_w).max(0.0).sqrt();
        let val = best_cos * joint_spec;
        if let Some(buf) = out_tok_scores.as_deref_mut() {
            buf[i] = val;
        }
        tok_lex.push(val);
    }

    let mut lex_gate: f32 = 0.0;
    let mut lex_rank: f32 = 0.0;
    let mut n_strong_lex: u32 = 0;
    let mut best_lex: f32 = 0.0;
    if !tok_lex.is_empty() {
        tok_lex.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let best1 = tok_lex[0];
        best_lex = best1;
        let top2: f32 = if tok_lex.len() >= 2 {
            0.5 * (tok_lex[0] + tok_lex[1])
        } else {
            best1 * 0.75
        };
        // Two-regime trigger: >=2 corroborating domain tokens OR 1 ultra-specific rare entity
        let single_cut: f32 = if tok_lex.len() <= 2 { 0.65 } else { 0.74 };
        lex_gate = top2.max(best1 * (0.45 / single_cut));
        let mut strong_sum: f32 = 0.0;
        let mut n_strong: usize = 0;
        for &v in &tok_lex {
            if v >= 0.42 {
                strong_sum += v;
                n_strong += 1;
            }
        }
        n_strong_lex = n_strong as u32;
        lex_rank = if n_strong > 0 { strong_sum } else { top2 };
    }

    // 2. Deep semantic layer (catches paraphrases like "shade" <-> "colour", "pet" <-> "dog")
    let mut tok_sem: Vec<f32> = Vec::new();
    for i in 0..q_len {
        if qs.spec[i] < 0.25 || qs.norms[i] < sem_norm_floor * 0.60 {
            continue;
        }
        tok_sem.push(score_sem_token(
            unit,
            &qs.unit[i * dim..i * dim + dim],
            qs.spec[i],
        ));
    }
    if tok_sem.is_empty() {
        // Fallback to top-2 tokens by spec * norm
        let mut idx: Vec<usize> = (0..q_len).collect();
        idx.sort_by(|&a, &b| {
            let ka = qs.spec[a] * qs.norms[a];
            let kb = qs.spec[b] * qs.norms[b];
            kb.partial_cmp(&ka).unwrap_or(std::cmp::Ordering::Equal)
        });
        let take = 2.min(q_len);
        for &i in idx.iter().take(take) {
            tok_sem.push(score_sem_token(
                unit,
                &qs.unit[i * dim..i * dim + dim],
                qs.spec[i],
            ));
        }
    }
    tok_sem.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let s0 = tok_sem[0];
    let s_top2: f32 = if tok_sem.len() >= 2 {
        0.5 * (tok_sem[0] + tok_sem[1])
    } else {
        s0
    };
    let sem_score = 0.60 * s_top2 + 0.40 * s0;

    DualScore {
        lex_gate,
        lex_rank,
        sem_score,
        n_strong_lex,
        best_lex,
    }
}

/// Upstream: `gate.zig:194  pub fn scoreUnitDual`.
pub fn score_unit_dual(
    unit: &UnitGate,
    ql: &whitener::Transformed,
    qs: &whitener::Transformed,
    lex_norm_floor: f32,
    sem_norm_floor: f32,
) -> DualScore {
    score_unit_dual_detailed(unit, ql, qs, lex_norm_floor, sem_norm_floor, None)
}

fn score_sem_token(unit: &UnitGate, qv: &[f32], q_spec: f32) -> f32 {
    let dim = unit.dim;
    let mut best: f32 = -1.0;
    for p in 0..unit.n_sem {
        let c = quant::dot_f32(qv, &unit.sem_protos[p * dim..p * dim + dim]);
        let pw = (0.5 + 0.5 * unit.sem_weights[p]).clamp(0.5, 1.0);
        let v = c * pw;
        if v > best {
            best = v;
        }
    }
    let qw = (0.4 + 0.6 * q_spec).clamp(0.4, 1.0);
    best * qw
}

/// Upstream: `gate.zig:212  pub const ConflictMatch`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConflictMatch {
    pub parent_id: u32,
    pub lex_gate: f32,
    pub sem_score: f32,
    pub combined: f32,
}

/// Entity conflict detector: scores a new small fact against each active small fact's body prototypes only.
///
/// Upstream: `gate.zig:221  pub fn findConflictParents`.
pub fn find_conflict_parents(
    units: &[UnitView<'_>],
    ql: &whitener::Transformed,
    qs: &whitener::Transformed,
    lex_norm_floor: f32,
    sem_norm_floor: f32,
    max_out: usize,
) -> Vec<ConflictMatch> {
    let mut matches: Vec<ConflictMatch> = Vec::new();
    for u in units {
        if !u.gate.is_active() || !u.gate.is_small_fact || u.gate.is_standing || u.gate.is_digest {
            continue;
        }
        // Restrict lexical matching strictly to the unit's own body prototypes (excluding title/cue anchors)
        let mut body_only = u.gate.clone();
        body_only.n_lex = u.gate.body_lex_count();
        let sc = score_unit_dual(&body_only, ql, qs, lex_norm_floor, sem_norm_floor);
        // Require entity + semantic overlap above the unit's negative floor so shared generic verbs do not collide
        let sem_cut = 0.44f32.max(u.gate.neg_sem_max + 0.14);
        let overlap = (sc.lex_gate >= 0.56 && sc.sem_score >= sem_cut)
            || (sc.n_strong_lex >= 2
                && sc.lex_gate >= 0.50
                && sc.sem_score >= 0.40f32.max(u.gate.neg_sem_max + 0.12));
        if !overlap {
            continue;
        }
        let comb = sc.lex_gate + 0.8 * sc.sem_score;
        let existing = matches
            .iter()
            .position(|m| m.parent_id == u.parent_id);
        if let Some(mi) = existing {
            if comb > matches[mi].combined {
                matches[mi] = ConflictMatch {
                    parent_id: u.parent_id,
                    lex_gate: sc.lex_gate,
                    sem_score: sc.sem_score,
                    combined: comb,
                };
            }
        } else {
            matches.push(ConflictMatch {
                parent_id: u.parent_id,
                lex_gate: sc.lex_gate,
                sem_score: sc.sem_score,
                combined: comb,
            });
        }
    }
    matches.sort_by(|a, b| {
        b.combined
            .partial_cmp(&a.combined)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    matches.truncate(max_out);
    matches
}

/// Routes a query against all units (backward-compatible wrapper around `routeUnitsIndexed`).
///
/// Upstream: `gate.zig:279  pub fn routeUnits`.
#[allow(clippy::too_many_arguments)]
pub fn route_units(
    units: &[UnitView<'_>],
    bridges: &[BridgeEdge],
    ql: &whitener::Transformed,
    qs: &whitener::Transformed,
    lex_norm_floor: f32,
    sem_norm_floor: f32,
    cfg: RouteConfig,
) -> Vec<usize> {
    route_units_indexed(
        units,
        bridges,
        None,
        ql,
        qs,
        lex_norm_floor,
        sem_norm_floor,
        cfg,
    )
}

/// Routes a query: standing units, optional ClusterIndex shortlist, Hop-1 gate + coverage, Hop-2 digest/bridge.
///
/// Upstream: `gate.zig:294  pub fn routeUnitsIndexed`.
#[allow(clippy::too_many_arguments)]
pub fn route_units_indexed(
    units: &[UnitView<'_>],
    bridges: &[BridgeEdge],
    cluster_idx: Option<&ClusterIndex>,
    ql: &whitener::Transformed,
    qs: &whitener::Transformed,
    lex_norm_floor: f32,
    sem_norm_floor: f32,
    cfg: RouteConfig,
) -> Vec<usize> {
    if units.is_empty() {
        return Vec::new();
    }
    let q_len = ql.norms.len();

    struct Candidate {
        rank_key: f32,
        excess: f32,
        sem_score: f32,
        view_pos: usize,
        index: usize,
        parent_id: u32,
        n_tokens: u32,
        tok_scores: Vec<f32>,
        picked: bool,
    }

    let mut standing: Vec<usize> = Vec::new();
    for u in units {
        if u.gate.is_active() && u.gate.is_standing {
            standing.push(u.index);
        }
    }

    let mut shortlist_owned: Option<Vec<usize>> = None;
    if let Some(ci) = cluster_idx {
        if ci.is_ready() && units.len() >= 64 {
            let min_sl = 48usize.max(ci.members.len() / 6);
            shortlist_owned = Some(ci.shortlist(ql, qs, min_sl));
        }
    }

    let mut passed: Vec<Candidate> = Vec::new();

    let n_eval = if let Some(sl) = &shortlist_owned {
        sl.len()
    } else {
        units.len()
    };
    for ei in 0..n_eval {
        let pos = if let Some(sl) = &shortlist_owned {
            sl[ei]
        } else {
            ei
        };
        let u = units[pos];
        if !u.gate.is_active() || u.gate.is_standing || u.gate.is_digest {
            continue;
        }
        let mut tbuf = vec![0f32; q_len];
        let sc = score_unit_dual_detailed(
            u.gate,
            ql,
            qs,
            lex_norm_floor,
            sem_norm_floor,
            Some(&mut tbuf),
        );
        let t_sem = cfg.sem_floor.max(u.gate.neg_sem_max + cfg.sem_margin);
        // Single-token lexical hits on a document chunk must clear semantic corroboration (subword collisions)
        let single_sem_floor = 0.26f32.max(u.gate.neg_sem_max + 0.03);
        let lex_ok = if !u.gate.is_small_fact && sc.n_strong_lex <= 1 {
            (sc.lex_gate >= cfg.lex_floor) && (sc.sem_score >= single_sem_floor)
        } else {
            (sc.lex_gate >= cfg.lex_floor) && (sc.sem_score >= 0.22 || sc.lex_gate >= 0.68)
        };
        let sem_ok = (sc.sem_score >= t_sem) && (sc.lex_gate >= 0.28 || u.gate.is_small_fact);
        if lex_ok || sem_ok {
            let ex_lex: f32 = if lex_ok {
                sc.lex_gate - cfg.lex_floor
            } else {
                -1.0
            };
            let ex_sem: f32 = if sem_ok { sc.sem_score - t_sem } else { -1.0 };
            passed.push(Candidate {
                rank_key: sc.lex_rank + 1.2 * sc.sem_score,
                excess: ex_lex.max(ex_sem),
                sem_score: sc.sem_score,
                view_pos: pos,
                index: u.index,
                parent_id: u.parent_id,
                n_tokens: u.n_tokens,
                tok_scores: tbuf,
                picked: false,
            });
        }
    }

    if passed.is_empty() {
        return standing;
    }

    // Find top_rank for min_ratio filtering
    let mut top_rank: f32 = -1.0;
    for c in &passed {
        if c.rank_key > top_rank {
            top_rank = c.rank_key;
        }
    }

    #[derive(Clone, Copy)]
    struct SelItem {
        view_pos: usize,
        index: usize,
        parent_id: u32,
        n_tokens: u32,
    }
    let mut selected: Vec<SelItem> = Vec::new();

    // Greedy submodular coverage: first pick by `rank_key`, then reward uncovered query tokens
    let mut covered = vec![0f32; q_len];

    for step in 0..cfg.top_k {
        let mut best_i: Option<usize> = None;
        let mut best_gain: f32 = -1.0;
        let mut best_excess: f32 = -1.0;

        for (ci, cand) in passed.iter().enumerate() {
            if cand.picked {
                continue;
            }
            if cand.rank_key < top_rank * cfg.min_ratio {
                continue;
            }
            let parent_count = selected
                .iter()
                .filter(|s| s.parent_id == cand.parent_id)
                .count();
            if parent_count >= cfg.max_per_parent {
                continue;
            }

            let gain: f32 = if step == 0 {
                cand.rank_key
            } else {
                let mut marg_lex: f32 = 0.0;
                for t in 0..q_len {
                    let m = cand.tok_scores[t];
                    if m >= 0.42 {
                        marg_lex += (m - 0.65 * covered[t]).max(0.0);
                    }
                }
                // Blend marginal new coverage with small baseline rank tie-breaker
                marg_lex + 0.15 * cand.rank_key + 0.55 * cand.sem_score
            };

            if best_i.is_none()
                || gain > best_gain
                || (gain == best_gain && cand.excess > best_excess)
            {
                best_i = Some(ci);
                best_gain = gain;
                best_excess = cand.excess;
            }
        }

        let Some(chosen_ci) = best_i else {
            break;
        };
        passed[chosen_ci].picked = true;
        let (view_pos, index, parent_id, n_tokens, tok_scores) = {
            let c = &passed[chosen_ci];
            (
                c.view_pos,
                c.index,
                c.parent_id,
                c.n_tokens,
                c.tok_scores.clone(),
            )
        };
        selected.push(SelItem {
            view_pos,
            index,
            parent_id,
            n_tokens,
        });
        for t in 0..q_len {
            if tok_scores[t] > covered[t] {
                covered[t] = tok_scores[t];
            }
        }
    }

    // Hop-2A: collect the winning document's digest unit so it sits before its detail chunks
    let mut digests: Vec<usize> = Vec::new();
    if !selected.is_empty() {
        let seed_parent = selected[0].parent_id;
        for u in units {
            if !u.gate.is_active() || !u.gate.is_digest || u.parent_id != seed_parent {
                continue;
            }
            digests.push(u.index);
            break;
        }
    }

    // Hop-2B: only after a Hop-1 hit with room left, follow the top seed's strongest bridge
    if !selected.is_empty() && selected.len() < cfg.top_k && !bridges.is_empty() {
        let seed_pos = selected[0].view_pos;
        let mut best_edge: Option<BridgeEdge> = None;
        for e in bridges {
            if e.from != seed_pos {
                continue;
            }
            let tgt = units[e.to];
            if !tgt.gate.is_active() {
                continue;
            }
            let min_w = if e.same_parent {
                cfg.same_parent_bridge_min
            } else {
                cfg.cross_parent_bridge_min
            };
            if e.weight < min_w {
                continue;
            }
            // Skip if target already selected or parent cap reached
            let mut already = false;
            let mut pcount: usize = 0;
            for s in &selected {
                if s.view_pos == e.to {
                    already = true;
                    break;
                }
                if s.parent_id == tgt.parent_id {
                    pcount += 1;
                }
            }
            if already || pcount >= cfg.max_per_parent {
                continue;
            }
            best_edge = Some(*e);
            break; // edges are sorted descending by weight per `from`
        }
        if let Some(e) = best_edge {
            let tgt = units[e.to];
            selected.push(SelItem {
                view_pos: e.to,
                index: tgt.index,
                parent_id: tgt.parent_id,
                n_tokens: tgt.n_tokens,
            });
        }
    }

    // Place longer detail units earlier and shorter detail units closer to the user turn!
    selected.sort_by_key(|s| std::cmp::Reverse(s.n_tokens));

    // Output layout: standing policy units first, then cross-section digest index, then authoritative detail chunks.
    let mut out = Vec::with_capacity(standing.len() + digests.len() + selected.len());
    out.extend_from_slice(&standing);
    out.extend_from_slice(&digests);
    for s in &selected {
        out.push(s.index);
    }
    out
}

#[cfg(test)]
#[path = "gate_test.rs"]
mod gate_test;

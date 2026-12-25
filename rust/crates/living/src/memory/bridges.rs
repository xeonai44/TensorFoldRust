//! IDF-filtered associative bridge graph between memory units (Hop-2 spreading activation edges).
//!
//! Port of `zig/src/living/memory/bridges.zig`.

use super::gate::UnitView;
use super::quant;

/// Directed associative link between two memory units that share rare unique-body hidden-state prototypes.
///
/// Upstream: `bridges.zig:9  pub const BridgeEdge`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BridgeEdge {
    pub from: usize,
    pub to: usize,
    pub weight: f32,
    pub same_parent: bool,
}

/// IDF-filtered associative bridge graph over non-standing units: rare shared entities link, common terms do not.
///
/// Upstream: `bridges.zig:17  pub fn computeBridgeEdges`.
pub fn compute_bridge_edges(units: &[UnitView<'_>]) -> Vec<BridgeEdge> {
    let n = units.len();
    if n < 2 {
        return Vec::new();
    }

    // Pairwise accumulated bridge weights [n * n] (n is typically <= 256; symmetric accumulation).
    let mut pair_w = vec![0f32; n * n];
    let mut matched = vec![0f32; n];

    // For each unit i, check each rare unique-body lexical prototype against all other units j != i.
    for i in 0..n {
        let ui = units[i];
        if !ui.gate.is_active() || ui.gate.is_standing || ui.gate.is_digest {
            continue;
        }
        let dim = ui.gate.dim;
        let nb_i = ui.gate.body_lex_count();

        for pi in 0..nb_i {
            let wi = ui.gate.lex_weights[pi];
            if wi < 0.56 {
                continue; // only high-specificity rare entity tokens form bridges
            }
            let vi = &ui.gate.lex_protos[pi * dim..pi * dim + dim];

            for v in matched.iter_mut() {
                *v = 0.0;
            }
            let mut df: usize = 1; // unit i itself
            let mut same_p_df: usize = 1;

            for j in 0..n {
                if j == i {
                    continue;
                }
                let uj = units[j];
                if !uj.gate.is_active() || uj.gate.is_standing || uj.gate.is_digest {
                    continue;
                }
                let nb_j = uj.gate.body_lex_count();
                let mut best_cos: f32 = 0.0;
                let mut best_wj: f32 = 0.0;
                for pj in 0..nb_j {
                    let wj = uj.gate.lex_weights[pj];
                    if wj < 0.56 {
                        continue;
                    }
                    let c = quant::dot_f32(vi, &uj.gate.lex_protos[pj * dim..pj * dim + dim]);
                    if c > best_cos {
                        best_cos = c;
                        best_wj = wj;
                    }
                }
                if best_cos >= 0.87 {
                    matched[j] = best_cos * (wi * best_wj).sqrt();
                    df += 1;
                    if uj.parent_id == ui.parent_id {
                        same_p_df += 1;
                    }
                }
            }
            let _ = same_p_df;

            if df <= 1 {
                continue;
            }
            // Suppress boilerplate / document-wide terms appearing in too many chunks
            let max_df: usize = if n >= 6 { 3 } else { 2 };
            if df > max_df {
                continue;
            }
            let idf: f32 = 1.0 / (df as f32).sqrt();

            for j in 0..n {
                if matched[j] > 0.0 {
                    pair_w[i * n + j] += matched[j] * idf;
                }
            }
        }
    }

    // Keep same-parent edges (sections of one doc) and cross-parent edges only between two small facts.
    let mut edges: Vec<BridgeEdge> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let same_p = units[i].parent_id == units[j].parent_id;
            if !same_p
                && !(units[i].gate.is_small_fact && units[j].gate.is_small_fact)
            {
                continue;
            }
            let sym = 0.5 * (pair_w[i * n + j] + pair_w[j * n + i]);
            let min_w: f32 = if same_p { 0.45 } else { 0.95 };
            if sym >= min_w {
                edges.push(BridgeEdge {
                    from: i,
                    to: j,
                    weight: sym,
                    same_parent: same_p,
                });
            }
        }
    }

    // Sort by (from asc, weight desc) so looking up top bridge neighbors of a seed is O(deg).
    edges.sort_by(|a, b| {
        if a.from != b.from {
            a.from.cmp(&b.from)
        } else {
            b.weight
                .partial_cmp(&a.weight)
                .unwrap_or(std::cmp::Ordering::Equal)
        }
    });
    edges
}

//! Tests for the dual-layer neural gate: routing, coverage, bridges, conflicts and ClusterIndex recall.
//!
//! Port of `zig/src/living/memory/gate_test.zig`.

use super::{find_conflict_parents, route_units, route_units_indexed, RouteConfig, UnitGate, UnitView};
use crate::memory::bridges::compute_bridge_edges;
use crate::memory::cluster_index::{normalize_in_place, ClusterIndex};
use crate::memory::whitener;

fn tr(unit: Vec<f32>, norms: Vec<f32>, spec: Vec<f32>) -> whitener::Transformed {
    whitener::Transformed { unit, norms, spec }
}

fn gate_simple(
    dim: usize,
    lex: &[f32],
    lex_w: &[f32],
    sem: &[f32],
    sem_w: &[f32],
) -> UnitGate {
    UnitGate {
        dim,
        lex_protos: lex.to_vec(),
        lex_weights: lex_w.to_vec(),
        n_lex: lex.len() / dim,
        n_body_lex: lex.len() / dim,
        sem_protos: sem.to_vec(),
        sem_weights: sem_w.to_vec(),
        n_sem: sem.len() / dim,
        ..UnitGate::default()
    }
}

#[test]
fn gate_hits_matching_unit_rejects_orthogonal_query_enforces_parent_diversity() {
    let dim = 16;

    let mut lp0 = vec![0f32; dim];
    lp0[0] = 1.0;
    let mut lp2 = vec![0f32; dim];
    lp2[1] = 1.0;

    let mut g0 = gate_simple(dim, &lp0, &[0.9], &lp0, &[0.9]);
    g0.neg_sem_max = 0.1;
    g0.is_small_fact = true;
    let mut g2 = gate_simple(dim, &lp2, &[0.9], &lp2, &[0.9]);
    g2.neg_sem_max = 0.1;
    g2.is_small_fact = false;

    let views = [
        UnitView { index: 0, parent_id: 10, n_tokens: 20, gate: &g0 },
        UnitView { index: 1, parent_id: 20, n_tokens: 100, gate: &g2 },
    ];

    let mut q_hit_u = vec![0f32; 2 * dim];
    q_hit_u[0] = 1.0;
    q_hit_u[dim ] = 1.0;
    let tr_hit = tr(q_hit_u, vec![2.0, 2.0], vec![0.9, 0.9]);
    let active = route_units(&views, &[], &tr_hit, &tr_hit, 1.0, 1.0, RouteConfig::default());
    assert_eq!(active, vec![0]);

    let mut q_miss_u = vec![0f32; 2 * dim];
    q_miss_u[5] = 1.0;
    q_miss_u[dim + 6] = 1.0;
    let tr_miss = tr(q_miss_u, vec![2.0, 2.0], vec![0.9, 0.9]);
    let none = route_units(&views, &[], &tr_miss, &tr_miss, 1.0, 1.0, RouteConfig::default());
    assert_eq!(none.len(), 0);
}

#[test]
fn gate_submodular_coverage_picks_complementary_section_over_redundant_duplicate() {
    let dim = 16;

    // Query dims: 0 Halcyon-8, 1 Halcyon-7, 2 payload; unit 0 = 0+2, unit 1 = 0+2 (lower), unit 2 = 1+2
    let mut p0 = vec![0f32; 2 * dim];
    p0[0] = 1.0;
    p0[dim + 2] = 1.0;
    let mut p1 = vec![0f32; 2 * dim];
    p1[0] = 0.98;
    p1[3] = (1.0f32 - 0.98 * 0.98).sqrt();
    p1[dim + 2] = 0.98;
    p1[dim + 4] = (1.0f32 - 0.98 * 0.98).sqrt();
    let mut p2 = vec![0f32; 2 * dim];
    p2[1] = 0.95;
    p2[5] = (1.0f32 - 0.95 * 0.95).sqrt();
    p2[dim + 2] = 0.90;
    p2[dim + 6] = (1.0f32 - 0.90 * 0.90).sqrt();

    let g0 = gate_simple(dim, &p0, &[0.9, 0.9], &p0, &[0.9, 0.9]);
    let g1 = gate_simple(dim, &p1, &[0.9, 0.9], &p1, &[0.9, 0.9]);
    let g2 = gate_simple(dim, &p2, &[0.85, 0.85], &p2, &[0.85, 0.85]);

    let views = [
        UnitView { index: 0, parent_id: 1, n_tokens: 120, gate: &g0 },
        UnitView { index: 1, parent_id: 1, n_tokens: 110, gate: &g1 },
        UnitView { index: 2, parent_id: 1, n_tokens: 100, gate: &g2 },
    ];

    let mut qu = vec![0f32; 3 * dim];
    qu[0] = 1.0;
    qu[dim + 1] = 1.0;
    qu[2 * dim + 2] = 1.0;
    let tr = tr(qu, vec![2.0, 2.0, 2.0], vec![0.9, 0.9, 0.9]);

    // With top_k=2, submodular coverage MUST pick Unit 0 AND Unit 2 (skipping redundant Unit 1)!
    let picked = route_units(
        &views,
        &[],
        &tr,
        &tr,
        1.0,
        1.0,
        RouteConfig { top_k: 2, max_per_parent: 2, ..RouteConfig::default() },
    );
    assert_eq!(picked, vec![0, 2]);
}

#[test]
fn gate_2_hop_associative_bridge_links_rare_shared_entity_without_drift_on_unrelated_queries() {
    let dim = 16;

    // Unit 0: dims 0 (Windtunnel-9) + 1 (Rotherham); unit 1: dims 1 + 2 (wing spars); unit 2: dim 3
    let mut p0 = vec![0f32; 2 * dim];
    p0[0] = 1.0;
    p0[dim + 1] = 1.0;
    let mut p1 = vec![0f32; 2 * dim];
    p1[1] = 1.0;
    p1[dim + 2] = 1.0;
    let mut p2 = vec![0f32; dim];
    p2[3] = 1.0;

    let g0 = gate_simple(dim, &p0, &[0.9, 0.85], &p0, &[0.9, 0.85]);
    let g1 = gate_simple(dim, &p1, &[0.85, 0.9], &p1, &[0.85, 0.9]);
    let g2 = gate_simple(dim, &p2, &[0.9], &p2, &[0.9]);

    let views = [
        UnitView { index: 0, parent_id: 6, n_tokens: 200, gate: &g0 },
        UnitView { index: 1, parent_id: 6, n_tokens: 180, gate: &g1 },
        UnitView { index: 2, parent_id: 6, n_tokens: 150, gate: &g2 },
    ];

    let bridges = compute_bridge_edges(&views);
    assert!(bridges.len() >= 2);

    // Query mentions ONLY dim0 (Windtunnel-9) — never mentions Rotherham (dim1) or wing spars (dim2)!
    let mut q_wt = vec![0f32; 2 * dim];
    q_wt[0] = 1.0;
    q_wt[dim ] = 1.0;
    let tr_wt = tr(q_wt, vec![2.0, 2.0], vec![0.9, 0.9]);
    let picked = route_units(&views, &bridges, &tr_wt, &tr_wt, 1.0, 1.0, RouteConfig::default());
    // Hop-1 picks Unit 0 (Windtunnel-9); Hop-2 bridge follows Rotherham -> activates Unit 1 too!
    assert_eq!(picked, vec![0, 1]);

    // Unrelated query (dim 9) -> STILL zero hits (zero drift!)
    let mut q_unrel = vec![0f32; 2 * dim];
    q_unrel[9] = 1.0;
    q_unrel[dim + 10] = 1.0;
    let tr_unrel = tr(q_unrel, vec![2.0, 2.0], vec![0.9, 0.9]);
    let none = route_units(&views, &bridges, &tr_unrel, &tr_unrel, 1.0, 1.0, RouteConfig::default());
    assert_eq!(none.len(), 0);
}

#[test]
fn gate_v6_single_token_subword_veto_blocks_low_semantic_collision_and_skips_superseded_units() {
    let dim = 16;

    // Document chunk with lexical vector on dim 0 ("Loombook"), semantic vector on dim 1 (aerospace software)
    let mut lp = vec![0f32; dim];
    lp[0] = 1.0;
    let mut sp = vec![0f32; dim];
    sp[1] = 1.0;

    let mut g_doc = gate_simple(dim, &lp, &[0.95], &sp, &[0.90]);
    g_doc.neg_sem_max = 0.15;
    g_doc.is_small_fact = false;

    // Superseded small fact on dim 2 (old belief: "Barnaby") vs active new belief on dim 2 ("Biscuit")
    let mut p_dog = vec![0f32; dim];
    p_dog[2] = 1.0;
    let mut g_old = gate_simple(dim, &p_dog, &[0.9], &p_dog, &[0.9]);
    g_old.is_small_fact = true;
    g_old.superseded_by = 99;
    let mut g_new = gate_simple(dim, &p_dog, &[0.9], &p_dog, &[0.9]);
    g_new.is_small_fact = true;
    g_new.superseded_by = 0;

    let views = [
        UnitView { index: 0, parent_id: 6, n_tokens: 250, gate: &g_doc },
        UnitView { index: 1, parent_id: 2, n_tokens: 15, gate: &g_old },
        UnitView { index: 2, parent_id: 99, n_tokens: 15, gate: &g_new },
    ];

    // 1. Single-token lexical hit on dim 0 ("loom") with orthogonal semantics (dim 8: weaving) -> MUST NOT FIRE!
    let mut ql_loom = vec![0f32; 2 * dim];
    ql_loom[0] = 0.96; // "loom" matches "Loombook"
    ql_loom[dim + 7] = 1.0; // "warp" orthogonal
    let mut qs_loom = vec![0f32; 2 * dim];
    qs_loom[8] = 1.0;
    qs_loom[dim + 9] = 1.0;
    let tr_ql = tr(ql_loom, vec![2.0, 2.0], vec![0.9, 0.9]);
    let tr_qs = tr(qs_loom, vec![2.0, 2.0], vec![0.9, 0.9]);
    let hit_loom = route_units(&views, &[], &tr_ql, &tr_qs, 1.0, 1.0, RouteConfig::default());
    assert_eq!(hit_loom.len(), 0);

    // 2. Query on dim 2 ("dog") -> MUST pick ONLY active unit 2 (pid=99), NEVER superseded unit 1 (pid=2)!
    let mut q_dog = vec![0f32; 2 * dim];
    q_dog[2] = 1.0;
    q_dog[dim + 2] = 1.0;
    let tr_dog = tr(q_dog, vec![2.0, 2.0], vec![0.9, 0.9]);
    let hit_dog = route_units(&views, &[], &tr_dog, &tr_dog, 1.0, 1.0, RouteConfig::default());
    assert_eq!(hit_dog, vec![2]);

    // 3. Entity conflict detector finds active pid=99 (and NOT superseded pid=2)!
    let conflicts = find_conflict_parents(&views, &tr_dog, &tr_dog, 1.0, 1.0, 4);
    assert_eq!(conflicts.len(), 1);
    assert_eq!(conflicts[0].parent_id, 99);
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn normal(&mut self) -> f32 {
        let u1 = (((self.next() >> 11) + 1) as f64) / ((1u64 << 53) as f64);
        let u2 = ((self.next() >> 11) as f64) / ((1u64 << 53) as f64);
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

#[test]
fn gate_v6_2_level_cluster_index_scales_to_2048_units_with_exact_target_recall() {
    let dim = 32;
    let n_units: usize = 2048;

    let mut rng = Rng(0x5eed1234);
    let mut gates: Vec<UnitGate> = Vec::with_capacity(n_units);
    for i in 0..n_units {
        let mut lp = vec![0f32; dim];
        let mut sp = vec![0f32; dim];
        for d in 0..dim {
            lp[d] = rng.normal();
            sp[d] = rng.normal();
        }
        // Plant a crisp rare needle at unit #1337 on dimensions 0 and 1
        if i == 1337 {
            for v in lp.iter_mut() {
                *v = 0.0;
            }
            for v in sp.iter_mut() {
                *v = 0.0;
            }
            lp[0] = 1.0;
            sp[1] = 1.0;
        } else {
            // Keep distractors away from the exact planted needle axis
            lp[0] *= 0.05;
            sp[1] *= 0.05;
            normalize_in_place(&mut lp);
            normalize_in_place(&mut sp);
        }
        let mut g = gate_simple(dim, &lp, &[0.9], &sp, &[0.9]);
        g.neg_sem_max = 0.25;
        g.is_small_fact = true;
        g.compute_summaries();
        gates.push(g);
    }
    let views: Vec<UnitView<'_>> = gates
        .iter()
        .enumerate()
        .map(|(i, g)| UnitView {
            index: i,
            parent_id: (i + 1) as u32,
            n_tokens: 20,
            gate: g,
        })
        .collect();

    let mut idx = ClusterIndex::default();
    idx.rebuild(&views, dim);
    assert!(idx.is_ready());
    assert!(idx.n_clusters >= 16);

    let mut ql_u = vec![0f32; 2 * dim];
    ql_u[0] = 1.0;
    ql_u[dim ] = 1.0;
    let mut qs_u = vec![0f32; 2 * dim];
    qs_u[1] = 1.0;
    qs_u[dim + 1] = 1.0;
    let tr_l = tr(ql_u, vec![2.0, 2.0], vec![0.9, 0.9]);
    let tr_s = tr(qs_u, vec![2.0, 2.0], vec![0.9, 0.9]);

    let active = route_units_indexed(
        &views,
        &[],
        Some(&idx),
        &tr_l,
        &tr_s,
        1.0,
        1.0,
        RouteConfig::default(),
    );
    let found = active.contains(&1337);
    assert!(found);
}

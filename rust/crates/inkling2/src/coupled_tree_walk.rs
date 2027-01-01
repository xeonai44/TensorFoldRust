//! Host walk for the Gumbel-coupled DFlash2 draft tree: the per-row posterior
//! and the fixed-budget tree track the exact target Gumbel-Max winner and
//! top-p filter.
//!
//! Upstream: `zig/src/families/inkling2/dflash2_tree_gumbel_test.zig:186`
//! ("df2 tree: coupledRowProbs and buildCoupledTree track exact target
//! Gumbel-Max winner and top_p filter"). Only the already-ported host
//! planners (`crate::dflash2_tree::{GumbelCtx, Calib, key_base, gumbel_noise,
//! coupled_row_probs, build_coupled_tree, build_meta}`) are exercised; no
//! device, shader source or runtime is involved.

use crate::dflash2_tree::{
    Calib, GumbelCtx, MAX_K, build_coupled_tree, build_meta, coupled_row_probs, gumbel_noise,
    key_base,
};

/// Mirrors `dflash2_tree_gumbel_test.zig:186`: coupledRowProbs and
/// buildCoupledTree track the exact target Gumbel-Max winner and top_p filter.
#[test]
fn coupled_row_probs_and_build_coupled_tree_track_the_gumbel_max_winner_and_top_p_filter() {
    let slots: usize = 7;
    let k: usize = 4;
    let ustride: usize = 32;
    let mut cands = vec![0u32; slots * ustride];
    let mut probs = vec![0f32; slots * k * k];
    for pos in 0..slots {
        for ci in 0..k {
            cands[pos * ustride + ci] = (500 + pos * 31 + ci * 7) as u32;
        }
        for pi in 0..k {
            let base = (pos * k + pi) * k;
            probs[base..base + 4].copy_from_slice(&[0.50, 0.30, 0.185, 0.015]);
        }
    }
    let gctx = GumbelCtx {
        seed: 42,
        pos0: 100,
        inv_t: 1.0,
        top_p: 0.95,
        min_log: f64::NEG_INFINITY,
        top_k: 0,
        alpha: 1.0,
    };

    let mut saw_non_greedy_win = false;
    for pos in 0..slots {
        let kb = key_base(gctx.seed, gctx.pos0 + pos as u32);
        let mut g_row = [0f64; 4];
        for (ci, g) in g_row.iter_mut().enumerate() {
            *g = gumbel_noise(kb, cands[pos * ustride + ci]);
        }
        let mut out_p = [0f32; MAX_K];
        coupled_row_probs(
            gctx,
            &cands[pos * ustride..][..k],
            &probs[pos * k * k..][..k],
            &g_row,
            k,
            200_000,
            &mut out_p,
        );
        assert_eq!(0.0f32, out_p[3]);

        let mut best_i: usize = 0;
        let mut best_s = f64::NEG_INFINITY;
        for ci in 0..3 {
            let s = f64::from(probs[pos * k * k + ci]).ln() + g_row[ci];
            if s > best_s {
                best_s = s;
                best_i = ci;
            }
        }
        if best_i != 0 {
            saw_non_greedy_win = true;
        }
        for ci in 0..3 {
            if ci != best_i {
                assert!(out_p[best_i] >= out_p[ci]);
            }
        }
    }
    assert!(saw_non_greedy_win);

    let cal = Calib::init(0.85);
    let built = build_coupled_tree(gctx, &cands, &probs, &cal, slots, k, ustride, 7, 200_000);
    assert!(built.len >= 1 && built.len <= 7);
    let kb0 = key_base(gctx.seed, gctx.pos0);
    let mut win0: usize = 0;
    let mut best0 = f64::NEG_INFINITY;
    for ci in 0..3 {
        let s = f64::from(probs[ci]).ln() + gumbel_noise(kb0, cands[ci]);
        if s > best0 {
            best0 = s;
            win0 = ci;
        }
    }
    assert_eq!(cands[win0], built.tokens[0]);
    assert_eq!(-1, built.parents[0]);
    let mut row_parents = [0i32; 8];
    row_parents[0] = -1;
    for i in 0..built.len {
        row_parents[i + 1] = if built.parents[i] < 0 {
            0
        } else {
            built.parents[i] + 1
        };
    }
    let _ = build_meta(&row_parents[..built.len + 1], 100).unwrap();
}

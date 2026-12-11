//! Keyed Gumbel-coupled sampled tree construction and tree metadata helpers.
//!
//! Port of `zig/src/families/inkling2/dflash2_tree_coupled.zig` (422 lines).

use crate::dflash2_tree::{
    BuiltTree, COUPLED_TOP_P_SLACK, Calib, GumbelCtx, HeapEntry, MAX_CHILDREN, MAX_K, MAX_SLOTS,
    MAX_WIDTH, MIN_COUPLED_BRANCH_SCORE, TreeSeg, gumbel_noise, heap_pop, heap_push, key_base,
};

/// The tree metadata refusals (the upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeError {
    InvalidInklingTree,
    InvalidInklingTreePath,
}

impl std::fmt::Display for TreeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            TreeError::InvalidInklingTree => "InvalidInklingTree",
            TreeError::InvalidInklingTreePath => "InvalidInklingTreePath",
        })
    }
}

impl std::error::Error for TreeError {}

/// The keyed Gumbel-coupled posterior over top-k candidates for one parent
/// row at depth `pos` (dflash2_tree_coupled.zig:22 coupledRowProbs).
pub fn coupled_row_probs(
    gctx: GumbelCtx,
    cands_row: &[u32],
    probs_row: &[f32],
    gumbel_row: &[f64],
    k: usize,
    vocab: u32,
    out_probs: &mut [f32; MAX_K],
) {
    *out_probs = [0.0; MAX_K];
    let kk = k.min(MAX_K);
    if kk == 0 {
        return;
    }
    #[derive(Clone, Copy)]
    struct Entry {
        idx: u8,
        tok: u32,
        l: f64,
        z: f64,
        raw_q: f32,
    }
    let blank = Entry {
        idx: 0,
        tok: 0,
        l: 0.0,
        z: 0.0,
        raw_q: 0.0,
    };
    let mut entries = [blank; MAX_K];
    let mut n = 0usize;
    for i in 0..kk {
        let q = probs_row[i];
        if q.is_nan() || q <= 0.0 || !q.is_finite() {
            continue;
        }
        let tok = cands_row[i];
        if tok >= vocab || entries[..n].iter().any(|e| e.tok == tok) {
            continue;
        }
        let l = f64::from(q).ln();
        let z = l * gctx.inv_t;
        if !l.is_finite() || !z.is_finite() {
            continue;
        }
        entries[n] = Entry {
            idx: i as u8,
            tok,
            l,
            z,
            raw_q: q,
        };
        n += 1;
    }
    if n == 0 {
        return;
    }
    for i in 1..n {
        let cur = entries[i];
        let mut j = i;
        while j > 0 {
            let prev = entries[j - 1];
            let better = cur.z > prev.z || (cur.z == prev.z && cur.tok < prev.tok);
            if !better {
                break;
            }
            entries[j] = prev;
            j -= 1;
        }
        entries[j] = cur;
    }

    let mut keep = n;
    if gctx.top_k > 0 && (gctx.top_k as usize) < keep {
        keep = gctx.top_k as usize;
    }
    let eff_top_p = if gctx.top_p > 0.0 && gctx.top_p < 1.0 {
        (gctx.top_p + COUPLED_TOP_P_SLACK).min(1.0)
    } else {
        gctx.top_p
    };
    if eff_top_p > 0.0 && eff_top_p < 1.0 {
        let mut w = [0f64; MAX_K];
        let mut total = 0f64;
        for (j, slot) in w.iter_mut().take(keep).enumerate() {
            *slot = (entries[j].z - entries[0].z).exp();
            total += *slot;
        }
        if total > 0.0 && total.is_finite() {
            let mut cum = 0f64;
            let mut below = 0usize;
            for v in w.iter().take(keep) {
                cum += v / total;
                if cum < eff_top_p {
                    below += 1;
                }
            }
            keep = keep.min(below + 1);
        }
    }
    if gctx.min_log.is_finite() {
        let fl = entries[0].z + gctx.min_log;
        let mut m = 0usize;
        for e in entries.iter().take(keep) {
            if e.z >= fl {
                m += 1;
            } else {
                break;
            }
        }
        keep = 1.max(m);
    }

    if keep == 1 {
        out_probs[entries[0].idx as usize] = entries[0].raw_q.min(0.995);
        return;
    }
    let t_scale = 1.0 / gctx.inv_t.max(1e-6);
    let mut scores = [0f64; MAX_K];
    let mut max_s = f64::NEG_INFINITY;
    for j in 0..keep {
        let s = entries[j].l + gctx.alpha * t_scale * gumbel_row[entries[j].idx as usize];
        scores[j] = s;
        if s > max_s {
            max_s = s;
        }
    }
    let mut mass = 0f64;
    let mut post = [0f64; MAX_K];
    for j in 0..keep {
        post[j] = if scores[j].is_finite() && max_s.is_finite() {
            (scores[j] - max_s).exp()
        } else {
            0.0
        };
        mass += post[j];
    }
    if mass > 0.0 && mass.is_finite() {
        for j in 0..keep {
            let p = (post[j] / mass).min(0.995);
            out_probs[entries[j].idx as usize] = p as f32;
        }
    } else {
        out_probs[entries[0].idx as usize] = entries[0].raw_q.min(0.995);
    }
}

/// The keyed Gumbel-coupled confidence of `picked` among the top-32 unary
/// logits at depth `pos` (dflash2_tree_coupled.zig:129 coupledUnaryConf).
#[allow(clippy::too_many_arguments)]
pub fn coupled_unary_conf(
    gctx: GumbelCtx,
    pos: usize,
    uv: &[f32],
    ids: &[u32],
    softcap: f32,
    vocab: u32,
    picked: u32,
) -> f32 {
    #[derive(Clone, Copy)]
    struct Entry {
        tok: u32,
        sc: f64,
        z: f64,
    }
    let blank = Entry {
        tok: 0,
        sc: 0.0,
        z: 0.0,
    };
    let mut entries = [blank; 32];
    let mut n = 0usize;
    let lim = 32.min(uv.len()).min(ids.len());
    for i in 0..lim {
        let tok = ids[i];
        if tok >= vocab {
            continue;
        }
        let raw = f64::from(uv[i]);
        if !raw.is_finite() {
            continue;
        }
        let sc = if softcap > 0.0 {
            f64::from(softcap) * (raw / f64::from(softcap)).tanh()
        } else {
            raw
        };
        let z = sc * gctx.inv_t;
        if !z.is_finite() || entries[..n].iter().any(|e| e.tok == tok) {
            continue;
        }
        entries[n] = Entry { tok, sc, z };
        n += 1;
    }
    if n == 0 {
        return 0.0;
    }
    for i in 1..n {
        let cur = entries[i];
        let mut j = i;
        while j > 0 {
            let prev = entries[j - 1];
            let better = cur.z > prev.z || (cur.z == prev.z && cur.tok < prev.tok);
            if !better {
                break;
            }
            entries[j] = prev;
            j -= 1;
        }
        entries[j] = cur;
    }
    let mut keep = n;
    if gctx.top_k > 0 && (gctx.top_k as usize) < keep {
        keep = gctx.top_k as usize;
    }
    let eff_top_p = if gctx.top_p > 0.0 && gctx.top_p < 1.0 {
        (gctx.top_p + COUPLED_TOP_P_SLACK).min(1.0)
    } else {
        gctx.top_p
    };
    if eff_top_p > 0.0 && eff_top_p < 1.0 {
        let mut w = [0f64; 32];
        let mut total = 0f64;
        for (j, slot) in w.iter_mut().take(keep).enumerate() {
            *slot = (entries[j].z - entries[0].z).exp();
            total += *slot;
        }
        if total > 0.0 && total.is_finite() {
            let mut cum = 0f64;
            let mut below = 0usize;
            for v in w.iter().take(keep) {
                cum += v / total;
                if cum < eff_top_p {
                    below += 1;
                }
            }
            keep = keep.min(below + 1);
        }
    }
    if gctx.min_log.is_finite() {
        let fl = entries[0].z + gctx.min_log;
        let mut m = 0usize;
        for e in entries.iter().take(keep) {
            if e.z >= fl {
                m += 1;
            } else {
                break;
            }
        }
        keep = 1.max(m);
    }
    let kb = key_base(gctx.seed, gctx.pos0 + pos as u32);
    let t_scale = 1.0 / gctx.inv_t.max(1e-6);
    let mut scores = [0f64; 32];
    let mut max_s = f64::NEG_INFINITY;
    for j in 0..keep {
        let s = entries[j].sc + gctx.alpha * t_scale * gumbel_noise(kb, entries[j].tok);
        scores[j] = s;
        if s > max_s {
            max_s = s;
        }
    }
    let mut mass = 0f64;
    let mut mine = 0f64;
    for j in 0..keep {
        let ex = if scores[j].is_finite() && max_s.is_finite() {
            (scores[j] - max_s).exp()
        } else {
            0.0
        };
        mass += ex;
        if entries[j].tok == picked {
            mine = ex;
        }
    }
    if mass > 0.0 && mass.is_finite() {
        (mine / mass) as f32
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_parent_coupled(
    h: &mut [HeapEntry; MAX_CHILDREN * MAX_WIDTH],
    sz: &mut usize,
    gctx: GumbelCtx,
    gumbel_row: &[f64],
    cs: &[u32],
    ps: &[f32],
    cal: &Calib,
    kk: usize,
    us: usize,
    vcb: u32,
    parent: i32,
    pos: usize,
    pred_i: usize,
    path_score: f64,
    min_score: f64,
) {
    if kk == 0 {
        return;
    }
    let p_off = (pos * kk + pred_i) * kk;
    let c_off = pos * us;
    let mut row_q = [0f32; MAX_K];
    coupled_row_probs(
        gctx,
        &cs[c_off..][..kk],
        &ps[p_off..][..kk],
        gumbel_row,
        kk,
        vcb,
        &mut row_q,
    );

    let mut taken: u16 = 0;
    let mut placed_toks = [0u32; MAX_CHILDREN];
    let mut placed_n = 0usize;
    let mut left: f64 = 1.0;
    let mut bound = path_score;
    let ch_lim = MAX_CHILDREN.min(kk);
    while placed_n < ch_lim {
        let mut picked: Option<usize> = None;
        let mut best_q: f32 = 0.0;
        for i in 0..kk {
            if taken & (1u16 << i) != 0 {
                continue;
            }
            let q = row_q[i];
            if q.is_nan() || q <= 0.0 || !q.is_finite() {
                continue;
            }
            let tok = cs[c_off + i];
            if tok >= vcb {
                continue;
            }
            if picked.is_none() || q > best_q {
                picked = Some(i);
                best_q = q;
            }
        }
        let Some(idx) = picked else { break };
        taken |= 1u16 << idx;
        let tok = cs[c_off + idx];
        if placed_toks[..placed_n].contains(&tok) {
            continue;
        }
        placed_toks[placed_n] = tok;
        placed_n += 1;
        let own = f64::from(cal.est_prob(best_q, pos)).min(left.max(0.0));
        left = (left - own).max(0.0);
        bound = bound.min(path_score * own);
        if bound < min_score {
            break;
        }
        heap_push(
            h,
            sz,
            HeapEntry {
                score: bound,
                parent,
                pos: pos as u8,
                idx: idx as u8,
                tok,
                q: best_q,
            },
        );
    }
}

/// The best-first fixed-budget draft tree coupled to the target verifier's
/// keyed Gumbel-Max race (dflash2_tree_coupled.zig:286 buildCoupledTree).
#[allow(clippy::too_many_arguments)]
pub fn build_coupled_tree(
    gctx: GumbelCtx,
    cands: &[u32],
    probs: &[f32],
    calib: &Calib,
    slots: usize,
    k: usize,
    ustride: usize,
    want_drafts: usize,
    vocab: u32,
) -> BuiltTree {
    let mut out = BuiltTree::default();
    let limit = want_drafts.min(MAX_WIDTH - 1);
    let r_lim = slots.min(MAX_SLOTS);
    let k_lim = k.min(MAX_K);
    if limit == 0 || r_lim == 0 || k_lim == 0 {
        return out;
    }
    let mut gumbel = [[0f64; MAX_K]; MAX_SLOTS];
    for (pos, row) in gumbel.iter_mut().take(r_lim).enumerate() {
        let kb = key_base(gctx.seed, gctx.pos0 + pos as u32);
        let c_off = pos * ustride;
        for (s, slot) in row.iter_mut().take(k_lim).enumerate() {
            let tok = cands[c_off + s];
            *slot = if tok < vocab {
                gumbel_noise(kb, tok)
            } else {
                f64::NEG_INFINITY
            };
        }
    }
    let mut heap = [HeapEntry::default(); MAX_CHILDREN * MAX_WIDTH];
    let mut h_size = 0usize;
    expand_parent_coupled(
        &mut heap,
        &mut h_size,
        gctx,
        &gumbel[0][..k_lim],
        cands,
        probs,
        calib,
        k_lim,
        ustride,
        vocab,
        -1,
        0,
        0,
        1.0,
        0.0,
    );
    while h_size > 0 && out.len < limit {
        let top = heap_pop(&mut heap, &mut h_size);
        if out.len > 0 && top.score < MIN_COUPLED_BRANCH_SCORE {
            break;
        }
        let d = out.len;
        out.tokens[d] = top.tok;
        out.parents[d] = top.parent;
        out.depths[d] = top.pos;
        out.node_q[d] = top.q;
        out.node_p[d] = top.score;
        out.len += 1;
        if top.pos as usize + 1 < r_lim {
            let next_pos = top.pos as usize + 1;
            expand_parent_coupled(
                &mut heap,
                &mut h_size,
                gctx,
                &gumbel[next_pos][..k_lim],
                cands,
                probs,
                calib,
                k_lim,
                ustride,
                vocab,
                d as i32,
                next_pos,
                top.idx as usize,
                top.score,
                MIN_COUPLED_BRANCH_SCORE,
            );
        }
    }
    out
}

/// The target verify tree geometry derived from row parents
/// (dflash2_tree_coupled.zig:335 TreeMeta).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeMeta {
    pub rows: u32,
    pub base_pos: u32,
    pub max_depth: u32,
    pub depths: [u32; MAX_WIDTH],
    pub anc_mask: [u32; MAX_WIDTH],
    pub anc_row: [[u8; MAX_WIDTH]; MAX_WIDTH],
    pub conv_taps: [[u32; 4]; MAX_WIDTH],
}

impl Default for TreeMeta {
    fn default() -> Self {
        TreeMeta {
            rows: 0,
            base_pos: 0,
            max_depth: 0,
            depths: [0; MAX_WIDTH],
            anc_mask: [0; MAX_WIDTH],
            anc_row: [[0; MAX_WIDTH]; MAX_WIDTH],
            conv_taps: [[0, 1, 2, 3]; MAX_WIDTH],
        }
    }
}

impl TreeMeta {
    /// The segment record for the rows starting at `row0`
    /// (dflash2_tree_coupled.zig:344 toSeg).
    pub fn to_seg(&self, row0: u32) -> TreeSeg {
        TreeSeg {
            row0,
            rows: self.rows,
            base_pos: self.base_pos,
            depths: self.depths,
            conv_taps: self.conv_taps,
            anc_row: self.anc_row,
            ..TreeSeg::default()
        }
    }
}

/// A straight chain's metadata (dflash2_tree_coupled.zig:356 linearMeta).
///
/// # Panics
/// Zero rows or more than the width.
pub fn linear_meta(rows: u32, base_pos: u32) -> TreeMeta {
    assert!(rows > 0 && rows as usize <= MAX_WIDTH);
    let mut m = TreeMeta {
        rows,
        base_pos,
        max_depth: rows - 1,
        ..TreeMeta::default()
    };
    for r in 0..rows as usize {
        let ru = r as u32;
        m.depths[r] = ru;
        m.anc_mask[r] = (1u32 << (r + 1)) - 1;
        for (d, slot) in m.anc_row[r][..=r].iter_mut().enumerate() {
            *slot = d as u8;
        }
        m.conv_taps[r] = [ru, ru + 1, ru + 2, ru + 3];
    }
    m
}

/// The metadata from a tree's row parents, row 0 the root
/// (dflash2_tree_coupled.zig:369 buildMeta).
///
/// # Errors
/// [`TreeError::InvalidInklingTree`] for an empty or too-wide list, a root
/// that is not row 0, a parent not before its child, or a depth past the
/// width.
pub fn build_meta(parents: &[i32], base_pos: u32) -> Result<TreeMeta, TreeError> {
    if parents.is_empty() || parents.len() > MAX_WIDTH {
        return Err(TreeError::InvalidInklingTree);
    }
    if parents[0] != -1 {
        return Err(TreeError::InvalidInklingTree);
    }
    let mut m = TreeMeta {
        rows: parents.len() as u32,
        base_pos,
        ..TreeMeta::default()
    };
    m.depths[0] = 0;
    m.anc_mask[0] = 1;
    m.anc_row[0][0] = 0;
    m.conv_taps[0] = [0, 1, 2, 3];
    for r in 1..parents.len() {
        let p = parents[r];
        if p < 0 || p >= r as i32 {
            return Err(TreeError::InvalidInklingTree);
        }
        let pu = p as usize;
        let dep = m.depths[pu] + 1;
        if dep as usize >= MAX_WIDTH {
            return Err(TreeError::InvalidInklingTree);
        }
        m.depths[r] = dep;
        m.max_depth = m.max_depth.max(dep);
        m.anc_mask[r] = m.anc_mask[pu] | (1u32 << r);
        let ancestors = m.anc_row[pu];
        m.anc_row[r][..dep as usize].copy_from_slice(&ancestors[..dep as usize]);
        m.anc_row[r][dep as usize] = r as u8;
        let taps = m.conv_taps[pu];
        m.conv_taps[r] = [taps[1], taps[2], taps[3], 3 + r as u32];
    }
    Ok(m)
}

/// One root-to-leaf row path must be strictly increasing and follow the parents
/// (dflash2_tree_coupled.zig:393 validatePath).
///
/// # Errors
/// [`TreeError::InvalidInklingTreePath`] for an empty path, a bad root, or a
/// row that is not the previous row's child.
pub fn validate_path(parents: &[i32], path: &[u32]) -> Result<(), TreeError> {
    if path.is_empty() || path.len() > parents.len() || path[0] != 0 {
        return Err(TreeError::InvalidInklingTreePath);
    }
    for i in 1..path.len() {
        let r = path[i] as usize;
        let prev = path[i - 1];
        if r as u32 <= prev || r >= parents.len() {
            return Err(TreeError::InvalidInklingTreePath);
        }
        if parents[r] != prev as i32 {
            return Err(TreeError::InvalidInklingTreePath);
        }
    }
    Ok(())
}

/// Whether the path is the rows in order (dflash2_tree_coupled.zig:403
/// isLinearPrefix).
pub fn is_linear_prefix(path: &[u32]) -> bool {
    path.iter().enumerate().all(|(i, r)| *r as usize == i)
}

/// The three final conv-history row indices after accepting `path`
/// (dflash2_tree_coupled.zig:409 commitConvIndices).
///
/// # Errors
/// [`TreeError::InvalidInklingTreePath`] for an empty path or a bad root.
pub fn commit_conv_indices(path: &[u32]) -> Result<[u32; 3], TreeError> {
    if path.is_empty() || path[0] != 0 {
        return Err(TreeError::InvalidInklingTreePath);
    }
    let mut out = [0u32; 3];
    let k = path.len();
    for (slot_row, o) in out.iter_mut().enumerate() {
        let seq_pos = k + slot_row;
        *o = if seq_pos < 3 {
            seq_pos as u32
        } else {
            3 + path[seq_pos - 3]
        };
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> GumbelCtx {
        GumbelCtx {
            seed: 7,
            pos0: 3,
            inv_t: 1.0,
            top_p: 0.0,
            min_log: f64::NEG_INFINITY,
            top_k: 0,
            alpha: 0.0,
        }
    }

    /// The coupled posterior is the plain softmax with the coupling off, and
    /// a single kept candidate is its raw probability capped below one
    /// (dflash2_tree_coupled.zig:22).
    #[test]
    fn the_coupled_row_posterior_collapses_to_the_softmax() {
        let mut out = [0f32; MAX_K];
        coupled_row_probs(ctx(), &[5], &[0.6], &[0.0], 1, 100, &mut out);
        assert_eq!(out[0], 0.6);
        coupled_row_probs(ctx(), &[5, 6], &[0.6, 0.4], &[0.0, 0.0], 2, 100, &mut out);
        let mass: f32 = out.iter().sum();
        assert!((out[0] - 0.6).abs() < 1e-6);
        assert!((out[1] - 0.4).abs() < 1e-6);
        assert!((mass - 1.0).abs() < 1e-6);
        // a candidate past the vocabulary is dropped
        coupled_row_probs(ctx(), &[500, 6], &[0.6, 0.4], &[0.0, 0.0], 2, 100, &mut out);
        assert_eq!(out[0], 0.0);
    }

    /// The unary confidence of the picked token is its posterior share; a
    /// single candidate is certain (dflash2_tree_coupled.zig:129).
    #[test]
    fn the_coupled_unary_confidence_is_the_picked_share() {
        assert_eq!(coupled_unary_conf(ctx(), 0, &[1.0], &[4], 0.0, 100, 4), 1.0);
        let c = coupled_unary_conf(ctx(), 0, &[1.0, 0.0], &[4, 5], 0.0, 100, 4);
        let want = 1.0 / (1.0 + (-1.0f64).exp());
        assert!((f64::from(c) - want).abs() < 1e-6);
        // a softcap bends the scores
        let capped = coupled_unary_conf(ctx(), 0, &[100.0, 0.0], &[4, 5], 1.0, 100, 4);
        assert!(capped > 0.0 && capped < 1.0);
    }

    /// A chain's metadata is its rows in order, and a branching tree's
    /// ancestors and conv taps follow the parents
    /// (dflash2_tree_coupled.zig:356,369).
    #[test]
    fn the_meta_follows_the_parents() {
        let lin = linear_meta(4, 10);
        assert_eq!(lin.max_depth, 3);
        assert_eq!(lin.depths, [0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(lin.anc_mask[3], 0b1111);
        assert_eq!(lin.anc_row[3][..4], [0, 1, 2, 3]);
        assert_eq!(lin.conv_taps[3], [3, 4, 5, 6]);
        let seg = lin.to_seg(64);
        assert_eq!((seg.row0, seg.rows, seg.base_pos), (64, 4, 10));
        assert_eq!(seg.conv_taps[3], [3, 4, 5, 6]);

        let m = build_meta(&[-1, 0, 0, 2, 2], 0).unwrap();
        assert_eq!(m.rows, 5);
        assert_eq!(m.max_depth, 2);
        assert_eq!((m.depths[3], m.depths[4]), (2, 2));
        assert_eq!(m.anc_mask[3], 0b1101);
        assert_eq!(m.anc_row[3][..3], [0, 2, 3]);
        assert_eq!(m.conv_taps[3], [2, 3, 5, 6]);
        assert_eq!(
            build_meta(&[], 0).err(),
            Some(TreeError::InvalidInklingTree)
        );
        assert_eq!(
            build_meta(&[0, -1], 0).err(),
            Some(TreeError::InvalidInklingTree)
        );
        assert_eq!(
            build_meta(&[-1, 1], 0).err(),
            Some(TreeError::InvalidInklingTree)
        );
    }

    /// Paths are checked against the parents, and the final conv rows derive
    /// from the accepted path (dflash2_tree_coupled.zig:393,409).
    #[test]
    fn the_path_check_and_conv_indices() {
        let parents = [-1, 0, 1, 1];
        validate_path(&parents, &[0, 1, 3]).unwrap();
        assert_eq!(
            validate_path(&parents, &[0, 2]).err(),
            Some(TreeError::InvalidInklingTreePath)
        );
        assert_eq!(
            validate_path(&parents, &[1]).err(),
            Some(TreeError::InvalidInklingTreePath)
        );
        assert!(is_linear_prefix(&[0, 1, 2]));
        assert!(!is_linear_prefix(&[0, 1, 3]));
        assert_eq!(commit_conv_indices(&[0, 1, 2]).unwrap(), [3, 4, 5]);
        assert_eq!(commit_conv_indices(&[0]).unwrap(), [1, 2, 3]);
        assert_eq!(commit_conv_indices(&[0, 1]).unwrap(), [2, 3, 4]);
        assert_eq!(
            commit_conv_indices(&[]).err(),
            Some(TreeError::InvalidInklingTreePath)
        );
    }
}

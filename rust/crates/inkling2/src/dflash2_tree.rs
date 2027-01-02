//! Fixed-budget calibrated best-first DFlash2 draft tree and target
//! tree-verify geometry/ABI.
//!
//! Port of `zig/src/families/inkling2/dflash2_tree.zig` (541 lines), the
//! sampling and calibration half so far: the environment controls, the keyed
//! Gumbel race draws and the online logistic calibration. The ABI records and
//! the tree builders follow.

pub const ENV_ENABLE: &str = "TF_INK_DF2_TREE";
pub const ENV_BUDGET: &str = "TF_INK_DF2_TREE_BUDGET";
pub const ENV_SLOPE: &str = "TF_INK_DF2_TREE_SLOPE";
pub const ENV_GUMBEL_COUPLE: &str = "TF_INK_DF2_GUMBEL_COUPLE";
pub const ENV_GUMBEL_ALPHA: &str = "TF_INK_DF2_GUMBEL_ALPHA";

pub const MAX_WIDTH: usize = 16;
pub const DEFAULT_BUDGET: u32 = 8;
pub const DEFAULT_SHARED_BUDGET: u32 = 6;
pub const DEFAULT_SLOPE: f32 = 0.85;
pub const DEFAULT_GUMBEL_COUPLE: bool = true;
pub const DEFAULT_GUMBEL_ALPHA: f32 = 0.85;
/// Slack added to top-p over the renormalized top-k draft subset
/// (dflash2_tree.zig:17).
pub const COUPLED_TOP_P_SLACK: f64 = 0.03;
/// Minimum marginal expected acceptance for extra coupled tree nodes
/// (dflash2_tree.zig:19).
pub const MIN_COUPLED_BRANCH_SCORE: f64 = 0.10;
pub const MAX_SLOTS: usize = 7;
pub const MAX_K: usize = 16;
pub const MAX_CHILDREN: usize = 6;
pub const MAX_VISITS: usize = 72;
pub const MIN_BRANCH_SCORE: f64 = 0.04;
pub const DEFAULT_SPINE_FLOOR: f64 = 0.5;

/// The registry's refusal (environment.zig's InvalidEnvironment).
pub use tensorfold_core::environment::Error as EnvError;

/// Whether the tree drafting is on (dflash2_tree.zig:27 enabled), through
/// the shared environment rules.
pub fn enabled() -> Result<bool, EnvError> {
    tensorfold_core::environment_read::read(ENV_ENABLE, false)
}

/// The draft budget (dflash2_tree.zig:31 budget).
pub fn budget() -> Result<u32, EnvError> {
    tensorfold_core::environment_read::read(ENV_BUDGET, DEFAULT_BUDGET)
}

/// The calibration slope (dflash2_tree.zig:35 initSlope).
pub fn init_slope() -> Result<f32, EnvError> {
    tensorfold_core::environment_read::read(ENV_SLOPE, f64::from(DEFAULT_SLOPE)).map(|v| v as f32)
}

/// A raw shared budget resolved: 0 stays off, 1 is the default, else capped
/// at the width (dflash2_tree.zig:39 resolveSharedBudget).
pub fn resolve_shared_budget(raw: u32) -> u32 {
    if raw == 0 {
        0
    } else if raw == 1 {
        DEFAULT_SHARED_BUDGET
    } else {
        raw.min(MAX_WIDTH as u32)
    }
}

/// The Gumbel coupling switch (dflash2_tree.zig:43 gumbelCouple).
pub fn gumbel_couple() -> Result<bool, EnvError> {
    tensorfold_core::environment_read::read(ENV_GUMBEL_COUPLE, DEFAULT_GUMBEL_COUPLE)
}

/// The Gumbel coupling strength (dflash2_tree.zig:47 gumbelAlpha).
pub fn gumbel_alpha() -> Result<f32, EnvError> {
    tensorfold_core::environment_read::read(ENV_GUMBEL_ALPHA, f64::from(DEFAULT_GUMBEL_ALPHA))
        .map(|v| v as f32)
}

/// The largest race uniform, just below one (dflash2_tree.zig:51).
const GUMBEL_BELOW_ONE: f32 = f32::from_bits(0x3f7f_ffff);

/// SplitMix64 matching core `lanes.gpu_full` (dflash2_tree.zig:54).
pub fn splitmix64(v: u64) -> u64 {
    let mut x = v;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The position key base (dflash2_tree.zig:64).
pub fn key_base(seed: u64, pos: u32) -> u64 {
    splitmix64(
        splitmix64(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
            ^ (u64::from(pos).wrapping_mul(0xd1b5_4a32_d192_ed03)),
    )
}

/// A 24-bit uniform (dflash2_tree.zig:69).
pub fn race_uniform(kb: u64, id: u32) -> f32 {
    let x = splitmix64(kb ^ u64::from(id));
    let top = (x >> 40) as u32;
    let u = (top as f32 + 0.5) * (1.0 / 16_777_216.0);
    u.min(GUMBEL_BELOW_ONE)
}

/// A Gumbel draw from the race uniform (dflash2_tree.zig:76).
pub fn gumbel_noise(kb: u64, id: u32) -> f64 {
    let u = f64::from(race_uniform(kb, id));
    -(-u.ln()).ln()
}

/// Stream sampling parameters for keyed Gumbel-coupled drafting
/// (dflash2_tree.zig:82 GumbelCtx).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GumbelCtx {
    pub seed: u64,
    pub pos0: u32,
    pub inv_t: f64,
    pub top_p: f64,
    pub min_log: f64,
    pub top_k: u32,
    pub alpha: f64,
}

impl Default for GumbelCtx {
    fn default() -> Self {
        GumbelCtx {
            seed: 0,
            pos0: 0,
            inv_t: 1.0,
            top_p: 1.0,
            min_log: f64::NEG_INFINITY,
            top_k: 0,
            alpha: f64::from(DEFAULT_GUMBEL_ALPHA),
        }
    }
}

/// Per-stream online logistic calibration:
/// `logit(p) = slope * logit(q) + intercepts[pos]`
/// (dflash2_tree.zig:216 Calib).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calib {
    pub slope: f32,
    pub intercepts: [f32; MAX_SLOTS],
}

impl Default for Calib {
    fn default() -> Self {
        Calib {
            slope: DEFAULT_SLOPE,
            intercepts: [0.0, -0.15, -0.30, -0.40, -0.45, -0.50, -0.50],
        }
    }
}

impl Calib {
    /// A calibration at `slope`, clamped to 0.25..4.
    pub fn init(slope: f32) -> Calib {
        Calib {
            slope: slope.clamp(0.25, 4.0),
            ..Calib::default()
        }
    }

    /// The calibrated probability of `q` at position `pos`
    /// (dflash2_tree.zig:224 estProb).
    pub fn est_prob(&self, q: f32, pos: usize) -> f32 {
        let qc = q.clamp(1e-6, 1.0 - 1e-6);
        let lq = (qc / (1.0 - qc)).ln();
        let inter = self.intercepts[pos.min(MAX_SLOTS - 1)];
        let z = self.slope * lq + inter;
        1.0 / (1.0 + (-z).exp())
    }

    /// One online step on an offered node (dflash2_tree.zig:232 observe).
    pub fn observe(&mut self, pos: usize, q: f32, accepted: bool) {
        if pos >= MAX_SLOTS || q.is_nan() || q <= 0.0 || q >= 1.0 {
            return;
        }
        let qc = q.clamp(1e-6, 1.0 - 1e-6);
        let lq = (qc / (1.0 - qc)).ln();
        let p = 1.0 / (1.0 + (-(self.slope * lq + self.intercepts[pos])).exp());
        let err = if accepted { 1.0f32 } else { 0.0 } - p;
        let lr: f32 = 0.05;
        self.intercepts[pos] = (self.intercepts[pos] + lr * err).clamp(-3.5, 2.5);
        self.slope = (self.slope + (lr * 0.25) * err * lq).clamp(0.25, 4.0);
    }

    /// Update on every offered node whose parent row landed in `kept_rows`
    /// (dflash2_tree.zig:244 observeRound).
    pub fn observe_round(
        &mut self,
        parents: &[i32],
        depths: &[u8],
        probs: &[f32],
        offered: usize,
        kept_rows: &[u32],
    ) {
        let n = offered
            .min(parents.len())
            .min(depths.len())
            .min(probs.len());
        for i in 0..n {
            let parent_row: u32 = if parents[i] < 0 {
                0
            } else {
                (parents[i] + 1) as u32
            };
            if !kept_rows.contains(&parent_row) {
                continue;
            }
            let hit = kept_rows.contains(&((i + 1) as u32));
            self.observe(depths[i] as usize, probs[i], hit);
        }
    }
}

/// One edge slot's row and sequence offsets (dflash2_tree.zig:92).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EdgesSlot {
    pub row_base: u32,
    pub slots: u32,
    pub seq_off: u32,
    pub pad: u32,
}

/// (dflash2_tree.zig:99).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EdgesArgs {
    pub n_blocks: u32,
    pub rank: u32,
    pub k: u32,
    pub vocab: u32,
    pub ustride: u32,
    pub softcap: f32,
}

/// One tree segment's rows and ancestry (dflash2_tree.zig:108).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeSeg {
    pub row0: u32,
    pub rows: u32,
    pub base_pos: u32,
    pub pad: u32,
    pub depths: [u32; MAX_WIDTH],
    pub conv_taps: [[u32; 4]; MAX_WIDTH],
    pub anc_row: [[u8; MAX_WIDTH]; MAX_WIDTH],
}

/// (dflash2_tree.zig:118).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PrepTreeArgs {
    pub heads: u32,
    pub kv_heads: u32,
    pub n_segs: u32,
    pub global: u32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub floor_pos: f32,
    pub alpha: f32,
    pub eps: f32,
    pub pad: u32,
}

/// (dflash2_tree.zig:131).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StaticKvConvPrepTreeArgs {
    pub heads: u32,
    pub kv_heads: u32,
    pub global: u32,
    pub write_rel: u32,
    pub n_segs: u32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub floor_pos: f32,
    pub alpha: f32,
    pub eps: f32,
}

/// (dflash2_tree.zig:144).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttnTreeGqaArgs {
    pub heads: u32,
    pub kv_heads: u32,
    pub n_segs: u32,
    pub window: u32,
    pub chunk: u32,
    pub chunks: u32,
    pub scale: f32,
    pub rows: u32,
    pub chunk_max: u32,
    pub pad: u32,
}

/// (dflash2_tree.zig:157).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageConvStaticTreeArgs {
    pub width: u32,
    pub n_segs: u32,
    pub pairs: u32,
    pub pad: u32,
}

/// (dflash2_tree.zig:164).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostConvTreeArgs {
    pub raw_base: u64,
    pub width: u32,
    pub n_segs: u32,
    pub boundary: u32,
    pub pad: u32,
}

/// (dflash2_tree.zig:172).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConvDynamicTreeArgs {
    pub n_segs: u32,
    pub total_rows: u32,
    pub channels: u32,
    pub pad: u32,
}

/// (dflash2_tree.zig:179).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommitTreeHistoriesArgs {
    pub idx0: u32,
    pub idx1: u32,
    pub idx2: u32,
    pub slots: u32,
    pub tap_rows: u32,
}

/// (dflash2_tree.zig:187).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitTreeKvArgs {
    pub base_pos: u32,
    pub path_len: u32,
    pub visits: u32,
    pub kv_width: u32,
    pub path: [u32; MAX_WIDTH],
    pub key_off: [u64; MAX_VISITS],
    pub val_off: [u64; MAX_VISITS],
    pub rings: [u32; MAX_VISITS],
}

impl Default for CommitTreeKvArgs {
    fn default() -> Self {
        CommitTreeKvArgs {
            base_pos: 0,
            path_len: 0,
            visits: 0,
            kv_width: 0,
            path: [0; MAX_WIDTH],
            key_off: [0; MAX_VISITS],
            val_off: [0; MAX_VISITS],
            rings: [0; MAX_VISITS],
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<EdgesSlot>() == 16);
    assert!(std::mem::size_of::<EdgesArgs>() == 24);
    assert!(std::mem::size_of::<TreeSeg>() == 592);
    assert!(std::mem::offset_of!(TreeSeg, conv_taps) == 80);
    assert!(std::mem::offset_of!(TreeSeg, anc_row) == 336);
    assert!(std::mem::size_of::<PrepTreeArgs>() == 40);
    assert!(std::mem::size_of::<StaticKvConvPrepTreeArgs>() == 40);
    assert!(std::mem::size_of::<AttnTreeGqaArgs>() == 40);
    assert!(std::mem::size_of::<StageConvStaticTreeArgs>() == 16);
    assert!(std::mem::size_of::<PostConvTreeArgs>() == 24);
    assert!(std::mem::size_of::<ConvDynamicTreeArgs>() == 16);
    assert!(std::mem::size_of::<CommitTreeHistoriesArgs>() == 20);
    assert!(std::mem::size_of::<CommitTreeKvArgs>() == 1520);
};

/// A deferred tree-path conv-history and KV compaction
/// (dflash2_tree.zig:207 DeferredTreeCommit).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeferredTreeCommit {
    pub conv_idx: [u32; 3],
    pub base_pos: u32,
    pub path_len: u32,
    pub path: [u32; MAX_WIDTH],
    pub compact_kv: bool,
}

/// The built draft tree (dflash2_tree.zig:262 BuiltTree).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuiltTree {
    pub len: usize,
    pub spine_len: usize,
    pub tokens: [u32; MAX_WIDTH - 1],
    pub parents: [i32; MAX_WIDTH - 1],
    pub depths: [u8; MAX_WIDTH - 1],
    pub node_q: [f32; MAX_WIDTH - 1],
    pub node_p: [f64; MAX_WIDTH - 1],
}

impl Default for BuiltTree {
    fn default() -> Self {
        BuiltTree {
            len: 0,
            spine_len: 0,
            tokens: [0; MAX_WIDTH - 1],
            parents: [-1; MAX_WIDTH - 1],
            depths: [0; MAX_WIDTH - 1],
            node_q: [0.0; MAX_WIDTH - 1],
            node_p: [0.0; MAX_WIDTH - 1],
        }
    }
}

/// One best-first heap entry (dflash2_tree.zig:272 HeapEntry).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeapEntry {
    pub score: f64,
    pub parent: i32,
    pub pos: u8,
    pub idx: u8,
    pub tok: u32,
    pub q: f32,
}

/// The heap's capacity (dflash2_tree.zig:290).
pub const MAX_HEAP: usize = MAX_CHILDREN * MAX_WIDTH;

pub(crate) const NO_EDGE_IDX: u8 = 255;

/// The heap order: score, then parent, position and index
/// (dflash2_tree.zig:283 heapBetter).
pub fn heap_better(a: HeapEntry, b: HeapEntry) -> bool {
    if a.score != b.score {
        return a.score > b.score;
    }
    if a.parent != b.parent {
        return a.parent < b.parent;
    }
    if a.pos != b.pos {
        return a.pos < b.pos;
    }
    a.idx < b.idx
}

/// Push keeping the heap order (dflash2_tree.zig:290 heapPush).
pub fn heap_push(h: &mut [HeapEntry; MAX_HEAP], sz: &mut usize, e: HeapEntry) {
    if *sz >= h.len() {
        return;
    }
    let mut cur = *sz;
    *sz += 1;
    while cur > 0 {
        let p = (cur - 1) >> 1;
        if !heap_better(e, h[p]) {
            break;
        }
        h[cur] = h[p];
        cur = p;
    }
    h[cur] = e;
}

/// Pop the best entry (dflash2_tree.zig:303 heapPop).
pub fn heap_pop(h: &mut [HeapEntry; MAX_HEAP], sz: &mut usize) -> HeapEntry {
    let top = h[0];
    *sz -= 1;
    if *sz > 0 {
        let last = h[*sz];
        let mut cur: usize = 0;
        loop {
            let l = cur * 2 + 1;
            if l >= *sz {
                break;
            }
            let r = l + 1;
            let best = if r < *sz && heap_better(h[r], h[l]) {
                r
            } else {
                l
            };
            if !heap_better(h[best], last) {
                break;
            }
            h[cur] = h[best];
            cur = best;
        }
        h[cur] = last;
    }
    top
}

#[allow(clippy::too_many_arguments)]
fn expand_parent(
    h: &mut [HeapEntry; MAX_HEAP],
    sz: &mut usize,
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
    skip_tok: Option<u32>,
    init_left: f64,
    min_score: f64,
) {
    if kk == 0 {
        return;
    }
    let p_off = (pos * kk + pred_i) * kk;
    let c_off = pos * us;
    let mut taken: u16 = 0;
    let mut placed_toks = [0u32; MAX_CHILDREN];
    let mut placed_n = 0usize;
    if let Some(st) = skip_tok {
        placed_toks[0] = st;
        placed_n = 1;
    }
    let mut left = init_left.max(0.0);
    let mut bound = path_score;
    let ch_lim = MAX_CHILDREN.min(kk);
    while placed_n < ch_lim {
        let mut picked: Option<usize> = None;
        let mut best_q: f32 = 0.0;
        for i in 0..kk {
            if taken & (1u16 << i) != 0 {
                continue;
            }
            let q = ps[p_off + i];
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

/// The anchored best-first tree: the confidence-floored spine first, then
/// sibling expansion (dflash2_tree.zig:389 buildAnchoredTree).
#[allow(clippy::too_many_arguments)]
pub fn build_anchored_tree(
    chain: &[u32],
    chain_conf: &[f32],
    spine_floor: Option<f64>,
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
    let r_lim = slots.min(MAX_SLOTS).min(chain.len());
    let k_lim = k.min(MAX_K);
    if limit == 0 || r_lim == 0 {
        return out;
    }
    let floor = spine_floor.unwrap_or(DEFAULT_SPINE_FLOOR);
    let mut anchor_len = 1usize;
    let mut run: f64 = if !chain_conf.is_empty() {
        f64::from(chain_conf[0])
    } else {
        0.5
    };
    while anchor_len < r_lim.min(limit) {
        let cp = if anchor_len < chain_conf.len() {
            f64::from(chain_conf[anchor_len])
        } else {
            0.5
        };
        run *= cp;
        if run.is_nan() || run < floor {
            break;
        }
        anchor_len += 1;
    }
    let mut spine_idx = [None::<u8>; MAX_SLOTS];
    let mut spine_own = [0f64; MAX_SLOTS];
    let mut parent_score: f64 = 1.0;
    for pos in 0..anchor_len {
        let tok = chain[pos];
        if tok >= vocab {
            break;
        }
        let mut found: Option<u8> = None;
        if k_lim > 0 {
            let row = &cands[pos * ustride..][..k_lim];
            for (i, cand) in row.iter().enumerate() {
                if *cand == tok {
                    found = Some(i as u8);
                    break;
                }
            }
        }
        spine_idx[pos] = found;
        let fallback_q: f32 = if pos < chain_conf.len() {
            chain_conf[pos]
        } else {
            0.5
        };
        let prev = pos.checked_sub(1).and_then(|p| spine_idx[p]);
        let q: f32 = match (pos, found, prev) {
            (0, Some(f), _) => probs[f as usize],
            (_, Some(f), Some(prev)) => probs[(pos * k_lim + prev as usize) * k_lim + f as usize],
            _ => fallback_q,
        };
        let q_safe: f32 = if q > 0.0 && q.is_finite() {
            q
        } else {
            fallback_q
        };
        let own = f64::from(calib.est_prob(q_safe, pos));
        spine_own[pos] = own;
        let score = parent_score * own;
        let d = out.len;
        out.tokens[d] = tok;
        out.parents[d] = if pos == 0 { -1 } else { (d - 1) as i32 };
        out.depths[d] = pos as u8;
        out.node_q[d] = q_safe;
        out.node_p[d] = score;
        out.len += 1;
        parent_score = score;
    }
    out.spine_len = out.len;
    if out.len == 0 || out.len >= limit {
        return out;
    }
    let mut heap = [HeapEntry::default(); MAX_HEAP];
    let mut h_size = 0usize;
    if k_lim > 0 {
        expand_parent(
            &mut heap,
            &mut h_size,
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
            Some(out.tokens[0]),
            1.0 - spine_own[0],
            MIN_BRANCH_SCORE,
        );
        for d in 0..out.spine_len - 1 {
            let Some(pidx) = spine_idx[d] else { continue };
            expand_parent(
                &mut heap,
                &mut h_size,
                cands,
                probs,
                calib,
                k_lim,
                ustride,
                vocab,
                d as i32,
                d + 1,
                pidx as usize,
                out.node_p[d],
                Some(out.tokens[d + 1]),
                1.0 - spine_own[d + 1],
                MIN_BRANCH_SCORE,
            );
        }
    }
    if out.spine_len < r_lim {
        let tip = out.spine_len - 1;
        if k_lim > 0 && spine_idx[tip].is_some() {
            expand_parent(
                &mut heap,
                &mut h_size,
                cands,
                probs,
                calib,
                k_lim,
                ustride,
                vocab,
                tip as i32,
                out.spine_len,
                spine_idx[tip].unwrap() as usize,
                out.node_p[tip],
                None,
                1.0,
                MIN_BRANCH_SCORE,
            );
        } else if chain[out.spine_len] < vocab {
            let fq: f32 = if out.spine_len < chain_conf.len() {
                chain_conf[out.spine_len]
            } else {
                0.5
            };
            let sc = out.node_p[tip] * f64::from(calib.est_prob(fq, out.spine_len));
            if sc >= MIN_BRANCH_SCORE {
                heap_push(
                    &mut heap,
                    &mut h_size,
                    HeapEntry {
                        score: sc,
                        parent: tip as i32,
                        pos: out.spine_len as u8,
                        idx: NO_EDGE_IDX,
                        tok: chain[out.spine_len],
                        q: fq,
                    },
                );
            }
        }
    }
    while h_size > 0 && out.len < limit {
        let top = heap_pop(&mut heap, &mut h_size);
        if top.score < MIN_BRANCH_SCORE {
            break;
        }
        let d = out.len;
        out.tokens[d] = top.tok;
        out.parents[d] = top.parent;
        out.depths[d] = top.pos;
        out.node_q[d] = top.q;
        out.node_p[d] = top.score;
        out.len += 1;
        if top.pos as usize + 1 < r_lim && (top.idx as usize) < k_lim {
            expand_parent(
                &mut heap,
                &mut h_size,
                cands,
                probs,
                calib,
                k_lim,
                ustride,
                vocab,
                d as i32,
                top.pos as usize + 1,
                top.idx as usize,
                top.score,
                None,
                1.0,
                MIN_BRANCH_SCORE,
            );
        }
    }
    out
}

/// The purely best-first tree from the conditional lattice
/// (dflash2_tree.zig:498 buildTree).
#[allow(clippy::too_many_arguments)]
pub fn build_tree(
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
    let mut heap = [HeapEntry::default(); MAX_HEAP];
    let mut h_size = 0usize;
    expand_parent(
        &mut heap,
        &mut h_size,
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
        None,
        1.0,
        0.0,
    );
    while h_size > 0 && out.len < limit {
        let top = heap_pop(&mut heap, &mut h_size);
        let d = out.len;
        out.tokens[d] = top.tok;
        out.parents[d] = top.parent;
        out.depths[d] = top.pos;
        out.node_q[d] = top.q;
        out.node_p[d] = top.score;
        out.len += 1;
        if top.pos as usize + 1 < r_lim {
            expand_parent(
                &mut heap,
                &mut h_size,
                cands,
                probs,
                calib,
                k_lim,
                ustride,
                vocab,
                d as i32,
                top.pos as usize + 1,
                top.idx as usize,
                top.score,
                None,
                1.0,
                0.0,
            );
        }
    }
    out
}

// The coupled re-exports (dflash2_tree.zig:532-541) follow with
// dflash2_tree_coupled.zig.

pub use crate::dflash2_tree_coupled::{
    TreeMeta, build_coupled_tree, build_meta, commit_conv_indices, coupled_row_probs,
    coupled_unary_conf, is_linear_prefix, linear_meta, validate_path,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's calibration walk (dflash2_tree_test.zig:45): hits and
    /// misses move it the right way and an unreachable parent is ignored.
    #[test]
    fn the_calibration_responds_to_hits_misses_and_reachable_parents() {
        let mut cal = Calib::init(0.85);
        let p_hi = cal.est_prob(0.9, 0);
        let p_lo = cal.est_prob(0.2, 0);
        assert!(p_hi > p_lo);
        assert!(cal.est_prob(0.6, 0) > cal.est_prob(0.6, 4));

        let before_miss = cal.est_prob(0.7, 1);
        for _ in 0..8 {
            cal.observe(1, 0.7, false);
        }
        assert!(cal.est_prob(0.7, 1) < before_miss);

        let before_hit = cal.est_prob(0.7, 2);
        for _ in 0..8 {
            cal.observe(2, 0.7, true);
        }
        assert!(cal.est_prob(0.7, 2) > before_hit);

        // observeRound ignores nodes whose parent row was not kept
        let mut c2 = Calib::init(1.0);
        let i2_before = c2.intercepts[2];
        let parents = [-1i32, 0, -1, 2];
        let depths = [0u8, 1, 0, 1];
        let qs = [0.5f32; 4];
        // Root (row 0) and draft 2 (row 3, parent -1) kept; draft 0 (row 1)
        // missed so draft 1 (row 2) is skipped.
        c2.observe_round(&parents, &depths, &qs, 4, &[0, 3]);
        assert_eq!(i2_before, c2.intercepts[2]);
        assert!(c2.intercepts[1] < Calib::init(1.0).intercepts[1]);
    }

    /// The shared budget resolves off/default/capped
    /// (dflash2_tree.zig:39).
    #[test]
    fn the_shared_budget_resolves() {
        assert_eq!(resolve_shared_budget(0), 0);
        assert_eq!(resolve_shared_budget(1), DEFAULT_SHARED_BUDGET);
        assert_eq!(resolve_shared_budget(4), 4);
        assert_eq!(resolve_shared_budget(99), MAX_WIDTH as u32);
    }

    /// Mirrors `dflash2_tree_test.zig:9` (upstream consumes `env.value`
    /// with explicit raw text, the port of `sys.environment.value`).
    #[test]
    fn df2_tree_env_controls_default_off_and_validate_bounds() {
        use tensorfold_core::environment_read;
        for raw in [None, Some(""), Some(" \t"), Some("0")] {
            assert!(!environment_read::value::<bool>(ENV_ENABLE, raw, false).unwrap());
        }
        assert!(environment_read::value::<bool>(ENV_ENABLE, Some("1"), false).unwrap());
        assert!(environment_read::value::<bool>(ENV_ENABLE, Some("2"), false).is_err());

        assert_eq!(
            environment_read::value::<u32>(ENV_BUDGET, None, DEFAULT_BUDGET),
            Ok(8)
        );
        assert_eq!(
            environment_read::value::<u32>(ENV_BUDGET, Some("12"), DEFAULT_BUDGET),
            Ok(12)
        );
        for raw in ["1", "17"] {
            assert!(environment_read::value::<u32>(ENV_BUDGET, Some(raw), DEFAULT_BUDGET).is_err());
        }

        let slope = |raw: Option<&str>| {
            environment_read::value::<f64>(ENV_SLOPE, raw, f64::from(DEFAULT_SLOPE))
        };
        assert!((slope(None).unwrap() - f64::from(DEFAULT_SLOPE)).abs() < 1e-9);
        assert!((slope(Some("1.4")).unwrap() - 1.4).abs() < 1e-9);
        assert!(slope(Some("0")).is_err());
    }

    /// The keyed race draws are deterministic, positional and bounded
    /// (dflash2_tree.zig:54-79; upstream pins them through the shader tests).
    #[test]
    fn the_gumbel_race_draws_are_keyed_and_bounded() {
        assert_eq!(splitmix64(0), 0);
        let kb = key_base(7, 3);
        assert_eq!(kb, key_base(7, 3));
        assert_ne!(kb, key_base(7, 4));
        let u = race_uniform(kb, 5);
        assert!((0.0..=1.0).contains(&u));
        assert_eq!(u, race_uniform(kb, 5));
        assert!(gumbel_noise(kb, 5).is_finite());
    }

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Rng {
            Rng(seed)
        }
        fn less_than(&mut self, n: u64) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)) % n
        }
    }

    fn fill_lattice(
        cands: &mut [u32],
        probs: &mut [f32],
        slots: usize,
        k: usize,
        ustride: usize,
        peaked: bool,
    ) {
        cands.fill(0);
        probs.fill(0.0);
        for pos in 0..slots {
            for ci in 0..k {
                cands[pos * ustride + ci] = (100 + pos * 20 + ci) as u32;
            }
            for pi in 0..k {
                let base = (pos * k + pi) * k;
                if peaked {
                    probs[base..base + 4].copy_from_slice(&[0.94, 0.03, 0.02, 0.01]);
                } else {
                    probs[base..base + 4].copy_from_slice(&[0.45, 0.35, 0.15, 0.05]);
                }
            }
        }
    }

    /// Upstream's fourth walk (dflash2_tree_test.zig:94): a peaked lattice
    /// stays chain-like while an uncertain one branches to the exact budget.
    #[test]
    fn a_peaked_lattice_stays_chain_like_and_an_uncertain_one_branches() {
        let (slots, k, ustride) = (7usize, 4usize, 32usize);
        let mut cands = vec![0u32; slots * ustride];
        let mut probs = vec![0f32; slots * k * k];
        let cal = Calib::init(0.85);
        fill_lattice(&mut cands, &mut probs, slots, k, ustride, true);
        let chain = [100u32, 120, 140, 160, 180, 200, 220];
        let conf_hi = [0.94f32; 7];
        let t_peak = build_anchored_tree(
            &chain,
            &conf_hi,
            Some(0.5),
            &cands,
            &probs,
            &cal,
            slots,
            k,
            ustride,
            7,
            1000,
        );
        assert_eq!(t_peak.len, 7);
        for i in 0..7 {
            assert_eq!(chain[i], t_peak.tokens[i]);
            assert_eq!(i as i32 - 1, t_peak.parents[i]);
        }

        // uncertain lattice: branches with siblings under the root
        fill_lattice(&mut cands, &mut probs, slots, k, ustride, false);
        let conf_lo = [0.45f32; 7];
        for want in [5usize, 7, 11] {
            let bt = build_anchored_tree(
                &chain,
                &conf_lo,
                Some(0.5),
                &cands,
                &probs,
                &cal,
                slots,
                k,
                ustride,
                want,
                1000,
            );
            assert_eq!(want, bt.len);
            let mut root_children = 0;
            for (i, parent) in bt.parents.iter().take(bt.len).enumerate() {
                assert!(*parent < i as i32);
                if *parent == -1 {
                    root_children += 1;
                }
            }
            assert!(root_children >= 2);
            assert_eq!(chain[0], bt.tokens[0]);
            assert_eq!(-1, bt.parents[0]);
        }
    }

    /// Upstream's fifth walk (dflash2_tree_test.zig:130): the anchored tree
    /// never accepts fewer tokens than the floored linear chain.
    #[test]
    fn the_anchored_tree_never_accepts_less_than_the_floored_chain() {
        let (slots, k, ustride) = (7usize, 4usize, 32usize);
        let mut cands = vec![0u32; slots * ustride];
        let mut probs = vec![0f32; slots * k * k];
        let cal = Calib::init(0.85);
        fill_lattice(&mut cands, &mut probs, slots, k, ustride, false);
        let chain = [100u32, 120, 140, 160, 180, 200, 220];
        let conf = [0.78f32, 0.72, 0.68, 0.55, 0.40, 0.30, 0.25];
        let bt = build_anchored_tree(
            &chain,
            &conf,
            Some(0.5),
            &cands,
            &probs,
            &cal,
            slots,
            k,
            ustride,
            7,
            1000,
        );

        // the exact chain floor prefix length at floor 0.5
        let mut chain_len = 0usize;
        let mut run = 1.0f64;
        for c in conf {
            run *= f64::from(c);
            if run.is_nan() || run < 0.5 {
                break;
            }
            chain_len += 1;
        }

        let mut rng = Rng::new(0x56_224);
        let mut tree_total = 0usize;
        let mut chain_total = 0usize;
        for _ in 0..256 {
            let mut truth = [0u32; MAX_SLOTS];
            for (pos, t) in truth.iter_mut().enumerate() {
                *t = cands[pos * ustride + rng.less_than(3) as usize];
            }
            let mut chain_acc = 0usize;
            while chain_acc < chain_len && chain[chain_acc] == truth[chain_acc] {
                chain_acc += 1;
            }
            let mut tree_acc = 0usize;
            let mut parent: i32 = -1;
            while tree_acc < slots {
                let mut matched = None;
                for i in 0..bt.len {
                    if bt.parents[i] == parent && bt.tokens[i] == truth[tree_acc] {
                        matched = Some(i);
                        break;
                    }
                }
                if let Some(m) = matched {
                    parent = m as i32;
                    tree_acc += 1;
                } else {
                    break;
                }
            }
            assert!(tree_acc >= chain_acc);
            tree_total += tree_acc;
            chain_total += chain_acc;
        }
        assert!(tree_total > chain_total);
    }
}

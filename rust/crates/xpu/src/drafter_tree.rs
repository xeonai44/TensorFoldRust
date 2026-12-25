//! DFlash2 draft trees: the best-first policy over the drafter's lattice, and
//! one verified tree round.
//!
//! Port of `zig/src/xpu/drafter_tree.zig` (219 lines). The safe host shape
//! borrows the drafter's lattice arrays; GPU lattice/verify hooks (`grow`,
//! `settle`, `treeRound`) stay in the XPU runtime layer.

use crate::fp64_bias_audit::audit_fp16_value;

/// The draft lattice dimensions.
pub const MAXL: usize = 16;
pub const TOPK: usize = 16;
pub const RANK: usize = 256;
pub const DEPTHS: usize = MAXL;

// the tree policy: edge weight, weight of the target's noise, temperature of
// the pops, children a node pushes
/// Upstream: `drafter_tree.zig:9  pub const EDGE`.
pub const EDGE: f64 = 0.6;
/// Upstream: `drafter_tree.zig:10  pub const NOISE`.
pub const NOISE: f64 = 0.7;
/// Upstream: `drafter_tree.zig:11  pub const SCALE`.
pub const SCALE: f64 = 1.5;
/// Upstream: `drafter_tree.zig:12  pub const BRANCH`.
pub const BRANCH: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeapItem {
    pub score: f64,
    pub parent: i32,
    pub token: u32,
    pub depth: u32,
    pub own: f64,
}

/// The tree search's frontier: a few dozen items, popped smallest
/// (score, parent, token, depth) first like heapq.
///
/// Upstream: `drafter_tree.zig:15  pub const Heap`.
pub struct Heap {
    pub items: [HeapItem; MAXL * BRANCH + BRANCH],
    pub n: usize,
}

impl Default for Heap {
    fn default() -> Self {
        Heap {
            items: [HeapItem::default(); MAXL * BRANCH + BRANCH],
            n: 0,
        }
    }
}

impl Heap {
    fn push(&mut self, it: HeapItem) {
        if self.n < self.items.len() {
            self.items[self.n] = it;
            self.n += 1;
        }
    }

    fn before(a: HeapItem, b: HeapItem) -> bool {
        if a.score != b.score {
            return a.score < b.score;
        }
        if a.parent != b.parent {
            return a.parent < b.parent;
        }
        if a.token != b.token {
            return a.token < b.token;
        }
        a.depth < b.depth
    }

    fn pop(&mut self) -> Option<HeapItem> {
        if self.n == 0 {
            return None;
        }
        let mut best = 0usize;
        for i in 1..self.n {
            if Self::before(self.items[i], self.items[best]) {
                best = i;
            }
        }
        let it = self.items[best];
        self.n -= 1;
        self.items[best] = self.items[self.n];
        Some(it)
    }
}

/// The drafter's host-visible lattice slice the tree policy reads.
///
/// Upstream: `drafter.zig:71  pub const Drafter`'s `cand`/`unary`/`sp`/
/// `pred`/`succ`/`depths` fields.
pub struct DrafterView<'a> {
    pub cand: &'a [[u32; TOPK]; MAXL],
    pub unary: &'a [[f64; TOPK]; MAXL],
    /// fp16 selector projections (raw bits), `MAXL * RANK` words.
    pub sp: &'a [u16],
    pub depths: u32,
    pub pred: &'a [u8],
    pub succ: &'a [u8],
}

/// Upstream: `drafter_tree.zig:45  pub fn chain`.
pub fn chain(dr: &DrafterView<'_>, pending: u32, count: u32, out: &mut [u32]) {
    let mut parent = pending;
    for depth in 0..count as usize {
        let mut best = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for j in 0..TOPK {
            let tok = dr.cand[depth][j];
            let score = dr.unary[depth][j] + EDGE * edge(dr, parent, depth, tok);
            if score > best_score || (score == best_score && tok < dr.cand[depth][best]) {
                best_score = score;
                best = j;
            }
        }
        out[depth] = dr.cand[depth][best];
        parent = out[depth];
    }
}

/// Upstream: `drafter_tree.zig:63  pub fn edge`.
pub fn edge(dr: &DrafterView<'_>, parent: u32, depth: usize, tok: u32) -> f64 {
    let mut e = 0f64;
    for rr in 0..RANK {
        e += code(dr.pred, parent, rr)
            * audit_fp16_value(dr.sp[depth * RANK + rr]) as f64
            * code(dr.succ, tok, rr);
    }
    e
}

/// A best-first tree of <= `max_nodes` drafts over the last lattice,
/// `parents[i]` -1 at the root; returns the count.
///
/// Upstream: `drafter_tree.zig:70  pub fn tree`.
pub fn tree(
    dr: &DrafterView<'_>,
    pending: u32,
    max_nodes: u32,
    noise: Option<&[[f64; TOPK]; MAXL]>,
    temp: f64,
    tokens: &mut [u32],
    parents: &mut [i32],
) -> u32 {
    tree_own(dr, pending, max_nodes, noise, temp, tokens, parents, None)
}

/// `tree`, also giving each draft's own log-chance under its parent (`own`).
///
/// Upstream: `drafter_tree.zig:75  pub fn treeOwn`.
#[allow(clippy::too_many_arguments)]
pub fn tree_own(
    dr: &DrafterView<'_>,
    pending: u32,
    max_nodes: u32,
    noise: Option<&[[f64; TOPK]; MAXL]>,
    temp: f64,
    tokens: &mut [u32],
    parents: &mut [i32],
    mut own: Option<&mut [f64]>,
) -> u32 {
    let mut heap = Heap::default();
    expand(
        dr,
        &mut heap,
        noise,
        temp.max(1e-6),
        pending,
        0,
        -1,
        0.0,
    );
    let mut n = 0u32;
    while n < max_nodes {
        let Some(it) = heap.pop() else { break };
        tokens[n as usize] = it.token;
        parents[n as usize] = it.parent;
        if let Some(o) = own.as_deref_mut() {
            o[n as usize] = it.own;
        }
        let me = n as i32;
        n += 1;
        if it.depth + 1 < dr.depths {
            expand(
                dr,
                &mut heap,
                noise,
                temp.max(1e-6),
                it.token,
                it.depth + 1,
                me,
                it.score,
            );
        }
    }
    n
}

/// Pushes the BRANCH best children of `token` at `depth`, scored by path -
/// log p under the policy.
///
/// Upstream: `drafter_tree.zig:92  pub fn expand`.
#[allow(clippy::too_many_arguments)]
pub fn expand(
    dr: &DrafterView<'_>,
    heap: &mut Heap,
    noise: Option<&[[f64; TOPK]; MAXL]>,
    temp: f64,
    token: u32,
    depth: u32,
    parent: i32,
    path: f64,
) {
    let depth = depth as usize;
    let mut v = [0f64; TOPK];
    for j in 0..TOPK {
        v[j] = (dr.unary[depth][j] + EDGE * edge(dr, token, depth, dr.cand[depth][j])) / temp;
        if let Some(nz) = noise {
            v[j] += NOISE * nz[depth][j];
        }
        v[j] /= SCALE;
    }
    let mut mx = v[0];
    for &x in &v {
        mx = mx.max(x);
    }
    let mut sum = 0f64;
    for x in &mut v {
        *x -= mx;
        sum += x.exp();
    }
    let lse = sum.ln();
    let mut taken = [false; TOPK];
    for _ in 0..BRANCH {
        // the BRANCH largest, ties to the lower index (numpy's argsort of
        // -logp)
        let mut j = TOPK;
        for i in 0..TOPK {
            if !taken[i] && (j == TOPK || v[i] > v[j]) {
                j = i;
            }
        }
        taken[j] = true;
        let lp = v[j] - lse;
        if !lp.is_finite() {
            break;
        }
        heap.push(HeapItem {
            score: path - lp,
            parent,
            token: dr.cand[depth][j],
            depth: depth as u32,
            own: lp,
        });
    }
}

/// Upstream: `drafter_tree.zig:120  pub fn code`.
pub fn code(t: &[u8], row: u32, col: usize) -> f64 {
    let at = (row as usize * RANK + col) * 2;
    let bits = u16::from_le_bytes([t[at], t[at + 1]]);
    f32::from_bits(u32::from(bits) << 16) as f64
}

/// How a round draws the target's tokens: greedy without one; else row `row`
/// at `position` with keyed Gumbel noise.
///
/// Upstream: `drafter_tree.zig:127  pub const Draw`.
pub trait Draw {
    fn row(&mut self, row: u32, position: u64) -> u32;
    fn gumbel(&mut self, position: u64, id: u64) -> f64;
    fn temperature(&self) -> f64;
}

/// Told, at each step of a round's walk, which verified `row` the target
/// chose `pick` from, as path place `at`.
///
/// Upstream: `drafter_tree.zig:135  pub const Note`.
pub type Note<'a> = &'a mut dyn FnMut(u32, u32, u32);

/// `path`: the rows of the accepted path, row 0 first, `rows` of them.
///
/// Upstream: `drafter_tree.zig:138  pub const Round`.
#[derive(Clone, Debug, PartialEq)]
pub struct Round {
    pub tokens: Vec<u32>,
    pub terminal: u32,
    pub drafted: u32,
    pub accepted: u32,
    pub path: [u32; MAXL],
    pub rows: u32,
}

/// Upstream: `drafter_tree.zig:140  pub const Walk`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Walk {
    pub len: u32,
    pub terminal: u32,
}

/// The target's walk down a verified tree: `path` the rows it takes from row
/// 0, then its pick past the last.
///
/// Upstream: `drafter_tree.zig:143  pub fn walk`.
pub fn walk(
    ids: &[u32],
    rows: &[i32],
    greedy: &[u32],
    mut draw: Option<&mut dyn Draw>,
    mut note: Option<Note<'_>>,
    p0: u64,
    path: &mut [u32; MAXL],
) -> Walk {
    path[0] = 0;
    let mut len: u32 = 1;
    let mut terminal = if let Some(dw) = draw.as_deref_mut() {
        dw.row(0, p0 + 1)
    } else {
        greedy[0]
    };
    if let Some(nt) = note.as_deref_mut() {
        nt(0, 0, terminal);
    }
    'descend: loop {
        for c in 1..ids.len() {
            if rows[c] == path[len as usize - 1] as i32 && ids[c] == terminal {
                path[len as usize] = c as u32;
                len += 1;
                terminal = if let Some(dw) = draw.as_deref_mut() {
                    dw.row(c as u32, p0 + u64::from(len))
                } else {
                    greedy[c]
                };
                if let Some(nt) = note.as_deref_mut() {
                    nt(len - 1, c as u32, terminal);
                }
                continue 'descend;
            }
        }
        break;
    }
    Walk { len, terminal }
}

/// A grown tree: `n` drafts (`ids[1..]`, their parents, their own
/// log-chances) over the last lattice, from position `p0`.
///
/// Upstream: `drafter_tree.zig:162  pub const Grown`.
#[derive(Clone, Copy, Debug)]
pub struct Grown {
    pub ids: [u32; MAXL],
    pub par: [i32; MAXL],
    pub own: [f64; MAXL],
    pub n: u32,
    pub p0: u64,
}

impl Default for Grown {
    fn default() -> Self {
        Grown {
            ids: [0; MAXL],
            par: [0; MAXL],
            own: [0.0; MAXL],
            n: 0,
            p0: 0,
        }
    }
}

/// A best-first tree of at most `nodes` drafts over the last lattice, on the
/// host; nothing is verified.
///
/// Upstream: `drafter_tree.zig:165  pub fn grown`.
pub fn grown(
    dr: &DrafterView<'_>,
    pending: u32,
    depths: u32,
    nodes: u32,
    mut draw: Option<&mut dyn Draw>,
    p0: u64,
) -> Grown {
    let mut g = Grown {
        p0,
        ..Default::default()
    };
    let mut noise = [[0f64; TOPK]; MAXL];
    let mut temp = 1.0f64;
    if let Some(dw) = draw.as_deref_mut() {
        for dd in 0..depths as usize {
            for j in 0..TOPK {
                noise[dd][j] = dw.gumbel(p0 + 1 + dd as u64, u64::from(dr.cand[dd][j]));
            }
        }
        temp = dw.temperature();
    }
    g.ids[0] = pending;
    let noise_ref = if draw.is_some() { Some(&noise) } else { None };
    g.n = tree_own(
        dr,
        pending,
        nodes.min(MAXL as u32 - 1),
        noise_ref,
        temp,
        &mut g.ids[1..],
        &mut g.par[1..],
        Some(&mut g.own[1..]),
    );
    g
}

/// The first `n` drafts in verified rows: row 0 the pending token, a draft's
/// row its index + 1.
///
/// Upstream: `drafter_tree.zig:183  pub fn treeRows`.
pub fn tree_rows(g: &Grown, n: u32, rows: &mut [i32; MAXL]) {
    rows[0] = 0;
    for i in 1..(n as usize + 1) {
        rows[i] = if g.par[i] < 0 { 0 } else { g.par[i] + 1 };
    }
}

/// The target's walk down the first `nodes` drafts of a grown tree, given its
/// pick at each verified row.
///
/// Upstream: `drafter_tree.zig:189  pub fn follow`.
pub fn follow(
    g: &Grown,
    nodes: u32,
    greedy: &[u32],
    draw: Option<&mut dyn Draw>,
    note: Option<Note<'_>>,
    out: &mut [u32; MAXL],
) -> Round {
    let n = nodes.min(g.n);
    let mut rows = [0i32; MAXL];
    tree_rows(g, n, &mut rows);
    let mut round = Round {
        tokens: Vec::new(),
        terminal: 0,
        drafted: n,
        accepted: 0,
        path: [0; MAXL],
        rows: 0,
    };
    let w = walk(
        &g.ids[..n as usize + 1],
        &rows[..n as usize + 1],
        greedy,
        draw,
        note,
        g.p0,
        &mut round.path,
    );
    for i in 0..w.len as usize {
        out[i] = g.ids[round.path[i] as usize];
    }
    round.tokens = out[..w.len as usize].to_vec();
    round.terminal = w.terminal;
    round.accepted = w.len - 1;
    round.rows = w.len;
    round
}

/// Upstream: `drafter_tree.zig:165  pub const Grown`'s root defaults.
pub fn empty_grown() -> Grown {
    Grown::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: heap pop order is by (score, parent, token, depth), and the
    /// chain/tree/walk helpers follow the highest-scoring draft.
    #[test]
    fn heap_order_and_the_chain_tree_walk_follow_the_policy() {
        let mut h = Heap::default();
        h.push(HeapItem {
            score: 2.0,
            parent: 0,
            token: 5,
            depth: 0,
            own: 0.0,
        });
        h.push(HeapItem {
            score: 1.0,
            parent: 1,
            token: 9,
            depth: 0,
            own: 0.0,
        });
        h.push(HeapItem {
            score: 1.0,
            parent: 0,
            token: 9,
            depth: 1,
            own: 0.0,
        });
        assert_eq!(h.pop().expect("pop").parent, 0);
        assert_eq!(h.pop().expect("pop").parent, 1);
        assert_eq!(h.pop().expect("pop").score, 2.0);
        assert!(h.pop().is_none());

        let mut cand = [[0u32; TOPK]; MAXL];
        let mut unary = [[0f64; TOPK]; MAXL];
        for j in 0..TOPK {
            cand[0][j] = j as u32;
            unary[0][j] = j as f64;
            unary[1][j] = 0.0;
        }
        // zero selector weights: edge is zero, so unary decides
        let sp = vec![0u16; MAXL * RANK];
        let pred = vec![0u8; 4096 * RANK * 2];
        let dr = DrafterView {
            cand: &cand,
            unary: &unary,
            sp: &sp,
            depths: 2,
            pred: &pred,
            succ: &pred,
        };
        assert_eq!(code(&[0x80, 0x3f, 0, 0, 0], 0, 0), 1.0);
        let mut chain_out = [0u32; 2];
        chain(&dr, 7, 2, &mut chain_out);
        let mut tokens = [0u32; MAXL];
        let mut parents = [0i32; MAXL];
        let n = tree(&dr, 7, 3, None, 1.0, &mut tokens, &mut parents);
        assert_eq!(n, 3);
        assert_eq!(tokens[0], 15);
        assert_eq!(parents[0], -1);
        let g = Grown {
            ids: {
                let mut ids = [0u32; MAXL];
                ids[0] = 7;
                ids[1] = 15;
                ids[2] = 3;
                ids
            },
            par: {
                let mut p = [-1i32; MAXL];
                p[1] = -1;
                p[2] = 0;
                p
            },
            own: [0.0; MAXL],
            n: 2,
            p0: 100,
        };
        let mut rows = [0i32; MAXL];
        tree_rows(&g, 2, &mut rows);
        assert_eq!(&rows[..3], &[0, 0, 1]);
        let mut out = [0u32; MAXL];
        let round = follow(&g, 2, &[15, 3, 0], None, None, &mut out);
        assert_eq!(round.tokens, vec![7, 15, 3]);
        assert_eq!(round.terminal, 0);
        assert_eq!(round.accepted, 2);
        assert_eq!(round.rows, 3);
        assert_eq!(round.drafted, 2);
    }
}

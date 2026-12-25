//! Any backend's drafts from a hold's candidates: a chain, the planner's lanes,
//! or a best-first tree (DFlash2, DSpine).
//!
//! Port of `zig/src/core/lanes/draft_tree.zig` (458 lines). Unsafe-free: the
//! upstream `align(1)` byte slices become explicit native-endian reads, so a
//! caller's packed words/table bytes work without alignment.

use crate::sampling::key_bits;
use crate::shape::Shape;
use tensorfold_engine::Sampling;

/// Children a node, the selector's weight, the softmax scale, and the nodes a
/// tree takes by default.
///
/// Upstream: `draft_tree.zig:7-13`.
pub const BRANCH: usize = 4;
pub const EDGE_WEIGHT: f64 = 0.6;
pub const SCALE: f64 = 1.5;
/// A sampled stream's candidates carry the draw's own Gumbel noise at this weight (the 27B engine's draft_tree).
pub const NOISE_WEIGHT: f64 = 0.7;
const DEFAULT_NODES: usize = 15;
/// Candidates a row at most (the arrays the walker sizes by it).
pub const LP_TOP: usize = 20;
const LP_WORDS: usize = 3 + 2 * LP_TOP;

/// Where a row's words hold its candidates: `words` u32 a row, ids from `ids`,
/// f32 logits from `logits`.
///
/// Upstream: `draft_tree.zig:17  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub words: usize,
    pub ids: usize,
    pub logits: usize,
}

impl Default for Layout {
    fn default() -> Layout {
        Layout {
            words: LP_WORDS,
            ids: 2,
            logits: 2 + LP_TOP,
        }
    }
}

/// A backend's rows apart (HIP's downloads): ids and f32 logits `topk` a row,
/// f32 selector projections `rank` a row.
///
/// Upstream: `draft_tree.zig:22  pub const Apart`.
#[derive(Clone, Copy)]
pub struct Apart<'a> {
    pub ids: &'a [u32],
    pub logits: &'a [f32],
    pub projected: &'a [f32],
}

/// A hold's rows: each row's logprob words (ids, then logits at lp_top), its
/// selector projection, the codebooks.
///
/// Upstream: `draft_tree.zig:25  pub const Candidates`.
#[derive(Clone, Default)]
pub struct Candidates<'a> {
    pub words: &'a [u8],
    pub projected: &'a [u8],
    pub topk: usize,
    pub rank: usize,
    pub predecessor: &'a [u16],
    pub successor: &'a [u16],
    /// a sampled stream's rule and its first draft's position: row r's candidates scored as the target's draw at r
    pub sampling: Option<Sampling>,
    pub position: u64,
    /// DSpine: `projected` holds f32 [row][sender][candidate] logits, the sender the row before's candidate (or pending)
    pub table: bool,
    pub layout: Layout,
    pub apart: Option<Apart<'a>>,
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[at * 4..at * 4 + 4]);
    u32::from_ne_bytes(b)
}

fn read_f32(bytes: &[u8], at: usize) -> f32 {
    f32::from_bits(read_u32(bytes, at))
}

/// Row `r`'s logits after `pred` from the table: its sender's row (row 0: any,
/// all hold the pending token's).
///
/// Upstream: `draft_tree.zig:41  fn tableRow`.
fn table_row(c: &Candidates<'_>, r: usize, pred: u32) -> Option<Vec<f32>> {
    let s = if r == 0 {
        0
    } else {
        let mut found = None;
        for j in 0..c.topk {
            if id_at(c, r - 1, j) == pred {
                found = Some(j);
                break;
            }
        }
        found?
    };
    let base = (r * c.topk + s) * c.topk;
    let mut out = Vec::with_capacity(c.topk);
    for j in 0..c.topk {
        out.push(read_f32(c.projected, base + j));
    }
    Some(out)
}

fn bf16(h: u16) -> f64 {
    f64::from(bf32(h))
}

fn bf32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Row `r`'s candidate j's score after `pred`: its table logit, or unary logit
/// plus `weight` x the selector edge.
///
/// Upstream: `draft_tree.zig:49  fn score`.
fn score(c: &Candidates<'_>, r: usize, pred: u32, row: Option<&[f32]>, j: usize, weight: f64) -> f64 {
    let unary = f64::from(logit_at(c, r, j));
    if c.table {
        return row.map(|t| f64::from(t[j])).unwrap_or(unary);
    }
    let id = id_at(c, r, j);
    let hp = match &c.apart {
        Some(a) => Hp::F32(&a.projected[r * c.rank..r * c.rank + c.rank]),
        None => Hp::Bf16Bytes(&c.projected[r * c.rank * 2..(r + 1) * c.rank * 2]),
    };
    selected(c, pred, id, hp, unary, weight)
}

enum Hp<'a> {
    F32(&'a [f32]),
    Bf16Bytes(&'a [u8]),
}

impl Hp<'_> {
    fn wide32(&self, k: usize) -> f32 {
        match self {
            Hp::F32(s) => s[k],
            Hp::Bf16Bytes(bytes) => {
                let mut b = [0u8; 2];
                b.copy_from_slice(&bytes[k * 2..k * 2 + 2]);
                bf32(u16::from_ne_bytes(b))
            }
        }
    }

    fn wide64(&self, k: usize) -> f64 {
        f64::from(self.wide32(k))
    }
}

/// `unary` + `weight` x the selector edge `pred . hp . successor(id)`, `hp` bf16
/// or f32: choice's f32 sums at weight 1.
///
/// Upstream: `draft_tree.zig:61  fn selected`.
fn selected(
    c: &Candidates<'_>,
    pred: u32,
    id: u32,
    hp: Hp<'_>,
    unary: f64,
    weight: f64,
) -> f64 {
    if weight == 1.0 {
        let mut edge: f32 = 0.0;
        for k in 0..c.rank {
            edge += bf32(c.predecessor[pred as usize * c.rank + k])
                * hp.wide32(k)
                * bf32(c.successor[id as usize * c.rank + k]);
        }
        f64::from(unary as f32 + edge)
    } else {
        let mut edge: f64 = 0.0; // chancesAfter's f64 sums
        for k in 0..c.rank {
            edge += bf16(c.predecessor[pred as usize * c.rank + k])
                * hp.wide64(k)
                * bf16(c.successor[id as usize * c.rank + k]);
        }
        unary + weight * edge
    }
}

/// The kernel's 24-bit uniform in (0, 1): `(top 24 key bits + 0.5) / 2^24` in float32.
///
/// Upstream: `gpu_rule.zig:35  pub fn uniform24`.
fn uniform24(seed: u64, position: u32, id: u32) -> f32 {
    let x = key_bits(seed, u64::from(position), u64::from(id));
    let top = (x >> 40) as u32;
    (top as f32 + 0.5) * (1.0 / 16_777_216.0)
}

/// A candidate's score as the target's draw sees it: its logit at the stream's
/// temperature plus the draw's noise.
///
/// Upstream: `draft_tree.zig:84  fn drawn`.
fn drawn(c: &Candidates<'_>, r: usize, token: u32, logit: f64) -> f64 {
    let Some(s) = c.sampling else {
        return logit;
    };
    let u = uniform24(s.seed, (c.position + r as u64) as u32, token)
        .min(f32::from_bits(0x3F7F_FFFF)) as f64;
    logit / s.temperature.max(1e-6) + NOISE_WEIGHT * -(-u.ln()).ln()
}

/// A tree's nodes at most under `most_window` rows: 0 for chains and lane trees
/// (`no_trees`, TF_DRAFT_NODES=0).
///
/// Upstream: `draft_tree.zig:92  pub fn nodes`.
pub fn nodes(most_window: usize, no_trees: bool) -> Result<usize, crate::Error> {
    if no_trees {
        return Ok(0);
    }
    let n = match std::env::var("TF_DRAFT_NODES") {
        Ok(v) => v.parse::<usize>().map_err(|_| {
            crate::Error::Backend(format!("TF_DRAFT_NODES: invalid value {v:?}"))
        })?,
        Err(std::env::VarError::NotPresent) => DEFAULT_NODES,
        Err(e) => return Err(crate::Error::Backend(format!("TF_DRAFT_NODES: {e}"))),
    };
    Ok(n.min(most_window.saturating_sub(1)))
}

/// Offered tree nodes (parent row kept) and landed ones by own log-chance in
/// half-nat bins, greedy then every round's.
///
/// Upstream: `draft_tree.zig:99  pub const Landing`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landing {
    counts: [[[f64; 2]; 16]; 2],
}

impl Default for Landing {
    fn default() -> Landing {
        Landing {
            counts: [[[0.0; 2]; 16]; 2],
        }
    }
}

impl Landing {
    fn bin(own: f64) -> usize {
        ((-own / 0.5).max(0.0).floor() as usize).min(15)
    }

    /// Upstream: `draft_tree.zig:104  pub fn observe`.
    pub fn observe(&mut self, sampled: bool, own: f64, landed: bool) {
        for table in &mut self.counts[usize::from(sampled)..] {
            let x = &mut table[Self::bin(own)];
            x[0] += 1.0;
            if landed {
                x[1] += 1.0;
            }
        }
    }

    /// Upstream: `draft_tree.zig:112  pub fn chance`.
    pub fn chance(&self, sampled: bool, own: f64) -> f64 {
        let x = self.counts[usize::from(sampled)][Self::bin(own)];
        (x[1] + 2.0 * own.exp()) / (x[0] + 2.0)
    }

    /// A verified window's offered nodes (the first `offered`, node i at row
    /// i + 1) against the rows it kept.
    ///
    /// Upstream: `draft_tree.zig:118  pub fn observeTree`.
    pub fn observe_tree(
        &mut self,
        sampled: bool,
        parents: &[i32],
        own: &[f64],
        offered: usize,
        kept: &[u32],
    ) {
        let n = offered.min(parents.len()).min(own.len());
        for i in 0..n {
            let p = parents[i];
            let parent_row: u32 = if p < 0 { 0 } else { (p + 1) as u32 };
            if !kept.contains(&parent_row) {
                continue;
            }
            let row = (i + 1) as u32;
            self.observe(sampled, own[i], kept.contains(&row));
        }
    }

    #[cfg(test)]
    fn counts(&self) -> [[[f64; 2]; 16]; 2] {
        self.counts
    }
}

/// Row `r`'s `rank`th candidate after `pred`: unary logit + pred . projected .
/// successor, ties to the earlier one.
///
/// Upstream: `draft_tree.zig:133  fn choice`.
fn choice(c: &Candidates<'_>, r: usize, pred: u32, rank: usize) -> u32 {
    let row = if c.table { table_row(c, r, pred) } else { None };
    let mut scores = [0f32; LP_TOP];
    for (j, slot) in scores.iter_mut().enumerate().take(c.topk) {
        *slot = drawn(c, r, id_at(c, r, j), score(c, r, pred, row.as_deref(), j, 1.0)) as f32;
    }
    let mut taken = [false; LP_TOP];
    let mut pick: usize = 0;
    for _ in 0..=rank {
        let mut best = f32::NEG_INFINITY;
        pick = 0;
        for (j, (taken_j, score_j)) in taken
            .iter()
            .zip(scores.iter())
            .take(c.topk)
            .enumerate()
        {
            if !*taken_j && *score_j > best {
                best = *score_j;
                pick = j;
            }
        }
        taken[pick] = true;
    }
    id_at(c, r, pick)
}

/// The path through the rows' candidates: each row's best after the one before.
///
/// Upstream: `draft_tree.zig:148  pub fn chain`.
pub fn chain(c: &Candidates<'_>, pending: u32, out: &mut [u32]) {
    let mut pred = pending;
    for (r, o) in out.iter_mut().enumerate() {
        *o = choice(c, r, pred, 0);
        pred = *o;
    }
}

/// The planner's lanes in order: lane i the rank-r candidate at its depth's row
/// after its parent lane's token.
///
/// Upstream: `draft_tree.zig:158  pub fn lanesOf`.
pub fn lanes_of(
    c: &Candidates<'_>,
    pending: u32,
    rows: usize,
    l: &Shape,
    out: &mut [u32],
) -> Result<(), crate::Error> {
    for i in 0..l.parents.len() {
        let par = l.parents[i];
        let depth = l.depths[i] as usize;
        let rank = l.ranks[i] as usize;
        if depth >= rows || rank >= c.topk || par >= i as i32 {
            return Err(crate::Error::BadLanes);
        }
        out[i] = choice(
            c,
            depth,
            if par < 0 { pending } else { out[par as usize] },
            rank,
        );
    }
    Ok(())
}

fn id_at(c: &Candidates<'_>, r: usize, j: usize) -> u32 {
    if let Some(a) = &c.apart {
        return a.ids[r * c.topk + j];
    }
    let at = r * c.layout.words + c.layout.ids + j;
    read_u32(c.words, at)
}

fn logit_at(c: &Candidates<'_>, r: usize, j: usize) -> f32 {
    if let Some(a) = &c.apart {
        return a.logits[r * c.topk + j];
    }
    let at = r * c.layout.words + c.layout.logits + j;
    read_f32(c.words, at)
}

/// Row `r`'s candidates after `pred` as log-chances: softmax of
/// `(unary + edge x selector) / scale`.
///
/// Upstream: `draft_tree.zig:182  fn chancesAfter`.
fn chances_after(c: &Candidates<'_>, r: usize, pred: u32, out: &mut [f64; LP_TOP]) {
    let row = if c.table { table_row(c, r, pred) } else { None };
    let mut most = f64::NEG_INFINITY;
    for (j, slot) in out.iter_mut().enumerate().take(c.topk) {
        *slot = drawn(c, r, id_at(c, r, j), score(c, r, pred, row.as_deref(), j, EDGE_WEIGHT))
            / if c.table { 1.0 } else { SCALE };
        most = most.max(*slot);
    }
    let mut total: f64 = 0.0;
    for &v in out.iter().take(c.topk) {
        total += (v - most).exp();
    }
    let log_total = most + total.ln();
    for slot in out.iter_mut().take(c.topk) {
        *slot -= log_total;
    }
}

/// One recorded insertion; sequence and priority bits let replay reject loss
/// and reordering.
///
/// Upstream: `draft_tree.zig:205  pub const GrowNode`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrowNode {
    pub sequence: u32,
    pub cost: f64,
    pub parent: i32,
    pub token: u32,
    pub row: usize,
    pub own: f64,
}

/// Upstream: `draft_tree.zig:206  pub const GrowTrace`.
pub struct GrowTrace<'a> {
    pub nodes: &'a mut [GrowNode],
    pub len: usize,
    pub expected: usize,
    pub overflow: bool,
}

impl<'a> GrowTrace<'a> {
    pub fn new(nodes: &'a mut [GrowNode]) -> GrowTrace<'a> {
        GrowTrace {
            nodes,
            len: 0,
            expected: 0,
            overflow: false,
        }
    }
}

/// Up to `most` nodes best first, with no trace branch in the ordinary
/// specialization.
///
/// Upstream: `draft_tree.zig:209  pub inline fn grow`.
pub fn grow<const MOST_WINDOW: usize>(
    c: &Candidates<'_>,
    pending: u32,
    rows: usize,
    most: usize,
    tokens: &mut [u32],
    parents: &mut [i32],
    own: &mut [f64],
) -> usize {
    grow_impl::<MOST_WINDOW>(c, pending, rows, most, tokens, parents, own, None)
}

/// The traced compile-time specialization records every insertion after
/// selection computes it.
///
/// Upstream: `draft_tree.zig:214  pub fn growTraced`.
#[allow(clippy::too_many_arguments)]
pub fn grow_traced<const MOST_WINDOW: usize>(
    c: &Candidates<'_>,
    pending: u32,
    rows: usize,
    most: usize,
    tokens: &mut [u32],
    parents: &mut [i32],
    own: &mut [f64],
    trace: &mut GrowTrace<'_>,
) -> usize {
    grow_impl::<MOST_WINDOW>(
        c,
        pending,
        rows,
        most,
        tokens,
        parents,
        own,
        Some(trace),
    )
}

#[derive(Clone, Copy)]
struct OpenNode {
    cost: f64,
    parent: i32,
    token: u32,
    row: usize,
    own: f64,
}

fn open_less(o: &OpenNode, b: &OpenNode) -> bool {
    o.cost < b.cost
        || (o.cost == b.cost
            && (o.parent < b.parent
                || (o.parent == b.parent
                    && (o.token < b.token || (o.token == b.token && o.row < b.row)))))
}

#[allow(clippy::too_many_arguments)]
fn grow_impl<const MOST_WINDOW: usize>(
    c: &Candidates<'_>,
    pending: u32,
    rows: usize,
    most: usize,
    tokens: &mut [u32],
    parents: &mut [i32],
    own: &mut [f64],
    mut trace: Option<&mut GrowTrace<'_>>,
) -> usize {
    let cap = BRANCH * (MOST_WINDOW + 1);
    let mut open = vec![
        OpenNode {
            cost: 0.0,
            parent: 0,
            token: 0,
            row: 0,
            own: 0.0,
        };
        cap
    ];
    let mut n_open: usize = 0;
    let mut count: usize = 0;
    let mut pred = pending;
    let mut parent: i32 = -1;
    let mut row: usize = 0;
    let mut path: f64 = 0.0;
    let limit = most.min(tokens.len());
    loop {
        // the node just taken (or the pending token) opens its best children on the next row
        if row < rows {
            let mut lc = [0f64; LP_TOP];
            chances_after(c, row, pred, &mut lc);
            let mut order: Vec<usize> = (0..c.topk).collect();
            order.sort_by(|&a, &b| {
                if lc[a] > lc[b] || (lc[a] == lc[b] && a < b) {
                    std::cmp::Ordering::Less
                } else if lc[a] < lc[b] || (lc[a] == lc[b] && a > b) {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Equal
                }
            });
            for &j in &order[..BRANCH.min(c.topk)] {
                if !lc[j].is_finite() || n_open == cap {
                    break;
                }
                let inserted = OpenNode {
                    cost: path - lc[j],
                    parent,
                    token: id_at(c, row, j),
                    row,
                    own: lc[j],
                };
                if let Some(tr) = trace.as_deref_mut() {
                    tr.expected += 1;
                    if tr.len == tr.nodes.len() {
                        tr.overflow = true;
                    } else {
                        tr.nodes[tr.len] = GrowNode {
                            sequence: tr.len as u32,
                            cost: inserted.cost,
                            parent: inserted.parent,
                            token: inserted.token,
                            row: inserted.row,
                            own: inserted.own,
                        };
                        tr.len += 1;
                    }
                }
                open[n_open] = inserted;
                n_open += 1;
            }
        }
        if count == limit || n_open == 0 {
            break;
        }
        let mut best: usize = 0;
        for i in 1..n_open {
            if open_less(&open[i], &open[best]) {
                best = i;
            }
        }
        let node = open[best];
        open[best] = open[n_open - 1];
        n_open -= 1;
        tokens[count] = node.token;
        parents[count] = node.parent;
        own[count] = node.own;
        pred = node.token;
        parent = count as i32;
        row = node.row + 1;
        path = node.cost;
        count += 1;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes_u32(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_ne_bytes()).collect()
    }

    fn bytes_f32(words: &[f32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_ne_bytes()).collect()
    }

    fn bytes_u16(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_ne_bytes()).collect()
    }

    fn approx(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "{a} != {b}");
    }

    /// Mirrors `draft_tree.zig:346` test "landing: a node is offered when its
    /// parent's row is kept, and landed when its own is".
    #[test]
    fn landing_offers_when_the_parents_row_is_kept_and_lands_when_its_own_is() {
        let mut l = Landing::default();
        l.observe_tree(false, &[-1, -1, 0], &[-0.1, -1.2, -0.3], 3, &[0, 1, 3]);
        assert_eq!(l.counts()[0][0][0], 2.0);
        assert_eq!(l.counts()[0][0][1], 2.0);
        assert_eq!(l.counts()[0][2][0], 1.0);
        assert_eq!(l.counts()[0][2][1], 0.0);
        assert_eq!(l.counts()[0], l.counts()[1]);
        l.observe_tree(true, &[-1], &[-0.1], 1, &[0]);
        assert!(l.chance(true, -0.1) < l.chance(false, -0.1));
        approx(
            l.chance(false, -0.1),
            (2.0 + 2.0 * (-0.1f64).exp()) / 4.0,
            1e-12,
        );
    }

    /// Mirrors `draft_tree.zig:360` test "best first: a node's children follow it,
    /// the cheapest open node first, chances that sum to one a row".
    #[test]
    fn best_first_opens_children_by_cheapest_and_chances_sum_to_one() {
        let rank = 1;
        let mut words = vec![0u32; 2 * LP_WORDS];
        let unary = [[3f32, 1.0, 0.0, -1.0], [2.0, 2.0, -5.0, -5.0]];
        for r in 0..2 {
            for j in 0..4 {
                words[r * LP_WORDS + 2 + j] = (10 * r + j) as u32;
                words[r * LP_WORDS + 2 + LP_TOP + j] = unary[r][j].to_bits();
            }
        }
        let wb = bytes_u32(&words);
        let zeros = [0u16; 32];
        let pb = bytes_u16(&zeros[0..2]);
        let c = Candidates {
            words: &wb,
            projected: &pb,
            topk: 4,
            rank,
            predecessor: &zeros,
            successor: &zeros,
            ..Candidates::default()
        };
        let mut lc = [0f64; LP_TOP];
        chances_after(&c, 0, 0, &mut lc);
        let mut total = 0.0;
        for &v in &lc[0..4] {
            total += v.exp();
        }
        approx(total, 1.0, 1e-12);
        let mut tokens = [0u32; 6];
        let mut parents = [0i32; 6];
        let mut own = [0f64; 6];
        let n = grow::<64>(&c, 5, 2, 6, &mut tokens, &mut parents, &mut own);
        assert_eq!(n, 6);
        assert_eq!(tokens[0], 0);
        assert_eq!(parents[0], -1);
        for i in 0..n {
            assert!(parents[i] < i as i32);
            assert_eq!(parents[i] >= 0, tokens[i] >= 10);
        }
    }

    /// Mirrors `draft_tree.zig:386` test "DSpine table: each row's pick follows its
    /// sender's row; unary logits alone (no second pass) pick otherwise".
    #[test]
    fn dspine_table_picks_follow_the_senders_row() {
        let mut words = vec![0u32; 2 * LP_WORDS];
        for r in 0..2 {
            for j in 0..2 {
                words[r * LP_WORDS + 2 + j] = (10 * (r + 1) + j) as u32;
                words[r * LP_WORDS + 2 + LP_TOP + j] =
                    (if j == 0 { 1f32 } else { 0f32 }).to_bits();
            }
        }
        let wb = bytes_u32(&words);
        let table: [[[f32; 2]; 2]; 2] = [[[1.0, 0.0], [1.0, 0.0]], [[0.0, 2.0], [3.0, 0.0]]];
        let flat: Vec<f32> = table.iter().flatten().flatten().copied().collect();
        let tb = bytes_f32(&flat);
        let none = [0u16; 1];
        let mut c = Candidates {
            words: &wb,
            projected: &tb,
            topk: 2,
            rank: 1,
            predecessor: &none,
            successor: &none,
            table: true,
            ..Candidates::default()
        };
        let mut out = [0u32; 2];
        chain(&c, 7, &mut out);
        assert_eq!(out, [10, 21]);
        let shape = Shape {
            parents: vec![-1, 0],
            depths: vec![0, 1],
            ranks: vec![1, 0],
            expected: 0.0,
        };
        lanes_of(&c, 7, 2, &shape, &mut out).unwrap();
        assert_eq!(out, [11, 20]);
        let mut lc = [0f64; LP_TOP];
        chances_after(&c, 1, 10, &mut lc);
        approx(lc[0], -2.0 - (1.0 + (-2.0f64).exp()).ln(), 1e-12);
        c.table = false;
        let nb = bytes_u16(&none);
        c.projected = &nb;
        c.rank = 0;
        chain(&c, 7, &mut out);
        assert_eq!(out, [10, 20]);
    }

    fn expect_grow_trace<const MOST_WINDOW: usize>(
        c: &Candidates<'_>,
        pending: u32,
        rows: usize,
        most: usize,
        capture: &GrowTrace<'_>,
    ) {
        let mut open = Vec::new();
        let mut count = 0usize;
        let mut event = 0usize;
        let mut pred = pending;
        let mut parent: i32 = -1;
        let mut row = 0usize;
        let mut path = 0f64;
        loop {
            if row < rows {
                let mut lc = [0f64; LP_TOP];
                chances_after(c, row, pred, &mut lc);
                let mut order: Vec<usize> = (0..c.topk).collect();
                order.sort_by(|&a, &b| {
                    if lc[a] > lc[b] || (lc[a] == lc[b] && a < b) {
                        std::cmp::Ordering::Less
                    } else if lc[a] < lc[b] || (lc[a] == lc[b] && a > b) {
                        std::cmp::Ordering::Greater
                    } else {
                        std::cmp::Ordering::Equal
                    }
                });
                for &j in &order[..BRANCH.min(c.topk)] {
                    if !lc[j].is_finite()
                        || open.len() >= BRANCH * (MOST_WINDOW + 1)
                    {
                        break;
                    }
                    let inserted = GrowNode {
                        sequence: event as u32,
                        cost: path - lc[j],
                        parent,
                        token: id_at(c, row, j),
                        row,
                        own: lc[j],
                    };
                    assert!(event < capture.nodes.len());
                    let actual = capture.nodes[event];
                    assert_eq!(inserted.sequence, actual.sequence);
                    assert_eq!(inserted.parent, actual.parent);
                    assert_eq!(inserted.token, actual.token);
                    assert_eq!(inserted.row, actual.row);
                    assert_eq!(inserted.own.to_bits(), actual.own.to_bits());
                    assert_eq!(inserted.cost.to_bits(), actual.cost.to_bits());
                    open.push(OpenNode {
                        cost: inserted.cost,
                        parent: inserted.parent,
                        token: inserted.token,
                        row: inserted.row,
                        own: inserted.own,
                    });
                    event += 1;
                }
            }
            if count == most || open.is_empty() {
                break;
            }
            let mut best = 0;
            for i in 1..open.len() {
                if open_less(&open[i], &open[best]) {
                    best = i;
                }
            }
            let node = open.swap_remove(best);
            pred = node.token;
            parent = count as i32;
            row = node.row + 1;
            path = node.cost;
            count += 1;
        }
        assert_eq!(capture.len, event);
        assert_eq!(capture.expected, event);
    }

    /// Mirrors `draft_tree.zig:416` test "rows apart walk as their words do: a
    /// chain, the planner's lanes and a grown tree, greedy and sampled".
    #[test]
    fn rows_apart_walk_as_their_words_do() {
        #[allow(non_upper_case_globals)]
        const rank: usize = 2;
        let mut words = vec![0u32; 2 * LP_WORDS];
        let mut ids_apart = [0u32; 8];
        let mut logits_apart = [0f32; 8];
        let unary = [[3f32, 2.5, 0.0, -1.0], [2.0, 1.5, -5.0, 1.0]];
        for r in 0..2 {
            for j in 0..4 {
                ids_apart[r * 4 + j] = (4 * r + j) as u32;
                logits_apart[r * 4 + j] = unary[r][j];
                words[r * LP_WORDS + 2 + j] = ids_apart[r * 4 + j];
                words[r * LP_WORDS + 2 + LP_TOP + j] = unary[r][j].to_bits();
            }
        }
        let wb = bytes_u32(&words);
        let hp = [0x3f80u16, 0xbfc0, 0x4000, 0x3f00];
        let hp_bytes = bytes_u16(&hp);
        let hp_apart: Vec<f32> = hp.iter().map(|&h| bf32(h)).collect();
        let mut books = [0u16; 8 * rank];
        for (i, b) in books.iter_mut().enumerate() {
            let v = ((i % 5) as f32) * 0.5 - 1.0;
            *b = (v.to_bits() >> 16) as u16;
        }
        let shape = Shape {
            parents: vec![-1, -1, 0],
            depths: vec![0, 0, 1],
            ranks: vec![0, 1, 0],
            expected: 0.0,
        };
        for sampling in [
            None,
            Some(Sampling {
                seed: 3,
                temperature: 0.8,
                ..Sampling::default()
            }),
        ] {
            let a = Candidates {
                words: &wb,
                projected: &hp_bytes,
                topk: 4,
                rank,
                predecessor: &books,
                successor: &books,
                sampling,
                position: 9,
                ..Candidates::default()
            };
            let b = Candidates {
                words: &[],
                projected: &[],
                topk: 4,
                rank,
                predecessor: &books,
                successor: &books,
                sampling,
                position: 9,
                apart: Some(Apart {
                    ids: &ids_apart,
                    logits: &logits_apart,
                    projected: &hp_apart,
                }),
                ..Candidates::default()
            };
            let mut x = [0u32; 3];
            let mut y = [0u32; 3];
            chain(&a, 6, &mut x[0..2]);
            chain(&b, 6, &mut y[0..2]);
            assert_eq!(x[0..2], y[0..2]);
            lanes_of(&a, 6, 2, &shape, &mut x).unwrap();
            lanes_of(&b, 6, 2, &shape, &mut y).unwrap();
            assert_eq!(x, y);
            let mut tokens = [[0u32; 6]; 2];
            let mut parents = [[0i32; 6]; 2];
            let mut own = [[0f64; 6]; 2];
            let n = grow::<64>(
                &a,
                6,
                2,
                6,
                &mut tokens[0],
                &mut parents[0],
                &mut own[0],
            );
            let mut captured = [GrowNode {
                sequence: 0,
                cost: 0.0,
                parent: 0,
                token: 0,
                row: 0,
                own: 0.0,
            }; BRANCH * 65];
            let mut capture = GrowTrace::new(&mut captured);
            assert_eq!(
                n,
                grow_traced::<64>(
                    &b,
                    6,
                    2,
                    6,
                    &mut tokens[1],
                    &mut parents[1],
                    &mut own[1],
                    &mut capture,
                )
            );
            assert_eq!(tokens[0][0..n], tokens[1][0..n]);
            assert_eq!(parents[0][0..n], parents[1][0..n]);
            assert_eq!(own[0][0..n], own[1][0..n]);
            assert!(!capture.overflow);
            assert!(capture.len > n);
            expect_grow_trace::<64>(&b, 6, 2, 6, &capture);
        }
    }
}

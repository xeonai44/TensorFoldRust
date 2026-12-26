//! Parent-conditioned DFlash tree search leaves all target verification and
//! keyed draws authoritative.
//!
//! Port of `zig/src/families/dflash/selector.zig` (147 lines). Zig's opaque
//! `Noise` pointer becomes a safe object-safe [`Noise`] trait; the port has no
//! allocator arguments and owns the [`Tree`] arrays in `Vec`s.

use crate::config;
use crate::operators::{self, Lattice};
use crate::weights::{Graph, TensorRef};
use tensorfold_core::dflash_checkpoint::DType;

/// Why a selection was refused.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    Config(config::Error),
    Operators(operators::Error),
    BadDraftParents,
    DraftCodebookShape,
    DraftCodebookFinite,
    DraftScoreFinite,
    BadDraftSelector,
    BadDraftCosts,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(e) => e.fmt(f),
            Error::Operators(e) => e.fmt(f),
            Error::BadDraftParents => f.write_str("BadDraftParents"),
            Error::DraftCodebookShape => f.write_str("DraftCodebookShape"),
            Error::DraftCodebookFinite => f.write_str("DraftCodebookFinite"),
            Error::DraftScoreFinite => f.write_str("DraftScoreFinite"),
            Error::BadDraftSelector => f.write_str("BadDraftSelector"),
            Error::BadDraftCosts => f.write_str("BadDraftCosts"),
            Error::Overflow => f.write_str("Overflow"),
        }
    }
}

impl std::error::Error for Error {}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        Error::Config(e)
    }
}

impl From<operators::Error> for Error {
    fn from(e: operators::Error) -> Self {
        Error::Operators(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// A keyed draw for one (row, token) pair
/// (upstream `selector.zig:5  pub const Noise`).
pub trait Noise {
    /// The draw's noise for `(first, token)`; an error aborts the proposal.
    fn draw(&mut self, first: u64, token: u32) -> Result<f64>;
}

/// Tree search options (upstream `selector.zig:6  pub const Options`).
pub struct Options {
    pub nodes: u32,
    pub children: u32,
    pub tau: f64,
    pub edge: f64,
    pub noise_weight: f64,
    pub temperature: f64,
    pub noise: Option<Box<dyn Noise>>,
    pub costs: Vec<f64>,
    pub overhead_ms: f64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            nodes: 15,
            children: 4,
            tau: 1.5,
            edge: 0.6,
            noise_weight: 0.7,
            temperature: 1.0,
            noise: None,
            costs: Vec::new(),
            overhead_ms: 0.0,
        }
    }
}

/// A proposed draft tree (upstream `selector.zig:7  pub const Tree`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub scores: Vec<f64>,
}

impl Tree {
    /// Shift every parent by one slot with a real pending root at index 0
    /// (upstream `selector.zig:18  pub fn verifyParents`).
    ///
    /// # Errors
    /// [`Error::BadDraftParents`] for a parent below -1 or at/after its child.
    pub fn verify_parents(&self) -> Result<Vec<i32>> {
        let mut parents = Vec::with_capacity(self.parents.len() + 1);
        parents.push(-1);
        for (i, &p) in self.parents.iter().enumerate() {
            if p < -1 || p >= i as i32 {
                return Err(Error::BadDraftParents);
            }
            parents.push(p + 1);
        }
        Ok(parents)
    }
}

/// One candidate node in the frontier
/// (upstream `selector.zig:31  const Node`).
#[derive(Clone, Copy, Debug)]
struct Node {
    score: f64,
    parent: i32,
    token: u32,
    depth: u32,
}

/// Frontier ordering: higher score first, then lower parent, then lower token
/// (upstream `selector.zig:32  fn before`).
fn before(a: &Node, b: &Node) -> bool {
    a.score > b.score
        || (a.score == b.score
            && (a.parent < b.parent || (a.parent == b.parent && a.token < b.token)))
}

/// A BF16 codebook value at (row, column)
/// (upstream `selector.zig:35  fn native`).
fn native(t: &TensorRef<'_>, row: u32, column: u32) -> Result<f64> {
    let index = (row as usize)
        .checked_mul(t.shape[1])
        .and_then(|v| v.checked_add(column as usize))
        .ok_or(Error::DraftCodebookShape)?;
    let at = index.checked_mul(2).ok_or(Error::DraftCodebookShape)?;
    if at + 2 > t.data.len() {
        return Err(Error::DraftCodebookShape);
    }
    let bits = u16::from_le_bytes([t.data[at], t.data[at + 1]]);
    let value = f32::from_bits(u32::from(bits) << 16);
    if !value.is_finite() {
        return Err(Error::DraftCodebookFinite);
    }
    Ok(f64::from(value))
}

/// The bilinear codebook score of one edge
/// (upstream `selector.zig:43  fn edges`).
fn edges(
    g: &Graph<'_>,
    lattice: &Lattice,
    parent: u32,
    token: u32,
    depth: u32,
) -> Result<f64> {
    let mut sum: f64 = 0.0;
    let at = depth as usize * lattice.rank as usize;
    for r in 0..g.config.rank as usize {
        let predecessor = native(&g.predecessor, parent, r as u32)?;
        let successor = native(&g.successor, token, r as u32)?;
        sum += predecessor * f64::from(lattice.projected[at + r]) * successor;
    }
    Ok(sum)
}

/// Expand one depth's candidates into the frontier
/// (upstream `selector.zig:49  fn expand`).
#[allow(clippy::too_many_arguments)]
fn expand(
    g: &Graph<'_>,
    lattice: &Lattice,
    options: &mut Options,
    first: u64,
    parent_token: u32,
    parent: i32,
    depth: u32,
    cumulative: f64,
    frontier: &mut Vec<Node>,
) -> Result<()> {
    let topk = lattice.topk as usize;
    let mut scores = [0.0f64; 16];
    let mut order = [0u32; 16];
    let temperature = if options.noise.is_some() {
        options.temperature.max(1e-6)
    } else {
        1.0
    };
    let row = depth as usize * topk;
    let mut maximum = f64::NEG_INFINITY;
    for i in 0..topk {
        let token = lattice.candidates[row + i];
        let mut score = f64::from(lattice.unary[row + i]) / temperature
            + options.edge * edges(g, lattice, parent_token, token, depth)? / temperature;
        if let Some(noise) = options.noise.as_mut() {
            let draw_first = first.checked_add(u64::from(depth)).ok_or(Error::Overflow)?;
            score += options.noise_weight * noise.draw(draw_first, token)?;
        }
        score /= options.tau;
        if !score.is_finite() {
            return Err(Error::DraftScoreFinite);
        }
        scores[i] = score;
        order[i] = i as u32;
        maximum = maximum.max(score);
    }
    let mut denominator: f64 = 0.0;
    for score in &mut scores[..topk] {
        *score -= maximum;
        denominator += score.exp();
    }
    let normalizer = denominator.ln();
    for score in &mut scores[..topk] {
        *score -= normalizer;
    }
    order[..topk].sort_by(|&a, &b| {
        let (a, b) = (a as usize, b as usize);
        match scores[a].partial_cmp(&scores[b]) {
            Some(std::cmp::Ordering::Greater) => std::cmp::Ordering::Less,
            Some(std::cmp::Ordering::Less) => std::cmp::Ordering::Greater,
            _ => a.cmp(&b),
        }
    });
    let children = options.children.min(lattice.topk) as usize;
    for &i in &order[..children] {
        let i = i as usize;
        frontier.push(Node {
            score: cumulative + scores[i],
            parent,
            token: lattice.candidates[row + i],
            depth,
        });
    }
    Ok(())
}

/// Propose a parent-closed draft tree, optionally optimized by measured costs
/// (upstream `selector.zig:85  pub fn propose`).
///
/// # Errors
/// Any config, codebook, selector, cost or score refusal.
#[allow(clippy::too_many_arguments)]
pub fn propose(
    g: &Graph<'_>,
    lattice: &Lattice,
    anchor: u32,
    first_position: u64,
    mut options: Options,
) -> Result<Tree> {
    g.config.check()?;
    // a v1 draft has no codebooks (rank 0): its edges score nothing and its tree follows each depth's marginals
    if g.config.rank > 0 {
        for t in [&g.predecessor, &g.successor] {
            if t.dtype != DType::BF16
                || t.shape.len() != 2
                || t.shape[0] != g.config.vocab as usize
                || t.shape[1] != g.config.rank as usize
            {
                return Err(Error::DraftCodebookShape);
            }
        }
    }
    lattice.check(&g.config)?;
    if anchor >= g.config.vocab
        || options.nodes > 63
        || options.children == 0
        || options.children > 16
        || lattice.topk > 16
        || !options.tau.is_finite()
        || options.tau <= 0.0
        || !options.edge.is_finite()
        || !options.noise_weight.is_finite()
        || !options.temperature.is_finite()
        || options.temperature <= 0.0
    {
        return Err(Error::BadDraftSelector);
    }
    if !options.overhead_ms.is_finite() || options.overhead_ms < 0.0 {
        return Err(Error::BadDraftCosts);
    }
    if !options.costs.is_empty() {
        if options.costs.len() <= options.nodes as usize {
            return Err(Error::BadDraftCosts);
        }
        for ms in &options.costs {
            if !ms.is_finite() || *ms <= 0.0 {
                return Err(Error::BadDraftCosts);
            }
        }
    }
    // At most sixteen roots and sixteen children for each of the sixty-three selected nodes.
    let mut frontier: Vec<Node> = Vec::with_capacity(16 * 64);
    let mut tokens = [0u32; 63];
    let mut parents = [0i32; 63];
    let mut scores = [0.0f64; 63];
    if options.nodes > 0 {
        expand(
            g,
            lattice,
            &mut options,
            first_position,
            anchor,
            -1,
            0,
            0.0,
            &mut frontier,
        )?;
    }
    let mut count: usize = 0;
    while !frontier.is_empty() && count < options.nodes as usize {
        let mut best: usize = 0;
        for (i, node) in frontier.iter().enumerate().skip(1) {
            if before(node, &frontier[best]) {
                best = i;
            }
        }
        let node = frontier.swap_remove(best);
        tokens[count] = node.token;
        parents[count] = node.parent;
        scores[count] = node.score;
        let me = count;
        count += 1;
        if node.depth + 1 < lattice.depth {
            expand(
                g,
                lattice,
                &mut options,
                first_position,
                node.token,
                me as i32,
                node.depth + 1,
                node.score,
                &mut frontier,
            )?;
        }
    }
    // Each included path contributes its probability to expected accepted depth; every prefix is parent-closed.
    if !options.costs.is_empty() {
        let mut best: usize = 0;
        let mut expected: f64 = 1.0;
        let mut rate = expected / (options.costs[0] + options.overhead_ms);
        for (i, &score) in scores[..count].iter().enumerate() {
            expected += score.exp();
            let next = expected / (options.costs[i + 1] + options.overhead_ms);
            if next > rate {
                rate = next;
                best = i + 1;
            }
        }
        count = best;
    }
    Ok(Tree {
        tokens: tokens[..count].to_vec(),
        parents: parents[..count].to_vec(),
        scores: scores[..count].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    /// Mirrors `selector.zig:139  test "draft roots shift to pending row while descendants retain topology"`.
    #[test]
    fn draft_roots_shift_to_pending_row_while_descendants_retain_topology() {
        let t = Tree {
            tokens: vec![],
            parents: vec![-1, -1, 0, 2],
            scores: vec![],
        };
        let parents = t.verify_parents().unwrap();
        assert_eq!(parents, [-1, 0, 0, 1, 3]);
    }

    /// Port-added: a tiny lattice selects one root and one child per
    /// depth in score order, and root nodes stay parent-closed.
    #[test]
    fn a_tiny_lattice_builds_a_parent_closed_tree() {
        let store = fixtures::Store::init();
        let graph = store.graph().unwrap();
        let lattice = Lattice {
            depth: 2,
            topk: 2,
            rank: 16,
            candidates: vec![3, 4, 5, 6],
            unary: vec![2.0, 1.0, 2.0, 1.0],
            projected: vec![0.0; 32],
        };
        let options = Options {
            nodes: 2,
            children: 1,
            ..Options::default()
        };
        let tree = propose(&graph, &lattice, 1, 7, options).unwrap();
        assert_eq!(tree.tokens.len(), 2);
        assert_eq!(tree.parents, [-1, 0]);
        assert_eq!(tree.tokens[0], 3);
        let checked = tree.verify_parents().unwrap();
        assert_eq!(checked, [-1, 0, 1]);
    }
}

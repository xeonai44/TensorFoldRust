//! The draft operator contracts: shapes, preparation claims, and the
//! parent-conditioned tree search over the codebooks.
//!
//! Port of `zig/src/families/qwen27/dflash/operators.zig`'s host contracts
//! (the Preparation/View/Lattice shapes upstream's adapters check) and
//! `selector.zig` (123 lines) — the tree search whole, with the Ops vtable
//! following with the runtime tranches.

use crate::dflash::config::Config;
use crate::dflash::weights::Graph;
use tensorfold_safetensors::Tensor;

/// Why a draft operator or selector refused (upstream operators.zig /
/// selector.zig's error sets).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    DraftPreparationUnqualified,
    DraftOperatorShape,
    DraftLatticeShape,
    DraftCandidateId,
    DraftLatticeFinite,
    DraftCodebookShape,
    DraftCodebookFinite,
    BadDraftSelector,
    BadDraftCosts,
    BadDraftParents,
    DraftScoreFinite,
    // the runtime walks' refusals (upstream's runtime_* error sets)
    DraftBackendFailed,
    DraftFrameNotActive,
    DraftFrameBusy,
    DraftGpuFailure,
    BadDraftContext,
    BadCommittedTaps,
    StaleDraftView,
    UnownedDraftWeight,
    DraftTensorCoverage,
    BadDraftHead,
    BadFrame,
    BadDraftPosition,
    DraftContextNotReady,
    BadRuntimeBlock,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::DraftPreparationUnqualified => "the draft preparation is unqualified",
            Error::DraftOperatorShape => "the draft operator's shape is wrong",
            Error::DraftLatticeShape => "the draft lattice's shape is wrong",
            Error::DraftCandidateId => "a draft candidate id is wrong",
            Error::DraftLatticeFinite => "a draft lattice score is not finite",
            Error::DraftCodebookShape => "the codebook's shape is wrong",
            Error::DraftCodebookFinite => "a codebook value is not finite",
            Error::BadDraftSelector => "the selector's options are wrong",
            Error::BadDraftCosts => "the draft costs are malformed",
            Error::BadDraftParents => "the draft parents are malformed",
            Error::DraftScoreFinite => "a draft score is not finite",
            Error::DraftBackendFailed => "the draft backend failed",
            Error::DraftFrameNotActive => "the draft frame is not in an open round",
            Error::DraftFrameBusy => "the draft frame is already in a round",
            Error::DraftGpuFailure => "the draft's command buffer failed",
            Error::BadDraftContext => "the draft's context walk is wrong",
            Error::BadCommittedTaps => "the committed taps are wrong",
            Error::StaleDraftView => "the view is not this frame's",
            Error::UnownedDraftWeight => "the weight is not the checkpoint's",
            Error::DraftTensorCoverage => "the preparation did not cover every linear",
            Error::BadDraftHead => "the draft head's shape is unsupported",
            Error::BadFrame => "the frame refused the walk",
            Error::BadDraftPosition => "the draft's draw position is wrong",
            Error::DraftContextNotReady => "the draft's context is not ready",
            Error::BadRuntimeBlock => "the runtime block's size is wrong",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

#[cfg(target_os = "macos")]
impl From<crate::dflash::runtime_backend::BackendError> for Error {
    fn from(e: crate::dflash::runtime_backend::BackendError) -> Self {
        e.into_op()
    }
}

#[cfg(target_os = "macos")]
impl From<crate::dflash::runtime_frame::FrameError> for Error {
    fn from(e: crate::dflash::runtime_frame::FrameError) -> Self {
        match e {
            crate::dflash::runtime_frame::FrameError::StaleDraftView => Error::StaleDraftView,
            crate::dflash::runtime_frame::FrameError::DraftFrameNotActive => {
                Error::DraftFrameNotActive
            }
            crate::dflash::runtime_frame::FrameError::DraftFrameBusy => Error::DraftFrameBusy,
            crate::dflash::runtime_frame::FrameError::DraftGpuFailure => Error::DraftGpuFailure,
            crate::dflash::runtime_frame::FrameError::DraftOperatorShape => {
                Error::DraftOperatorShape
            }
            crate::dflash::runtime_frame::FrameError::NoFence => Error::BadFrame,
        }
    }
}

/// The preparation's qualification (upstream operators.zig:7
/// Preparation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Bf16Reference,
    PreparedQ4Reference,
    PythonQ4g64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Preparation {
    pub mode: Mode,
    pub quantization_verified: bool,
    pub default_proposal_parity: bool,
    pub source_sha256: [u8; 32],
}

impl Default for Preparation {
    fn default() -> Self {
        Preparation {
            mode: Mode::PythonQ4g64,
            quantization_verified: false,
            default_proposal_parity: false,
            source_sha256: [0; 32],
        }
    }
}

impl Preparation {
    pub fn check(&self) -> Result<(), Error> {
        let unhashed = self.source_sha256 == [0u8; 32];
        if self.mode == Mode::PreparedQ4Reference && (!self.quantization_verified || unhashed) {
            return Err(Error::DraftPreparationUnqualified);
        }
        if self.mode == Mode::PythonQ4g64
            && (!self.quantization_verified || !self.default_proposal_parity || unhashed)
        {
            return Err(Error::DraftPreparationUnqualified);
        }
        Ok(())
    }
}

/// An operator buffer's view (upstream operators.zig:18  View).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub handle: u64,
    pub rows: u32,
    pub width: u32,
    pub stride: u32,
    pub dtype: tensorfold_safetensors::DType,
}

impl View {
    pub fn check(
        &self,
        rows: u32,
        width: u32,
        dtype: tensorfold_safetensors::DType,
    ) -> Result<(), Error> {
        if self.handle == 0
            || self.rows != rows
            || self.width != width
            || self.stride < width
            || self.dtype != dtype
        {
            return Err(Error::DraftOperatorShape);
        }
        Ok(())
    }
}

/// The readback lattice (upstream operators.zig:27  Lattice; the arrays
/// ride the caller's ownership).
#[derive(Clone, Debug)]
pub struct Lattice {
    pub depth: u32,
    pub topk: u32,
    pub rank: u32,
    pub candidates: Vec<u32>,
    pub unary: Vec<f32>,
    pub projected: Vec<f32>,
}

impl Lattice {
    pub fn check(&self, c: &Config) -> Result<(), Error> {
        if self.depth == 0
            || self.depth > 15
            || self.topk != c.topk
            || self.rank != c.rank
            || self.candidates.len() != self.depth as usize * self.topk as usize
            || self.unary.len() != self.candidates.len()
            || self.projected.len() != self.depth as usize * self.rank as usize
        {
            return Err(Error::DraftLatticeShape);
        }
        for &id in &self.candidates {
            if id >= c.vocab {
                return Err(Error::DraftCandidateId);
            }
        }
        for v in self.unary.iter().chain(self.projected.iter()) {
            if !v.is_finite() {
                return Err(Error::DraftLatticeFinite);
            }
        }
        for d in 0..self.depth as usize {
            for i in 0..self.topk as usize {
                for j in 0..i {
                    if self.candidates[d * self.topk as usize + i]
                        == self.candidates[d * self.topk as usize + j]
                    {
                        return Err(Error::DraftCandidateId);
                    }
                }
            }
        }
        Ok(())
    }
}

/// The selector's options (upstream selector.zig:5  Options).
#[derive(Clone, Copy)]
pub struct Options<'a> {
    pub nodes: u32,
    pub children: u32,
    pub tau: f64,
    pub edge: f64,
    pub noise_weight: f64,
    pub temperature: f64,
    pub noise: Option<&'a dyn Noise>,
    pub costs: &'a [f64],
    pub overhead_ms: f64,
}

impl std::fmt::Debug for Options<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Options")
            .field("nodes", &self.nodes)
            .field("children", &self.children)
            .field("tau", &self.tau)
            .field("edge", &self.edge)
            .field("noise_weight", &self.noise_weight)
            .field("temperature", &self.temperature)
            .field("noise", &self.noise.is_some())
            .field("costs", &self.costs)
            .field("overhead_ms", &self.overhead_ms)
            .finish()
    }
}

impl<'a> Default for Options<'a> {
    fn default() -> Self {
        Options {
            nodes: 15,
            children: 4,
            tau: 1.5,
            edge: 0.6,
            noise_weight: 0.7,
            temperature: 1.0,
            noise: None,
            costs: &[],
            overhead_ms: 0.0,
        }
    }
}

/// One stream's proposal request (upstream runtime_model.zig:186  Proposal).
/// The host half carries the selection knobs without the parked-context
/// pointer, which belongs to the device runtime.
pub struct Proposal<'a> {
    pub pending: u32,
    pub nodes: u32,
    pub costs: &'a [f64],
    pub overhead_ms: f64,
    pub defer_price: bool,
    pub chain: bool,
    pub noise: Option<&'a dyn Noise>,
    pub temperature: f64,
}

impl Default for Proposal<'_> {
    fn default() -> Self {
        Proposal {
            pending: 0,
            nodes: 0,
            costs: &[],
            overhead_ms: 0.0,
            defer_price: true,
            chain: false,
            noise: None,
            temperature: 1.0,
        }
    }
}

/// The lane core prices complete candidate prefixes with its calibrated
/// landing rates (upstream runtime_model.zig:198  selection).
pub fn selection<'a>(p: &Proposal<'a>) -> Options<'a> {
    let mut options = if !p.costs.is_empty() {
        lone_selection(p.nodes)
    } else {
        Options {
            nodes: p.nodes,
            ..Options::default()
        }
    };
    if p.chain {
        options.children = 1;
    }
    options.costs = if p.defer_price { &[] } else { p.costs };
    options.overhead_ms = if p.defer_price { 0.0 } else { p.overhead_ms };
    options.noise = p.noise;
    options.temperature = p.temperature;
    options
}

/// A lone lane's full candidate tree, before the core prices its prefixes
/// (upstream runtime_model.zig:208  loneSelection).
pub fn lone_selection(nodes: u32) -> Options<'static> {
    Options {
        nodes,
        children: 16,
        ..Options::default()
    }
}

/// A noise draw (upstream selector.zig:4  Noise).
pub trait Noise {
    fn draw(&self, position: u64, token: u32) -> Result<f64, Error>;
}

/// The proposed tree (upstream selector.zig:6  Tree).
pub struct Tree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub scores: Vec<f64>,
}

impl Tree {
    /// The verify-side parents: the roots shift to the pending row while
    /// the descendants retain their topology (upstream selector.zig:10
    /// verifyParents).
    pub fn verify_parents(&self) -> Result<Vec<i32>, Error> {
        let mut parents = Vec::with_capacity(self.parents.len() + 1);
        parents.push(-1);
        for (i, &p) in self.parents.iter().enumerate() {
            // the parent is -1 (no parent) or a local index before the row
            if p < -1 || (p >= 0 && p as usize >= i) {
                return Err(Error::BadDraftParents);
            }
            parents.push(p + 1);
        }
        Ok(parents)
    }
}

#[derive(Clone, Copy)]
struct Node {
    score: f64,
    parent: i32,
    token: u32,
    depth: u32,
}

/// The pick order: the score first, then the parent, then the token (the
/// same-before walk upstream's `before` gives).
fn before(a: Node, b: Node) -> bool {
    a.score > b.score
        || (a.score == b.score
            && (a.parent < b.parent || (a.parent == b.parent && a.token < b.token)))
}

/// A codebook row's bf16 value (upstream selector.zig:19  native).
fn native(t: &Tensor<'_>, row: u32, column: u32) -> Result<f64, Error> {
    let cols = t.shape[1] as u64;
    let at = (row as u64 * cols + column as u64) as usize * 2;
    if at + 2 > t.data.len() {
        return Err(Error::DraftCodebookShape);
    }
    let bits = u16::from_le_bytes(t.data[at..at + 2].try_into().unwrap());
    let value = f32::from_bits((bits as u32) << 16);
    if !value.is_finite() {
        return Err(Error::DraftCodebookFinite);
    }
    Ok(value as f64)
}

/// The codebook edge between a parent and a token at a depth (upstream
/// selector.zig:28  edges; the strict-float sum in rank order).
fn edges(g: &Graph, lattice: &Lattice, parent: u32, token: u32, depth: u32) -> Result<f64, Error> {
    let mut sum = 0.0f64;
    for r in 0..g.config.rank as usize {
        let p = native(&g.predecessor, parent, r as u32)?;
        let projected = lattice.projected[depth as usize * lattice.rank as usize + r] as f64;
        let s = native(&g.successor, token, r as u32)?;
        sum += p * projected * s;
    }
    Ok(sum)
}

#[allow(clippy::too_many_arguments)]
fn expand(
    g: &Graph,
    lattice: &Lattice,
    options: &Options<'_>,
    first: u64,
    parent_token: u32,
    parent: i32,
    depth: u32,
    cumulative: f64,
    frontier: &mut Vec<Node>,
) -> Result<(), Error> {
    let mut scores = [0f64; 16];
    let temperature = if options.noise.is_some() {
        options.temperature.max(1e-6)
    } else {
        1.0
    };
    let row = depth as usize * lattice.topk as usize;
    let mut maximum = f64::NEG_INFINITY;
    for i in 0..lattice.topk as usize {
        let token = lattice.candidates[row + i];
        let mut score = lattice.unary[row + i] as f64 / temperature
            + options.edge * edges(g, lattice, parent_token, token, depth)? / temperature;
        if let Some(n) = options.noise {
            score += options.noise_weight * n.draw(first + depth as u64, token)?;
        }
        score /= options.tau;
        if !score.is_finite() {
            return Err(Error::DraftScoreFinite);
        }
        scores[i] = score;
        maximum = maximum.max(score);
    }
    let mut denominator = 0f64;
    for score in scores[..lattice.topk as usize].iter_mut() {
        *score -= maximum;
        denominator += score.exp();
    }
    let normalizer = denominator.ln();
    for score in scores[..lattice.topk as usize].iter_mut() {
        *score -= normalizer;
    }
    // the sort: the score first, ties by the candidate order
    let mut idx: Vec<u32> = (0..lattice.topk).collect();
    idx.sort_by(|&a, &b| {
        if scores[a as usize] != scores[b as usize] {
            scores[b as usize].partial_cmp(&scores[a as usize]).unwrap()
        } else {
            a.cmp(&b)
        }
    });
    for &i in idx
        .iter()
        .take((options.children as usize).min(lattice.topk as usize))
    {
        frontier.push(Node {
            score: cumulative + scores[i as usize],
            parent,
            token: lattice.candidates[row + i as usize],
            depth,
        });
    }
    Ok(())
}

/// The parent-conditioned tree search (upstream selector.zig:52  propose).
pub fn propose(
    g: &Graph,
    lattice: &Lattice,
    anchor: u32,
    first_position: u64,
    options: &Options<'_>,
) -> Result<Tree, Error> {
    g.config.check().map_err(|_| Error::BadDraftSelector)?;
    // a v1 draft has no codebooks (rank 0): its edges score nothing and its
    // tree follows each depth's marginals (upstream selector.zig:88)
    if g.config.rank > 0 {
        for t in [&g.predecessor, &g.successor] {
            if t.dtype != tensorfold_safetensors::DType::BF16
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
        for &ms in options.costs {
            if !ms.is_finite() || ms <= 0.0 {
                return Err(Error::BadDraftCosts);
            }
        }
    }
    let mut frontier: Vec<Node> = Vec::new();
    let mut tokens = vec![0u32; options.nodes as usize];
    let mut parents = vec![0i32; options.nodes as usize];
    let mut scores = vec![0f64; options.nodes as usize];
    if options.nodes > 0 {
        expand(
            g,
            lattice,
            options,
            first_position,
            anchor,
            -1,
            0,
            0.0,
            &mut frontier,
        )?;
    }
    let mut count = 0usize;
    while !frontier.is_empty() && count < options.nodes as usize {
        let mut best = 0usize;
        for (i, node) in frontier.iter().enumerate().skip(1) {
            if before(*node, frontier[best]) {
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
                options,
                first_position,
                node.token,
                me as i32,
                node.depth + 1,
                node.score,
                &mut frontier,
            )?;
        }
    }
    // Each included path contributes its probability to expected accepted
    // depth; every prefix is parent-closed (upstream selector.zig:118).
    if !options.costs.is_empty() {
        let mut best = 0usize;
        let mut expected = 1.0f64;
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

    /// Draft roots shift to the pending row while descendants retain
    /// topology (upstream's verifyParents test).
    #[test]
    fn the_verify_parents_pin() {
        let t = Tree {
            tokens: vec![],
            parents: vec![-1, -1, 0, 2],
            scores: vec![],
        };
        let parents = t.verify_parents().unwrap();
        assert_eq!(&[-1i32, 0, 0, 1, 3], &parents[..]);
        // a parent past its own row refuses
        let bad = Tree {
            tokens: vec![],
            parents: vec![-1, 2],
            scores: vec![],
        };
        assert_eq!(Err(Error::BadDraftParents), bad.verify_parents());
    }

    /// The preparation's qualification (upstream's Preparation test).
    #[test]
    fn the_preparation_pins() {
        assert_eq!(
            Err(Error::DraftPreparationUnqualified),
            Preparation::default().check()
        );
        Preparation {
            mode: Mode::Bf16Reference,
            ..Default::default()
        }
        .check()
        .unwrap();
        Preparation {
            quantization_verified: true,
            default_proposal_parity: true,
            source_sha256: [1; 32],
            ..Default::default()
        }
        .check()
        .unwrap();
    }

    /// Operator dtype and physical width cannot be silently cast
    /// (upstream's View test).
    #[test]
    fn the_view_check_pins() {
        let v = View {
            handle: 1,
            rows: 8,
            width: 5120,
            stride: 5120,
            dtype: tensorfold_safetensors::DType::BF16,
        };
        v.check(8, 5120, tensorfold_safetensors::DType::BF16)
            .unwrap();
        assert_eq!(
            Err(Error::DraftOperatorShape),
            v.check(8, 5120, tensorfold_safetensors::DType::F32)
        );
        assert_eq!(
            Err(Error::DraftOperatorShape),
            v.check(8, 25600, tensorfold_safetensors::DType::BF16)
        );
    }

    /// The lattice's shape, ids and finiteness (upstream's Lattice.check
    /// via the selector's gate).
    #[test]
    fn the_lattice_check_pins() {
        let c = Config::default();
        let mut l = Lattice {
            depth: 2,
            topk: c.topk,
            rank: c.rank,
            candidates: vec![
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                24, 25, 26, 27, 28, 29, 30, 31, 32,
            ],
            unary: vec![0.0; 32],
            projected: vec![0.0; 2 * c.rank as usize],
        };
        // the depth rides the execution: a 1-deep lattice's own shape check
        l.depth = 1;
        l.candidates.truncate(c.topk as usize);
        l.unary.truncate(c.topk as usize);
        l.projected.truncate(c.rank as usize);
        l.check(&c).unwrap();
        // a duplicate candidate in a row refuses
        let l = Lattice {
            depth: 1,
            topk: c.topk,
            rank: c.rank,
            candidates: vec![7; c.topk as usize],
            unary: vec![0.0; c.topk as usize],
            projected: vec![0.0; c.rank as usize],
        };
        assert_eq!(Err(Error::DraftCandidateId), l.check(&c));
        // a NaN unary refuses
        let l = Lattice {
            depth: 1,
            topk: c.topk,
            rank: c.rank,
            candidates: (0..c.topk).collect(),
            unary: vec![f32::NAN; c.topk as usize],
            projected: vec![0.0; c.rank as usize],
        };
        assert_eq!(Err(Error::DraftLatticeFinite), l.check(&c));
        // a candidate past the vocab refuses
        let candidates = {
            let mut v: std::collections::BTreeSet<u32> = (0..c.topk).collect();
            v.remove(&0);
            v.insert(c.vocab);
            v.into_iter().collect::<Vec<u32>>()
        };
        let l = Lattice {
            depth: 1,
            topk: c.topk,
            rank: c.rank,
            candidates,
            unary: vec![0.0; c.topk as usize],
            projected: vec![0.0; c.rank as usize],
        };
        assert_eq!(Err(Error::DraftCandidateId), l.check(&c));
    }
}

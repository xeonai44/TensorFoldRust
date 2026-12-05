//! What each rank must hold under a plan (weights by kind, KV and
//! state, activations, the drafter) against its GPU's limit.
//!
//! Port of `zig/src/cluster/budget.zig` (153 lines).

use crate::node;
use crate::plan::{self, Plan};
use crate::roles;

/// One GiB (upstream budget.zig:10 mib is the MiB).
const MIB: u64 = 1 << 20;

/// The weight categories (upstream budget.zig:12 Category).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Category {
    Attention,
    Shared,
    Dense,
    Latent,
    Router,
    Experts,
    Embed,
    Head,
    Norms,
    Vision,
    Draft,
    Other,
}

pub const CATEGORIES: usize = 12;

/// The role's category (upstream budget.zig:14 category).
pub fn category(r: roles::Role) -> Category {
    match r {
        roles::Role::AttnCol | roles::Role::AttnRow | roles::Role::AttnRep => Category::Attention,
        roles::Role::SharedCol | roles::Role::SharedRow => Category::Shared,
        roles::Role::DenseCol | roles::Role::DenseRow => Category::Dense,
        roles::Role::LatentIn | roles::Role::LatentOut | roles::Role::LatentNorm => {
            Category::Latent
        }
        roles::Role::Router => Category::Router,
        roles::Role::Expert => Category::Experts,
        roles::Role::Embed => Category::Embed,
        roles::Role::Head => Category::Head,
        roles::Role::Norm | roles::Role::FinalNorm => Category::Norms,
        roles::Role::Vision => Category::Vision,
        roles::Role::Draft => Category::Draft,
        roles::Role::Other => Category::Other,
    }
}

/// One rank's need (upstream budget.zig:31 Need).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Need {
    pub weights: [u64; CATEGORIES],
    pub kv: u64,
    pub state: u64,
    pub activations: u64,
    pub drafter: u64,
}

impl Need {
    pub fn of(&self, c: Category) -> u64 {
        self.weights[c as usize]
    }

    pub fn weight_bytes(&self) -> u64 {
        self.weights.iter().sum()
    }

    pub fn total(&self) -> u64 {
        self.weight_bytes() + self.kv + self.state + self.activations + self.drafter
    }
}

/// Every rank's need: weights, caches for `streams` x `context`, and
/// buffers for a round of rows plus a prompt chunk (upstream budget.zig:54
/// needs).
pub fn needs(
    p: &Plan,
    c: &crate::checkpoint::Checkpoint,
    s: &crate::model::Shape,
) -> Vec<Need> {
    let mut out = vec![Need::default(); p.ranks() as usize];
    for (i, t) in c.tensors.iter().enumerate() {
        let mtp = t
            .class
            .layer
            .map(|l| l >= s.layers)
            .unwrap_or(false);
        let cat = if mtp {
            Category::Draft
        } else {
            category(t.class.role)
        };
        for (r, n) in out.iter_mut().enumerate() {
            n.weights[cat as usize] += p.bytes_on(t, i, r as u32);
        }
    }
    for (r, n) in out.iter_mut().enumerate() {
        let held = caches(p, s, r as u32);
        n.kv = held.0;
        n.state = held.1;
        n.activations = buffers(p, s, r as u32);
    }
    let o = &p.opts;
    out[0].drafter = o.drafter_bytes;
    if o.drafter_bytes > 0 && o.drafter_head {
        for (i, t) in c.tensors.iter().enumerate() {
            if t.class.role == roles::Role::Head {
                out[0].drafter += t.bytes - p.bytes_on(t, i, 0);
            }
        }
    }
    out
}

/// Rank `r`'s caches: MLA latent and indexer keys (all streams' by
/// heads, its own by streams), GQA and linear by heads (upstream
/// budget.zig:79 caches — the (kv, state) pair).
pub fn caches(p: &Plan, s: &crate::model::Shape, r: u32) -> (u64, u64) {
    let o = &p.opts;
    let st = &p.stages[p.stage_of_rank(r) as usize];
    let mine = st.slices[(r - st.first) as usize];
    let held: u64 = if o.mla == crate::plan::MlaSplit::Streams {
        (o.streams as u64).div_ceil(st.tensor as u64)
    } else {
        o.streams as u64
    };
    let mut kv = 0u64;
    let mut state = 0u64;
    for l in st.layers.begin..st.layers.end {
        let layer = l;
        match s.kind(layer) {
            crate::model::Attention::Mla => {
                kv += (s.kv_per_token(layer) + s.index_per_token(layer))
                    * o.context
                    * held;
            }
            crate::model::Attention::Gqa => {
                kv += plan::share(
                    s.kv_per_token(layer) * o.context * o.streams as u64,
                    mine,
                    o.slices,
                );
            }
            crate::model::Attention::Linear => {
                state += plan::share(
                    s.state_per_stream(layer) * (o.streams as u64 + o.rows as u64),
                    mine,
                    o.slices,
                );
            }
        }
    }
    (kv, state)
}

/// Round buffers for decode rows plus a prompt chunk: activations,
/// expert intermediates, the exchange windows, logits (upstream
/// budget.zig:98 buffers).
pub fn buffers(p: &Plan, s: &crate::model::Shape, r: u32) -> u64 {
    let o = &p.opts;
    let st = &p.stages[p.stage_of_rank(r) as usize];
    let rows = o.rows as u64 + o.chunk as u64;
    let window = 2 * st.tensor as u64 * rows * s.hidden * 4;
    let mut bytes = rows
        * (s.hidden * 16
            + s.latent * 16
            + s.top_k as u64 * s.moe_inter * 8 / st.tensor as u64)
        + window;
    if r == 0 {
        bytes += o.rows as u64 * s.vocab * 4;
    }
    bytes
}

/// One rank's fit (upstream budget.zig:108 Fit).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    pub rank: u32,
    pub need: u64,
    pub limit: u64,
    pub ok: bool,
    /// The iogpu.wired_limit_mb that would fit this rank, when a raise is
    /// needed.
    pub raise_mb: u64,
    /// A raise within physical memory less the OS floor can fit it.
    pub possible: bool,
}

/// Which ranks' needs fit their GPU limits (upstream budget.zig:119
/// fits).
pub fn fits(p: &Plan, ns: &[Need]) -> Vec<Fit> {
    let mut out = Vec::with_capacity(ns.len());
    for (r, (n, inv)) in ns.iter().zip(p.nodes.iter()).enumerate() {
        let need = n.total() + p.opts.margin;
        let mut f = Fit {
            rank: r as u32,
            need,
            limit: inv.gpu_limit,
            ok: need <= inv.gpu_limit,
            raise_mb: 0,
            possible: true,
        };
        if !f.ok {
            f.raise_mb = need.div_ceil(MIB);
            f.possible = inv.backend == node::Backend::Metal
                && inv.unified
                && need + p.opts.os_floor <= inv.memory;
        }
        out.push(f);
    }
    out
}

/// Whether every rank fits (upstream budget.zig:131 allFit).
pub fn all_fit(fs: &[Fit]) -> bool {
    fs.iter().all(|f| f.ok)
}

/// One line per rank that does not fit, naming the wired-limit raise the
/// owner must make, or why none can help (upstream budget.zig:137
/// refusal).
pub fn refusal(p: &Plan, fs: &[Fit]) -> String {
    let mut w = String::new();
    for f in fs {
        if f.ok {
            continue;
        }
        let inv = &p.nodes[f.rank as usize];
        w.push_str(&format!(
            "refused: node {} (rank {}) needs {:.1} GiB but its GPU may hold {:.1} GiB",
            String::from_utf8_lossy(inv.name.str()),
            f.rank,
            gb(f.need),
            gb(f.limit)
        ));
        if inv.wired_limit_mb == 0 && inv.backend == node::Backend::Metal {
            w.push_str(" (iogpu.wired_limit_mb=0, macOS's default)");
        }
        if f.possible {
            w.push_str(&format!(
                ". The owner must raise it: sudo sysctl iogpu.wired_limit_mb={} on {} (it resets at reboot).\n",
                f.raise_mb,
                String::from_utf8_lossy(inv.name.str())
            ));
        } else {
            w.push_str(&format!(
                ". No wired-limit raise fits it ({:.0} GiB physical, {:.0} GiB kept for the OS): add nodes, or lower context or streams.\n",
                gb(inv.memory),
                gb(p.opts.os_floor)
            ));
        }
    }
    w
}

/// The GiB reading of a byte count (upstream budget.zig:151 gb).
pub fn gb(bytes: u64) -> f64 {
    bytes as f64 / node::GIB as f64
}

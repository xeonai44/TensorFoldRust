//! A converged round's collectives: what each layer exchanges, and
//! one-shot or reduce-scatter + all-gather (both exact).
//!
//! Port of `zig/src/cluster/traffic.zig` (133 lines). The link's price
//! rides the fabric's cost constants (the T187 tranche's tables).

use crate::model;
use crate::plan::Plan;
use tensorfold_fabric::cost;

/// One collective step's price: a message's one-way latency, the
/// GPU-host handoff around it, one link's payload rate (upstream
/// traffic.zig:8 Link).
#[derive(Clone, Copy, Debug)]
pub struct Link {
    pub write_ns: f64,
    pub handoff_ns: f64,
    pub bandwidth: f64,
}

impl Link {
    pub const fn from(link: cost::Link, h: cost::Handoff) -> Link {
        Link {
            write_ns: link.latency_ns,
            handoff_ns: h.gpu_to_host_ns + h.host_to_gpu_ns,
            bandwidth: link.bandwidth,
        }
    }
}

/// Thunderbolt 5 as the fabric measured it (3.5 us one way, 9.38 GB/s);
/// the GPU polls its receive ring (gate Q3, unverified) (upstream
/// traffic.zig:19 tb5_polled).
pub const TB5_POLLED: Link = Link::from(cost::TB5, cost::POLLED_HANDOFF);

/// The same link when every step wakes the GPU through a shared event
/// (90-115 us measured on the M5) (upstream traffic.zig:21 tb5_event).
pub const TB5_EVENT: Link = Link::from(cost::TB5, cost::EVENT_HANDOFF);

/// The largest Thunderbolt message: 4,095 packets of 4 KiB (the send
/// queue counts packets) (upstream traffic.zig:24 max_write).
pub const MAX_WRITE: u64 = 4095 * 4096;

/// The round's traffic (upstream traffic.zig:26 Traffic).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Traffic {
    /// Exchange steps, each one GPU-host handoff on every rank.
    pub steps: u32,
    /// Bytes on the busiest mesh link, one direction, over the round.
    pub link_bytes: u64,
    /// Bytes one rank sends over the round, all links.
    pub sent: u64,
    /// The largest single write; it must fit one registration.
    pub largest: u64,
    pub ms: f64,
    pub reduce_scatters: u32,
}

impl Traffic {
    /// `steps` steps, each a message of `largest` bytes or less to each
    /// peer; a message past `max_write` goes in pieces (upstream
    /// traffic.zig:39 add).
    fn add(&mut self, link: Link, peers: u32, steps: u32, peer_bytes: u64, largest: u64) {
        let pieces = largest.max(1).div_ceil(MAX_WRITE);
        self.steps += steps;
        self.link_bytes += peer_bytes;
        self.sent += peer_bytes * peers as u64;
        self.largest = self.largest.max(largest.min(MAX_WRITE));
        let fixed = steps as f64
            * (link.write_ns * pieces as f64 + link.handoff_ns);
        self.ms += (fixed + peer_bytes as f64 / link.bandwidth * 1e9) / 1e6;
    }

    /// An exact sum of fp32 partials over `rows` x `width`: one-shot, or
    /// reduce-scatter then all-gather, whichever is faster (upstream
    /// traffic.zig:50 allReduce).
    fn all_reduce(&mut self, link: Link, ranks: u32, rows: u64, width: u64, residual: u64) {
        let one = rows * width * 4;
        let part = rows * (width / ranks as u64);
        let split = part * 4 + part * residual;
        let one_ns =
            link.write_ns + link.handoff_ns + one as f64 / link.bandwidth * 1e9;
        let split_ns = 2.0 * (link.write_ns + link.handoff_ns)
            + split as f64 / link.bandwidth * 1e9;
        if split_ns < one_ns {
            self.add(link, ranks - 1, 2, split, part * 4);
            self.reduce_scatters += 1;
        } else {
            self.add(link, ranks - 1, 1, one, one);
        }
    }
}

/// The round's rows (upstream traffic.zig:63 Shape).
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// Sampled decode rows, whose logits go to the leader.
    pub rows: u32,
    /// Prompt chunk rows riding the same round.
    pub prompt: u32,
    /// Bytes of a residual-stream value (bf16); all-gathers carry values
    /// every rank would have computed itself.
    pub residual: u64,
}

/// Every collective of one round, stage by stage, plus the hand-offs
/// between stages, the logits and the descriptor (upstream traffic.zig:73
/// round).
pub fn round(p: &Plan, s: &model::Shape, x: Shape, link: Link) -> Traffic {
    let mut t = Traffic::default();
    let rows = x.rows as u64 + x.prompt as u64;
    let h = s.hidden;
    for st in &p.stages {
        if st.tensor < 2 {
            continue;
        }
        let n = st.tensor;
        for l in st.layers.begin..st.layers.end {
            let layer = l;
            if s.kind(layer) == model::Attention::Mla
                && p.opts.mla == crate::plan::MlaSplit::Streams
            {
                let own = rows.div_ceil(n as u64);
                t.add(
                    link,
                    n - 1,
                    1,
                    own * h * x.residual,
                    own * h * x.residual,
                );
            } else {
                t.all_reduce(link, n, rows, h, x.residual);
            }
            if s.moe(layer) && s.latent != s.hidden {
                let part = rows * (s.latent / n as u64);
                if p.opts.latent_in == crate::plan::LatentIn::Column {
                    t.add(link, n - 1, 1, part * x.residual, part * x.residual);
                }
                t.add(link, n - 1, 1, part * 4, part * 4);
            }
            t.all_reduce(link, n, rows, h, x.residual);
        }
    }
    if p.stages.len() > 1 {
        let hop = rows * h * x.residual;
        t.add(
            link,
            1,
            (p.stages.len() - 1) as u32,
            hop * (p.stages.len() as u64 - 1),
            hop,
        );
    }
    if p.ranks() > 1 {
        let last = &p.stages[p.stages.len() - 1];
        let logits = x.rows as u64 * (s.vocab / last.tensor as u64) * 4;
        t.add(link, 1, 1, logits, logits);
        t.add(
            link,
            p.ranks() - 1,
            1,
            21 + rows * 13,
            21 + rows * 13,
        );
    }
    t
}

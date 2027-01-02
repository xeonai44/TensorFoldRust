//! What `tensorfold cluster status` and `check` print: nodes, links,
//! memory, the placement per rank, costs and load progress.
//!
//! Port of `zig/src/cluster/status.zig` (120 lines). The tables build
//! into the port's owned String where upstream writes into a writer.

use crate::budget;
use crate::cost;
use crate::membership;
use crate::model;
use crate::node;
use crate::plan::Plan;
use crate::topology;
use crate::traffic;

fn gib(b: u64) -> f64 {
    budget::gb(b)
}

/// The inventory table (upstream status.zig:18 nodes).
pub fn nodes(ns: &[node::Inventory]) -> String {
    let mut w = String::new();
    w.push_str(&format!(
        "{:<10} {:<16} {:>5} {:>8} {:>10} {:>8} {:>9} {:>6}\n",
        "node", "chip", "cores", "memory", "gpu limit", "free", "disk", "ports"
    ));
    for n in ns {
        let up: u32 = n.ports().iter().filter(|p| p.up).count() as u32;
        let limit = if n.backend == node::Backend::Metal && n.wired_limit_mb == 0 {
            format!("{:.1}*", gib(n.gpu_limit))
        } else {
            format!("{:.1}", gib(n.gpu_limit))
        };
        w.push_str(&format!(
            "{:<10} {:<16} {:>5} {:>7.0}G {:>9}G {:>7.0}G {:>8.2}T {:>3}/{:<2}\n",
            String::from_utf8_lossy(n.name.str()),
            String::from_utf8_lossy(n.chip.str()),
            n.gpu_cores,
            gib(n.memory),
            limit,
            gib(n.free),
            n.disk_free as f64 / 1e12,
            up,
            n.ports().len()
        ));
    }
    let t = node::totals(ns);
    w.push_str(&format!(
        "{:<10} {:<16} {:>5} {:>7.0}G {:>9.1}G {:>7.0}G {:>8.2}T {:>3}\n",
        "total",
        "",
        t.gpu_cores,
        gib(t.memory),
        gib(t.gpu_limit),
        gib(t.free),
        t.disk_free as f64 / 1e12,
        t.ports_up
    ));
    w.push_str("* iogpu.wired_limit_mb is 0: macOS's default limit\n");
    w
}

/// The links table (upstream status.zig:32 links).
pub fn links(ns: &[node::Inventory], es: &[topology::Edge]) -> String {
    let mut w = String::new();
    for e in es {
        let a = &ns[e.a as usize];
        let b = &ns[e.b as usize];
        let kind = match e.kind {
            node::LinkKind::Tb5 => "tb5",
            node::LinkKind::Cx5 => "cx5",
            node::LinkKind::Cx7 => "cx7",
        };
        w.push_str(&format!(
            "{}:{} <-> {}:{}  {} Gb/s {} {}\n",
            String::from_utf8_lossy(a.name.str()),
            String::from_utf8_lossy(a.ports()[e.a_port as usize].device.str()),
            String::from_utf8_lossy(b.name.str()),
            String::from_utf8_lossy(b.ports()[e.b_port as usize].device.str()),
            e.gbps,
            kind,
            if e.up { "up" } else { "DOWN" }
        ));
    }
    let shape = match topology::shape(ns.len(), es) {
        topology::Shape::Single => "single",
        topology::Shape::Pair => "pair",
        topology::Shape::Chain => "chain",
        topology::Shape::Ring => "ring",
        topology::Shape::Star => "star",
        topology::Shape::Mesh => "mesh",
        topology::Shape::Partial => "partial",
        topology::Shape::Split => "split",
    };
    w.push_str(&format!("shape: {}, {} links\n", shape, es.len()));
    w
}

/// One row per rank: weights by kind, caches, buffers, the total against
/// the GPU limit, and the verdict (upstream status.zig:42 placement).
pub fn placement(p: &Plan, ns: &[budget::Need], fs: &[budget::Fit]) -> String {
    let mut w = String::new();
    w.push_str(&format!(
        "layout: tensor {} x pipeline {}, experts over {} per stage; {} reduction slices, {} expert groups; plan {:016x}\n",
        p.layout.tensor,
        p.layout.pipeline,
        p.layout.expert,
        p.opts.slices,
        p.opts.groups,
        p.digest
    ));
    w.push_str(&format!(
        "{:<10} {:>9} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9} {:>9} {}\n",
        "rank", "experts", "attention", "shared", "latent", "router", "emb+head", "kv+state", "other", "total", "limit", "fit"
    ));
    for ((n, f), inv) in ns.iter().zip(fs.iter()).zip(p.nodes.iter()) {
        let other = n.activations
            + n.drafter
            + n.of(budget::Category::Dense)
            + n.of(budget::Category::Norms)
            + n.of(budget::Category::Vision)
            + n.of(budget::Category::Draft)
            + n.of(budget::Category::Other);
        w.push_str(&format!(
            "{:<10} {:>8.1}G {:>8.1}G {:>7.1}G {:>7.1}G {:>7.1}G {:>7.1}G {:>7.1}G {:>7.1}G {:>8.1}G {:>8.1}G {}\n",
            String::from_utf8_lossy(inv.name.str()),
            gib(n.of(budget::Category::Experts)),
            gib(n.of(budget::Category::Attention)),
            gib(n.of(budget::Category::Shared)),
            gib(n.of(budget::Category::Latent)),
            gib(n.of(budget::Category::Router)),
            gib(n.of(budget::Category::Embed) + n.of(budget::Category::Head)),
            gib(n.kv + n.state),
            gib(other),
            gib(f.need),
            gib(f.limit),
            if f.ok { "ok" } else { "NO" }
        ));
    }
    w.push_str(&budget::refusal(p, fs));
    w
}

fn gb10(b: u64) -> f64 {
    b as f64 / 1e9
}

/// Round costs at 1 to 128 decode rows (one a stream, each with
/// `context` cached), a prompt chunk, and event wakes (upstream
/// status.zig:53 costs).
pub fn costs(
    p: &Plan,
    ns: &[budget::Need],
    s: &model::Shape,
    context: u64,
) -> String {
    let mut w = String::new();
    w.push_str(&format!(
        "{:<18} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>6} {:>8} {:>8} {:>8} {:>9} {:>8}\n",
        "round", "experts", "dense GB", "exp GB", "cache GB", "dense ms", "exp ms", "cache ms", "steps", "link MB", "sent MB", "comm ms", "round ms", "tok/s"
    ));
    let shapes: [(&str, cost::Round, traffic::Link); 7] = [
        (
            "1 row",
            cost::Round {
                rows: 1,
                streams: 1,
                context,
                ..cost::Round::default()
            },
            traffic::TB5_POLLED,
        ),
        (
            "16 rows",
            cost::Round {
                rows: 16,
                streams: 16,
                context,
                ..cost::Round::default()
            },
            traffic::TB5_POLLED,
        ),
        (
            "32 rows",
            cost::Round {
                rows: 32,
                streams: 32,
                context,
                ..cost::Round::default()
            },
            traffic::TB5_POLLED,
        ),
        (
            "32 rows, event",
            cost::Round {
                rows: 32,
                streams: 32,
                context,
                ..cost::Round::default()
            },
            traffic::TB5_EVENT,
        ),
        (
            "64 rows",
            cost::Round {
                rows: 64,
                streams: 64,
                context,
                ..cost::Round::default()
            },
            traffic::TB5_POLLED,
        ),
        (
            "128 rows",
            cost::Round {
                rows: 128,
                streams: 128,
                context,
                ..cost::Round::default()
            },
            traffic::TB5_POLLED,
        ),
        (
            "32 + 512 prompt",
            cost::Round {
                rows: 32,
                streams: 33,
                context,
                prompt: 512,
                ..cost::Round::default()
            },
            traffic::TB5_POLLED,
        ),
    ];
    for (name, x, link) in shapes {
        let c = cost::round(p, ns, s, x, link, cost::Efficiency::default());
        let bound = if c.compute_ms > c.memory_ms() { " compute" } else { "" };
        w.push_str(&format!(
            "{:<18} {:>8.0} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>6} {:>8.1} {:>8.0} {:>8.1} {:>9.1} {:>8.1}{}\n",
            name,
            c.distinct,
            gb10(c.dense_bytes),
            gb10(c.expert_bytes),
            gb10(c.cache_bytes),
            c.dense_ms,
            c.expert_ms,
            c.cache_ms,
            c.comm.steps,
            c.comm.link_bytes as f64 / 1e6,
            c.comm.sent as f64 / 1e6,
            c.comm.ms,
            c.total_ms,
            c.tokens_per_second(x.rows as f64),
            bound
        ));
    }
    w
}

fn state_name(s: membership::State) -> &'static str {
    match s {
        membership::State::Alive => "alive",
        membership::State::Suspect => "suspect",
        membership::State::Dead => "dead",
        membership::State::Left => "left",
    }
}

fn phase_name(p: membership::Phase) -> &'static str {
    match p {
        membership::Phase::Idle => "idle",
        membership::Phase::Planned => "planned",
        membership::Phase::Loading => "loading",
        membership::Phase::Ready => "ready",
        membership::Phase::Failed => "failed",
    }
}

/// Each member's phase and load progress as the membership gossips them
/// (upstream status.zig:76 progress).
pub fn progress(m: &membership::Membership) -> String {
    let mut w = String::new();
    w.push_str(&format!(
        "{:<10} {:<8} {:<8} {:>7}\n",
        "node", "state", "phase", "loaded"
    ));
    w.push_str(&format!(
        "{:<10} {:<8} {:<8} {:>6.1}%\n",
        String::from_utf8_lossy(m.inv.name.str()),
        state_name(m.me.state),
        phase_name(m.me.phase),
        m.me.progress as f64 / 100.0
    ));
    for x in &m.members {
        w.push_str(&format!(
            "{:<10} {:<8} {:<8} {:>6.1}%\n",
            String::from_utf8_lossy(x.inv.name.str()),
            state_name(x.entry.state),
            phase_name(x.entry.phase),
            x.entry.progress as f64 / 100.0
        ));
    }
    w.push_str(&format!(
        "leader {:x}, epoch {}, {}\n",
        m.leader,
        m.me.epoch,
        if m.settled() { "settled" } else { "settling" }
    ));
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{self, testing::{k3, studio}};

    #[test]
    fn the_k3_status_on_four_studios_prints_every_rank_fits_and_the_round_costs() {
        // upstream status.zig:85's test
        let c = k3();
        let s = model::k3();
        let ns: Vec<node::Inventory> = (0..4)
            .map(|i| studio(i, 512 * node::GIB, 0))
            .collect();
        let p = plan::plan(
            &c,
            &s,
            &ns,
            plan::Options {
                drafter_bytes: 4 * node::GIB,
                ..plan::Options::default()
            },
        )
        .unwrap();
        let needs = budget::needs(&p, &c, &s);
        let fs = budget::fits(&p, &needs);
        let mut text = nodes(&ns);
        text.push_str(&placement(&p, &needs, &fs));
        text.push_str(&costs(&p, &needs, &s, 8192));
        // upstream asserts "node-d" while its studio fixture names the
        // nodes studio1..4 — the port asserts on the fixture's name
        // (a deviation, cited in the map doc)
        assert!(text.contains("studio4"));
        assert!(!text.contains(" NO"));
        assert!(text.contains("512 prompt") && text.contains("128 rows"));
        // Upstream's TF_CLUSTER_REPORT block also prints these three
        // alternative plans; the port computes and checks each one without
        // the environment gate.
        let others = [
            (
                "experts split by tensor parallelism",
                plan::Options {
                    layout: plan::Layout {
                        tensor: 4,
                        expert: 1,
                        ..plan::Layout::default()
                    },
                    ..plan::Options::default()
                },
            ),
            (
                "latent input replicated",
                plan::Options {
                    latent_in: plan::LatentIn::Replicate,
                    ..plan::Options::default()
                },
            ),
            (
                "pipeline 4",
                plan::Options {
                    layout: plan::Layout {
                        pipeline: 4,
                        ..plan::Layout::default()
                    },
                    ..plan::Options::default()
                },
            ),
        ];
        for (label, opts) in others {
            let q = plan::plan(&c, &s, &ns, opts).unwrap();
            let qn = budget::needs(&q, &c, &s);
            let qf = budget::fits(&q, &qn);
            let mut alt = placement(&q, &qn, &qf);
            alt.push_str(&costs(&q, &qn, &s, 8192));
            assert!(!alt.contains(" NO"), "{label}: {alt}");
            assert!(alt.contains("1 row") && alt.contains("128 rows"), "{label}");
        }
        if std::env::var("TF_CLUSTER_REPORT").is_ok() {
            eprintln!("\n{text}\n");
        }
    }
}

//! A converged round's cost on the slowest rank: weights, picked
//! experts (deduplicated over rows), caches, FLOPs, collectives.
//!
//! Port of `zig/src/cluster/cost.zig` (203 lines). The dedup walk is
//! the binomial tail arithmetic upstream runs; the rates ride the
//! fabric's measured tables through traffic's links.

use crate::budget;
use crate::model;
use crate::node;
use crate::plan::{Plan, Stage};
use crate::traffic;

/// The efficiency assumptions (upstream cost.zig:11 Efficiency — the
/// defaults as `Default`).
#[derive(Clone, Copy, Debug)]
pub struct Efficiency {
    /// Fraction of nominal bandwidth decode kernels reach.
    pub memory: f64,
    /// Fraction of the GPU's fp32-rate peak that batched matmuls reach.
    pub compute: f64,
    /// Host work a round (planning, the descriptor, sampling dispatch),
    /// in ms.
    pub host_ms: f64,
}

impl Default for Efficiency {
    fn default() -> Efficiency {
        Efficiency {
            memory: 0.8,
            compute: 0.6,
            host_ms: 0.5,
        }
    }
}

/// The round's shape (upstream cost.zig:20 Round — the defaults as
/// `Default`).
#[derive(Clone, Copy, Debug)]
pub struct Round {
    /// Sampled decode rows (one a stream unless it drafts).
    pub rows: u32,
    /// Streams whose caches the round reads.
    pub streams: u32,
    /// Tokens each stream has cached.
    pub context: u64,
    /// Prompt chunk rows in the same round.
    pub prompt: u32,
    /// Tokens of the prompt cached before this chunk; its rows attend
    /// over that plus half the chunk on average.
    pub prompt_context: u64,
}

impl Default for Round {
    fn default() -> Round {
        Round {
            rows: 1,
            streams: 1,
            context: 2048,
            prompt: 0,
            prompt_context: 0,
        }
    }
}

/// The round's cost on the slowest rank (upstream cost.zig:33 Cost).
#[derive(Clone, Copy, Debug, Default)]
pub struct Cost {
    /// Bytes the slowest rank reads: weights other than experts, the
    /// experts its rows picked, and caches.
    pub dense_bytes: u64,
    pub expert_bytes: u64,
    pub cache_bytes: u64,
    /// Distinct experts a MoE layer reads over the whole round (all
    /// ranks).
    pub distinct: f64,
    pub flops: f64,
    pub dense_ms: f64,
    pub expert_ms: f64,
    pub cache_ms: f64,
    pub compute_ms: f64,
    pub comm: traffic::Traffic,
    pub host_ms: f64,
    pub total_ms: f64,
}

impl Cost {
    pub fn memory_ms(&self) -> f64 {
        self.dense_ms + self.expert_ms + self.cache_ms
    }

    pub fn tokens_per_second(&self, tokens_per_round: f64) -> f64 {
        tokens_per_round * 1000.0 / self.total_ms
    }
}

/// P(X >= x) for X ~ Binomial(n, q), all x, written to `out[0..n+1]`
/// (upstream cost.zig:59 tail — the log-space PMF).
fn tail(n: u32, q: f64, out: &mut [f64]) {
    let mut pmf = [0f64; 1024];
    let lq = q.ln();
    let l1 = (-q).ln_1p();
    let mut lc = 0f64;
    for (k, p) in pmf.iter_mut().enumerate() {
        if k > 0 {
            lc += ((n as i64 - k as i64 + 1) as f64).ln() - (k as f64).ln();
        }
        let kk = k as f64;
        *p = if q <= 0.0 {
            if k == 0 { 1.0 } else { 0.0 }
        } else if q >= 1.0 {
            if k == n as usize { 1.0 } else { 0.0 }
        } else {
            (lc + kk * lq + (n as f64 - kk) * l1).exp()
        };
    }
    let mut acc = 0f64;
    for k in (0..=n as usize).rev() {
        acc += pmf[k];
        out[k] = acc;
    }
}

/// E[max over `ranks` blocks] of the distinct experts a block reads:
/// each holds `per` experts, each picked with prob q (upstream cost.zig:79
/// expectedMax).
pub fn expected_max(ranks: u32, per: u32, q: f64) -> f64 {
    let mut t = [0f64; 1025];
    tail(per, q, &mut t[..=per as usize]);
    let mut e = 0f64;
    for tv in &t[1..=per as usize] {
        e += 1.0 - (1.0 - *tv).powf(ranks as f64);
    }
    e
}

/// Chance an expert is picked by at least one of `rows` rows, each
/// choosing `k` of `experts` (uniform routing) (upstream cost.zig:88
/// picked).
pub fn picked(experts: u32, k: u32, rows: u32) -> f64 {
    if experts == 0 {
        return 0.0;
    }
    1.0 - (1.0 - k as f64 / experts as f64).powf(rows as f64)
}

fn gflops(inv: &node::Inventory) -> f64 {
    let cores = inv.gpu_cores.max(1) as f64;
    if inv.backend == node::Backend::Metal {
        cores * 128.0 * 2.0 * 1.4
    } else {
        100_000.0
    }
}

/// Cache bytes rank `r` reads (and for linear attention writes back) in
/// a round, and its attention FLOPs (upstream cost.zig:102 attention —
/// the (bytes, flops) pair).
fn attention(p: &Plan, s: &model::Shape, st: &Stage, x: Round) -> (f64, f64) {
    let t = st.tensor as f64;
    let by_streams = p.opts.mla == crate::plan::MlaSplit::Streams;
    let held = if by_streams {
        (x.streams as f64 / t).ceil()
    } else {
        x.streams as f64
    };
    let share = if by_streams { 1.0 / t } else { 1.0 };
    let prompt_seen = x.prompt_context as f64 + x.prompt as f64 / 2.0;
    let mut bytes = 0f64;
    let mut flops = 0f64;
    for l in st.layers.begin..st.layers.end {
        let layer = l;
        match s.kind(layer) {
            model::Attention::Mla => {
                let seen = s.attended(x.context) as f64;
                bytes += held
                    * (seen * s.kv_per_token(layer) as f64
                        + x.context as f64 * s.index_per_token(layer) as f64);
                let heads = if by_streams {
                    s.heads as f64
                } else {
                    s.heads as f64 / t
                };
                let per_token = heads * 2.0 * (2 * s.kv_lora + s.rope_dim as u64) as f64;
                let index = s.index_heads as f64 * s.index_dim as f64 * 2.0;
                let decode = (x.rows as f64 * share).ceil();
                let prompt = (x.prompt as f64 * share).ceil();
                flops += decode * (per_token * seen + index * x.context as f64);
                flops += prompt
                    * (per_token * s.attended(prompt_seen as u64) as f64
                        + index * prompt_seen);
            }
            model::Attention::Gqa => {
                bytes += x.streams as f64
                    * x.context as f64
                    * s.kv_per_token(layer) as f64
                    / t;
                flops += (x.rows as f64 * x.context as f64
                    + x.prompt as f64 * prompt_seen)
                    * (s.heads as f64 / t)
                    * s.head_dim as f64
                    * 4.0;
            }
            model::Attention::Linear => {
                bytes += 2.0 * x.streams as f64 * s.state_per_stream(layer) as f64 / t;
                flops += (x.rows as f64 + x.prompt as f64)
                    * (s.linear_heads as f64 / t)
                    * s.linear_head_dim as f64
                    * s.linear_head_dim as f64
                    * 8.0;
            }
        }
    }
    (bytes, flops)
}

/// The round on every stage; stages run one after another, each as slow
/// as its slowest rank (upstream cost.zig:138 round).
pub fn round(
    p: &Plan,
    ns: &[budget::Need],
    s: &model::Shape,
    x: Round,
    link: traffic::Link,
    eff: Efficiency,
) -> Cost {
    let rows = x.rows + x.prompt;
    let q = picked(s.experts, s.top_k, rows);
    let mut c = Cost {
        distinct: q * s.experts as f64,
        ..Cost::default()
    };
    let mut total = 0f64;
    for st in &p.stages {
        let mut moe_layers = 0u64;
        for l in st.layers.begin..st.layers.end {
            moe_layers += s.moe(l) as u64;
        }
        let att = attention(p, s, st, x);
        let mut worst = Cost::default();
        let mut worst_ms = -1f64;
        for k in 0..st.tensor {
            let rank = st.first + k;
            let n = &ns[rank as usize];
            let inv = &p.nodes[rank as usize];
            let dense = n.weight_bytes()
                - n.of(budget::Category::Experts)
                - n.of(budget::Category::Embed)
                - n.of(budget::Category::Vision)
                - n.of(budget::Category::Draft);
            let per_layer = if moe_layers == 0 {
                0.0
            } else {
                n.of(budget::Category::Experts) as f64 / moe_layers as f64
            };
            let held_experts: u32 = if st.expert == 1 {
                s.experts
            } else {
                s.experts / st.expert
            };
            let read = if st.expert == 1 {
                q * held_experts as f64
            } else {
                expected_max(st.expert, held_experts, q)
            };
            let experts =
                read * per_layer / held_experts.max(1) as f64 * moe_layers as f64;
            let expert_params = 3 * s.moe_inter * s.latent;
            let weight_flops = 2.0 * rows as f64
                * (dense as f64 / 2.0
                    + s.top_k as f64
                        * expert_params as f64
                        * moe_layers as f64
                        / st.tensor as f64);
            let bw = inv.bandwidth.max(1) as f64 * eff.memory;
            let r = Cost {
                dense_bytes: dense,
                expert_bytes: experts as u64,
                cache_bytes: att.0 as u64,
                flops: weight_flops + att.1,
                dense_ms: dense as f64 / bw * 1000.0,
                expert_ms: experts / bw * 1000.0,
                cache_ms: att.0 / bw * 1000.0,
                compute_ms: (weight_flops + att.1)
                    / (gflops(inv) * 1e9 * eff.compute)
                    * 1000.0,
                ..Cost::default()
            };
            let ms = r.memory_ms().max(r.compute_ms);
            if ms <= worst_ms {
                continue;
            }
            worst_ms = ms;
            worst = r;
        }
        total += worst_ms;
        c.dense_bytes += worst.dense_bytes;
        c.expert_bytes += worst.expert_bytes;
        c.cache_bytes += worst.cache_bytes;
        c.flops += worst.flops;
        c.dense_ms += worst.dense_ms;
        c.expert_ms += worst.expert_ms;
        c.cache_ms += worst.cache_ms;
        c.compute_ms += worst.compute_ms;
    }
    c.comm = traffic::round(
        p,
        s,
        traffic::Shape {
            rows: x.rows,
            prompt: x.prompt,
            residual: 2,
        },
        link,
    );
    c.host_ms = eff.host_ms + x.rows as f64 * 0.002;
    c.total_ms = total + c.comm.ms + c.host_ms;
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget;
    use crate::estimate;
    use crate::plan;
    use crate::plan::testing::{four, k3};
    use crate::traffic::{self, Link};

    /// K3 or GLM-5.3 on the four Studios with `opts`; caches sized for
    /// the streams and context given (upstream cost_test.zig:18 setup).
    struct Setup {
        s: model::Shape,
        p: Plan,
        ns: Vec<budget::Need>,
    }

    fn setup(glm: bool, opts: plan::Options) -> Setup {
        let s = if glm { model::glm53() } else { model::k3() };
        let c = if glm { estimate::glm(&s) } else { k3() };
        let nodes = four(512 * node::GIB, [0; 4]);
        let p = plan::plan(&c, &s, &nodes, opts).unwrap();
        let ns = budget::needs(&p, &c, &s);
        Setup { s, p, ns }
    }

    fn rate(x: &Setup, rows: u32, context: u64, link: Link) -> f64 {
        let c = round(
            &x.p,
            &x.ns,
            &x.s,
            Round {
                rows,
                streams: rows,
                context,
                ..Round::default()
            },
            link,
            Efficiency::default(),
        );
        c.tokens_per_second(rows as f64)
    }

    #[test]
    fn k3_at_32_64_and_128_streams_aggregate_rate_rises_with_dedup_polled_handoffs_beat_event_wakes() {
        // upstream cost_test.zig:32's test
        let x = setup(
            false,
            plan::Options {
                streams: 128,
                context: 8192,
                ..plan::Options::default()
            },
        );
        let r32 = rate(&x, 32, 8192, traffic::TB5_POLLED);
        let r64 = rate(&x, 64, 8192, traffic::TB5_POLLED);
        let r128 = rate(&x, 128, 8192, traffic::TB5_POLLED);
        assert!(r32 > 75.0 && r32 < 110.0, "r32 {r32}");
        assert!(r64 > r32 && r128 > r64 && r128 < 300.0, "r64 {r64} r128 {r128}");
        assert!(rate(&x, 32, 8192, traffic::TB5_EVENT) < r32);
        let one = round(
            &x.p,
            &x.ns,
            &x.s,
            Round { rows: 1, ..Round::default() },
            traffic::TB5_POLLED,
            Efficiency::default(),
        );
        let wide = round(
            &x.p,
            &x.ns,
            &x.s,
            Round {
                rows: 128,
                streams: 128,
                context: 8192,
                ..Round::default()
            },
            traffic::TB5_POLLED,
            Efficiency::default(),
        );
        assert!(wide.distinct > 0.85 * 896.0 && one.distinct < 17.0);
        assert!(wide.expert_bytes > 20 * one.expert_bytes);
        let chunk = round(
            &x.p,
            &x.ns,
            &x.s,
            Round {
                rows: 32,
                streams: 32,
                context: 8192,
                prompt: 512,
                ..Round::default()
            },
            traffic::TB5_POLLED,
            Efficiency::default(),
        );
        assert!(chunk.compute_ms > chunk.memory_ms());
    }

    #[test]
    fn glm53_in_fp8_reads_far_less_a_token_than_k3_and_128_streams_at_32k_context_fit_only_split_by_streams() {
        // upstream cost_test.zig:50's test
        let glm = setup(
            true,
            plan::Options {
                streams: 32,
                context: 8192,
                ..plan::Options::default()
            },
        );
        let k3s = setup(
            false,
            plan::Options {
                streams: 32,
                context: 8192,
                ..plan::Options::default()
            },
        );
        assert!(
            rate(&glm, 1, 2048, traffic::TB5_POLLED)
                > 1.8 * rate(&k3s, 1, 2048, traffic::TB5_POLLED)
        );
        assert!(
            rate(&glm, 32, 8192, traffic::TB5_POLLED)
                > 1.3 * rate(&k3s, 32, 8192, traffic::TB5_POLLED)
        );
        let heads = setup(
            true,
            plan::Options {
                streams: 128,
                context: 32768,
                ..plan::Options::default()
            },
        );
        let streams = setup(
            true,
            plan::Options {
                streams: 128,
                context: 32768,
                mla: plan::MlaSplit::Streams,
                ..plan::Options::default()
            },
        );
        assert!(!budget::all_fit(&budget::fits(&heads.p, &heads.ns)));
        assert!(budget::all_fit(&budget::fits(&streams.p, &streams.ns)));
        assert!(
            streams.ns[1].of(budget::Category::Attention)
                > 2 * heads.ns[1].of(budget::Category::Attention)
        );
        let hc = round(
            &heads.p,
            &heads.ns,
            &heads.s,
            Round {
                rows: 128,
                streams: 128,
                context: 32768,
                ..Round::default()
            },
            traffic::TB5_POLLED,
            Efficiency::default(),
        );
        let sc = round(
            &streams.p,
            &streams.ns,
            &streams.s,
            Round {
                rows: 128,
                streams: 128,
                context: 32768,
                ..Round::default()
            },
            traffic::TB5_POLLED,
            Efficiency::default(),
        );
        assert!(sc.cache_bytes * 3 < hc.cache_bytes);
    }

    #[test]
    fn the_traffic_walks_shape_the_round() {
        // upstream traffic.zig:107's test (riding the same fixtures)
        let c = k3();
        let s = model::k3();
        let nodes = four(512 * node::GIB, [0; 4]);
        let p = plan::plan(&c, &s, &nodes, plan::Options::default()).unwrap();
        let polled = traffic::round(
            &p,
            &s,
            traffic::Shape { rows: 32, prompt: 0, residual: 2 },
            traffic::TB5_POLLED,
        );
        let evented = traffic::round(
            &p,
            &s,
            traffic::Shape { rows: 32, prompt: 0, residual: 2 },
            traffic::TB5_EVENT,
        );
        assert_eq!(polled.reduce_scatters, 93 * 2);
        assert_eq!(evented.reduce_scatters, 0);
        assert_eq!(polled.steps, 93 * 4 + 92 * 2 + 2);
        assert!(
            polled.ms < 20.0 && evented.ms > 50.0 && polled.sent < evented.sent
        );
        let one = traffic::round(
            &p,
            &s,
            traffic::Shape { rows: 1, prompt: 0, residual: 2 },
            traffic::TB5_POLLED,
        );
        assert_eq!(one.reduce_scatters, 0);
        let chunk = traffic::round(
            &p,
            &s,
            traffic::Shape { rows: 32, prompt: 512, residual: 2 },
            traffic::TB5_POLLED,
        );
        assert!(chunk.largest <= traffic::MAX_WRITE && chunk.ms > polled.ms);
        let wide = traffic::round(
            &p,
            &s,
            traffic::Shape { rows: 128, prompt: 0, residual: 2 },
            traffic::TB5_POLLED,
        );
        assert_eq!(wide.largest, traffic::MAX_WRITE);
        let streams = plan::plan(
            &c,
            &s,
            &nodes,
            plan::Options {
                mla: plan::MlaSplit::Streams,
                ..plan::Options::default()
            },
        )
        .unwrap();
        let dp = traffic::round(
            &streams,
            &s,
            traffic::Shape { rows: 32, prompt: 0, residual: 2 },
            traffic::TB5_POLLED,
        );
        assert!(dp.sent < polled.sent && dp.steps < polled.steps);
    }

    #[test]
    fn picked_experts_and_their_expected_maximum_per_rank() {
        // upstream cost.zig:192's test
        let one_pick = picked(896, 16, 1);
        assert!((16.0 / 896.0 - one_pick).abs() <= one_pick * 1e-12);
        let one = expected_max(4, 224, picked(896, 16, 1));
        assert!(one > 5.0 && one < 6.5);
        let all = expected_max(4, 224, 1.0);
        assert!((224.0 - all).abs() <= all * 1e-9);
        assert!(expected_max(4, 224, picked(896, 16, 32)) > 100.0);
        let none = expected_max(4, 224, 0.0);
        assert!(none.abs() <= 1e-12);
    }
    /// Mirrors `zig/src/cluster/cost_test.zig:69` test "the cost tables for
    /// CLUSTER.md (TF_CLUSTER_REPORT=1)". Upstream prints the table only when
    /// that environment variable is set and asserts nothing; this host walk
    /// builds the same seven plan/context rows and both layout/link
    /// acceptance rounds without an environment gate or external table.
    #[test]
    fn the_cost_tables_for_cluster_md_are_bounded_host_reports() {
        let cases: [(&str, bool, plan::MlaSplit, u64); 7] = [
            ("K3 TP4xEP4, MLA by heads (prose)", false, plan::MlaSplit::Heads, 2048),
            ("K3 TP4xEP4, MLA by heads", false, plan::MlaSplit::Heads, 8192),
            ("K3 TP4xEP4, MLA by streams", false, plan::MlaSplit::Streams, 8192),
            ("K3 TP4xEP4, MLA by streams", false, plan::MlaSplit::Streams, 32768),
            ("GLM-5.3 TP4xEP4, MLA by heads", true, plan::MlaSplit::Heads, 8192),
            ("GLM-5.3 TP4xEP4, MLA by streams", true, plan::MlaSplit::Streams, 8192),
            ("GLM-5.3 TP4xEP4, MLA by streams", true, plan::MlaSplit::Streams, 32768),
        ];
        for (name, glm, mla, context) in cases {
            let x = setup(
                glm,
                plan::Options {
                    streams: 128,
                    context,
                    mla,
                    ..plan::Options::default()
                },
            );
            let text = crate::status::costs(&x.p, &x.ns, &x.s, context);
            assert!(text.starts_with("round"), "{name}");
            assert!(text.contains("1 row") && text.contains("128 rows"), "{name}");
            assert!(text.contains("32 + 512 prompt"), "{name}");
            // header + seven round rows
            assert_eq!(8, text.lines().count(), "{name}");
        }
        let layouts = [
            ("EP4", plan::Layout { tensor: 4, expert: 4, pipeline: 0 }),
            (
                "experts split",
                plan::Layout { tensor: 4, expert: 1, pipeline: 0 },
            ),
        ];
        for (label, layout) in layouts {
            let x = setup(
                false,
                plan::Options {
                    streams: 32,
                    context: 2048,
                    layout,
                    ..plan::Options::default()
                },
            );
            for (link_name, link) in [
                ("polled", traffic::TB5_POLLED),
                ("event", traffic::TB5_EVENT),
            ] {
                let c = round(
                    &x.p,
                    &x.ns,
                    &x.s,
                    Round {
                        rows: 32,
                        streams: 32,
                        context: 2048,
                        ..Round::default()
                    },
                    link,
                    Efficiency::default(),
                );
                assert!(c.dense_ms.is_finite() && c.expert_ms.is_finite());
                assert!(c.cache_ms.is_finite() && c.compute_ms.is_finite());
                assert!(c.compute_ms > 0.0 && c.total_ms.is_finite() && c.total_ms > 0.0);
                assert!(c.tokens_per_second(32.0).is_finite());
                assert!(c.comm.steps > 0 && c.comm.ms >= 0.0);
                assert!(
                    c.tokens_per_second(32.0) > 0.0,
                    "{label}/{link_name} rate must be positive"
                );
            }
        }
    }

}

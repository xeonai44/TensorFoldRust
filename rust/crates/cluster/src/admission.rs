//! Admission for converged rounds: the streams and context that fit,
//! rows a round, and prompt chunks riding decode rounds.
//!
//! Port of `zig/src/cluster/admission.zig` (112 lines). The fits-at walk
//! clones the plan with the swapped options where upstream copies the
//! struct over shared slices.

use crate::budget;
use crate::cost;
use crate::model;
use crate::plan::Plan;
use crate::round::Row;
use crate::traffic;

/// Every rank's need with caches for `streams` x `context` in place of
/// the plan's, against its GPU limit (upstream admission.zig:13 fitsAt).
pub fn fits_at(
    p: &Plan,
    ns: &[budget::Need],
    s: &model::Shape,
    streams: u32,
    context: u64,
) -> bool {
    let mut q = Plan::clone(p);
    q.opts.streams = streams;
    q.opts.context = context;
    for (r, n) in ns.iter().enumerate() {
        let held = budget::caches(&q, s, r as u32);
        let need = n.weight_bytes()
            + n.drafter
            + budget::buffers(&q, s, r as u32)
            + held.0
            + held.1
            + p.opts.margin;
        if need > p.nodes[r].gpu_limit {
            return false;
        }
    }
    true
}

/// The most streams whose caches fit every rank at `context` (0 when
/// even one does not) (upstream admission.zig:26 maxStreams).
pub fn max_streams(p: &Plan, ns: &[budget::Need], s: &model::Shape, context: u64) -> u32 {
    let mut lo = 0u32;
    let mut hi = 1u32 << 16;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits_at(p, ns, s, mid, context) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// The longest context every one of `streams` streams can hold (upstream
/// admission.zig:37 maxContext).
pub fn max_context(p: &Plan, ns: &[budget::Need], s: &model::Shape, streams: u32) -> u64 {
    let mut lo = 0u64;
    let mut hi = s.max_context.max(1);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits_at(p, ns, s, streams, mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// A plan to choose among: its placements and every rank's need
/// (upstream admission.zig:48 Candidate).
pub struct Candidate<'a> {
    pub p: &'a Plan,
    pub ns: &'a [budget::Need],
}

/// The candidate that fits its planned streams and context with the
/// fastest round at that many rows (else the first) (upstream
/// admission.zig:51 best).
pub fn best(cands: &[Candidate], s: &model::Shape, link: traffic::Link) -> usize {
    let mut pick: Option<usize> = None;
    let mut pick_ms = f64::INFINITY;
    for (i, c) in cands.iter().enumerate() {
        let o = c.p.opts;
        if !fits_at(c.p, c.ns, s, o.streams, o.context) {
            continue;
        }
        let ms = cost::round(
            c.p,
            c.ns,
            s,
            cost::Round {
                rows: o.streams,
                streams: o.streams,
                context: o.context,
                ..cost::Round::default()
            },
            link,
            cost::Efficiency::default(),
        )
        .total_ms;
        if ms >= pick_ms {
            continue;
        }
        pick = Some(i);
        pick_ms = ms;
    }
    pick.unwrap_or(0)
}

/// The round's row limits (upstream admission.zig:65 Limits).
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Rows one round may carry: decode windows plus prompt rows.
    pub rows: u32,
    /// Prompt rows a round takes while streams decode.
    pub chunk: u32,
}

/// Prompt rows that keep a round within (1 + share) of its decode-only
/// time, in steps of 16, at least 16 (upstream admission.zig:73
/// chunkRows).
pub fn chunk_rows(
    p: &Plan,
    ns: &[budget::Need],
    s: &model::Shape,
    decode: u32,
    context: u64,
    share: f64,
    link: traffic::Link,
) -> u32 {
    let base = cost::round(
        p,
        ns,
        s,
        cost::Round {
            rows: decode,
            streams: decode,
            context,
            ..cost::Round::default()
        },
        link,
        cost::Efficiency::default(),
    )
    .total_ms;
    let mut chunk = 16u32;
    while chunk < 4096 {
        let x = cost::Round {
            rows: decode,
            streams: decode + 1,
            context,
            prompt: chunk + 16,
            ..cost::Round::default()
        };
        if cost::round(p, ns, s, x, link, cost::Efficiency::default()).total_ms
            > base * (1.0 + share)
        {
            break;
        }
        chunk += 16;
    }
    chunk
}

/// A prompt being filled into its slot's caches a chunk at a time
/// (upstream admission.zig:84 Pending — the tokens ride the caller's
/// slice).
#[derive(Clone, Copy, Debug)]
pub struct Pending<'a> {
    pub slot: u32,
    pub tokens: &'a [u32],
    pub done: u32,
}

impl<'a> Pending<'a> {
    pub fn new(slot: u32, tokens: &'a [u32]) -> Pending<'a> {
        Pending {
            slot,
            tokens,
            done: 0,
        }
    }

    pub fn left(&self) -> u32 {
        (self.tokens.len() - self.done as usize) as u32
    }
}

/// One round's rows: every decode row first, then prompt rows oldest
/// prompt first, within the limits (upstream admission.zig:95 compose).
pub fn compose(limits: Limits, decode: &[Row], pending: &mut [Pending]) -> Vec<Row> {
    let mut out: Vec<Row> = decode.to_vec();
    let mut room = limits
        .chunk
        .min(limits.rows.saturating_sub(decode.len() as u32));
    for p in pending.iter_mut() {
        while room > 0 && p.left() > 0 {
            let at = p.done as usize;
            out.push(Row {
                slot: p.slot,
                token: p.tokens[at],
                index: at as u32,
                sample: at + 1 == p.tokens.len(),
            });
            p.done += 1;
            room -= 1;
        }
        if room == 0 {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node;
    use crate::plan::testing::four;
    use crate::plan::{self, Options, testing};
    use crate::traffic::TB5_POLLED;

    #[test]
    fn k3_and_glm53_hold_128_streams_at_8k_either_way_at_32k_only_with_mla_split_by_streams() {
        // upstream admission_test.zig:15's test
        for glm in [false, true] {
            let heads = setup(
                glm,
                Options {
                    streams: 128,
                    context: 32768,
                    ..Options::default()
                },
            );
            let streams = setup(
                glm,
                Options {
                    streams: 128,
                    context: 32768,
                    mla: plan::MlaSplit::Streams,
                    ..Options::default()
                },
            );
            assert!(fits_at(&heads.p, &heads.ns, &heads.s, 128, 8192));
            assert!(fits_at(&streams.p, &streams.ns, &streams.s, 128, 8192));
            assert!(!fits_at(&heads.p, &heads.ns, &heads.s, 128, 32768));
            assert!(fits_at(&streams.p, &streams.ns, &streams.s, 128, 32768));
            assert!(max_streams(&heads.p, &heads.ns, &heads.s, 32768) >= 32);
            assert!(max_streams(&streams.p, &streams.ns, &streams.s, 32768) > 128);
            assert!(max_context(&heads.p, &heads.ns, &heads.s, 32) > 65536);
            assert_eq!(
                best(
                    &[
                        Candidate {
                            p: &heads.p,
                            ns: &heads.ns
                        },
                        Candidate {
                            p: &streams.p,
                            ns: &streams.ns
                        },
                    ],
                    &heads.s,
                    TB5_POLLED
                ),
                1
            );
        }
        let k3s = setup(
            false,
            Options {
                streams: 32,
                context: 8192,
                mla: plan::MlaSplit::Streams,
                ..Options::default()
            },
        );
        let k3x = setup(
            false,
            Options {
                streams: 32,
                context: 8192,
                layout: plan::Layout {
                    tensor: 4,
                    expert: 1,
                    ..plan::Layout::default()
                },
                ..Options::default()
            },
        );
        let base = setup(
            false,
            Options {
                streams: 32,
                context: 8192,
                ..Options::default()
            },
        );
        assert_eq!(
            best(
                &[
                    Candidate {
                        p: &base.p,
                        ns: &base.ns
                    },
                    Candidate {
                        p: &k3s.p,
                        ns: &k3s.ns
                    },
                ],
                &base.s,
                TB5_POLLED
            ),
            0
        );
        assert_eq!(
            best(
                &[
                    Candidate {
                        p: &base.p,
                        ns: &base.ns
                    },
                    Candidate {
                        p: &k3s.p,
                        ns: &k3s.ns
                    },
                    Candidate {
                        p: &k3x.p,
                        ns: &k3x.ns
                    },
                ],
                &base.s,
                TB5_POLLED
            ),
            2
        );
        let chunk = chunk_rows(&base.p, &base.ns, &base.s, 32, 8192, 0.5, TB5_POLLED);
        assert!((32..=128).contains(&chunk));
    }

    #[test]
    fn a_round_takes_every_decode_row_then_prompt_rows_oldest_first_up_to_the_chunk_and_the_row_limit()
     {
        // upstream admission_test.zig:40's test
        let decode = [
            Row {
                slot: 0,
                token: 5,
                index: 9,
                sample: true,
            },
            Row {
                slot: 1,
                token: 6,
                index: 4,
                sample: true,
            },
        ];
        let mut pending = [
            Pending::new(7, &[1, 2, 3]),
            Pending::new(8, &[4, 5, 6, 7, 8]),
        ];
        let rows = compose(Limits { rows: 8, chunk: 5 }, &decode, &mut pending);
        assert_eq!(rows.len(), 7);
        assert_eq!(&rows[..2], &decode);
        assert_eq!(
            rows[4],
            Row {
                slot: 7,
                token: 3,
                index: 2,
                sample: true
            }
        );
        assert_eq!(
            rows[6],
            Row {
                slot: 8,
                token: 5,
                index: 1,
                sample: false
            }
        );
        assert_eq!(pending[1].left(), 3);
        let tight = compose(Limits { rows: 3, chunk: 5 }, &decode, &mut pending);
        assert_eq!(tight.len(), 3);
        assert_eq!(pending[1].left(), 2);
    }

    fn solo_decode(prompt: &[u32], max_new: usize, seed: u64) -> Vec<u32> {
        let mut c = crate::toy_cluster::Cluster::new(
            crate::toy::Weights::init(crate::toy::Dims::default(), seed),
            1,
            crate::toy_cluster::Variant::default(),
        );
        let rows: Vec<Row> = prompt
            .iter()
            .enumerate()
            .map(|(i, t)| Row {
                slot: 0,
                token: *t,
                index: i as u32,
                sample: i + 1 == prompt.len(),
            })
            .collect();
        let mut logits = c.run(&rows);
        let vocab = crate::toy::Dims::default().vocab as usize;
        let mut out = Vec::with_capacity(max_new);
        for j in 0..max_new {
            let t = c.leader.draw(&logits[..vocab], None, 0).unwrap();
            out.push(t);
            logits = c.run(&[Row {
                slot: 0,
                token: t,
                index: (prompt.len() + j) as u32,
                sample: true,
            }]);
        }
        c.stop();
        out
    }

    /// Each stream's greedy tokens when 32 streams join a few at a time,
    /// their prompts chunked into decode rounds (upstream
    /// admission_test.zig:62 converged).
    fn converged(
        weights_seed: u64,
        n: u32,
        variant: crate::toy_cluster::Variant,
        prompts: &[Vec<u32>],
        max_new: usize,
    ) -> Vec<Vec<u32>> {
        let mut c = crate::toy_cluster::Cluster::new(
            crate::toy::Weights::init(crate::toy::Dims::default(), weights_seed),
            n,
            variant,
        );
        let mut outs: Vec<Vec<u32>> = vec![Vec::new(); prompts.len()];
        let mut pending: Vec<Pending<'_>> = Vec::new();
        let mut joined = 0usize;
        let mut rounds = 0usize;
        let vocab = crate::toy::Dims::default().vocab as usize;
        loop {
            while joined < prompts.len() && joined <= rounds * 3 {
                pending.push(Pending::new(joined as u32, &prompts[joined]));
                joined += 1;
            }
            let mut decode: Vec<Row> = Vec::new();
            for (i, out) in outs.iter().enumerate() {
                if out.is_empty() || out.len() >= max_new {
                    continue;
                }
                let index = (prompts[i].len() + out.len() - 1) as u32;
                decode.push(Row {
                    slot: i as u32,
                    token: *out.last().unwrap(),
                    index,
                    sample: true,
                });
            }
            if decode.is_empty() && joined == prompts.len() && pending.is_empty() {
                break;
            }
            let rows = compose(Limits { rows: 40, chunk: 9 }, &decode, &mut pending);
            while !pending.is_empty() && pending[0].left() == 0 {
                pending.remove(0);
            }
            let logits = c.run(&rows);
            let mut k = 0usize;
            for row in &rows {
                if !row.sample {
                    continue;
                }
                let t = c
                    .leader
                    .draw(&logits[k * vocab..][..vocab], None, 0)
                    .unwrap();
                outs[row.slot as usize].push(t);
                k += 1;
            }
            rounds += 1;
        }
        c.stop();
        outs
    }

    /// Mirrors `admission_test.zig:93` test "32 toy streams join while others
    /// decode, prompt chunks in the same rounds: each emits its solo decode,
    /// any variant". Labelled adaptation: SplitMix64 replaces Zig's
    /// `DefaultPrng` for the prompt lengths and tokens; the assertions compare
    /// each stream's clustered decode with its solo decode, so they hold for
    /// any deterministic prompts.
    #[test]
    fn mount_32_toy_streams_join_while_others_decode_each_emits_its_solo_decode() {
        let mut state = 7u64;
        let mut next = move || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) >> 11
        };
        let vocab = u64::from(crate::toy::Dims::default().vocab);
        let mut prompts: Vec<Vec<u32>> = Vec::new();
        for _ in 0..32 {
            let len = 2 + (next() % 22) as usize;
            let mut prompt = Vec::with_capacity(len);
            for _ in 0..len {
                prompt.push((next() % vocab) as u32);
            }
            prompts.push(prompt);
        }
        let max_new = 6usize;
        let cases = [
            (4u32, crate::toy_cluster::Variant::default()),
            (
                4,
                crate::toy_cluster::Variant {
                    by_streams: true,
                    split_sums: true,
                    ..crate::toy_cluster::Variant::default()
                },
            ),
            (
                3,
                crate::toy_cluster::Variant {
                    by_streams: true,
                    ..crate::toy_cluster::Variant::default()
                },
            ),
        ];
        for (n, variant) in cases {
            let outs = converged(6, n, variant, &prompts, max_new);
            for (prompt, got) in prompts.iter().zip(&outs) {
                assert_eq!(&solo_decode(prompt, max_new, 6), got);
            }
        }
    }

    /// (upstream cost_test.zig:18 setup, over the shared fixtures)
    struct Setup {
        s: model::Shape,
        p: Plan,
        ns: Vec<budget::Need>,
    }

    fn setup(glm: bool, opts: Options) -> Setup {
        let s = if glm { model::glm53() } else { model::k3() };
        let c = if glm {
            crate::estimate::glm(&s)
        } else {
            testing::k3()
        };
        let nodes = four(512 * node::GIB, [0; 4]);
        let p = plan::plan(&c, &s, &nodes, opts).unwrap();
        let ns = budget::needs(&p, &c, &s);
        Setup { s, p, ns }
    }
    /// Mirrors `zig/src/cluster/admission_test.zig:118` test "the admission
    /// tables for CLUSTER.md (TF_CLUSTER_REPORT=1)". Upstream prints the
    /// table only when that environment variable is set and asserts nothing;
    /// this host walk runs every row without an environment gate or external
    /// table and pins the computed values.
    #[test]
    fn the_admission_tables_for_cluster_md_are_bounded_host_reports() {
        for glm in [false, true] {
            for mla in [plan::MlaSplit::Heads, plan::MlaSplit::Streams] {
                let x = setup(
                    glm,
                    Options {
                        streams: 32,
                        context: 8192,
                        mla,
                        ..Options::default()
                    },
                );
                let max_8k = max_streams(&x.p, &x.ns, &x.s, 8192);
                let max_32k = max_streams(&x.p, &x.ns, &x.s, 32768);
                let max_ctx = max_context(&x.p, &x.ns, &x.s, 32);
                assert!(max_8k >= 128, "glm={glm} mla={mla:?} max_8k={max_8k}");
                assert!(max_32k >= 32, "glm={glm} mla={mla:?} max_32k={max_32k}");
                assert!(max_ctx > 65536, "glm={glm} mla={mla:?} max_ctx={max_ctx}");
                for ctx in [8192u64, 32768] {
                    for n in [32u32, 64, 128] {
                        let mut q = x.p.clone();
                        q.opts.streams = n;
                        q.opts.context = ctx;
                        let mut worst = 0u64;
                        let mut kv = 0u64;
                        let mut state = 0u64;
                        for (r, need) in x.ns.iter().enumerate() {
                            let held = budget::caches(&q, &x.s, r as u32);
                            let total = need.weight_bytes()
                                + need.drafter
                                + budget::buffers(&q, &x.s, r as u32)
                                + held.0
                                + held.1
                                + q.opts.margin;
                            if total < worst {
                                continue;
                            }
                            worst = total;
                            kv = held.0;
                            state = held.1;
                        }
                        assert!(worst > 0 && budget::gb(worst).is_finite());
                        assert!(budget::gb(kv) >= 0.0 && budget::gb(state) >= 0.0);
                        let fit = fits_at(&x.p, &x.ns, &x.s, n, ctx);
                        if ctx == 8192 && n <= 64 {
                            assert!(fit, "glm={glm} mla={mla:?} {n} x {ctx} should fit");
                        }
                        if ctx == 32768 && n == 128 {
                            assert_eq!(fit, mla == plan::MlaSplit::Streams);
                        }
                    }
                }
                let chunk = chunk_rows(&x.p, &x.ns, &x.s, 32, 8192, 0.5, TB5_POLLED);
                assert!(chunk > 0, "glm={glm} mla={mla:?} chunk={chunk}");
            }
        }
    }
}

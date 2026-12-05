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
pub fn max_streams(
    p: &Plan,
    ns: &[budget::Need],
    s: &model::Shape,
    context: u64,
) -> u32 {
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
pub fn max_context(
    p: &Plan,
    ns: &[budget::Need],
    s: &model::Shape,
    streams: u32,
) -> u64 {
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
pub fn compose(
    limits: Limits,
    decode: &[Row],
    pending: &mut [Pending],
) -> Vec<Row> {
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
    use crate::plan::{self, testing, Options};
    use crate::plan::testing::four;
    use crate::traffic::TB5_POLLED;

    #[test]
    fn k3_and_glm53_hold_128_streams_at_8k_either_way_at_32k_only_with_mla_split_by_streams() {
        // upstream admission_test.zig:15's test
        for glm in [false, true] {
            let heads = setup(glm, Options {
                streams: 128,
                context: 32768,
                ..Options::default()
            });
            let streams = setup(glm, Options {
                streams: 128,
                context: 32768,
                mla: plan::MlaSplit::Streams,
                ..Options::default()
            });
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
        let k3s = setup(false, Options {
            streams: 32,
            context: 8192,
            mla: plan::MlaSplit::Streams,
            ..Options::default()
        });
        let k3x = setup(false, Options {
            streams: 32,
            context: 8192,
            layout: plan::Layout { tensor: 4, expert: 1, ..plan::Layout::default() },
            ..Options::default()
        });
        let base = setup(false, Options {
            streams: 32,
            context: 8192,
            ..Options::default()
        });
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
    fn a_round_takes_every_decode_row_then_prompt_rows_oldest_first_up_to_the_chunk_and_the_row_limit() {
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
        let rows = compose(
            Limits { rows: 8, chunk: 5 },
            &decode,
            &mut pending,
        );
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

    /// (upstream cost_test.zig:18 setup, over the shared fixtures)
    struct Setup {
        s: model::Shape,
        p: Plan,
        ns: Vec<budget::Need>,
    }

    fn setup(glm: bool, opts: Options) -> Setup {
        let s = if glm { model::glm53() } else { model::k3() };
        let c = if glm { crate::estimate::glm(&s) } else { testing::k3() };
        let nodes = four(512 * node::GIB, [0; 4]);
        let p = plan::plan(&c, &s, &nodes, opts).unwrap();
        let ns = budget::needs(&p, &c, &s);
        Setup { s, p, ns }
    }
}

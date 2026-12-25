//! Copy-only rounds still absorb every kept target row so neural drafting can
//! resume at any rejection.
//!
//! Port of `zig/src/core/lanes/root_copy.zig` (28 lines) and its tests
//! (`root_copy_test.zig`, 172 lines; the full external-drafter walks stay with
//! the deferred `Drafted` fixtures and are noted in the port report).

use crate::backend::DraftRequest;
use crate::engine::Engine;
use crate::windows;
use crate::Error;

/// Upstream: `root_copy.zig:7  pub fn prepare`.
///
/// Returns the requests to draft: unchanged (empty depth) when no root copy
/// proposal precedes neural drafting, else the same requests with root-copy
/// entries turned into depth-0/draft-less asks.
pub fn prepare<'a, 's>(
    e: &mut Engine<'_>,
    requests: &[DraftRequest<'a, 's>],
) -> Result<Vec<DraftRequest<'a, 's>>, Error> {
    if !e.cfg.root_copies {
        return Ok(requests.to_vec());
    }
    let mut out: Option<Vec<DraftRequest<'a, 's>>> = None;
    for (i, r) in requests.iter().enumerate() {
        // Safety: the request's stream is live under the crate invariants.
        let (depth, finished, drafts, miss, forced, has_pending) = unsafe {
            let s = &*r.stream;
            (
                r.depth,
                s.finished,
                s.drafts,
                s.root_copy_miss,
                !s.force.is_empty(),
                s.pending.is_some(),
            )
        };
        if depth == 0 || finished || !drafts || miss || forced {
            continue;
        }
        let copies = if r.rows.is_none() && !has_pending {
            // Safety: the stream and its proposer under the crate invariants;
            // the proposer does not re-enter the stream.
            let Some(first) = r.first else {
                continue;
            };
            let (proposer, lone, context, draft_room) = unsafe {
                let s = &mut *r.stream;
                let Some(p) = s.proposer.as_deref_mut() else {
                    continue;
                };
                let proposer: *mut dyn crate::proposer::Proposer = p;
                (proposer, e.alone, &s.context as *const Vec<u32>, s.draft_room())
            };
            if !e.cfg.lone_copies && lone {
                continue;
            }
            let pending = e.read_feed(first)?;
            let most = (e.cfg.max_copy as i64).min(draft_room - 1);
            // Safety: the context is the stream's own and the proposer only
            // reads it until the next propose (upstream's contract).
            let got: &[u32] = unsafe { (*proposer).propose_after(&*context, &[pending], most) }
                .unwrap_or(&[]);
            let least = if lone && e.cfg.context_copies { 1 } else { 2 };
            let last_match = unsafe { (*proposer).last_match() };
            got.len() >= least && last_match >= e.cfg.enter_match
        } else {
            !windows::copy_proposal(e, r.stream)?.tokens.is_empty()
        };
        if !copies {
            continue;
        }
        let vec = out.get_or_insert_with(|| requests.to_vec());
        vec[i].depth = 0;
        vec[i].lanes = None;
        vec[i].ranks = false;
    }
    Ok(out.unwrap_or_else(|| requests.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::stream::{Spec, Stream};
    use crate::windows::Kind;
    use crate::FixedClock;

    fn model() -> Model<'static> {
        Model {
            exact_width: 16,
            batch_rows: 32,
            hidden_rows: true,
            context_copies: true,
            copy_match: 3,
            root_copies: true,
            ..Model::default()
        }
    }

    /// Mirrors `root_copy_test.zig:18` test "root copy: context continuation takes
    /// precedence over an already held neural tree".
    #[test]
    fn context_continuation_takes_precedence_over_a_held_neural_tree() {
        let conf = Config::new(&model(), 16, 15).unwrap();
        let mut target = Fake::new();
        let mut clock = FixedClock::default();
        let mut core = Engine::init(&conf, &mut target, &mut clock);
        core.alone = true;
        let mut stream = Stream::init(Spec::new("copy", &[1, 2, 3], 32));
        let state = core.arena();
        let ids: &'static [u32] = state.alloc_slice_copy(&[77, 88]);
        let parents: &'static [i32] = state.alloc_slice_copy(&[-1, -1]);
        stream.pending = Some(4);
        stream.next = Some(crate::stream::Held {
            count: 2,
            tokens: Some(ids.to_vec()),
            parents: Some(parents.to_vec()),
        });
        let p = windows::plan(&mut core, &mut stream, Some(windows::Copy {
            tokens: &[5, 6, 7],
            recalled: false,
        }))
        .unwrap();
        assert_eq!(p.kind, Kind::Copy);
        assert_eq!(p.tokens, &[5, 6, 7]);
        assert!(p.parents.is_none() && p.held == 0);
    }
    /// Mirrors `root_copy_test.zig:112` test "root copy: a headless pipelined
    /// stream retries copies after its one-token rejection fallback".
    #[test]
    fn headless_pipelined_stream_retries_copies_after_rejection_fallback() {
        let mut prompt = [0u32; 120];
        for (i, t) in prompt.iter_mut().enumerate() {
            *t = (11 + i % 3) as u32;
        }
        let mut m = model();
        m.gpu_tokens = true;
        let conf = Config::new(&m, 16, 15).unwrap();
        let mut target = Fake::new();
        target.probe_prompt = prompt.len();
        target.cycle_after = Some(0);
        let mut clock = FixedClock::default();
        let mut core = Engine::init(&conf, &mut target, &mut clock);
        let mut suffix = crate::proposer::SuffixLookup::new(crate::proposer::Params {
            min_match: 3,
            ..crate::proposer::Params::default()
        })
        .unwrap();
        let mut stream = Box::new(Stream::init(Spec {
            proposer: Some(Box::new(
                crate::proposer::SuffixLookup::new(crate::proposer::Params {
                    min_match: 3,
                    ..crate::proposer::Params::default()
                })
                .unwrap(),
            )),
            ..Spec::new("headless", &prompt, 80)
        }));
        let ptr: *mut Stream<'_> = &mut *stream;
        unsafe { core.add_stream(ptr) }.unwrap();
        stream.root_copy_miss = true;
        core.step().unwrap();
        assert!(!stream.root_copy_miss);
        let copy = windows::copy_proposal(&mut core, ptr).unwrap();
        assert!(!copy.tokens.is_empty());
        let _ = &mut suffix;
    }

    /// Mirrors `root_copy_test.zig:135` test "root copy: shared-round pricing
    /// counts the head passes actually performed".
    #[test]
    fn shared_round_pricing_counts_head_passes_actually_performed() {
        let mut prompt = [0u32; 120];
        for (i, t) in prompt.iter_mut().enumerate() {
            *t = (11 + i % 3) as u32;
        }
        let costs: Vec<crate::config::Cost> = (1..=32)
            .map(|i| crate::config::Cost {
                width: i,
                ms: 1.0 + f64::from(i) * 0.01,
            })
            .collect();
        let mut m = model();
        m.mtp = true;
        m.speculate = true;
        m.speculate_early = false;
        m.drafts = 6;
        m.draft_streams = true;
        m.mtp_step_ms = 3.0;
        m.window_costs = &costs[..16];
        m.shared_costs = &costs;
        let conf = Config::new(&m, 16, 15).unwrap();
        let mut target = Fake::new();
        target.probe_prompt = prompt.len();
        target.cycle_after = Some(0);
        let mut clock = FixedClock::default();
        let mut core = Engine::init(&conf, &mut target, &mut clock);
        let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
        let mut suffixes: Vec<crate::proposer::SuffixLookup> = Vec::new();
        for _ in 0..2 {
            let suffix = crate::proposer::SuffixLookup::new(crate::proposer::Params {
                min_match: 3,
                ..crate::proposer::Params::default()
            })
            .unwrap();
            let s = Box::new(Stream::init(Spec {
                proposer: Some(Box::new(
                    crate::proposer::SuffixLookup::new(crate::proposer::Params {
                        min_match: 3,
                        ..crate::proposer::Params::default()
                    })
                    .unwrap(),
                )),
                ..Spec::new("copy", &prompt, 80)
            }));
            streams.push(s);
            suffixes.push(suffix);
            let ptr: *mut Stream<'_> = &mut **streams.last_mut().unwrap();
            unsafe { core.add_stream(ptr) }.unwrap();
        }
        core.step().unwrap();
        assert!(core.shared_rounds > 0);
        assert!(!core.rule.greedy_overhead.is_empty());
        for over in &core.rule.greedy_overhead {
            assert_eq!(over.head, 0.0);
        }
        let _ = &mut suffixes;
        drop(streams);
    }

}

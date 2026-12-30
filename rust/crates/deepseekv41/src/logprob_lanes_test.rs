//! The real DeepSeek lane adapter: first/verify rows survive shared rounds,
//! draft rejection and tree remapping.
//!
//! Port of `zig/src/families/deepseek_v41/logprob_lanes_test.zig` (144 lines):
//! the `ScoredTwin` target and its full scored-prompt lanes-engine walk
//! (`:91`). The twin, drafter, resolvers, lanes backend and lanes engine are
//! all existing safe host APIs (`draft_twin`, `draft_branches`, `draft_lanes`,
//! `tensorfold_lanes`), so the walk runs host-only with no device or unported
//! engine gap.
//!
//! Labelled adaptations:
//! - `ScoredTwin`'s raw iface vtable / `*anyopaque` context become the safe
//!   `draft_iface::Target` impl with `ScoredChains` over `draft_branches::Chains`;
//!   tree resolution and its `scored` chain callback use the split borrows of
//!   `ScoredTwin`'s fields.
//! - Upstream imports `logprob_pipe.score` (`logprob_pipe.zig:63`), which is
//!   concurrently owned by unmerged `tf-int140`; this test-only module carries
//!   a local `score` mirror (plus `logprob_test.zig`'s `reference`/`equal`)
//!   so the walk is executable now. Switch to `crate::logprob_pipe::score`
//!   once that module lands.
//! - The scored tree callback maps `Target` errors to `BranchError::TreeRows`
//!   (window) / `BranchError::LogprobRow` (row scoring), as the safe
//!   `Chains` trait only carries `BranchError`.

use crate::draft_branches::{
    BranchError, Chains, Resolver, ScoredSegment, Segment as BranchSegment,
};
use crate::draft_costs;
use crate::draft_depth;
use crate::draft_iface::{Segment, Taps, Target, named_error};
use crate::draft_lanes::{Lanes, Options};
use crate::draft_twin::{Dims, Drafter, Twin};
use crate::sampling::{exp, log};
use tensorfold_engine::MAX_TOP;
use tensorfold_lanes::{Config, Engine, FixedClock, LogprobRow, Spec, Stream};

use tensorfold_lanes::Sampling as EngineSampling;
use tensorfold_lanes::sampling::Sampling as LanesSampling;

fn to_engine(s: Option<LanesSampling>) -> Option<EngineSampling> {
    s.map(|s| EngineSampling {
        seed: s.seed,
        temperature: s.temperature,
        top_p: s.top_p,
        top_k: s.top_k,
        min_p: s.min_p,
    })
}

fn to_lanes(s: Option<EngineSampling>) -> Option<LanesSampling> {
    s.map(|s| LanesSampling {
        seed: s.seed,
        temperature: s.temperature,
        top_k: s.top_k,
        top_p: s.top_p,
        min_p: s.min_p,
    })
}

/// Local mirror of `logprob_pipe.zig:63  pub fn score` (see module note:
/// test-only until the concurrent `logprob_pipe` port lands).
fn score(values: &[f32], token: u32, k: u8) -> Result<LogprobRow, tensorfold_lanes::Error> {
    if values.is_empty() || token as usize >= values.len() || k as usize > MAX_TOP {
        return Err(named_error("LogprobRow"));
    }
    let mut maximum = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() || v == f32::INFINITY {
            return Err(named_error("NonFiniteLogit"));
        }
        maximum = maximum.max(f64::from(v));
    }
    if !maximum.is_finite() {
        return Err(named_error("NoFiniteLogit"));
    }
    let mut sum = 0.0f64;
    for &v in values {
        sum += exp(f64::from(v) - maximum);
    }
    let mass = log(sum);
    let mut out = LogprobRow {
        token,
        logprob: ((f64::from(values[token as usize]) - maximum) - mass) as f32,
        ..LogprobRow::default()
    };
    let want = (k as usize).min(values.len());
    for (id, &v) in values.iter().enumerate() {
        out.rank += u32::from(v >= values[token as usize]);
        let mut at = 0usize;
        while at < out.count as usize && values[out.ids[at] as usize] >= v {
            at += 1;
        }
        if at >= want {
            continue;
        }
        let end = (out.count as usize).min(want - 1);
        let mut j = end;
        while j > at {
            out.ids[j] = out.ids[j - 1];
            j -= 1;
        }
        out.ids[at] = id as u32;
        out.count = ((out.count as usize + 1).min(want)) as u8;
    }
    for i in 0..out.count as usize {
        let id = out.ids[i] as usize;
        out.logprobs[i] = ((f64::from(values[id]) - maximum) - mass) as f32;
    }
    Ok(out)
}

/// Local mirror of `logprob_test.zig:10  pub fn reference` (independent sorted
/// float64 probability reference).
fn reference(values: &[f32], token: u32, k: u8) -> LogprobRow {
    let mut ids: Vec<u32> = (0..values.len() as u32).collect();
    ids.sort_by(|&x, &y| {
        values[x as usize]
            .partial_cmp(&values[y as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.cmp(&y))
            .reverse()
    });
    let max = f64::from(values[ids[0] as usize]);
    let mut total = 0.0f64;
    for &id in &ids {
        total += exp(f64::from(values[id as usize]) - max);
    }
    let logp = |id: u32| -> f32 { log(exp(f64::from(values[id as usize]) - max) / total) as f32 };
    let count = values.len().min(k as usize);
    let mut out = LogprobRow {
        token,
        logprob: logp(token),
        count: count as u8,
        ..LogprobRow::default()
    };
    for &v in values {
        out.rank += u32::from(v >= values[token as usize]);
    }
    for i in 0..count {
        let id = ids[i];
        out.ids[i] = id;
        out.logprobs[i] = logp(id);
    }
    out
}

/// Local mirror of `logprob_test.zig:31  pub fn equal`.
fn equal(expected: LogprobRow, actual: LogprobRow) -> Result<(), String> {
    let approx = |e: f32, v: f32| -> bool {
        if e.is_infinite() {
            e == v
        } else {
            (e - v).abs() <= 2e-6
        }
    };
    if expected.token != actual.token
        || expected.count != actual.count
        || expected.rank != actual.rank
        || !approx(expected.logprob, actual.logprob)
    {
        return Err(format!("expected {expected:?}, got {actual:?}"));
    }
    let n = expected.count as usize;
    if expected.ids[..n] != actual.ids[..n] {
        return Err(format!("ids: expected {expected:?}, got {actual:?}"));
    }
    for (e, &v) in expected.logprobs[..n]
        .iter()
        .zip(actual.logprobs[..n].iter())
    {
        if !approx(*e, v) {
            return Err(format!(
                "top logprobs: expected {expected:?}, got {actual:?}"
            ));
        }
    }
    Ok(())
}

/// The twin as a scored target, as `logprob_lanes_test.zig:11 ScoredTwin`.
struct ScoredTwin {
    t: Twin,
    resolve: bool,
    resolvers: [Resolver; 4],
    scored: usize,
}

struct ScoredChains<'a> {
    t: &'a mut Twin,
    scored: &'a mut usize,
}

fn branch_err(e: BranchError) -> tensorfold_lanes::Error {
    named_error(match e {
        BranchError::TreeRows => "TreeRows",
        BranchError::TreeParents => "TreeParents",
        BranchError::TreeDraws => "TreeDraws",
        BranchError::BranchUnstable => "BranchUnstable",
        BranchError::NotResolved => "NotResolved",
        BranchError::NoTree => "NoTree",
        BranchError::LogprobRow => "LogprobRow",
        BranchError::LogprobsUnsupported => "LogprobsUnsupported",
    })
}

fn score_at(
    t: &Twin,
    slot: u32,
    r: usize,
    prev: u32,
    token: u32,
    k: u8,
) -> Result<LogprobRow, tensorfold_lanes::Error> {
    let d = t.dims();
    let taps = t.run_taps(slot);
    let dim = d.dim as usize;
    let off = r * taps.stride as usize;
    let h = &taps.data[off..off + dim];
    let mut values = [0f32; 48];
    t.logits(h, prev, &mut values[..d.vocab as usize]);
    score(&values[..d.vocab as usize], token, k)
}

impl Chains for ScoredChains<'_> {
    fn run(
        &mut self,
        slot: u32,
        start: u64,
        tokens: &[u32],
        draws: &[u64],
        sampling: Option<EngineSampling>,
        out: &mut [u32],
    ) -> Result<(), BranchError> {
        let mut no_rows: [LogprobRow; 0] = [];
        let seg = Segment {
            slot,
            start,
            tokens,
            parents: None,
            draws,
            sampling: to_lanes(sampling),
            masks: &[],
            logprobs: None,
            logrows: &mut no_rows,
        };
        let mut choices = [vec![0u32; tokens.len()]];
        self.t
            .window(&mut [seg], &mut choices)
            .map_err(|_| BranchError::TreeRows)?;
        out.copy_from_slice(&choices[0]);
        Ok(())
    }

    fn drop(&mut self, slot: u32) -> Result<(), BranchError> {
        Twin::drop(self.t, slot);
        Ok(())
    }

    fn scored(&mut self, seg: ScoredSegment<'_>, out: &mut [u32]) -> Result<(), BranchError> {
        let ScoredSegment {
            slot,
            start,
            tokens,
            draws,
            sampling,
            logprobs,
            logrows,
        } = seg;
        let n = tokens.len();
        let mut choices = [vec![0u32; n]];
        let mut one = [Segment {
            slot,
            start,
            tokens,
            parents: None,
            draws,
            sampling: to_lanes(sampling),
            masks: &[],
            logprobs: Some(logprobs),
            logrows,
        }];
        self.t
            .window(&mut one, &mut choices)
            .map_err(|_| BranchError::TreeRows)?;
        out[..n].copy_from_slice(&choices[0]);
        for r in 0..n {
            let row = score_at(self.t, slot, r, tokens[r], out[r], logprobs)
                .map_err(|_| BranchError::LogprobRow)?;
            one[0].logrows[r] = row;
            *self.scored += 1;
        }
        Ok(())
    }
}

impl Target for ScoredTwin {
    fn prefill(
        &mut self,
        slot: u32,
        ids: &[u32],
        sampling: Option<LanesSampling>,
        draw: u64,
    ) -> Result<u32, tensorfold_lanes::Error> {
        Target::prefill(&mut self.t, slot, ids, sampling, draw)
    }

    fn scored_prompt(
        &mut self,
        slot: u32,
        ids: &[u32],
        sampling: Option<LanesSampling>,
        draw: u64,
        k: u8,
        row: &mut LogprobRow,
        finish: bool,
    ) -> Result<u32, tensorfold_lanes::Error> {
        if finish {
            return Err(named_error("NoPieces"));
        }
        let pick = Target::prefill(&mut self.t, slot, ids, sampling, draw)?;
        let last = ids.len() - 1;
        *row = score_at(&self.t, slot, last, ids[last], pick, k)?;
        self.scored += 1;
        Ok(pick)
    }

    fn window(
        &mut self,
        segments: &mut [Segment<'_>],
        choices: &mut [Vec<u32>],
    ) -> Result<(), tensorfold_lanes::Error> {
        let resolve = self.resolve;
        for (g, out) in segments.iter_mut().zip(choices.iter_mut()) {
            let slot = g.slot as usize;
            if resolve && g.parents.is_some() {
                let ScoredTwin {
                    t,
                    resolvers,
                    scored,
                    ..
                } = self;
                let mut bseg = BranchSegment {
                    slot: g.slot,
                    start: g.start,
                    tokens: g.tokens,
                    parents: g.parents,
                    draws: g.draws,
                    sampling: to_engine(g.sampling),
                    logprobs: g.logprobs,
                    logrows: g.logrows,
                };
                let mut ch = ScoredChains { t, scored };
                resolvers[slot]
                    .window(&mut ch, &mut bseg, out)
                    .map_err(branch_err)?;
                continue;
            }
            self.resolvers[slot].clear();
            let mut rows: [LogprobRow; 0] = [];
            let mut one = [Segment {
                slot: g.slot,
                start: g.start,
                tokens: g.tokens,
                parents: None,
                draws: g.draws,
                sampling: g.sampling,
                masks: g.masks,
                logprobs: None,
                logrows: &mut rows,
            }];
            let mut outs = [vec![0u32; g.tokens.len()]];
            self.t.window(&mut one, &mut outs)?;
            out.copy_from_slice(&outs[0]);
            if let Some(k) = g.logprobs {
                for r in 0..g.tokens.len() {
                    let row = score_at(&self.t, g.slot, r, g.tokens[r], out[r], k)?;
                    self.scored += 1;
                    g.logrows[r] = row;
                }
            }
        }
        Ok(())
    }

    fn keep(&mut self, slot: u32, path: &[u32]) -> Result<(), tensorfold_lanes::Error> {
        let idx = slot as usize;
        if !self.resolvers[idx].live {
            return Target::keep(&mut self.t, slot, path);
        }
        let n = self.resolvers[idx].keep(path).map_err(branch_err)?;
        let rows: Vec<u32> = (0..=n).collect();
        Target::keep(&mut self.t, slot, &rows)
    }

    fn taps(&self, slot: u32) -> Taps<'_> {
        let mut out = self.t.run_taps(slot);
        out.map = self.resolvers[slot as usize].map();
        out
    }

    fn release(&mut self, slot: u32) {
        Target::release(&mut self.t, slot);
        self.resolvers[slot as usize].clear();
    }
}

const PROMPT: [u32; 4] = [3, 2, 1, 4];

/// Mirrors `logprob_lanes_test.zig:91  test "DeepSeek logprobs: mixed
/// requested k, first rows and drafted/shared/tree commits match plain
/// float64 rows"`.
#[test]
fn deepseek_logprobs_mixed_k_first_rows_and_drafted_shared_tree_commits_match_plain_float64_rows() {
    for resolve in [false, true] {
        for drafts in [false, true] {
            let t = Twin::new(Dims::default(), 4);
            let mut d = Drafter::new(&t, 4);
            let mut scored = ScoredTwin {
                t,
                resolve,
                resolvers: std::array::from_fn(|_| Resolver::default()),
                scored: 0,
            };
            let _ = d.pass();
            let costs = draft_costs::defaults(64);
            let opts = Options {
                shape: d.shape,
                slots: 4,
                siblings: if resolve { 2 } else { 0 },
                depth: draft_depth::Settings {
                    skip: false,
                    ..draft_depth::Settings::default()
                },
                ..Options::default()
            };
            let counts = [None, Some(0u8), Some(3), Some(20)];
            let (emitted, rows, drafted, scored_count) = {
                let (emitted, rows, drafted) = {
                    let mut lanes = Lanes::init(&mut scored, &mut d, costs, opts).expect("lanes");
                    let facts = lanes.model(64).expect("model");
                    let cfg = Config::new(&facts.as_model(), 16, 15).expect("config");
                    let mut clock = FixedClock::default();
                    let trim = lanes.attach();
                    let (emitted, rows, drafted) = {
                        let mut engine = Engine::init(&cfg, &mut lanes, &mut clock);
                        engine.trim = trim;
                        let mut streams: Vec<Box<Stream<'_>>> = counts
                            .iter()
                            .map(|&k| {
                                let mut spec = Spec::new("logprobs", &PROMPT, 40);
                                spec.drafts = drafts;
                                spec.logprobs = k;
                                Box::new(Stream::init(spec))
                            })
                            .collect();
                        for s in streams.iter_mut() {
                            let ptr = &mut **s as *mut Stream<'_>;
                            // Safety: boxed, unmoved streams live until the engine is
                            // dropped (lanes crate invariants); same call as tests in
                            // `draft_lanes`.
                            unsafe { engine.add_stream(ptr).expect("add stream") };
                        }
                        while engine.active_count() > 0 {
                            engine.step().expect("step");
                        }
                        let drafted = engine.drafted;
                        let emitted: Vec<Vec<u32>> =
                            streams.iter().map(|s| s.emitted().to_vec()).collect();
                        let rows: Vec<Vec<LogprobRow>> =
                            streams.iter().map(|s| s.rows.clone()).collect();
                        (emitted, rows, drafted)
                    };
                    (emitted, rows, drafted)
                };
                (emitted, rows, drafted, scored.scored)
            };
            for i in 0..counts.len() {
                assert_eq!(emitted[0], emitted[i]);
                if counts[i].is_none() {
                    assert_eq!(0, rows[i].len());
                    continue;
                }
                assert_eq!(emitted[i].len(), rows[i].len());
                let mut reference_twin = Twin::new(Dims::default(), 1);
                let mut token =
                    Target::prefill(&mut reference_twin, 0, &PROMPT, None, PROMPT.len() as u64)
                        .expect("reference prefill");
                let dims = reference_twin.dims();
                let mut no_rows: [LogprobRow; 0] = [];
                for (j, (&emitted_token, row)) in emitted[i].iter().zip(rows[i].iter()).enumerate()
                {
                    assert_eq!(token, emitted_token);
                    let taps = reference_twin.run_taps(0);
                    let at = if j == 0 { PROMPT.len() - 1 } else { 0 };
                    let dim = dims.dim as usize;
                    let h = &taps.data[at * dim..][..dim];
                    let mut values = [0f32; 48];
                    reference_twin.logits(
                        h,
                        if j == 0 {
                            PROMPT[PROMPT.len() - 1]
                        } else {
                            emitted[i][j - 1]
                        },
                        &mut values[..dims.vocab as usize],
                    );
                    let expected = reference(
                        &values[..dims.vocab as usize],
                        emitted_token,
                        counts[i].expect("logprobs"),
                    );
                    equal(expected, *row).expect("row parity");
                    let start = PROMPT.len() as u64 + j as u64;
                    let toks = [emitted_token];
                    let draws = [start + 1];
                    let mut picks = [vec![0u32; 1]];
                    let mut one = [Segment {
                        slot: 0,
                        start,
                        tokens: &toks,
                        parents: None,
                        draws: &draws,
                        sampling: None,
                        masks: &[],
                        logprobs: None,
                        logrows: &mut no_rows,
                    }];
                    Target::window(&mut reference_twin, &mut one, &mut picks)
                        .expect("reference window");
                    token = picks[0][0];
                }
            }
            assert!(scored_count > 0);
            if drafts {
                assert!(drafted > 0);
            }
        }
    }
}

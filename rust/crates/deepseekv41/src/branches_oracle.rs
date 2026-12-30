//! Tree gates without a trained drafter: `TreeOracle` drafts the serial decode
//! with a sibling that loses or wins.
//!
//! Port of `zig/src/families/deepseek_v41/draft/branches_oracle.zig` (112
//! lines). `TreeOracle::init` owns its zeroed Markov tables and serial
//! tokens; its `iface::Pass` implementation mirrors the Zig vtable methods.
//! The lanes `Engine::add_stream` raw-pointer admission is exposed only in
//! the test-only `generate` walk so this module adds no production `unsafe`.

use tensorfold_lanes::Error;

use crate::draft_dspark::Markov;
use crate::draft_iface::{Ask, Pass, Proposal, Taps};

/// The host test oracle (`branches_oracle.zig:10  pub const TreeOracle`).
#[derive(Clone, Debug)]
pub struct TreeOracle {
    /// The serial decode the oracle follows (owned copy; upstream borrows).
    pub serial: Vec<u32>,
    pub prompt_len: u64,
    pub vocab: u32,
    /// zero Markov heads: a candidate's draft logit is its base logit
    pub w1: Vec<u16>,
    pub w2: Vec<u16>,
    pub round: u64,
    pub off_anchor: u64,
}

impl TreeOracle {
    /// Upstream `init` (branches_oracle.zig:20).
    #[must_use]
    pub fn init(serial: &[u32], prompt_len: u64, vocab: u32) -> TreeOracle {
        TreeOracle {
            serial: serial.to_vec(),
            prompt_len,
            vocab,
            w1: vec![0u16; vocab as usize],
            w2: vec![0u16; vocab as usize],
            round: 0,
            off_anchor: 0,
        }
    }

    /// Upstream `at` (branches_oracle.zig:50).
    #[must_use]
    pub fn at(&self, pos: u64) -> u32 {
        if pos < self.prompt_len {
            return self.vocab - 1;
        }
        let j = (pos - self.prompt_len) as usize;
        if j < self.serial.len() {
            self.serial[j]
        } else {
            self.vocab - 1
        }
    }
}

impl Pass for TreeOracle {
    fn ingest(
        &mut self,
        _slot: u32,
        _start: u64,
        _taps: Taps<'_>,
        _rows: &[u32],
    ) -> Result<(), Error> {
        Ok(())
    }

    fn reset(&mut self, _slot: u32) {}

    fn markov(&self) -> Option<Markov<'_>> {
        Some(Markov {
            w1: &self.w1,
            w2: &self.w2,
            rank: 1,
            conf: None,
        })
    }

    /// Round r: r % 4 == 3 corrupts draft 0 (sibling wins), r % 4 == 1 draft
    /// (r / 4) % block; candidates [draft, alt] (branches_oracle.zig:57).
    fn propose(&mut self, asks: &[Ask], out: &mut [Proposal<'_>]) -> Result<(), Error> {
        for (a, o) in asks.iter().zip(out.iter_mut()) {
            if a.anchor != self.at(a.start) {
                self.off_anchor += 1;
            }
            let b = o.drafts.len();
            for (i, (d, c)) in o.drafts.iter_mut().zip(o.conf.iter_mut()).enumerate() {
                *d = self.at(a.start + 1 + i as u64);
                *c = 0.9;
            }
            let wrong: Option<usize> = match self.round % 4 {
                1 => {
                    if b == 0 {
                        None
                    } else {
                        Some(((self.round / 4) % b as u64) as usize)
                    }
                }
                3 => Some(0),
                _ => None,
            };
            if let Some(i) = wrong {
                o.drafts[i] = (o.drafts[i] + 1) % self.vocab;
            }
            self.round += 1;
            let Some(cand) = o.cand.as_deref_mut() else {
                continue;
            };
            let Some(base) = o.base.as_deref_mut() else {
                continue;
            };
            if b == 0 {
                continue;
            }
            let c = cand.len() / b;
            cand.fill(-1);
            base.fill(0.0);
            for i in 0..b {
                let truth = self.at(a.start + 1 + i as u64);
                cand[i * c] = o.drafts[i] as i32;
                base[i * c] = 2.0;
                if c < 2 {
                    continue;
                }
                cand[i * c + 1] = if o.drafts[i] != truth {
                    truth
                } else {
                    (truth + 1) % self.vocab
                } as i32;
                base[i * c + 1] = 1.9;
            }
        }
        Ok(())
    }
}

/// A tree gate's result (`branches_oracle.zig:90  pub const Result`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleResult {
    pub tokens: Vec<u32>,
    pub drafted: u64,
    pub accepted: u64,
    pub trees: u64,
    pub sib_wins: u64,
    pub rounds: u64,
}

/// `generate`'s refusals (upstream's inferred `anyerror`).
#[derive(Debug)]
pub enum OracleError {
    Lane(Error),
    Env(crate::draft_tree::Error),
    Spec(crate::draft_spec::Error),
}

impl std::fmt::Display for OracleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OracleError::Lane(e) => e.fmt(f),
            OracleError::Env(e) => e.fmt(f),
            OracleError::Spec(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for OracleError {}

impl From<Error> for OracleError {
    fn from(e: Error) -> Self {
        OracleError::Lane(e)
    }
}

impl From<crate::draft_spec::Error> for OracleError {
    fn from(e: crate::draft_spec::Error) -> Self {
        OracleError::Spec(e)
    }
}

/// `max_new` tokens after `prompt` through lanes (one slot, greedy) with tree
/// knobs `set`, default cost table (`branches_oracle.zig:93`).
///
/// Test-only because safe Rust's lanes `Engine` has no safe stream-admission
/// API; the mirrored tree-gate walk uses the crate's raw-stream invariant
/// inside `#[cfg(test)]` and the public module adds no production `unsafe`.
///
/// # Errors
/// The lanes engine, environment or spec refusal.
#[cfg(test)]
pub fn generate<T: crate::draft_iface::Target>(
    target: &mut T,
    pass: &mut TreeOracle,
    shape: crate::draft_dspark::Shape,
    prompt: &[u32],
    max_new: u32,
    set: crate::draft_tree::Settings,
) -> Result<OracleResult, OracleError> {
    use tensorfold_lanes::{Config, Engine, FixedClock, Spec, Stream};
    let costs = crate::draft_costs::defaults(64);
    let opts = crate::draft_lanes::Options {
        shape,
        slots: 1,
        siblings: set.siblings,
        sib_rows: set.sib_rows,
        dup: set.dup,
        spec: crate::draft_spec::Settings::from_env()?,
        ..crate::draft_lanes::Options::default()
    };
    let mut lanes = crate::draft_lanes::Lanes::init(target, pass, costs, opts)?;
    let facts = lanes.model(64)?;
    let cfg = Config::new(&facts.as_model(), 16, 15)?;
    let mut clock = FixedClock::default();
    let trim = lanes.attach();
    lanes.report_spec();
    let (tokens, drafted, accepted, rounds) = {
        let mut engine = Engine::init(&cfg, &mut lanes, &mut clock);
        engine.trim = trim;
        let mut spec = Spec::new("tree-gate", prompt, max_new);
        spec.drafts = true;
        let mut s = Box::new(Stream::init(spec));
        let ptr = &mut *s as *mut Stream<'_>;
        // SAFETY: boxed, unmoved stream alive until released; the lanes
        // crate's documented invariants (the same call as draft_lanes tests).
        unsafe { engine.add_stream(ptr)? };
        while engine.active_count() > 0 {
            engine.step()?;
        }
        (
            s.emitted().to_vec(),
            engine.drafted,
            engine.accepted,
            s.rounds,
        )
    };
    Ok(OracleResult {
        tokens,
        drafted,
        accepted,
        trees: lanes.trees(),
        sib_wins: lanes.sib_wins(),
        rounds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draft_branches::{BranchError, Chains, Resolver, Segment as BranchSegment};
    use crate::draft_costs;
    use crate::draft_dspark::Shape;
    use crate::draft_iface::{Segment, Taps, Target};
    use crate::draft_lanes::{Lanes, Options};
    use crate::draft_twin::{Dims, Drafter, Twin};
    use crate::draft_tree;
    use tensorfold_core::contract::zig_random::Random;
    use tensorfold_lanes::accept::accept_path;
    use tensorfold_lanes::sampling::Sampling as LanesSampling;
    use tensorfold_lanes::{Config, Engine, FixedClock, LogprobRow, Spec, Stream};

    fn to_engine(s: Option<tensorfold_lanes::sampling::Sampling>) -> Option<tensorfold_lanes::Sampling> {
        s.map(|s| tensorfold_lanes::Sampling {
            seed: s.seed,
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            min_p: s.min_p,
        })
    }

    fn to_lanes(s: Option<tensorfold_lanes::Sampling>) -> Option<tensorfold_lanes::sampling::Sampling> {
        s.map(|s| tensorfold_lanes::sampling::Sampling {
            seed: s.seed,
            temperature: s.temperature,
            top_k: s.top_k,
            top_p: s.top_p,
            min_p: s.min_p,
        })
    }

    /// The twin as a chain-only target, as `branches_test.zig:16 ChainTwin`.
    struct ChainTwin {
        twin: Twin,
        res: [Resolver; 4],
    }

    struct TwinChains<'a> {
        twin: &'a mut Twin,
    }

    impl Chains for TwinChains<'_> {
        fn run(
            &mut self,
            slot: u32,
            start: u64,
            tokens: &[u32],
            draws: &[u64],
            sampling: Option<tensorfold_lanes::Sampling>,
            out: &mut [u32],
        ) -> Result<(), BranchError> {
            let mut rows: [LogprobRow; 0] = [];
            let seg = Segment {
                slot,
                start,
                tokens,
                parents: None,
                draws,
                sampling: to_lanes(sampling),
                masks: &[],
                logprobs: None,
                logrows: &mut rows,
            };
            let mut choices = [vec![0u32; tokens.len()]];
            self.twin
                .window(&mut [seg], &mut choices)
                .map_err(|_| BranchError::TreeRows)?;
            out.copy_from_slice(&choices[0]);
            Ok(())
        }
        fn drop(&mut self, slot: u32) -> Result<(), BranchError> {
            self.twin.drop(slot);
            Ok(())
        }
    }

    fn branch_err(e: BranchError) -> tensorfold_lanes::Error {
        tensorfold_lanes::Error::Backend(e.to_string())
    }

    impl Target for ChainTwin {
        fn prefill(
            &mut self,
            slot: u32,
            ids: &[u32],
            s: Option<tensorfold_lanes::sampling::Sampling>,
            draw: u64,
        ) -> Result<u32, tensorfold_lanes::Error> {
            self.res[slot as usize].clear();
            self.twin.prefill(slot, ids, s, draw)
        }
        fn window(
            &mut self,
            segments: &mut [Segment<'_>],
            choices: &mut [Vec<u32>],
        ) -> Result<(), tensorfold_lanes::Error> {
            let ChainTwin { twin, res } = self;
            for (g, out) in segments.iter_mut().zip(choices.iter_mut()) {
                let slot = g.slot as usize;
                if g.parents.is_some() {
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
                    let mut ch = TwinChains { twin };
                    res[slot]
                        .window(&mut ch, &mut bseg, out)
                        .map_err(branch_err)?;
                    continue;
                }
                res[slot].clear();
                let mut rows: [LogprobRow; 0] = [];
                let mut one = [Segment {
                    slot: g.slot,
                    start: g.start,
                    tokens: g.tokens,
                    parents: None,
                    draws: g.draws,
                    sampling: g.sampling,
                    masks: g.masks,
                    logprobs: g.logprobs,
                    logrows: &mut rows,
                }];
                let mut outs = [vec![0u32; g.tokens.len()]];
                twin.window(&mut one, &mut outs)?;
                out.copy_from_slice(&outs[0]);
            }
            Ok(())
        }
        fn keep(&mut self, slot: u32, path: &[u32]) -> Result<(), tensorfold_lanes::Error> {
            let idx = slot as usize;
            if !self.res[idx].live {
                return self.twin.keep(slot, path);
            }
            let k = self.res[idx].keep(path).map_err(branch_err)?;
            let rows: Vec<u32> = (0..=k).collect();
            self.twin.keep(slot, &rows)
        }
        fn taps(&self, slot: u32) -> Taps<'_> {
            let mut t = self.twin.run_taps(slot);
            t.map = self.res[slot as usize].map();
            t
        }
        fn release(&mut self, slot: u32) {
            self.res[slot as usize].clear();
            self.twin.release(slot);
        }
    }

    /// Mirrors `branches_test.zig:146` test "the tree oracle's siblings lose
    /// and win through a chain-only target, as through tree windows".
    #[test]
    fn the_tree_oracles_siblings_lose_and_win_through_a_chain_only_target_as_through_tree_windows() {
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3];
        let dims = Dims::default();
        let want = Twin::new(dims, 1)
            .serial(0, &prompt, 90, None, None)
            .unwrap();
        let shape = Shape {
            block: dims.block,
            window: dims.window,
            hidden: dims.dim,
            candidates: 8,
            ..Shape::default()
        };
        let mut got: Vec<OracleResult> = Vec::new();
        for chain_only in [false, true] {
            let mut oracle = TreeOracle::init(&want, prompt.len() as u64, dims.vocab);
            let r = if chain_only {
                let mut ct = ChainTwin {
                    twin: Twin::new(dims, 2),
                    res: std::array::from_fn(|_| Resolver::default()),
                };
                generate(
                    &mut ct,
                    &mut oracle,
                    shape,
                    &prompt,
                    90,
                    draft_tree::Settings {
                        siblings: 2,
                        ..draft_tree::Settings::default()
                    },
                )
            } else {
                let mut t = Twin::new(dims, 2);
                generate(
                    &mut t,
                    &mut oracle,
                    shape,
                    &prompt,
                    90,
                    draft_tree::Settings {
                        siblings: 2,
                        ..draft_tree::Settings::default()
                    },
                )
            }
            .unwrap();
            assert_eq!(want, r.tokens);
            assert_eq!(0, oracle.off_anchor);
            assert!(r.trees > 0 && r.sib_wins > 0 && r.sib_wins < r.trees);
            got.push(r);
        }
        assert_eq!(got[0].drafted, got[1].drafted);
        assert_eq!(got[0].accepted, got[1].accepted);
        assert_eq!(got[0].trees, got[1].trees);
        assert_eq!(got[0].sib_wins, got[1].sib_wins);
        assert_eq!(got[0].rounds, got[1].rounds);
    }

    /// Port-added: the oracle's round schedule corrupts draft 0 on round 3
    /// and draft (round/4)%block on round 1, and counts off-anchor asks.
    fn propose_once(
        o: &mut TreeOracle,
        drafts: &mut [u32; 3],
        conf: &mut [f32; 3],
        ask: Ask,
    ) {
        let mut out = [Proposal {
            drafts: drafts.as_mut_slice(),
            conf: conf.as_mut_slice(),
            cand: None,
            base: None,
        }];
        o.propose(&[ask], &mut out).unwrap();
    }

    #[test]
    fn oracle_round_schedule_corrupts_the_expected_drafts_and_counts_off_anchor() {
        let want = [1u32, 2, 3, 4, 5, 6];
        let mut o = TreeOracle::init(&want, 2, 8);
        let mut drafts = [0u32; 3];
        let mut conf = [0f32; 3];
        let ask = Ask {
            slot: 0,
            anchor: o.at(2),
            start: 2,
            params: crate::draft_dspark::Params::default(),
        };
        propose_once(&mut o, &mut drafts, &mut conf, ask);
        assert_eq!([2, 3, 4], drafts);
        assert_eq!(0.9, conf[0]);
        // round 1 corrupts draft (1/4)%3 = 0: 2 -> 3
        propose_once(&mut o, &mut drafts, &mut conf, ask);
        assert_eq!([3, 3, 4], drafts);
        // round 2 is clean
        propose_once(&mut o, &mut drafts, &mut conf, ask);
        assert_eq!([2, 3, 4], drafts);
        // round 3 corrupts draft 0: 2 -> 3
        propose_once(&mut o, &mut drafts, &mut conf, ask);
        assert_eq!([3, 3, 4], drafts);
        // an off-anchor ask counts once and round 4 stays clean
        let off = Ask {
            slot: 0,
            anchor: 0,
            start: 2,
            params: crate::draft_dspark::Params::default(),
        };
        propose_once(&mut o, &mut drafts, &mut conf, off);
        assert_eq!(1, o.off_anchor);
        assert_eq!([2, 3, 4], drafts);
    }

    fn engine_sampling(s: Option<LanesSampling>) -> Option<tensorfold_lanes::Sampling> {
        s.map(|s| tensorfold_lanes::Sampling {
            seed: s.seed,
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            min_p: s.min_p,
        })
    }

    /// One stream through lanes over `target` with the twin's DSpark and the
    /// tree settings (`branches_test.zig:88 runLanes`).
    #[allow(clippy::too_many_arguments)]
    fn run_lanes_target<'a, T: Target>(
        target: &'a mut T,
        drafter: &'a mut Drafter,
        prompt: &[u32],
        max_new: u32,
        smp: Option<LanesSampling>,
        set: draft_tree::Settings,
    ) -> Result<(Vec<u32>, u64, u64, u64, u64), tensorfold_lanes::Error> {
        let costs = draft_costs::defaults(64);
        let opts = Options {
            shape: drafter.shape,
            siblings: set.siblings,
            sib_rows: set.sib_rows,
            dup: set.dup,
            slots: 1,
            ..Options::default()
        };
        let mut lanes = Lanes::init(target, drafter.pass(), costs, opts)?;
        let facts = lanes.model(64)?;
        let cfg = Config::new(&facts.as_model(), 16, 15)?;
        let mut clock = FixedClock::default();
        let trim = lanes.attach();
        let (out, drafted, accepted) = {
            let mut engine = Engine::init(&cfg, &mut lanes, &mut clock);
            engine.trim = trim;
            let mut spec = Spec::new("s", prompt, max_new);
            spec.sampling = engine_sampling(smp);
            let mut s = Box::new(Stream::init(spec));
            let ptr = &mut *s as *mut Stream<'_>;
            // SAFETY: boxed, unmoved stream alive until the engine drops.
            unsafe { engine.add_stream(ptr) }?;
            while engine.active_count() > 0 {
                engine.step()?;
            }
            (s.emitted().to_vec(), engine.drafted, engine.accepted)
        };
        let trees = lanes.trees();
        let sib_wins = lanes.sib_wins();
        Ok((out, drafted, accepted, trees, sib_wins))
    }

    struct LanesStats {
        out: Vec<u32>,
        drafted: u64,
        accepted: u64,
        trees: u64,
        sib_wins: u64,
        chains: u64,
    }

    /// One stream through lanes with the twin's DSpark and first-position
    /// siblings, over the native or chain-only target
    /// (`branches_test.zig:88 runLanes`).
    fn run_lanes(
        prompt: &[u32],
        max_new: u32,
        smp: Option<LanesSampling>,
        set: draft_tree::Settings,
        chain_only: bool,
    ) -> Result<LanesStats, tensorfold_lanes::Error> {
        let dims = Dims::default();
        if chain_only {
            let twin = Twin::new(dims, 2);
            let mut drafter = Drafter::new(&twin, 2);
            let mut ct = ChainTwin {
                twin,
                res: std::array::from_fn(|_| Resolver::default()),
            };
            let (out, drafted, accepted, trees, sib_wins) =
                run_lanes_target(&mut ct, &mut drafter, prompt, max_new, smp, set)?;
            let chains = ct.res[0].stats.chains;
            Ok(LanesStats {
                out,
                drafted,
                accepted,
                trees,
                sib_wins,
                chains,
            })
        } else {
            let mut twin = Twin::new(dims, 2);
            let mut drafter = Drafter::new(&twin, 2);
            let (out, drafted, accepted, trees, sib_wins) =
                run_lanes_target(&mut twin, &mut drafter, prompt, max_new, smp, set)?;
            Ok(LanesStats {
                out,
                drafted,
                accepted,
                trees,
                sib_wins,
                chains: 0,
            })
        }
    }

    /// Mirrors `branches_test.zig:119` test "trees resolved as chains: the
    /// native tree window's rounds, the serial decode".
    #[test]
    fn trees_resolved_as_chains_the_native_tree_windows_rounds_the_serial_decode() {
        let p1 = [3u32, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4];
        let p2 = [2u32, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5];
        let p3 = [10u32, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30];
        let hot = LanesSampling {
            seed: 11,
            temperature: 0.8,
            top_k: 0,
            top_p: 0.9,
            ..LanesSampling::default()
        };
        let sets = [
            draft_tree::Settings {
                siblings: 2,
                sib_rows: 4,
                dup: draft_tree::Dup::default(),
            },
            draft_tree::Settings {
                siblings: 2,
                ..draft_tree::Settings::default()
            },
            draft_tree::Settings {
                siblings: 3,
                sib_rows: 6,
                ..draft_tree::Settings::default()
            },
        ];
        let mut trees = 0u64;
        let mut wins = 0u64;
        for prompt in [&p1[..], &p2[..], &p3[..]] {
            for set in sets {
                for smp in [None, Some(hot)] {
                    let native = run_lanes(prompt, 70, smp, set, false).unwrap();
                    let mine = run_lanes(prompt, 70, smp, set, true).unwrap();
                    let serial = Twin::new(Dims::default(), 1)
                        .serial(0, prompt, 70, smp, None)
                        .unwrap();
                    assert_eq!(serial, mine.out);
                    assert_eq!(native.out, mine.out);
                    assert_eq!(native.drafted, mine.drafted);
                    assert_eq!(native.accepted, mine.accepted);
                    assert_eq!(native.trees, mine.trees);
                    assert_eq!(native.sib_wins, mine.sib_wins);
                    assert_eq!(0, native.chains);
                    trees += mine.trees;
                    wins += mine.sib_wins;
                }
            }
        }
        assert!(trees > 0 && wins > 0);
    }

    /// The twin's own tree window over the rows, dropped after (the slot
    /// unchanged; `branches_test.zig:227 nativeWindow`).
    fn native_window(
        t: &mut Twin,
        start: u64,
        tokens: &[u32],
        parents: &[i32],
        draws: &[u64],
        out: &mut [u32],
    ) -> Result<(), tensorfold_lanes::Error> {
        let mut rows: [LogprobRow; 0] = [];
        let mut segs = [Segment {
            slot: 0,
            start,
            tokens,
            parents: Some(parents),
            draws,
            sampling: None,
            masks: &[],
            logprobs: None,
            logrows: &mut rows,
        }];
        let mut outs = [vec![0u32; tokens.len()]];
        t.window(&mut segs, &mut outs)?;
        out.copy_from_slice(&outs[0]);
        t.drop(0);
        Ok(())
    }

    /// The resolver's tree window over the chain-only target.
    #[allow(clippy::too_many_arguments)]
    fn chain_window(
        t: &mut Twin,
        res: &mut Resolver,
        start: u64,
        tokens: &[u32],
        parents: &[i32],
        draws: &[u64],
        out: &mut [u32],
    ) -> Result<(), BranchError> {
        let mut logrows: [LogprobRow; 0] = [];
        let mut seg = BranchSegment {
            slot: 0,
            start,
            tokens,
            parents: Some(parents),
            draws,
            sampling: None,
            logprobs: None,
            logrows: &mut logrows,
        };
        let mut ch = TwinChains { twin: t };
        res.window(&mut ch, &mut seg, out)
    }

    /// Zig's `r.float(f32)` threshold draw: a uniform `[0, 1)` f32 from one
    /// 32-bit xoshiro draw (the port's `zig_random::Random` has `float` f64,
    /// `u32`, and the bounded integer methods).
    fn float32(r: &mut Random) -> f32 {
        (f64::from(r.u32()) / 4_294_967_296.0) as f32
    }

    /// Mirrors `branches_test.zig:176` test "any tree shape: the resolver's
    /// accepted path and its choices equal the tree window's".
    #[test]
    fn any_tree_shape_the_resolvers_accepted_path_and_its_choices_equal_the_tree_windows() {
        let mut rng = Random::new(42);
        let dims = Dims::default();
        let mut t = Twin::new(dims, 2);
        let prompt = [5u32, 9, 2, 6, 5, 3, 5, 8];
        t.run_prefill(0, &prompt, None, prompt.len() as u64).unwrap();
        let mut start: u64 = prompt.len() as u64;
        let mut res = Resolver::default();
        for _ in 0..200 {
            let n = 2 + rng.uint_less_than_usize(13); // intRangeAtMost(usize, 2, 14)
            let mut parents = [-1i32; 16];
            let mut depth = [0u64; 16];
            let mut tokens = [0u32; 16];
            let mut draws = [0u64; 16];
            let mut native = [0u32; 16];
            parents[0] = -1;
            depth[0] = 0;
            tokens[0] = rng.uint_less_than_u32(dims.vocab);
            for row in 1..n {
                parents[row] = rng.uint_less_than_usize(row) as i32;
                depth[row] = depth[parents[row] as usize] + 1;
            }
            for row in 0..n {
                draws[row] = start + depth[row] + 1;
            }
            // tokens row by row: often the parent's choice (from the tree
            // window over the rows so far), so paths branch
            for row in 1..n {
                if float32(&mut rng) < 0.65 {
                    native_window(
                        &mut t,
                        start,
                        &tokens[..row],
                        &parents[..row],
                        &draws[..row],
                        &mut native[..row],
                    )
                    .unwrap();
                    tokens[row] = native[parents[row] as usize];
                } else {
                    tokens[row] = rng.uint_less_than_u32(dims.vocab);
                }
            }
            native_window(
                &mut t,
                start,
                &tokens[..n],
                &parents[..n],
                &draws[..n],
                &mut native[..n],
            )
            .unwrap();
            let want = accept_path(&tokens[..n], &parents[..n], &native[..n]);
            let mut mine = [0u32; 16];
            chain_window(
                &mut t,
                &mut res,
                start,
                &tokens[..n],
                &parents[..n],
                &draws[..n],
                &mut mine[..n],
            )
            .unwrap();
            let path = accept_path(&tokens[..n], &parents[..n], &mine[..n]);
            assert_eq!(want, path);
            for &row in &path {
                assert_eq!(native[row as usize], mine[row as usize]);
            }
            // the path kept: the slot moves on by its rows, the taps map them
            // to the chain's first rows
            let k = res.keep(&path).unwrap();
            let rows: Vec<u32> = (0..=k).collect();
            t.keep(0, &rows).unwrap();
            let map = res.map().unwrap();
            for (i, &row) in path.iter().enumerate() {
                assert_eq!(i as u32, map[row as usize]);
            }
            start += path.len() as u64;
        }
        assert!(res.stats.deep > 0); // branches below row 0 re-ran their path's rows
    }
}

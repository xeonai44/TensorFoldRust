//! Exhaustive interior draft-block stop-boundary sweep and planted-fault
//! self-checks.
//!
//! Port of `zig/src/core/lanes/stop_boundary_test.zig` (323 lines, tests at
//! `:248` and `:297`). The gate and drafter live in `Rc<RefCell<_>>` wrappers so
//! their release-time `last_snapshot`, `last_pos`, and `last_hash` stay
//! observable after the run; `CancelCtx`'s self-reference uses a shared
//! `Rc<Cell<*const Stream>>` (set once the boxed stream exists). Both are
//! labelled port adaptations of upstream's raw context pointers.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::drafter::Facts;
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::grammar::{Constraint, Error as GrammarError, Rules};
use tensorfold_lanes::proposer::Proposer;
use tensorfold_lanes::stop_boundary_gate as gate;
use tensorfold_lanes::stream::{CancelCheck, Reason, Reuse, Spec, StopCheck, Stream};
use tensorfold_lanes::Error;
use tensorfold_lanes::Sampling;

const PROMPT: [u32; 8] = [5, 11, 17, 23, 29, 31, 37, 41];
const TURN2_SUFFIX: [u32; 4] = [43, 47, 53, 59];
const KEYED: Sampling = Sampling {
    seed: 77,
    temperature: 1.0,
    top_k: 0,
    top_p: 0.9,
    min_p: 0.0,
};
const HIGH_PRIOR: [f64; 15] = [0.99; 15];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Plain,
    InlineChain,
    ExternalDrafted,
    CopyDraft,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cause {
    Eos,
    StopSingle,
    StopMulti,
    MaxNew,
    AnswerBudget,
    GrammarTool,
    CancelCheck,
}

/// Tool-call grammar allowing parity-filtered normal tokens and terminating
/// cleanly on `TOOL_CLOSE_TOKEN`.
#[derive(Default)]
struct ToolCallGrammar {
    step: usize,
    done: bool,
}

impl Rules for ToolCallGrammar {
    fn accept(&mut self, tok: u32) -> Result<bool, GrammarError> {
        if self.done || !gate::grammar_allows(self.step, tok) {
            return Ok(false);
        }
        if tok == gate::TOOL_CLOSE_TOKEN {
            self.done = true;
        } else {
            self.step += 1;
        }
        Ok(true)
    }

    fn rollback(&mut self, n: usize) -> Result<(), GrammarError> {
        for _ in 0..n {
            if self.done {
                self.done = false;
            } else {
                self.step -= 1;
            }
        }
        Ok(())
    }

    fn terminated(&self) -> bool {
        self.done
    }

    fn fill(&mut self, words: &mut [u32]) -> Result<(), GrammarError> {
        for (wi, w) in words.iter_mut().enumerate() {
            let mut bits: u32 = 0;
            for b in 0..32 {
                let tok = (wi * 32 + b) as u32;
                if !self.done && tok < gate::VOCAB && gate::grammar_allows(self.step, tok) {
                    bits |= 1u32 << b;
                }
            }
            *w = bits;
        }
        Ok(())
    }

    fn drafts(&mut self, _out: &mut [u32]) -> Result<usize, GrammarError> {
        Ok(0)
    }
}

/// Priced copy proposer exercising `plan.kind == .copy` across exact widths W
/// in greedy and sampled runs.
struct CopyProposer<'a> {
    width: usize,
    smp: Option<Sampling>,
    overrides: &'a [gate::Override],
    miss_at: Option<usize>,
    prompt_len: usize,
    has_grammar: bool,
    buf: [u32; 16],
}

impl Proposer for CopyProposer<'_> {
    fn propose(&mut self, context: &[u32], max_tokens: i64) -> Result<&[u32], Error> {
        let n = self.width.min(max_tokens.max(0) as usize);
        let mut cur = gate::recurrent_hash(context);
        for (j, len) in (0..n).zip(context.len()..) {
            let g_step = if self.has_grammar {
                Some(len - self.prompt_len)
            } else {
                None
            };
            let tok = gate::draft_token(
                cur,
                len,
                self.smp,
                len as u64,
                self.overrides,
                g_step,
                self.miss_at,
            )?;
            self.buf[j] = tok;
            cur = gate::step_recurrent(cur, len, tok);
        }
        Ok(&self.buf[..n])
    }

    fn last_match(&self) -> i64 {
        4
    }

    fn priced(&self) -> bool {
        true
    }

    fn observe(&mut self, _proposed: i64, _accepted: i64) {}
}

struct StopCtx<'a> {
    needle: &'a [u32],
}

impl StopCheck for StopCtx<'_> {
    fn should_stop(&mut self, emitted: &[u32]) -> bool {
        emitted.ends_with(self.needle)
    }
}

struct CancelCtx {
    // Safety contract: set after the boxed stream exists and only read while the
    // stream lives in `run_turn` (the port of upstream's `&s` context pointer).
    stream: Rc<Cell<*const Stream<'static>>>,
    at: usize,
}

impl CancelCheck for CancelCtx {
    fn is_cancelled(&mut self) -> bool {
        let p = self.stream.get();
        if p.is_null() {
            return false;
        }
        // SAFETY: `run_turn` sets this to its live boxed stream before any
        // engine step and clears nothing until the stream is dropped.
        let s = unsafe { &*p };
        s.emitted().len() >= self.at
    }
}

struct RunResult {
    emitted: Vec<u32>,
    context: Vec<u32>,
    reason: Reason,
    cache_len: usize,
    snap: gate::Snapshot,
}

fn build_cfg(mode: Mode, width: u32, drafted_ptr: Option<&Drafted<'_>>) -> Result<Config, Error> {
    let costs: [Cost; 16] = std::array::from_fn(|i| {
        let w = (i + 1) as u32;
        Cost {
            width: w,
            ms: 5.0 + 0.05 * f64::from(w),
        }
    });
    let d: u32 = if mode == Mode::Plain { 0 } else { width - 1 };
    let base = Model {
        exact_width: 16,
        gpu_tokens: true,
        mtp: mode == Mode::InlineChain,
        speculate: mode == Mode::InlineChain,
        speculate_early: false,
        drafts: d,
        draft_prior: &HIGH_PRIOR,
        window_costs: &costs,
        mtp_step_ms: 0.01,
        plain_guard: false,
        batch_rows: 32,
        max_streams: 4,
        draft_streams: true,
        timed: false,
        ..Model::default()
    };
    let base = if let Some(drf) = drafted_ptr {
        drf.facts(base)
    } else {
        base
    };
    let mut cfg = Config::new(&base, 16, d)?;
    cfg.timed = false;
    cfg.pipelined = false;
    cfg.first_copy = d;
    cfg.max_copy = if mode == Mode::CopyDraft { d } else { 0 };
    cfg.lone_copies = mode == Mode::CopyDraft;
    cfg.context_copies = mode == Mode::CopyDraft;
    Ok(cfg)
}

/// Run one turn under `mode`, stopping at `target_emitted` tokens via `cause`,
/// capturing post-stop state.
#[allow(clippy::too_many_arguments)]
fn run_turn(
    mode: Mode,
    width: u32,
    cause: Cause,
    target_emitted: usize,
    smp: Option<Sampling>,
    faults: gate::Faults,
    reuse: Option<&gate::Snapshot>,
    prompt_ids: &[u32],
    base_offset: usize,
) -> Result<RunResult, Error> {
    let mut ov_buf: [gate::Override; 4] = [gate::Override { pos: 0, token: 0 }; 4];
    let mut ov_len: usize = 0;
    let stop_pos = prompt_ids.len() + target_emitted - 1;
    match cause {
        Cause::Eos => {
            ov_buf[0] = gate::Override {
                pos: stop_pos,
                token: gate::EOS_TOKEN,
            };
            ov_len = 1;
        }
        Cause::StopSingle => {
            ov_buf[0] = gate::Override {
                pos: stop_pos,
                token: gate::STOP_SINGLE_TOKEN,
            };
            ov_len = 1;
        }
        Cause::StopMulti => {
            for (i, &tok) in gate::STOP_MULTI.iter().enumerate() {
                ov_buf[i] = gate::Override {
                    pos: stop_pos - 2 + i,
                    token: tok,
                };
            }
            ov_len = 3;
        }
        Cause::AnswerBudget => {
            ov_buf[0] = gate::Override {
                pos: prompt_ids.len() + base_offset,
                token: gate::THINK_END_TOKEN,
            };
            ov_len = 1;
        }
        Cause::GrammarTool => {
            ov_buf[0] = gate::Override {
                pos: stop_pos,
                token: gate::TOOL_CLOSE_TOKEN,
            };
            ov_len = 1;
        }
        Cause::MaxNew | Cause::CancelCheck => {}
    }
    let ovs = &ov_buf[..ov_len];
    let miss_at = if cause == Cause::CancelCheck {
        Some(stop_pos)
    } else {
        None
    };

    let link = gate::FeatureLink::new();
    let target = Rc::new(RefCell::new(
        gate::StopGateBackend::new(faults, ovs.to_vec(), miss_at).with_features(link.clone()),
    ));
    let facts = Facts {
        depth: width.saturating_sub(1),
        step_ms: 0.01,
        plain_guard: false,
        prior: &HIGH_PRIOR,
        ..Facts::default()
    };
    let drf = Rc::new(RefCell::new(
        gate::GateDrafter::new(facts, ovs.to_vec(), miss_at, faults).with_features(link),
    ));
    let mut wrapped = if mode == Mode::ExternalDrafted {
        Some(Drafted::init(
            Box::new(target.clone()),
            Box::new(drf.clone()),
        )?)
    } else {
        None
    };
    let cfg = build_cfg(mode, width, wrapped.as_ref())?;
    let mut clock = FixedClock::default();
    let mut plain_gate = target.clone();
    let backend: &mut dyn tensorfold_lanes::Backend = match wrapped.as_mut() {
        Some(w) => w,
        None => &mut plain_gate,
    };

    let eos_buf = [gate::EOS_TOKEN];
    let eos: &[u32] = if cause == Cause::Eos { &eos_buf } else { &[] };
    let single_needle = [gate::STOP_SINGLE_TOKEN];
    let stop_needle: &[u32] = if cause == Cause::StopMulti {
        &gate::STOP_MULTI
    } else {
        &single_needle
    };
    let cancel_cell: Rc<Cell<*const Stream<'static>>> =
        Rc::new(Cell::new(std::ptr::null::<Stream<'static>>()));
    let max_new = if cause == Cause::MaxNew {
        target_emitted as u32
    } else {
        48
    };
    let mut spec = Spec::new("sb", prompt_ids, max_new);
    spec.eos = eos;
    spec.sampling = smp;
    spec.drafts = mode != Mode::Plain;
    spec.proposer = if mode == Mode::CopyDraft {
        Some(Box::new(CopyProposer {
            width: if width > 1 { (width - 1) as usize } else { 0 },
            smp,
            overrides: ovs,
            miss_at,
            prompt_len: prompt_ids.len(),
            has_grammar: cause == Cause::GrammarTool,
            buf: [0; 16],
        }))
    } else {
        None
    };
    spec.stop_check = if cause == Cause::StopSingle || cause == Cause::StopMulti {
        Some(Box::new(StopCtx {
            needle: stop_needle,
        }))
    } else {
        None
    };
    spec.cancel_check = if cause == Cause::CancelCheck {
        Some(Box::new(CancelCtx {
            stream: cancel_cell.clone(),
            at: target_emitted,
        }))
    } else {
        None
    };
    spec.think_end = if cause == Cause::AnswerBudget {
        i64::from(gate::THINK_END_TOKEN)
    } else {
        -1
    };
    spec.answer_max = if cause == Cause::AnswerBudget {
        (target_emitted - base_offset - 1) as u32
    } else {
        0
    };
    spec.grammar_owned = if cause == Cause::GrammarTool {
        Some(Box::new(Constraint::init(
            Box::new(ToolCallGrammar::default()),
            4,
            None,
        )))
    } else {
        None
    };
    spec.reuse = match reuse {
        Some(snap) => Reuse {
            saved: snap as *const gate::Snapshot as *mut core::ffi::c_void,
            at: snap.kv_len as u32,
            ..Reuse::default()
        },
        None => Reuse::default(),
    };

    let mut stream = Box::new(Stream::init(spec));
    let s_ptr: *mut Stream<'_> = &mut *stream;
    if cause == Cause::CancelCheck {
        cancel_cell.set(s_ptr as *const Stream<'static>);
    }

    {
        let mut engine = Engine::init(&cfg, backend, &mut clock);
        // SAFETY: the boxed stream is live for the engine's whole run.
        unsafe { engine.add_stream(s_ptr) }?;
        while engine.active_count() > 0 {
            engine.step()?;
            // SAFETY: the stream is live until the engine discards/releases it.
            let finished = unsafe { (*s_ptr).finished };
            if !finished {
                // SAFETY: as above; `is_cancelled` asks the stream's hook only.
                let cancelled = unsafe { (*s_ptr).is_cancelled() };
                if cancelled {
                    // SAFETY: the engine adopted this stream.
                    unsafe { engine.discard(s_ptr) };
                }
            }
        }
    }

    let mut snap = target.borrow_mut().take_snapshot();
    if mode == Mode::ExternalDrafted {
        let d = drf.borrow();
        snap.drafter_pos = d.last_pos;
        snap.drafter_hash = d.last_hash;
    }
    Ok(RunResult {
        emitted: stream.emitted().to_vec(),
        context: stream.context.clone(),
        reason: stream.reason,
        cache_len: stream.cache_len as usize,
        snap,
    })
}

fn check_continuation(turn1: &RunResult, smp: Option<Sampling>) -> Result<(), Error> {
    let mut p2 = turn1.context.clone();
    p2.extend_from_slice(&TURN2_SUFFIX);
    let fresh = run_turn(
        Mode::Plain,
        1,
        Cause::MaxNew,
        6,
        smp,
        gate::Faults::default(),
        None,
        &p2,
        0,
    )?;
    let resumed = run_turn(
        Mode::Plain,
        1,
        Cause::MaxNew,
        6,
        smp,
        gate::Faults::default(),
        Some(&turn1.snap),
        &p2,
        0,
    )?;
    assert_eq!(fresh.reason, resumed.reason);
    assert_eq!(fresh.emitted, resumed.emitted);
    assert_eq!(fresh.snap.kv_page_hash, resumed.snap.kv_page_hash);
    assert_eq!(fresh.snap.recurrent_hash, resumed.snap.recurrent_hash);
    assert_eq!(fresh.snap.imprint_key, resumed.snap.imprint_key);
    Ok(())
}

/// Upstream: `stop_boundary_test.zig:248` "stop boundary: sweep k = 0..W-1
/// across W in {2,4,8,15}, stop causes, draft modes, greedy and sampled".
#[test]
fn stop_boundary_sweep_k_0_to_w_minus_1_across_widths_causes_modes_greedy_and_sampled() {
    let widths = [2u32, 4, 8, 15];
    let modes = [Mode::InlineChain, Mode::ExternalDrafted, Mode::CopyDraft];
    let causes = [
        Cause::Eos,
        Cause::StopSingle,
        Cause::StopMulti,
        Cause::MaxNew,
        Cause::GrammarTool,
        Cause::CancelCheck,
    ];
    let samplings = [None, Some(KEYED)];
    for &w in &widths {
        let base = 1 + w as usize;
        for k in 0..w as usize {
            let target_len = base + k + 1;
            for &cause in &causes {
                for &smp in &samplings {
                    let plain = run_turn(
                        Mode::Plain,
                        1,
                        cause,
                        target_len,
                        smp,
                        gate::Faults::default(),
                        None,
                        &PROMPT,
                        base,
                    )
                    .unwrap();
                    assert_eq!(plain.emitted.len(), target_len);
                    for &mode in &modes {
                        let got = run_turn(
                            mode,
                            w,
                            cause,
                            target_len,
                            smp,
                            gate::Faults::default(),
                            None,
                            &PROMPT,
                            base,
                        )
                        .unwrap();
                        assert_eq!(plain.reason, got.reason);
                        assert_eq!(plain.emitted, got.emitted);
                        let has_next_accepted = got.snap.stop_round_width > k + 1
                            && cause != Cause::GrammarTool
                            && cause != Cause::CancelCheck;
                        let want_kv = if has_next_accepted {
                            PROMPT.len() + target_len
                        } else {
                            PROMPT.len() + target_len - 1
                        };
                        assert_eq!(want_kv, got.cache_len);
                        if cause != Cause::MaxNew {
                            assert_eq!(got.snap.stop_round_width, w as usize);
                        }
                        gate::expect_exact(
                            &got.snap,
                            &got.context,
                            got.cache_len,
                            mode == Mode::ExternalDrafted,
                        )
                        .unwrap();
                        if k == 0 || k + 1 == w as usize || k == w as usize / 2 {
                            check_continuation(&got, smp).unwrap();
                        }
                    }
                }
            }
            if k >= 1 && k + 1 < w as usize {
                for &smp in &samplings {
                    let plain = run_turn(
                        Mode::Plain,
                        1,
                        Cause::AnswerBudget,
                        target_len,
                        smp,
                        gate::Faults::default(),
                        None,
                        &PROMPT,
                        base,
                    )
                    .unwrap();
                    assert_eq!(plain.reason, Reason::Length);
                    for &mode in &modes {
                        let got = run_turn(
                            mode,
                            w,
                            Cause::AnswerBudget,
                            target_len,
                            smp,
                            gate::Faults::default(),
                            None,
                            &PROMPT,
                            base,
                        )
                        .unwrap();
                        assert_eq!(got.reason, Reason::Length);
                        assert_eq!(plain.emitted, got.emitted);
                        assert_eq!(got.snap.stop_round_width, w as usize);
                        assert_eq!(got.cache_len, PROMPT.len() + target_len);
                        gate::expect_exact(
                            &got.snap,
                            &got.context,
                            got.cache_len,
                            mode == Mode::ExternalDrafted,
                        )
                        .unwrap();
                        check_continuation(&got, smp).unwrap();
                    }
                }
            }
        }
    }
}

/// Upstream: `stop_boundary_test.zig:297` "stop boundary: planted faults
/// (off-by-1 KV, stale recurrent, unrolled drafter) are reliably caught".
#[test]
fn stop_boundary_planted_faults_are_reliably_caught() {
    let w: u32 = 8;
    let base = 1 + w as usize;
    let target_len = base + 3;
    {
        let bad = run_turn(
            Mode::InlineChain,
            w,
            Cause::Eos,
            target_len,
            Some(KEYED),
            gate::Faults {
                off_by_one_kv: true,
                ..gate::Faults::default()
            },
            None,
            &PROMPT,
            base,
        )
        .unwrap();
        assert_eq!(
            gate::expect_exact(&bad.snap, &bad.context, bad.cache_len, false),
            Err(gate::GateError::KvLenMismatch)
        );
    }
    {
        let bad = run_turn(
            Mode::InlineChain,
            w,
            Cause::StopMulti,
            target_len,
            None,
            gate::Faults {
                stale_recurrent: true,
                ..gate::Faults::default()
            },
            None,
            &PROMPT,
            base,
        )
        .unwrap();
        assert_eq!(
            gate::expect_exact(&bad.snap, &bad.context, bad.cache_len, false),
            Err(gate::GateError::RecurrentHashMismatch)
        );
        let mut p2 = bad.context.clone();
        p2.extend_from_slice(&TURN2_SUFFIX);
        let fresh = run_turn(
            Mode::Plain,
            1,
            Cause::MaxNew,
            6,
            None,
            gate::Faults::default(),
            None,
            &p2,
            0,
        )
        .unwrap();
        let resumed = run_turn(
            Mode::Plain,
            1,
            Cause::MaxNew,
            6,
            None,
            gate::Faults::default(),
            Some(&bad.snap),
            &p2,
            0,
        )
        .unwrap();
        assert_ne!(fresh.emitted, resumed.emitted);
    }
    {
        let bad = run_turn(
            Mode::ExternalDrafted,
            w,
            Cause::CancelCheck,
            target_len,
            Some(KEYED),
            gate::Faults {
                unrolled_drafter: true,
                ..gate::Faults::default()
            },
            None,
            &PROMPT,
            base,
        )
        .unwrap();
        assert_eq!(
            gate::expect_exact(&bad.snap, &bad.context, bad.cache_len, true),
            Err(gate::GateError::DrafterPosMismatch)
        );
    }
}

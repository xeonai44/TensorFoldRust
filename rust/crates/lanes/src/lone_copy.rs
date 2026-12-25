//! A lone stream prices copy prefixes against its own timed rounds, with a model
//! drafter or without.
//!
//! Port of `zig/src/core/lanes/lone_copy.zig` (74 lines). The copy-price state
//! (`copy_price.rs`), `copy_rule.rs`, `windows::copied_rate` and
//! `lone_costs::seed_copies/keep_copies` already exist, so the host logic here
//! mirrors upstream exactly.

use crate::copy_price;
use crate::depth::Who;
use crate::engine::Engine;
use crate::events::{bits, f, Value};
use crate::lone_costs;
use crate::stream::Stream;
use crate::windows::{self, Kind, Plan};
use crate::Error;

/// Only opted-in lone streams with copies enabled; shared rounds keep their
/// existing path. Upstream: `lone_copy.zig:12  pub fn enabled`.
pub fn enabled(e: &Engine<'_>, s: &Stream<'_>) -> bool {
    let c = e.cfg;
    e.alone
        && s.drafts
        && c.timed
        && c.copy_guard
        && c.max_copy > 0
        && e.trim.is_none()
        && !c.root_copies
        && !c.context_copies
        && !c.node_probabilities
        && c.lone_cost_tile == 0
        && !c.family_costs.is_empty()
        && (c.family_mtp || !c.pipelined || s.logprobs.is_some() || s.grammar.is_some())
}

/// The copy's rows to verify, a prefix (none: plain or the head's drafts take
/// the round); `take`: the round's plan. Upstream: `lone_copy.zig:18  pub fn rows`.
pub fn rows(
    e: &mut Engine<'_>,
    s: *mut Stream<'_>,
    copy: windows::Copy,
    take: bool,
) -> Result<usize, Error> {
    let n = copy.tokens.len();
    let live = {
        // Safety: the stream pointer, live under the crate invariants.
        enabled(e, unsafe { &*s })
    };
    if n == 0 || !live {
        return Ok(n);
    }
    seed(e, s)?;
    // Safety: the stream pointer.
    let rate = windows::copied_rate(e, unsafe { &mut *s }, copy.recalled);
    // Safety: the stream pointer.
    let who = unsafe { windows::who(s) };
    let kept: usize = e.rule.copy_rows(who, &[rate], n as i64, take)? as usize;
    if take {
        // Safety: the stream pointer.
        let id = unsafe { (*s).id };
        crate::trail::event(
            e,
            &[
                f("ev", Value::Str("copy-price")),
                f("stream", Value::Str(id)),
                f("rows", Value::Int(n as i64)),
                f("keep", Value::Int(kept as i64)),
                f("rate", bits(rate)),
            ],
        )?;
    }
    Ok(kept)
}

/// Whether `time` records this round: its copy rounds, and the plain and head
/// rounds the head's timing keeps out. Upstream: `lone_copy.zig:31  pub fn records`.
pub fn records(e: &Engine<'_>, s: &Stream<'_>, kind: Kind) -> bool {
    if !enabled(e, s) {
        return false;
    }
    // engine.zig's familyRound times a head's and plain rounds into the stream's
    // own times only under plain_guard
    kind == Kind::Copy
        || ((kind == Kind::None || kind == Kind::Head)
            && !(e.cfg.family_mtp && e.cfg.plain_guard))
}

/// A priced stream's round by its rows (`records`); `verified`: its time before
/// the head drafted (a copy's verify). Upstream: `lone_copy.zig:38  pub fn time`.
pub fn time(
    e: &mut Engine<'_>,
    s: *mut Stream<'_>,
    kind: Kind,
    window_rows: usize,
    verified: Option<f64>,
) -> Result<(), Error> {
    let rec = {
        // Safety: the stream pointer.
        records(e, unsafe { &*s }, kind)
    };
    if !rec {
        return Ok(());
    }
    let own = kind != Kind::Copy;
    seed(e, s)?;
    let ms = match verified {
        Some(v) => v,
        None => e.clock.elapsed_ms(crate::backend::Mark::Cost),
    };
    // Safety: the stream pointer.
    let (first, id) = unsafe {
        let x = &*s;
        (x.rounds == 1, x.id)
    };
    crate::trail::event(
        e,
        &[
            f("ev", Value::Str(if own { "plain-cost" } else { "copy-cost" })),
            f("stream", Value::Str(id)),
            f("drafts", Value::Int(window_rows as i64 - 1)),
            f("init", Value::Bool(first)),
            f("ms", bits(ms)),
        ],
    )?;
    let drafts = window_rows as i64 - 1;
    // Safety: the stream pointer.
    let who = unsafe { windows::who(s) };
    if own {
        copy_price::observe_own(&mut e.rule, drafts, ms, first, who)
    } else {
        copy_price::observe_copy(&mut e.rule, drafts, ms, first, who)
    }
}

/// Copy rounds a stream times before its prices replace the kept ones: a reply
/// of a few tokens times one at most.
const KEPT_ROUNDS: u64 = 2;

/// A stream's first priced round starts from the copy prices kept for its
/// sampling mode and its context's band. Upstream: `lone_copy.zig:52  fn seed`.
fn seed(e: &mut Engine<'_>, s: *mut Stream<'_>) -> Result<(), Error> {
    // Safety: the stream pointer.
    if unsafe { (*s).prices_seeded } {
        return Ok(());
    }
    // Safety: the stream pointer.
    unsafe {
        (*s).prices_seeded = true;
    }
    // Safety: the stream pointer.
    let who = unsafe { windows::who(s) };
    let _ = e.rule.rates(who)?;
    // Safety: the stream pointer and its depth state.
    let band = lone_costs::band(unsafe { (*s).context.len() });
    // Safety: the stream pointer.
    let stream = unsafe { &mut *s };
    if let Some(st) = stream.depth.as_mut() {
        st.copy_band = Some(band);
    }
    let kept = lone_costs::slot(&mut e.lone_kept, stream);
    lone_costs::seed_copies(kept.as_ref(), stream);
    Ok(())
}

/// A finished stream's copy prices for the next one starting in its band; plain
/// times too when only copies read them. Upstream: `lone_copy.zig:63  pub fn keep`.
pub fn keep(e: &mut Engine<'_>, s: &Stream<'_>) {
    if !e.cfg.copy_guard || e.cfg.lone_cost_tile > 0 {
        return;
    }
    let Some(st) = s.depth.as_ref() else {
        return;
    };
    let Some(band) = st.copy_band else {
        return;
    };
    if st.copy_rounds < KEPT_ROUNDS {
        return;
    }
    let own_plain = !e.cfg.plain_guard;
    let slot = &mut e.lone_kept[usize::from(s.sampling.is_some())][band];
    lone_costs::keep_copies(slot, s, own_plain);
}

#[allow(dead_code)]
fn _who(_: Who, _: &Plan<'_>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::FixedClock;
    use crate::config::{Config, Cost, Model};
    use crate::copy_price;
    use crate::fake::{self, Fake};
    use crate::lone_costs;
    use crate::lone_copy;
    use crate::proposer::Proposer;
    use crate::stream::Spec;

    const STARTUP: [f64; 16] = [
        5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4, 6.6, 6.8, 7.0, 7.2, 7.4, 7.6, 7.8, 8.0, 8.2,
    ];
    const PROMPTS: [[u32; 8]; 2] = [
        [2, 7, 1, 8, 2, 8, 1, 8],
        [3, 1, 4, 1, 5, 9, 2, 6],
    ];

    fn hip<'a>(head: bool, costs: &'a [Cost]) -> Model<'a> {
        Model {
            exact_width: 16,
            mtp: head,
            speculate: head,
            speculate_early: false,
            drafts: 4,
            plain_guard: true,
            copy_guard: true,
            window_costs: costs,
            mtp_step_ms: if head { 0.5 } else { 0.0 },
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 4,
            ..Model::default()
        }
    }

    fn startup_costs() -> Vec<Cost> {
        (1..=16)
            .map(|w| Cost {
                width: w,
                ms: STARTUP[w as usize - 1],
            })
            .collect()
    }

    /// Mirrors `lone_copy_price_test.zig:259` test "lone copy price: copy_guard is
    /// off unless a family opts in, whatever plain_guard says".
    #[test]
    fn copy_guard_is_off_unless_a_family_opts_in() {
        let costs = startup_costs();
        for plain in [false, true] {
            let unset = Config::new(
                &Model {
                    exact_width: 16,
                    plain_guard: plain,
                    window_costs: &costs,
                    ..Model::default()
                },
                16,
                15,
            )
            .unwrap();
            assert_eq!(plain, unset.plain_guard);
            assert!(!unset.copy_guard);
            for copy in [false, true] {
                let cfg = Config::new(
                    &Model {
                        exact_width: 16,
                        plain_guard: plain,
                        copy_guard: copy,
                        window_costs: &costs,
                        ..Model::default()
                    },
                    16,
                    15,
                )
                .unwrap();
                assert_eq!(copy, cfg.copy_guard);
            }
        }
    }

    /// Mirrors `lone_copy_price_test.zig:379` test "lone copy price: kept copy
    /// prices need two timed copies on a lone stream and leave depth-rule times
    /// out".
    #[test]
    fn kept_copy_prices_need_two_timed_copies_and_leave_depth_times_out() {
        let costs = startup_costs();
        for head in [false, true] {
            let cfg = Config::new(&hip(head, &costs), 16, 15).unwrap();
            let mut target = Fake::new();
            let mut clock = FixedClock::default();
            let mut e = Engine::init(&cfg, &mut target, &mut clock);
            let mut done = Box::new(Stream::init(Spec::new("a", &PROMPTS[0], 8)));
            let who = unsafe { windows::who(&mut *done) };
            copy_price::observe_copy(&mut e.rule, 15, 11.6, false, who).unwrap();
            copy_price::observe_own(&mut e.rule, 0, 10.1, false, who).unwrap();
            done.depth.as_mut().unwrap().copy_band = Some(0);
            lone_copy::keep(&mut e, &done);
            assert!(e.lone_kept[0][0].is_none()); // one timed copy round: nothing kept
            copy_price::observe_copy(&mut e.rule, 15, 11.6, false, who).unwrap();
            done.shared_round = true;
            lone_copy::keep(&mut e, &done);
            assert!(e.lone_kept[0][0].is_none()); // a shared round: its times were not its own
            done.shared_round = false;
            lone_copy::keep(&mut e, &done);
            let mut next = Box::new(Stream::init(Spec::new("b", &PROMPTS[1], 8)));
            let who_next = unsafe { windows::who(&mut *next) };
            let _ = e.rule.rates(who_next);
            let slot = lone_costs::slot(&mut e.lone_kept, &next);
            lone_costs::seed_copies(slot.as_ref(), &mut next);
            let st = next.depth.as_ref().unwrap();
            assert_eq!(st.copy_ms.as_ref().and_then(|t| t.get(15)), Some(11.6));
            assert!(st.ms.as_ref().and_then(|t| t.get(0)).is_none());
            let long = vec![1u32; 8192];
            let mut far = Box::new(Stream::init(Spec::new("c", &long, 8)));
            let who_far = unsafe { windows::who(&mut *far) };
            let _ = e.rule.rates(who_far);
            let slot = lone_costs::slot(&mut e.lone_kept, &far);
            lone_costs::seed_copies(slot.as_ref(), &mut far);
            assert!(far.depth.as_ref().unwrap().copy_ms.is_none());
            let mut timed = Box::new(Stream::init(Spec::new("d", &PROMPTS[0], 8)));
            let who_timed = unsafe { windows::who(&mut *timed) };
            copy_price::observe_copy(&mut e.rule, 15, 30.0, false, who_timed).unwrap();
            let slot = lone_costs::slot(&mut e.lone_kept, &timed);
            lone_costs::seed_copies(slot.as_ref(), &mut timed);
            let st = timed.depth.as_ref().unwrap();
            assert_eq!(st.copy_ms.as_ref().and_then(|t| t.get(15)), Some(30.0));
            assert!(st.ms.as_ref().and_then(|t| t.get(0)).is_none());
        }
    }

    struct Copier {
        out: Vec<u32>,
        quiet_until: usize,
        land_from: usize,
    }

    impl Proposer for Copier {
        fn propose(&mut self, context: &[u32], max_draft: i64) -> Result<&[u32], Error> {
            if max_draft < 2 || context.len() < self.quiet_until {
                self.out.clear();
                return Ok(&self.out);
            }
            self.out.clear();
            let mut history = context.to_vec();
            let n = 15usize.min(max_draft as usize);
            for k in 0..n {
                let t = fake::next(&history, None, (context.len() + k) as u64);
                self.out.push(t);
                history.push(t);
            }
            if context.len() < self.land_from {
                self.out[0] = (self.out[0] + 1) % fake::VOCAB;
            }
            Ok(&self.out)
        }
        fn last_match(&self) -> i64 {
            100
        }
        fn observe(&mut self, _proposed: i64, _accepted: i64) {}
    }

    /// Mirrors `lone_copy_price_test.zig:296` test "lone copy price: copyAhead
    /// reads the price the plan takes, backoff probes included, and counts
    /// nothing".
    #[test]
    fn copy_ahead_reads_the_price_the_plan_takes_and_probes_at_backoff() {
        let costs = startup_costs();
        let cfg = Config::new(&hip(true, &costs), 16, 15).unwrap();
        let mut target = Fake::new();
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        let mut s = Box::new(Stream::init(Spec {
            proposer: Some(Box::new(Copier {
                out: Vec::new(),
                quiet_until: 0,
                land_from: 0,
            })),
            ..Spec::new("a", &PROMPTS[0], 96)
        }));
        let who = unsafe { windows::who(&mut *s) };
        e.rule.observe_cost(0, 90.0, false, Some(who)).unwrap();
        copy_price::observe_copy(&mut e.rule, 15, 690.0, false, who).unwrap();
        for _ in 0..8 {
            windows::observe_copied(&e, &mut s, false, 0, 15);
        }
        let mut probes: Vec<usize> = Vec::new();
        let ptr: *mut Stream<'_> = &mut *s;
        for take in 1..=40 {
            e.reset_arena();
            let mut who = unsafe { windows::who(ptr) };
            let ahead = unsafe {
                windows::copy_ahead(
                    &mut e as *mut Engine<'_> as *mut core::ffi::c_void,
                    &mut who,
                )
            };
            let ahead2 = {
                let mut who = unsafe { windows::who(ptr) };
                unsafe {
                    windows::copy_ahead(
                        &mut e as *mut Engine<'_> as *mut core::ffi::c_void,
                        &mut who,
                    )
                }
            };
            assert_eq!(ahead, ahead2); // a second read moves nothing
            let copy = windows::copy_proposal(&mut e, ptr).unwrap();
            let kept = lone_copy::rows(&mut e, ptr, copy, true).unwrap();
            assert_eq!(ahead, kept > 0);
            if kept == 0 {
                continue;
            }
            probes.push(take);
        }
        assert_eq!(probes, vec![8, 24]);
    }
}

//! A lone stream prices copy prefixes against its own timed rounds, with a model
//! drafter or without.
//!
//! Port of `zig/src/core/lanes/lone_copy.zig` (74 lines). The copy-price state
//! (`copy_price.rs`), `copy_rule.rs`, `windows::copied_rate` and
//! `lone_costs::seed_copies/keep_copies` already exist, so the host logic here
//! mirrors upstream exactly.

use crate::Error;
use crate::copy_price;
use crate::depth::Who;
use crate::engine::Engine;
use crate::events::{Value, bits, f};
use crate::lone_costs;
use crate::stream::Stream;
use crate::windows::{self, Kind, Plan};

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
        || ((kind == Kind::None || kind == Kind::Head) && !(e.cfg.family_mtp && e.cfg.plain_guard))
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
            f(
                "ev",
                Value::Str(if own { "plain-cost" } else { "copy-cost" }),
            ),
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
    use crate::Sampling;
    use crate::backend::{Clock, FixedClock, Mark, Window};
    use crate::config::{Config, Cost, Model};
    use crate::copy_price;
    use crate::drafted::Drafted;
    use crate::drafter::{Absorb, Drafter, Facts, Hold};
    use crate::fake::{self, Fake};
    use crate::lone_copy;
    use crate::lone_costs;
    use crate::proposer::Proposer;
    use crate::stream::Spec;
    use std::sync::{Arc, Mutex};

    const STARTUP: [f64; 16] = [
        5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4, 6.6, 6.8, 7.0, 7.2, 7.4, 7.6, 7.8, 8.0, 8.2,
    ];
    const PROMPTS: [[u32; 8]; 2] = [[2, 7, 1, 8, 2, 8, 1, 8], [3, 1, 4, 1, 5, 9, 2, 6]];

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
        sampling: Option<crate::Sampling>,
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
                let position = if self.sampling.is_some() {
                    (context.len() + k) as u64
                } else {
                    0
                };
                let t = fake::next(&history, self.sampling, position);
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
                sampling: None,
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

    const DENSE_ROUNDS: [f64; 2] = [65.0, 11.6];
    const LONG_CONTEXT: [f64; 2] = [50.0, 40.0];
    const FULL_PROMPTS: [[u32; 9]; 2] = [[2, 7, 1, 8, 2, 8, 1, 8, 0], [3, 1, 4, 1, 5, 9, 2, 6, 5]];
    const FULL_IDS: [&str; 2] = ["a", "b"];

    fn dense_costs() -> Vec<Cost> {
        (1..=16)
            .map(|w| Cost {
                width: w,
                ms: 65.0 + 11.6 * w as f64,
            })
            .collect()
    }

    /// A dense model's forwards: a row costs 11.6 ms past a 65 ms round
    /// (`lone_copy_sampled_test.zig:20`).
    struct SampleClock {
        target: *const Fake,
        times: [f64; 2],
    }

    impl Clock for SampleClock {
        fn start(&mut self) {}

        fn elapsed_ms(&mut self, _: Mark) -> f64 {
            // Safety: the fake target outlives the engine and clock in these walks.
            let rows = unsafe { (*self.target).last_rows };
            self.times[0] + self.times[1] * rows as f64
        }
    }

    /// Copy windows the target verified (no held drafts): how many, their rows,
    /// and the first one's rows (`lone_copy_sampled_test.zig:66`).
    #[derive(Default)]
    struct ReplyWatch {
        copies: u64,
        copy_rows: u64,
        first: Option<usize>,
    }

    fn attach_reply_watch(target: &mut Fake, watch: &Arc<Mutex<ReplyWatch>>) {
        let w = watch.clone();
        target.verify_windows_hook = Some(Box::new(move |ws: &[Window<'_>]| {
            let mut st = w.lock().unwrap();
            for win in ws {
                if win.held > 0 || win.tokens.is_empty() {
                    continue;
                }
                if st.first.is_none() {
                    st.first = Some(win.tokens.len());
                }
                st.copies += 1;
                st.copy_rows += win.tokens.len() as u64;
            }
        }));
    }

    /// A request's reply, its first copy window's rows, and its copy windows and
    /// rows (`lone_copy_sampled_test.zig:81`).
    #[derive(Default)]
    struct Reply {
        tokens: Vec<u32>,
        len: usize,
        first: Option<usize>,
        #[allow(dead_code)]
        copies: u64,
        copy_rows: u64,
    }

    /// A lone request: its prompt, sampling, whether it drafts, its reply's
    /// length and where its copier's copies land
    /// (`lone_copy_sampled_test.zig:84`).
    struct SampledAsk<'a> {
        prompt: &'a [u32],
        sampling: Option<Sampling>,
        drafts: bool,
        max_new: u32,
        land_from: usize,
    }

    /// One engine serving `asks` as lone requests in turn; `kept`: whether band 0
    /// kept prices, greedy then sampled (`lone_copy_sampled_test.zig:91`).
    fn serve_sampled(
        m: Model<'_>,
        times: [f64; 2],
        asks: &[SampledAsk<'_>],
        kept: Option<&mut [bool; 2]>,
    ) -> Vec<Reply> {
        let cfg = Config::new(&m, 16, 15).unwrap();
        let mut target = Fake::new();
        let watch = Arc::new(Mutex::new(ReplyWatch::default()));
        attach_reply_watch(&mut target, &watch);
        let mut clock = SampleClock {
            target: &target as *const Fake,
            times,
        };
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        let mut out = Vec::new();
        for (i, ask) in asks.iter().enumerate() {
            {
                let mut w = watch.lock().unwrap();
                w.copies = 0;
                w.copy_rows = 0;
                w.first = None;
            }
            let id = FULL_IDS[i];
            let proposer = Copier {
                out: Vec::new(),
                sampling: ask.sampling,
                land_from: ask.land_from,
                quiet_until: 0,
            };
            let spec = Spec {
                id,
                prompt: ask.prompt,
                max_new: ask.max_new,
                sampling: ask.sampling,
                drafts: ask.drafts,
                proposer: if ask.drafts {
                    Some(Box::new(proposer))
                } else {
                    None
                },
                ..Spec::new(id, ask.prompt, ask.max_new)
            };
            let mut s = Box::new(Stream::init(spec));
            // Safety: the boxed stream outlives its admission until finished.
            unsafe { e.add_stream(&mut *s) }.unwrap();
            let mut steps = 0usize;
            while e.active_count() > 0 {
                e.step().unwrap();
                steps += 1;
                assert!(steps < 100_000, "request did not finish");
            }
            let (first, copies, copy_rows) = {
                let w = watch.lock().unwrap();
                (w.first, w.copies, w.copy_rows)
            };
            let len = s.emitted().len();
            out.push(Reply {
                tokens: s.emitted().to_vec(),
                len,
                first,
                copies,
                copy_rows,
            });
        }
        if let Some(k) = kept {
            k[0] = e.lone_kept[0][0].is_some();
            k[1] = e.lone_kept[1][0].is_some();
        }
        out
    }

    /// `asks` served drafts-off and with copies unpriced (main's path) give
    /// `got`'s replies, token for token (`lone_copy_sampled_test.zig:143`).
    fn expect_same(
        m: Model<'_>,
        times: [f64; 2],
        asks: &[SampledAsk<'_>],
        got: &[Reply],
    ) -> Vec<Reply> {
        let plain_asks: Vec<SampledAsk<'_>> = asks
            .iter()
            .map(|a| SampledAsk {
                prompt: a.prompt,
                sampling: a.sampling,
                drafts: false,
                max_new: a.max_new,
                land_from: a.land_from,
            })
            .collect();
        let plain = serve_sampled(m, times, &plain_asks, None);
        let mut off = m;
        off.copy_guard = false;
        let unpriced = serve_sampled(off, times, asks, None);
        for ((g, p), u) in got.iter().zip(plain.iter()).zip(unpriced.iter()) {
            assert_eq!(&p.tokens[..p.len], &g.tokens[..g.len]);
            assert_eq!(&p.tokens[..p.len], &u.tokens[..u.len]);
        }
        unpriced
    }

    /// Mirrors `lone_copy_sampled_test.zig:156` test "sampled lone copy:
    /// shortened copies give the seeded reply of drafts-off decode".
    #[test]
    fn sampled_copy_shortened_copies_give_the_seeded_reply_of_drafts_off_decode() {
        let dense = dense_costs();
        for head in [false, true] {
            let m = hip(head, &dense);
            let asks = [SampledAsk {
                prompt: &FULL_PROMPTS[0][..8],
                sampling: Some(Sampling {
                    seed: 11,
                    temperature: 0.8,
                    ..Sampling::default()
                }),
                drafts: true,
                max_new: 64,
                land_from: 0,
            }];
            let got = serve_sampled(m, DENSE_ROUNDS, &asks, None);
            let unpriced = expect_same(m, DENSE_ROUNDS, &asks, &got);
            // the untimed price at the prior's rate cuts it
            assert!(got[0].first.unwrap() < 15);
            // unpriced, it is the whole proposal
            assert_eq!(unpriced[0].first, Some(15));
            let greedy = serve_sampled(
                m,
                DENSE_ROUNDS,
                &[SampledAsk {
                    prompt: &FULL_PROMPTS[0][..8],
                    sampling: None,
                    drafts: true,
                    max_new: 64,
                    land_from: 0,
                }],
                None,
            );
            assert_ne!(
                &greedy[0].tokens[..greedy[0].len],
                &got[0].tokens[..got[0].len]
            );
        }
    }

    /// Mirrors `lone_copy_sampled_test.zig:172` test "sampled lone copy: copies
    /// priced off give the seeded reply of drafts-off decode".
    #[test]
    fn sampled_copy_copies_priced_off_give_the_seeded_reply_of_drafts_off_decode() {
        let startup = startup_costs();
        for head in [false, true] {
            let m = hip(head, &startup);
            let asks = [SampledAsk {
                prompt: &FULL_PROMPTS[0][..8],
                sampling: Some(Sampling {
                    seed: 23,
                    temperature: 0.8,
                    ..Sampling::default()
                }),
                drafts: true,
                max_new: 96,
                land_from: usize::MAX,
            }];
            let got = serve_sampled(m, LONG_CONTEXT, &asks, None);
            let unpriced = expect_same(m, LONG_CONTEXT, &asks, &got);
            // a few copies measure them, then a probe now and then
            assert!(got[0].copy_rows < got[0].len as u64);
            assert!(got[0].copy_rows * 4 < unpriced[0].copy_rows);
        }
    }

    /// Mirrors `lone_copy_sampled_test.zig:185` test "sampled lone copy: a
    /// request's first copy reads the prices the sampled request before it
    /// kept".
    #[test]
    fn sampled_copy_a_requests_first_copy_reads_kept_sampled_prices() {
        let dense = dense_costs();
        for head in [false, true] {
            let m = hip(head, &dense);
            let asks = [
                SampledAsk {
                    prompt: &FULL_PROMPTS[0][..8],
                    sampling: Some(Sampling {
                        seed: 5,
                        temperature: 0.8,
                        ..Sampling::default()
                    }),
                    drafts: true,
                    max_new: 64,
                    land_from: 0,
                },
                SampledAsk {
                    prompt: &FULL_PROMPTS[1],
                    sampling: Some(Sampling {
                        seed: 9,
                        temperature: 0.8,
                        ..Sampling::default()
                    }),
                    drafts: true,
                    max_new: 64,
                    land_from: 0,
                },
            ];
            let mut kept = [false; 2];
            let got = serve_sampled(m, DENSE_ROUNDS, &asks, Some(&mut kept));
            let unpriced = expect_same(m, DENSE_ROUNDS, &asks, &got);
            // filed under the sampled mode, not the greedy one
            assert_eq!(kept, [false, true]);
            assert!(got[0].first.unwrap() < 15);
            // the first request's landed copies taught the rate
            assert_eq!(got[1].first, Some(15));
            assert!(unpriced[1].first.is_some());
        }
    }

    /// Mirrors `copy_scope_test.zig:13` test "lone copy price: family opt-in
    /// survives loaded and inactive model heads".
    #[test]
    fn family_opt_in_survives_loaded_and_inactive_model_heads() {
        let costs = startup_costs();
        for guard in [false, true] {
            for head in [false, true] {
                for speculate in [false, true] {
                    let cfg = Config::new(
                        &Model {
                            exact_width: 16,
                            copy_guard: guard,
                            mtp: head,
                            speculate,
                            window_costs: &costs,
                            ..Model::default()
                        },
                        16,
                        15,
                    )
                    .unwrap();
                    assert_eq!(cfg.copy_guard, guard);
                }
            }
        }
    }

    /// A minimal external drafter for the family-opt-in walk: facts only.
    struct StubDrafter;

    impl Drafter for StubDrafter {
        fn taps(&self) -> &[u32] {
            &[1]
        }
        fn facts(&self) -> Facts<'_> {
            Facts {
                depth: 3,
                step_ms: 0.5,
                ..Facts::default()
            }
        }
        fn open(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
            Ok(())
        }
        fn absorb(&mut self, _items: &[Absorb<'_, '_>]) -> Result<(), Error> {
            Ok(())
        }
        fn hold_legacy(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), Error> {
            Ok(())
        }
        fn held(
            &mut self,
            _streams: &[*mut Stream<'_>],
            _out: &mut [&mut [u32]],
        ) -> Result<(), Error> {
            Ok(())
        }
        fn release(&mut self, _s: *mut Stream<'_>) {}
    }

    /// Mirrors `copy_scope_test.zig:25` test "lone copy price: an external
    /// drafter preserves the target family opt-in".
    #[test]
    fn an_external_drafter_preserves_the_target_family_opt_in() {
        let costs = startup_costs();
        let wrapped = Drafted::init(Box::new(Fake::new()), Box::new(StubDrafter)).unwrap();
        let model = wrapped.facts(Model {
            exact_width: 16,
            copy_guard: true,
            window_costs: &costs,
            ..Model::default()
        });
        assert!(model.mtp);
        let cfg = Config::new(&model, 16, 15).unwrap();
        assert!(cfg.copy_guard);
    }

    /// Mirrors `copy_scope_test.zig:39` test "lone copy price: runtime exclusion
    /// leaves pricing state and copy history untouched". Labelled adaptation:
    /// Rust's `Engine` borrows `&Config`, so each exclusion case builds its
    /// fresh config and engine over the same fake target with the mutated
    /// fields instead of mutating a live config through a raw pointer.
    #[test]
    fn runtime_exclusion_leaves_pricing_state_and_copy_history_untouched() {
        let costs = startup_costs();
        for kind in 0..8u8 {
            let mut cfg = Config::new(
                &Model {
                    exact_width: 16,
                    copy_guard: true,
                    window_costs: &costs,
                    ..Model::default()
                },
                16,
                15,
            )
            .unwrap();
            cfg.copy_guard = true;
            cfg.family_mtp = true;
            cfg.max_copy = 15;
            cfg.timed = true;
            cfg.root_copies = false;
            cfg.context_copies = false;
            cfg.node_probabilities = false;
            cfg.lone_cost_tile = 0;
            match kind {
                0 => cfg.copy_guard = false,
                1 => cfg.max_copy = 0,
                2 => cfg.timed = false,
                3 => cfg.root_copies = true,
                4 => cfg.context_copies = true,
                5 => cfg.node_probabilities = true,
                6 => cfg.lone_cost_tile = 2,
                7 => {}
                _ => unreachable!(),
            }
            let mut target = Fake::new();
            let mut clock = FixedClock::default();
            let mut e = Engine::init(&cfg, &mut target, &mut clock);
            e.alone = kind != 7;
            let mut s = Box::new(Stream::init(Spec {
                drafts: true,
                ..Spec::new("scope", &[1, 2, 3], 16)
            }));
            assert!(!lone_copy::enabled(&e, &s));
            let copy = windows::Copy {
                tokens: &[4, 5, 6],
                recalled: false,
            };
            let ptr: *mut Stream<'_> = &mut *s;
            assert_eq!(lone_copy::rows(&mut e, ptr, copy, true).unwrap(), 3);
            lone_copy::time(&mut e, ptr, Kind::Copy, 4, None).unwrap();
            assert!(s.depth.is_none() && !s.prices_seeded);
            assert_eq!(s.copied_landed, [-1.0, -1.0]);
        }
    }

    /// Mirrors `copy_scope_test.zig:80` test "lone copy price: a pipelined model
    /// head is windowed while copies-only decode keeps its old exclusion".
    #[test]
    fn a_pipelined_model_head_is_windowed_while_copies_only_decode_keeps_its_old_exclusion() {
        let costs = startup_costs();
        for head in [false, true] {
            for pipelined in [false, true] {
                let cfg = Config::new(
                    &Model {
                        exact_width: 16,
                        copy_guard: true,
                        mtp: head,
                        speculate: head,
                        gpu_tokens: pipelined,
                        window_costs: &costs,
                        ..Model::default()
                    },
                    16,
                    15,
                )
                .unwrap();
                let mut target = Fake::new();
                let mut clock = FixedClock::default();
                let e = Engine::init(&cfg, &mut target, &mut clock);
                let mut s = Box::new(Stream::init(Spec {
                    drafts: true,
                    ..Spec::new("windowed", &[1, 2, 3], 16)
                }));
                assert_eq!(lone_copy::enabled(&e, &s), head || !pipelined);
                s.drafts = false;
                assert!(!lone_copy::enabled(&e, &s));
            }
        }
    }
}

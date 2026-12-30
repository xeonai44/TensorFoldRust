//! Host integration walks of Ripple's DFlash2 server wrapper: the drafter's
//! memory charge (caches plus its ring, admitted before the ring is made) and
//! its logprob rows against the plain fake target.
//!
//! Mirrors `zig/src/families/ricursive/dflash2_charge_test.zig` (4 walks) and
//! `dflash2_rows_test.zig` (1 walk). Host-only over `tensorfold-lanes`' fake
//! target, fake drafter and logprob rows; no Metal/CUDA device.
//!
//! Labelled adaptations: upstream's vtable-copy `Target`/`Rings` wrappers
//! become the lanes `fake::Reserve` hooks plus a `Drafter` wrapper over a
//! shared `RefCell<ChargeState>` (Rust `Drafted` has no `prefill_features`
//! vtable slot, and `Fake::reserve` admits each new lane before its prompt is
//! filled, matching the upstream order). The fake drafter is the fixture
//! half of `lanes/drafted_test.zig` (test-only feature-buffer read, under the
//! lanes invariants). The device `dflash2.zig` drafter is unported, so the
//! ring-laziness walk exercises the host lane bookkeeping proxy `Rings` (open
//! creates a lane with no ring, absorb/hold makes it, release drops it).

#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use tensorfold_lanes::backend::{Backend, Dtype, Space};
use tensorfold_lanes::config::{Config as LanesConfig, Cost, Model};
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::{self, Fake, Reserve};
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::{Error, FixedClock, LogprobRow, Sampling};
use tensorfold_ricursive::budget::{self, Admission, Ledger};
use tensorfold_ricursive::config;
use tensorfold_ricursive::dflash2_config as dc;
use tensorfold_ricursive::state;

const P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
const SAMPLED: Sampling = Sampling {
    seed: 5,
    temperature: 0.7,
    top_p: 0.95,
    top_k: 0,
    min_p: 0.0,
};
const MAX_NEW: u32 = 40;

/// The fixture fake drafter: rebuilds a stream's history from the target's
/// features and drafts its next tokens, now and then wrong
/// (`zig/src/core/lanes/drafted_test.zig:19 FakeDrafter`).
const TAPS: [u32; 3] = [44, 47, 49];
const UNSEEN: u32 = fake::VOCAB + 1;

#[derive(Default)]
struct DraftLane {
    history: Vec<u32>,
    held: Vec<u32>,
}

struct FakeDrafter {
    lanes: HashMap<usize, DraftLane>,
    facts: Facts<'static>,
}

impl Default for FakeDrafter {
    fn default() -> FakeDrafter {
        FakeDrafter {
            lanes: HashMap::new(),
            facts: Facts {
                depth: 6,
                step_ms: 0.5,
                ..Facts::default()
            },
        }
    }
}

fn injected(name: &str) -> Error {
    Error::Backend(name.to_owned())
}

impl Drafter for FakeDrafter {
    fn taps(&self) -> &[u32] {
        &TAPS
    }

    fn facts(&self) -> Facts<'_> {
        self.facts
    }

    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        let key = s as usize;
        if self.lanes.contains_key(&key) {
            return Err(injected("OpenedTwice"));
        }
        self.lanes.insert(key, DraftLane::default());
        Ok(())
    }

    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        for it in items {
            let l = self
                .lanes
                .get_mut(&(it.stream as usize))
                .ok_or_else(|| injected("UnknownStream"))?;
            let f = it.features;
            if f.space != Space::Host
                || f.dtype != Dtype::U32
                || f.row_bytes != 4
                || it.follow.len() != f.rows as usize
                || f.ready.is_some()
            {
                return Err(injected("Shape"));
            }
            // SAFETY: the feature view is the target's live mapped rows, as
            // Features promises.
            let rows: &[u32] = unsafe {
                std::slice::from_raw_parts((f.buffer + f.offset) as *const u32, f.rows as usize)
            };
            while l.history.len() < it.start as usize {
                l.history.push(UNSEEN);
            }
            l.history.truncate(it.start as usize);
            l.history.extend_from_slice(rows);
            for (a, b) in it.follow[..it.follow.len() - 1].iter().zip(&rows[1..]) {
                if a != b {
                    return Err(injected("FollowMismatch"));
                }
            }
        }
        Ok(())
    }

    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        for it in items {
            let l = self
                .lanes
                .get_mut(&(it.stream as usize))
                .ok_or_else(|| injected("UnknownStream"))?;
            // the row before `pending` must be one it absorbed (hold's
            // contract): no drafting from nothing
            if l.history.len() + 1 != it.position as usize {
                return Err(injected("PositionMismatch"));
            }
            if l.history.is_empty() || l.history.last() == Some(&UNSEEN) {
                return Err(injected("NoRowToDraftFrom"));
            }
            let mut guess = l.history.clone();
            guess.push(it.pending);
            l.held.clear();
            // SAFETY: the hold's stream is live under the crate's invariants.
            let sampling: Option<Sampling> = unsafe { (*it.stream).sampling };
            for j in 0..it.depth {
                let at = it.position + u64::from(j);
                let mut t = fake::next(&guess, sampling, at);
                if at.wrapping_mul(2654435761).wrapping_add(u64::from(j)) % 5 == 0 {
                    t = (t + 1) % fake::VOCAB;
                }
                l.held.push(t);
                guess.push(t);
            }
        }
        Ok(())
    }

    fn held(&mut self, streams: &[*mut Stream<'_>], out: &mut [&mut [u32]]) -> Result<(), Error> {
        for (s, o) in streams.iter().zip(out.iter_mut()) {
            let l = self
                .lanes
                .get(&(*s as usize))
                .ok_or_else(|| injected("UnknownStream"))?;
            if l.held.len() < o.len() {
                return Err(injected("TooFewDrafts"));
            }
            o.copy_from_slice(&l.held[..o.len()]);
        }
        Ok(())
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.lanes.remove(&(s as usize));
    }
}

/// The fixture model (`drafted_test.zig:272 base`).
fn base() -> Model<'static> {
    static COSTS: std::sync::LazyLock<Vec<Cost>> = std::sync::LazyLock::new(|| {
        (1..=16)
            .map(|w| Cost {
                width: w,
                ms: 5.0 + 0.8 * f64::from(w),
            })
            .collect()
    });
    Model {
        exact_width: 16,
        gpu_tokens: true,
        window_costs: COSTS.as_slice(),
        hidden_rows: true,
        batch_rows: 32,
        max_streams: 8,
        ..Model::default()
    }
}

struct Run {
    tokens: Vec<u32>,
    rows: Vec<LogprobRow>,
    drafted: u64,
}

/// A stream asking for 3 logprobs a token: through the host's wrapper with
/// drafting `drafts`, or on the bare target.
fn run(wrapped: bool, drafts: bool, sampling: Option<Sampling>) -> Run {
    fn drive(
        backend: &mut dyn Backend,
        cfg: &LanesConfig,
        drafts: bool,
        sampling: Option<Sampling>,
    ) -> Run {
        let mut clock = FixedClock::default();
        let mut engine = Engine::init(cfg, backend, &mut clock);
        let mut stream = Box::new(Stream::init(Spec {
            id: "s",
            prompt: &P1,
            max_new: MAX_NEW,
            eos: &[96],
            sampling,
            drafts,
            logprobs: Some(3),
            ..Spec::new("s", &P1, MAX_NEW)
        }));
        // SAFETY: the boxed stream is live, unmoved and distinct until the
        // engine finishes it (lanes crate invariants).
        unsafe { engine.add_stream(&mut *stream) }.unwrap();
        while engine.active_count() > 0 {
            engine.step().unwrap();
        }
        let out = Run {
            tokens: stream.emitted().to_vec(),
            rows: stream.rows.clone(),
            drafted: stream.drafted,
        };
        drop(engine);
        out
    }

    if wrapped {
        let mut w = dc::wrap(Box::new(Fake::new()), Box::new(FakeDrafter::default())).unwrap();
        let cfg = {
            let model = w.facts(base());
            LanesConfig::new(&model, 16, 15).unwrap()
        };
        drive(&mut w, &cfg, drafts, sampling)
    } else {
        let mut target = Fake::new();
        let cfg = LanesConfig::new(&base(), 16, 15).unwrap();
        drive(&mut target, &cfg, drafts, sampling)
    }
}

/// Mirrors `dflash2_rows_test.zig:33  test "a drafter server answers logprobs
/// with drafting on and off, row for row the plain target's"`.
#[test]
fn a_drafter_server_answers_logprobs_with_drafting_on_and_off_row_for_row_the_plain_targets() {
    for sampling in [None, Some(SAMPLED)] {
        let plain = run(false, false, sampling);
        for drafts in [true, false] {
            let got = run(true, drafts, sampling);
            assert_eq!(drafts, got.drafted > 0);
            assert_eq!(plain.tokens, got.tokens);
            for (p, d) in plain.rows.iter().zip(got.rows.iter()) {
                assert_eq!(p.token, d.token);
                assert_eq!(p.logprob, d.logprob);
                assert_eq!(&p.ids[..p.count as usize], &d.ids[..d.count as usize]);
                assert_eq!(
                    &p.logprobs[..p.count as usize],
                    &d.logprobs[..d.count as usize]
                );
            }
        }
    }
}

/// The shared charge ledger and what it records live.
struct ChargeState {
    ledger: Ledger,
    ring: u64,
    charges: HashMap<usize, (u64, bool)>,
    live: u64,
    peak: u64,
    rings: usize,
}

impl ChargeState {
    fn new(limit: u64, ring: u64) -> ChargeState {
        ChargeState {
            ledger: Ledger { limit, held: 0 },
            ring,
            charges: HashMap::new(),
            live: 0,
            peak: 0,
            rings: 0,
        }
    }

    fn made(&mut self, bytes: u64) {
        self.live += bytes;
        self.peak = self.peak.max(self.live);
        assert!(self.live <= self.ledger.held && self.ledger.held <= self.ledger.limit);
    }
}

struct NoopAdmit;

impl Admission for NoopAdmit {}

/// The fake drafter with Ripple's ring rule: none at open, made at the
/// stream's first absorb or hold.
struct Rings {
    inner: FakeDrafter,
    state: Rc<RefCell<ChargeState>>,
    /// Open lanes and whether their ring is made.
    lanes: HashMap<usize, bool>,
}

impl Rings {
    fn new(state: Rc<RefCell<ChargeState>>) -> Rings {
        Rings {
            inner: FakeDrafter::default(),
            state,
            lanes: HashMap::new(),
        }
    }

    fn make(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        let key = s as usize;
        if *self
            .lanes
            .get(&key)
            .ok_or_else(|| injected("DraftStreamUnknown"))?
        {
            return Ok(());
        }
        let mut st = self.state.borrow_mut();
        assert!(st.charges.contains_key(&key)); // the target admitted the stream's charge first
        let ring = st.ring;
        st.made(ring);
        st.rings += 1;
        drop(st);
        self.lanes.insert(key, true);
        Ok(())
    }

    fn lane_made(&self, s: &Stream<'_>) -> bool {
        *self
            .lanes
            .get(&(s as *const Stream<'_> as usize))
            .unwrap_or(&false)
    }

    fn lane_count(&self) -> usize {
        self.lanes.len()
    }
}

impl Drafter for Rings {
    fn taps(&self) -> &[u32] {
        self.inner.taps()
    }

    fn facts(&self) -> Facts<'_> {
        self.inner.facts()
    }

    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        let key = s as usize;
        if self.lanes.contains_key(&key) {
            return Err(injected("DraftStreamOpen"));
        }
        // no ring yet: on the streamed prompt pass this runs before the
        // target admits the stream's charge
        self.lanes.insert(key, false);
        self.inner.open(s)
    }

    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        for it in items {
            self.make(it.stream)?;
        }
        self.inner.absorb(items)
    }

    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        for it in items {
            self.make(it.stream)?;
        }
        self.inner.hold_legacy(items)
    }

    fn held(&mut self, streams: &[*mut Stream<'_>], out: &mut [&mut [u32]]) -> Result<(), Error> {
        self.inner.held(streams, out)
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        let key = s as usize;
        if let Some(true) = self.lanes.remove(&key) {
            let mut st = self.state.borrow_mut();
            st.live -= st.ring;
            st.rings -= 1;
        }
        self.inner.release(s);
    }
}

struct Plan {
    c: config::Config,
    ring: u64,
    caches: u64,
}

fn plan() -> Plan {
    let c = config::parse(config::FIXTURE).unwrap();
    let d = dc::parse(dc::FIXTURE, &c).unwrap();
    let ring = budget::drafter_lane_bytes(&d) as u64;
    let caches = state::cache_bytes(&c, P1.len() + MAX_NEW as usize + 1) as u64;
    Plan { c, ring, caches }
}

struct Admitted {
    held: u64,
    peak: u64,
    rings: usize,
}

/// The wrapper's prompt pass for `drafts` under `limit`: each one's outcome,
/// in order, none released between them.
fn admit(p: &Plan, limit: u64, drafts: &[bool]) -> (Admitted, Vec<Result<(), Error>>) {
    let state = Rc::new(RefCell::new(ChargeState::new(limit, p.ring)));
    let mut fake = Fake::new();
    {
        let take_state = state.clone();
        let give_state = state.clone();
        let c = p.c.clone();
        let ring = p.ring;
        fake.reserve = Some(Reserve {
            take: Box::new(move |s: *mut Stream<'_>| -> Result<(), Error> {
                // SAFETY: the reserve callback receives the live stream the
                // fake is about to fill.
                let stream = unsafe { &*s };
                let capacity = stream.prompt_len + stream.max_new as usize + 1;
                let need = budget::charge(&c, capacity, stream.drafts, ring);
                let caches = state::cache_bytes(&c, capacity) as u64;
                let mut st = take_state.borrow_mut();
                budget::admit_stream(&mut st.ledger, need, &mut NoopAdmit)
                    .map_err(|_| Error::LaneMemory)?;
                st.charges.insert(s as usize, (need, stream.drafts));
                st.made(caches);
                Ok(())
            }),
            give: Box::new(move |s: *mut Stream<'_>| {
                let mut st = give_state.borrow_mut();
                if let Some((need, drafts)) = st.charges.remove(&(s as usize)) {
                    st.ledger.give(need); // the same bytes admission took
                    let ring = st.ring;
                    st.live -= need - if drafts { ring } else { 0 };
                }
            }),
        });
    }
    let mut w = dc::wrap(Box::new(fake), Box::new(Rings::new(state.clone()))).unwrap();
    let mut ss: Vec<Stream<'_>> = drafts
        .iter()
        .map(|&on| {
            Stream::init(Spec {
                id: "s",
                prompt: &P1,
                max_new: MAX_NEW,
                eos: &[96],
                drafts: on,
                ..Spec::new("s", &P1, MAX_NEW)
            })
        })
        .collect();
    let mut out = Vec::with_capacity(ss.len());
    for s in ss.iter_mut() {
        out.push(w.prefill(s));
    }
    let (held, peak, rings) = {
        let st = state.borrow();
        (st.ledger.held, st.peak, st.rings)
    };
    for s in ss.iter_mut() {
        w.release(s);
    }
    assert_eq!(state.borrow().ledger.held, 0); // every charge given back as taken
    assert_eq!(state.borrow().live, 0);
    (Admitted { held, peak, rings }, out)
}

/// Mirrors `dflash2_charge_test.zig:185  test "two drafting streams are
/// charged their rings too: the second waits when both do not fit"`.
#[test]
fn two_drafting_streams_are_charged_their_rings_too_the_second_waits_when_both_do_not_fit() {
    let p = plan();
    let one = p.caches + p.ring;
    // room for one drafting stream and a second's caches, not its ring: the
    // second is refused, not admitted short
    let (got, out) = admit(&p, 2 * one - 1, &[true, true]);
    assert!(out[0].is_ok());
    assert_eq!(out[1], Err(Error::LaneMemory));
    assert_eq!(got.held, one); // the first stream's ring stays in the ledger after its admission
    assert_eq!(got.rings, 1);
    assert!(got.peak < 2 * one);
    // with room for both, both hold their caches and rings
    let (both, out) = admit(&p, 2 * one, &[true, true]);
    assert!(out[0].is_ok());
    assert!(out[1].is_ok());
    assert_eq!(both.held, 2 * one);
    assert_eq!(both.rings, 2);
}

/// Mirrors `dflash2_charge_test.zig:204  test "a stream with drafting off is
/// charged its caches only: it fits exactly where a drafting one does not"`.
#[test]
fn a_stream_with_drafting_off_is_charged_its_caches_only_it_fits_exactly_where_a_drafting_one_does_not()
 {
    let p = plan();
    let (off, out) = admit(&p, p.caches, &[false]);
    assert!(out[0].is_ok());
    assert_eq!(off.held, p.caches);
    assert_eq!(off.rings, 0);
    let (_, out) = admit(&p, p.caches + p.ring - 1, &[true]);
    assert_eq!(out[0], Err(Error::LaneMemory));
    let (on, out) = admit(&p, p.caches + p.ring, &[true]);
    assert!(out[0].is_ok());
    assert_eq!(on.held, p.caches + p.ring);
}

/// Mirrors `dflash2_charge_test.zig:218  test "the streamed prompt pass makes
/// a drafter ring only after the target admitted the stream's charge"`.
#[test]
fn the_streamed_prompt_pass_makes_a_drafter_ring_only_after_the_target_admitted_the_streams_charge()
{
    let p = plan();
    // Rings.make checks the charge is held before a ring is made, and
    // ChargeState.made that nothing made passes the ledger
    let (got, out) = admit(&p, 2 * (p.caches + p.ring), &[true, false]);
    assert!(out[0].is_ok());
    assert!(out[1].is_ok());
    assert_eq!(got.rings, 1);
    assert_eq!(got.peak, 2 * p.caches + p.ring);
}

/// Mirrors `dflash2_charge_test.zig:229  test "Ripple's drafter opens a stream
/// with no ring: its buffers wait for the first absorb or hold"`.
#[test]
fn ripples_drafter_opens_a_stream_with_no_ring_its_buffers_wait_for_the_first_absorb_or_hold() {
    let state = Rc::new(RefCell::new(ChargeState::new(u64::MAX, 0)));
    let mut r = Rings::new(state);
    let mut s = Stream::init(Spec {
        id: "s",
        prompt: &P1,
        max_new: MAX_NEW,
        eos: &[96],
        ..Spec::new("s", &P1, MAX_NEW)
    });
    r.open(&mut s).unwrap();
    assert!(!r.lane_made(&s));
    r.release(&mut s);
    assert_eq!(r.lane_count(), 0);
}

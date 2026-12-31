//! Lone-stream copy pricing: copies that lose are priced off, priced-off copies
//! come back after a backoff once they land, kept prices carry across requests,
//! and verify-only prices keep out a head's drafting time.
//!
//! Port of `zig/src/core/lanes/lone_copy_price_test.zig` (`:170`..`:561`; the
//! 18 walks, of which 3 live in `lone_copy.rs`'s own unit tests — `:259`,
//! `:281`, `:372` — and the remaining 15 are mirrored here). Shared helpers
//! follow upstream's `Clock`, `Copier`, `Watch`, `Run`, `Request`, `serve` and
//! `sequential`. Labelled adaptations: the Zig global `Watch` statics become a
//! hook over `Fake::verify_windows_hook` behind `Arc<Mutex<Watch>>`; the target
//! is a `SharedBackend<Rc<RefCell<Fake>>>` so the test clock can read
//! `last_rows`/`drafts_calls` while the engine borrows the backend; the copied
//! vtable's `verify` wrapper becomes the fake's verify-windows hook (counting
//! before the fake's own verify, same as upstream's wrapper); `trail` is an
//! optional log-lines output from `serve_price`; and the external-drafter walk
//! uses the integration `harness::{FakeDrafter, Shared, SharedBackend}`.

mod harness;

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use harness::{FakeDrafter, Shared, SharedBackend};
use tensorfold_core::wyhash::Wyhash;
use tensorfold_engine::Sampling;
use tensorfold_lanes::Error;
use tensorfold_lanes::backend::{Clock, Mark, Window};
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::{self, Fake};
use tensorfold_lanes::lone_costs;
use tensorfold_lanes::proposer::Proposer;
use tensorfold_lanes::stream::{Spec, Stream};

const LONG_CONTEXT: [f64; 2] = [50.0, 40.0];
const SHORT_CONTEXT: [f64; 2] = [10.0, 0.1];

const PROMPTS: [&[u32]; 4] = [
    &[2, 7, 1, 8, 2, 8, 1, 8],
    &[3, 1, 4, 1, 5, 9, 2, 6, 5],
    &[1, 4, 1, 4, 2, 1, 3, 5],
    &[1, 7, 3, 2, 0, 5, 0, 8, 1],
];
const IDS: [&str; 4] = ["a", "b", "c", "d"];

/// The forwards as timed at load, on a short scratch context: 5 ms plus 0.2 ms
/// a row (`lone_copy_price_test.zig:17`).
fn startup() -> Vec<Cost> {
    (1..=16)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.2 * w as f64,
        })
        .collect()
}

/// A dense model's forwards: a row costs 11.6 ms past a 65 ms round
/// (`lone_copy_price_test.zig:475`).
fn dense() -> Vec<Cost> {
    (1..=16)
        .map(|w| Cost {
            width: w,
            ms: 65.0 + 11.6 * w as f64,
        })
        .collect()
}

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

/// `clock` over a shared fake target: a round's ms is its fixed part plus each
/// verified row's, and `draft_ms` a head drafting since the round started
/// (`lone_copy_price_test.zig:39`).
struct TestClock {
    target: Rc<RefCell<Fake>>,
    times: Rc<Cell<[f64; 2]>>,
    draft_ms: f64,
    drafts_at: usize,
}

impl TestClock {
    fn new(target: Rc<RefCell<Fake>>, times: [f64; 2]) -> TestClock {
        TestClock {
            target,
            times: Rc::new(Cell::new(times)),
            draft_ms: 0.0,
            drafts_at: 0,
        }
    }
}

impl Clock for TestClock {
    fn start(&mut self) {
        self.drafts_at = self.target.borrow().drafts_calls;
    }

    fn elapsed_ms(&mut self, _: Mark) -> f64 {
        let t = self.times.get();
        let fake = self.target.borrow();
        let drafts = fake.drafts_calls - self.drafts_at;
        t[0] + t[1] * fake.last_rows as f64 + self.draft_ms * drafts as f64
    }
}

/// The target's next copy continuation: from context length `land_from` on its
/// first token lands, before it the first misses (`lone_copy_price_test.zig:60`).
#[derive(Clone)]
struct Copier {
    out: Vec<u32>,
    sampling: Option<Sampling>,
    land_from: usize,
    quiet_until: usize,
}

impl Copier {
    fn new() -> Copier {
        Copier {
            out: Vec::new(),
            sampling: None,
            land_from: usize::MAX,
            quiet_until: 0,
        }
    }
}

impl Proposer for Copier {
    fn propose(&mut self, context: &[u32], most: i64) -> Result<&[u32], Error> {
        self.out.clear();
        if most < 2 || context.len() < self.quiet_until {
            return Ok(&self.out);
        }
        let n = 15usize.min(most as usize);
        let mut history = context.to_vec();
        let sampling = self.sampling;
        for k in 0..n {
            let position = if sampling.is_some() {
                (context.len() + k) as u64
            } else {
                0
            };
            let token = fake::next(&history, sampling, position);
            self.out.push(token);
            history.push(token);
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

/// Copy windows the target verified (no held drafts, host tokens), before and
/// from the window position `split` (`lone_copy_price_test.zig:87`).
struct Watch {
    split: u64,
    windows: [u64; 2],
    copies: [u64; 2],
    copy_rows: u64,
    shared: [u64; 3],
    first: Option<usize>,
}

impl Default for Watch {
    fn default() -> Watch {
        Watch {
            split: u64::MAX,
            windows: [0; 2],
            copies: [0; 2],
            copy_rows: 0,
            shared: [0; 3],
            first: None,
        }
    }
}

fn attach_watch(cell: &Rc<RefCell<Fake>>, watch: &Arc<Mutex<Watch>>) {
    let w = watch.clone();
    cell.borrow_mut().verify_windows_hook = Some(Box::new(move |ws: &[Window<'_>]| {
        let mut st = w.lock().unwrap();
        for win in ws {
            let late = usize::from(win.positions[0] >= st.split);
            st.windows[late] += 1;
            if ws.len() > 1 {
                st.shared[0] += 1;
            }
            if win.held > 0 || win.tokens.is_empty() {
                continue;
            }
            if st.first.is_none() {
                st.first = Some(win.tokens.len());
            }
            st.copies[late] += 1;
            st.copy_rows += win.tokens.len() as u64;
            if ws.len() > 1 {
                st.shared[1] += 1;
                st.shared[2] += win.tokens.len() as u64;
            }
        }
    }));
}

/// What one run leaves (`lone_copy_price_test.zig:118`).
struct Run {
    tokens: Vec<Vec<u32>>,
    lens: Vec<usize>,
    rounds: u64,
    drafted: u64,
    accepted: u64,
    windows: [u64; 2],
    copies: [u64; 2],
    copy_rows: u64,
    shared: [u64; 3],
}

fn run_split(
    m: Model<'_>,
    times: [f64; 2],
    copier: Option<Copier>,
    streams: usize,
    max_new: u32,
    split: u64,
) -> Run {
    let cfg = Config::new(&m, 16, 15).unwrap();
    let target = Rc::new(RefCell::new(Fake::new()));
    let watch = Arc::new(Mutex::new(Watch {
        split,
        ..Watch::default()
    }));
    attach_watch(&target, &watch);
    let mut backend = SharedBackend(target.clone());
    let mut clock = TestClock::new(target.clone(), times);
    let mut e = Engine::init(&cfg, &mut backend, &mut clock);
    let has_copier = copier.is_some();
    let template = copier.unwrap_or_else(Copier::new);
    let mut ss: Vec<Box<Stream<'_>>> = Vec::new();
    for i in 0..streams {
        let id = IDS[i];
        let prompt = PROMPTS[i];
        let proposer = if has_copier {
            Some(Box::new(template.clone()) as Box<dyn Proposer + '_>)
        } else {
            None
        };
        let spec = Spec {
            id,
            prompt,
            max_new,
            drafts: has_copier,
            proposer,
            ..Spec::new(id, prompt, max_new)
        };
        ss.push(Box::new(Stream::init(spec)));
    }
    for s in ss.iter_mut() {
        unsafe { e.add_stream(&mut **s) }.unwrap();
    }
    let mut steps = 0usize;
    while e.active_count() > 0 {
        e.step().unwrap();
        steps += 1;
        assert!(steps < 100_000, "run did not finish");
    }
    let w = watch.lock().unwrap();
    let mut out = Run {
        tokens: Vec::new(),
        lens: Vec::new(),
        rounds: 0,
        drafted: 0,
        accepted: 0,
        windows: w.windows,
        copies: w.copies,
        copy_rows: w.copy_rows,
        shared: w.shared,
    };
    for s in &ss {
        out.lens.push(s.emitted().len());
        out.tokens.push(s.emitted().to_vec());
        out.rounds += s.rounds;
        out.drafted += s.drafted;
        out.accepted += s.accepted;
    }
    out
}

fn run(m: Model<'_>, times: [f64; 2], copier: Option<Copier>, streams: usize, max_new: u32) -> Run {
    run_split(m, times, copier, streams, max_new, u64::MAX)
}

fn expect_plain(m: Model<'_>, times: [f64; 2], got: &Run, streams: usize, max_new: u32) {
    let plain = run(m, times, None, streams, max_new);
    for i in 0..streams {
        assert_eq!(
            &plain.tokens[i][..plain.lens[i]],
            &got.tokens[i][..got.lens[i]]
        );
    }
}

fn digest(got: &Run) -> [u64; 5] {
    [
        got.rounds,
        got.drafted,
        got.accepted,
        got.copies[0] + got.copies[1],
        got.copy_rows,
    ]
}

/// Values from main e7e24243d, before lone copies were priced; re-pinned where
/// the depth margin holds a depth (#3468) (`lone_copy_price_test.zig:211`).
fn pinned(expected: [u64; 5], got: &Run) {
    assert_eq!(expected, digest(got));
}

/// Upstream: `lone_copy_price_test.zig:170` test "copies that lose at a long
/// context are priced off, the head drafts, the reply as plain decode".
#[test]
fn copies_that_lose_at_a_long_context_are_priced_off_the_head_drafts_the_reply_as_plain_decode() {
    let startup = startup();
    let got = run(
        hip(true, &startup),
        LONG_CONTEXT,
        Some(Copier::new()),
        1,
        96,
    );
    expect_plain(hip(true, &startup), LONG_CONTEXT, &got, 1, 96);
    assert!(got.copy_rows < got.lens[0] as u64);
    assert!(got.drafted - got.copy_rows > got.lens[0] as u64 / 2);
}

/// Upstream: `lone_copy_price_test.zig:177` test "a copies-only stream times
/// its rounds and prices its copies off the same way".
#[test]
fn a_copies_only_stream_times_its_rounds_and_prices_its_copies_off_the_same_way() {
    let startup = startup();
    let got = run(
        hip(false, &startup),
        LONG_CONTEXT,
        Some(Copier::new()),
        1,
        96,
    );
    expect_plain(hip(false, &startup), LONG_CONTEXT, &got, 1, 96);
    assert!(got.copy_rows < got.lens[0] as u64);
    assert!(got.copies[0] * 4 < got.windows[0]);
}

/// Upstream: `lone_copy_price_test.zig:184` test "copies priced off come back
/// after a backoff once they land".
#[test]
fn copies_priced_off_come_back_after_a_backoff_once_they_land() {
    let startup = startup();
    let land_from = PROMPTS[0].len() + 40;
    for head in [true, false] {
        let mut copier = Copier::new();
        copier.land_from = land_from;
        let got = run_split(
            hip(head, &startup),
            SHORT_CONTEXT,
            Some(copier),
            1,
            144,
            land_from as u64,
        );
        expect_plain(hip(head, &startup), SHORT_CONTEXT, &got, 1, 144);
        assert!(got.windows[0] >= got.copies[0] + 8);
        assert!(got.windows[1] * 6 < got.lens[0] as u64 - 40);
    }
}

/// Upstream: `lone_copy_price_test.zig:196` test "at a short context copies
/// that land stay whole".
#[test]
fn at_a_short_context_copies_that_land_stay_whole() {
    let startup = startup();
    for head in [true, false] {
        let mut copier = Copier::new();
        copier.land_from = 0;
        let got = run(hip(head, &startup), SHORT_CONTEXT, Some(copier), 1, 96);
        expect_plain(hip(head, &startup), SHORT_CONTEXT, &got, 1, 96);
        assert!(got.rounds * 8 < got.lens[0] as u64);
        assert!(got.copy_rows + 15 >= 15 * (got.copies[0] + got.copies[1]));
    }
}

/// Upstream: `lone_copy_price_test.zig:215` test "head windows without a copy
/// proposed keep main's depths".
#[test]
fn head_windows_without_a_copy_proposed_keep_mains_depths() {
    let startup = startup();
    let mut silent = hip(true, &startup);
    silent.copy_drafts = false;
    pinned(
        [40, 84, 55, 0, 0],
        &run(silent, LONG_CONTEXT, Some(Copier::new()), 1, 96),
    );
    pinned(
        [39, 139, 56, 0, 0],
        &run(silent, SHORT_CONTEXT, Some(Copier::new()), 1, 96),
    );
}

/// Upstream: `lone_copy_price_test.zig:222` test "root copies and GLM's own
/// copy rates stay as on main".
#[test]
fn root_copies_and_glms_own_copy_rates_stay_as_on_main() {
    let startup = startup();
    let mut root = hip(true, &startup);
    root.root_copies = true;
    pinned(
        [52, 423, 43, 26, 366],
        &run(root, LONG_CONTEXT, Some(Copier::new()), 1, 96),
    );
    let mut glm = root;
    glm.context_copies = true;
    glm.own_copy_rates = true;
    glm.copy_match = 4;
    let mut copier = Copier::new();
    copier.land_from = PROMPTS[0].len() + 40;
    pinned(
        [28, 255, 67, 16, 229],
        &run(glm, LONG_CONTEXT, Some(copier), 1, 96),
    );
}

/// Upstream: `lone_copy_price_test.zig:233` test "context copies on a lone head
/// window stay as on main".
#[test]
fn context_copies_on_a_lone_head_window_stay_as_on_main() {
    let startup = startup();
    let mut context = hip(true, &startup);
    context.context_copies = true;
    let mut copier = Copier::new();
    copier.land_from = PROMPTS[0].len() + 40;
    pinned(
        [38, 562, 57, 38, 562],
        &run(context, LONG_CONTEXT, Some(copier), 1, 96),
    );
}

/// Upstream: `lone_copy_price_test.zig:239` test "shared rounds' copies stay as
/// on main (the streams' lone rounds after one ends excluded)".
#[test]
fn shared_rounds_copies_stay_as_on_main() {
    let startup = startup();
    for (head, expected) in [(true, [124u64, 118, 372]), (false, [126, 118, 372])] {
        let got = run(
            hip(head, &startup),
            LONG_CONTEXT,
            Some(Copier::new()),
            2,
            64,
        );
        assert_eq!(expected, got.shared);
    }
}

/// Upstream: `lone_copy_price_test.zig:273` test "a head without plain_guard
/// prices copies against its own rounds, not the load-time forward".
#[test]
fn a_head_without_plain_guard_prices_copies_against_its_own_rounds() {
    let startup = startup();
    let mut m = hip(true, &startup);
    m.plain_guard = false;
    let mut copier = Copier::new();
    copier.land_from = 0;
    let got = run(m, LONG_CONTEXT, Some(copier), 1, 96);
    expect_plain(m, LONG_CONTEXT, &got, 1, 96);
    assert!(got.rounds * 8 < got.lens[0] as u64);
}

/// A request's reply, its first copy window's rows, and its copy windows and
/// rows (`lone_copy_price_test.zig:327`).
#[derive(Default)]
struct Request {
    tokens: Vec<u32>,
    len: usize,
    first: Option<usize>,
    copies: u64,
    copy_rows: u64,
}

/// A request `serve_price` sends: its prompt, the tokens its copier stays quiet
/// for, its reply's length and its round times (`lone_copy_price_test.zig:333`).
struct PriceAsk<'a> {
    prompt: &'a [u32],
    quiet: usize,
    max_new: u32,
    times: [f64; 2],
    drafts: bool,
}

/// One engine serving `asks` as lone requests one after another, each with its
/// own copier and clock (`lone_copy_price_test.zig:337`).
fn serve_price(
    m: Model<'_>,
    asks: &[PriceAsk<'_>],
    log_out: Option<&mut Vec<String>>,
) -> Vec<Request> {
    let cfg = Config::new(&m, 16, 15).unwrap();
    let target = Rc::new(RefCell::new(Fake::new()));
    let watch = Arc::new(Mutex::new(Watch::default()));
    attach_watch(&target, &watch);
    let mut backend = SharedBackend(target.clone());
    let times = Rc::new(Cell::new(asks[0].times));
    let mut clock = TestClock {
        target: target.clone(),
        times: times.clone(),
        draft_ms: 0.0,
        drafts_at: 0,
    };
    let mut e = Engine::init(&cfg, &mut backend, &mut clock);
    let trail = log_out.is_some();
    if trail {
        e.log = Some(tensorfold_lanes::events::Log::new());
    }
    let mut out = Vec::new();
    for (i, ask) in asks.iter().enumerate() {
        times.set(ask.times);
        {
            let mut w = watch.lock().unwrap();
            w.copies = [0; 2];
            w.copy_rows = 0;
            w.first = None;
        }
        let id = IDS[i];
        let proposer = Box::new(Copier {
            out: Vec::new(),
            sampling: None,
            land_from: 0,
            quiet_until: ask.prompt.len() + ask.quiet,
        });
        let spec = Spec {
            id,
            prompt: ask.prompt,
            max_new: ask.max_new,
            drafts: ask.drafts,
            proposer: if ask.drafts { Some(proposer) } else { None },
            ..Spec::new(id, ask.prompt, ask.max_new)
        };
        let mut s = Box::new(Stream::init(spec));
        unsafe { e.add_stream(&mut *s) }.unwrap();
        let mut steps = 0usize;
        while e.active_count() > 0 {
            e.step().unwrap();
            steps += 1;
            assert!(steps < 100_000, "request did not finish");
        }
        let (first, copies, copy_rows) = {
            let w = watch.lock().unwrap();
            (w.first, w.copies[0] + w.copies[1], w.copy_rows)
        };
        let tokens = s.emitted().to_vec();
        out.push(Request {
            len: tokens.len(),
            tokens,
            first,
            copies,
            copy_rows,
        });
    }
    if let (Some(lines), Some(log)) = (log_out, e.log.take()) {
        for i in 0..log.len() {
            lines.push(log.line(i));
        }
    }
    out
}

/// `out.len()` requests of `prompts` in order on one engine, each copier quiet
/// for its first `quiet` tokens (`lone_copy_price_test.zig:352`).
fn sequential(
    m: Model<'_>,
    times: [f64; 2],
    quiet: usize,
    out_len: usize,
    max_new: u32,
) -> Vec<Request> {
    let asks: Vec<PriceAsk<'_>> = PROMPTS[..out_len]
        .iter()
        .map(|p| PriceAsk {
            prompt: p,
            quiet,
            max_new,
            times,
            drafts: true,
        })
        .collect();
    serve_price(m, &asks, None)
}

/// Upstream: `lone_copy_price_test.zig:359` test "a request's first copies are
/// priced from the copy rounds the request before it timed".
#[test]
fn a_requests_first_copies_are_priced_from_the_copy_rounds_the_request_before_it_timed() {
    let startup = startup();
    for head in [false, true] {
        let got = sequential(hip(head, &startup), SHORT_CONTEXT, 4, 2, 64);
        let plain = run(hip(head, &startup), SHORT_CONTEXT, None, 2, 64);
        for (i, r) in got.iter().enumerate() {
            assert_eq!(&plain.tokens[i][..plain.lens[i]], &r.tokens[..r.len]);
        }
        assert_eq!(got[1].first, Some(15));
        if !head {
            assert!(got[0].first.unwrap() < 15);
        }
    }
}

/// Upstream: `lone_copy_price_test.zig:418` test "engines that leave copies
/// unpriced decide two requests in a row as before".
#[test]
fn engines_that_leave_copies_unpriced_decide_two_requests_in_a_row_as_before() {
    let startup = startup();
    let mut tile = hip(true, &startup);
    tile.lone_cost_tile = 2;
    let mut head = hip(true, &startup);
    head.copy_guard = false;
    let mut copies = hip(false, &startup);
    copies.copy_guard = false;
    let cases = [
        (tile, (14952552964951112534u64, 75usize)),
        (head, (2990995193398607308, 69)),
        (copies, (14652143946053147409, 62)),
    ];
    for (m, expected) in cases {
        let asks: Vec<PriceAsk<'_>> = PROMPTS[..2]
            .iter()
            .map(|p| PriceAsk {
                prompt: p,
                quiet: 4,
                max_new: 64,
                times: SHORT_CONTEXT,
                drafts: true,
            })
            .collect();
        let mut lines = Vec::new();
        let _ = serve_price(m, &asks, Some(&mut lines));
        let mut h = Wyhash::init(0);
        for line in &lines {
            h.update(line.as_bytes());
            h.update(b"\n");
        }
        let got = (h.final_(), lines.len());
        assert_eq!(got, expected);
    }
}

/// Upstream: `lone_copy_price_test.zig:442` test "a request reads the copy
/// prices of the one before that started in its band, not a short warm-up's".
#[test]
fn a_request_reads_the_copy_prices_of_the_one_before_that_started_in_its_band() {
    let startup = startup();
    let long: Vec<u32> = (0..8150)
        .map(|i| (i % fake::VOCAB as usize) as u32)
        .collect();
    for head in [false, true] {
        let mut asks = vec![
            PriceAsk {
                prompt: PROMPTS[0],
                quiet: 2,
                max_new: 8,
                times: LONG_CONTEXT,
                drafts: true,
            },
            PriceAsk {
                prompt: &long,
                quiet: 4,
                max_new: 64,
                times: SHORT_CONTEXT,
                drafts: true,
            },
            PriceAsk {
                prompt: &long,
                quiet: 4,
                max_new: 64,
                times: SHORT_CONTEXT,
                drafts: true,
            },
        ];
        let got = serve_price(hip(head, &startup), &asks, None);
        assert_eq!(got[0].copies, 1);
        let alone = serve_price(hip(head, &startup), &asks[1..], None);
        for ask in asks.iter_mut() {
            ask.drafts = false;
        }
        let plain = serve_price(hip(head, &startup), &asks, None);
        for (r, p) in got.iter().zip(plain.iter()) {
            assert_eq!(&p.tokens[..p.len], &r.tokens[..r.len]);
        }
        for (r, x) in got[1..].iter().zip(alone.iter()) {
            let expected = [x.first.unwrap_or(0) as u64, x.copies, x.copy_rows];
            let actual = [r.first.unwrap_or(0) as u64, r.copies, r.copy_rows];
            assert_eq!(expected, actual);
        }
        assert_eq!(got[2].first, Some(15));
    }
}

/// Upstream: `lone_copy_price_test.zig:469` test "a head stream's copy rounds
/// are timed by their verify, without the head's next drafting".
#[test]
fn a_head_streams_copy_rounds_are_timed_by_their_verify_without_the_heads_next_drafting() {
    let startup = startup();
    let cfg = Config::new(&hip(true, &startup), 16, 15).unwrap();
    let target = Rc::new(RefCell::new(Fake::new()));
    let mut backend = SharedBackend(target.clone());
    let times = Rc::new(Cell::new(SHORT_CONTEXT));
    let mut clock = TestClock {
        target: target.clone(),
        times: times.clone(),
        draft_ms: 30.0,
        drafts_at: 0,
    };
    let mut e = Engine::init(&cfg, &mut backend, &mut clock);
    let id = "a";
    let proposer = Copier {
        out: Vec::new(),
        sampling: None,
        land_from: 0,
        quiet_until: PROMPTS[0].len() + 4,
    };
    let spec = Spec {
        id,
        prompt: PROMPTS[0],
        max_new: 64,
        proposer: Some(Box::new(proposer)),
        ..Spec::new(id, PROMPTS[0], 64)
    };
    let mut s = Box::new(Stream::init(spec));
    unsafe { e.add_stream(&mut *s) }.unwrap();
    let mut steps = 0usize;
    while e.active_count() > 0 {
        e.step().unwrap();
        steps += 1;
        assert!(steps < 100_000, "stream did not finish");
    }
    let kept_ms = e.lone_kept[0][lone_costs::band(PROMPTS[0].len())]
        .as_ref()
        .expect("something kept")
        .copy_ms
        .get(15);
    assert_eq!(kept_ms, Some(SHORT_CONTEXT[0] + SHORT_CONTEXT[1] * 16.0));
    drop(e);
    assert!(target.borrow().drafts_calls > 0);
}

/// Upstream: `lone_copy_price_test.zig:495` test "a request's first copy is
/// priced at the landing rate the requests before it saw".
#[test]
fn a_requests_first_copy_is_priced_at_the_landing_rate_the_requests_before_it_saw() {
    let startup = startup();
    let dense = dense();
    let mut m = hip(false, &startup);
    m.window_costs = &dense;
    let mut asks = vec![
        PriceAsk {
            prompt: PROMPTS[0],
            quiet: 0,
            max_new: 64,
            times: [65.0, 11.6],
            drafts: true,
        },
        PriceAsk {
            prompt: PROMPTS[1],
            quiet: 0,
            max_new: 64,
            times: [65.0, 11.6],
            drafts: true,
        },
    ];
    let got = serve_price(m, &asks, None);
    for ask in asks.iter_mut() {
        ask.drafts = false;
    }
    let plain = serve_price(m, &asks, None);
    for (r, p) in got.iter().zip(plain.iter()) {
        assert_eq!(&p.tokens[..p.len], &r.tokens[..r.len]);
    }
    assert!(got[0].first.unwrap() < 15);
    assert_eq!(got[1].first, Some(15));
}

/// The wrapped head's clock: verify-only time plus 30 ms for each hold
/// (`lone_copy_price_test.zig:505`).
struct WrappedClock {
    target: Rc<RefCell<Fake>>,
    head: Rc<RefCell<FakeDrafter>>,
    before: u32,
}

impl Clock for WrappedClock {
    fn start(&mut self) {
        self.before = self.head.borrow().holds;
    }

    fn elapsed_ms(&mut self, _: Mark) -> f64 {
        let rows = self.target.borrow().last_rows;
        let holds = self.head.borrow().holds - self.before;
        SHORT_CONTEXT[0] + SHORT_CONTEXT[1] * rows as f64 + 30.0 * holds as f64
    }
}

/// Upstream: `lone_copy_price_test.zig:531` test "an actual external drafter
/// keeps verify-only copy prices before its next hold".
#[test]
fn an_actual_external_drafter_keeps_verify_only_copy_prices_before_its_next_hold() {
    let startup = startup();
    let target = Rc::new(RefCell::new(Fake::new()));
    let head = Shared::new(FakeDrafter::default());
    let head_cell = head.inner();
    let mut wrapped =
        Drafted::init(Box::new(SharedBackend(target.clone())), Box::new(head)).unwrap();
    let model = wrapped.facts(hip(false, &startup));
    let cfg = Config::new(&model, 16, 15).unwrap();
    assert!(cfg.copy_guard && cfg.family_mtp);
    let mut clock = WrappedClock {
        target: target.clone(),
        head: head_cell.clone(),
        before: 0,
    };
    let mut e = Engine::init(&cfg, &mut wrapped, &mut clock);
    let id = "wrapped-price";
    let proposer = Copier {
        out: Vec::new(),
        sampling: None,
        land_from: 0,
        quiet_until: PROMPTS[0].len() + 4,
    };
    let spec = Spec {
        id,
        prompt: PROMPTS[0],
        max_new: 64,
        proposer: Some(Box::new(proposer)),
        ..Spec::new(id, PROMPTS[0], 64)
    };
    let mut s = Box::new(Stream::init(spec));
    unsafe { e.add_stream(&mut *s) }.unwrap();
    let mut steps = 0usize;
    while e.active_count() > 0 {
        e.step().unwrap();
        steps += 1;
        assert!(steps < 100_000, "stream did not finish");
    }
    assert!(head_cell.borrow().holds > 0 && head_cell.borrow().helds > 0);
    let kept_ms = e.lone_kept[0][lone_costs::band(PROMPTS[0].len())]
        .as_ref()
        .expect("something kept")
        .copy_ms
        .get(15);
    assert_eq!(kept_ms, Some(SHORT_CONTEXT[0] + SHORT_CONTEXT[1] * 16.0));
    let mut history = PROMPTS[0].to_vec();
    for &token in s.emitted() {
        assert_eq!(fake::next(&history, None, history.len() as u64), token);
        history.push(token);
    }
}

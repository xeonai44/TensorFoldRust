//! The order a lane host fills waiting prompts in: foreground first, then the
//! shortest (lane_host_fill.zig). The shared fill queue that multiplexes
//! prompt steps across rounds is deferred in the port; the ordering, remaining
//! work, bounded aging and share arithmetic are upstream's.

use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::fake::Fake;
use crate::lane_host::{Job, LaneHost};
use crate::lane_host_fill::{self as fill, Share};
use crate::stream::{Spec, Stream};
use std::sync::Arc;
use std::sync::Mutex;
use tensorfold_engine::{Info, Request};

fn core_with(
    model: Model<'static>,
    max_rows: u32,
    max_draft: u32,
    setup: impl FnOnce(&mut Fake),
) -> (crate::engine::Engine<'static>, *mut Fake) {
    let cfg: &'static Config = Box::leak(Box::new(
        Config::new(&model, max_rows, max_draft).expect("the test config"),
    ));
    let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    setup(fake);
    let fake_ptr: *mut Fake = fake;
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    (crate::engine::Engine::init(cfg, fake, clock), fake_ptr)
}

fn prompt(tokens: &[u32]) -> &'static [u32] {
    Box::leak(tokens.to_vec().into_boxed_slice())
}

fn job(
    h: &LaneHost,
    id: u64,
    request: Box<Request<'static>>,
    cached: u32,
    progress: u32,
    began: bool,
) -> Arc<Mutex<Job>> {
    let prompt: &'static [u32] = Box::leak(request.prompt.to_vec().into_boxed_slice());
    let req = Box::new(Request {
        prompt,
        max_tokens: request.max_tokens,
        background: request.background,
        ..Request::default()
    });
    let stream = Box::new(Stream::init(Spec::new("fill", prompt, request.max_tokens)));
    let j = h.test_job_with_stream(id, req, stream);
    {
        let mut g = j.lock().unwrap();
        g.fill_began = began;
        if let Some(s) = g.stream.as_mut() {
            s.cached = cached;
            s.fill_at
                .store(progress, std::sync::atomic::Ordering::Relaxed);
        }
    }
    j
}

/// Upstream: `lane_host_fill.zig:325  test "a share of 0.5 owes the decoders a step's time; 1 owes nothing; rounds pay it down"`.
#[test]
fn a_share_of_0_5_owes_the_decoders_a_step_s_time_1_owes_nothing_rounds_pay_it_down() {
    let mut s = Share {
        p: 0.5,
        ..Share::default()
    };
    s.stepped(1000, true);
    assert_eq!(s.debt_ns, 1000);
    s.stepped(1000, false);
    assert_eq!(s.debt_ns, 1000);
    s.rounded(400);
    s.rounded(800);
    assert_eq!(s.debt_ns, 0);
    let mut one = Share::default();
    one.stepped(1000, true);
    assert_eq!(one.debt_ns, 0);
    let mut q = Share {
        p: 0.25,
        ..Share::default()
    };
    q.stepped(1000, true);
    assert_eq!(q.debt_ns, 3000);
}

/// Upstream: `lane_host_fill.zig:342  test "a share below the floor, NaN and inf fall back to 1; the floor and 1 stand"`.
#[test]
fn a_share_below_the_floor_nan_and_inf_fall_back_to_1_the_floor_and_1_stand() {
    for text in ["1e-12", "0.0099", "0", "-0.5", "nan", "inf", "-inf", "2", "x", ""] {
        assert_eq!(Share::from_text(text).p, 1.0, "{text:?}");
    }
    assert_eq!(Share::from_text("0.01").p, 0.01);
    assert_eq!(Share::from_text("1").p, 1.0);
}

/// Upstream: `lane_host_fill.zig:348  test "prefill service: TENSORFOLD_PREFILL_BUDGET is whole rows; unset, 0 or anything else is none, main's order"`.
#[test]
fn prefill_service_tensorfold_prefill_budget_is_whole_rows_unset_0_or_anything_else_is_none_mains_order() {
    for text in ["", "0", "x", "-512", "+512", "5e2", "4294967296"] {
        assert_eq!(Share::budget(text), 0, "{text:?}");
    }
    assert_eq!(Share::budget("512"), 512);
    assert_eq!(Share::budget(" 1\t"), 1);
    assert_eq!(Share::default().rows, 0);
}

/// Upstream: `lane_host_fill.zig:355  test "a step's debt saturates instead of overflowing"`.
#[test]
fn a_step_s_debt_saturates_instead_of_overflowing() {
    let mut s = Share {
        p: Share::MIN_SHARE,
        ..Share::default()
    };
    s.stepped(i64::MAX, true);
    assert!(s.debt_ns > 0);
    s.stepped(i64::MAX, true);
    assert_eq!(s.debt_ns, i64::MAX);
    s.rounded(1000);
    assert!(s.debt_ns < i64::MAX);
}

/// Upstream: `lane_host_fill.zig:504  test "prefill service: policy text and rows; unset or unknown is the default order, TOKENS clamped"`.
#[test]
fn prefill_service_policy_text_and_rows_unset_or_unknown_is_the_default_order_tokens_clamped() {
    for text in ["", "stock", "FCFS", "lifo", "batched", "x"] {
        assert_eq!(fill::Policy::Stock, Share::policy_of(text), "{text:?}");
    }
    assert_eq!(fill::Policy::Fcfs, Share::policy_of("fcfs"));
    assert_eq!(fill::Policy::Fcfs, Share::policy_of(" fcfs\t"));
    assert_eq!(fill::Policy::Stock, Share::default().policy);
    assert_eq!(2048, Share::default().tokens);
    for text in ["", "0", "x", "-1", "4294967296"] {
        assert_eq!(2048, Share::tokens_of(text), "{text:?}");
    }
    for n in [2048u32, 4096, 8192, 16384] {
        assert_eq!(n, Share::tokens_of(&n.to_string()));
    }
    for text in ["1", "63"] {
        assert_eq!(64, Share::tokens_of(text));
    }
    assert_eq!(1000, Share::tokens_of("1000"));
    assert_eq!(8193, Share::tokens_of("8193"));
    assert_eq!(16384, Share::tokens_of("16384"));
    assert_eq!(16384, Share::tokens_of("16385"));
    assert_eq!(16384, Share::tokens_of("65536"));
}

/// Upstream: `lane_host_fill_progress_test.zig:29  test "prefill remaining: progress reports cached floors and stale cursors preserve stable priority"`.
#[test]
fn prefill_remaining_progress_reports_cached_floors_and_stale_cursors_preserve_stable_priority() {
    let (core, fake) = core_with(Model::default(), 1, 0, |f| {
        f.stepped();
    });
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() });
    let tokens = [3u32; 32];
    let long = prompt(&tokens);
    let short = prompt(&tokens[..16]);
    // (cached, progress, began, reports, winner)
    for (cached, progress, began, reports, winner) in [
        (0u32, 28u32, true, true, 0usize),
        (0, 28, true, false, 1),
        (0, 28, false, true, 1),
        (30, 2, true, true, 0),
        (30, 0, true, false, 0),
        (0, 100, true, true, 0),
        (0, 16, true, true, 0),
    ] {
        // SAFETY: the leaked fake is the core's backend; no engine thread runs.
        unsafe {
            (*fake).reports_fill = reports;
        }
        let first = job(
            &host,
            1,
            Box::new(Request {
                prompt: long,
                max_tokens: 1,
                ..Request::default()
            }),
            cached,
            progress,
            began,
        );
        let second = job(
            &host,
            2,
            Box::new(Request {
                prompt: short,
                max_tokens: 1,
                ..Request::default()
            }),
            0,
            0,
            false,
        );
        {
            let mut shared = host.lock();
            shared.filling.clear();
            shared.filling.push(Arc::clone(&first));
            shared.filling.push(Arc::clone(&second));
        }
        assert_eq!(Some(winner), fill::next(&host), "{cached}/{progress}/{began}");
        assert_eq!(if winner == 0 { 0 } else { 1 }, first.lock().unwrap().fill_wait);
        assert_eq!(if winner == 1 { 0 } else { 1 }, second.lock().unwrap().fill_wait);
    }
}

/// Upstream: `lane_host_fill_progress_test.zig:75  test "prefill remaining: an unstarted resumed turn is ranked by its uncached tail"`.
#[test]
fn prefill_remaining_an_unstarted_resumed_turn_is_ranked_by_its_uncached_tail() {
    let (core, _fake) = core_with(Model::default(), 1, 0, |f| {
        f.stepped();
    });
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() });
    let tokens = [3u32; 32];
    let long = prompt(&tokens);
    let short = prompt(&tokens[..16]);
    let first = job(
        &host,
        1,
        Box::new(Request {
            prompt: long,
            max_tokens: 1,
            ..Request::default()
        }),
        0,
        0,
        false,
    );
    {
        let mut g = first.lock().unwrap();
        if let Some(s) = g.stream.as_mut() {
            s.reuse.at = 30;
        }
    }
    let second = job(
        &host,
        2,
        Box::new(Request {
            prompt: short,
            max_tokens: 1,
            ..Request::default()
        }),
        0,
        0,
        false,
    );
    {
        let mut shared = host.lock();
        shared.filling.clear();
        shared.filling.push(Arc::clone(&first));
        shared.filling.push(Arc::clone(&second));
    }
    assert_eq!(Some(0), fill::next(&host));
    {
        let mut g = first.lock().unwrap();
        if let Some(s) = g.stream.as_mut() {
            s.reuse_failed = true;
        }
    }
    {
        let mut shared = host.lock();
        shared.filling.clear();
        shared.filling.push(Arc::clone(&first));
        shared.filling.push(Arc::clone(&second));
    }
    assert_eq!(Some(1), fill::next(&host));
}

/// Upstream: `lane_host_fill_progress_test.zig:99  test "prefill remaining: foreground preference yields to aging and keeps equal-age ties stable"`.
#[test]
fn prefill_remaining_foreground_preference_yields_to_aging_and_keeps_equal_age_ties_stable() {
    let (core, _fake) = core_with(Model::default(), 1, 0, |f| {
        f.stepped();
    });
    let host = LaneHost::new(core, Info { lanes: 3, ..Info::default() });
    let tokens = [3u32; 32];
    let long = prompt(&tokens);
    let short = prompt(&tokens[..16]);
    let first = job(
        &host,
        1,
        Box::new(Request {
            prompt: long,
            max_tokens: 1,
            background: true,
            ..Request::default()
        }),
        0,
        31,
        true,
    );
    let second = job(
        &host,
        2,
        Box::new(Request {
            prompt: short,
            max_tokens: 1,
            ..Request::default()
        }),
        0,
        0,
        true,
    );
    let third = job(
        &host,
        3,
        Box::new(Request {
            prompt: long,
            max_tokens: 1,
            background: true,
            ..Request::default()
        }),
        0,
        0,
        false,
    );
    {
        let mut shared = host.lock();
        shared.filling.push(Arc::clone(&first));
        shared.filling.push(Arc::clone(&second));
        shared.filling.push(Arc::clone(&third));
    }
    assert_eq!(Some(1), fill::next(&host));
    first.lock().unwrap().fill_wait = fill::PREFERENCE_ROUNDS;
    third.lock().unwrap().fill_wait = fill::PREFERENCE_ROUNDS;
    assert_eq!(Some(0), fill::next(&host));
    assert_eq!(Some(2), fill::next(&host));
    let mut served = false;
    for _ in 0..fill::PREFERENCE_ROUNDS + 3 {
        if fill::next(&host) == Some(0) {
            served = true;
            break;
        }
    }
    assert!(served);
}

/// Upstream: `lane_host_fill_aging_test.zig:19  test "fill aging: every admitted fill gets chunks within a fixed round bound under steady short arrivals"`.
#[test]
fn fill_aging_every_admitted_fill_gets_chunks_within_a_fixed_round_bound_under_steady_short_arrivals() {
    let tokens = [7u32; 1024];
    for n in [2usize, 3, 8] {
        for slow in [1usize, n - 1] {
            for background in [false, true] {
                let (core, _fake) = core_with(Model::default(), 1, 0, |_| {});
                let host = LaneHost::new(
                    core,
                    Info {
                        lanes: n as u32,
                        ..Info::default()
                    },
                );
                let long = prompt(&tokens);
                let short = prompt(&[1]);
                let mut jobs = Vec::new();
                for i in 0..n {
                    let req = if i < slow {
                        Box::new(Request {
                            prompt: long,
                            max_tokens: 1,
                            background,
                            ..Request::default()
                        })
                    } else {
                        Box::new(Request {
                            prompt: short,
                            max_tokens: 1,
                            ..Request::default()
                        })
                    };
                    jobs.push(job(&host, i as u64 + 1, req, 0, 0, false));
                }
                host.lock().filling = jobs.clone();
                let bound = 8 + n;
                let mut last = [0usize; 8];
                let mut chunks = [0usize; 8];
                for round in 1..=bound * 16 {
                    let at = fill::next(&host).expect("filling not empty");
                    if at < slow {
                        assert!(round - last[at] <= bound);
                        last[at] = round;
                        chunks[at] += 1;
                    } else {
                        jobs[at] = job(
                            &host,
                            at as u64 + 1,
                            Box::new(Request {
                                prompt: short,
                                max_tokens: 1,
                                ..Request::default()
                            }),
                            0,
                            0,
                            false,
                        );
                        {
                            let mut shared = host.lock();
                            shared.filling[at] = Arc::clone(&jobs[at]);
                        }
                    }
                    for &previous in &last[..slow] {
                        assert!(round - previous < bound);
                    }
                }
                for count in &chunks[..slow] {
                    assert!(*count >= 16, "{count}");
                }
            }
        }
    }
}

/// The engine's default arms the cap only past `Share::DEFAULT_ARM_ROWS`; the
/// flag's cap fires at any rows, with a chunk-invariant family only, and the
/// env alone never arms it (`lane_host_decode_share_test.zig:48`, `:126`, `:219`).
#[test]
fn the_chunk_cap_is_512_rows_beside_a_live_decoder_on_a_chunk_invariant_family_only() {
    let (core, fake) = core_with(
        Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
        |_| {},
    );
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() })
        .with_decode_shares(Some(0.1), None);
    let p = prompt(&[3, 1, 4, 1]);
    let stream: &'static mut Stream<'static> = Box::leak(Box::new(Stream::init(Spec::new(
        "d",
        p,
        8,
    ))));
    unsafe {
        host.core
            .lock()
            .unwrap()
            .add_stream(stream as *mut Stream<'static>)
            .unwrap();
    }
    let n = stream.prompt_len as u64;
    assert_eq!(512, fill::cap_rows(&host, n));
    assert_eq!(fill::DECODE_CAP_ROWS, fill::cap_rows(&host, n));
    stream.paused = true;
    assert_eq!(0, fill::cap_rows(&host, n)); // nothing decoding: the engine's own cut
    stream.paused = false;
    host.set_share(Share::default());
    assert_eq!(0, fill::cap_rows(&host, n)); // no share: whole chunks
    host.set_share(Share {
        p: 0.9,
        ..Share::default()
    });
    // SAFETY: the leaked fake is the core's backend; no engine thread runs.
    unsafe {
        (*fake).chunk_invariant = false; // a gated-off family ignores the hint entirely
    }
    assert_eq!(0, fill::cap_rows(&host, n));
    unsafe {
        (*fake).chunk_invariant = true;
    }
    assert_eq!(fill::DECODE_CAP_ROWS, fill::cap_rows(&host, n));
    host.core
        .lock()
        .unwrap()
        .backend
        .release(stream as *mut Stream<'static>);
}

/// The engine's default caps long prompts only, past the threshold; a flag's
/// shape arms any rows (`lane_host_decode_share_test.zig:126`).
#[test]
fn the_engine_s_default_caps_a_long_prompt_s_chunks_beside_a_live_decoder_never_a_short_one_s() {
    let (core, fake) = core_with(
        Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
        |_| {},
    );
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() })
        .with_decode_shares(None, Some(0.25));
    let p = prompt(&[3, 1, 4, 1]);
    let stream: &'static mut Stream<'static> = Box::leak(Box::new(Stream::init(Spec::new(
        "d",
        p,
        8,
    ))));
    unsafe {
        host.core
            .lock()
            .unwrap()
            .add_stream(stream as *mut Stream<'static>)
            .unwrap();
    }
    let long_rows = Share::DEFAULT_ARM_ROWS;
    assert_eq!(fill::DECODE_CAP_ROWS, fill::cap_rows(&host, long_rows));
    unsafe {
        (*fake).chunk_invariant = false;
    }
    assert_eq!(0, fill::cap_rows(&host, long_rows));
    unsafe {
        (*fake).chunk_invariant = true;
    }
    stream.paused = true;
    assert_eq!(0, fill::cap_rows(&host, long_rows)); // nothing decoding
    stream.paused = false;
    let short_rows = 4u64;
    assert_eq!(0, fill::cap_rows(&host, short_rows));
    let mut s = host.share();
    s.defaulted = false; // the flag's shape: the cap fires at any rows
    host.set_share(s);
    assert_eq!(fill::DECODE_CAP_ROWS, fill::cap_rows(&host, short_rows));
    let mut s = host.share();
    s.p = 1.0;
    host.set_share(s);
    assert_eq!(0, fill::cap_rows(&host, short_rows)); // p is 1: no cap
    host.core
        .lock()
        .unwrap()
        .backend
        .release(stream as *mut Stream<'static>);
}

/// An env share keeps its time-only meaning: it never caps chunks
/// (`lane_host_decode_share_test.zig:219`).
#[test]
fn an_env_share_keeps_its_time_only_meaning_it_never_caps_chunks() {
    let get = |name: &str| match name {
        "TENSORFOLD_PREFILL_SHARE" => Some("0.1".to_string()),
        _ => None,
    };
    let share = crate::lane_host_decode_share::resolved_with(None, None, &get);
    assert_eq!(0.1, share.p);
    let (core, _fake) = core_with(
        Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
        |_| {},
    );
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() });
    host.set_share(share);
    assert!(!host.decode_cap());
    assert_eq!(0, fill::cap_rows(&host, 4));
}

/// Paused streams are not decoders and owed debt dies with its decoders
/// (`lane_host_fill_aging_test.zig:11`).
#[test]
fn paused_streams_are_not_decoders_and_due_reads_the_host_s_share() {
    let (core, _fake) = core_with(
        Model {
            exact_width: 8,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
        |_| {},
    );
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() });
    host.set_share(Share {
        p: 0.5,
        debt_ns: 1000,
        ..Share::default()
    });
    assert!(fill::due(&host)); // nothing decoding
    let p = prompt(&[3, 1, 4, 1]);
    let stream: &'static mut Stream<'static> = Box::leak(Box::new(Stream::init(Spec::new(
        "s",
        p,
        8,
    ))));
    unsafe {
        host.core
            .lock()
            .unwrap()
            .add_stream(stream as *mut Stream<'static>)
            .unwrap();
    }
    assert_eq!(1, fill::runnable(&host));
    assert!(!fill::due(&host)); // a runnable decoder is owed the debt
    stream.paused = true;
    assert_eq!(0, fill::runnable(&host));
    assert!(fill::due(&host));
    stream.finished = true;
    assert_eq!(0, fill::runnable(&host));
    assert!(fill::due(&host));
    host.core
        .lock()
        .unwrap()
        .backend
        .release(stream as *mut Stream<'static>);
}

/// Upstream: `lane_host_fill.zig:365  test "prefill service: charge respects
/// restored floors, stale progress and terminal removal"`.
#[test]
fn prefill_service_charge_respects_restored_floors_stale_progress_and_terminal_removal() {
    use tensorfold_engine::Engine as _;
    let (core, fake) = core_with(
        Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
        |f| {
            f.prefill_chunks = 4;
            f.stepped();
        },
    );
    // SAFETY: the leaked fake is the core's backend; no engine thread runs.
    unsafe {
        (*fake).prefill_stream_hook = Some(Box::new(|s, chunk| {
            if chunk == 0 {
                // SAFETY: the hook receives the engine's live stream pointer.
                (*s).cached = 300;
            }
        }));
    }
    let host = Arc::new(LaneHost::new(core, Info { lanes: 1, ..Info::default() }));
    let prompt: &'static [u32] = prompt(&[3u32; 512]);
    let request = Box::new(Request {
        prompt,
        max_tokens: 1,
        drafts: false,
        ..Request::default()
    });
    host.submit(1, request, Box::new(Sink)).expect("the queue");
    assert!(crate::lane_host::admit_one(&host));
    host.lock().filling[0]
        .lock()
        .unwrap()
        .stream
        .as_ref()
        .unwrap()
        .fill_at
        .store(400, std::sync::atomic::Ordering::Relaxed);
    // The pre-begin cursor is ignored; restoration is conservatively charged.
    assert_eq!(300, fill::step(&host, 0));
    assert_eq!(u64::MAX, fill::step(&host, 0)); // cursor 256: under the floor
    // Newly reported rows 300..384, not the full remaining prompt.
    assert_eq!(84, fill::step(&host, 0));
    assert_eq!(128, fill::step(&host, 0)); // completion destroys the job after its last rows
    assert_eq!(0, host.lock().filling.len());
    // SAFETY: the leaked fake is the core's backend; no engine thread runs.
    assert_eq!(0, unsafe { &*fake }.lanes_count());

    struct Sink;
    impl tensorfold_engine::EventSink for Sink {
        fn event(&mut self, _: tensorfold_engine::Id, _: tensorfold_engine::Event<'_>) {}
    }
}

/// Upstream: `lane_host_fill.zig:404  test "prefill service: aged long
/// priority keeps the existing stable winner over foreground preference"`.
#[test]
fn prefill_service_aged_long_priority_keeps_the_existing_stable_winner_over_foreground_preference() {
    let (core, _fake) = core_with(
        Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
        |f| {
            f.prefill_chunks = 4;
            f.stepped();
        },
    );
    use tensorfold_engine::Engine as _;
    let host = Arc::new(LaneHost::new(core, Info { lanes: 4, ..Info::default() }));
    host.set_share(Share {
        rows: Share::SHORT_ROWS,
        ..Share::default()
    });
    let sink = || -> Box<dyn tensorfold_engine::EventSink + Send> { Box::new(Sink) };
    struct Sink;
    impl tensorfold_engine::EventSink for Sink {
        fn event(&mut self, _: tensorfold_engine::Id, _: tensorfold_engine::Event<'_>) {}
    }
    let decoder: &'static [u32] = prompt(&[3, 1, 4, 1]);
    host.submit(
        1,
        Box::new(Request {
            prompt: decoder,
            max_tokens: 16,
            drafts: false,
            ..Request::default()
        }),
        sink(),
    )
    .unwrap();
    assert!(crate::lane_host::admit_one(&host));
    for _ in 0..4 {
        let _ = fill::step(&host, 0);
    }
    assert_eq!(1, fill::runnable(&host));
    let big: &'static [u32] = prompt(&vec![3u32; 2048]);
    let first_req = Box::new(Request {
        prompt: prompt(&vec![3u32; 1024]),
        max_tokens: 8,
        background: true,
        ..Request::default()
    });
    let second_req = Box::new(Request {
        prompt: big,
        max_tokens: 8,
        ..Request::default()
    });
    let short_req = Box::new(Request {
        prompt: prompt(&vec![3u32; 512]),
        max_tokens: 8,
        ..Request::default()
    });
    for (id, req) in [(2u64, first_req), (3, second_req), (4, short_req)] {
        host.submit(id, req, sink()).unwrap();
        assert!(crate::lane_host::admit_one(&host));
    }
    let (a, b) = {
        let shared = host.lock();
        (Arc::clone(&shared.filling[0]), Arc::clone(&shared.filling[1]))
    };
    a.lock().unwrap().fill_wait = fill::PREFERENCE_ROUNDS;
    b.lock().unwrap().fill_wait = fill::PREFERENCE_ROUNDS;
    fill::run(&host);
    assert_eq!(
        256,
        a.lock()
            .unwrap()
            .stream
            .as_ref()
            .unwrap()
            .fill_at
            .load(std::sync::atomic::Ordering::Relaxed)
    );
    assert_eq!(
        0,
        b.lock()
            .unwrap()
            .stream
            .as_ref()
            .unwrap()
            .fill_at
            .load(std::sync::atomic::Ordering::Relaxed)
    );
    fill::run(&host);
    assert_eq!(
        512,
        b.lock()
            .unwrap()
            .stream
            .as_ref()
            .unwrap()
            .fill_at
            .load(std::sync::atomic::Ordering::Relaxed)
    );
}

/// A host with one live decoder (when `decoder`) and long prompts of `lens`
/// rows admitted in order, then a `Share`, reporting each prompt call's cap.
fn policy_host(
    decoder: bool,
    lens: &[usize],
    share: Share,
    run_body: impl FnOnce(&Arc<LaneHost>, &Arc<Mutex<Vec<(usize, u32)>>>),
) {
    use tensorfold_engine::Engine as _;
    struct Sink;
    impl tensorfold_engine::EventSink for Sink {
        fn event(&mut self, _: tensorfold_engine::Id, _: tensorfold_engine::Event<'_>) {}
    }
    let (core, fake) = core_with(
        Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
        |f| {
            f.prefill_chunks = 1;
            f.stepped();
        },
    );
    let host = Arc::new(LaneHost::new(core, Info { lanes: 4, ..Info::default() }));
    if decoder {
        let d: &'static [u32] = prompt(&[3, 1, 4, 1]);
        host.submit(
            1,
            Box::new(Request {
                prompt: d,
                max_tokens: 64,
                drafts: false,
                ..Request::default()
            }),
            Box::new(Sink),
        )
        .unwrap();
        assert!(crate::lane_host::admit_one(&host));
        while !host.lock().filling.is_empty() {
            let _ = fill::step(&host, 0);
        }
        assert_eq!(1, fill::runnable(&host));
    }
    let big: &'static [u32] = prompt(&vec![3u32; 4096]);
    let mut requests: Vec<Box<Request<'static>>> = Vec::new();
    for &len in lens {
        requests.push(Box::new(Request {
            prompt: &big[..len],
            max_tokens: 8,
            drafts: false,
            ..Request::default()
        }));
    }
    for (i, req) in requests.into_iter().enumerate() {
        host.submit(10 + i as u64, req, Box::new(Sink)).unwrap();
        assert!(crate::lane_host::admit_one(&host));
    }
    host.set_share(share);
    let calls: Arc<Mutex<Vec<(usize, u32)>>> = Arc::new(Mutex::new(Vec::new()));
    let hook_calls = Arc::clone(&calls);
    let hook_host = Arc::clone(&host);
    // SAFETY: the leaked fake is the core's backend; no engine thread runs.
    unsafe {
        (*fake).prefill_stream_hook = Some(Box::new(move |s, _chunk| {
            // SAFETY: the hook receives the engine's live stream pointer.
            let s = &*s;
            let cap = fill::cap_rows(&hook_host, (s.prompt_len as u64).saturating_sub(s.cached as u64));
            hook_calls.lock().unwrap().push((s as *const Stream as usize, cap));
        }));
    }
    run_body(&host, &calls);
}

/// Upstream: `lane_host_fill.zig:523` stock policy keeps the default hint and
/// its one long step, `call_rows` or not.
#[test]
fn prefill_service_stock_policy_keeps_the_default_hint_and_its_one_long_step_call_rows_or_not() {
    policy_host(true, &[2048, 2048, 2048], Share::default(), |host, calls| {
        host.share.lock().unwrap().call_rows = 777; // read only under a policy
        assert_eq!(0, fill::cap_rows(host, 0));
        fill::run(host);
        let calls = calls.lock().unwrap();
        assert_eq!(1, calls.len()); // one long step a visit
        assert_eq!(0, calls[0].1);
    });
}

/// Upstream: `lane_host_fill.zig:535` fcfs fills only the oldest long prompt a
/// visit, at TOKENS rows, beside a decoder.
#[test]
fn prefill_service_fcfs_fills_only_the_oldest_long_prompt_a_visit_at_tokens_rows_beside_a_decoder() {
    let share = Share {
        policy: fill::Policy::Fcfs,
        tokens: 1024,
        ..Share::default()
    };
    policy_host(true, &[2048, 2048, 2048], share, |host, calls| {
        let filling = host.lock().filling.clone();
        let first = Arc::clone(&filling[0]);
        let second = Arc::clone(&filling[1]);
        let third = Arc::clone(&filling[2]);
        fill::run(host);
        {
            let calls = calls.lock().unwrap();
            assert_eq!(1, calls.len());
            assert_eq!(
                &**first.lock().unwrap().stream.as_ref().unwrap() as *const Stream as usize,
                calls[0].0
            );
            assert_eq!(1024, calls[0].1);
        }
        let fill_at = |j: &Arc<Mutex<Job>>| {
            j.lock()
                .unwrap()
                .stream
                .as_ref()
                .unwrap()
                .fill_at
                .load(std::sync::atomic::Ordering::Relaxed)
        };
        assert_eq!(1024, fill_at(&first));
        assert_eq!(0, fill_at(&second));
        assert_eq!(0, fill_at(&third));
        assert_eq!(0, host.share().call_rows); // no hint outlives its call
        fill::run(host); // the oldest again, to its end: it leaves the list and decodes
        {
            let calls = calls.lock().unwrap();
            assert_eq!(2, calls.len());
            assert_eq!(
                &**first.lock().unwrap().stream.as_ref().unwrap() as *const Stream as usize,
                calls[1].0
            );
        }
        assert_eq!(2, host.lock().filling.len());
        fill::run(host);
        {
            let calls = calls.lock().unwrap();
            assert_eq!(3, calls.len());
            assert_eq!(
                &**second.lock().unwrap().stream.as_ref().unwrap() as *const Stream as usize,
                calls[2].0
            );
            assert_eq!(1024, calls[2].1);
        }
    });
}

/// Upstream: `lane_host_fill.zig:591` fcfs alone with nothing decoding takes the
/// engine's own cut.
#[test]
fn prefill_service_fcfs_alone_with_nothing_decoding_takes_the_engine_s_own_cut() {
    let share = Share {
        policy: fill::Policy::Fcfs,
        tokens: 1024,
        ..Share::default()
    };
    policy_host(false, &[2048, 2048], share, |host, calls| {
        fill::run(host);
        let calls = calls.lock().unwrap();
        assert_eq!(1, calls.len());
        assert_eq!(0, calls[0].1);
        assert_eq!(1, host.lock().filling.len()); // the whole prompt went in
    });
}

/// Upstream: `lane_host_fill.zig:559` srpt: a prompt's steps teach its row time
/// only where the backend reports them.
#[test]
fn srpt_a_prompt_s_steps_teach_its_row_time_only_where_the_backend_reports_them() {
    use tensorfold_engine::Engine as _;
    struct Sink;
    impl tensorfold_engine::EventSink for Sink {
        fn event(&mut self, _: tensorfold_engine::Id, _: tensorfold_engine::Event<'_>) {}
    }
    for reports in [true, false] {
        let (core, fake) = core_with(
            Model {
                exact_width: 8,
                gpu_tokens: true,
                hidden_rows: true,
                ..Model::default()
            },
            8,
            7,
            |f| {
                f.prefill_chunks = 2;
                f.stepped();
            },
        );
        // SAFETY: the leaked fake is the core's backend; no engine thread runs.
        unsafe {
            (*fake).reports_fill = reports;
        }
        let host = Arc::new(LaneHost::new(core, Info { lanes: 2, ..Info::default() }));
        host.set_srpt(crate::lane_host_srpt::Srpt {
            on: true,
            ..crate::lane_host_srpt::Srpt::default()
        });
        let p: &'static [u32] = prompt(&vec![3u32; 2048]);
        host.submit(
            1,
            Box::new(Request {
                prompt: p,
                max_tokens: 1,
                drafts: false,
                ..Request::default()
            }),
            Box::new(Sink),
        )
        .unwrap();
        assert!(crate::lane_host::admit_one(&host));
        let _ = fill::long_step(&host, 0); // half of it: a reporting backend shows those rows
        assert_eq!(reports, host.srpt().fill_ns_row > 0.0);
        let _ = fill::long_step(&host, 0); // its last: a silent backend's whole prompt in one step is no row's time
        assert_eq!(0, host.lock().filling.len());
        assert_eq!(reports, host.srpt().fill_ns_row > 0.0);
    }
}

/// Upstream: `lane_host_decode_share_test.zig:239` a capped fill step advances
/// at most the cap's rows, the rest whole.
#[test]
fn a_capped_fill_step_advances_at_most_the_cap_s_rows_the_rest_whole() {
    let (mut core, _fake) = core_with(
        Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
        |f| {
            f.prefill_chunks = 1; // one call would fill the whole prompt
            f.stepped();
        },
    );
    let prompt: &'static [u32] = prompt(&vec![3u32; 2048]);
    let mut s = Stream::init(Spec {
        id: "f",
        prompt,
        max_new: 8,
        eos: &[96],
        ..Spec::new("f", prompt, 8)
    });
    let ptr: *mut Stream<'static> = &mut s;
    let at = |s: &Stream| s.fill_at.load(std::sync::atomic::Ordering::Relaxed);
    // SAFETY: the stream is a live local boxed by the test; the core adopts it.
    unsafe {
        assert!(!core.fill_stream_committed(ptr, true, fill::DECODE_CAP_ROWS).unwrap());
        assert_eq!(fill::DECODE_CAP_ROWS, at(&s));
        assert!(!core.fill_stream_committed(ptr, false, fill::DECODE_CAP_ROWS).unwrap());
        assert_eq!(2 * fill::DECODE_CAP_ROWS, at(&s));
        assert!(core.fill_stream_committed(ptr, false, 0).unwrap()); // uncapped: the rest in one step
        assert_eq!(prompt.len() as u32, at(&s));
        core.backend.release(ptr);
    }
}

fn share_calls(chunk_invariant: bool, policy: fill::Policy) -> Vec<u32> {
    use tensorfold_engine::Engine as _;
    struct Sink;
    impl tensorfold_engine::EventSink for Sink {
        fn event(&mut self, _: tensorfold_engine::Id, _: tensorfold_engine::Event<'_>) {}
    }
    let (core, fake) = core_with(
        Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
        |f| {
            f.prefill_chunks = 1; // uncapped, one call fills the whole prompt
            f.stepped();
            f.chunk_invariant = chunk_invariant;
        },
    );
    let host = Arc::new(
        LaneHost::new(core, Info { lanes: 4, ..Info::default() })
            .with_decode_shares(Some(0.5), None),
    );
    {
        let mut share = host.share();
        share.policy = policy;
        share.tokens = 1024;
        host.set_share(share);
    }
    let d: &'static [u32] = prompt(&[3, 1, 4, 1]);
    host.submit(
        1,
        Box::new(Request {
            prompt: d,
            max_tokens: 64,
            drafts: false,
            ..Request::default()
        }),
        Box::new(Sink),
    )
    .unwrap();
    assert!(crate::lane_host::admit_one(&host));
    while !host.lock().filling.is_empty() {
        fill::run(&host);
    }
    let long_prompt: &'static [u32] = prompt(&vec![3u32; 2048]);
    host.submit(
        2,
        Box::new(Request {
            prompt: long_prompt,
            max_tokens: 8,
            drafts: false,
            ..Request::default()
        }),
        Box::new(Sink),
    )
    .unwrap();
    assert!(crate::lane_host::admit_one(&host));
    let caps: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
    let hook_caps = Arc::clone(&caps);
    let hook_host = Arc::clone(&host);
    // SAFETY: the leaked fake is the core's backend; no engine thread runs.
    unsafe {
        (*fake).prefill_stream_hook = Some(Box::new(move |s, _chunk| {
            // SAFETY: the hook receives the engine's live stream pointer.
            let s = &*s;
            let cap = fill::cap_rows(&hook_host, (s.prompt_len as u64).saturating_sub(s.cached as u64));
            hook_caps.lock().unwrap().push(cap);
        }));
    }
    let mut visits = 0usize;
    while !host.lock().filling.is_empty() {
        visits += 1;
        assert!(visits < 64, "FillNeverEnded");
        host.share.lock().unwrap().debt_ns = 0; // the decoders' round between visits paid the last step's debt
        fill::run(&host);
    }
    caps.lock().unwrap().clone()
}

/// Upstream: `lane_host_decode_share_test.zig:339` and `:348`: a family that
/// does not declare chunk_invariant ignores the flag's cap; ordered chunks
/// preserve the backend's cut unless it declares chunk invariance.
#[test]
fn a_family_without_chunk_invariance_ignores_the_cap_and_ordered_chunks_use_the_declared_cut() {
    assert_eq!(vec![0], share_calls(false, fill::Policy::Stock));
    assert_eq!(
        vec![fill::DECODE_CAP_ROWS; 4],
        share_calls(true, fill::Policy::Stock)
    );
    assert_eq!(vec![0], share_calls(false, fill::Policy::Fcfs));
    assert_eq!(vec![1024, 1024], share_calls(true, fill::Policy::Fcfs));
}

/// Upstream: `lane_host_fill.zig:280` srptStep: a first prompt step at the
/// floor carries the reply's share, bills the decoders its debt and records
/// the time it lent (`fill_lent_ns`).
#[test]
fn srpt_step_bills_the_reply_s_share_and_records_the_fill_time_it_lent() {
    use tensorfold_engine::Engine as _;
    struct Sink;
    impl tensorfold_engine::EventSink for Sink {
        fn event(&mut self, _: tensorfold_engine::Id, _: tensorfold_engine::Event<'_>) {}
    }
    let (core, fake) = core_with(
        Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
        |f| {
            f.prefill_chunks = 2;
            f.stepped();
        },
    );
    // SAFETY: the leaked fake is the core's backend; no engine thread runs.
    unsafe {
        (*fake).prefill_stream_hook = Some(Box::new(|_, _| {
            std::thread::sleep(std::time::Duration::from_micros(200));
        }));
    }
    let host = Arc::new(LaneHost::new(core, Info { lanes: 2, ..Info::default() }));
    host.set_srpt(crate::lane_host_srpt::Srpt {
        on: true,
        fill_ns_row: 1.0,
        round_ns: 10.0,
        round_tokens: 1.0,
        ..crate::lane_host_srpt::Srpt::default()
    });
    let d: &'static [u32] = prompt(&[3, 1, 4, 1]);
    host.submit(
        1,
        Box::new(Request {
            prompt: d,
            max_tokens: 8,
            drafts: false,
            ..Request::default()
        }),
        Box::new(Sink),
    )
    .unwrap();
    assert!(crate::lane_host::admit_one(&host));
    while !host.lock().filling.is_empty() {
        let _ = fill::step(&host, 0);
    }
    assert_eq!(1, fill::runnable(&host));
    let long_prompt: &'static [u32] = prompt(&vec![3u32; 2048]);
    host.submit(
        2,
        Box::new(Request {
            prompt: long_prompt,
            max_tokens: 8,
            drafts: false,
            ..Request::default()
        }),
        Box::new(Sink),
    )
    .unwrap();
    assert!(crate::lane_host::admit_one(&host));
    // srptStep itself (longStep dispatches to it when srpt is on).
    let _ = fill::long_step(&host, 0);
    let job = Arc::clone(&host.lock().filling[0]);
    let j = job.lock().unwrap();
    let s = j.stream.as_ref().unwrap();
    assert!(s.settle_step);
    assert!(j.fill_lent_ns > 0.0, "lent {}", j.fill_lent_ns);
    assert!(host.share().debt_ns > 0);
    assert!(host.srpt().fill_ns_row > 0.0);
}

/// Upstream: `lane_host_share_test.zig:112` a long prompt's step owed to
/// decoders is marked to end on its device; p = 1 or a paused decoder marks none.
#[test]
fn a_long_prompt_s_step_owed_to_decoders_is_marked_to_end_on_its_device() {
    let (mut core, fake) = core_with(
        Model {
            exact_width: 8,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
        |f| {
            f.prefill_chunks = 8;
            f.stepped();
        },
    );
    let decoder_prompt: &'static [u32] = prompt(&[3, 1, 4, 1]);
    let mut d = Stream::init(Spec {
        id: "d",
        prompt: decoder_prompt,
        max_new: 8,
        eos: &[96],
        ..Spec::new("d", decoder_prompt, 8)
    });
    let d_ptr: *mut Stream<'static> = &mut d;
    // SAFETY: the stream is a live local the test owns; the core adopts it.
    unsafe {
        core.add_stream(d_ptr).unwrap();
    }
    let host = Arc::new(LaneHost::new(core, Info { lanes: 2, ..Info::default() }));
    let marks: Arc<Mutex<Vec<bool>>> = Arc::new(Mutex::new(Vec::new()));
    let hook_marks = Arc::clone(&marks);
    // SAFETY: the leaked fake is the core's backend; no engine thread runs.
    unsafe {
        (*fake).prefill_stream_hook = Some(Box::new(move |s, _| {
            // SAFETY: the hook receives the engine's live stream pointer.
            hook_marks.lock().unwrap().push((*s).settle_step);
        }));
    }
    let rows: &'static [u32] = prompt(&vec![7u32; 600]);
    let req = Box::new(Request {
        prompt: rows,
        max_tokens: 1,
        ..Request::default()
    });
    let stream = Box::new(Stream::init(Spec {
        id: "p",
        prompt: rows,
        max_new: 1,
        eos: &[96],
        ..Spec::new("p", rows, 1)
    }));
    let job = host.test_job_with_stream(1, req, stream);
    host.test_push_filling(&job);
    for (p, paused) in [(1.0f64, false), (0.5, false), (1.0, false), (0.5, true)] {
        let mut share = host.share();
        share.p = p;
        share.debt_ns = 0; // decode rounds paid the last step's debt, so every run steps
        host.set_share(share);
        d.paused = paused;
        fill::run(&host);
    }
    assert_eq!(
        vec![false, true, false, false],
        *marks.lock().unwrap(),
        "marks {:?}",
        *marks.lock().unwrap()
    );
    // No engine thread runs; release the decoder's lane.
    host.core.lock().unwrap().backend.release(d_ptr);
}

/// Upstream: `lane_host_burst_test.zig:160` a long prompt beside steady
/// one-token arrivals and no decoder still goes in before them all.
#[test]
fn a_long_prompt_beside_steady_one_token_arrivals_and_no_decoder_still_goes_in_before_them_all() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_engine::{Event, Id};
    use tensorfold_engine::Engine as _;
    #[derive(Clone, Default)]
    struct Log {
        done: Arc<AtomicUsize>,
        shorts: Arc<AtomicUsize>,
        long_after: Arc<AtomicUsize>,
    }
    impl tensorfold_engine::EventSink for Log {
        fn event(&mut self, id: Id, e: Event<'_>) {
            match e {
                Event::Prefilled(_) => {
                    if id == 2 {
                        self.long_after
                            .store(self.shorts.load(Ordering::SeqCst), Ordering::SeqCst);
                    }
                    if id >= 10 {
                        self.shorts.fetch_add(1, Ordering::SeqCst);
                    }
                }
                Event::Finished(_) => {
                    self.done.fetch_add(1, Ordering::SeqCst);
                }
                _ => {}
            }
        }
    }
    let (core, _fake) = core_with(
        Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
        |f| {
            f.prefill_chunks = 4;
            f.stepped();
        },
    );
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() }).start();
    let log = Log::default();
    let rows: &'static [u32] = prompt(&vec![5u32; 1000]);
    let prompt4: &'static [u32] = prompt(&[2, 7, 1, 8]);
    host.submit(
        2,
        Box::new(Request {
            prompt: rows,
            max_tokens: 1,
            ..Request::default()
        }),
        Box::new(log.clone()),
    )
    .unwrap();
    for i in 0..40u64 {
        host.submit(
            10 + i,
            Box::new(Request {
                prompt: prompt4,
                max_tokens: 1,
                ..Request::default()
            }),
            Box::new(log.clone()),
        )
        .unwrap();
    }
    let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while log.done.load(Ordering::SeqCst) < 41 {
        assert!(std::time::Instant::now() < until, "RepliesNeverFinished");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(log.long_after.load(Ordering::SeqCst) < 40);
    host.stop();
}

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

//! A lane host resumes a conversation from its kept prompt state (the fake
//! backend), image placeholders key by their content, a restore-lifetime
//! eviction reports its hit first, a weight-moving lesson drops kept states
//! and a resumed fill counts its restored prefix as filled.
//!
//! Port of `zig/src/core/lane_host_reuse_test.zig` (514 lines, 5 tests at
//! `:11`, `:120`, `:204`, `:284`, `:382`). Labelled adaptations: the host's
//! cache is a complete `SharedStore` forwarder over the real `Store<Snaps>`
//! (upstream writes `host.cache = &store`); the reuse walk's `Snaps` saves the
//! prompt prefix and exposes it through `saved_ptr` for the fake's restore;
//! hit counts reach the family through a store observer; the ExtraMark hook
//! sets `stream.reuse.marks` in the fake's stream-aware prefill hook; the
//! learner reports `changed`/`done` through `LearnerStep` (the host emits the
//! done event) instead of the learner owning the sink.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::fake::{self, Fake};
use crate::lane_host::LaneHost;
use crate::lane_host_test_support::{rules, SharedStore, Snaps};
use crate::prompt_cache::{Rules, Store};
use crate::stream::Stream;
use tensorfold_engine::{
    Engine as _, Event, EventSink, Example, Id, Info, LearnEvent, LearnRequest, LearnSink,
    Learner, LearnerStep, Reason, Request,
};

static T1: [u32; 10] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];

fn cfg() -> &'static Config {
    let model = Model {
        exact_width: 8,
        gpu_tokens: true,
        hidden_rows: true,
        ..Model::default()
    };
    Box::leak(Box::new(Config::new(&model, 8, 7).expect("the test config")))
}

fn core(setup: impl FnOnce(&mut Fake)) -> crate::engine::Engine<'static> {
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    setup(target);
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    crate::engine::Engine::init(cfg(), target, clock)
}

#[derive(Clone, Default)]
struct BoxSink {
    inner: Arc<Mutex<BoxInner>>,
}

#[derive(Default)]
struct BoxInner {
    tokens: Vec<u32>,
    cached: Option<u32>,
    done: Option<Reason>,
}

impl BoxSink {
    fn wait(&self) -> Reason {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(r) = self.inner.lock().unwrap().done {
                return r;
            }
            assert!(Instant::now() < until, "ReplyNeverFinished");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    fn tokens(&self) -> Vec<u32> {
        self.inner.lock().unwrap().tokens.clone()
    }
    fn cached(&self) -> Option<u32> {
        self.inner.lock().unwrap().cached
    }
}

impl EventSink for BoxSink {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.inner.lock().unwrap();
        match e {
            Event::Prefilled(c) => g.cached = Some(c),
            Event::Tokens(t) => g.tokens.extend_from_slice(t),
            Event::Finished(f) => g.done = Some(f.reason),
            _ => {}
        }
    }
}

fn submitted(host: &Arc<LaneHost>, id: Id, r: Request<'static>) -> BoxSink {
    let b = BoxSink::default();
    host.submit(id, Box::new(r), Box::new(b.clone()))
        .expect("the queue");
    b
}

fn leak(v: &[u32]) -> &'static [u32] {
    Box::leak(v.to_vec().into_boxed_slice())
}

/// Upstream: `lane_host_reuse_test.zig:11  test "a lane host resumes a
/// conversation from its kept prompt state and reports the cached tokens"`.
#[test]
fn a_lane_host_resumes_a_conversation_from_its_kept_prompt_state_and_reports_the_cached_tokens() {
    let core = core(|_| {});
    let store = Arc::new(Mutex::new(Store::new(Snaps::default(), rules(), 1 << 20)));
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_cache(Box::new(SharedStore::new(Arc::clone(&store))))
    .start();
    let b1 = submitted(
        &host,
        1,
        Request {
            prompt: &T1,
            max_tokens: 6,
            history_len: 8,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, b1.wait());
    assert_eq!(Some(0), b1.cached());
    assert_eq!(1, store.lock().unwrap().entries.len());
    // the next turn: the history, the reply, a tool result, a new generation prompt
    let mut t2 = T1.to_vec();
    t2.extend_from_slice(&b1.tokens()[..4]);
    t2.extend_from_slice(&[7, 7, 5, 3]);
    let t2 = leak(&t2);
    let b2 = submitted(
        &host,
        2,
        Request {
            prompt: t2,
            max_tokens: 12,
            history_len: (t2.len() - 2) as u32,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, b2.wait());
    assert_eq!(Some(8), b2.cached());
    // the fake's tokens read the whole history: any slip in it changes them
    let mut history = t2.to_vec();
    for t in b2.tokens() {
        assert_eq!(
            fake::next(&history, None, history.len() as u64),
            t
        );
        history.push(t);
    }
    {
        let g = store.lock().unwrap();
        assert_eq!(1, g.counts.hits);
        assert_eq!(2, g.entries.len());
    }
    // a lesson's writer reads the model as shipped: untaught, a turn neither
    // resumes from a kept state nor keeps one
    let b3 = submitted(
        &host,
        3,
        Request {
            prompt: t2,
            max_tokens: 4,
            history_len: (t2.len() - 2) as u32,
            untaught: true,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, b3.wait());
    assert_eq!(Some(0), b3.cached());
    {
        let g = store.lock().unwrap();
        assert_eq!(1, g.counts.hits);
        assert_eq!(2, g.entries.len());
    }
    host.stop();
}

/// Upstream: `lane_host_reuse_test.zig:120  test "an image's placeholders are
/// cached by its content: another image under the same ids resumes none of
/// it"`.
#[test]
fn an_images_placeholders_are_cached_by_its_content_another_image_under_the_same_ids_resumes_none_of_it() {
    let core = core(|_| {});
    let store = Arc::new(Mutex::new(Store::new(Snaps::default(), rules(), 1 << 20)));
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_cache(Box::new(SharedStore::new(Arc::clone(&store))))
    .start();
    // prompt ids 3..5 are one image's placeholders (token 9); cache_key holds
    // ids derived from each image's content
    let t1_owned = [3u32, 1, 9, 9, 9, 9, 2, 6, 5, 3];
    let t1: &'static [u32] = leak(&t1_owned);
    let mut key_a_owned = t1_owned;
    let mut key_b_owned = t1_owned;
    for k in 2..6 {
        key_a_owned[k] = 0x8000_0000 + k as u32;
        key_b_owned[k] = 0x9000_0000 + k as u32;
    }
    let key_a: &'static [u32] = leak(&key_a_owned);
    let key_b: &'static [u32] = leak(&key_b_owned);
    let b1 = submitted(
        &host,
        1,
        Request {
            prompt: t1,
            max_tokens: 6,
            history_len: 8,
            cache_key: key_a,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, b1.wait());
    assert_eq!(1, store.lock().unwrap().entries.len()); // image A's state at 8, past its image
    // the same text and placeholder ids with image B: the kept state is A's,
    // so B resumes none of it
    let b2 = submitted(
        &host,
        2,
        Request {
            prompt: t1,
            max_tokens: 6,
            history_len: 8,
            cache_key: key_b,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, b2.wait());
    assert_eq!(Some(0), b2.cached());
    // image A again resumes its own state
    let b3 = submitted(
        &host,
        3,
        Request {
            prompt: t1,
            max_tokens: 6,
            history_len: 8,
            cache_key: key_a,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, b3.wait());
    assert_eq!(Some(8), b3.cached());
    host.stop();
}

/// Upstream: `lane_host_reuse_test.zig:204  test "a turn's mark evicting the
/// state it resumed from: the hit is reported first and the entry freed once"`.
#[test]
fn a_turns_mark_evicting_the_state_it_resumed_from_the_hit_is_reported_first_and_the_entry_freed_once() {
    let (snaps, snap_state) = Snaps::tracked();
    // Armed after the first turn, as upstream sets target.prefill_hook before
    // turn 2: force an opportunistic mark so reservation trimming does not
    // remove this restore-lifetime regression (upstream ExtraMark.keep).
    let extra_mark = Arc::new(AtomicBool::new(false));
    let extra_mark_hook = Arc::clone(&extra_mark);
    let core = core(move |f| {
        const MARKS: [u32; 1] = [16];
        f.prefill_stream_hook = Some(Box::new(move |s: *mut Stream<'_>, _chunk| {
            if !extra_mark_hook.load(Ordering::Acquire) {
                return;
            }
            // Safety: the hook receives the engine's live stream; the mark
            // slice is a promotion-backed static.
            unsafe {
                (*s).reuse.marks = &MARKS;
            }
        }));
    });
    let store = Arc::new(Mutex::new(Store::new(snaps, rules(), 150)));
    let state_for_observer = Arc::clone(&snap_state);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_cache(Box::new(SharedStore::with_observer(
        Arc::clone(&store),
        move |s: &Store<Snaps>| {
            state_for_observer.lock().unwrap().store_hits = s.counts.hits;
        },
    )))
    .start();
    let b1 = submitted(
        &host,
        1,
        Request {
            prompt: &T1,
            max_tokens: 6,
            history_len: 8,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, b1.wait());
    extra_mark.store(true, Ordering::Release);
    // 18 tokens: its history's state (128 bytes) and turn 1's (96) pass the
    // budget together
    let mut t2 = T1.to_vec();
    t2.extend_from_slice(&b1.tokens()[..4]);
    t2.extend_from_slice(&[7, 7, 5, 3]);
    let t2 = leak(&t2);
    let b2 = submitted(
        &host,
        2,
        Request {
            prompt: t2,
            max_tokens: 12,
            history_len: (t2.len() - 2) as u32,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, b2.wait());
    assert_eq!(Some(8), b2.cached());
    {
        let s = snap_state.lock().unwrap();
        assert_eq!(2, s.saves);
        // the resume was reported before the keep evicted it
        assert_eq!(1, s.hits_at_save[1]);
        assert_eq!(1, s.live);
    }
    {
        let g = store.lock().unwrap();
        assert_eq!(1, g.counts.evicted);
        assert_eq!(1, g.entries.len());
        assert_eq!(16, g.entries[0].at);
    }
    let mut history = t2.to_vec();
    for t in b2.tokens() {
        assert_eq!(fake::next(&history, None, history.len() as u64), t);
        history.push(t);
    }
    host.stop();
}

/// The one-step learner that moves the weights and ends the lesson (upstream
/// `Moves`): the host's `LearnerStep` reports done/changed and emits Done.
struct Moves;

impl Learner for Moves {
    fn begin(&mut self, _lesson: &tensorfold_engine::OwnedLesson) -> Result<(), String> {
        Ok(())
    }
    fn step(&mut self) -> LearnerStep {
        LearnerStep {
            done: true,
            changed: true,
            stale: false,
            report: None,
        }
    }
    fn abort(&mut self) {}
}

#[derive(Clone, Default)]
struct Learned(Arc<AtomicBool>);

impl LearnSink for Learned {
    fn event(&mut self, e: LearnEvent<'_>) {
        if matches!(e, LearnEvent::Done { .. }) {
            self.0.store(true, Ordering::Release);
        }
    }
}

/// Upstream: `lane_host_reuse_test.zig:284  test "a learn step that moves the
/// weights drops every kept state: the next turn prefills from the start"`.
#[test]
fn a_learn_step_that_moves_the_weights_drops_every_kept_state_the_next_turn_prefills_from_the_start() {
    let core = core(|_| {});
    let store = Arc::new(Mutex::new(Store::new(Snaps::default(), rules(), 1 << 20)));
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_cache(Box::new(SharedStore::new(Arc::clone(&store))))
    .with_learner(Box::new(Moves))
    .start();
    let b1 = submitted(
        &host,
        1,
        Request {
            prompt: &T1,
            max_tokens: 6,
            history_len: 8,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, b1.wait());
    let mut learned = Learned::default();
    let example = Example {
        ids: &[1, 2, 3],
        start: 2,
        decide: 1,
        ..Example::default()
    };
    let lesson = LearnRequest {
        train: std::slice::from_ref(&example),
        ..LearnRequest::default()
    };
    host.learn(&lesson, &mut learned).expect("the lesson queues");
    let until = Instant::now() + Duration::from_secs(30);
    while !learned.0.load(Ordering::Acquire) {
        assert!(Instant::now() < until, "LessonNeverEnded");
        std::thread::sleep(Duration::from_millis(1));
    }
    // the same next turn that resumes at 8 when the weights stay
    let mut t2 = T1.to_vec();
    t2.extend_from_slice(&b1.tokens()[..4]);
    t2.extend_from_slice(&[7, 7, 5, 3]);
    let t2 = leak(&t2);
    let b2 = submitted(
        &host,
        2,
        Request {
            prompt: t2,
            max_tokens: 12,
            history_len: (t2.len() - 2) as u32,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, b2.wait());
    assert_eq!(Some(0), b2.cached());
    assert_eq!(0, store.lock().unwrap().counts.hits);
    host.stop();
}

/// Upstream: `lane_host_reuse_test.zig:382  test "a resumed prompt's fill
/// counts its restored prefix as filled from the first status poll"`.
#[test]
fn a_resumed_prompts_fill_counts_its_restored_prefix_as_filled_from_the_first_status_poll() {
    let host_slot: Arc<Mutex<Option<std::sync::Weak<LaneHost>>>> =
        Arc::new(Mutex::new(None));
    type Polled = Arc<Mutex<Option<(Option<u32>, Option<u32>)>>>;
    let polled: Polled = Arc::new(Mutex::new(None));
    let slot = Arc::clone(&host_slot);
    let got = Arc::clone(&polled);
    let core = core(move |f| {
        f.prefill_chunks = 2;
        f.stepped();
        // the resumed turn's status before its pass lands a chunk (the stepped
        // fake hooks first)
        f.prefill_stream_hook = Some(Box::new(move |s: *mut Stream<'_>, filled: usize| {
            // Safety: the hook receives the engine's live stream.
            let prompt_len = unsafe { (*s).prompt_len };
            if prompt_len != 16 || filled != 0 {
                return;
            }
            let Some(h) = slot
                .lock()
                .unwrap()
                .as_ref()
                .and_then(std::sync::Weak::upgrade)
            else {
                return;
            };
            let status = h.status(&mut []);
            *got.lock().unwrap() =
                Some((status.fill_prompt_tokens, status.fill_tokens_left));
        }));
    });
    let store = Arc::new(Mutex::new(Store::new(Snaps::default(), rules(), 1 << 20)));
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_cache(Box::new(SharedStore::new(Arc::clone(&store))))
    .start();
    *host_slot.lock().unwrap() = Some(Arc::downgrade(&host));
    let b1 = submitted(
        &host,
        1,
        Request {
            prompt: &T1,
            max_tokens: 4,
            history_len: 8,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, b1.wait());
    let mut t2 = T1[..8].to_vec(); // the kept 8 tokens, then 8 new ones
    t2.extend_from_slice(&[7, 7, 5, 3, 2, 7, 1, 8]);
    let t2 = leak(&t2);
    let b2 = submitted(
        &host,
        2,
        Request {
            prompt: t2,
            max_tokens: 4,
            history_len: 14,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, b2.wait());
    assert_eq!(Some(8), b2.cached());
    let (fill_prompt, fill_left) = polled.lock().unwrap().expect("NeverPolled");
    assert_eq!(Some(16), fill_prompt);
    assert_eq!(Some(8), fill_left); // the restored 8 count as filled, not as left
    host.stop();
}

// The rules helper is `Rules` from prompt_cache; keep the import used when
// tests only use `rules()`.
const _: fn() -> Rules = rules;

//! A backend that says why a begun stream resumed no deeper: its reason reaches
//! the reply's stats (#3686).
//!
//! Port of `zig/src/core/lane_host_backend_why_test.zig` (117 lines, one walk
//! at `:45`). Labelled adaptations: upstream wires its `Plan` vtable into
//! `host.rounds`; the port implements the safe `lane_rounds::Planner` trait
//! and installs it with `LaneHost::with_rounds` before `start()`. The leaked
//! fake target is the core's own backend; its `begun_why` is set through a raw
//! pointer only while the engine thread is idle (after the prior finished
//! event and before the next `submit`), as the sibling host walks do. `Box`
//! becomes the `Arc<Mutex<...>>` sink. No production `unsafe` is added.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::fake::Fake;
use crate::lane_host::LaneHost;
use crate::lane_rounds::{Ask, Piece, Planner, Verdict};
use tensorfold_core::why::{Reason as WhyReason, Why};
use tensorfold_engine::{
    Engine as _, Event, EventSink, Id, Info, PromptCacheReason, PromptCacheWhy, Reason, Request,
    SubmitError,
};

#[derive(Clone, Default)]
struct Sink {
    inner: Arc<Mutex<Inner>>,
}

#[derive(Default)]
struct Inner {
    done: Option<Reason>,
    cache: Option<PromptCacheWhy>,
    finished: usize,
}

impl Sink {
    fn wait(&self) -> Reason {
        let until = Instant::now() + Duration::from_secs(10);
        loop {
            {
                let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(r) = g.done {
                    return r;
                }
            }
            assert!(Instant::now() < until, "Timeout");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn cache(&self) -> Option<PromptCacheWhy> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).cache
    }

    fn finished(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .finished
    }
}

impl EventSink for Sink {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Event::Finished(f) = e {
            g.done = Some(f.reason);
            g.cache = f.stats.prompt_cache;
            g.finished += 1;
        }
    }
}

#[derive(Default)]
struct Seq {
    key: usize,
    n: u64,
    done: u64,
}

/// Upstream: `lane_host_backend_why_test.zig:8  const Plan` — one prompt at a
/// time, three rows a piece, a final once its last row is left.
#[derive(Default)]
struct Plan {
    seqs: Vec<Seq>,
}

impl Planner for Plan {
    fn begin_admit(&mut self) {}
    fn admit(&mut self, ask: Ask) -> (Verdict, String) {
        self.seqs.push(Seq {
            key: ask.key,
            n: ask.prompt.len() as u64,
            done: 0,
        });
        (Verdict::Admit, String::new())
    }
    fn admitted(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn arm(&mut self, _key: usize) {}
    fn began(&mut self, _key: usize, _damaged: bool) {}
    fn plan(&mut self, pieces: &mut Vec<Piece>, finals: &mut Vec<usize>) -> Result<(), String> {
        pieces.clear();
        finals.clear();
        for x in &mut self.seqs {
            if x.done < x.n - 1 {
                let start = x.done;
                x.done = (start + 3).min(x.n - 1);
                pieces.push(Piece::new(x.key, start, x.done, false));
            }
        }
        for x in &mut self.seqs {
            if x.done == x.n - 1 {
                finals.push(x.key);
                x.done = x.n; // the final ends the prompt's rows: no further pieces
            }
        }
        Ok(())
    }
    fn left(&mut self, key: usize) {
        if let Some(i) = self.seqs.iter().position(|x| x.key == key) {
            self.seqs.remove(i);
        }
    }
    fn after(&mut self, _piece_s: f64, _decode_s: f64) {}
}

/// Upstream: `lane_host_backend_why_test.zig:45  test "a backend's begun why
/// reaches the reply's prompt_cache stats"`.
#[test]
fn a_backend_s_begun_why_reaches_the_reply_s_prompt_cache_stats() {
    let model = Model {
        exact_width: 8,
        gpu_tokens: true,
        hidden_rows: true,
        ..Model::default()
    };
    let cfg: &'static Config = Box::leak(Box::new(
        Config::new(&model, 8, 7).expect("the test config"),
    ));
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    target.piece_backend();
    let tptr: *mut Fake = target;
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, target, clock);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 1,
            ..Info::default()
        },
    )
    .with_rounds(Box::new(Plan::default()));

    const P1: [u32; 10] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
    let request = || Request {
        prompt: &P1,
        max_tokens: 4,
        ..Request::default()
    };

    // cold: nothing kept shares the prompt
    // SAFETY: the engine thread has not started; the engine owns the leaked
    // fake and this test writes `begun_why` only while that thread is idle.
    unsafe {
        (*tptr).begun_why = Some(Why {
            reason: WhyReason::Cold,
            shared: 0,
            resumed: 0,
        });
    }
    let b1 = Sink::default();
    host.submit(1, Box::new(request()), Box::new(b1.clone()))
        .expect("queued");
    let host = host.start();
    {
        assert_eq!(b1.wait(), Reason::Length);
        let w = b1.cache().expect("a cold why");
        assert_eq!(w.reason, PromptCacheReason::Cold);
        assert_eq!(w.shared, 0);
        assert_eq!(w.resumed, 0);

        // a restore the backend refused: it planned 512, ran from 0
        // SAFETY: b1 finished its event and no other request is queued; the
        // next submit synchronizes this write to the engine thread.
        unsafe {
            (*tptr).begun_why = Some(Why {
                reason: WhyReason::None,
                shared: 512,
                resumed: 512,
            });
        }
        let b2 = Sink::default();
        host.submit(2, Box::new(request()), Box::new(b2.clone()))
            .expect("queued");
        assert_eq!(b2.wait(), Reason::Length);
        let w2 = b2.cache().expect("a refused restore");
        assert_eq!(w2.reason, PromptCacheReason::RestoreFailed);
        assert_eq!(w2.shared, 512);
        assert_eq!(w2.resumed, 0);

        // a backend that does not say: no prompt_cache in the stats
        // SAFETY: b2 finished and the engine thread is idle until the submit
        // below publishes the next request.
        unsafe {
            (*tptr).begun_why = None;
        }
        let b3 = Sink::default();
        host.submit(3, Box::new(request()), Box::new(b3.clone()))
            .expect("queued");
        assert_eq!(b3.wait(), Reason::Length);
        assert!(b3.cache().is_none());
        assert_eq!(b1.finished() + b2.finished() + b3.finished(), 3);
    }
    host.stop();
}

/// Port-added: the finished-stats mapping keeps the cache-first precedence,
/// every reason name, and `ended`'s refused-restore rule.
#[test]
fn finished_mapping_covers_every_reason_and_the_cache_precedence() {
    use crate::cache_why_event::finished;
    let core = |reason| Why {
        reason,
        shared: 40,
        resumed: 32,
    };
    let names = [
        (WhyReason::None, PromptCacheReason::None),
        (WhyReason::Cold, PromptCacheReason::Cold),
        (WhyReason::TooShort, PromptCacheReason::TooShort),
        (WhyReason::Bypass, PromptCacheReason::Bypass),
        (WhyReason::PromptChanged, PromptCacheReason::PromptChanged),
        (WhyReason::ReplyChanged, PromptCacheReason::ReplyChanged),
        (WhyReason::ImageChanged, PromptCacheReason::ImageChanged),
        (WhyReason::FrameChanged, PromptCacheReason::FrameChanged),
        (WhyReason::RowsChanged, PromptCacheReason::RowsChanged),
        (WhyReason::EndsInside, PromptCacheReason::EndsInside),
        (WhyReason::OffGrid, PromptCacheReason::OffGrid),
        (WhyReason::BetweenMarks, PromptCacheReason::BetweenMarks),
        (WhyReason::Evicted, PromptCacheReason::Evicted),
        (WhyReason::Shed, PromptCacheReason::Shed),
        (WhyReason::Expired, PromptCacheReason::Expired),
        (WhyReason::Cleared, PromptCacheReason::Cleared),
        (WhyReason::NotKept, PromptCacheReason::NotKept),
        (WhyReason::RestoreFailed, PromptCacheReason::RestoreFailed),
    ];
    for (reason, want) in names {
        let w = finished(false, Why::default(), Some(core(reason)), 32).expect("a why");
        assert_eq!(w.reason, want);
        assert_eq!((w.shared, w.resumed), (40, 32));
    }
    // A host cache's lookup reason wins over the backend's begun why; a short
    // restore turns it into restore_failed and raises `shared` to what ran.
    let cache = Why {
        reason: WhyReason::Evicted,
        shared: 64,
        resumed: 48,
    };
    let w = finished(
        true,
        cache,
        Some(Why {
            reason: WhyReason::Cold,
            shared: 0,
            resumed: 0,
        }),
        16,
    )
    .expect("cache why");
    assert_eq!(w.reason, PromptCacheReason::RestoreFailed);
    assert_eq!((w.shared, w.resumed), (64, 16));
    // No cache and no backend why: None (the event omits the field).
    assert!(finished(false, cache, None, 0).is_none());
    // A cache with the default job why still reports it.
    let w = finished(true, Why::default(), None, 0).expect("default why");
    assert_eq!(w.reason, PromptCacheReason::Bypass);
    assert_eq!((w.shared, w.resumed), (0, 0));
}

/// Port-added: a refused submit does not disturb the host's stats path.
#[test]
fn stale_submission_is_refused_before_the_piece_backend_gets_the_request() {
    let model = Model {
        exact_width: 8,
        gpu_tokens: true,
        hidden_rows: true,
        ..Model::default()
    };
    let cfg: &'static Config = Box::leak(Box::new(
        Config::new(&model, 8, 7).expect("the test config"),
    ));
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    target.piece_backend();
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, target, clock);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 1,
            ..Info::default()
        },
    )
    .with_rounds(Box::new(Plan::default()));
    host.stale.store(true, std::sync::atomic::Ordering::Release);
    const P1: [u32; 10] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
    let b = Sink::default();
    let got = host.submit(
        1,
        Box::new(Request {
            prompt: &P1,
            max_tokens: 4,
            ..Request::default()
        }),
        Box::new(b.clone()),
    );
    assert_eq!(got, Err(SubmitError::Stale));
    assert_eq!(b.finished(), 0);
}

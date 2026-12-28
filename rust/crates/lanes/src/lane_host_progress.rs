//! Prompt progress for `return_progress` requests: a fill's rows after each
//! call that left it open, then its end.
//!
//! Port of `zig/src/core/lane_host_progress.zig` (22 lines).

use tensorfold_engine::Event;

use crate::lane_host::{Job, emit};

/// After a prompt call that left the pass open: its rows so far, sent when
/// they pass the last count sent (lane_host_progress.zig:5).
pub(crate) fn chunk(job: &mut Job, done: u32, total: u32, cached: u32) {
    // no `fill_at`: no honest count
    if !job.request.return_progress {
        return;
    }
    let done = done.min(total);
    if done <= job.progress_rows {
        // a call that moved nothing, or a requeued pass: never a count back
        return;
    }
    job.progress_rows = done;
    emit(
        job,
        Event::Progress {
            done,
            total,
            cached,
        },
    );
}

/// The pass reported: a fill that sent progress ends at its whole prompt,
/// before the prefilled event and any token (lane_host_progress.zig:13).
pub(crate) fn filled(job: &mut Job) {
    let Some(s) = job.stream.as_ref() else {
        return;
    };
    let total: u32 = s.prompt_len as u32;
    let cached = s.cached;
    if job.progress_rows == 0 || job.progress_rows >= total {
        // filled in one call, or its end already sent
        return;
    }
    job.progress_rows = total;
    emit(
        job,
        Event::Progress {
            done: total,
            total,
            cached,
        },
    );
}

#[cfg(test)]
mod tests {
    use crate::backend::{Backend, FixedClock};
    use crate::lane_host::{LoneDriver, LoneHooks, LoneOutcome};
    use crate::config::{Config, Model};
    use crate::engine::Engine as LaneEngine;
    use crate::fake::Fake;
    use crate::lane_host::{LaneHost, LoneFailure};
    use crate::stream::Stream;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};
    use tensorfold_engine::event::{Event, Progress};
    use tensorfold_engine::engine::EventSink;
    use tensorfold_engine::Id;
    use tensorfold_engine::request::Request;
    use tensorfold_engine::engine::Info;

    /// Each event's kind in order (p: progress, c: prefilled, t: tokens,
    /// f: finished), the counts and the tokens.
    #[derive(Clone, Default)]
    struct Seen(Arc<Mutex<SeenInner>>);

    #[derive(Default)]
    struct SeenInner {
        kinds: Vec<u8>,
        counts: Vec<Progress>,
        tokens: Vec<u32>,
        done: bool,
    }

    impl Seen {
        fn new() -> Seen {
            Seen::default()
        }

        fn inner(&self) -> std::sync::MutexGuard<'_, SeenInner> {
            self.0.lock().unwrap_or_else(|e| e.into_inner())
        }

        /// Counts rise strictly to `total`, all before the prefilled event,
        /// and the reply's tokens follow.
        fn expect_rising(&self, total: u32, at_least: usize) {
            let g = self.inner();
            assert!(g.counts.len() >= at_least);
            for (i, p) in g.counts.iter().enumerate() {
                assert_eq!(total, p.total);
                if i > 0 {
                    assert!(p.done > g.counts[i - 1].done);
                }
            }
            assert_eq!(total, g.counts.last().unwrap().done);
            let first_other = g
                .kinds
                .iter()
                .position(|&k| k != b'p')
                .expect("a non-progress event");
            assert_eq!(g.counts.len(), first_other); // every count before the prefilled event and any token
            assert_eq!(b'c', g.kinds[first_other]);
        }

        fn wait(&self) {
            let until = Instant::now() + Duration::from_secs(5);
            while !self.inner().done {
                assert!(Instant::now() < until, "the reply finished in time");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    impl EventSink for Seen {
        fn event(&mut self, _id: Id, value: Event<'_>) {
            let mut g = self.inner();
            let kind: u8 = match value {
                Event::Progress {
                    done,
                    total,
                    cached,
                } => {
                    g.counts.push(Progress { done, total, cached });
                    b'p'
                }
                Event::Prefilled(_) => b'c',
                Event::Tokens(x) => {
                    g.tokens.extend_from_slice(x);
                    b't'
                }
                Event::Finished(_) => b'f',
                _ => return,
            };
            g.kinds.push(kind);
            if kind == b'f' {
                g.done = true;
            }
        }
    }

    static PROMPT32: [u32; 32] = [3; 32];

    /// One request on a host over the fake's chunked fill; `reports` false
    /// hides `fill_at` from the host.
    fn serve(seen: &Seen, prompt: &'static [u32], asked: bool, chunks: usize, reports: bool) {
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(
                &Model {
                    exact_width: 8,
                    gpu_tokens: true,
                    hidden_rows: true,
                    ..Model::default()
                },
                8,
                7,
            )
            .expect("the pinned shape"),
        ));
        let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        target.prefill_chunks = chunks;
        target.stepped();
        target.reports_fill = reports;
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = LaneEngine::init(cfg, target, clock);
        let host = LaneHost::new(
            core,
            Info {
                lanes: 2,
                ..Info::default()
            },
        );
        let request = Request {
            prompt,
            max_tokens: 3,
            return_progress: asked,
            ..Request::default()
        };
        tensorfold_engine::engine::Engine::submit(
            &host,
            1,
            Box::new(request),
            Box::new(seen.clone()),
        )
        .expect("the queue");
        let host = host.start();
        seen.wait();
        host.stop();
    }

    /// Upstream `lane_host_progress_test.zig:88`.
    #[test]
    fn prompt_progress_a_chunked_fills_counts_rise_to_its_prompt_before_its_first_token_its_tokens_unchanged() {
        let off = Seen::new();
        serve(&off, &PROMPT32, false, 4, true);
        let on = Seen::new();
        serve(&on, &PROMPT32, true, 4, true);
        on.expect_rising(32, 4); // a count after each of the four calls, the last the whole prompt
        for p in &on.inner().counts {
            assert_eq!(0u32, p.cached);
        }
        assert_eq!(off.inner().tokens, on.inner().tokens);
    }

    /// Upstream `lane_host_progress_test.zig:100`.
    #[test]
    fn prompt_progress_none_without_return_progress_for_a_prompt_filled_in_one_call_or_without_fill_reports() {
        for (asked, chunks, reports) in [
            (false, 4usize, true),
            (true, 1, true),
            (true, 4, false),
        ] {
            let seen = Seen::new();
            serve(&seen, &PROMPT32, asked, chunks, reports);
            let g = seen.inner();
            assert_eq!(0, g.counts.len());
            assert_eq!(b'c', g.kinds[0]);
        }
    }

    struct NoopSink;

    impl EventSink for NoopSink {
        fn event(&mut self, _id: Id, _value: Event<'_>) {}
    }

    /// Upstream `lane_host_progress_test.zig:112`. The port's `progress::chunk`
    /// takes the stream's fill position as an argument instead of reading
    /// `job.stream.fill_at` through the host (label adaptation).
    #[test]
    fn prompt_progress_a_count_never_goes_back_a_restored_prefix_counts_once_and_the_end_is_sent_once() {
        let seen = Seen::new();
        let request = Box::new(Request {
            prompt: &PROMPT32,
            max_tokens: 1,
            return_progress: true,
            ..Request::default()
        });
        let mut stream = Stream::init(crate::stream::Spec::new(
            "p",
            &PROMPT32,
            1,
        ));
        stream.cached = 8;
        let mut job = LaneHost::progress_test_job(
            1,
            request,
            Box::new(seen.clone()),
            Box::new(stream),
        );
        crate::lane_host_progress::chunk(&mut job, 8, 32, 8); // the restored prefix alone: counted once
        for at in [8u32, 16, 12, 16, 24] {
            // 12: a pass requeued after its lane memory failed
            crate::lane_host_progress::chunk(&mut job, at, 32, 8);
        }
        crate::lane_host_progress::filled(&mut job);
        crate::lane_host_progress::filled(&mut job);
        let want = [
            Progress { done: 8, total: 32, cached: 8 },
            Progress { done: 16, total: 32, cached: 8 },
            Progress { done: 24, total: 32, cached: 8 },
            Progress { done: 32, total: 32, cached: 8 },
        ];
        assert_eq!(seen.inner().counts, want);
        let request2 = Box::new(Request {
            prompt: &PROMPT32,
            max_tokens: 1,
            return_progress: true,
            ..Request::default()
        });
        let stream2 = Stream::init(crate::stream::Spec::new("q", &PROMPT32, 1));
        let mut quiet = LaneHost::progress_test_job(
            2,
            request2,
            Box::new(NoopSink),
            Box::new(stream2),
        );
        crate::lane_host_progress::filled(&mut quiet); // one call, no count before it: no end either
        assert_eq!(0, quiet.progress_rows);
    }

    /// A lone driver that fills its prompt a call at a time, as Flash Next's
    /// does, and hands over after its first token.
    fn serve_lone(seen: &Seen, asked: bool) -> u32 {
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(
                &Model {
                    exact_width: 8,
                    gpu_tokens: true,
                    hidden_rows: true,
                    ..Model::default()
                },
                8,
                7,
            )
            .expect("the pinned shape"),
        ));
        let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        target.prefill_chunks = 4;
        target.stepped();
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let fake_ptr: *mut Fake = target;
        let core = LaneEngine::init(cfg, target, clock);
        let host = LaneHost::new(
            core,
            Info {
                lanes: 2,
                ..Info::default()
            },
        );
        let yields = Arc::new(AtomicU32::new(0));
        let y = Arc::clone(&yields);
        #[derive(Clone, Copy)]
        struct FakePtr(*mut Fake);
        // Safety: the pointer targets the leaked fake, touched only by the
        // lone run on the host's engine thread (the same discipline as the
        // lane_host lone test).
        unsafe impl Send for FakePtr {}
        fn run(
            fp: FakePtr,
            y: Arc<AtomicU32>,
            s: *mut Stream<'static>,
            mut hooks: LoneHooks<'_>,
        ) -> LoneOutcome {
            // Safety: the host's stream pointer and leaked fake, the lone
            // run's own.
            let f = unsafe { &mut *fp.0 };
            let be: &mut dyn Backend = f;
            loop {
                match be.prefill_step(s, 0) {
                    Ok(Some(true)) => {
                        y.fetch_add(1, Ordering::AcqRel);
                        if let Some(g) = hooks.prefill_yield.as_mut()
                            && g()
                        {
                            return Ok(false);
                        }
                    }
                    Ok(Some(false)) => break,
                    Ok(None) => break,
                    Err(e) => {
                        return Err(LoneFailure::Failed(e.to_string()));
                    }
                }
            }
            let position = unsafe { (*s).prompt_len as u64 };
            let handle = match be.first(s, position) {
                Ok(h) => h,
                Err(e) => return Err(LoneFailure::Failed(e.to_string())),
            };
            let token = match be.read(handle) {
                Ok(t) => t,
                Err(e) => return Err(LoneFailure::Failed(e.to_string())),
            };
            // Safety: commit takes the stream's own state.
            unsafe {
                if let Err(e) = (*s).commit(&[token], &[]) {
                    return Err(LoneFailure::Failed(e.to_string()));
                }
                let x = &mut *s;
                x.pending = x.context.last().copied();
                x.cache_len = x.prompt_len as u64; // as a backend's hand-over leaves it
            }
            (hooks.committed)();
            Ok(true)
        }
        let fp = FakePtr(fake_ptr);
        let y_run = Arc::clone(&y);
        let driver = LoneDriver {
            sampled: false,
            plain: true,
            logprobs: false,
            structures: false,
            images: false,
            min_budget: 0,
            resumes: false,
            run: Box::new(move |s, hooks| run(fp, Arc::clone(&y_run), s, hooks)),
        };
        let host = host.with_lone(driver);
        let request = Request {
            prompt: &PROMPT32,
            max_tokens: 3,
            return_progress: asked,
            ..Request::default()
        };
        tensorfold_engine::engine::Engine::submit(
            &host,
            1,
            Box::new(request),
            Box::new(seen.clone()),
        )
        .expect("the queue");
        let host = host.start();
        seen.wait();
        host.stop();
        yields.load(Ordering::Acquire)
    }

    /// Upstream `lane_host_progress_test.zig:183`.
    #[test]
    fn prompt_progress_a_lone_drivers_chunked_pass_counts_each_call_as_the_fill_queue_does() {
        let off = Seen::new();
        assert_eq!(3, serve_lone(&off, false));
        assert_eq!(0, off.inner().counts.len());
        let on = Seen::new();
        assert_eq!(3, serve_lone(&on, true));
        on.expect_rising(32, 4);
        assert_eq!(off.inner().tokens, on.inner().tokens);
    }
}

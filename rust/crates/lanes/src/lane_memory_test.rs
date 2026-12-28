//! Folded memory through the actual lane host: routed only when serving
//! learning, never a prompt of placeholders.
//!
//! Port of `zig/src/core/lane_memory_test.zig` (207 lines, 6 walks).

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use crate::backend::FixedClock;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::lane_host::LaneHost;
    use crate::lane_host_memory;
    use tensorfold_core::memory_api::{MemoryController, MemoryOp, MemoryResult, SnapHandle};
    use tensorfold_engine::{Engine as _, Event, EventSink, Id, Info, Reason, Request};

    const PROMPT: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
    const QUERY: [u32; 2] = [5, 9];

    #[derive(Clone)]
    struct Boxed(Arc<Mutex<BoxInner>>);

    #[derive(Default)]
    struct BoxInner {
        tokens: Vec<u32>,
        reason: Option<Reason>,
        memory_version: Option<u64>,
        message: String,
    }

    impl Boxed {
        fn new() -> Boxed {
            Boxed(Arc::new(Mutex::new(BoxInner::default())))
        }
        fn wait(&self) -> Reason {
            let until = std::time::Instant::now() + Duration::from_secs(10);
            loop {
                let g = self.0.lock().unwrap();
                if let Some(r) = g.reason {
                    return r;
                }
                assert!(std::time::Instant::now() < until, "Timeout");
                drop(g);
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        fn tokens(&self) -> Vec<u32> {
            self.0.lock().unwrap().tokens.clone()
        }
        fn reason(&self) -> Option<Reason> {
            self.0.lock().unwrap().reason
        }
        fn message(&self) -> String {
            self.0.lock().unwrap().message.clone()
        }
        fn memory_version(&self) -> Option<u64> {
            self.0.lock().unwrap().memory_version
        }
    }

    impl EventSink for Boxed {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            let mut g = self.0.lock().unwrap();
            match e {
                Event::Tokens(t) => g.tokens.extend_from_slice(t),
                Event::Finished(f) => {
                    g.reason = Some(f.reason);
                    g.memory_version = f.stats.memory_version;
                    g.message = f.message.clone();
                }
                _ => {}
            }
        }
    }

    #[derive(Default)]
    struct CtrlState {
        routed: u32,
        dropped: u32,
        execs: u32,
        handle: Option<(usize, u32)>,
        version: u64,
        units: bool,
    }

    #[derive(Clone)]
    struct Ctrl(Arc<Mutex<CtrlState>>);

    impl Ctrl {
        fn new(state: CtrlState) -> Ctrl {
            Ctrl(Arc::new(Mutex::new(state)))
        }
        fn with_handle(saved: usize, at: u32) -> Ctrl {
            Ctrl::new(CtrlState {
                handle: Some((saved, at)),
                units: true,
                ..CtrlState::default()
            })
        }
        fn with_units() -> Ctrl {
            Ctrl::new(CtrlState {
                units: true,
                ..CtrlState::default()
            })
        }
        fn routed(&self) -> u32 {
            self.0.lock().unwrap().routed
        }
        fn dropped(&self) -> u32 {
            self.0.lock().unwrap().dropped
        }
        fn execs(&self) -> u32 {
            self.0.lock().unwrap().execs
        }
    }

    impl MemoryController for Ctrl {
        fn has_units(&self) -> bool {
            self.0.lock().unwrap().units
        }
        fn route_and_compose(
            &mut self,
            _query_ids: &[u32],
        ) -> Result<Option<SnapHandle>, Box<dyn std::error::Error + Send + Sync>> {
            let mut s = self.0.lock().unwrap();
            s.routed += 1;
            Ok(s.handle.map(|(saved, at)| SnapHandle {
                saved: saved as *mut core::ffi::c_void,
                at,
            }))
        }
        fn drop_snap(&mut self, _snap: SnapHandle) {
            self.0.lock().unwrap().dropped += 1;
        }
        fn exec(&mut self, _op: &MemoryOp<'_>) -> MemoryResult {
            self.0.lock().unwrap().execs += 1;
            MemoryResult::default()
        }
        fn version(&self) -> Option<u64> {
            Some(self.0.lock().unwrap().version)
        }
    }

    fn model() -> Model<'static> {
        Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        }
    }

    /// One request through a lane host over the fake target (`reply`).
    fn reply(ctrl: Option<Ctrl>, serving: bool, b: &Boxed) {
        reply_priced(ctrl, serving, b, None);
    }

    /// `reply` on a host whose ledger holds `bytes`, a request costing its
    /// prompt rows and reply tokens (`None`: no ledger).
    fn reply_priced(ctrl: Option<Ctrl>, serving: bool, b: &Boxed, bytes: Option<u64>) {
        let cfg: &'static Config =
            Box::leak(Box::new(Config::new(&model(), 8, 7).expect("the pinned shape")));
        let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, target, clock);
        let mut host = LaneHost::new(
            core,
            Info {
                lanes: 2,
                folded_memory: serving,
                ..Info::default()
            },
        );
        if let Some(n) = bytes {
            host = host.with_ledger(n, |prompt_rows, max_tokens| {
                u64::from(prompt_rows) + u64::from(max_tokens)
            });
        }
        if let Some(c) = ctrl {
            host = host.with_folded_memory(Box::new(c));
        }
        let host = host.start();
        host.submit(
            1,
            Box::new(Request {
                prompt: &PROMPT,
                max_tokens: 12,
                memory_query: &QUERY,
                ..Request::default()
            }),
            Box::new(b.clone()),
        )
        .expect("the queue");
        b.wait();
        host.stop();
    }

    /// Mirrors `lane_memory_test.zig:107`.
    #[test]
    fn folded_memory_an_attached_bank_routes_only_when_the_engine_serves_learning_and_off_the_reply_is_mains() {
        let plain = Boxed::new();
        reply(None, false, &plain);
        // a bank attached without --slide: never asked, the reply unchanged
        let off_ctrl = Ctrl::with_units();
        let off = Boxed::new();
        reply(Some(off_ctrl.clone()), false, &off);
        assert_eq!(0, off_ctrl.routed());
        assert_eq!(plain.tokens(), off.tokens());
        assert_eq!(plain.reason(), off.reason());
        // serving learning: asked once; a miss changes nothing
        let on_ctrl = Ctrl::with_units();
        let on = Boxed::new();
        reply(Some(on_ctrl.clone()), true, &on);
        assert_eq!(1, on_ctrl.routed());
        assert_eq!(plain.tokens(), on.tokens());
        assert_eq!(plain.reason(), on.reason());
    }

    /// Mirrors `lane_memory_test.zig:124`.
    #[test]
    fn folded_memory_without_a_bank_the_in_flight_answer_takes_no_host_lock_between_rounds() {
        let cfg: &'static Config =
            Box::leak(Box::new(Config::new(&model(), 8, 7).expect("the pinned shape")));
        let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, target, clock);
        let host = Arc::new(LaneHost::new(
            core,
            Info {
                lanes: 2,
                ..Info::default()
            },
        ));
        let (tx, rx) = std::sync::mpsc::channel();
        let guard = host.lock();
        let answer_host = Arc::clone(&host);
        let thread = std::thread::spawn(move || {
            lane_host_memory::answer_one_in_flight(&answer_host);
            tx.send(true).unwrap();
        });
        let unblocked = rx.recv_timeout(Duration::from_secs(2)).is_ok();
        drop(guard);
        thread.join().unwrap();
        assert!(unblocked, "answer_one_in_flight waited for the host lock");
    }

    /// Mirrors `lane_memory_test.zig:150`.
    #[test]
    fn folded_memory_a_prefix_the_backend_cannot_restore_runs_the_requests_own_prompt_never_placeholders_as_text() {
        let plain = Boxed::new();
        reply(None, false, &plain);
        let saved: usize = 0x1000;
        let c = Ctrl::with_handle(saved, 4);
        let got = Boxed::new();
        reply(Some(c.clone()), true, &got);
        assert_eq!(1, c.routed());
        assert_eq!(1, c.dropped());
        assert_eq!(plain.tokens(), got.tokens());
        assert_eq!(plain.reason(), got.reason());
    }

    /// Mirrors `lane_memory_test.zig:169`.
    #[test]
    fn folded_memory_a_memory_prefix_is_priced_like_any_prompt_and_a_request_it_cannot_fit_is_refused_by_name() {
        // the plain request costs 8 + 12 = 20 of 40 bytes; with a 30-row prefix
        // it would cost 30 + 8 + 12 = 50
        let plain = Boxed::new();
        reply_priced(None, false, &plain, Some(40));
        assert_eq!(Some(Reason::Length), plain.reason());
        let c = Ctrl::with_handle(0x1000, 30);
        let got = Boxed::new();
        reply_priced(Some(c.clone()), true, &got, Some(40));
        assert_eq!(Some(Reason::Failed), got.reason());
        assert!(
            got.message()
                .starts_with("the memory prefix this request would run does not fit"),
            "{}",
            got.message()
        );
        assert_eq!(1, c.dropped());
        assert!(got.tokens().is_empty());
    }

    /// Mirrors `lane_memory_test.zig:181`.
    #[test]
    fn folded_memory_a_reply_reports_the_memory_version_its_routing_saw_and_none_when_learning_is_off() {
        let c = Ctrl::new(CtrlState {
            version: 41,
            ..CtrlState::default()
        });
        let on = Boxed::new();
        reply(Some(c.clone()), true, &on);
        assert_eq!(Some(41), on.memory_version());
        let off = Boxed::new();
        reply(Some(c), false, &off);
        assert_eq!(None, off.memory_version());
    }

    /// Mirrors `lane_memory_test.zig:191`.
    #[test]
    fn folded_memory_without_slide_no_holder_is_built_and_the_engine_thread_never_polls_a_memory_op() {
        assert!(!lane_host_memory::wanted("/models/qwen27", false));
        assert!(!lane_host_memory::wanted("", true));
        assert!(lane_host_memory::wanted("/models/qwen27", true));
        for slide in [false, true] {
            let cfg: &'static Config =
                Box::leak(Box::new(Config::new(&model(), 8, 7).expect("the pinned shape")));
            let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
            let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
            let core = crate::engine::Engine::init(cfg, target, clock);
            let mut host = LaneHost::new(
                core,
                Info {
                    lanes: 2,
                    ..Info::default()
                },
            );
            let ctrl = Ctrl::new(CtrlState::default());
            if slide {
                host = host.with_folded_memory(Box::new(ctrl.clone()));
            }
            let host = host.start();
            if !slide {
                // the plain loop was chosen at start: a bank attached later is
                // never polled
                host.attach_folded_memory(Box::new(ctrl.clone()));
                let answer_host = Arc::clone(&host);
                let (tx, rx) = std::sync::mpsc::channel();
                let thread = std::thread::spawn(move || {
                    let result = answer_host.memory_op(&MemoryOp::Stats);
                    tx.send(result.err).unwrap();
                });
                for _ in 0..200 {
                    if lane_host_memory::pending(&host) > 0 {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                std::thread::sleep(Duration::from_millis(30));
                assert_eq!(1, lane_host_memory::pending(&host));
                assert_eq!(0, ctrl.execs());
                host.stop();
                let err = rx.recv_timeout(Duration::from_secs(5)).expect("closed answer");
                assert_eq!(Some("the engine closed"), err);
                thread.join().unwrap();
            } else {
                let result = host.memory_op(&MemoryOp::Stats);
                assert!(result.err.is_none());
                assert_eq!(1, ctrl.execs());
                host.stop();
            }
        }
    }
}

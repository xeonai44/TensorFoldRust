//! The planner's verdict as the lane host's (`sched_host.zig`): which hold a
//! wait met, its one skip, a refusal's words.
//!
//! Port of `zig/src/families/deepseek_v41/sched_verdict.zig` (32 lines) and
//! `sched_verdict_test.zig` (222 lines): the pure/adapter tests, the real
//! planner's memory refusal, and the Rig-based lane-host/load-ledger walks
//! (submit over the fake piece backend, one admission pass under the mock
//! planner, finished sink, and the ledger's wait reasons and refusal count).

use crate::kv_sched::{Counts, Refusal, Short, Verdict as SchedVerdict};
use tensorfold_core::wait_reason::Wait;
use tensorfold_lanes::lane_rounds::Verdict as LaneVerdict;

/// The lane host's verdict for one not admitted; `before`/`after`: its
/// counts; `words`: this pass's refusal wording
/// (`sched_verdict.zig:7  pub fn held`).
pub fn held(
    v: SchedVerdict,
    before: &Counts,
    after: &Counts,
    words: &mut String,
) -> LaneVerdict {
    match v {
        SchedVerdict::Admit(_) => LaneVerdict::Admit, // sched_host records the admission first
        // the planner's own counters say which hold it met: the KV pool's
        // pages or the memory floor
        SchedVerdict::Wait => LaneVerdict::Wait(if after.pool_waits > before.pool_waits {
            Wait::KvPool
        } else {
            Wait::MemoryFloor
        }),
        SchedVerdict::Skip => LaneVerdict::Skip(Wait::PrefillConcurrent), // its one skip: a long prompt past the concurrent bound
        SchedVerdict::Refuse(r) => {
            *words = match r {
                Refusal::TooLarge => "the request needs more KV pool pages than the pool has".to_owned(),
                Refusal::Memory(m) => short(m),
            };
            LaneVerdict::Refuse
        }
    }
}

/// A memory refusal's words: the priced need against usable above the hard
/// floor, each in GiB with two decimals (`sched_verdict.zig:24  pub fn short`).
///
/// Port adaptation: Rust's float-to-int cast saturates where Zig
/// `@intFromFloat` traps on invalid floors, and `format!` aborts on
/// allocation failure instead of returning Zig's fallback sentence.
#[must_use]
pub fn short(m: Short) -> String {
    let gib = 1024.0 * 1024.0 * 1024.0;
    let floor = (m.floor_gib * gib) as i64;
    let above = (m.usable - floor).max(0); // usable less the floor; never below 0 GiB
    let need = m.need as f64 / gib;
    let have = above as f64 / gib;
    format!(
        "the prompt's prefill needs {need:.2} GiB but {have:.2} GiB is usable above the {floor:.2} GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
        floor = m.floor_gib
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_sched::{Floor, Job, Meminfo, Planner, PriceKnobs, Settings};
    use crate::kv_sched::{Admission, Counts as C};
    use std::sync::{Arc, Mutex};
    use tensorfold_core::load_ledger::{Capacity, LoadProducer, Pool, Requests, Work};
    use tensorfold_core::session_store::{Miss, Reason};
    use tensorfold_core::wait_reason::Failure;
    use tensorfold_engine::{
        Engine as _, Event, EventSink, Id, Info, Reason as ApiReason, Request,
    };
    use tensorfold_lanes::backend::FixedClock;
    use tensorfold_lanes::config::{Config, Model};
    use tensorfold_lanes::engine::Engine as LanesEngine;
    use tensorfold_lanes::fake::Fake;
    use tensorfold_lanes::lane_host::LaneHost;
    use tensorfold_lanes::lane_host_end::close_all;
    use tensorfold_lanes::lane_rounds::{
        self, Ask, Piece, Planner as RoundPlanner,
    };

    /// One finished event as its sink heard it (`Box` in upstream).
    #[derive(Clone, Default)]
    struct SinkBox(Arc<Mutex<SinkInner>>);

    #[derive(Default)]
    struct SinkInner {
        reason: Option<ApiReason>,
        message: String,
    }

    impl SinkBox {
        fn reason(&self) -> Option<ApiReason> {
            self.0.lock().unwrap().reason
        }
        fn message(&self) -> String {
            self.0.lock().unwrap().message.clone()
        }
    }

    impl EventSink for SinkBox {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            if let Event::Finished(f) = e {
                let mut g = self.0.lock().unwrap();
                g.reason = Some(f.reason);
                g.message = f.message;
            }
        }
    }

    /// The ledger's requests group as the tests read it (`Snapshot` in
    /// upstream; the host publishes through `tensorfold_core::load_ledger`'s
    /// `LoadProducer` seam here because lanes cannot depend on the server).
    #[derive(Clone, Copy, Default)]
    struct Snapshot {
        requests: Option<Requests>,
    }

    impl Snapshot {
        fn failed(&self, why: Failure) -> u64 {
            self.requests.map_or(0, |r| r.failures[why as usize])
        }
        fn waiting_by_reason(&self, why: Wait) -> u32 {
            self.requests.map_or(0, |r| r.waiting_by_reason[why as usize])
        }
    }

    #[derive(Clone, Default)]
    struct Capture(Arc<Mutex<Option<Requests>>>);

    impl Capture {
        fn read(&self) -> Snapshot {
            Snapshot {
                requests: *self.0.lock().unwrap(),
            }
        }
    }

    impl LoadProducer for Capture {
        fn publish(
            &self,
            requests: Option<Requests>,
            _work: Option<Work>,
            _capacity: Option<Capacity>,
        ) {
            *self.0.lock().unwrap() = requests;
        }
        fn publish_pool(&self, _pool: Pool) {}
    }

    /// The planner's side of `admit`, as `kv_sched.zig` answers: each verdict
    /// moves the counter the real planner moves.
    #[derive(Default)]
    struct MockPlanner {
        counts: Counts,
        /// What a request whose prompt starts with 2 waits for: the pool's pages or the memory floor.
        floor: bool,
    }

    impl MockPlanner {
        /// 1: a long prompt past the concurrent bound; 2: a hold; 3: more pages
        /// than the pool has; 4, 5: past the floor.
        fn verdict(&mut self, first: u32) -> SchedVerdict {
            match first {
                1 => {
                    self.counts.long_waits += 1;
                    SchedVerdict::Skip
                }
                2 => {
                    if self.floor {
                        self.counts.mem_waits += 1;
                    } else {
                        self.counts.pool_waits += 1;
                    }
                    SchedVerdict::Wait
                }
                4 | 5 => SchedVerdict::Refuse(Refusal::Memory(memory_short(first))),
                _ => SchedVerdict::Refuse(Refusal::TooLarge),
            }
        }
    }

    impl RoundPlanner for MockPlanner {
        fn begin_admit(&mut self) {}
        fn admit(&mut self, ask: Ask) -> (LaneVerdict, String) {
            let before = self.counts.clone();
            let v = self.verdict(ask.prompt[0]);
            let mut words = String::new();
            let out = held(v, &before, &self.counts, &mut words);
            (out, words)
        }
        fn admitted(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn arm(&mut self, _key: usize) {}
        fn began(&mut self, _key: usize, _damaged: bool) {}
        fn plan(&mut self, pieces: &mut Vec<Piece>, finals: &mut Vec<usize>) -> Result<(), String> {
            pieces.clear();
            finals.clear();
            Ok(())
        }
        fn left(&mut self, _key: usize) {}
        fn after(&mut self, _piece_s: f64, _decode_s: f64) {}
    }

    /// A lane host on the fake piece backend whose admission pass the test
    /// steps itself, with a load producer attached.
    struct Rig {
        host: Arc<LaneHost>,
        planner: MockPlanner,
        capture: Capture,
    }

    impl Rig {
        fn init() -> Rig {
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
                .expect("the test config"),
            ));
            let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
            let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
            let core = LanesEngine::init(cfg, fake.piece_backend(), clock);
            let host = Arc::new(LaneHost::new(
                core,
                Info {
                    lanes: 2,
                    ..Info::default()
                },
            ));
            let capture = Capture::default();
            host.attach_load(Some(Arc::new(capture.clone())));
            Rig {
                host,
                planner: MockPlanner::default(),
                capture,
            }
        }

        fn deinit(self) {
            close_all(&self.host);
            self.host.attach_load(None);
            self.host.stop();
        }

        fn submit(&self, id: Id, request: Request<'static>, sink: &SinkBox) {
            self.host
                .submit(id, Box::new(request), Box::new(sink.clone()))
                .expect("the queue");
        }

        fn step(&mut self) {
            let admitted = lane_rounds::admit_pass(&self.host, &mut self.planner);
            assert!(admitted.is_empty(), "the mock planner admits none");
        }

        fn read(&self) -> Snapshot {
            self.capture.read()
        }
    }

    fn waiting(s: Snapshot, w: Wait) -> u32 {
        s.waiting_by_reason(w)
    }

    const GIB: i64 = 1 << 30;

    /// The mock's memory refusals: 3 GiB priced against a 6 GiB floor; usable
    /// 8.25 GiB (4) or 6.5 GiB (5).
    fn memory_short(first: u32) -> Short {
        Short {
            usable: if first == 4 {
                8 * GIB + GIB / 4
            } else {
                6 * GIB + GIB / 2
            },
            need: 3 * GIB,
            floor_gib: 6.0,
        }
    }

    const LONG: [u32; 4] = [1, 5, 9, 2];
    const PAGES: [u32; 4] = [2, 6, 5, 3];
    const HUGE: [u32; 4] = [3, 5, 8, 9];
    const FLOOR_A: [u32; 4] = [4, 5, 8, 9];
    const FLOOR_B: [u32; 4] = [5, 5, 8, 9];

    /// Mirrors `sched_verdict_test.zig:136` test "wait reason ledger:
    /// DeepSeek's long-prompt skip, KV pool wait and memory floor wait reach
    /// the ledger as theirs".
    #[test]
    fn wait_reason_ledger_deepseek_s_long_prompt_skip_kv_pool_wait_and_memory_floor_wait_reach_the_ledger_as_theirs() {
        let mut r = Rig::init();
        let a = SinkBox::default();
        let b = SinkBox::default();
        r.submit(
            1,
            Request {
                prompt: &LONG,
                max_tokens: 4,
                ..Request::default()
            },
            &a,
        );
        r.submit(
            2,
            Request {
                prompt: &PAGES,
                max_tokens: 4,
                ..Request::default()
            },
            &b,
        );
        r.step();
        let s = r.read();
        assert_eq!(2, s.requests.expect("requests group").waiting);
        assert_eq!(1, waiting(s, Wait::PrefillConcurrent));
        assert_eq!(1, waiting(s, Wait::KvPool));
        assert_eq!(0, waiting(s, Wait::MemoryFloor));
        assert_eq!(0, waiting(s, Wait::EngineBusy));
        r.planner.floor = true; // the same request now waits for the memory floor, not the pool
        r.step();
        let s = r.read();
        assert_eq!(1, waiting(s, Wait::MemoryFloor));
        assert_eq!(0, waiting(s, Wait::MemoryPressure)); // the floor is never pressure
        assert_eq!(0, waiting(s, Wait::KvPool));
        assert_eq!(1, waiting(s, Wait::PrefillConcurrent));
        assert_eq!(0, s.failed(Failure::PlannerRefused));
        r.deinit();
    }

    /// Mirrors `sched_verdict_test.zig:154` test "wait reason ledger:
    /// DeepSeek's refusal ends the request with its words and counts as
    /// planner_refused".
    #[test]
    fn wait_reason_ledger_deepseek_s_refusal_ends_the_request_with_its_words_and_counts_as_planner_refused() {
        let mut r = Rig::init();
        let sink = SinkBox::default();
        r.submit(
            1,
            Request {
                prompt: &HUGE,
                max_tokens: 4,
                ..Request::default()
            },
            &sink,
        );
        assert_eq!(0, r.read().failed(Failure::PlannerRefused));
        r.step();
        assert_eq!(Some(ApiReason::Failed), sink.reason());
        assert_eq!(
            "the request needs more KV pool pages than the pool has",
            sink.message()
        );
        let s = r.read();
        assert_eq!(1, s.failed(Failure::PlannerRefused));
        assert_eq!(0, s.requests.expect("requests group").waiting);
        r.deinit();
    }

    /// Mirrors `sched_verdict_test.zig:169` test "wait reason ledger:
    /// DeepSeek's memory refusals in one pass each keep their own GiB words".
    #[test]
    fn wait_reason_ledger_deepseek_s_memory_refusals_in_one_pass_each_keep_their_own_gib_words() {
        let mut r = Rig::init();
        let a = SinkBox::default();
        let b = SinkBox::default();
        r.submit(
            1,
            Request {
                prompt: &FLOOR_A,
                max_tokens: 4,
                ..Request::default()
            },
            &a,
        );
        r.submit(
            2,
            Request {
                prompt: &FLOOR_B,
                max_tokens: 4,
                ..Request::default()
            },
            &b,
        );
        r.step();
        assert_eq!(Some(ApiReason::Failed), a.reason());
        assert_eq!(
            "the prompt's prefill needs 3.00 GiB but 2.25 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
            a.message()
        );
        assert_eq!(
            "the prompt's prefill needs 3.00 GiB but 0.50 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
            b.message()
        );
        assert_eq!(2, r.read().failed(Failure::PlannerRefused));
        r.deinit();
    }

    fn admits() -> SchedVerdict {
        SchedVerdict::Admit(Admission {
            need: 1,
            hit: None,
            miss: Miss {
                reason: Reason::Cold,
                shared: 0,
                resumed: 0,
            },
        })
    }

    /// Port-added from `sched_verdict_test.zig`'s planner side: every verdict
    /// kind maps to the lane host's wait/tag and refusal words.
    #[test]
    fn held_maps_wait_skip_refuse_and_words() {
        let before = C::default();
        let mut words = String::new();
        assert_eq!(LaneVerdict::Admit, held(admits(), &before, &before, &mut words));
        assert_eq!(
            LaneVerdict::Wait(Wait::MemoryFloor),
            held(SchedVerdict::Wait, &before, &before, &mut words)
        );
        let mut after = before.clone();
        after.pool_waits += 1;
        assert_eq!(
            LaneVerdict::Wait(Wait::KvPool),
            held(SchedVerdict::Wait, &before, &after, &mut words)
        );
        assert_eq!(
            LaneVerdict::Skip(Wait::PrefillConcurrent),
            held(SchedVerdict::Skip, &before, &before, &mut words)
        );
        assert_eq!(
            LaneVerdict::Refuse,
            held(SchedVerdict::Refuse(Refusal::TooLarge), &before, &before, &mut words)
        );
        assert_eq!(
            "the request needs more KV pool pages than the pool has",
            words
        );
        let m = Short {
            usable: 8 * (1i64 << 30) + (1i64 << 28),
            need: 3 * (1i64 << 30),
            floor_gib: 6.0,
        };
        assert_eq!(
            LaneVerdict::Refuse,
            held(SchedVerdict::Refuse(Refusal::Memory(m)), &before, &before, &mut words)
        );
        assert_eq!(
            "the prompt's prefill needs 3.00 GiB but 2.25 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
            words
        );
    }

    /// Mirrors `sched_verdict_test.zig:181` test "wait reason ledger:
    /// DeepSeek's memory refusals in one pass each keep their own GiB words"
    /// at the wording layer.
    #[test]
    fn memory_refusals_in_one_pass_keep_own_gib_words() {
        let gib = 1i64 << 30;
        let a = Short {
            usable: 8 * gib + gib / 4,
            need: 3 * gib,
            floor_gib: 6.0,
        };
        let b = Short {
            usable: 6 * gib + gib / 2,
            need: 3 * gib,
            floor_gib: 6.0,
        };
        assert_eq!(
            "the prompt's prefill needs 3.00 GiB but 2.25 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
            short(a)
        );
        assert_eq!(
            "the prompt's prefill needs 3.00 GiB but 0.50 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
            short(b)
        );
        // usable below the floor saturates at 0 GiB, never negative
        let low = Short {
            usable: 5 * gib,
            need: gib,
            floor_gib: 6.0,
        };
        assert_eq!(
            "the prompt's prefill needs 1.00 GiB but 0.00 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
            short(low)
        );
    }

    /// Mirrors `sched_verdict_test.zig:197` test "memory refusal words: the
    /// real planner's refusal reports priced need, usable above the floor and
    /// the floor".
    #[test]
    fn real_planner_memory_refusal_reports_need_usable_and_floor() {
        let gib = 1i64 << 30;
        let mut s = Settings {
            floor: Some(Floor {
                hard_gib: 6.0,
                refuse_s: 30.0,
                ..Floor::default()
            }),
            price: PriceKnobs {
                chunk_gib: 1.0,
                host_gib: 0.0,
                index_gib: 2.0,
                budget_mib: 256,
                index_positions: 32768,
                ..PriceKnobs::default()
            },
            ..Settings::default()
        };
        s.adapt = None;
        let mut p = Planner::new(s);
        // usable = MemFree 8.75 GiB (no page cache credit); 32768 prompt rows priced 1 GiB once + 2 GiB index = 3 GiB
        let mi = Meminfo {
            free: 8 * gib + 3 * gib / 4,
            available: 8 * gib + 3 * gib / 4,
            dirty: 0,
            writeback: 0,
            mapped: 0,
        };
        let job = Job {
            key: 7,
            n: 32769,
            max_new: 4,
            submitted: 0.0,
        };
        for (i, now) in [0.0f64, 31.0].into_iter().enumerate() {
            let mut round = p.begin_admit();
            let before = p.counts.clone();
            let v = p.admit(&mut round, job, None, now, Some(mi)).unwrap();
            let mut words = String::new();
            let out = held(v, &before, &p.counts, &mut words);
            if i == 0 {
                assert_eq!(LaneVerdict::Wait(Wait::MemoryFloor), out); // nothing refused before refuse_s
                continue;
            }
            assert_eq!(LaneVerdict::Refuse, out);
            assert_eq!(
                "the prompt's prefill needs 3.00 GiB but 2.75 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
                words
            );
        }
        assert_eq!(1, p.counts.mem_refused);
    }
}

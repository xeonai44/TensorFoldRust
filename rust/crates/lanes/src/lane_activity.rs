//! A backend observes owned engine work without holding an idle wait open as
//! an operation, and owns weight restoration/release around it.
//!
//! Port of `zig/src/core/lane_activity.zig` (64 lines). Upstream's context
//! pointers and function tables are safe boxed closures here; the host still
//! decides where a work scope begins and ends and when an idle release may run.

/// Owned work activity: `begin` when the host enters a round, `end` when the
/// round finishes or before an idle wait.
///
/// Upstream: `lane_activity.zig:2  pub const Activity`.
pub struct Activity {
    begin: Box<dyn Fn() + Send + Sync>,
    end: Box<dyn Fn() + Send + Sync>,
}

impl Activity {
    /// An activity whose `begin`/`end` callbacks mark one owned work scope.
    pub fn new(
        begin: impl Fn() + Send + Sync + 'static,
        end: impl Fn() + Send + Sync + 'static,
    ) -> Activity {
        Activity {
            begin: Box::new(begin),
            end: Box::new(end),
        }
    }

    /// Enter one owned work scope: `begin` runs now, `end` when the scope ends
    /// or drops.
    ///
    /// Upstream: `lane_activity.zig:12  pub fn enter`.
    pub fn enter(&self) -> Scope<'_> {
        (self.begin)();
        Scope {
            activity: Some(self),
        }
    }
}

/// One entered work scope; `end` is idempotent and also runs on drop.
///
/// Upstream: `lane_activity.zig:7  pub const Scope`.
pub struct Scope<'a> {
    activity: Option<&'a Activity>,
}

impl Scope<'_> {
    /// Finish the scope, calling `end` once.
    ///
    /// Upstream: `lane_activity.zig:9  pub fn end`.
    pub fn end(&mut self) {
        if let Some(a) = self.activity.take() {
            (a.end)();
        }
    }

    /// Whether this scope still owns un-ended work.
    pub fn is_active(&self) -> bool {
        self.activity.is_some()
    }
}

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        self.end();
    }
}

/// A family's optional weight owner: submission restores before queueing, and
/// the idle engine may release.
///
/// Upstream: `lane_activity.zig:17  pub const WeightRelease`.
pub struct WeightRelease {
    pub restore: Box<dyn Fn() -> Result<(), String> + Send + Sync>,
    pub idle: Box<dyn Fn() + Send + Sync>,
}

impl WeightRelease {
    /// A weight owner whose `restore` puts the weights back before admission
    /// and whose `idle` releases them at true idle.
    pub fn new(
        restore: impl Fn() -> Result<(), String> + Send + Sync + 'static,
        idle: impl Fn() + Send + Sync + 'static,
    ) -> WeightRelease {
        WeightRelease {
            restore: Box::new(restore),
            idle: Box::new(idle),
        }
    }
}

/// A backend hears the error that failed a round or request; the message each
/// stream receives does not depend on it.
///
/// Upstream: `lane_activity.zig:58  pub const Failure`.
pub struct Failure {
    pub call: Box<dyn Fn(&str) + Send + Sync>,
}

impl Failure {
    /// A failure observer over the error's owned text (the port's error name
    /// or message).
    pub fn new(call: impl Fn(&str) + Send + Sync + 'static) -> Failure {
        Failure {
            call: Box::new(call),
        }
    }
}

/// The refusal a failed weight restore gives admission (upstream's
/// `error.Busy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Busy;

/// What still keeps the host from true idle: work lists, the core's live
/// streams, and the host's extra queues.
///
/// Upstream: `lane_activity.zig:40  pub fn idle` (its work and extra terms).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BusyState {
    pub queued: usize,
    pub admitted: usize,
    pub filling: usize,
    pub cancels: usize,
    pub active: usize,
    pub scores: usize,
    pub mem_ops: usize,
    pub lesson_open: bool,
    pub lessons: usize,
}

impl BusyState {
    /// Work lists or live streams hold the engine.
    pub fn work(&self) -> bool {
        self.queued != 0
            || self.admitted != 0
            || self.filling != 0
            || self.cancels != 0
            || self.active != 0
    }

    /// Extra queues (scores, memory ops, lessons) hold the engine.
    pub fn extra(&self) -> bool {
        self.scores != 0 || self.mem_ops != 0 || self.lesson_open || self.lessons != 0
    }

    /// No work and no extra queue is present.
    pub fn is_idle(&self) -> bool {
        !self.work() && !self.extra()
    }
}

/// Whether the weight owner may release now: the host is not closing and is
/// entirely idle.
///
/// Upstream: `lane_activity.zig:39  pub fn idle` (the closing and list tests).
pub fn idle_ready(busy: &BusyState, closing: bool) -> bool {
    !closing && busy.is_idle()
}

/// Restore before any queued work that reads weights, including scoring and
/// folded-memory compilation. A refused restore logs and refuses admission.
///
/// Upstream: `lane_activity.zig:31  pub fn restoreWork`.
pub fn restore_work(weight_release: Option<&WeightRelease>) -> Result<(), Busy> {
    let Some(r) = weight_release else {
        return Ok(());
    };
    if let Err(err) = (r.restore)() {
        eprintln!("lane host: weight restoration refused admission ({err})");
        return Err(Busy);
    }
    Ok(())
}

/// Restore before a submission joins the queue and refuse if exact bytes
/// cannot return. The port's queued job is dropped on this error by `submit`.
///
/// Upstream: `lane_activity.zig:26  pub fn restore`.
pub fn restore(weight_release: Option<&WeightRelease>) -> Result<(), Busy> {
    restore_work(weight_release)
}

/// Release only an entirely idle host; the caller holds the host lock so
/// submission cannot slip into this episode.
///
/// Upstream: `lane_activity.zig:39  pub fn idle`.
pub fn idle(weight_release: Option<&WeightRelease>, closing: bool, busy: &BusyState) {
    let Some(r) = weight_release else {
        return;
    };
    if !idle_ready(busy, closing) {
        return;
    }
    (r.idle)();
}

/// Finish an owned work activity, release only at true idle, then give learned
/// rows one idle turn.
///
/// Upstream: `lane_activity.zig:35  pub fn idleRows`.
pub fn idle_rows(
    scope: &mut Scope<'_>,
    weight_release: Option<&WeightRelease>,
    closing: bool,
    busy: &BusyState,
    rows_idle: impl FnOnce() -> bool,
) -> bool {
    scope.end();
    idle(weight_release, closing, busy);
    rows_idle()
}

/// Tell the backend's failure observer about an error that failed a round or
/// request.
///
/// Upstream: `lane_activity.zig:53` (`lane_host_end.zig:52  failed`).
pub fn failed(failure: Option<&Failure>, text: &str) {
    if let Some(f) = failure {
        (f.call)(text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    /// Upstream: `lane_activity.zig`'s Scope: enter and end once, end idempotent,
    /// drop ends an un-ended scope.
    #[test]
    fn activity_scope_enters_and_ends_once_including_on_drop() {
        let active = Arc::new(AtomicU32::new(0));
        let begins = Arc::new(AtomicUsize::new(0));
        let ends = Arc::new(AtomicUsize::new(0));
        let a = {
            let (active, begins, ends) = (active.clone(), begins.clone(), ends.clone());
            let active_end = active.clone();
            Activity::new(
                move || {
                    begins.fetch_add(1, Ordering::AcqRel);
                    active.fetch_add(1, Ordering::AcqRel);
                },
                move || {
                    ends.fetch_add(1, Ordering::AcqRel);
                    assert_eq!(1, active_end.fetch_sub(1, Ordering::AcqRel));
                },
            )
        };
        {
            let mut s = a.enter();
            assert!(s.is_active());
            assert_eq!(1, begins.load(Ordering::Acquire));
            assert_eq!(1, active.load(Ordering::Acquire));
            s.end();
            assert!(!s.is_active());
            s.end(); // idempotent
        }
        assert_eq!(1, ends.load(Ordering::Acquire));
        assert_eq!(0, active.load(Ordering::Acquire));
        {
            let _s = a.enter();
            assert_eq!(2, begins.load(Ordering::Acquire));
        }
        assert_eq!(2, ends.load(Ordering::Acquire));
        assert_eq!(0, active.load(Ordering::Acquire));
    }

    /// Upstream: `restore_work` refuses with Busy and `restore` drops the queued
    /// job when the restore fails.
    #[test]
    fn weight_restore_refuses_admission_on_failure_and_passes_without_an_owner() {
        assert_eq!(Ok(()), restore_work(None));
        assert_eq!(Ok(()), restore(None));
        let calls = Arc::new(AtomicUsize::new(0));
        let ok = {
            let calls = calls.clone();
            WeightRelease::new(
                move || {
                    calls.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                },
                || {},
            )
        };
        assert_eq!(Ok(()), restore(Some(&ok)));
        assert_eq!(1, calls.load(Ordering::Acquire));
        let refused = WeightRelease::new(|| Err("RestoreFailed".into()), || {});
        assert_eq!(Err(Busy), restore_work(Some(&refused)));
        assert_eq!(Err(Busy), restore(Some(&refused)));
    }

    /// Upstream: `lane_activity.zig:39  pub fn idle` — only an entirely idle,
    /// non-closing host releases weights.
    #[test]
    fn weight_release_runs_only_at_true_idle_and_never_while_closing() {
        let releases = Arc::new(AtomicUsize::new(0));
        let r = {
            let releases = releases.clone();
            WeightRelease::new(
                || Ok(()),
                move || {
                    releases.fetch_add(1, Ordering::AcqRel);
                },
            )
        };
        let busy = BusyState::default();
        assert!(busy.is_idle() && idle_ready(&busy, false));
        for mutate in [
            (|b: &mut BusyState| b.queued = 1) as fn(&mut BusyState),
            |b| b.admitted = 1,
            |b| b.filling = 1,
            |b| b.cancels = 1,
            |b| b.active = 1,
            |b| b.scores = 1,
            |b| b.mem_ops = 1,
            |b| b.lesson_open = true,
            |b| b.lessons = 1,
        ] {
            let mut b = BusyState::default();
            mutate(&mut b);
            assert!(!b.is_idle(), "{b:?}");
            idle(Some(&r), false, &b);
            assert_eq!(0, releases.load(Ordering::Acquire), "{b:?}");
        }
        idle(Some(&r), true, &busy); // closing
        assert_eq!(0, releases.load(Ordering::Acquire));
        idle(Some(&r), false, &busy);
        assert_eq!(1, releases.load(Ordering::Acquire));
        idle(None, false, &busy);
        assert_eq!(1, releases.load(Ordering::Acquire));
    }

    /// Upstream: `idleRows` ends the scope, releases at idle, then lets the rows
    /// writer take one turn.
    #[test]
    fn idle_rows_ends_the_scope_releases_and_gives_rows_one_turn() {
        let order = Arc::new(std::sync::Mutex::new(Vec::<&'static str>::new()));
        let o1 = order.clone();
        let activity = Activity::new(|| {}, move || o1.lock().unwrap().push("end"));
        let o2 = order.clone();
        let release = WeightRelease::new(
            || Ok(()),
            move || o2.lock().unwrap().push("release"),
        );
        let o3 = order.clone();
        let mut scope = activity.enter();
        let rows = idle_rows(
            &mut scope,
            Some(&release),
            false,
            &BusyState::default(),
            move || {
                o3.lock().unwrap().push("rows");
                true
            },
        );
        assert!(rows);
        assert_eq!(*order.lock().unwrap(), ["end", "release", "rows"]);
    }

    /// Upstream: a failed round or request reaches the failure observer with the
    /// error's name while the stream's finished message is chosen by its caller.
    #[test]
    fn failure_observer_hears_the_error_text() {
        let heard = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let h = heard.clone();
        let f = Failure::new(move |text| h.lock().unwrap().push(text.to_string()));
        failed(Some(&f), "GpuFailed");
        failed(None, "ignored");
        assert_eq!(*heard.lock().unwrap(), ["GpuFailed"]);
    }

    // ------------------------------------------------------------------
    // The real lane host: blocked prefill is owned work, submission restores
    // weights, a failed round/request reaches the failure observer.

    use crate::backend::FixedClock;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::lane_host::LaneHost;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};
    use tensorfold_engine::{
        Engine as _, Event, EventSink, Id, Info, Reason, Request, Sampling, SubmitError,
    };

    #[derive(Default)]
    struct ReplyInner {
        done: bool,
        reason: Option<Reason>,
        tokens: Vec<u32>,
        message: String,
    }

    #[derive(Clone, Default)]
    struct Reply(Arc<Mutex<ReplyInner>>);

    impl EventSink for Reply {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            let mut g = self.0.lock().unwrap();
            match e {
                Event::Tokens(t) => g.tokens.extend_from_slice(t),
                Event::Finished(f) => {
                    g.done = true;
                    g.reason = Some(f.reason);
                    g.message = f.message;
                }
                _ => {}
            }
        }
    }

    impl Reply {
        fn done(&self) -> Option<Reason> {
            self.0.lock().unwrap().reason
        }
        fn wait(&self) -> Reason {
            let until = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(r) = self.done() {
                    return r;
                }
                assert!(Instant::now() < until, "RequestTimedOut");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        fn message(&self) -> String {
            self.0.lock().unwrap().message.clone()
        }
    }

    fn core_for_test(model: Model<'static>, setup: impl FnOnce(&mut Fake)) -> crate::engine::Engine<'static> {
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(&model, 8, 7).expect("the test config"),
        ));
        let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        setup(fake);
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        crate::engine::Engine::init(cfg, fake, clock)
    }

    fn wait_flag(flag: &AtomicBool) {
        let until = Instant::now() + Duration::from_secs(5);
        while !flag.load(Ordering::Acquire) {
            assert!(Instant::now() < until, "FixtureTimedOut");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn blocked_fake(
        entered: Arc<AtomicBool>,
        release: Arc<AtomicBool>,
        unowned: Arc<AtomicBool>,
        active: Arc<AtomicU32>,
    ) -> impl FnOnce(&mut Fake) {
        move |f: &mut Fake| {
            f.prefill_hook = Some(Box::new(move |_| {
                unowned.store(active.load(Ordering::Acquire) == 0, Ordering::Release);
                entered.store(true, Ordering::Release);
                while !release.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }));
        }
    }

    /// Upstream: `lane_activity_test.zig:43  test "lane activity: a real blocked
    /// prefill is owned until completion and idle stop releases the scope"`.
    #[test]
    fn a_real_blocked_prefill_is_owned_until_completion_and_idle_stop_releases_the_scope() {
        let active = Arc::new(AtomicU32::new(0));
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let unowned = Arc::new(AtomicBool::new(false));
        let (a, b) = (active.clone(), active.clone());
        let activity = Activity::new(
            move || {
                a.fetch_add(1, Ordering::AcqRel);
            },
            move || {
                assert_eq!(1, b.fetch_sub(1, Ordering::AcqRel));
            },
        );
        let core = core_for_test(
            Model::default(),
            blocked_fake(
                entered.clone(),
                release.clone(),
                unowned.clone(),
                active.clone(),
            ),
        );
        let host = LaneHost::new(core, Info::default())
            .with_activity(activity)
            .start();
        let reply = Reply::default();
        let req: &'static [u32] = Box::leak(vec![1u32, 2, 3].into_boxed_slice());
        host.submit(
            1,
            Box::new(Request {
                prompt: req,
                max_tokens: 1,
                ..Request::default()
            }),
            Box::new(reply.clone()),
        )
        .expect("the queue");
        wait_flag(&entered);
        assert!(!unowned.load(Ordering::Acquire));
        assert_eq!(1, active.load(Ordering::Acquire));
        release.store(true, Ordering::Release);
        let _ = reply.wait();
        host.stop();
        assert_eq!(0, active.load(Ordering::Acquire));
    }

    /// Upstream: `lane_activity_test.zig:138  test "weight release: submission
    /// restores before blocked prefill and a failed restore admits no work"`.
    #[test]
    fn weight_release_submission_restores_before_blocked_prefill_and_a_failed_restore_admits_no_work() {
        let active = Arc::new(AtomicU32::new(0));
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let unowned = Arc::new(AtomicBool::new(false));
        let released = Arc::new(AtomicBool::new(true));
        let restore_calls = Arc::new(AtomicUsize::new(0));
        let idle_calls = Arc::new(AtomicUsize::new(0));
        let (a, b) = (active.clone(), active.clone());
        let (rc, ic, rel) = (restore_calls.clone(), idle_calls.clone(), released.clone());
        let (active_idle, released_idle) = (active.clone(), released.clone());
        let activity = Activity::new(
            move || {
                a.fetch_add(1, Ordering::AcqRel);
            },
            move || {
                assert_eq!(1, b.fetch_sub(1, Ordering::AcqRel));
            },
        );
        let weights = WeightRelease::new(
            move || {
                rc.fetch_add(1, Ordering::AcqRel);
                rel.store(false, Ordering::Release);
                Ok(())
            },
            move || {
                assert_eq!(0, active_idle.load(Ordering::Acquire));
                ic.fetch_add(1, Ordering::AcqRel);
                released_idle.store(true, Ordering::Release);
            },
        );
        let core = core_for_test(
            Model::default(),
            blocked_fake(
                entered.clone(),
                release.clone(),
                unowned.clone(),
                active.clone(),
            ),
        );
        let host = LaneHost::new(core, Info::default())
            .with_activity(activity)
            .with_weight_release(weights)
            .start();
        let reply = Reply::default();
        let req: &'static [u32] = Box::leak(vec![1u32, 2, 3].into_boxed_slice());
        host.submit(
            1,
            Box::new(Request {
                prompt: req,
                max_tokens: 1,
                ..Request::default()
            }),
            Box::new(reply.clone()),
        )
        .expect("the queue");
        wait_flag(&entered);
        assert_eq!(1, restore_calls.load(Ordering::Acquire));
        // upstream lane_activity_test.zig:150-153: idle releases never grow
        // while a restored request is blocked in its prompt pass (a release
        // before the submission's restore is not this request's)
        let idle_before = idle_calls.load(Ordering::Acquire);
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert_eq!(idle_before, idle_calls.load(Ordering::Acquire));
        assert!(!released.load(Ordering::Acquire));
        release.store(true, Ordering::Release);
        let _ = reply.wait();
        host.stop();

        // a failed restore refuses admission with Busy and starts no stream
        let rejected_entered = Arc::new(AtomicBool::new(false));
        let rejected_release = Arc::new(AtomicBool::new(true));
        let rejected_active = Arc::new(AtomicU32::new(0));
        let rejected_unowned = Arc::new(AtomicBool::new(false));
        let broken_calls = Arc::new(AtomicUsize::new(0));
        let bc = broken_calls.clone();
        let broken = WeightRelease::new(
            move || {
                bc.fetch_add(1, Ordering::AcqRel);
                Err("RestoreFailed".into())
            },
            || {},
        );
        let core = core_for_test(
            Model::default(),
            blocked_fake(
                rejected_entered.clone(),
                rejected_release.clone(),
                rejected_unowned.clone(),
                rejected_active.clone(),
            ),
        );
        let refused = LaneHost::new(core, Info::default())
            .with_weight_release(broken)
            .start();
        let reply = Reply::default();
        assert_eq!(
            Err(SubmitError::Busy),
            tensorfold_engine::Engine::submit(
                refused.as_ref(),
                2,
                Box::new(Request {
                    prompt: req,
                    max_tokens: 1,
                    ..Request::default()
                }),
                Box::new(reply.clone()),
            )
        );
        assert_eq!(1, broken_calls.load(Ordering::Acquire));
        assert!(!rejected_entered.load(Ordering::Acquire));
        assert_eq!(0, rejected_active.load(Ordering::Acquire));
        refused.stop();
    }

    /// Upstream: `lane_activity_test.zig:93` — a failed request reaches the
    /// failure observer while its stream keeps the backend's words.
    #[test]
    fn a_failed_request_reaches_the_failure_hook_while_its_stream_keeps_the_words() {
        let heard = Arc::new(Mutex::new(Vec::<String>::new()));
        let h = heard.clone();
        let failure = Failure::new(move |text| h.lock().unwrap().push(text.to_string()));
        let core = core_for_test(
            Model {
                exact_width: 8,
                gpu_tokens: true,
                hidden_rows: true,
                ..Model::default()
            },
            |f| f.refuse_sampled = true,
        );
        let host = LaneHost::new(core, Info::default())
            .with_failure(failure)
            .start();
        let reply = Reply::default();
        let req: &'static [u32] = Box::leak(vec![2u32, 7, 1, 8].into_boxed_slice());
        host.submit(
            1,
            Box::new(Request {
                prompt: req,
                max_tokens: 48,
                sampling: Some(Sampling {
                    seed: 3,
                    temperature: 0.7,
                    top_k: 5,
                    ..Sampling::default()
                }),
                ..Request::default()
            }),
            Box::new(reply.clone()),
        )
        .expect("the queue");
        assert_eq!(Reason::Failed, reply.wait());
        assert_eq!("sampling refused", reply.message());
        assert_eq!(1, heard.lock().unwrap().len());
        assert!(heard.lock().unwrap()[0].contains("sampling refused"));
        host.stop();
    }
}

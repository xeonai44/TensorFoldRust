//! An engine thread that fails initialization closes admission and ends all
//! queued work.
//!
//! Port of `zig/src/core/lane_thread.zig` (14 lines): `start` runs the engine
//! thread's id registration, then the optional `on_thread` initializer; a
//! failure closes the host, records the error name as the halt reason, wakes
//! the engine thread and ends every queued/filling/running job.

use std::sync::Arc;

use crate::lane_host::LaneHost;

/// Run `h`'s optional per-thread initializer on the engine thread; false when
/// it failed and the host already ended its queued work.
///
/// Upstream: `lane_thread.zig:3  pub fn start`.
pub(crate) fn start(h: &Arc<LaneHost>) -> bool {
    h.engine_status_start();
    let init = h
        .on_thread
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    let Some(init) = init else { return true };
    if let Err(err) = init() {
        h.closing
            .store(true, std::sync::atomic::Ordering::Release);
        *h.halt_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(err.clone());
        {
            let mut shared = h.lock();
            shared.closing = true;
            h.wake_condvar().notify_all();
        }
        crate::lane_host::halt_all(h, &err);
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use crate::backend::FixedClock;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::lane_host::LaneHost;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};
    use tensorfold_engine::{
        Engine as _, Event, EventSink, Id, Info, Reason, Request,
    };

    #[derive(Clone)]
    struct Boxed {
        inner: Arc<Mutex<(Option<Reason>, String)>>,
    }
    impl EventSink for Boxed {
        fn event(&mut self, _id: Id, event: Event<'_>) {
            if let Event::Finished(f) = event {
                *self.inner.lock().unwrap() = (Some(f.reason), f.message);
            }
        }
    }

    /// Port-added walk of `lane_thread.zig:3 start`: an engine-thread
    /// initializer that fails closes admission, names the halt reason and ends
    /// queued work.
    #[test]
    fn a_failed_thread_initializer_closes_admission_and_ends_queued_work() {
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(&Model::default(), 1, 0).expect("the test config"),
        ));
        let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, fake, clock);
        let host = LaneHost::new(core, Info { lanes: 1, ..Info::default() }).with_on_thread(
            Box::new(|| Err("ThreadInitFailed".to_string())),
        );
        let sink = Boxed {
            inner: Arc::new(Mutex::new((None, String::new()))),
        };
        host.submit(
            1,
            Box::new(Request {
                prompt: &[1, 2, 3],
                max_tokens: 4,
                ..Request::default()
            }),
            Box::new(sink.clone()),
        )
        .expect("the queue accepts a request before start");
        let host = host.start();
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            if sink.inner.lock().unwrap().0.is_some() {
                break;
            }
            assert!(Instant::now() < until, "ThreadInitNeverFinishedJob");
            std::thread::sleep(Duration::from_millis(1));
        }
        let (reason, message) = sink.inner.lock().unwrap().clone();
        assert_eq!(Some(Reason::Failed), reason);
        assert_eq!("ThreadInitFailed", message);
        assert_eq!(Some("ThreadInitFailed".to_string()), host.halt_reason());
        assert_eq!(
            Err(tensorfold_engine::SubmitError::Closed),
            host.submit(
                2,
                Box::new(Request::default()),
                Box::new(sink.clone())
            )
        );
        let status = host.status(&mut []);
        assert_eq!((0, 0), (status.running, status.waiting));
        host.stop();
    }
}

//! LaneHost integration for TensorFold Myelin: non-disruptive idle GPU
//! verification, instant yield, and wake.
//!
//! Port of `zig/src/core/lane_host_myelin.zig` (40 lines). The Zig hook's
//! opaque context/vtable becomes the `tensorfold_core::myelin_api::MyelinHook`
//! trait object; `waiting` omits `mem_ops` (the folded-memory op queue is not
//! ported) and keeps the queue, cancel, lesson and score asks.

use std::sync::atomic::Ordering;

use tensorfold_core::myelin_api::MyelinApi;

use crate::lane_host::{LaneHost, Shared};

/// Queued work of every kind main's idle checks know: requests, cancels,
/// lessons and scores (the memory op queue is not ported).
///
/// Upstream: `lane_host_myelin.zig:20  fn waiting`.
pub(crate) fn waiting(h: &LaneHost, shared: &Shared) -> bool {
    !shared.queued.is_empty()
        || !shared.cancels.is_empty()
        || !h.lessons.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
        || !h.scores.lock().unwrap_or_else(|e| e.into_inner()).asks.is_empty()
}

/// Whether the engine thread should yield out of an idle verify step.
///
/// Upstream: `lane_host_myelin.zig:25  fn shouldYield`.
fn should_yield(h: &LaneHost) -> bool {
    if h.closing.load(Ordering::Acquire) {
        return true;
    }
    let shared = h.lock();
    waiting(h, &shared)
}

/// Whether an idle verify+swap step is ready while the engine thread holds
/// `shared`'s lock; the caller then drops the lock and calls [`step`].
///
/// Upstream: `lane_host_myelin.zig:32  pub fn idle`'s checks before unlock.
pub(crate) fn ready(h: &LaneHost, shared: &Shared) -> bool {
    if waiting(h, shared) {
        return false;
    }
    let hook = h.myelin.lock().unwrap_or_else(|e| e.into_inner());
    hook.as_ref().is_some_and(|hook| hook.has_work())
}

/// One verify+swap step, called with the host lock dropped.
///
/// Upstream: `lane_host_myelin.zig:39  hook.step(hook.api.ctx, h, shouldYield)`.
pub(crate) fn step(h: &LaneHost) -> bool {
    let mut hook = h.myelin.lock().unwrap_or_else(|e| e.into_inner());
    let Some(hook) = hook.as_mut() else {
        return false;
    };
    if !hook.has_work() {
        return false;
    }
    hook.step(&|| should_yield(h))
}

/// The attached hook's control surface, if any (`apiFn` in upstream's engine
/// vtable).
pub fn with_api<R>(h: &LaneHost, f: impl FnOnce(Option<&mut dyn MyelinApi>) -> R) -> R {
    let mut hook = h.myelin.lock().unwrap_or_else(|e| e.into_inner());
    f(hook.as_mut().map(|hook| hook.api()))
}

/// Wakes the engine thread when the background Myelin compiler finishes a
/// shader candidate.
///
/// Upstream: `lane_host_myelin.zig:12  pub fn wake`.
pub(crate) fn wake(h: &LaneHost) {
    let _shared = h.lock();
    h.wake_condvar().notify_one();
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::myelin_api::{MyelinHook, MyelinMode, MyelinInstallSpec};
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    struct DummyApi;
    impl MyelinApi for DummyApi {
        fn status_json(&self) -> String { "{}".into() }
        fn source_json(&self, _: u32) -> Option<String> { None }
        fn source_open_json(&self, _: u32) -> Option<String> { None }
        fn events_sse(&self, _: u64) -> (String, u64) { (String::new(), 0) }
        fn install_json(&self, _: MyelinInstallSpec<'_>) -> String { "{}".into() }
        fn uninstall_json(&self, _: u32, _: u32) -> String { "{}".into() }
        fn check_json(&self, _: u32, _: u32) -> String { "{}".into() }
        fn receipts_json(&self) -> String { "{}".into() }
        fn graph_json(&self) -> String { "{}".into() }
        fn inspect_graph_json(&self, _: &str) -> String { "{}".into() }
        fn fuse_json(&self, _: &str, _: u32) -> String { "{}".into() }
        fn export_pckg_json(&self, _: u32, _: u32) -> Option<String> { None }
        fn request_profile(&mut self) {}
        fn set_mode(&mut self, _: MyelinMode) {}
        fn set_continuous(&mut self, _: bool) {}
        fn rollback(&mut self, _: u32) {}
        fn trigger_step(&mut self) {}
        fn reset(&mut self, _: bool) {}
    }

    struct Hook {
        work: bool,
        steps: Arc<AtomicUsize>,
        api: DummyApi,
    }
    impl MyelinHook for Hook {
        fn api(&mut self) -> &mut dyn MyelinApi { &mut self.api }
        fn has_work(&self) -> bool { self.work }
        fn step(&mut self, should_yield: &dyn Fn() -> bool) -> bool {
            if should_yield() {
                return false;
            }
            self.steps.fetch_add(1, Ordering::SeqCst);
            self.work = false;
            true
        }
    }

    /// Port-added walk of `lane_host_myelin.zig`: an idle hook runs once while
    /// nothing waits, yields when the host closes, and its API is reachable.
    #[test]
    fn a_myelin_hook_runs_once_idle_and_yields_on_close() {
        let host = LaneHost::test_host(1);
        let steps = Arc::new(AtomicUsize::new(0));
        host.set_myelin(Box::new(Hook {
            work: true,
            steps: Arc::clone(&steps),
            api: DummyApi,
        }));
        {
            let shared = host.lock();
            assert!(ready(&host, &shared));
            assert!(!waiting(&host, &shared));
        }
        assert!(step(&host));
        assert_eq!(1, steps.load(Ordering::SeqCst));
        let shared = host.lock();
        assert!(!ready(&host, &shared));
        drop(shared);
        host.with_myelin_api(|api| assert!(api.is_some()));
        host.wake_for_myelin();
        host.closing.store(true, Ordering::Release);
        assert!(should_yield(&host));
        host.closing.store(false, Ordering::Release);
    }
}

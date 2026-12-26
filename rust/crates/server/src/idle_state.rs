//! The server's [`idle_unload::Host`] adapter over a swappable engine slot.
//!
//! Upstream keeps the reopen callbacks and the mutable `Server.engine` slot
//! behind `idle_unload.Reopen`. Here the slot is a shared [`SwappableEngine`]
//! proxy: an [`AppState`] can hold the proxy as its engine while the manager
//! closes, parks and reopens the process-owned engine beside it.

use crate::idle_unload::{Host, OpenError};
use crate::state::AppState;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use tensorfold_core::keepalive::Keepalive;
use tensorfold_engine::{
    DecideError, Decision, EncodeVoiceError, Engine, EventSink, Id, ImageRequest,
    ImageSubmitError, Info, LearnError, LearnRequest, LearnSink, Memory, Request, ScoreError,
    SpeechRequest, SpeechSubmitError, Status, SubmitError, VideoRequest, VideoSubmitError,
};

/// The swappable engine handle every route reads through. Each call
/// delegates to the engine resident at that moment.
pub struct SwappableEngine {
    inner: RwLock<Arc<dyn Engine>>,
}

impl SwappableEngine {
    fn new(engine: Arc<dyn Engine>) -> SwappableEngine {
        SwappableEngine {
            inner: RwLock::new(engine),
        }
    }

    fn current(&self) -> Arc<dyn Engine> {
        Arc::clone(&self.inner.read().unwrap_or_else(|e| e.into_inner()))
    }

    fn replace(&self, engine: Arc<dyn Engine>) {
        *self.inner.write().unwrap_or_else(|e| e.into_inner()) = engine;
    }
}

impl Engine for SwappableEngine {
    fn info(&self) -> Info {
        self.current().info()
    }

    fn submit(
        &self,
        id: Id,
        request: Box<Request<'static>>,
        sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError> {
        self.current().submit(id, request, sink)
    }

    fn cancel(&self, id: Id) {
        self.current().cancel(id);
    }

    fn status(&self, stream_tokens: &mut [u32]) -> Status {
        self.current().status(stream_tokens)
    }

    fn memory(&self, reset_peak: bool) -> Option<Memory> {
        self.current().memory(reset_peak)
    }

    fn keepalive(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        self.current().keepalive()
    }

    fn score(
        &self,
        prompt: &[u32],
        labels: &[u32],
        logits: &mut [f64],
        mass: bool,
    ) -> Result<f64, ScoreError> {
        self.current().score(prompt, labels, logits, mass)
    }

    fn decide(&self, d: &mut Decision<'_>) -> Result<(), DecideError> {
        self.current().decide(d)
    }

    fn learn(&self, request: &LearnRequest, sink: &mut dyn LearnSink) -> Result<(), LearnError> {
        self.current().learn(request, sink)
    }

    fn serves_image(&self) -> bool {
        self.current().serves_image()
    }

    fn submit_image_hook(
        &self,
        id: Id,
        request: &mut ImageRequest<'_>,
        sink: &mut dyn EventSink,
    ) -> Result<(), ImageSubmitError> {
        self.current().submit_image_hook(id, request, sink)
    }

    fn serves_video(&self) -> bool {
        self.current().serves_video()
    }

    fn submit_video_hook(
        &self,
        id: Id,
        request: &mut VideoRequest<'_>,
        sink: &mut dyn EventSink,
    ) -> Result<(), VideoSubmitError> {
        self.current().submit_video_hook(id, request, sink)
    }

    fn serves_speech(&self) -> bool {
        self.current().serves_speech()
    }

    fn submit_speech_hook(
        &self,
        id: Id,
        request: &mut SpeechRequest<'_>,
        sink: &mut dyn EventSink,
    ) -> Result<(), SpeechSubmitError> {
        self.current().submit_speech_hook(id, request, sink)
    }

    fn encode_voice(&self, wav: &[u8]) -> Result<Vec<[i32; 10]>, EncodeVoiceError> {
        self.current().encode_voice(wav)
    }

    fn refusal(&self, request: &Request<'_>, out: &mut [u8]) -> Option<String> {
        self.current().refusal(request, out)
    }

    fn imprint(&self, ask: Box<dyn std::any::Any + Send + Sync>) -> bool {
        self.current().imprint(ask)
    }

    fn drain(&self) {
        self.current().drain();
    }

    fn advertised_info(&self) -> Info {
        self.current().advertised_info()
    }
}

type OpenFn = Box<dyn Fn(&mut String) -> Result<Option<Arc<dyn Engine>>, OpenError> + Send + Sync>;
type CloseFn = Box<dyn Fn() + Send + Sync>;

/// The [`Host`] implementation for an [`AppState`]: owns the engine proxy,
/// the published info, the process-owned handle and the reopen/close
/// callbacks. `attach_load` and `witness_bump` stay no-ops until the engine
/// contract's load/witness host seam lands (the port has no such slot).
pub struct StateHost {
    proxy: Arc<SwappableEngine>,
    info: Mutex<Info>,
    held: Mutex<Option<Arc<dyn Engine>>>,
    open: OpenFn,
    close_held: CloseFn,
    keep_warm_s: i64,
    keepalive: Mutex<Option<Keepalive>>,
    closed: AtomicBool,
}

impl StateHost {
    /// A host around the startup `engine`; `open` reopens a candidate,
    /// `close_held` closes the current process-owned engine once.
    pub fn new(
        engine: Arc<dyn Engine>,
        keep_warm_s: i64,
        open: impl Fn(&mut String) -> Result<Option<Arc<dyn Engine>>, OpenError> + Send + Sync + 'static,
        close_held: impl Fn() + Send + Sync + 'static,
    ) -> Arc<StateHost> {
        let info = engine.info();
        Arc::new(StateHost {
            proxy: Arc::new(SwappableEngine::new(Arc::clone(&engine))),
            info: Mutex::new(info),
            held: Mutex::new(Some(engine)),
            open: Box::new(open),
            close_held: Box::new(close_held),
            keep_warm_s,
            keepalive: Mutex::new(None),
            closed: AtomicBool::new(false),
        })
    }

    /// The engine handle an [`AppState`] stores, so every route follows the
    /// manager's swaps.
    pub fn proxy(&self) -> Arc<dyn Engine> {
        self.proxy.clone()
    }

    /// The engine currently resident through the proxy.
    pub fn current(&self) -> Arc<dyn Engine> {
        self.proxy.current()
    }
}

impl Host for StateHost {
    fn info(&self) -> Info {
        self.info.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn engine(&self) -> Arc<dyn Engine> {
        self.proxy.clone()
    }

    fn open(&self, problem: &mut String) -> Result<Option<Arc<dyn Engine>>, OpenError> {
        (self.open)(problem)
    }

    fn close_held(&self) {
        let held = self.held.lock().unwrap_or_else(|e| e.into_inner()).take();
        if held.is_some() {
            (self.close_held)();
            self.closed.store(true, Ordering::Release);
        }
    }

    fn replace(&self, engine: Arc<dyn Engine>) {
        self.proxy.replace(Arc::clone(&engine));
        *self.held.lock().unwrap_or_else(|e| e.into_inner()) = Some(engine);
        self.closed.store(false, Ordering::Release);
    }

    fn set_engine(&self, engine: Arc<dyn Engine>) {
        self.proxy.replace(engine);
    }

    fn publish(&self, _engine: Arc<dyn Engine>, info: Info) {
        *self.info.lock().unwrap_or_else(|e| e.into_inner()) = info;
    }

    fn keep_warm_s(&self) -> i64 {
        self.keep_warm_s
    }

    fn stop_keepalive(&self) {
        if let Some(mut k) = self.keepalive.lock().unwrap_or_else(|e| e.into_inner()).take() {
            k.stop();
        }
    }

    fn set_keepalive(&self, keepalive: Option<Keepalive>) {
        *self.keepalive.lock().unwrap_or_else(|e| e.into_inner()) = keepalive;
    }
}

impl AppState {
    /// Attach an idle-unload manager driven through `host`: the state's
    /// engine becomes `host`'s proxy and the manager runs for `idle_s`
    /// seconds (0 keeps it off). Returns the startup outcome with the state.
    pub fn with_idle_unload(mut self, host: Arc<StateHost>, idle_s: i64) -> AppState {
        self.engine = Some(host.proxy());
        let host: Arc<dyn Host> = host;
        let (startup, manager) = crate::idle_unload::start_server(idle_s, Some(host));
        self.idle_startup = startup;
        self.idle_unload = manager.map(Arc::new);
        self
    }

    /// The idle-unload manager when `--idle-unload` started one.
    pub fn idle_manager(&self) -> Option<Arc<crate::idle_unload::Manager>> {
        self.idle_unload.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::idle_unload::{Manager, Startup};
    use std::sync::atomic::AtomicU32;
    use tensorfold_engine::Reason;

    struct Fake {
        name: &'static str,
        closed: Arc<AtomicU32>,
    }

    impl Engine for Fake {
        fn info(&self) -> Info {
            Info {
                name: self.name.into(),
                ..Info::default()
            }
        }

        fn submit(
            &self,
            id: Id,
            _request: Box<Request<'static>>,
            mut sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            sink.event(
                id,
                tensorfold_engine::Event::Finished(tensorfold_engine::Finished {
                    reason: Reason::Stop,
                    ..tensorfold_engine::Finished::default()
                }),
            );
            Ok(())
        }

        fn cancel(&self, _id: Id) {}

        fn status(&self, _stream_tokens: &mut [u32]) -> Status {
            Status {
                warming: self.name == "second",
                ..Status::default()
            }
        }

        fn memory(&self, _reset_peak: bool) -> Option<Memory> {
            None
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            self.closed.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Port-added: the state's host adapter installs the proxy, parks the
    /// engine through `set_engine`, and a wake swaps the resident engine and
    /// info so every route reading the state's engine sees the candidate.
    #[test]
    fn the_state_host_adapter_swaps_the_proxied_engine_and_info_on_reload() {
        let first = Arc::new(Fake {
            name: "first",
            closed: Arc::new(AtomicU32::new(0)),
        });
        let closed = Arc::new(AtomicU32::new(0));
        let close_count = Arc::clone(&closed);
        let host = StateHost::new(
            first.clone(),
            0,
            move |_problem| {
                Ok(Some(Arc::new(Fake {
                    name: "second",
                    closed: Arc::new(AtomicU32::new(0)),
                }) as Arc<dyn Engine>))
            },
            move || {
                close_count.fetch_add(1, Ordering::AcqRel);
            },
        );
        let config = crate::Config::new("m".into());
        let state = AppState::new(config).with_idle_unload(Arc::clone(&host), 0);
        assert_eq!(state.idle_startup, Startup::Disabled);
        assert!(state.idle_manager().is_none());
        assert_eq!(state.engine.as_ref().unwrap().info().name, "first");

        // install a manager explicitly for the swap cycle (a long window kept
        // out of the test's way by stopping it before any timer park runs).
        let host_dyn: Arc<dyn Host> = Arc::clone(&host) as Arc<dyn Host>;
        let manager = Arc::new(Manager::start(host_dyn, 3600).unwrap());
        host.set_engine(Arc::new(Fake {
            name: "stub",
            closed: Arc::new(AtomicU32::new(0)),
        }));
        assert_eq!(state.engine.as_ref().unwrap().info().name, "stub");
        host.close_held();
        assert_eq!(closed.load(Ordering::Acquire), 1);
        // the manager's publish and replace callbacks update both the host's
        // info and the proxy every route reads
        host.publish(
            Arc::new(Fake {
                name: "second",
                closed: Arc::new(AtomicU32::new(0)),
            }),
            Info {
                name: "second".into(),
                ..Info::default()
            },
        );
        host.replace(Arc::new(Fake {
            name: "second",
            closed: Arc::new(AtomicU32::new(0)),
        }));
        assert_eq!(state.engine.as_ref().unwrap().info().name, "second");
        assert_eq!(host.info().name, "second");
        assert_eq!(host.current().info().name, "second");
        assert!(host.current().status(&mut []).warming);
        manager.stop_timer();
        assert!(!host.info().name.is_empty());
    }
}

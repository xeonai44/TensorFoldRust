//! A prompt-only request (an embedding or a readout) submitted and waited on
//! until the engine's terminal event.
//!
//! Port of `zig/src/server/prompt_only_wait.zig` (47 lines). The engine's
//! events arrive on its own thread, so [`Completion`] keeps the finish reason
//! and whether any token came behind a mutex. Upstream's `api.Engine` slot is a
//! safe [`PromptOnlyEngine`] trait (an [`Engine`] implements it directly), the
//! `io` handle is gone because Rust's thread sleep needs none, and the request
//! is owned by the engine as the Rust contract requires.

use std::sync::{Arc, Mutex};
use std::time::Duration;
use tensorfold_engine::{Engine, Event, EventSink, Id, Reason, Request, SubmitError};

/// The terminal events' sink: the finish reason, and whether any token came (a
/// prompt-only reply has none).
///
/// Upstream: `Completion` (prompt_only_wait.zig:6).
#[derive(Default)]
pub struct Completion {
    state: Mutex<CompletionState>,
}

#[derive(Default)]
struct CompletionState {
    reason: Option<Reason>,
    unexpected_tokens: bool,
}

impl Completion {
    #[must_use]
    pub fn new() -> Completion {
        Completion::default()
    }

    /// Takes one engine event (prompt_only_wait.zig:12): tokens mark an
    /// unexpected token, finished records the reason, everything else is
    /// ignored.
    pub fn event(&self, value: &Event<'_>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match value {
            Event::Tokens(tokens) => {
                state.unexpected_tokens = state.unexpected_tokens || !tokens.is_empty();
            }
            Event::Finished(finished) => state.reason = Some(finished.reason),
            _ => {}
        }
    }

    /// The finish reason recorded so far.
    #[must_use]
    pub fn reason(&self) -> Option<Reason> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).reason
    }

    /// Whether any token event carried tokens.
    #[must_use]
    pub fn unexpected_tokens(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .unexpected_tokens
    }
}

/// The engine side of the sink: one shared [`Completion`] fed by engine events.
pub struct CompletionSink {
    completion: Arc<Completion>,
}

impl EventSink for CompletionSink {
    fn event(&mut self, _id: Id, event: Event<'_>) {
        self.completion.event(&event);
    }
}

/// How the request ended: its answer is in its output (`length` and no token),
/// it failed, or it was cancelled.
///
/// Upstream: `Ended` (prompt_only_wait.zig:25).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ended {
    Done,
    Failed,
    Cancelled,
}

/// Whether the client has left (`gone.check()` upstream).
pub trait Gone {
    fn check(&self) -> bool;
}

impl<F: Fn() -> bool> Gone for F {
    fn check(&self) -> bool {
        self()
    }
}

/// The two engine slots `run` drives (prompt_only_wait.zig:28-43). Any
/// [`Engine`] implements it; the host tests implement it without a backend.
pub trait PromptOnlyEngine {
    fn submit(
        &self,
        id: Id,
        request: Box<Request<'static>>,
        sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError>;
    fn cancel(&self, id: Id);
}

impl<T: Engine + ?Sized> PromptOnlyEngine for T {
    fn submit(
        &self,
        id: Id,
        request: Box<Request<'static>>,
        sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError> {
        Engine::submit(self, id, request, sink)
    }

    fn cancel(&self, id: Id) {
        Engine::cancel(self, id)
    }
}

/// Submits `ask` and polls for its finish; a gone client cancels it once, and
/// the wait outlasts the engine's terminal event.
///
/// Upstream: `run` (prompt_only_wait.zig:28).
///
/// # Errors
/// Returns the engine's [`SubmitError`] when the submission itself is refused.
pub fn run<E: PromptOnlyEngine + ?Sized, G: Gone>(
    engine: &E,
    id: Id,
    ask: Box<Request<'static>>,
    gone: &G,
) -> Result<Ended, SubmitError> {
    let completion = Arc::new(Completion::new());
    engine.submit(
        id,
        ask,
        Box::new(CompletionSink {
            completion: Arc::clone(&completion),
        }),
    )?;
    let mut cancelling = false;
    loop {
        let (reason, bad) = {
            let state = completion.state.lock().unwrap_or_else(|e| e.into_inner());
            (state.reason, state.unexpected_tokens)
        };
        if let Some(why) = reason {
            if cancelling || why == Reason::Cancelled {
                return Ok(Ended::Cancelled);
            }
            return Ok(if why != Reason::Length || bad {
                Ended::Failed
            } else {
                Ended::Done
            });
        }
        if !cancelling && gone.check() {
            engine.cancel(id);
            cancelling = true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tensorfold_engine::Finished;

    const PROMPT: [u32; 4] = [1, 2, 3, 4];

    struct Present;
    impl Gone for Present {
        fn check(&self) -> bool {
            false
        }
    }

    struct GoneNow;
    impl Gone for GoneNow {
        fn check(&self) -> bool {
            true
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        Normal,
        Tokens,
        Stop,
        Delayed,
        Invalid,
    }

    struct Shared {
        mode: Mode,
        calls: usize,
        cancels: usize,
        pending: Option<Box<Request<'static>>>,
        sink: Option<Box<dyn EventSink + Send>>,
    }

    struct FakeEngine {
        shared: Mutex<Shared>,
        borrowed_alive: Arc<AtomicBool>,
    }

    impl FakeEngine {
        fn new(mode: Mode) -> FakeEngine {
            FakeEngine {
                shared: Mutex::new(Shared {
                    mode,
                    calls: 0,
                    cancels: 0,
                    pending: None,
                    sink: None,
                }),
                borrowed_alive: Arc::new(AtomicBool::new(false)),
            }
        }

        fn calls(&self) -> usize {
            self.shared.lock().unwrap().calls
        }

        fn cancels(&self) -> usize {
            self.shared.lock().unwrap().cancels
        }
    }

    impl PromptOnlyEngine for FakeEngine {
        fn submit(
            &self,
            id: Id,
            request: Box<Request<'static>>,
            mut sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            let mut shared = self.shared.lock().unwrap();
            if shared.mode == Mode::Invalid {
                return Err(SubmitError::InvalidRequest);
            }
            shared.calls += 1;
            match shared.mode {
                Mode::Normal | Mode::Tokens | Mode::Stop => {
                    if shared.mode == Mode::Tokens {
                        sink.event(id, Event::Tokens(&[120]));
                    }
                    let reason = if shared.mode == Mode::Stop {
                        Reason::Stop
                    } else {
                        Reason::Length
                    };
                    sink.event(
                        id,
                        Event::Finished(Finished {
                            reason,
                            ..Finished::default()
                        }),
                    );
                }
                Mode::Delayed => {
                    shared.pending = Some(request);
                    shared.sink = Some(sink);
                }
                Mode::Invalid => unreachable!(),
            }
            Ok(())
        }

        fn cancel(&self, id: Id) {
            let mut shared = self.shared.lock().unwrap();
            shared.cancels += 1;
            if shared.cancels > 1 {
                return;
            }
            let alive = Arc::clone(&self.borrowed_alive);
            if let (Some(mut sink), Some(request)) = (shared.sink.take(), shared.pending.take()) {
                std::thread::spawn(move || {
                    // The engine still holds the request until its terminal event.
                    alive.store(request.prompt.len() == 4, Ordering::SeqCst);
                    drop(request);
                    sink.event(
                        id,
                        Event::Finished(Finished {
                            reason: Reason::Cancelled,
                            ..Finished::default()
                        }),
                    );
                });
            }
        }
    }

    fn ask() -> Box<Request<'static>> {
        Box::new(Request {
            prompt: &PROMPT,
            max_tokens: 0,
            drafts: false,
            ..Request::default()
        })
    }

    /// Mirrors `readout_service_test.zig:137`: a prompt-only wait gives the
    /// answer on `length` with no tokens, and fails on tokens or another finish.
    #[test]
    fn prompt_only_wait_accepts_length_without_tokens_and_fails_otherwise() {
        for (mode, want) in [
            (Mode::Normal, Ended::Done),
            (Mode::Tokens, Ended::Failed),
            (Mode::Stop, Ended::Failed),
        ] {
            let engine = FakeEngine::new(mode);
            let ended = run(&engine, 1, ask(), &Present).unwrap();
            assert_eq!(ended, want);
            assert_eq!(engine.calls(), 1);
        }
    }

    /// Mirrors `readout_service_test.zig:161`: an invalid request is refused
    /// before the engine's submit slot runs.
    #[test]
    fn prompt_only_wait_propagates_submit_refusals() {
        let engine = FakeEngine::new(Mode::Invalid);
        let err = run(&engine, 1, ask(), &Present).unwrap_err();
        assert_eq!(err, SubmitError::InvalidRequest);
        assert_eq!(engine.calls(), 0);
    }

    /// Mirrors `readout_service_test.zig:174`: a gone client cancels once and
    /// the wait outlives the engine's last write.
    #[test]
    fn prompt_only_wait_cancels_once_and_waits_for_the_terminal_event() {
        let engine = FakeEngine::new(Mode::Delayed);
        let ended = run(&engine, 1, ask(), &GoneNow).unwrap();
        assert_eq!(ended, Ended::Cancelled);
        assert_eq!(engine.cancels(), 1);
        assert!(engine.borrowed_alive.load(Ordering::SeqCst));
        assert!(engine.shared.lock().unwrap().pending.is_none());
        assert!(engine.shared.lock().unwrap().sink.is_none());
    }

    /// Port-added: a terminal `length` delivered before the gone check is done
    /// even when the client has left (`prompt_only_wait.zig:37-44` order).
    #[test]
    fn a_finished_reason_wins_over_the_gone_check() {
        let engine = FakeEngine::new(Mode::Normal);
        let ended = run(&engine, 1, ask(), &GoneNow).unwrap();
        assert_eq!(ended, Ended::Done);
        assert_eq!(engine.calls(), 1);
        assert_eq!(engine.cancels(), 0);
    }

    /// Port-added: `Completion::event` ignores every non-terminal event and
    /// keeps an earlier token mark through later empty token events.
    #[test]
    fn completion_tracks_tokens_and_finished_only() {
        let completion = Completion::new();
        completion.event(&Event::Tokens(&[]));
        completion.event(&Event::Prefilled(3));
        assert!(!completion.unexpected_tokens());
        assert_eq!(completion.reason(), None);
        completion.event(&Event::Tokens(&[7]));
        completion.event(&Event::Tokens(&[]));
        assert!(completion.unexpected_tokens());
        completion.event(&Event::Finished(Finished {
            reason: Reason::Failed,
            ..Finished::default()
        }));
        assert_eq!(completion.reason(), Some(Reason::Failed));
    }
}

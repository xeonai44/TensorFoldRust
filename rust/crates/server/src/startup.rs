//! The model's text loads on another thread while the engine opens on
//! this one: both come up, or neither is left open.
//!
//! Port of `zig/src/server/startup.zig` (92 lines). The error-ordering
//! contract is upstream's own: in every failure path the text's load
//! result is awaited first, so a text error wins over the engine's, a
//! text failure after the engine opened closes the engine, and an engine
//! failure or refusal after the text loaded frees the text.

/// The engine the opener hands back; the port's `close(self)` is
/// upstream's `close: *const fn (*anyopaque) void` field.
pub trait EngineClose {
    fn close(self);
}

/// The text's release (upstream's `text.deinit()` call at every failure
/// path's await).
pub trait TextDrop {
    fn release(self);
}

/// The startup refusals (upstream's `error.TextFailed` /
/// `error.EngineFailed` pair).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupError {
    TextFailed,
    EngineFailed,
}

impl std::fmt::Display for StartupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            StartupError::TextFailed => "TextFailed",
            StartupError::EngineFailed => "EngineFailed",
        })
    }
}

impl std::error::Error for StartupError {}

/// What `both` hands back: the loaded text and the opened engine
/// (upstream startup.zig:7 Both).
pub struct Both<T, E> {
    pub text: T,
    pub engine: E,
}

/// Load text on another thread; its error wins, then open's error or
/// refusal, cleaning whichever succeeded (upstream startup.zig:13 both).
///
/// The text loader must be `Send + 'static` — it runs on its own thread
/// (upstream's `io.async`); the opener runs here, like upstream.
pub fn both<T, E, TF, OF>(load: TF, open: OF) -> Result<Option<Both<T, E>>, StartupError>
where
    T: Send + 'static + TextDrop,
    E: EngineClose,
    TF: FnOnce() -> Result<T, StartupError> + Send + 'static,
    OF: FnOnce() -> Result<Option<E>, StartupError>,
{
    let loading = std::thread::spawn(load);
    let engine = match open() {
        Ok(Some(e)) => e,
        Ok(None) => {
            // refused: the text's error wins, then the text frees
            join_text(loading)?.release();
            return Ok(None);
        }
        Err(e) => {
            // failed: the text's error wins, then the text frees
            join_text(loading)?.release();
            return Err(e);
        }
    };
    let text = match loading.join() {
        Ok(Ok(t)) => t,
        Ok(Err(e)) => {
            // a text that fails after the engine opened closes the engine
            engine.close();
            return Err(e);
        }
        Err(_) => {
            // the loader panicked (no upstream analogue — Zig has no
            // panics crossing io.async); the engine closes either way
            engine.close();
            return Err(StartupError::TextFailed);
        }
    };
    Ok(Some(Both { text, engine }))
}

/// The loader thread's result; a panic there is a text failure (the
/// `join`'s Err path in `both`).
fn join_text<T>(loading: std::thread::JoinHandle<Result<T, StartupError>>) -> Result<T, StartupError> {
    match loading.join() {
        Ok(r) => r,
        Err(_) => Err(StartupError::TextFailed),
    }
}

/// The fake text and engine (upstream startup.zig:30's Fake) — the
/// counters the tests read (the port's statics, upstream's container
/// vars).
#[cfg(test)]
mod fake {
    use super::{EngineClose, StartupError};
    use std::sync::atomic::{AtomicU32, Ordering};

    pub static CLOSED: AtomicU32 = AtomicU32::new(0);
    pub static FREED: AtomicU32 = AtomicU32::new(0);

    pub struct Text;

    impl super::TextDrop for Text {
        fn release(self) {
            FREED.fetch_add(1, Ordering::SeqCst);
        }
    }

    pub struct Engine;

    impl EngineClose for Engine {
        fn close(self) {
            CLOSED.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[derive(Clone, Copy)]
    pub enum Outcome {
        Ok,
        Fails,
        Refuses,
    }

    /// The load walk (upstream Fake.load — the sleep stands in for the
    /// checkpoint read; the port's sleeps order the outcomes without
    /// upstream's io testing stubs).
    pub fn load(ms: u64, fails: bool) -> Result<Text, StartupError> {
        std::thread::sleep(std::time::Duration::from_millis(ms));
        if fails {
            Err(StartupError::TextFailed)
        } else {
            Ok(Text)
        }
    }

    pub fn open(ms: u64, outcome: Outcome) -> Result<Option<Engine>, StartupError> {
        std::thread::sleep(std::time::Duration::from_millis(ms));
        match outcome {
            Outcome::Ok => Ok(Some(Engine)),
            Outcome::Fails => Err(StartupError::EngineFailed),
            Outcome::Refuses => Ok(None),
        }
    }
}

#[cfg(test)]
mod walks {
    use super::fake::{self, Outcome, CLOSED, FREED};
    use super::{both, StartupError, TextDrop};
    use std::sync::atomic::Ordering;

    #[test]
    fn the_cleanup_and_error_orders_upstream_startup_pins() {
        // upstream startup.zig:44, :52 and :66's three tests, walked in
        // order (the counters are shared, the tests serial)
        a_text_that_fails_after_the_engine_opened_closes_the_engine();
        an_engine_that_fails_or_refuses_after_the_text_loaded_frees_the_text();
        both_failing_reports_the_texts_error_and_both_up_hands_both_back();
    }

    fn a_text_that_fails_after_the_engine_opened_closes_the_engine() {
        // upstream startup.zig:44's test
        CLOSED.store(0, Ordering::SeqCst);
        FREED.store(0, Ordering::SeqCst);
        let err = both(
            || fake::load(30, true),
            || fake::open(0, Outcome::Ok),
        )
        .err();
        assert_eq!(err, Some(StartupError::TextFailed));
        assert_eq!(CLOSED.load(Ordering::SeqCst), 1);
        assert_eq!(FREED.load(Ordering::SeqCst), 0);
    }

    fn an_engine_that_fails_or_refuses_after_the_text_loaded_frees_the_text() {
        // upstream startup.zig:52's test
        CLOSED.store(0, Ordering::SeqCst);
        FREED.store(0, Ordering::SeqCst);
        let err = both(
            || fake::load(0, false),
            || fake::open(30, Outcome::Fails),
        )
        .err();
        assert_eq!(err, Some(StartupError::EngineFailed));
        assert_eq!(FREED.load(Ordering::SeqCst), 1);
        let refused = both(
            || fake::load(0, false),
            || fake::open(30, Outcome::Refuses),
        )
        .unwrap();
        assert!(refused.is_none());
        assert_eq!(FREED.load(Ordering::SeqCst), 2);
        assert_eq!(CLOSED.load(Ordering::SeqCst), 0);
    }

    fn both_failing_reports_the_texts_error_and_both_up_hands_both_back() {
        // upstream startup.zig:66's test
        CLOSED.store(0, Ordering::SeqCst);
        FREED.store(0, Ordering::SeqCst);
        let err = both(
            || fake::load(0, true),
            || fake::open(0, Outcome::Fails),
        )
        .err();
        assert_eq!(err, Some(StartupError::TextFailed));
        let err = both(
            || fake::load(0, true),
            || fake::open(0, Outcome::Refuses),
        )
        .err();
        assert_eq!(err, Some(StartupError::TextFailed));
        let up = both(
            || fake::load(10, false),
            || fake::open(0, Outcome::Ok),
        )
        .unwrap()
        .unwrap();
        up.text.release();
        assert_eq!(
            CLOSED.load(Ordering::SeqCst) + FREED.load(Ordering::SeqCst),
            1 // the test's own release; the walk cleaned nothing
        );
    }
}

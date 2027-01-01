//! A stream that finishes on its first token releases its lane even when its
//! trace fails (the default open path).
//!
//! Port of `zig/src/core/lanes/open_trace_test.zig` (86 lines, 2 walks at
//! `:32` and `:55`). The second walk (`:55`) is allocator-failure-only and is
//! not ported: Rust's `Log` is infallible (a bump allocator with no OOM seam).
//! The first walk is mirrored 1:1 and exposed two production gaps fixed here:
//! `trail::resolve` swallowed `NoSuchField`, and `open_after_prefill_with`
//! released a finished stream only after tracing succeeded rather than on every
//! return (upstream `defer e.release(s)`).

use crate::Error;
use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::engine::Engine;
use crate::events::{Log, Value, f};
use crate::fake::Fake;
use crate::stream::{Spec, Stream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn config() -> Config {
    Config::new(
        &Model {
            exact_width: 8,
            hidden_rows: true,
            ..Model::default()
        },
        8,
        7,
    )
    .expect("the test config")
}

/// Upstream: `open_trace_test.zig:32  test "a first-token finish releases its
/// lane if a queued trace cannot resolve"`.
#[test]
fn a_first_token_finish_releases_its_lane_if_a_queued_trace_cannot_resolve() {
    let ids = [3u32, 1, 4];
    let cfg = config();
    let mut fake = Fake::new();
    let releases = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&releases);
    fake.release_hook = Some(Box::new(move || {
        counted.fetch_add(1, Ordering::Relaxed);
    }));
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut fake, &mut clock);
    let mut log = Log::new();
    // The event is missing the `token` field `trail::resolve` fills in.
    let event = log.add(&[f("ev", Value::Str("missing-token"))]);
    e.log = Some(log);
    e.unread.push(crate::engine::Unread { event, handle: 0 });
    let mut s = Box::new(Stream::init(Spec::new("trace", &ids, 1)));
    let ptr: *mut Stream<'_> = &mut *s;
    // Safety: `s` is boxed and lives through the call; the engine adopts it.
    let err = unsafe { e.add_stream(ptr) }.expect_err("the missing field refuses the trace");
    assert!(matches!(err, Error::NoSuchField), "got {err:?}");
    assert!(s.finished);
    assert_eq!(releases.load(Ordering::Relaxed), 1);
    assert_eq!(e.active_count(), 0);
}

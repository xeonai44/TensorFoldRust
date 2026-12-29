//! Shared row packing preserves waiting age and the complete record of rounds
//! that already fit.
//!
//! Port of `zig/src/core/lanes/fair_turns_test.zig` (103 lines; 2 walks).
//! Labelled adaptations: owned `Vec`/`Box` streams and the port's `Model`/
//! `Config::new` + public config mutation replace Zig's `Config.init`
//! assignment; events are read through `Log::len`/`Log::line` and hashed with
//! the crate's `sha2` dependency (no allocator).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};

use sha2::{Digest, Sha256};
use tensorfold_engine::Sampling;
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::events::Log;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::{Spec, Stream};

const NAMES: [&str; 8] = ["a", "b", "c", "d", "e", "f", "g", "h"];

static COSTS: LazyLock<Vec<Cost>> = LazyLock::new(|| {
    (1..=16)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.8 * f64::from(w),
        })
        .collect()
});

/// `engine_test.zig:95  pub fn modelWith(false)`.
fn model() -> Model<'static> {
    Model {
        exact_width: 16,
        gpu_tokens: true,
        mtp: false,
        speculate: true,
        speculate_early: false,
        drafts: 4,
        window_costs: COSTS.as_slice(),
        mtp_step_ms: 0.5,
        hidden_rows: true,
        batch_rows: 32,
        max_streams: 8,
        draft_streams: true,
        ..Model::default()
    }
}

/// Upstream: `fair_turns_test.zig:12  test "shared row packing: oversized
/// forced windows retain age and run next round"`.
#[test]
fn shared_row_packing_oversized_forced_windows_retain_age_and_run_next_round() {
    for count in [3usize, 8] {
        let mut cfg = Config::new(&model(), 16, 15).unwrap();
        cfg.batch_rows = 6;
        cfg.batch_streams = 4;
        cfg.base_width = 6;
        cfg.pipelined = false;
        cfg.timed = false;
        let mut target = Fake::new();
        // The engine borrows the target mutably, so read `last_rows` through
        // the fake's verify-window hook (same sum of window rows).
        let last_rows = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&last_rows);
        target.verify_windows_hook = Some(Box::new(move |windows| {
            seen.store(
                windows.iter().map(tensorfold_lanes::backend::Window::rows).sum(),
                Ordering::SeqCst,
            );
        }));
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
        for name in &NAMES[..count] {
            let mut s = Box::new(Stream::init(Spec::new(name, &[3, 1, 4], 64)));
            // SAFETY: boxed, unmoved streams alive until the engine drops.
            unsafe { e.add_stream(&mut *s) }.unwrap();
            streams.push(s);
        }
        streams[0].force.push(5);
        let forced = [7u32, 9, 11, 13];
        streams[1].force.extend_from_slice(&forced);
        e.step().unwrap();
        assert_eq!(Some(1), streams[0].served);
        assert_eq!(None, streams[1].served);
        assert_eq!(Some(1), streams[2].served);
        assert_eq!(if count == 3 { 3 } else { 5 }, last_rows.load(Ordering::SeqCst));
        assert_eq!(&forced, streams[1].force.as_slice());
        e.step().unwrap();
        assert_eq!(Some(2), streams[1].served);
        assert_eq!(6, last_rows.load(Ordering::SeqCst));
        assert_eq!(0, streams[1].force.len());
        assert!(streams[1]
            .emitted()
            .windows(forced.len())
            .any(|w| w == forced));
        for _ in 0..count {
            let waiting = streams[..count].iter().any(|s| s.served.is_none());
            if !waiting {
                break;
            }
            e.step().unwrap();
        }
        for s in &streams[..count] {
            assert!(s.served.is_some_and(|served| served <= count as u64 + 2));
        }
    }
}

/// Upstream: `fitRecord` (`fair_turns_test.zig:58`).
fn fit_record(sampling: Option<Sampling>) -> [u8; 32] {
    let mut cfg = Config::new(&model(), 16, 15).unwrap();
    cfg.batch_rows = 8;
    cfg.base_width = 6;
    cfg.pipelined = false;
    cfg.timed = false;
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    e.log = Some(Log::new());
    let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
    for name in &NAMES[..3] {
        let mut spec = Spec::new(name, &[3, 1, 4], 32);
        spec.sampling = sampling;
        let mut s = Box::new(Stream::init(spec));
        // SAFETY: boxed, unmoved streams alive until the engine drops.
        unsafe { e.add_stream(&mut *s) }.unwrap();
        streams.push(s);
    }
    streams[0].force.push(5);
    streams[1].force.extend_from_slice(&[7, 9, 11, 13]);
    for _ in 0..4 {
        e.step().unwrap();
    }
    let mut hash = Sha256::new();
    {
        let log = e.log.as_ref().unwrap();
        for i in 0..log.len() {
            hash.update(log.line(i).as_bytes());
            hash.update(b"\n");
        }
    }
    for s in &streams {
        for &token in s.emitted() {
            hash.update(token.to_le_bytes());
        }
    }
    hash.finalize().into()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Upstream: `fair_turns_test.zig:98  test "shared row packing: fitting greedy
/// and sampled rounds preserve the preceding byte records"`.
#[test]
fn shared_row_packing_fitting_greedy_and_sampled_rounds_preserve_the_preceding_byte_records() {
    let greedy = hex(&fit_record(None));
    let sampled = hex(&fit_record(Some(Sampling {
        seed: 1234,
        ..Sampling::default()
    })));
    assert_eq!(
        "f33023f45dc9c6f63d0cb453cd067a92ffd4ca45212cb54bae04e8d376e88bb7",
        greedy
    );
    assert_eq!(
        "ba3178cff18f4ddf2e9467f75a1046003736f4c7abcbcd35afbda82f35ba3fe2",
        sampled
    );
}

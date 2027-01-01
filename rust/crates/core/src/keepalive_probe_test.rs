//! Host walks for the keepalive probe target (upstream keepalive.zig:152,
//! :173 and :191). The ticker's probe is committed each interval while a
//! request runs, ticks only while idle, and stops with the last request.
//! Labelled adaptation: the upstream walks construct `Keepalive` literals to
//! pin `idle_since = 1000`; Rust keeps those fields private, so the due/probe
//! walk drives the public `start_with_probe`, `due` and `probing` surface.

use crate::keepalive::{Keepalive, now_ns};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

fn until(value: &AtomicU32, want: u32) {
    for _ in 0..2000 {
        if value.load(Ordering::Acquire) >= want {
            return;
        }
        std::thread::yield_now();
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("timed out waiting for {want}");
}

/// Mirrors keepalive.zig:152 "a target with a probe has it committed while a
/// request runs, and its tick only while idle".
#[test]
fn a_target_with_a_probe_has_it_while_a_request_runs_and_its_tick_only_while_idle() {
    let commits = Arc::new(AtomicU32::new(0));
    let probes = Arc::new(AtomicU32::new(0));
    let target_commits = Arc::clone(&commits);
    let target = Arc::new(move || {
        target_commits.fetch_add(1, Ordering::Relaxed);
    });
    let probe_probes = Arc::clone(&probes);
    let probe = Arc::new(move || {
        probe_probes.fetch_add(1, Ordering::Relaxed);
    });
    let mut k = Keepalive::start_with_probe(target, Some(probe), Duration::from_secs(900));
    k.set_interval(Duration::from_millis(5));
    until(&commits, 1);
    assert_eq!(probes.load(Ordering::Acquire), 0); // idle: the tick, never the probe
    k.begin();
    until(&probes, 3); // a request runs: the probe each interval
    k.end();
    let ticked = commits.load(Ordering::Acquire);
    until(&commits, ticked + 2); // the request ended: ticks resume
    k.stop();
}

/// Mirrors keepalive.zig:173 "a probe is due only while a request runs: not
/// idle inside the window, past it, or once the last request ends".
#[test]
fn a_probe_is_due_only_while_a_request_runs() {
    let no_target: Arc<dyn Fn() + Send + Sync> = Arc::new(|| {});
    let no_probe: Arc<dyn Fn() + Send + Sync> = Arc::new(|| {});
    // a target with no probe never probes, even with a request running
    let plain = Keepalive::start(Arc::clone(&no_target), Duration::from_secs(900));
    plain.begin();
    assert!(!plain.probing());
    plain.end();
    drop(plain);

    let mut k = Keepalive::start_with_probe(no_target, Some(no_probe), Duration::from_secs(1));
    k.set_interval(Duration::from_millis(5));
    let at = now_ns();
    assert!(k.due(at + 50) && !k.probing()); // idle inside the window: the tick's interval, never the probe's
    assert!(!k.due(at + 1_000_000_001) && !k.probing()); // idle past the window: neither
    k.begin();
    k.begin();
    assert!(!k.due(now_ns()) && k.probing()); // a request runs: no tick, the probe
    k.end();
    assert!(k.probing()); // one of two requests still runs
    k.end();
    assert!(!k.probing()); // the last request ended
    k.stop();
}

/// Mirrors keepalive.zig:191 "past the keep-warm window an idle ticker commits
/// nothing, and the probe stops with the last request".
#[test]
fn past_the_keep_warm_window_idle_ticker_commits_nothing_and_probe_stops() {
    let commits = Arc::new(AtomicU32::new(0));
    let probes = Arc::new(AtomicU32::new(0));
    let gate = Arc::new(AtomicU32::new(0));
    let target_commits = Arc::clone(&commits);
    let target = Arc::new(move || {
        target_commits.fetch_add(1, Ordering::Relaxed);
    });
    let probe_probes = Arc::clone(&probes);
    let probe_gate = Arc::clone(&gate);
    let probe = Arc::new(move || {
        probe_probes.fetch_add(1, Ordering::Relaxed);
        while probe_gate.load(Ordering::Acquire) == 0 {
            std::thread::yield_now();
        }
    });
    // keep-warm 0: the window is closed from the start
    let mut k = Keepalive::start_with_probe(target, Some(probe), Duration::ZERO);
    k.set_interval(Duration::from_millis(5));
    for _ in 0..20 {
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(probes.load(Ordering::Acquire), 0); // idle: no probe, though the target has one
    }
    k.begin();
    until(&probes, 1); // a request runs: a probe arrives and parks in its gate
    k.end(); // the last request ends while it is parked
    gate.store(1, Ordering::Release);
    for _ in 0..20 {
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(probes.load(Ordering::Acquire), 1); // flat once no request runs
    }
    assert_eq!(commits.load(Ordering::Acquire), 0); // and the closed window never opened a tick
    k.stop();
}

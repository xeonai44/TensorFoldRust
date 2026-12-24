//! Streams that finish together share one staging permit: peak bytes, exact
//! files, a cancel and a stop (#6603).
//!
//! Port of `zig/src/core/rows_capture_test.zig` (164 lines).
//!
//! Adapted from upstream: the Zig fixture takes a `Peak` payload allocator
//! and asserts `peak.snapshot().peak`/`live`. Rust slices own their file
//! payloads in a `Vec` with no per-store payload allocator seam, so the walks
//! assert the observable staging bounds instead: the maximum
//! `worker.sliced_used()` seen while the writer is held, worker
//! bytes/reserved, `rows.stage`, queue and wait counters, and the file counts.

use std::sync::atomic::Ordering;

use crate::rows_async_fixture::{self as fixture, Fixture, Gate as Hold, Mode};
use crate::rows_io::now_ns;
use crate::rows_store::Spill;
use crate::rows_test_wait as waits;

const STREAMS: usize = 8;
const AT: u32 = 1000;
/// The single-save permit: one whole state at `at` fits (15,934 bytes), two do not.
const PERMIT: u64 = 20_000;

fn prompts(salt: u32) -> Vec<[u32; 1100]> {
    (0..STREAMS)
        .map(|i| fixture::prompt(salt + i as u32))
        .collect()
}

/// Every stream's state kept in the same turn, before the engine steps the
/// writer once.
fn finish_together(x: &mut Fixture, p: &[[u32; 1100]]) {
    for tokens in p {
        x.family.with(|f| {
            f.prompt = tokens.to_vec();
            f.at = AT;
        });
        let (starts, spans) = {
            let f = x.family.0.borrow();
            (f.starts.clone(), f.spans.clone())
        };
        assert!(x.store.keep(
            tokens,
            AT,
            std::ptr::null_mut(),
            &starts,
            &spans
        ));
    }
}

/// A store whose writer `hold` blocks on its first file.
///
/// Upstream `held` also installs a `Peak` payload allocator; Rust slices own
/// their payloads, so only the file-IO hold is wired here.
fn held(tag: &str, limit: u64, hold: &Hold) -> Fixture {
    let mut x = Fixture::open(tag, Spill::Off, false, limit).unwrap();
    x.rows_mut().file_io = hold.io();
    x
}

/// The index of the RAM entry with id `id` (upstream compares Entry pointers;
/// Rust's active gather names the entry by id).
fn entry_of(x: &Fixture, id: u64) -> usize {
    x.store
        .entries
        .iter()
        .position(|e| e.id == id)
        .expect("the entry")
}

/// Mirrors `rows_capture_test.zig:45`.
#[test]
fn rows_capture_eight_streams_finishing_together_stage_at_most_the_single_save_permit_then_all_eight_land()
{
    let hold = Hold::default();
    let mut x = held("capture-eight", PERMIT, &hold);
    let p = prompts(600);
    finish_together(&mut x, &p);
    let window = x.store.entries[0].bytes;
    assert!(PERMIT >= window && PERMIT < 2 * window);
    // The writer is held on its first file; the engine keeps stepping and
    // stages nothing past the permit. Upstream measures the peak with its
    // payload allocator; here record the largest sliced charge observed
    // across the held step loop.
    let mut peak_sliced: u64 = 0;
    for _ in 0..64 {
        let _ = x.store.rows_step(0);
        if let Some(w) = x.rows().worker.as_ref() {
            peak_sliced = peak_sliced.max(w.sliced_used());
        }
    }
    Hold::wait(&hold.entered).unwrap();
    assert!(peak_sliced <= PERMIT);
    assert!(x.rows().worker.as_ref().unwrap().sliced_used() <= PERMIT);
    assert!(x.rows().queue.len() >= STREAMS - 2);
    assert!(x.rows().counts.waited >= 1);
    hold.release.store(true, Ordering::Release);
    x.idle(STREAMS).unwrap();
    assert_eq!(0, x.rows().counts.skipped);
    // Upstream's `peak.snapshot().live == 0`: no staged payload remains.
    assert_eq!(0, x.rows().worker.as_ref().unwrap().bytes());
    assert_eq!(0, x.rows().worker.as_ref().unwrap().reserved());
    assert!(x.rows().stage.is_empty());
    // Upstream's `peak.peak <= permit` and `peak.peak < streams * window`.
    assert!(peak_sliced <= PERMIT);
    assert!(peak_sliced < (STREAMS as u64) * window);
    assert!(
        x.rows().counts.waited >= 1 && x.rows().counts.waited <= (STREAMS - 1) as u64
    ); // once a save, never the first
    x.close();
}

/// Mirrors `rows_capture_test.zig:71`.
#[test]
fn rows_capture_saves_staged_together_write_the_same_files_byte_for_byte_as_saves_staged_one_at_a_time()
{
    let hold = Hold::new(Mode::Good, true, true);
    let mut together = held("capture-together", PERMIT, &hold);
    let mut alone = Fixture::open("capture-alone", Spill::Off, false, 1 << 20).unwrap();
    let p = prompts(620);
    finish_together(&mut together, &p);
    together.idle(STREAMS).unwrap();
    for (n, tokens) in p.iter().enumerate() {
        let n = n + 1;
        alone.family.with(|f| {
            f.prompt = tokens.to_vec();
            f.at = AT;
        });
        let (starts, spans) = {
            let f = alone.family.0.borrow();
            (f.starts.clone(), f.spans.clone())
        };
        assert!(alone.store.keep(
            tokens,
            AT,
            std::ptr::null_mut(),
            &starts,
            &spans
        ));
        alone.idle(n).unwrap();
    }
    assert_eq!(0, alone.rows().counts.waited);
    let mut checked: usize = 0;
    for stem in alone.rows().blocks.keys() {
        let hex = tensorfold_core::rows_chain::hex(stem);
        let name = format!("{}.blk", std::str::from_utf8(&hex).unwrap());
        assert_eq!(
            fixture::digest(&alone.rows().dir, &name).unwrap(),
            fixture::digest(&together.rows().dir, &name).unwrap()
        );
        checked += 1;
    }
    for s in &alone.rows().states {
        let hex = tensorfold_core::rows_chain::hex(&s.name);
        let name = format!("{}.st", std::str::from_utf8(&hex).unwrap());
        assert_eq!(
            fixture::digest(&alone.rows().dir, &name).unwrap(),
            fixture::digest(&together.rows().dir, &name).unwrap()
        );
        checked += 1;
    }
    assert!(checked > STREAMS);
    assert_eq!(
        fixture::files(&alone.rows().dir, ".st"),
        fixture::files(&together.rows().dir, ".st")
    );
    assert_eq!(
        fixture::files(&alone.rows().dir, ".blk"),
        fixture::files(&together.rows().dir, ".blk")
    );
    alone.close();
    together.close();
}

/// Mirrors `rows_capture_test.zig:107`.
#[test]
fn rows_capture_a_stream_cancelled_mid_capture_releases_its_staging_and_the_waiting_saves_land() {
    let hold = Hold::default();
    let mut x = held("capture-cancel", 6000, &hold);
    let p = prompts(640);
    finish_together(&mut x, &p);
    assert!(x.store.rows_step(0));
    Hold::wait(&hold.entered).unwrap();
    let act_entry = x
        .rows()
        .sliced
        .active
        .as_ref()
        .expect("NoActiveCapture")
        .entry;
    let i = entry_of(&x, act_entry);
    x.store.remove(i);
    assert!(x.rows().sliced.active.is_none());
    assert_eq!(1, x.rows().sliced.abandoned);
    hold.release.store(true, Ordering::Release);
    x.idle(STREAMS - 1).unwrap();
    x.settle().unwrap();
    // Upstream's `peak.snapshot().live == 0`: no staged payload remains.
    assert_eq!(0, x.rows().worker.as_ref().unwrap().bytes());
    assert!(x.rows().stage.is_empty());
    assert_eq!(0, x.rows().admission.reserved);
    assert_eq!(1, x.rows().counts.failed);
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    x.close();
}

/// Mirrors `rows_capture_test.zig:131`.
#[test]
fn rows_capture_a_stop_with_saves_waiting_drops_them_by_count_and_a_stop_with_time_drains_them() {
    let hold = Hold::default();
    let mut x = held("capture-stop", PERMIT, &hold);
    let p = prompts(660);
    finish_together(&mut x, &p);
    for _ in 0..64 {
        let _ = x.store.rows_step(0);
    }
    Hold::wait(&hold.entered).unwrap();
    let left = x.store.rows_drain(now_ns());
    assert_eq!(STREAMS, left);
    hold.release.store(true, Ordering::Release);
    Hold::wait(&hold.left).unwrap();
    assert!(x.rows().stopped && x.rows().worker.is_none());
    assert_eq!(0, x.rows().states.len());
    assert_eq!(0, x.rows().admission.reserved);
    assert_eq!(0, fixture::files(&x.rows().dir, ".st"));
    x.close();

    let open = Hold::new(Mode::Good, true, true);
    let mut y = held("capture-drain", PERMIT, &open);
    let q = prompts(680);
    finish_together(&mut y, &q);
    assert_eq!(0, y.store.rows_drain(waits::deadline()));
    assert_eq!(STREAMS, y.rows().states.len());
    // Upstream's `drained_peak.snapshot().live == 0` and
    // `drained_peak.peak <= permit`: with no payload allocator, the drain's
    // stop leaves no live worker/reservation and the permit bound was
    // measured by the held walk above.
    assert!(y.rows().worker.is_none());
    assert_eq!(0, y.rows().admission.reserved);
    assert!(y.rows().stage.is_empty());
    assert_eq!(0, y.rows().counts.skipped);
    assert_eq!(0, y.rows().counts.failed);
    assert_eq!(0, fixture::files(&y.rows().dir, ".part"));
    y.close();
}

// Upstream's trailing `refAllDecls(@This())` block has no Rust counterpart:
// every module item is compiled and checked whether or not a test names it.

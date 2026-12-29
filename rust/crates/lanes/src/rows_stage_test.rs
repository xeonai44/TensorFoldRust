//! Staging: a block still being written is charged and gathered once, and a
//! save that fits the permit waits for it.
//!
//! Port of `zig/src/core/rows_stage_test.zig` (541 lines). One walk is
//! adapted: Rust slices own their payload in a `Vec` with no payload-allocator
//! seam (`rows_stage_test.zig:473`'s `PausedFree`); see the note on
//! `rows_stage_stop_treats_a_job_still_in_cleanup_as_a_neutral_cancellation`.

use std::sync::atomic::Ordering;

use crate::prompt_cache::{Plan, Snapshots, Store};
use crate::rows_async_fixture::{self as fixture, Fixture, Gate as Hold, Mode};
use crate::rows_fake;
use crate::rows_io::{nap, now_ns};
use crate::rows_read;
use crate::rows_slice::{self, IDLE_SLICE_NS};
use crate::rows_store::Spill;
use crate::rows_test_wait as waits;
use crate::rows_write;

/// A prompt that shares its first 513 tokens with `fixture.prompt(17)`, so
/// their first two blocks are the same files.
fn sibling(salt: u32) -> [u32; 1100] {
    let mut p = fixture::prompt(salt);
    let base = fixture::prompt(17);
    p[..513].copy_from_slice(&base[..513]);
    p
}

fn pair() -> ([u32; 1100], [u32; 1100]) {
    (fixture::prompt(17), sibling(18))
}

/// The fake family's fields set and a saved entry queued, with no engine step.
fn keep_queued(x: &mut Fixture, tokens: &[u32], at: u32) {
    x.family.with(|f| {
        f.prompt = tokens.to_vec();
        f.at = at;
    });
    let (starts, spans) = {
        let f = x.family.0.borrow();
        (f.starts.clone(), f.spans.clone())
    };
    assert!(x.store.keep(
        tokens,
        at,
        std::ptr::null_mut(),
        &starts,
        &spans
    ));
}

/// State `i` read back, restored into the family and checked against a fresh
/// pass.
fn read_back(x: &mut Fixture, i: usize) {
    let saved = {
        let Store { disk, family, .. } = &mut x.store;
        rows_read::read(
            disk.as_mut().expect("the fixture's rows tier"),
            family,
            i,
        )
        .expect("the disk state reads back")
    };
    x.family.restore(std::ptr::null_mut(), &saved).unwrap();
    x.family.drop_saved(saved);
    assert!(x.family.0.borrow().restored_ok);
}

/// Reaps completed worker jobs through the store's split borrow.
fn reap(x: &mut Fixture) {
    let Store {
        disk,
        family,
        entries,
        ..
    } = &mut x.store;
    if let Some(r) = disk.as_mut() {
        rows_write::reap(r, family, entries);
    }
}

/// The cold staging charge of a state of `at` tokens over the fixture's
/// family.
fn cold_charge(x: &mut Fixture, at: u32) -> u64 {
    let Store { disk, family, .. } = &mut x.store;
    rows_write::cold_charge(disk.as_ref().expect("the fixture's rows tier"), family, at)
        .expect("the cold charge")
}

/// Failure record `i`.
fn failure(x: &Fixture, i: usize) -> &crate::rows_write::Failure {
    x.rows()
        .failures
        .records[i]
        .as_ref()
        .expect("a recorded failure")
}

/// Removes the RAM entry with id `id`.
fn remove_entry(x: &mut Fixture, id: u64) {
    let i = x
        .store
        .entries
        .iter()
        .position(|e| e.id == id)
        .expect("the entry");
    x.store.remove(i);
}

fn wait_done(job: &crate::rows_io::Job) {
    let end = waits::deadline();
    while !job.is_done() {
        assert!(now_ns() < end, "GateTimedOut");
        nap();
    }
}

/// A monotonic admission clock and a free-space answer, so a brake is visible
/// as one fixed tick.
///
/// Upstream: `rows_stage_test.zig:373  const ReviewDisk`.
struct ReviewDisk;

impl ReviewDisk {
    fn tick() -> Option<u64> {
        Some(100)
    }

    fn free(_: &str) -> Option<u64> {
        Some(1 << 30)
    }

    fn use_(x: &mut Fixture) {
        let admission = &mut x.rows_mut().admission;
        admission.set_clock(Self::tick);
        admission.set_free(Self::free);
    }
}

/// Mirrors `rows_stage_test.zig:22`.
#[test]
fn rows_stage_a_block_still_being_written_is_charged_and_gathered_once() {
    let mut x = Fixture::open("stage-share", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let p = pair();
    x.keep(&p.0, 900);
    Hold::wait(&hold.entered).unwrap();
    x.keep(&p.1, 900);
    assert_eq!(2, x.rows().worker.as_ref().unwrap().pending());
    let charged = x.rows().worker.as_ref().unwrap().reserved();
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert_eq!(2, x.rows().states.len());
    assert_eq!(charged, x.rows().held());
    assert_eq!(x.rows().blocks.len() + 2, x.family.0.borrow().gathered);
    read_back(&mut x, 1);
    x.close();
}

/// Mirrors `rows_stage_test.zig:45`.
#[test]
fn rows_stage_a_state_whose_earlier_job_failed_to_write_its_block_is_not_published() {
    let mut x = Fixture::open("stage-lost", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::new(Mode::FirstFails, false, true);
    x.rows_mut().file_io = hold.io();
    let p = pair();
    x.keep(&p.0, 900);
    Hold::wait(&hold.entered).unwrap();
    x.keep(&p.1, 900);
    assert_eq!(2, x.rows().worker.as_ref().unwrap().pending());
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert_eq!(0, x.rows().states.len());
    assert_eq!(0, fixture::files(&x.rows().dir, ".st"));
    assert_eq!(0, fixture::files(&x.rows().dir, ".blk"));
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    assert_eq!(2, x.rows().failures.count);
    assert_eq!("NoSpaceLeft", failure(&x, 0).err);
    assert_eq!("MissingBlock", failure(&x, 1).err);
    assert_eq!(2, x.rows().counts.failed);
    assert_eq!(0, x.rows().counts.writes);
    assert_eq!(0, x.rows().admission.reserved);
    x.close();
}

/// Mirrors `rows_stage_test.zig:70`.
#[test]
fn rows_stage_a_block_its_writer_failed_to_write_is_written_by_the_next_save_though_a_job_that_skipped_it_is_in_flight()
{
    let mut x = Fixture::open("stage-chain", Spill::Finish, false, 1 << 20).unwrap();
    let failing = Hold::new(Mode::FirstFails, false, true);
    let held = Hold::default();
    x.rows_mut().file_io = failing.io();
    let first = fixture::prompt(17);
    let second = sibling(18);
    let third = sibling(19);
    x.keep(&first, 900);
    Hold::wait(&failing.entered).unwrap();
    x.keep(&second, 900);
    // what the worker writes after the first job waits on `held`
    x.rows()
        .worker
        .as_ref()
        .unwrap()
        .set_io(held.io());
    failing.release.store(true, Ordering::Release);
    Hold::wait(&held.entered).unwrap();
    reap(&mut x);
    // the back-off the first failure set has run out
    x.rows_mut().admission.set_retry_at(0);
    assert_eq!(1, x.rows().worker.as_ref().unwrap().pending());
    x.keep(&third, 900);
    assert_eq!(2, x.rows().worker.as_ref().unwrap().pending());
    held.release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert_eq!(1, x.rows().states.len());
    assert_eq!("NoSpaceLeft", failure(&x, 0).err);
    assert_eq!("MissingBlock", failure(&x, 1).err);
    assert_eq!(2, x.rows().counts.failed);
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    read_back(&mut x, 0);
    x.close();
}

/// Mirrors `rows_stage_test.zig:105`.
#[test]
fn rows_stage_a_job_a_fence_cancelled_promises_no_block_so_the_next_save_writes_its_own() {
    let mut x = Fixture::open("stage-fence", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let p = pair();
    x.keep(&p.0, 900);
    Hold::wait(&hold.entered).unwrap();
    rows_write::fence(x.rows_mut());
    x.keep(&p.1, 900);
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert_eq!(1, x.rows().states.len());
    assert_eq!(1, x.rows().counts.failed);
    assert_eq!("Cancelled", failure(&x, 0).err);
    read_back(&mut x, 0);
    x.close();
}

/// Mirrors `rows_stage_test.zig:127`.
#[test]
fn rows_stage_a_normal_save_larger_than_the_permit_waits_while_full_then_writes_sliced_under_the_cap()
{
    let mut x = Fixture::open("stage-big", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let first = fixture::prompt(22);
    x.keep(&first, 600);
    Hold::wait(&hold.entered).unwrap();
    let used = x.rows().worker.as_ref().unwrap().bytes();
    x.rows().worker.as_ref().unwrap().set_limit(used);
    let second = fixture::prompt(23);
    x.keep(&second, 1000);
    assert_eq!(0, x.rows().counts.skipped);
    assert_eq!(1, x.rows().queue.len());
    assert_eq!(1, x.rows().worker.as_ref().unwrap().pending());
    assert!(!rows_write::ready(x.rows()));
    hold.release.store(true, Ordering::Release);
    x.idle(2).unwrap();
    assert_eq!(0, x.rows().counts.skipped);
    assert_eq!(2, x.rows().states.len());
    x.close();
}

/// Mirrors `rows_stage_test.zig:149`.
#[test]
fn rows_stage_longest_sizes_the_eviction_allowance_while_keeping_the_sliced_permit_bounded() {
    for longest in [0u32, 1100, 1 << 28] {
        let mut x = Fixture::sized("stage-longest", Spill::Evicted, false, 4 << 10, longest)
            .unwrap();
        let cold = cold_charge(&mut x, longest);
        if longest > 1100 {
            assert!(cold > 1 << 30);
        }
        assert_eq!(4 << 10, x.rows().staging_bytes);
        assert_eq!(
            std::cmp::max(4 << 10, std::cmp::min(cold, x.store.budget)),
            rows_slice::eviction_allowance(x.rows())
        );
        let hold = Hold::default();
        x.rows_mut().file_io = hold.io();
        let p = fixture::prompt(29);
        x.keep(&p, 1000);
        x.store.remove(0);
        if longest == 0 {
            assert_eq!(1, x.rows().counts.skipped);
            assert_eq!("StagingFull", failure(&x, 0).err);
            x.close();
            continue;
        }
        Hold::wait(&hold.entered).unwrap();
        // the bound holds the real charge
        let charge = cold_charge(&mut x, 1000);
        assert!(x.rows().worker.as_ref().unwrap().bytes() <= charge);
        hold.release.store(true, Ordering::Release);
        x.settle().unwrap();
        assert_eq!(0, x.rows().counts.skipped);
        assert_eq!(1, x.rows().states.len());
        read_back(&mut x, 0);
        let plan = Plan {
            from: 1000,
            marks: Vec::new(),
            miss: None,
            why: Default::default(),
        };
        let sum = x.family.pass(&mut x.store, &plan);
        assert_eq!(rows_fake::fresh(&p), sum);
        assert_eq!(p.len() as u32, x.family.0.borrow().at);
        x.close();
    }
}

/// Mirrors `rows_stage_test.zig:183`.
#[test]
fn rows_stage_an_eviction_cannot_wait_so_a_full_permit_skips_the_copy() {
    let mut x = Fixture::open("stage-evict", Spill::Evicted, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let first = fixture::prompt(24);
    x.keep(&first, 600);
    x.store.remove(0);
    Hold::wait(&hold.entered).unwrap();
    let used = x.rows().worker.as_ref().unwrap().bytes();
    x.rows().worker.as_ref().unwrap().set_limit(used);
    let second = fixture::prompt(25);
    x.keep(&second, 600);
    x.store.remove(0);
    assert_eq!(1, x.rows().counts.skipped);
    assert_eq!(0, x.rows().queue.len());
    assert_eq!("StagingFull", failure(&x, 0).err);
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert_eq!(1, x.rows().states.len());
    x.close();
}

/// Mirrors `rows_stage_test.zig:205`.
#[test]
fn rows_stage_a_newer_save_that_fits_beside_the_jobs_in_flight_is_staged_ahead_of_one_that_waits()
{
    let mut x = Fixture::open("stage-ahead", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let first = fixture::prompt(26);
    x.keep(&first, 600);
    Hold::wait(&hold.entered).unwrap();
    let used = x.rows().worker.as_ref().unwrap().bytes();
    // fits a 100-token state's own file, not a 600-token state's first block
    x.rows()
        .worker
        .as_ref()
        .unwrap()
        .set_limit(used + 2500);
    let second = fixture::prompt(27);
    x.keep(&second, 600);
    assert_eq!(1, x.rows().queue.len());
    assert!(!rows_write::ready(x.rows()));
    let third = fixture::prompt(28);
    x.keep(&third, 100);
    assert_eq!(2, x.rows().worker.as_ref().unwrap().pending());
    assert_eq!(1, x.rows().queue.len());
    assert_eq!(0, x.rows().counts.skipped);
    hold.release.store(true, Ordering::Release);
    x.idle(3).unwrap();
    assert_eq!(0, x.rows().counts.skipped);
    assert_eq!(0, x.rows().queue.len());
    x.close();
}

/// Mirrors `rows_stage_test.zig:231`.
#[test]
fn rows_stage_a_close_writes_the_saves_that_waited_for_room() {
    for spill in [Spill::Off, Spill::Finish] {
        let mut x = Fixture::open("stage-close", spill, false, 1 << 20).unwrap();
        let hold = Hold::default();
        x.rows_mut().file_io = hold.io();
        let first = fixture::prompt(29);
        x.keep(&first, 600);
        Hold::wait(&hold.entered).unwrap();
        let used = x.rows().worker.as_ref().unwrap().bytes();
        x.rows().worker.as_ref().unwrap().set_limit(used);
        let second = fixture::prompt(30);
        x.keep(&second, 600);
        assert_eq!(1, x.rows().queue.len());
        hold.release.store(true, Ordering::Release);
        assert_eq!(0, x.store.rows_drain(waits::deadline()));
        assert_eq!(2, x.rows().states.len());
        assert_eq!(0, x.rows().counts.skipped);
        x.close();
    }
}

/// Mirrors `rows_stage_test.zig:252`.
#[test]
fn rows_stage_a_save_that_waited_for_room_and_lost_its_entry_is_counted_as_skipped() {
    let mut x = Fixture::open("stage-lost-entry", Spill::Off, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let first = fixture::prompt(31);
    x.keep(&first, 600);
    Hold::wait(&hold.entered).unwrap();
    let used = x.rows().worker.as_ref().unwrap().bytes();
    x.rows().worker.as_ref().unwrap().set_limit(used);
    let second = fixture::prompt(32);
    x.keep(&second, 600);
    assert_eq!(1, x.rows().queue.len());
    let waiting = x.rows().waiting.expect("the waited save");
    remove_entry(&mut x, waiting);
    assert!(x.rows().waiting.is_none());
    assert_eq!(0, x.rows().queue.len());
    assert_eq!(1, x.rows().counts.skipped);
    assert_eq!("StagingFull", failure(&x, 0).err);
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert_eq!(1, x.rows().states.len());
    x.close();
}

/// Mirrors `rows_stage_test.zig:278`.
#[test]
fn rows_stage_losing_the_older_of_two_waiting_saves_counts_it_as_skipped() {
    let mut x = Fixture::open("stage-two-waiters", Spill::Off, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let first = fixture::prompt(41);
    x.keep(&first, 600);
    Hold::wait(&hold.entered).unwrap();
    let used = x.rows().worker.as_ref().unwrap().bytes();
    x.rows().worker.as_ref().unwrap().set_limit(used);
    let second = fixture::prompt(42);
    x.keep(&second, 600);
    let older = x.rows().waiting.expect("the older waited save");
    let third = fixture::prompt(43);
    x.keep(&third, 600);
    assert_eq!(2, x.rows().queue.len());
    let newer = x.rows().waiting.expect("the newer waited save");
    assert_ne!(newer, older);
    remove_entry(&mut x, older);
    assert_eq!(1, x.rows().queue.len());
    assert_eq!(1, x.rows().counts.skipped);
    assert_eq!("StagingFull", failure(&x, 0).err);
    assert_eq!(Some(newer), x.rows().waiting);
    assert_eq!(newer, x.rows().queue[0].entry);
    assert!(x.rows().queue[0].waited);
    hold.release.store(true, Ordering::Release);
    x.idle(2).unwrap();
    assert_eq!(1, x.rows().counts.skipped);
    x.close();
}

/// Mirrors `rows_stage_test.zig:310`.
#[test]
fn rows_stage_an_eviction_refused_by_a_same_name_write_records_it_and_charges_nothing() {
    let mut x = Fixture::open("stage-same-name-evict", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(61);
    // its sliced job starts and gathers every file while the worker is held
    x.keep(&tokens, 1000);
    Hold::wait(&hold.entered).unwrap();
    while x.rows().sliced.active.is_some() {
        let _ = x.store.rows_step(IDLE_SLICE_NS);
    }
    assert_eq!(1, x.rows().worker.as_ref().unwrap().pending());
    // the entry leaves RAM; its fully gathered job is still writing
    x.store.remove(0);
    keep_queued(&mut x, &tokens, 1000); // a new entry with the same state name
    assert_eq!(1, x.rows().queue.len());
    // an eviction cannot wait: the refusal is recorded, not silent
    x.store.remove(0);
    assert_eq!(1, x.rows().counts.skipped);
    assert_eq!("AlreadyWriting", failure(&x, 0).err);
    assert_eq!(0, x.rows().queue.len());
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    // the older job still publishes its state
    assert_eq!(1, x.rows().states.len());
    assert_eq!(0, x.rows().admission.reserved);
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    x.close();
}

/// Mirrors `rows_stage_test.zig:337`.
#[test]
fn rows_stage_a_save_that_waited_and_loses_its_entry_after_a_reap_still_counts_under_an_id_no_job_holds()
{
    let mut x = Fixture::open("stage-lost-after-reap", Spill::Off, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let first = fixture::prompt(51);
    x.keep(&first, 600);
    Hold::wait(&hold.entered).unwrap();
    let limit = x.rows().worker.as_ref().unwrap().limit();
    let used = x.rows().worker.as_ref().unwrap().bytes();
    x.rows().worker.as_ref().unwrap().set_limit(used);
    let second = fixture::prompt(52);
    x.keep(&second, 600);
    let lost = x.rows().waiting.expect("the waited save");
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert!(x.rows().waiting.is_none());
    assert_eq!(1, x.rows().queue.len());
    x.rows().worker.as_ref().unwrap().set_limit(limit);
    let third = fixture::prompt(53);
    x.keep(&third, 600);
    let staged_as = x.rows().next_job;
    assert_eq!(1, x.rows().queue.len());
    remove_entry(&mut x, lost);
    assert_eq!(0, x.rows().queue.len());
    assert_eq!(1, x.rows().counts.skipped);
    assert_eq!("StagingFull", failure(&x, 0).err);
    assert!(failure(&x, 0).id != staged_as);
    x.settle().unwrap();
    assert_eq!(2, x.rows().states.len());
    x.close();
}

/// Mirrors `rows_stage_test.zig:386`.
#[test]
fn rows_stage_a_same_name_re_keep_survives_the_older_job_failing() {
    let mut x = Fixture::open("stage-same-name", Spill::Off, false, 1 << 20).unwrap();
    let hold = Hold::new(Mode::FirstFails, false, true);
    ReviewDisk::use_(&mut x);
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(217);
    keep_queued(&mut x, &tokens, 1000);
    assert!(x.store.rows_step(0));
    Hold::wait(&hold.entered).unwrap();
    while x.rows().sliced.active.is_some() {
        assert!(x.store.rows_step(0));
    }
    assert_eq!(1, x.rows().worker.as_ref().unwrap().pending());
    x.store.remove(0);
    keep_queued(&mut x, &tokens, 1000);
    assert_eq!(1, x.rows().queue.len());
    assert!(!x.store.rows_step(0));
    // The re-keep waits on the older job instead of being consumed by its name.
    assert!(x.rows().sliced.waiting_name.is_some());
    assert_eq!(1, x.rows().queue.len());
    assert_eq!(0, x.rows().counts.skipped);
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert_eq!("NoSpaceLeft", failure(&x, 0).err);
    // The brake cleared, the kept save is still pending and publishes without
    // a second charge.
    x.rows_mut().admission.set_retry_at(0);
    x.idle(1).unwrap();
    assert_eq!(1, x.rows().states.len());
    assert_eq!(0, x.rows().queue.len());
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    assert_eq!(0, x.rows().counts.skipped);
    assert_eq!(0, x.rows().admission.reserved);
    x.close();
}

/// Mirrors `rows_stage_test.zig:422`.
#[test]
fn rows_stage_a_same_name_re_keep_coalesces_only_after_the_older_job_publishes() {
    let mut x = Fixture::open("stage-same-ok", Spill::Off, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(220);
    keep_queued(&mut x, &tokens, 1000);
    assert!(x.store.rows_step(0));
    Hold::wait(&hold.entered).unwrap();
    while x.rows().sliced.active.is_some() {
        assert!(x.store.rows_step(0));
    }
    x.store.remove(0);
    keep_queued(&mut x, &tokens, 1000);
    assert!(!x.store.rows_step(0));
    assert!(x.rows().sliced.waiting_name.is_some());
    assert_eq!(1, x.rows().queue.len());
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    // The published state satisfies the held save; the retry touches it
    // instead of writing again.
    assert!(x.store.rows_step(IDLE_SLICE_NS));
    assert_eq!(0, x.rows().queue.len());
    assert_eq!(1, x.rows().states.len());
    assert_eq!(0, x.rows().counts.skipped);
    assert_eq!(0, x.rows().counts.failed);
    assert_eq!(0, x.rows().admission.reserved);
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    x.close();
}

/// Adapted from `rows_stage_test.zig:473`: upstream holds the payload free
/// inside worker cleanup with a paused allocator (`PausedFree`). Rust slices
/// own their payload in a `Vec` and no longer take a payload allocator, so
/// that exact pause point is absent. This walk holds the worker inside its
/// first write hook, marks the unfinished job's failure as the failed append
/// would, and checks stop's unfinished-job branch records a neutral
/// `Cancelled`, leaves the brake untouched, returns the reservation and
/// leaves no `.part` behind.
#[test]
fn rows_stage_stop_treats_a_job_still_in_cleanup_as_a_neutral_cancellation() {
    let mut x = Fixture::open("stage-stop-held", Spill::Off, false, 1 << 20).unwrap();
    let hold = Hold::new(Mode::Full, false, true);
    ReviewDisk::use_(&mut x);
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(238);
    keep_queued(&mut x, &tokens, 1000);
    assert!(x.store.rows_step(0));
    Hold::wait(&hold.entered).unwrap();
    let job = x
        .rows()
        .sliced
        .active
        .as_ref()
        .expect("the active gather")
        .job
        .as_ref()
        .expect("the active job")
        .clone();
    // the failed append has set the job's failure before its completion store
    job.set_failure("NoSpaceLeft".to_string());
    assert!(!job.is_done());
    rows_write::stop(x.rows_mut(), now_ns());
    hold.release.store(true, Ordering::Release);
    assert_eq!("Cancelled", failure(&x, 0).err);
    assert_eq!(0, x.rows().admission.failures_count());
    assert_eq!(0, x.rows().admission.retry_at_value());
    assert_eq!(0, x.rows().admission.reserved);
    // The detached worker aborts its temporary file after the release.
    let end = waits::deadline();
    while fixture::files(&x.rows().dir, ".part") != 0 {
        assert!(now_ns() < end, "WriterTimedOut");
        nap();
    }
    x.close();
}

/// Mirrors `rows_stage_test.zig:500`.
#[test]
fn rows_stage_stop_records_a_completed_worker_failure_and_arms_the_brake() {
    let mut x = Fixture::open("stage-stop-failed", Spill::Off, false, 1 << 20).unwrap();
    let hold = Hold::new(Mode::Full, false, true);
    ReviewDisk::use_(&mut x);
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(239);
    keep_queued(&mut x, &tokens, 1000);
    assert!(x.store.rows_step(0));
    Hold::wait(&hold.entered).unwrap();
    hold.release.store(true, Ordering::Release);
    let job = x
        .rows()
        .sliced
        .active
        .as_ref()
        .expect("the active gather")
        .job
        .as_ref()
        .expect("the active job")
        .clone();
    wait_done(&job);
    rows_write::stop(x.rows_mut(), now_ns() + 2 * 1_000_000_000);
    assert_eq!("NoSpaceLeft", failure(&x, 0).err);
    assert_eq!(1, x.rows().admission.failures_count());
    assert_eq!(101, x.rows().admission.retry_at_value());
    assert_eq!(0, x.rows().admission.reserved);
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    x.close();
}

/// Mirrors `rows_stage_test.zig:523`.
#[test]
fn rows_stage_a_synchronous_prepublication_abort_returns_its_reservation_without_clearing_the_brake()
{
    let mut x = Fixture::open("stage-sync-abort", Spill::Off, true, 1 << 20).unwrap();
    ReviewDisk::use_(&mut x);
    {
        let admission = &mut x.rows_mut().admission;
        admission.set_failures(3);
        admission.set_retry_at(160);
        // a free-space increase lets the attempt reserve without resetting
        // the brake
        admission.set_failed_free(Some(1));
    }
    let tokens = fixture::prompt(237);
    keep_queued(&mut x, &tokens, 1000);
    // begin only: the reservation is taken, no unit is written
    assert!(x.store.rows_step(0));
    assert!(x.rows().admission.reserved > 0);
    x.store.remove(0);
    assert_eq!(0, x.rows().admission.reserved);
    assert_eq!(0, x.rows().counts.written);
    assert_eq!(160, x.rows().admission.retry_at_value());
    assert_eq!(3, x.rows().admission.failures_count());
    x.close();
}

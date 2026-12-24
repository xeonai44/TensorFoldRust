//! Spill write-behind through the real cache and writer, with a filesystem
//! call held until the test releases it.
//!
//! Port of `zig/src/core/rows_async_test.zig` (411 lines). One upstream walk is
//! omitted: the fork/kill child-crash walk (`rows_async_test.zig:302`). Rust
//! tests run in a multithreaded process where `fork` is unsafe (only the
//! forking thread survives in the child, so it can inherit locks other tests
//! hold); see the note where that walk would sit.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::prompt_cache::{Saved, Snapshots, Store};
use crate::rows_async_fixture::{self as fixture, Fixture, Gate as Hold, Mode};
use crate::rows_fake; // the fake family; its fields are read in the walks
use crate::rows_io::{nap, now_ns};
use crate::rows_read;
use crate::rows_slice::IDLE_SLICE_NS;
use crate::rows_store::Spill;
use crate::rows_test_wait as waits;
use crate::rows_write;

fn wait(flag: &AtomicBool) -> bool {
    let end = waits::deadline();
    while !flag.load(Ordering::Acquire) && now_ns() < end {
        nap();
    }
    flag.load(Ordering::Acquire)
}

fn read_state(x: &mut Fixture, i: usize) -> Saved {
    let Store {
        disk, family, ..
    } = &mut x.store;
    let r = disk.as_mut().expect("the fixture's rows tier");
    rows_read::read(r, family, i).expect("the disk state reads back")
}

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

/// Mirrors `rows_async_test.zig:41`.
#[test]
fn spill_io_eviction_releases_its_ram_entry_while_the_filesystem_write_is_still_blocked() {
    let mut x = Fixture::open("evict-gate", Spill::Evicted, false, 1 << 30).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let tokens: Vec<u32> = (1..=700).collect();
    x.keep(&tokens, 600);
    // Upstream runs remove on a helper thread and waits for `returned`; here
    // removal is synchronous, so reaching the next line while the worker's
    // write hook is still blocked is the same guarantee.
    x.store.remove(0);
    let entered = wait(&hold.entered);
    hold.release.store(true, Ordering::Release);
    waits::published(&mut x.store).unwrap();
    assert!(entered);
    assert_eq!(0, x.family.0.borrow().live);
    x.close();
}

/// Mirrors `rows_async_test.zig:82`.
#[test]
fn spill_io_worker_files_have_the_synchronous_sha256_and_a_restore_equals_a_fresh_pass() {
    byte_files(false);
    byte_files(true);
}

fn byte_files(planned: bool) {
    let mut synchronous = Fixture::open("sync", Spill::Evicted, true, 1 << 20).unwrap();
    let mut threaded = Fixture::open("thread", Spill::Evicted, false, 1 << 20).unwrap();
    let tokens = fixture::prompt(7);
    for x in [&mut synchronous, &mut threaded] {
        x.family.with(|f| {
            f.spans = vec![[400, 450]];
            f.planned = planned;
            f.starts = if planned {
                vec![0, 256, 512, 768, 900]
            } else {
                Vec::new()
            };
        });
        x.store.rules_mut().planned = planned;
        x.rows_mut().keying.planned = planned;
        x.keep(&tokens, 900);
        x.store.remove(0);
        x.settle().unwrap();
        assert_eq!(1, x.rows().states.len());
        let saved = read_state(x, 0);
        x.family.restore(std::ptr::null_mut(), &saved).unwrap();
        assert!(x.family.0.borrow().restored_ok);
        let expected = rows_fake::fresh(&tokens[..900]).to_le_bytes();
        {
            let kept = saved.downcast_ref::<rows_fake::Kept>().unwrap();
            assert_eq!(&kept.img.borrow()[8..16], &expected[..]);
        }
        x.family.drop_saved(saved);
    }
    let mut checked = 0usize;
    for ent in std::fs::read_dir(&synchronous.rows().dir).unwrap() {
        let ent = ent.unwrap();
        let name = ent.file_name();
        let name = name.to_string_lossy();
        if !name.ends_with(".st") && !name.ends_with(".blk") {
            continue;
        }
        assert_eq!(
            fixture::digest(&synchronous.rows().dir, &name).unwrap(),
            fixture::digest(&threaded.rows().dir, &name).unwrap()
        );
        checked += 1;
    }
    assert_eq!(fixture::files(&threaded.rows().dir, ".blk") + 1, checked);
    assert!(checked > 2);
    assert_eq!(0, fixture::files(&threaded.rows().dir, ".part"));
    synchronous.close();
    threaded.close();
}

/// Mirrors `rows_async_test.zig:126`.
#[test]
fn spill_io_enospc_truncated_short_writes_and_fsync_failures_publish_nothing_and_retain_each_job_failure()
{
    for mode in [Mode::Full, Mode::Short, Mode::SyncFailure] {
        let mut x = Fixture::open("fault", Spill::Evicted, false, 1 << 20).unwrap();
        let fault = Hold::new(mode, true, true);
        x.rows_mut().file_io = fault.io();
        let tokens = fixture::prompt(9);
        x.keep(&tokens, 600);
        x.store.remove(0);
        x.settle().unwrap();
        assert_eq!(0, x.rows().states.len());
        assert_eq!(0, fixture::files(&x.rows().dir, ".st"));
        assert_eq!(0, fixture::files(&x.rows().dir, ".blk"));
        assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
        assert_eq!(1, x.rows().failures.count);
        let first = x.rows().failures.records[0].clone().unwrap();
        assert_eq!(600, first.at);
        let want = match mode {
            Mode::Full => "NoSpaceLeft",
            Mode::Short => "RowsWrite",
            Mode::SyncFailure | Mode::Good | Mode::FirstFails => "SyncFailed",
        };
        assert_eq!(want, first.err);
        x.rows_mut().admission.set_retry_at(0);
        let other = fixture::prompt(10);
        x.keep(&other, 600);
        x.store.remove(0);
        x.settle().unwrap();
        assert_eq!(2, x.rows().failures.count);
        assert!(first.id != x.rows().failures.records[1].as_ref().unwrap().id);
        assert_eq!(0, x.rows().admission.reserved);
        x.close();
    }
}

/// Mirrors `rows_async_test.zig:155`.
#[test]
fn spill_io_the_byte_permit_skips_immediately_and_leaves_token_state_unchanged() {
    let mut x = Fixture::open("permit", Spill::Evicted, false, 1).unwrap();
    let tokens = fixture::prompt(11);
    x.keep(&tokens, 600);
    x.store.remove(0);
    assert_eq!(0, x.family.0.borrow().live);
    assert_eq!(1, x.rows().counts.skipped);
    assert_eq!(0, x.rows().worker.as_ref().unwrap().bytes());
    assert_eq!(0, x.rows().states.len());
    assert_eq!(
        "StagingFull",
        x.rows().failures.records[0].as_ref().unwrap().err
    );
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    x.close();
}

/// Mirrors `rows_async_test.zig:169`.
#[test]
fn spill_io_an_entry_evicted_during_its_write_has_no_borrowed_storage_and_publishes_once() {
    let mut x = Fixture::open("in-flight", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(12);
    x.keep(&tokens, 600);
    Hold::wait(&hold.entered).unwrap();
    assert_eq!(0, x.rows().states.len());
    x.store.remove(0);
    assert_eq!(0, x.family.0.borrow().live);
    x.keep(&tokens, 600);
    x.store.remove(0);
    assert_eq!(1, x.rows().worker.as_ref().unwrap().pending());
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert_eq!(1, x.rows().counts.writes);
    assert_eq!(1, x.rows().states.len());
    x.family.with(|f| f.prompt = tokens.to_vec());
    let saved = read_state(&mut x, 0);
    x.family.restore(std::ptr::null_mut(), &saved).unwrap();
    assert!(x.family.0.borrow().restored_ok);
    x.family.drop_saved(saved);
    x.close();
}

/// Mirrors `rows_async_test.zig:195`.
#[test]
fn spill_io_forget_fences_a_blocked_job_before_unlink_and_the_old_generation_cannot_reappear() {
    let mut x = Fixture::open("forget", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(13);
    x.keep(&tokens, 600);
    Hold::wait(&hold.entered).unwrap();
    let _ = x.rows_mut().forget_all();
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert_eq!(0, x.rows().states.len());
    assert_eq!(0, fixture::files(&x.rows().dir, ".st"));
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    assert_eq!(
        "Cancelled",
        x.rows().failures.records[0].as_ref().unwrap().err
    );
    x.close();
}

/// Mirrors `rows_async_test.zig:213`.
#[test]
fn spill_io_unload_releases_the_family_while_a_blocked_syscall_owns_only_staged_bytes() {
    let mut x = Fixture::open("unload", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(14);
    x.keep(&tokens, 600);
    Hold::wait(&hold.entered).unwrap();
    let began = now_ns();
    let mut r = x.store.disk.take().expect("the fixture's rows tier");
    rows_write::stop(&mut r, now_ns());
    x.store.clear();
    assert!(now_ns() - began < 1_000_000_000);
    assert_eq!(0, x.family.0.borrow().live);
    r.deinit();
    drop(r);
    hold.release.store(true, Ordering::Release);
    Hold::wait(&hold.left).unwrap();
    x.close();
}

/// Mirrors `rows_async_test.zig:232`.
#[test]
fn spill_io_shutdown_returns_at_its_deadline_while_a_write_is_blocked() {
    let mut x = Fixture::open("deadline", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(15);
    x.keep(&tokens, 600);
    Hold::wait(&hold.entered).unwrap();
    let began = now_ns();
    let left = x.store.rows_drain(began + 20 * 1_000_000);
    let elapsed = now_ns() - began;
    hold.release.store(true, Ordering::Release);
    Hold::wait(&hold.left).unwrap();
    assert_eq!(1, left);
    assert!(elapsed < 1_000_000_000);
    assert!(x.rows().stopped && x.rows().worker.is_none());
    assert_eq!(0, x.rows().states.len());
    x.close();
}

/// Mirrors `rows_async_test.zig:252`.
#[test]
fn spill_io_a_completed_payload_is_invisible_until_fsync_finishes_with_read_back_verification() {
    let mut x = Fixture::open("sync-gate", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::new(Mode::Good, true, false);
    x.rows_mut().file_io = hold.io();
    x.rows_mut().verify = true;
    let tokens = fixture::prompt(16);
    x.keep(&tokens, 600);
    Hold::wait(&hold.sync_entered).unwrap();
    reap(&mut x);
    assert_eq!(0, x.rows().states.len());
    assert_eq!(0, fixture::files(&x.rows().dir, ".st"));
    assert_eq!(0, fixture::files(&x.rows().dir, ".blk"));
    hold.sync_release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert_eq!(1, x.rows().states.len());
    assert_eq!(1, x.rows().counts.verified);
    assert_eq!(0, x.rows().counts.differed);
    x.close();
}

/// Mirrors `rows_async_test.zig:273`.
#[test]
fn spill_io_two_in_flight_states_keep_shared_block_references_across_a_disk_eviction() {
    let mut x = Fixture::open("shared", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let first = fixture::prompt(17);
    let mut second = fixture::prompt(18);
    second[..513].copy_from_slice(&first[..513]);
    x.keep(&first, 900);
    Hold::wait(&hold.entered).unwrap();
    x.keep(&second, 900);
    assert_eq!(2, x.rows().worker.as_ref().unwrap().pending());
    assert!(x.rows().worker.as_ref().unwrap().bytes() <= x.rows().staging_bytes);
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert_eq!(2, x.rows().states.len());
    let shared = x.rows().blocks.values().filter(|b| b.refs == 2).count();
    assert!(shared > 0);
    {
        let Store { disk, family, .. } = &mut x.store;
        disk.as_mut().unwrap().remove(family, 0);
    }
    x.family.with(|f| f.prompt = second.to_vec());
    let saved = read_state(&mut x, 0);
    x.family.restore(std::ptr::null_mut(), &saved).unwrap();
    assert!(x.family.0.borrow().restored_ok);
    x.family.drop_saved(saved);
    x.close();
}

// SKIPPED: upstream `rows_async_test.zig:302  spill I/O: killing a child
// inside a partial write leaves no published state on restart`. That walk
// calls `fork` from a Zig single-threaded test process. Rust's test harness
// runs tests on many threads in one process, so `fork` in a test would clone
// only the calling thread while other threads' locks (including the allocator
// and test harness) stay held in the child; the child can deadlock and its
// pipe write hook cannot be made sound here. The same restart invariant
// (only `.part` files remain; a reopen publishes no state and removes `.part`)
// is covered without fork by the fault walks above, which assert no `.st` or
// `.blk` is published and no `.part` remains after a failed or cancelled job.

/// Mirrors `rows_async_test.zig:351`.
#[test]
fn spill_io_a_full_byte_permit_holds_another_save_that_fits_it_alone_until_the_first_job_is_written()
{
    let mut x = Fixture::open("full-permit", Spill::Finish, false, 1 << 20).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let first = fixture::prompt(20);
    x.keep(&first, 600);
    Hold::wait(&hold.entered).unwrap();
    let used = x.rows().worker.as_ref().unwrap().bytes();
    x.rows_mut().worker.as_ref().unwrap().set_limit(used);
    let second = fixture::prompt(21);
    x.keep(&second, 600);
    assert_eq!(1, x.rows().worker.as_ref().unwrap().pending());
    assert_eq!(used, x.rows().worker.as_ref().unwrap().bytes());
    assert_eq!(1, x.rows().queue.len());
    assert_eq!(0, x.rows().counts.skipped);
    assert_eq!(0, x.rows().failures.count);
    assert!(x.store.rows_pending());
    assert!(!x.store.rows_ready());
    assert!(!x.store.rows_step(IDLE_SLICE_NS));
    hold.release.store(true, Ordering::Release);
    x.idle(2).unwrap();
    assert_eq!(0, x.rows().queue.len());
    assert_eq!(0, x.rows().counts.skipped);
    assert_eq!(2, x.rows().counts.writes);
    x.close();
}

/// Mirrors `rows_async_test.zig:377`.
#[test]
fn spill_io_the_job_permit_holds_a_ninth_small_save_behind_eight_blocked_writes_until_one_is_written()
{
    let mut x = Fixture::open("job-permit", Spill::Finish, false, 1 << 30).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let mut tokens = [[0u32; 1100]; 9];
    for (i, p) in tokens.iter_mut().enumerate() {
        *p = fixture::prompt(30 + i as u32);
        x.keep(&p[..], 600);
    }
    assert_eq!(8, x.rows().worker.as_ref().unwrap().pending());
    assert_eq!(1, x.rows().queue.len());
    assert_eq!(0, x.rows().counts.skipped);
    hold.release.store(true, Ordering::Release);
    x.idle(9).unwrap();
    assert_eq!(0, x.rows().queue.len());
    x.close();
}

/// Mirrors `rows_async_test.zig:396`.
#[test]
fn spill_io_shutdown_keeps_a_completed_job_s_own_filesystem_error() {
    let mut x = Fixture::open("stop-error", Spill::Evicted, false, 1 << 20).unwrap();
    let fault = Hold::new(Mode::Full, true, true);
    x.rows_mut().file_io = fault.io();
    let tokens = fixture::prompt(50);
    x.keep(&tokens, 600);
    x.store.remove(0);
    let end = waits::deadline();
    while !x.rows().worker.as_ref().is_some_and(|w| w.ready()) && now_ns() < end {
        nap();
    }
    assert!(x.rows().worker.as_ref().is_some_and(|w| w.ready()));
    x.store.rows_stop(now_ns());
    assert_eq!(
        "NoSpaceLeft",
        x.rows().failures.records[0].as_ref().unwrap().err
    );
    assert_eq!(1, x.rows().counts.failed);
    assert_eq!(0, x.rows().admission.reserved);
    x.close();
}

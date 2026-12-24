//! Sliced gather: per-file staging cap, slice bounds, verify-before-free
//! and mid-job abandons (#3370 PR 1).
//!
//! Port of `zig/src/core/rows_slice_test.zig` (544 lines; 15 walks). Rust
//! slices own their payload in a `Vec` and have no per-store payload
//! allocator, so the upstream `Peak`/`FailingAllocator` byte assertions are
//! adapted to the port's observable bounds (`worker.sliced_used()`,
//! `worker.bytes()`, `rows.stage`, file counts and restore/hash equality);
//! see each walk's note. The OOM walk uses the fake family's test-only
//! `gather_error` seam to refuse a copy with `OutOfMemory`, which reaches the
//! same abandon-and-record path. The borrowable-family hook is the fake's
//! `transient_from` trigger (the port's `has_transient`).

use std::sync::atomic::Ordering;

use crate::prompt_cache::{Saved, Snapshots, Store};
use crate::rows_async_fixture::{self as fixture, Fixture, Gate as Hold, Mode};
use crate::rows_fake;
use crate::rows_io::{nap, now_ns};
use crate::rows_read;
use crate::rows_slice;
use crate::rows_store::{Options, Rows, Spill};
use crate::rows_test_wait as waits;
use crate::rows_write;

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

/// Waits until `check` holds or the test wait's deadline passes.
fn wait_until(mut check: impl FnMut() -> bool) {
    let end = waits::deadline();
    while !check() {
        assert!(now_ns() < end, "WaitTimedOut");
        nap();
    }
}

/// The entry kept at `at`; the fixture keeps one state per position.
fn entry_at(x: &Fixture, at: u32) -> usize {
    x.store
        .entries
        .iter()
        .position(|e| e.at == at)
        .expect("the entry kept at that position")
}

/// State `i` read back into a new kept state of the family.
fn read_state(x: &mut Fixture, i: usize) -> Saved {
    let Store {
        disk, family, ..
    } = &mut x.store;
    let r = disk.as_mut().expect("the fixture's rows tier");
    rows_read::read(r, family, i).expect("the disk state reads back")
}

/// State `i` read back, restored into the family and checked against a fresh
/// pass.
fn read_back(x: &mut Fixture, i: usize) {
    let saved = read_state(x, i);
    x.family.restore(std::ptr::null_mut(), &saved).unwrap();
    x.family.drop_saved(saved);
    assert!(x.family.0.borrow().restored_ok);
}

/// Waits until a worker job is marked done.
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
/// Upstream: `rows_slice_test.zig:424  const ReviewDisk`.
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

/// The startup plan over the fixture's split `Store` borrow.
fn host_bytes(x: &mut Fixture) -> u64 {
    let Store {
        disk, family, ..
    } = &mut x.store;
    rows_slice::host_bytes(disk.as_ref().expect("the fixture's rows tier"), family)
}

fn host_plan(x: &mut Fixture) -> String {
    let Store {
        disk, family, ..
    } = &mut x.store;
    rows_slice::format_host_plan(disk.as_ref().expect("the fixture's rows tier"), family)
}

/// Mirrors `rows_slice_test.zig:38`. Adapted: the upstream walk measures the
/// payload allocator's peak/live bytes; Rust owns slice payloads in `Vec`s
/// with no per-store allocator, so after the write reaps we assert the
/// observable equivalent: the worker holds no staged bytes and no `.part`
/// remains, while every `.st`/`.blk` file digests equal to the uncapped
/// whole-image staging and the state restores.
#[test]
fn rows_slice_a_cold_save_larger_than_the_per_file_permit_hashes_equal_to_whole_staging_and_restores()
{
    for planned in [false, true] {
        for verify in [false, true] {
            let mut whole =
                Fixture::open("slice-whole", Spill::Evicted, false, 1 << 20).unwrap();
            let mut sliced = Fixture::open("slice-cap", Spill::Off, false, 6000).unwrap();
            sliced.rows_mut().verify = verify;
            let tokens = fixture::prompt(201);
            for x in [&mut whole, &mut sliced] {
                x.family.with(|f| {
                    f.spans = vec![[400, 450]];
                    f.planned = planned;
                    f.starts = if planned {
                        vec![0, 256, 512, 768, 1000]
                    } else {
                        Vec::new()
                    };
                });
                x.store.rules_mut().planned = planned;
                x.rows_mut().keying.planned = planned;
                x.keep(&tokens, 1000);
            }
            whole.store.remove(0);
            whole.settle().unwrap();
            assert_eq!(0, sliced.rows().counts.skipped);
            sliced.idle(1).unwrap();
            assert_eq!(0, sliced.rows().counts.skipped);
            assert_eq!(1, sliced.rows().states.len());
            // upstream `peak.snapshot().live == 0`: the worker holds no charge
            // and no borrowed scratch page after the write reaps.
            let w = sliced.rows().worker.as_ref().expect("the worker");
            assert_eq!(0, w.sliced_used());
            assert_eq!(0, w.bytes());
            assert!(sliced.rows().stage.is_empty());
            if verify {
                assert_eq!(1, sliced.rows().counts.verified);
                assert_eq!(0, sliced.rows().counts.differed);
            }
            let whole_dir = whole.rows().dir.clone();
            let sliced_dir = sliced.rows().dir.clone();
            let mut checked = 0usize;
            for ent in std::fs::read_dir(&whole_dir).unwrap() {
                let ent = ent.unwrap();
                let name = ent.file_name();
                let name = name.to_string_lossy().into_owned();
                if !name.ends_with(".st") && !name.ends_with(".blk") {
                    continue;
                }
                assert_eq!(
                    fixture::digest(&whole_dir, &name).unwrap(),
                    fixture::digest(&sliced_dir, &name).unwrap()
                );
                checked += 1;
            }
            assert!(checked > 3);
            assert_eq!(0, fixture::files(&sliced_dir, ".part"));
            read_back(&mut sliced, 0);
            whole.close();
            sliced.close();
        }
    }
}

/// Mirrors `rows_slice_test.zig:86`. Adapted: without the upstream payload
/// allocator's peak counter, the held loop asserts the worker's charged
/// slice bytes never exceed `staging_bytes` and stay positive while the
/// worker is blocked, and after idle that the charge is zero and `stage`
/// scratch stayed unused.
#[test]
fn rows_slice_one_step_gathers_one_slice_and_peak_staged_payload_stays_under_the_cap_while_the_worker_is_held()
{
    let mut x = Fixture::open("slice-peak", Spill::Off, false, 6000).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(202);
    keep_queued(&mut x, &tokens, 1000);
    assert!(x.store.rows_step(0));
    assert_eq!(1, x.family.0.borrow().gathered);
    assert!(x.rows().sliced.active.is_some());
    Hold::wait(&hold.entered).unwrap();
    // Keep stepping while the worker is blocked on file 0: the cap must stop
    // gathering at or under 6000 bytes.
    let mut steps = 0usize;
    while x.store.rows_step(0) {
        let used = x.rows().worker.as_ref().unwrap().sliced_used();
        assert!(used > 0 && used <= x.rows().staging_bytes, "{used}");
        steps += 1;
        assert!(steps < 16);
    }
    assert!(x.rows().sliced.active.is_some());
    let used = x.rows().worker.as_ref().unwrap().sliced_used();
    assert!(used > 0 && used <= x.rows().staging_bytes, "{used}");
    assert!(!rows_write::ready(x.rows()));
    hold.release.store(true, Ordering::Release);
    x.idle(1).unwrap();
    assert!(x.rows().sliced.active.is_none());
    let w = x.rows().worker.as_ref().expect("the worker");
    assert_eq!(0, w.sliced_used());
    assert_eq!(0, w.bytes());
    assert!(x.rows().stage.is_empty());
    assert_eq!(1, x.rows().states.len());
    x.close();
}

/// Mirrors `rows_slice_test.zig:116`. Adapted: upstream observes the payload
/// peak between `staging_bytes` and the whole charged state. Here a gate
/// holds the worker inside its first write, so `worker.sliced_used()` shows
/// the one oversized file charged alone above the permit and below the whole
/// state's byte estimate; releasing the gate finishes the save and restores.
#[test]
fn rows_slice_a_single_file_larger_than_the_whole_permit_goes_alone_once_earlier_payloads_free() {
    let mut x = Fixture::open("slice-alone", Spill::Off, false, 1024).unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(203);
    x.keep(&tokens, 1000);
    Hold::wait(&hold.entered).unwrap();
    let used = x.rows().worker.as_ref().unwrap().sliced_used();
    let entry_bytes = x.store.entries[0].bytes;
    assert!(used > x.rows().staging_bytes, "{used}");
    assert!(used < entry_bytes, "{used} < {entry_bytes}");
    hold.release.store(true, Ordering::Release);
    x.idle(1).unwrap();
    assert_eq!(0, x.rows().counts.skipped);
    assert_eq!(1, x.rows().states.len());
    assert_eq!(0, x.rows().worker.as_ref().unwrap().sliced_used());
    read_back(&mut x, 0);
    x.close();
}

/// Mirrors `rows_slice_test.zig:135`. Adapted: replaces the allocator's live
/// payload count with the worker's zero charge at the abandon point and zero
/// staged bytes after settle.
#[test]
fn rows_slice_an_entry_leaving_ram_mid_job_abandons_cleanly_with_no_files_no_part_and_no_dangling_entry()
{
    for spill in [Spill::Off, Spill::Finish] {
        let mut x = Fixture::open("slice-drop", spill, false, 1 << 20).unwrap();
        let hold = Hold::default();
        x.rows_mut().file_io = hold.io();
        let tokens = fixture::prompt(204);
        keep_queued(&mut x, &tokens, 1000);
        assert!(x.store.rows_step(0));
        assert!(x.rows().sliced.active.is_some());
        Hold::wait(&hold.entered).unwrap();
        x.store.remove(0);
        assert!(x.rows().sliced.active.is_none());
        assert_eq!(0, x.family.0.borrow().live);
        assert_eq!(1, x.rows().sliced.abandoned);
        hold.release.store(true, Ordering::Release);
        x.settle().unwrap();
        assert_eq!(0, x.rows().states.len());
        assert_eq!(0, fixture::files(&x.rows().dir, ".st"));
        assert_eq!(0, fixture::files(&x.rows().dir, ".blk"));
        assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
        assert_eq!(0, x.rows().admission.reserved);
        assert_eq!(0, x.rows().worker.as_ref().unwrap().bytes());
        assert_eq!(1, x.rows().counts.failed);
        assert_eq!(
            "EntryDropped",
            x.rows().failures.records[0].as_ref().unwrap().err
        );
        x.close();
    }
}

/// Mirrors `rows_slice_test.zig:167`. Adapted: Rust payload `Vec` allocation
/// cannot be made to fail without an aborting allocator seam, and no
/// allocator argument is added to production. The fake family's test-only
/// `gather_error` refuses the copy with `OutOfMemory`, exercising the same
/// abandon-and-record path and proving no publication and no disk-floor
/// brake.
#[test]
fn rows_slice_a_gather_oom_abandons_with_no_publication_and_leaves_the_disk_floor_brake_and_daily_bytes_alone()
{
    let mut x = Fixture::open("slice-oom", Spill::Off, false, 1 << 20).unwrap();
    x.family.with(|f| f.gather_error = Some(crate::rows_store::Error::OutOfMemory));
    let tokens = fixture::prompt(215);
    keep_queued(&mut x, &tokens, 1000);
    assert!(x.store.rows_step(0));
    assert!(x.rows().sliced.active.is_none());
    assert_eq!(1, x.rows().sliced.abandoned);
    x.settle().unwrap();
    assert_eq!(1, x.rows().counts.failed);
    assert_eq!(
        "OutOfMemory",
        x.rows().failures.records[0].as_ref().unwrap().err
    );
    assert_eq!(0, x.rows().counts.written);
    assert_eq!(0, x.rows().states.len());
    assert_eq!(0, fixture::files(&x.rows().dir, ".st"));
    assert_eq!(0, fixture::files(&x.rows().dir, ".blk"));
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    assert_eq!(0, x.rows().admission.reserved);
    // Nothing was published, so a host OOM is not a full disk: no free-disk
    // brake, no daily bytes.
    assert_eq!(0, x.rows().admission.failures_count());
    assert_eq!(0, x.rows().admission.retry_at_value());
    x.close();
}

/// Mirrors `rows_slice_test.zig:191`. Adapted: `Fake::stale_saved` is the
/// port's `whole` hook; the worker's zero charge replaces the payload
/// allocator's live count, and after settle the worker's bytes are zero too.
#[test]
fn rows_slice_an_image_losing_its_pages_mid_job_abandons_with_no_files_no_part_and_nothing_to_find() {
    let mut x = Fixture::open("slice-not-whole", Spill::Off, false, 1 << 20).unwrap();
    let tokens = fixture::prompt(205);
    keep_queued(&mut x, &tokens, 1000);
    assert!(x.store.rows_step(0));
    assert!(x.rows().sliced.active.is_some());
    // Let the worker seal file 0 to a .part file and free its payload before
    // the image loses its pages.
    wait_until(|| x.rows().worker.as_ref().unwrap().sliced_used() == 0);
    assert_eq!(1, fixture::files(&x.rows().dir, ".part"));
    let stale = fake_saved_ptr(&x);
    x.family.with(|f| f.stale_saved = Some(stale));
    assert!(x.store.rows_step(0));
    assert!(x.rows().sliced.active.is_none());
    assert_eq!(1, x.rows().sliced.abandoned);
    x.settle().unwrap();
    assert_eq!(0, x.rows().states.len());
    assert_eq!(0, fixture::files(&x.rows().dir, ".st"));
    assert_eq!(0, fixture::files(&x.rows().dir, ".blk"));
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    assert_eq!(0, x.rows().admission.reserved);
    assert_eq!(0, x.rows().worker.as_ref().unwrap().bytes());
    assert_eq!(
        "NotWhole",
        x.rows().failures.records[0].as_ref().unwrap().err
    );
    let root = x.root.clone();
    let mut fam = x.family.clone();
    let reopened = Rows::open(
        &mut fam,
        Options {
            root,
            identity: 7,
            cap: 1 << 30,
            daily: 1 << 30,
            floor: 0,
            lookahead: 1,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(0, reopened.states.len());
    assert_eq!(0, reopened.blocks.len());
    drop(reopened);
    x.close();
}

/// The saved pointer of the fixture's sole entry, for the fake's stale-image
/// run (upstream swaps the image's `whole` hook instead).
fn fake_saved_ptr(x: &Fixture) -> usize {
    rows_fake::Fake::saved_ptr(&x.store.entries[0].saved) as usize
}

/// Mirrors `rows_slice_test.zig:237`. Adapted: `Store::clear` owns and drops
/// the rows tier in this port, so the clear arm checks the captured directory
/// has no files and the store detached its tier (the active gather is fenced
/// and stopped by `clear`); the forget and deinit arms keep the rows tier
/// observable. The deinit arm stops the taken tier, clears the store's
/// entries, deinits the tier and reopens the root.
#[test]
fn rows_slice_clear_forget_all_and_deinit_under_a_running_sliced_job_leave_no_file_no_part_and_nothing_to_find()
{
    enum Mode_ {
        Clear,
        Forget,
        Deinit,
    }
    for mode in [Mode_::Clear, Mode_::Forget, Mode_::Deinit] {
        let mut x = Fixture::open("slice-close", Spill::Off, false, 1 << 20).unwrap();
        let dir = x.rows().dir.clone();
        let root = x.root.clone();
        let tokens = fixture::prompt(206);
        keep_queued(&mut x, &tokens, 1000);
        assert!(x.store.rows_step(0));
        assert!(x.rows().sliced.active.is_some());
        wait_until(|| x.rows().worker.as_ref().unwrap().sliced_used() == 0);
        assert_eq!(1, fixture::files(&dir, ".part"));
        match mode {
            Mode_::Clear => {
                x.store.clear();
                // upstream `r.sliced.active == null` and `r.states.len() == 0`;
                // the port's clear detaches and drops the rows tier.
                assert!(x.store.disk.is_none());
                assert!(x.store.entries.is_empty());
                assert_eq!(0, fixture::files(&dir, ".st"));
                assert_eq!(0, fixture::files(&dir, ".blk"));
                assert_eq!(0, fixture::files(&dir, ".part"));
            }
            Mode_::Forget => {
                let _ = x.rows_mut().forget_all();
                assert!(x.rows().sliced.active.is_none());
                x.settle().unwrap();
                assert_eq!(0, x.rows().states.len());
                assert_eq!(0, fixture::files(&dir, ".st"));
                assert_eq!(0, fixture::files(&dir, ".blk"));
                assert_eq!(0, fixture::files(&dir, ".part"));
                assert_eq!(0, x.rows().worker.as_ref().unwrap().bytes());
            }
            Mode_::Deinit => {
                let mut r = x.store.disk.take().expect("the fixture's rows tier");
                rows_write::stop(&mut r, now_ns());
                x.store.clear();
                r.deinit();
                drop(r);
                assert_eq!(0, fixture::files(&dir, ".st"));
                assert_eq!(0, fixture::files(&dir, ".blk"));
                assert_eq!(0, fixture::files(&dir, ".part"));
                let mut fam = x.family.clone();
                let reopened = Rows::open(
                    &mut fam,
                    Options {
                        root,
                        identity: 7,
                        cap: 1 << 30,
                        daily: 1 << 30,
                        floor: 0,
                        lookahead: 1,
                        cadence: Some(crate::rows_cadence::Policy::default()),
                        ..Options::default()
                    },
                )
                .unwrap();
                assert_eq!(0, reopened.states.len());
                assert_eq!(0, reopened.blocks.len());
                drop(reopened);
            }
        }
        x.close();
    }
}

/// Mirrors `rows_slice_test.zig:303`.
#[test]
fn rows_slice_an_eviction_beside_an_active_sliced_job_uses_its_separate_allowance_without_deadlocking() {
    let mut x = Fixture::sized("slice-evict-beside", Spill::Finish, false, 6000, 1100)
        .unwrap();
    let first = fixture::prompt(207);
    let second = fixture::prompt(208);
    keep_queued(&mut x, &first, 1000);
    keep_queued(&mut x, &second, 1000);
    // Start slicing `second` (newest) for one file, then evict `first` (still
    // queued) into the eviction allowance.
    assert!(x.store.rows_step(0));
    assert!(x.rows().sliced.active.is_some());
    x.store.remove(0); // evicts `first`, which was kept first at index 0
    assert_eq!(2, x.rows().worker.as_ref().unwrap().pending());
    x.idle(2).unwrap();
    assert_eq!(0, x.rows().counts.skipped);
    assert_eq!(2, x.rows().states.len());
    x.close();
}

/// Mirrors `rows_slice_test.zig:320`.
#[test]
fn rows_slice_an_eviction_sharing_an_abandoned_sliced_jobs_blocks_still_publishes_with_no_missing_block()
{
    let mut x = Fixture::sized("slice-evict-abandoned", Spill::Finish, false, 6000, 1100)
        .unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let first = fixture::prompt(211);
    let mut second = fixture::prompt(212);
    second[..513].copy_from_slice(&first[..513]); // their first two blocks are the same files
    keep_queued(&mut x, &first, 900);
    assert!(x.store.rows_step(0)); // the sliced save starts and gathers one file
    assert!(x.rows().sliced.active.is_some());
    Hold::wait(&hold.entered).unwrap();
    // Evicting the sibling stages its whole image while the sliced save still
    // owes the shared blocks.
    keep_queued(&mut x, &second, 1000);
    let second_idx = entry_at(&x, 1000);
    x.store.remove(second_idx);
    // Evicting the sliced save's own entry abandons its gather, so its
    // promise of those blocks is void.
    let first_idx = entry_at(&x, 900);
    x.store.remove(first_idx);
    assert!(x.rows().sliced.active.is_none());
    assert_eq!(1, x.rows().sliced.abandoned);
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    for rec in x.rows().failures.records.iter().flatten() {
        assert_ne!("MissingBlock", rec.err);
    }
    assert_eq!(1, x.rows().counts.failed); // the abandoned gather alone
    assert_eq!(
        "EntryDropped",
        x.rows().failures.records[0].as_ref().unwrap().err
    );
    assert_eq!(1, x.rows().counts.writes);
    assert_eq!(1, x.rows().states.len());
    assert_eq!(
        x.rows().blocks.len(),
        fixture::files(&x.rows().dir, ".blk")
    );
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    let saved = read_state(&mut x, 0);
    x.family.drop_saved(saved);
    x.close();
}

/// Mirrors `rows_slice_test.zig:353`.
#[test]
fn rows_slice_an_eviction_that_gathers_a_live_sliced_jobs_blocks_too_publishes_each_block_once() {
    let mut x = Fixture::sized("slice-evict-shared", Spill::Finish, false, 6000, 1100)
        .unwrap();
    let hold = Hold::default();
    x.rows_mut().file_io = hold.io();
    let first = fixture::prompt(213);
    let mut second = fixture::prompt(214);
    second[..513].copy_from_slice(&first[..513]);
    keep_queued(&mut x, &first, 900);
    assert!(x.store.rows_step(0));
    assert!(x.rows().sliced.active.is_some());
    Hold::wait(&hold.entered).unwrap();
    // The sibling's eviction stages the shared blocks it cannot trust the
    // live gather for; both keep going.
    keep_queued(&mut x, &second, 1000);
    let second_idx = entry_at(&x, 1000);
    x.store.remove(second_idx);
    hold.release.store(true, Ordering::Release);
    x.idle(2).unwrap();
    x.settle().unwrap();
    assert_eq!(0, x.rows().counts.failed);
    assert_eq!(2, x.rows().states.len());
    assert_eq!(
        x.rows().blocks.len(),
        fixture::files(&x.rows().dir, ".blk")
    );
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    // The blocks both jobs gathered are written once: the bytes charged match
    // the unique files on disk.
    let mut on_disk: u64 = 0;
    for b in x.rows().blocks.values() {
        on_disk += b.bytes;
    }
    for s in &x.rows().states {
        on_disk += s.own;
    }
    assert_eq!(on_disk, x.rows().counts.written);
    x.close();
}

/// Mirrors `rows_slice_test.zig:384`. Adapted: the borrowed family hook is
/// `transient_from`, which sets `has_transient` — the port's whole-image
/// borrowing trigger for spill-off families.
#[test]
fn rows_slice_host_bytes_and_startup_plan_name_the_sliced_cap_plus_every_whole_image_allowance() {
    let mut off = Fixture::sized("slice-plan-off", Spill::Off, false, 1 << 20, 1100).unwrap();
    let mut on = Fixture::sized("slice-plan-on", Spill::Finish, false, 1 << 20, 1100).unwrap();
    let mut borrowed =
        Fixture::sized("slice-plan-borrowed", Spill::Off, false, 1 << 20, 1100).unwrap();
    borrowed.family.with(|f| f.transient_from = Some(0));
    let off_staging = off.rows().staging_bytes;
    assert_eq!(off_staging, host_bytes(&mut off));
    let on_staging = on.rows().staging_bytes;
    assert_eq!(
        on_staging + rows_slice::eviction_allowance(on.rows()),
        host_bytes(&mut on)
    );
    let borrowed_staging = borrowed.rows().staging_bytes;
    assert_eq!(
        borrowed_staging + rows_slice::eviction_allowance(borrowed.rows()),
        host_bytes(&mut borrowed)
    );
    let s1 = host_plan(&mut off);
    let s2 = host_plan(&mut on);
    let s3 = host_plan(&mut borrowed);
    // Both branches qualify the sliced cap's own oversized-file rule; the
    // whole-image pool is separate.
    assert_eq!("staging permits up to 1 MiB host RAM, shared by every save, one gathering at a time; one file over the sliced cap may go alone in its pool, and retained restore scratch is extra", s1);
    assert!(!s1.contains("eviction"));
    assert_eq!("staging permits up to 2 MiB host RAM, shared by every save, one gathering at a time (1 MiB sliced + 1 MiB eviction; one file over the sliced cap may go alone in its pool, and retained restore scratch is extra)", s2);
    assert_eq!("staging permits up to 2 MiB host RAM, shared by every save, one gathering at a time (1 MiB sliced + 1 MiB borrowed whole images; one file over the sliced cap may go alone in its pool, and retained restore scratch is extra)", s3);
    // A MiB ceiling rounds up: a one-byte permit is never named as zero.
    let mut tiny = Fixture::sized("slice-plan-tiny", Spill::Off, false, 1, 0).unwrap();
    assert_eq!("staging permits up to 1 MiB host RAM, shared by every save, one gathering at a time; one file over the sliced cap may go alone in its pool, and retained restore scratch is extra", host_plan(&mut tiny));
    // The sum saturates and the worst-case numbers still fit the plan buffer.
    let mut max = Fixture::sized("slice-plan-max", Spill::Finish, false, u64::MAX, 1100).unwrap();
    let s5 = host_plan(&mut max);
    assert_eq!(u64::MAX, host_bytes(&mut max));
    assert!(s5.contains("staging permits up to 17592186044416 MiB host RAM"));
    assert!(s5.contains("17592186044416 MiB eviction"));
    assert!(s5.len() < rows_slice::PLAN_LEN);
    off.close();
    on.close();
    borrowed.close();
    tiny.close();
    max.close();
}

/// Mirrors `rows_slice_test.zig:437`.
#[test]
fn rows_slice_a_worker_write_failure_brakes_even_when_the_entry_is_dropped_before_reap() {
    for drop in [false, true] {
        let mut x = Fixture::open("slice-io-abandon", Spill::Off, false, 1 << 20).unwrap();
        let hold = Hold::new(Mode::Full, false, true);
        ReviewDisk::use_(&mut x);
        x.rows_mut().file_io = hold.io();
        let tokens = fixture::prompt(216);
        keep_queued(&mut x, &tokens, 1000);
        assert!(x.store.rows_step(0));
        Hold::wait(&hold.entered).unwrap();
        assert!(x.rows().sliced.active.is_some());
        let job = x
            .rows()
            .sliced
            .active
            .as_ref()
            .unwrap()
            .job
            .as_ref()
            .unwrap()
            .clone();
        hold.release.store(true, Ordering::Release);
        wait_done(&job);
        if drop {
            x.store.remove(0);
            assert_eq!(1, x.rows().sliced.abandoned);
        }
        x.settle().unwrap();
        assert_eq!(
            "NoSpaceLeft",
            x.rows().failures.records[0].as_ref().unwrap().err
        );
        assert_eq!(0, x.rows().admission.reserved);
        assert_eq!(0, x.rows().worker.as_ref().unwrap().bytes());
        assert_eq!(0, x.rows().counts.written);
        assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
        assert_eq!(1, x.rows().admission.failures_count());
        assert_eq!(101, x.rows().admission.retry_at_value());
        x.close();
    }
}

/// Mirrors `rows_slice_test.zig:467`.
#[test]
fn rows_slice_a_write_failure_that_follows_a_cancel_still_brakes() {
    let mut x = Fixture::open("slice-fail-after-cancel", Spill::Off, false, 1 << 20).unwrap();
    let hold = Hold::new(Mode::Full, false, true);
    ReviewDisk::use_(&mut x);
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(221);
    keep_queued(&mut x, &tokens, 1000);
    assert!(x.store.rows_step(0));
    Hold::wait(&hold.entered).unwrap();
    x.store.remove(0); // cancels the gather while the append in progress cannot see the flag
    assert_eq!(1, x.rows().sliced.abandoned);
    hold.release.store(true, Ordering::Release); // the append in progress fails with NoSpaceLeft
    x.settle().unwrap();
    assert_eq!(
        "NoSpaceLeft",
        x.rows().failures.records[0].as_ref().unwrap().err
    );
    assert_eq!(1, x.rows().admission.failures_count());
    assert_eq!(101, x.rows().admission.retry_at_value());
    assert_eq!(0, x.rows().admission.reserved);
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    x.close();
}

/// Mirrors `rows_slice_test.zig:489`.
#[test]
fn rows_slice_genuine_final_rename_failure_spends_only_published_blocks() {
    let mut x = Fixture::open("slice-rename", Spill::Off, false, 1 << 20).unwrap();
    ReviewDisk::use_(&mut x);
    let tokens = fixture::prompt(218);
    keep_queued(&mut x, &tokens, 1000);
    assert!(x.store.rows_step(0));
    let job = x
        .rows()
        .sliced
        .active
        .as_ref()
        .unwrap()
        .job
        .as_ref()
        .unwrap()
        .clone();
    while x.rows().sliced.active.is_some() {
        assert!(x.store.rows_step(0));
    }
    wait_done(&job);
    assert_eq!(None, job.failure_name());
    let block_bytes: u64 = {
        let files = job.files.lock().unwrap_or_else(|e| e.into_inner());
        files[..files.len() - 1].iter().map(|f| f.bytes).sum()
    };
    assert!(block_bytes > 0);
    let name = job.name;
    // The port's job is an `Arc`; release this handle before settle so the
    // reaped job drops and aborts its unpublished state `.part`.
    drop(job);
    let hex = tensorfold_core::rows_chain::hex(&name);
    let stem = std::str::from_utf8(&hex).unwrap();
    let dest = tensorfold_core::rows_file::path(&x.rows().dir, stem, ".st", false);
    std::fs::create_dir(&dest).unwrap();
    x.settle().unwrap();
    assert_eq!(
        "RowsWrite",
        x.rows().failures.records[0].as_ref().unwrap().err
    );
    assert_eq!(0, x.rows().states.len());
    assert_eq!(block_bytes, x.rows().counts.written);
    assert_eq!(0, fixture::files(&x.rows().dir, ".blk"));
    assert_eq!(0, fixture::files(&x.rows().dir, ".part"));
    assert_eq!(0, x.rows().admission.reserved);
    assert_eq!(101, x.rows().admission.retry_at_value());
    x.close();
}

/// Mirrors `rows_slice_test.zig:517`.
#[test]
fn rows_slice_a_dependent_missing_block_leaves_the_earlier_write_brake_armed() {
    let mut x = Fixture::open("slice-missing", Spill::Off, false, 1 << 20).unwrap();
    let hold = Hold::new(Mode::FirstFails, false, true);
    ReviewDisk::use_(&mut x);
    x.rows_mut().file_io = hold.io();
    let tokens = fixture::prompt(219);
    keep_queued(&mut x, &tokens, 1000);
    assert!(x.store.rows_step(0));
    Hold::wait(&hold.entered).unwrap();
    while x.rows().sliced.active.is_some() {
        assert!(x.store.rows_step(0));
    }
    keep_queued(&mut x, &tokens, 900);
    assert!(x.store.rows_step(0));
    while x.rows().sliced.active.is_some() {
        assert!(x.store.rows_step(0));
    }
    assert_eq!(2, x.rows().worker.as_ref().unwrap().pending());
    hold.release.store(true, Ordering::Release);
    x.settle().unwrap();
    assert_eq!(
        "NoSpaceLeft",
        x.rows().failures.records[0].as_ref().unwrap().err
    );
    assert_eq!(
        "MissingBlock",
        x.rows().failures.records[1].as_ref().unwrap().err
    );
    assert_eq!(0, x.rows().admission.reserved);
    assert_eq!(0, x.rows().counts.written);
    assert_eq!(101, x.rows().admission.retry_at_value());
    x.close();
}

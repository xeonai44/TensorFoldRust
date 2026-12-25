//! The engine stages owned images and publishes completions; one I/O thread
//! writes and syncs their files.
//!
//! Port of `zig/src/core/rows_write.zig` (parts) — the failure records first;
//! the queue, sliced write and drain follow.

use tensorfold_core::rows_chain::Name;

/// One recent write failure's identity and outcome.
///
/// Upstream: `rows_write.zig:20  pub const Failure` (its `anyerror` is the
/// error's Display name here).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    pub id: u64,
    pub generation: u64,
    pub name: Name,
    pub at: u32,
    pub err: String,
}

/// Recent failures retain each job's identity and outcome, including failures
/// that follow an earlier failure.
///
/// Upstream: `rows_write.zig:23  pub const Failures`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failures {
    pub records: [Option<Failure>; RECORDS],
    pub count: u64,
}

/// One ring's slots.
///
/// Upstream: `rows_write.zig:24  records: [64]?Failure`.
pub const RECORDS: usize = 64;

impl Default for Failures {
    fn default() -> Failures {
        Failures {
            records: std::array::from_fn(|_| None),
            count: 0,
        }
    }
}

impl Failures {
    /// Notes `record`, overwriting the oldest past the ring's size.
    ///
    /// Upstream: `rows_write.zig:27  pub fn add`.
    pub fn add(&mut self, record: Failure) {
        self.records[(self.count % RECORDS as u64) as usize] = Some(record);
        self.count += 1;
    }
}


use crate::rows_store::Rows;
use tensorfold_core::rows_chain as chain_rows;

/// Invalidate old completions before an unlink or a change of model
/// generation.
///
/// Upstream: `rows_write.zig:169  pub fn fence`.
pub fn fence(r: &mut Rows) {
    crate::rows_slice::abandon(r, "Cancelled");
    if let Some(w) = &r.worker {
        w.fence();
    }
}

/// Whether a job under way names the block of stem `n` (collection keeps it
/// while its state is written).
///
/// Upstream: `rows_write.zig:140  pub fn wanted`.
pub fn wanted(r: &Rows, n: chain_rows::Stem) -> bool {
    if r.sync_writes {
        return r
            .job
            .as_ref()
            .is_some_and(|j| j.wants.iter().any(|w| chain_rows::stem(w.name) == n));
    }
    r.worker.as_ref().is_some_and(|w| w.wanted(n))
}

/// A direct info line that upstream guards with `builtin.is_test` (startup
/// plan, successful reads, verify results): quiet in lanes tests, logged in
/// release builds through the same seam as `note`.
pub(crate) fn info(args: std::fmt::Arguments<'_>) {
    if !cfg!(test) {
        note(args);
    }
}

/// A line on the engine's log; the lanes tests hear it through the core
/// sink (upstream `prompt_cache.zig`'s `note`).
pub(crate) fn note(args: std::fmt::Arguments<'_>) {
    #[cfg(test)]
    {
        tensorfold_core::prompt_cache_note::hear(args);
    }
    #[cfg(not(test))]
    {
        tensorfold_core::prompt_cache_note::note(args);
    }
}


use crate::prompt_cache::{Entry, Snapshots};
use crate::rows_io;
use crate::rows_slice;
use crate::rows_store::{self, Error};
use crate::rows_write_sync as sync;
use crate::rows_write_sync::Job;
use tensorfold_core::rows_chain as chain;
use tensorfold_core::rows_file::{Kind, Trailer};
use tensorfold_core::rows_image;

/// Queue a newly kept entry; transient families stage only admitted keeps.
///
/// Upstream: `rows_write.zig:40  pub fn queued`.
pub fn queued<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &mut [Entry],
    index: usize,
    starts: &[u32],
) -> crate::rows_write_sync::Queue {
    queued_gen(r, family, entries, index, starts, 0)
}

/// Carry the notice along an exact image prefix before keeping its
/// extension can evict it. Upstream: `rows_write.zig:34  pub fn imageNoted`.
pub fn image_noted<F: Snapshots>(
    s: &crate::prompt_cache::Store<F>,
    tokens: &[u32],
    images: &[crate::stream::Image<'_>],
    frame: u32,
) -> bool {
    s.entries.iter().any(|e| {
        e.image_noted
            && tokens.starts_with(&e.tokens)
            && crate::cache_images::matches(e, images, frame)
    })
}

/// Queue a newly kept entry under request generation `request_gen`.
///
/// Upstream: `rows_write.zig:45  pub fn queuedGen` (the entry is the entry
/// slice's `index`, because its `image_noted` flag is part of the store's
/// entry value).
pub fn queued_gen<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &mut [Entry],
    index: usize,
    starts: &[u32],
    request_gen: u64,
) -> crate::rows_write_sync::Queue {
    if r.stopped {
        return crate::rows_write_sync::Queue::Held;
    }
    {
        let e = &entries[index];
        if e.image_frame != 0
            || !e.images.is_empty()
            || !crate::cache_images::disk_safe(&e.tokens)
        {
            if !e.image_noted {
                let at = e.at;
                entries[index].image_noted = true;
                note(format_args!(
                    "imprint: {at} tokens kept RAM-only (ImageConversation); image states are not written to disk"
                ));
            }
            return crate::rows_write_sync::Queue::Refused;
        }
    }
    let out = {
        let all: &[Entry] = entries;
        sync::queued_gen(r, all, &all[index], starts, request_gen)
    };
    if out == crate::rows_write_sync::Queue::Held {
        return out;
    }
    let transient = family
        .rows_image()
        .is_some_and(|h| h.transient(&entries[index].saved));
    if transient {
        let all: &[Entry] = entries;
        preserve(r, family, all, &all[index], true);
    }
    out
}

/// Eviction removes a queued save and abandons an active sliced gather; a
/// waited save counts as skipped.
///
/// Upstream: `rows_write.zig:57  pub fn dropped`.
pub fn dropped(r: &mut Rows, e: &Entry) {
    let named = r
        .sliced
        .waiting_name
        .as_ref()
        .is_some_and(|wn| wn.entry == e.id);
    rows_slice::on_entry_dropped(r, e.id);
    if r.waiting == Some(e.id) {
        r.waiting = None;
    }
    if let Some(q) = r.queue.iter().find(|q| q.entry == e.id) {
        if q.waited && !r.stopped {
            r.next_job = r.next_job.wrapping_add(1);
            let why = if named { "AlreadyWriting" } else { "StagingFull" };
            let name = chain::state(r.keying, &e.tokens, &e.decode_spans, &q.starts, e.at);
            skip(r, name, e.at, why);
        }
    }
    sync::dropped(r, e);
}

/// Whether any writing waits.
///
/// Upstream: `rows_write.zig:72  pub fn pending`.
pub fn pending(r: &Rows) -> bool {
    if r.sync_writes {
        return sync::pending(r);
    }
    r.sliced.active.is_some()
        || r.worker.as_ref().is_some_and(|w| w.pending() > 0)
        || (!r.stopped
            && (r.spill != rows_store::Spill::Evicted || r.flush_clock.is_some())
            && !r.queue.is_empty())
}

/// Whether a write step can make progress now.
///
/// Upstream: `rows_write.zig:77  pub fn ready`.
pub fn ready(r: &Rows) -> bool {
    if r.sync_writes {
        return sync::pending(r);
    }
    if r.worker.as_ref().is_some_and(|w| w.ready()) {
        return true;
    }
    if r.stopped {
        return false;
    }
    if r.sliced.active.is_some() {
        return rows_slice::can_step(r);
    }
    r.spill != rows_store::Spill::Evicted && !r.queue.is_empty() && !blocked(r)
}

/// Whether the newest queued save waits on jobs in flight for room, a slot or
/// a same-name write.
fn blocked(r: &Rows) -> bool {
    let Some(e) = r.waiting else {
        return false;
    };
    if r.queue.last().is_none_or(|q| q.entry != e) {
        return false;
    }
    let Some(w) = &r.worker else {
        return false;
    };
    if let Some(wn) = &r.sliced.waiting_name {
        return w.names(wn.name);
    }
    if r.sliced.waiting_slot {
        return !w.has_slot();
    }
    w.sliced_used() >= r.sliced.waiting_used
}

/// A spill copies a queued entry before RAM releases it; an entry already
/// mid-gather abandons.
///
/// Upstream: `rows_write.zig:98  pub fn evicted`.
pub fn evicted<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
    e: &Entry,
) {
    if let Some(act) = &r.sliced.active
        && act.entry == e.id
    {
        rows_slice::abandon(r, "EntryDropped");
        return;
    }
    if r.spill == rows_store::Spill::Off {
        return;
    }
    if r.cadence.policy.enabled() {
        let mut cadence = std::mem::take(&mut r.cadence);
        cadence.promote_for_spill(r, e);
        r.cadence = cadence;
    }
    preserve(r, family, entries, e, false);
}

/// Borrowed rows stay live while a keep waits; an eviction still cannot wait
/// for a permit.
///
/// Upstream: `rows_write.zig:109  fn preserve`.
fn preserve<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
    e: &Entry,
    borrowed: bool,
) {
    if r.stopped {
        return;
    }
    if r.sync_writes {
        sync::preserve(r, family, entries, e);
        return;
    }
    reap(r, family, entries);
    loop {
        let Some(i) = r.queue.iter().position(|q| q.entry == e.id) else {
            return;
        };
        let q = r.queue.remove(i);
        match stage(r, family, entries, q, borrowed, borrowed) {
            Stage::Done => return,
            Stage::Waiting => {
                loop {
                    let done = match r.worker.as_ref() {
                        Some(w) => w.ready() || w.pending() == 0,
                        None => true,
                    };
                    if done {
                        break;
                    }
                    if !rows_slice::gather_slice(r, family, entries, rows_slice::IDLE_SLICE_NS) {
                        rows_io::nap();
                    }
                }
                reap(r, family, entries);
            }
            Stage::Oversized => {
                loop {
                    reap(r, family, entries);
                    let Some(w) = r.worker.as_ref() else { break };
                    if w.pending() == 0 {
                        break;
                    }
                    if !rows_slice::gather_slice(r, family, entries, rows_slice::IDLE_SLICE_NS) {
                        rows_io::nap();
                    }
                }
                sync::preserve(r, family, entries, e);
                return;
            }
        }
    }
}

/// Upstream: `rows_write.zig:146  pub fn step`.
pub fn step<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
) -> bool {
    step_budget(r, family, entries, rows_slice::IDLE_SLICE_NS)
}

/// Reconcile finished jobs and advance sliced gather for at least one file and
/// at most `budget_ns`.
///
/// Upstream: `rows_write.zig:151  pub fn stepBudget`.
pub fn step_budget<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
    budget_ns: i128,
) -> bool {
    crate::rows_expiry::expire(r, family, false);
    if r.sync_writes {
        return sync::step(r, family, entries);
    }
    reap(r, family, entries);
    if r.stopped {
        return false;
    }
    if r.sliced.active.is_some() {
        return rows_slice::gather_slice(r, family, entries, budget_ns);
    }
    if blocked(r)
        || (r.spill == rows_store::Spill::Evicted && r.flush_clock.is_none())
    {
        return false;
    }
    let Some(q) = r.queue.pop() else {
        return false;
    };
    if stage_sliced(r, family, entries, q) == Stage::Waiting {
        return false;
    }
    let _ = rows_slice::gather_slice(r, family, entries, budget_ns);
    true
}

/// Upstream: `rows_write.zig:164  pub fn abort`.
pub fn abort(r: &mut Rows, j: &mut Job) {
    sync::abort(r, j);
}

/// Stop admits no further jobs; an I/O syscall cannot extend the owner's
/// shutdown deadline.
///
/// Upstream: `rows_write.zig:175  pub fn stop`.
pub fn stop(r: &mut Rows, deadline: i128) {
    if let Some(f) = &r.fetch {
        f.stop_at(deadline);
    }
    if r.stopped {
        return;
    }
    r.stopped = true;
    r.cadence.clear_deferred();
    fence(r);
    if let Some(w) = r.worker.take() {
        let jobs = w.cancellations();
        for j in jobs.into_iter().flatten() {
            // One completion snapshot: only a job the worker reported done may
            // expose its outcome flags.
            let finished = j.is_done();
            let err = if finished {
                j.failure_name().unwrap_or_else(|| "Cancelled".to_string())
            } else {
                "Cancelled".to_string()
            };
            if err == "Cancelled" {
                r.failures.add(Failure {
                    id: j.id,
                    generation: j.generation,
                    name: j.name,
                    at: j.at,
                    err,
                });
            } else {
                failed(r, &j, &err);
            }
            if finished && j.io_failed() {
                r.admission.finish(&r.dir, j.bytes, false);
            } else {
                r.admission.release(j.bytes);
            }
        }
        w.close(deadline);
    }
}

/// A spill-enabled close also drains RAM, newest first.
///
/// Upstream: `rows_write.zig:197  pub fn drain`.
pub fn drain<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
    deadline: i128,
) -> usize {
    let previous = r.flush_clock;
    let out = drain_inner(r, family, entries, deadline);
    r.flush_clock = previous;
    out
}

fn drain_inner<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
    deadline: i128,
) -> usize {
    if r.spill != rows_store::Spill::Off {
        if r.sync_writes {
            while r.job.is_some() && rows_io::now_ns() < deadline {
                let _ = sync::step(r, family, entries);
            }
        }
        while let Some(w) = r.worker.clone() {
            reap(r, family, entries);
            if w.pending() == 0 || rows_io::now_ns() >= deadline {
                break;
            }
            let budget =
                (deadline - rows_io::now_ns()).clamp(0, rows_slice::IDLE_SLICE_NS);
            if !rows_slice::gather_slice(r, family, entries, budget) {
                rows_io::nap();
            }
        }
        r.flush_clock = Some(r.clock);
    }
    if r.sync_writes {
        let mut left: usize = 0;
        for _ in 0..2 {
            if r.cadence.policy.enabled() && !r.stopped {
                let mut cadence = std::mem::take(&mut r.cadence);
                cadence.flush_tips(r, family, entries);
                r.cadence = cadence;
            }
            left = sync::drain(r, family, entries, deadline);
            if left > 0
                || !r.cadence.policy.enabled()
                || r.stopped
                || r.cadence.deferred.is_empty()
                || rows_io::now_ns() >= deadline
            {
                break;
            }
        }
        return left;
    }
    for _ in 0..2 {
        if r.cadence.policy.enabled() && !r.stopped {
            reap(r, family, entries);
            let mut cadence = std::mem::take(&mut r.cadence);
            cadence.flush_tips(r, family, entries);
            r.cadence = cadence;
        }
        while pending(r) && rows_io::now_ns() < deadline {
            if r.sliced.active.is_some() {
                let budget =
                    (deadline - rows_io::now_ns()).clamp(0, rows_slice::IDLE_SLICE_NS);
                if !step_budget(r, family, entries, budget) {
                    rows_io::nap();
                }
                continue;
            }
            if r.flush_clock.is_some() {
                reap(r, family, entries);
                if rows_io::now_ns() >= deadline {
                    break;
                }
                if r.worker.as_ref().is_some_and(|w| w.pending() > 0) {
                    rows_io::nap();
                    continue;
                }
            }
            let budget =
                (deadline - rows_io::now_ns()).clamp(0, rows_slice::IDLE_SLICE_NS);
            if !step_budget(r, family, entries, budget) {
                rows_io::nap();
            }
        }
        reap(r, family, entries);
        if pending(r)
            || !r.cadence.policy.enabled()
            || r.stopped
            || r.cadence.deferred.is_empty()
            || rows_io::now_ns() >= deadline
        {
            break;
        }
    }
    let left = r.queue.len()
        + r.worker.as_ref().map_or(0, |w| w.pending());
    stop(r, deadline);
    if left > 0 {
        note(format_args!(
            "imprint: the stop's deadline passed with {left} kept states unwritten"
        ));
    }
    left
}

fn failed(r: &mut Rows, j: &rows_io::Job, err: &str) {
    r.counts.failed += 1;
    if err == "VerifyFailed" {
        r.counts.differed += 1;
    }
    r.failures.add(Failure {
        id: j.id,
        generation: j.generation,
        name: j.name,
        at: j.at,
        err: err.to_string(),
    });
    note(format_args!(
        "imprint: writing {} tokens failed ({err}); the save is skipped",
        j.at
    ));
}

/// Only this engine-thread function changes indexes or exposes completed
/// files, after all writes and syncs succeeded.
///
/// Upstream: `rows_write.zig:258  pub fn reap`.
pub fn reap<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
) {
    let Some(w) = r.worker.clone() else {
        return;
    };
    let _ = entries;
    while let Some(j) = w.take() {
        rows_slice::on_reaped(r, &j);
        r.waiting = None;
        let err: Option<String> = if let Some(f) = j.failure_name() {
            Some(f)
        } else if j.is_abandoned() {
            Some(j.abandon_error().unwrap_or_else(|| "Cancelled".to_string()))
        } else if j.generation != w.generation() {
            Some("Cancelled".to_string())
        } else {
            None
        };
        if let Some(e) = err {
            failed(r, &j, &e);
            if j.io_failed() {
                // A real write, seal or verify failure arms the free-disk
                // brake even if a drop or fence followed it.
                r.admission.finish(&r.dir, j.bytes, false);
            } else {
                // A cancel, abandon or fence published nothing: release
                // without arming or clearing the brake.
                r.admission.release(j.bytes);
            }
            r.collect();
            continue;
        }
        match publish(r, family, &j) {
            Ok(_) => {
                r.admission.finish(&r.dir, j.bytes, true);
                if j.verify {
                    r.counts.verified += 1;
                }
            }
            Err(e) => {
                failed(r, &j, e.name());
                if e == Error::MissingBlock {
                    r.admission.release(j.bytes);
                } else {
                    r.admission.finish(&r.dir, j.bytes, false);
                }
                r.collect();
                continue;
            }
        }
    }
}

fn publish<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    j: &rows_io::Job,
) -> Result<bool, Error> {
    let _ = family;
    if r.find(j.name).is_some() {
        return Ok(false);
    }
    if !complete(r, j) {
        return Err(Error::MissingBlock);
    }
    let mut files = j.files.lock().unwrap_or_else(|e| e.into_inner());
    let last = files.len() - 1;
    let own = files[last].bytes;
    let mut s = rows_store::State {
        name: j.name,
        at: j.at,
        tokens: j.tokens.clone(),
        spans: j.spans.clone(),
        starts: j.starts.clone(),
        own,
        rows: 0,
        used: 0,
        shared: j.shared,
        written_s: rows_store::wall_seconds(),
    };
    for f in &mut files[..last] {
        let n = chain::stem(f.trailer.name);
        // An eviction stages the blocks it could not trust a sliced gather
        // for; the first publication wins.
        if r.blocks.contains_key(&n) {
            if let Some(w) = f.writer.as_mut() {
                w.abort();
            }
            f.writer = None;
            continue;
        }
        f.writer
            .as_mut()
            .ok_or(Error::RowsWrite)?
            .publish()
            .map_err(|e| Error::from_io(&e))?;
        let bytes = f.bytes;
        r.blocks.insert(n, rows_store::Block { bytes, refs: 0 });
        r.spent(bytes);
    }
    files[last]
        .writer
        .as_mut()
        .ok_or(Error::RowsWrite)?
        .publish()
        .map_err(|e| Error::from_io(&e))?;
    r.spent(s.own);
    for want in &j.wants {
        s.rows += want.bytes;
    }
    r.states.push(s);
    let idx = r.states.len() - 1;
    r.refs(&j.wants, 1);
    r.touch(idx);
    note_write_latency(r, rows_io::now_ns() - j.began);
    r.counts.writes += 1;
    Ok(true)
}

fn complete(r: &Rows, j: &rows_io::Job) -> bool {
    let files = j.files.lock().unwrap_or_else(|e| e.into_inner());
    let blocks = files.len().saturating_sub(1);
    'wants: for want in &j.wants {
        let n = chain::stem(want.name);
        if r.blocks.contains_key(&n) {
            continue;
        }
        for f in &files[..blocks] {
            if chain::stem(f.trailer.name) == n {
                continue 'wants;
            }
        }
        return false;
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Done,
    Waiting,
    Oversized,
}

fn stage_sliced<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
    q: crate::rows_write_sync::Queued,
) -> Stage {
    let Some(e) = entries.iter().find(|e| e.id == q.entry) else {
        return Stage::Done;
    };
    let at = e.at;
    let waited = q.waited;
    r.next_job = r.next_job.wrapping_add(1);
    let name = chain::state(r.keying, &e.tokens, &e.decode_spans, &q.starts, at);
    let j = match sync::prepare(r, family, e, q) {
        Ok(Some(j)) => j,
        Ok(None) => return Stage::Done,
        Err(err) => {
            skip(r, name, at, err.name());
            return Stage::Done;
        }
    };
    match rows_slice::start(r, family, e, &j) {
        Ok(()) => {
            if let Some(act) = &mut r.sliced.active {
                act.waited = waited;
            }
            Stage::Done
        }
        Err(err) => {
            if err == Error::StagingBusy || err == Error::AlreadyWriting {
                r.waiting = Some(e.id);
                if err == Error::AlreadyWriting {
                    r.sliced.waiting_name = Some(rows_slice::NameWait {
                        entry: e.id,
                        name: j.name,
                    });
                    r.sliced.waiting_slot = false;
                    r.sliced.waiting_used = 0;
                }
                if !waited {
                    r.counts.waited += 1;
                }
                let starts = j.starts.clone();
                r.queue.push(crate::rows_write_sync::Queued {
                    entry: e.id,
                    starts,
                    waited: true,
                });
                return Stage::Waiting;
            }
            skip(r, j.name, at, err.name());
            Stage::Done
        }
    }
}

fn stage<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
    q: crate::rows_write_sync::Queued,
    may_wait: bool,
    borrowed: bool,
) -> Stage {
    let Some(e) = entries.iter().find(|e| e.id == q.entry) else {
        return Stage::Done;
    };
    let at = e.at;
    let waited = q.waited;
    r.next_job = r.next_job.wrapping_add(1);
    let name = chain::state(r.keying, &e.tokens, &e.decode_spans, &q.starts, at);
    let j = match sync::prepare(r, family, e, q) {
        Ok(Some(j)) => j,
        Ok(None) => return Stage::Done,
        Err(err) => {
            skip(r, name, at, err.name());
            return Stage::Done;
        }
    };
    match stage_job(r, family, e, &j, may_wait) {
        Ok(()) => Stage::Done,
        Err(err) => {
            if err == Error::AlreadyWriting && may_wait {
                r.waiting = Some(e.id);
                r.sliced.waiting_name = Some(rows_slice::NameWait {
                    entry: e.id,
                    name: j.name,
                });
                r.sliced.waiting_slot = false;
                r.sliced.waiting_used = 0;
                if !waited {
                    r.counts.waited += 1;
                }
                let starts = j.starts.clone();
                r.queue.push(crate::rows_write_sync::Queued {
                    entry: e.id,
                    starts,
                    waited: true,
                });
                note(format_args!(
                    "imprint: {at} borrowed tokens: AlreadyWriting; waiting for the earlier write"
                ));
                return Stage::Waiting;
            }
            if err == Error::StagingBusy
                || (borrowed && err == Error::StagingFull)
            {
                r.sliced.waiting_name = None;
                if borrowed && (!waited || err == Error::StagingFull) {
                    note(format_args!(
                        "imprint: {at} borrowed tokens: {}; {}",
                        err.name(),
                        if err == Error::StagingBusy {
                            "waiting for staging permit"
                        } else {
                            "streaming bounded pieces"
                        }
                    ));
                }
                if err == Error::StagingBusy {
                    r.waiting = Some(e.id);
                }
                if err == Error::StagingBusy && !waited {
                    r.counts.waited += 1;
                }
                let starts = j.starts.clone();
                r.queue.push(crate::rows_write_sync::Queued {
                    entry: e.id,
                    starts,
                    waited: err == Error::StagingBusy,
                });
                return if err == Error::StagingBusy {
                    Stage::Waiting
                } else {
                    Stage::Oversized
                };
            }
            // An eviction cannot wait: a same-name write already in flight is
            // an explicit refusal, nothing charged.
            skip(r, j.name, at, err.name());
            Stage::Done
        }
    }
}

/// A save given up: counted, recorded under the job id it would have had, and
/// noted.
fn skip(r: &mut Rows, name: chain::Name, at: u32, err: &str) {
    r.counts.skipped += 1;
    r.failures.add(Failure {
        id: r.next_job,
        generation: r.worker.as_ref().map_or(0, |w| w.generation()),
        name,
        at,
        err: err.to_string(),
    });
    note(format_args!(
        "imprint: saving {at} tokens skipped ({})",
        r.over.why(err).format()
    ));
}

fn stage_job<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    e: &Entry,
    prepared: &Job,
    may_wait: bool,
) -> Result<(), Error> {
    let w = rows_slice::ensure_worker(r)?;
    if w.names(prepared.name) {
        return Err(Error::AlreadyWriting);
    }
    let metadata = 4
        * (3
            + e.tokens.len()
            + 2 * e.decode_spans.len()
            + prepared.starts.len()) as u64;
    let mut promised = rows_io::Promised::default();
    rows_slice::promised_for_eviction(r, &w, &mut promised);
    let mut count: usize = 0;
    let mut bytes = rows_slice::new_bytes(r, &promised, prepared, metadata, &mut count);
    let mut charge: u64;
    loop {
        charge = charged(bytes, count, prepared.wants.len());
        if !w.fits_eviction(charge) {
            return if may_wait && w.busy_eviction(charge) {
                Err(Error::StagingBusy)
            } else {
                Err(Error::StagingFull)
            };
        }
        let reserved = w.reserved();
        if !r.budget(bytes + reserved) {
            return Err(Error::DailyBudgetSpent);
        }
        if r.admission.waiting(&r.dir) {
            return Err(Error::UnderFreeDiskFloor);
        }
        if let Some(short) = r.admission.shortfall(&r.dir, bytes)
            && short > crate::rows_expiry::over_cap(r, bytes + reserved)
        {
            return Err(Error::UnderFreeDiskFloor);
        }
        if !r.room(family, bytes + reserved) {
            return Err(Error::OverCap);
        }
        // a fence inside room frees the blocks cancelled jobs promised
        rows_slice::promised_for_eviction(r, &w, &mut promised);
        let mut again_count: usize = 0;
        let again = rows_slice::new_bytes(r, &promised, prepared, metadata, &mut again_count);
        if again == bytes {
            break;
        }
        bytes = again;
        count = again_count;
    }
    if r.admission.reserve(&r.dir, bytes) != crate::learned_disk::Result_::Ready {
        return Err(Error::UnderFreeDiskFloor);
    }
    match build_eviction_job(r, family, e, prepared, &promised, count, bytes, charge, &w) {
        Ok(j) => {
            w.submit_eviction(j);
            Ok(())
        }
        Err(err) => {
            r.admission.release(bytes);
            Err(err)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_eviction_job<F: Snapshots>(
    r: &Rows,
    family: &mut F,
    e: &Entry,
    prepared: &Job,
    promised: &rows_io::Promised,
    count: usize,
    bytes: u64,
    charge: u64,
    w: &rows_io::Worker,
) -> Result<std::sync::Arc<rows_io::Job>, Error> {
    let mut files: Vec<rows_io::File> = Vec::with_capacity(count);
    for want in &prepared.wants {
        if rows_slice::lacks(r, promised, *want) {
            let mut ranges = Vec::new();
            rows_image::block_ranges(
                &prepared.parts,
                r.keying.block,
                want.window,
                want.k,
                &mut ranges,
            );
            let n = rows_image::total(&ranges) as usize;
            let mut payload = vec![0u8; n];
            if n > 0 {
                let Some(h) = family.rows_image() else {
                    return Err(Error::RowsUnsupported);
                };
                h.gather(&e.saved, &ranges, &mut payload)?;
            }
            let mut f = rows_io::File::new(Trailer {
                kind: Kind::Block.code(),
                name: want.name,
                block: r.keying.block,
                ..Trailer::default()
            });
            f.payload = payload;
            files.push(f);
        }
    }
    let own_ranges = prepared.own.clone();
    let n = rows_image::total(&own_ranges) as usize;
    let mut own_payload = vec![0u8; n];
    if n > 0 {
        let Some(h) = family.rows_image() else {
            return Err(Error::RowsUnsupported);
        };
        h.gather(&e.saved, &own_ranges, &mut own_payload)?;
    }
    let mut own = rows_io::File::new(Trailer {
        kind: Kind::State.code(),
        name: prepared.name,
        at: e.at,
        block: r.keying.block,
        flags: u32::from(e.shared),
        ..Trailer::default()
    });
    own.payload = own_payload;
    let counts = [
        e.tokens.len() as u32,
        e.decode_spans.len() as u32,
        prepared.starts.len() as u32,
    ];
    let mut meta_counts = Vec::new();
    for c in counts {
        meta_counts.extend_from_slice(&c.to_ne_bytes());
    }
    let mut meta_tokens = Vec::new();
    for t in &e.tokens {
        meta_tokens.extend_from_slice(&t.to_ne_bytes());
    }
    let mut meta_spans = Vec::new();
    for s in &e.decode_spans {
        for x in s {
            meta_spans.extend_from_slice(&x.to_ne_bytes());
        }
    }
    let mut meta_starts = Vec::new();
    for x in &prepared.starts {
        meta_starts.extend_from_slice(&x.to_ne_bytes());
    }
    own.meta = vec![meta_counts, meta_tokens, meta_spans, meta_starts];
    files.push(own);
    let mut job = rows_io::Job::new(
        r.next_job,
        w.generation(),
        prepared.name,
        e.at,
        e.shared,
        e.tokens.clone(),
        e.decode_spans.clone(),
        prepared.starts.clone(),
        prepared.wants.clone(),
        files,
        bytes,
        charge,
    );
    job.eviction = true;
    job.verify = r.verify;
    job.began = prepared.began;
    Ok(std::sync::Arc::new(job))
}

fn charged(bytes: u64, files: usize, wants: usize) -> u64 {
    bytes
        + std::mem::size_of::<rows_io::Job>() as u64
        + files as u64 * std::mem::size_of::<rows_io::File>() as u64
        + wants as u64 * std::mem::size_of::<crate::rows_write_sync::Want>() as u64
        + 4 * std::mem::size_of::<&[u8]>() as u64
}

/// The most staging a state of `at` tokens charges.
///
/// Upstream: `rows_write.zig:498  pub fn coldCharge`.
pub fn cold_charge<F: Snapshots>(
    r: &Rows,
    family: &mut F,
    at: u32,
) -> Result<u64, Error> {
    sync::cold_charge(r, family, at)
}

fn note_write_latency(r: &mut Rows, ns: i128) {
    if ns <= 0 {
        return;
    }
    let ms = ns as f64 / 1e6;
    r.file_io.write_ms_last = ms;
    r.file_io.write_ms_ema = if r.file_io.write_ms_ema == 0.0 {
        ms
    } else {
        0.8 * r.file_io.write_ms_ema + 0.2 * ms
    };
    r.file_io.write_lat.observe(ms);
    r.file_io.last_write_ms = rows_io::wall_ms();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port-added walk pins the ring's order and wrap (upstream carries no
    /// test in the file).
    #[test]
    fn the_failure_ring_wraps_and_keeps_the_newest() {
        let mut f = Failures::default();
        for i in 0..70u64 {
            f.add(Failure {
                id: i,
                generation: 1,
                name: [i as u8; 32],
                at: i as u32,
                err: "StagingFull".into(),
            });
        }
        assert_eq!(f.count, 70);
        assert_eq!(f.records.len(), 64);
        // the newest (id 69) sits at 69 % 64 = 5; the oldest kept is id 6
        assert_eq!(f.records[5].as_ref().unwrap().id, 69);
        assert_eq!(f.records[6].as_ref().unwrap().id, 6);
        assert_eq!(f.records[4].as_ref().unwrap().id, 68);
        assert_eq!(f.records[7].as_ref().unwrap().id, 7);
    }
}

#[cfg(test)]
mod async_tests {
    use super::*;
    use crate::prompt_cache::{Saved, Seen, StoreError};
    use crate::prompt_cache_miss::Reason;
    use crate::rows_store::{Options, RowsImage};
    use std::ffi::c_void;

    struct FakeImage {
        parts: Vec<rows_image::Part>,
    }

    impl Snapshots for FakeImage {
        fn bytes(&self, _at: u32) -> u64 {
            0
        }
        fn save(
            &mut self,
            _owner: *mut c_void,
            _at: u32,
        ) -> Result<Saved, StoreError> {
            Ok(Box::new(()))
        }
        fn restore(
            &mut self,
            _owner: *mut c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Ok(())
        }
        fn drop_saved(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut c_void {
            std::ptr::null_mut()
        }
        fn rows_image(&mut self) -> Option<&mut dyn RowsImage> {
            Some(self)
        }
    }

    impl RowsImage for FakeImage {
        fn parts(&mut self, _at: u32) -> Result<Vec<rows_image::Part>, Error> {
            Ok(self.parts.clone())
        }
        fn gather(
            &mut self,
            _saved: &Saved,
            ranges: &[rows_image::Range],
            out: &mut [u8],
        ) -> Result<(), Error> {
            let mut off = 0usize;
            for r in ranges {
                let len = r.len as usize;
                out[off..off + len].fill(0x5a);
                off += len;
            }
            Ok(())
        }
        fn blank(&mut self, _at: u32) -> Result<Saved, Error> {
            Err(Error::RowsWrite)
        }
        fn scatter(
            &mut self,
            _saved: &Saved,
            _ranges: &[rows_image::Range],
            _input: &[u8],
        ) -> Result<(), Error> {
            Ok(())
        }
    }

    fn entry(id: u64, tokens: Vec<u32>, at: u32) -> Entry {
        Entry {
            id,
            serial: 0,
            tokens,
            salt: None,
            decode_spans: Vec::new(),
            at,
            saved: Box::new(()),
            bytes: 0,
            born: at,
            used: 0,
            resume_credit: 0,
            last: Vec::new(),
            shared: false,
            seen: Seen::default(),
            branched: false,
            rewind: false,
            intermediate: false,
            ext: Vec::new(),
            borrowers: 0,
            images: Vec::new(),
            image_frame: 0,
            expired: false,
            removed_as: Reason::default(),
            gone: crate::why::Reason::Evicted,
            image_noted: false,
        }
    }

    /// The port-added walk drives the asynchronous path end to end: queue,
    /// stage, gather each file's payload on the engine thread, let the worker
    /// write and seal, reap and publish, then scan the files back.
    #[test]
    fn a_queued_state_gathers_through_the_worker_and_publishes() {
        let root = std::env::temp_dir().join(format!("tf-rows-async-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let at = 512u32;
        let mut fake = FakeImage {
            parts: vec![rows_image::Part {
                bytes: at as u64 * 8,
                row: 8,
                per: 1,
                window: 0,
            }],
        };
        let opts = Options {
            root: root.to_str().unwrap().to_string(),
            identity: 7,
            cap: 1 << 30,
            floor: 0,
            daily: 1 << 40,
            sync_writes: false,
            staging_bytes: 2 << 20,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        };
        let tokens: Vec<u32> = (0..at).collect();
        let mut entries = vec![entry(1, tokens.clone(), at)];
        let mut r = Rows::open(&mut fake, opts.clone()).unwrap();
        let out = queued_gen(&mut r, &mut fake, &mut entries, 0, &[], 0);
        assert_eq!(out, crate::rows_write_sync::Queue::Queued);
        assert_eq!(r.queue.len(), 1);
        let deadline = rows_io::now_ns() + 5_000_000_000;
        while pending(&r) && rows_io::now_ns() < deadline {
            if !step_budget(&mut r, &mut fake, &entries, 40_000_000) {
                rows_io::nap();
            }
        }
        assert!(!pending(&r), "the async writer did not drain");
        assert_eq!(r.counts.writes, 1);
        assert_eq!(r.states.len(), 1);
        assert_eq!(r.states[0].tokens, tokens);
        assert_eq!(r.blocks.len(), 2);
        for b in r.blocks.values() {
            assert_eq!(b.refs, 1);
        }
        let state_name = r.states[0].name;
        drop(r);
        let r2 = Rows::open(&mut fake, opts).unwrap();
        assert_eq!(r2.states.len(), 1);
        assert_eq!(r2.states[0].name, state_name);
        assert_eq!(r2.states[0].tokens, tokens);
        assert_eq!(r2.blocks.len(), 2);
        drop(r2);
        let _ = std::fs::remove_dir_all(&root);
    }
}


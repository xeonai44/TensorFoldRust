//! Sliced write-behind gather: files charge the permit one by one and
//! mid-job cases abandon cleanly.
//!
//! Port of `zig/src/core/rows_slice.zig` (parts): the **`Active`** job, the
//! same-name **`NameWait`** and the **`State`** record kept on `Rows` first;
//! the gather, stage and abandon paths follow with the write queue.

use std::sync::Arc;

use tensorfold_core::rows_chain;
use tensorfold_core::rows_image::{Part, Range};
use tensorfold_core::rows_write_sync::Want;

use crate::rows_io;
use crate::rows_store::{Error, Rows};

/// Slice budget between decode rounds (`rows_host.answer`).
///
/// Upstream: `rows_slice.zig:14  pub const round_slice_ns`.
pub const ROUND_SLICE_NS: i128 = 10 * 1_000_000;

/// Slice budget while idle or draining (`rows_host.step` and `rows_write.drain`).
///
/// Upstream: `rows_slice.zig:17  pub const idle_slice_ns`.
pub const IDLE_SLICE_NS: i128 = 40 * 1_000_000;

/// One memory slice's reference to its staged worker job.
///
/// Upstream: `rows_slice.zig:20  pub const Active` (its `*io.Job` and
/// `*pc.Entry` are the shared job and the entry's id here).
#[derive(Default)]
pub struct Active {
    pub job: Option<Arc<rows_io::Job>>,
    pub entry: u64,
    pub parts: Vec<Part>,
    pub wants: Vec<Want>,
    pub own: Vec<Range>,
    pub next: usize,
    /// Counted once in `counts.waited`, queued or mid-gather.
    pub waited: bool,
}

/// A queued save held back by a live same-name write, retried once that job
/// resolves.
///
/// Upstream: `rows_slice.zig:31  pub const NameWait`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NameWait {
    pub entry: u64,
    pub name: rows_chain::Name,
}

/// Sliced-gather and eviction-allowance state kept on `Rows`.
///
/// Upstream: `rows_slice.zig:34  pub const State`.
#[derive(Default)]
pub struct State {
    pub active: Option<Active>,
    pub eviction_bytes: u64,
    pub waiting_used: u64,
    pub waiting_slot: bool,
    pub waiting_name: Option<NameWait>,
    pub abandoned: u64,
}

impl std::fmt::Debug for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("State")
            .field("active", &self.active.is_some())
            .field("eviction_bytes", &self.eviction_bytes)
            .field("waiting_used", &self.waiting_used)
            .field("waiting_slot", &self.waiting_slot)
            .field("waiting_name", &self.waiting_name)
            .field("abandoned", &self.abandoned)
            .finish()
    }
}

/// Eviction whole-image staging ceiling.
///
/// Upstream: `rows_slice.zig:45  pub fn evictionAllowance`.
pub fn eviction_allowance(r: &Rows) -> u64 {
    std::cmp::max(r.staging_bytes, r.sliced.eviction_bytes)
}

/// Starts the worker on first use and returns it.
///
/// Upstream: `rows_slice.zig:87  pub fn ensureWorker`.
pub fn ensure_worker(r: &mut Rows) -> Result<Arc<rows_io::Worker>, Error> {
    if r.worker.is_none() {
        let w = rows_io::Worker::open(
            &r.dir,
            r.staging_bytes,
            r.sliced.eviction_bytes,
            r.file_io.clone(),
        )
        .map_err(|_| Error::RowsWrite)?;
        r.worker = Some(w);
    }
    Ok(r.worker.as_ref().expect("the worker was just made").clone())
}

/// Bytes `room(bytes)` would remove to stay under the cap.
///
/// Upstream: `rows_slice.zig:94  fn overCap`.
pub fn over_cap(r: &Rows, bytes: u64) -> u64 {
    let others = if r.reclaim_others {
        crate::learned_dirs::total_others(&r.root, &r.dir).unwrap_or(0)
    } else {
        0
    };
    others
        .saturating_add(r.held())
        .saturating_add(bytes)
        .saturating_sub(r.cap)
}


/// Abandons the active sliced job with `err` and clears its record.
///
/// Upstream: `rows_slice.zig:271  pub fn abandon`.
pub fn abandon(r: &mut Rows, err: &str) {
    let Some(act) = r.sliced.active.take() else {
        return;
    };
    if let Some(j) = &act.job {
        j.abandon(err);
    }
    r.sliced.abandoned += 1;
}

/// Whether the active sliced job can move a step now.
///
/// Upstream: `rows_slice.zig:279  pub fn canStep`.
pub fn can_step(r: &Rows) -> bool {
    let Some(act) = &r.sliced.active else {
        return false;
    };
    let Some(w) = &r.worker else {
        return false;
    };
    let Some(j) = &act.job else {
        return true;
    };
    if !w.valid(j) || j.is_done() {
        return true;
    }
    w.can_charge(next_file_bytes(act))
}

/// An entry leaving the RAM store leaves its sliced gather and name wait.
///
/// Upstream: `rows_slice.zig:286  pub fn onEntryDropped`.
pub fn on_entry_dropped(r: &mut Rows, entry: u64) {
    if r.sliced
        .active
        .as_ref()
        .is_some_and(|act| act.entry == entry)
    {
        abandon(r, "EntryDropped");
    }
    if r.sliced
        .waiting_name
        .as_ref()
        .is_some_and(|wn| wn.entry == entry)
    {
        r.sliced.waiting_name = None;
    }
}

/// The bytes of the active sliced job's next file payload.
fn next_file_bytes(act: &Active) -> u64 {
    if act.next < act.wants.len() {
        return act.wants[act.next]
            .bytes
            .saturating_sub(std::mem::size_of::<tensorfold_core::rows_file::Trailer>() as u64);
    }
    tensorfold_core::rows_image::total(&act.own)
}


/// Eviction whole-image staging ceiling applies only to evictions, never
/// normal saves.
///
/// Upstream: `rows_slice.zig:45  pub fn evictionAllowance` (already above);
/// whether a whole image can be staged: a spill, or a family whose kept rows
/// a borrow can hold live with spill off.
pub fn whole_image_staging<F: crate::prompt_cache::Snapshots>(
    r: &Rows,
    family: &mut F,
) -> bool {
    r.spill != crate::rows_store::Spill::Off
        || family
            .rows_image()
            .is_some_and(|h| h.has_transient())
}

/// Staging permits: sliced cap + whole-image allowance (scratch is extra);
/// one oversized file goes alone in its pool.
///
/// Upstream: `rows_slice.zig:55  pub fn hostBytes`.
pub fn host_bytes<F: crate::prompt_cache::Snapshots>(r: &Rows, family: &mut F) -> u64 {
    r.staging_bytes
        .saturating_add(if whole_image_staging(r, family) {
            eviction_allowance(r)
        } else {
            0
        })
}

/// One MiB, rounding up.
///
/// Upstream: `rows_slice.zig:60  fn mib`.
fn mib(bytes: u64) -> u64 {
    bytes / (1 << 20) + u64::from(bytes % (1 << 20) != 0)
}

/// Room for the plan clause at worst-case u64 permits.
///
/// Upstream: `rows_slice.zig:65  pub const plan_len`.
pub const PLAN_LEN: usize = 320;

/// Startup clause naming the write-behind staging permits.
///
/// Upstream: `rows_slice.zig:68  pub fn formatHostPlan` (upstream's caller
/// buffer is an owned string here).
pub fn format_host_plan<F: crate::prompt_cache::Snapshots>(
    r: &Rows,
    family: &mut F,
) -> String {
    if !whole_image_staging(r, family) {
        return format!(
            "staging permits up to {} MiB host RAM, shared by every save, one gathering at a time; one file over the sliced cap may go alone in its pool, and retained restore scratch is extra",
            mib(r.staging_bytes)
        );
    }
    format!(
        "staging permits up to {} MiB host RAM, shared by every save, one gathering at a time ({} MiB sliced + {} MiB {}; one file over the sliced cap may go alone in its pool, and retained restore scratch is extra)",
        mib(host_bytes(r, family)),
        mib(r.staging_bytes),
        mib(eviction_allowance(r)),
        if r.spill == crate::rows_store::Spill::Off {
            "borrowed whole images"
        } else {
            "eviction"
        }
    )
}

/// Logs the write-behind staging permits once at startup.
///
/// Upstream: `rows_slice.zig:81  pub fn noteHostPlan`.
pub fn note_host_plan<F: crate::prompt_cache::Snapshots>(r: &Rows, family: &mut F) {
    crate::rows_write::note(format_args!("imprint: {}", format_host_plan(r, family)));
}

/// Submit a normal write-behind job with its trailers ready and its file
/// payloads deferred to `gather_slice`.
///
/// Upstream: `rows_slice.zig:100  pub fn start`.
pub fn start<F: crate::prompt_cache::Snapshots>(
    r: &mut Rows,
    family: &mut F,
    e: &crate::prompt_cache::Entry,
    prepared: &crate::rows_write_sync::Job,
) -> Result<(), Error> {
    use tensorfold_core::rows_file::Trailer;
    let w = ensure_worker(r)?;
    if w.names(prepared.name) {
        return Err(Error::AlreadyWriting);
    }
    let metadata = 4
        * (3
            + e.tokens.len()
            + 2 * e.decode_spans.len()
            + prepared.starts.len()) as u64;
    let mut promised = crate::rows_io::Promised::default();
    w.promised(&mut promised);
    let mut count: usize = 0;
    let mut bytes = new_bytes(r, &promised, prepared, metadata, &mut count);
    loop {
        if !w.has_slot() {
            r.sliced.waiting_slot = true;
            r.sliced.waiting_name = None;
            return Err(Error::StagingBusy);
        }
        let first = first_payload_bytes(r, &promised, prepared);
        if !w.can_charge(first) {
            r.sliced.waiting_slot = false;
            r.sliced.waiting_used = w.sliced_used();
            r.sliced.waiting_name = None;
            return Err(Error::StagingBusy);
        }
        let reserved = w.reserved();
        if !r.budget(bytes + reserved) {
            return Err(Error::DailyBudgetSpent);
        }
        if r.admission.waiting(&r.dir) {
            return Err(Error::UnderFreeDiskFloor);
        }
        if let Some(short) = r.admission.shortfall(&r.dir, bytes)
            && short > over_cap(r, bytes + reserved)
        {
            return Err(Error::UnderFreeDiskFloor);
        }
        if !r.room(family, bytes + reserved) {
            return Err(Error::OverCap);
        }
        w.promised(&mut promised);
        let mut again_count: usize = 0;
        let again = new_bytes(r, &promised, prepared, metadata, &mut again_count);
        if again == bytes {
            break;
        }
        bytes = again;
        count = again_count;
    }
    if r.admission.reserve(&r.dir, bytes) != crate::learned_disk::Result_::Ready {
        return Err(Error::UnderFreeDiskFloor);
    }
    // Nothing fails after the reservation: files carry trailers only and
    // their payloads are gathered by the engine thread.
    let mut files: Vec<crate::rows_io::File> =
        Vec::with_capacity(count);
    let mut need_wants: Vec<Want> = Vec::with_capacity(count.saturating_sub(1));
    for want in &prepared.wants {
        if lacks(r, &promised, *want) {
            let mut f = crate::rows_io::File::new(Trailer {
                kind: tensorfold_core::rows_file::Kind::Block.code(),
                name: want.name,
                block: r.keying.block,
                ..Trailer::default()
            });
            f.trailer.payload = 0;
            f.trailer.payload_hash = 0;
            files.push(f);
            need_wants.push(*want);
        }
    }
    debug_assert_eq!(need_wants.len(), count - 1);
    let mut own = crate::rows_io::File::new(Trailer {
        kind: tensorfold_core::rows_file::Kind::State.code(),
        name: prepared.name,
        at: e.at,
        block: r.keying.block,
        flags: u32::from(e.shared),
        ..Trailer::default()
    });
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
    let mut job = crate::rows_io::Job::new(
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
        0,
    );
    job.sliced = true;
    job.verify = r.verify;
    job.began = prepared.began;
    let j = Arc::new(job);
    let act = Active {
        job: Some(j.clone()),
        entry: e.id,
        parts: prepared.parts.clone(),
        wants: need_wants,
        own: prepared.own.clone(),
        next: 0,
        waited: false,
    };
    w.submit_sliced(j);
    r.sliced.active = Some(act);
    Ok(())
}

/// Gather at least one file of the active sliced job, continuing until
/// `budget_ns` elapses or the permit fills.
///
/// Upstream: `rows_slice.zig:175  pub fn gatherSlice`.
pub fn gather_slice<F: crate::prompt_cache::Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[crate::prompt_cache::Entry],
    budget_ns: i128,
) -> bool {
    if r.sliced.active.is_none() {
        return false;
    }
    let began = rows_io::now_ns();
    let mut progressed = false;
    while r.sliced.active.is_some() {
        match gather_one(r, family, entries) {
            StepOutcome::Gathered => {
                progressed = true;
                if r.sliced.active.is_none() || rows_io::now_ns() - began >= budget_ns {
                    break;
                }
            }
            StepOutcome::Full => break,
            StepOutcome::Ended => {
                progressed = true;
                break;
            }
        }
    }
    progressed
}

enum StepOutcome {
    Gathered,
    Full,
    Ended,
}

fn gather_one<F: crate::prompt_cache::Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[crate::prompt_cache::Entry],
) -> StepOutcome {
    let Some(mut act) = r.sliced.active.take() else {
        return StepOutcome::Ended;
    };
    let Some(w) = r.worker.clone() else {
        return StepOutcome::Ended;
    };
    let Some(job) = act.job.clone() else {
        return StepOutcome::Ended;
    };
    if !w.valid(&job) || job.is_done() {
        return StepOutcome::Ended;
    }
    let Some(e) = entries.iter().find(|e| e.id == act.entry) else {
        abandon_active(r, &act, "EntryDropped");
        return StepOutcome::Ended;
    };
    if let Some(h) = family.rows_image()
        && !h.whole(&e.saved)
    {
        abandon_active(r, &act, "NotWhole");
        return StepOutcome::Ended;
    }
    let ranges: Vec<Range> = if act.next < act.wants.len() {
        let want = act.wants[act.next];
        let mut out = Vec::new();
        tensorfold_core::rows_image::block_ranges(
            &act.parts,
            r.keying.block,
            want.window,
            want.k,
            &mut out,
        );
        out
    } else {
        act.own.clone()
    };
    let payload_len = tensorfold_core::rows_image::total(&ranges);
    if !w.charge_file(payload_len) {
        if !act.waited {
            r.counts.waited += 1;
        }
        act.waited = true;
        r.sliced.active = Some(act);
        return StepOutcome::Full;
    }
    let mut payload = vec![0u8; payload_len as usize];
    if payload_len > 0 {
        let gathered = {
            let Some(h) = family.rows_image() else {
                w.release_charge(payload_len);
                abandon_active(r, &act, "RowsUnsupported");
                return StepOutcome::Ended;
            };
            h.gather(&e.saved, &ranges, &mut payload)
        };
        if let Err(err) = gathered {
            w.release_charge(payload_len);
            abandon_active(r, &act, err.name());
            return StepOutcome::Ended;
        }
    }
    let files_len = {
        let mut files = job.files.lock().unwrap_or_else(|e| e.into_inner());
        let f = &mut files[act.next];
        f.payload = payload;
        f.charge = payload_len;
        f.ready.store(true, std::sync::atomic::Ordering::Release);
        files.len()
    };
    act.next += 1;
    if act.next == files_len {
        return StepOutcome::Gathered;
    }
    r.sliced.active = Some(act);
    StepOutcome::Gathered
}

fn abandon_active(r: &mut Rows, act: &Active, err: &str) {
    if let Some(j) = &act.job {
        j.abandon(err);
    }
    r.sliced.abandoned += 1;
}

/// A reaped job clears its active gather or name wait.
///
/// Upstream: `rows_slice.zig:293  pub fn onReaped`.
pub fn on_reaped(r: &mut Rows, j: &rows_io::Job) {
    let same = r.sliced.active.as_ref().is_some_and(|act| {
        act.job
            .as_ref()
            .is_some_and(|job| std::ptr::eq(Arc::as_ptr(job), j))
    });
    if same {
        r.sliced.active = None;
    }
    if let Some(wn) = &r.sliced.waiting_name
        && wn.name == j.name
    {
        r.sliced.waiting_name = None;
    }
}

/// Clears the active gather record.
///
/// Upstream: `rows_slice.zig:300  pub fn clearActive`.
pub fn clear_active(r: &mut Rows) {
    r.sliced.active = None;
}

fn first_payload_bytes(
    r: &Rows,
    promised: &crate::rows_io::Promised,
    j: &crate::rows_write_sync::Job,
) -> u64 {
    for want in &j.wants {
        if lacks(r, promised, *want) {
            return want
                .bytes
                .saturating_sub(std::mem::size_of::<tensorfold_core::rows_file::Trailer>() as u64);
        }
    }
    tensorfold_core::rows_image::total(&j.own)
}

/// Whether a block is neither on disk nor promised by a job in flight.
///
/// Upstream: `rows_slice.zig:319  pub fn lacks`.
pub fn lacks(r: &Rows, promised: &crate::rows_io::Promised, want: Want) -> bool {
    let n = rows_chain::stem(want.name);
    !r.blocks.contains_key(&n) && !promised.contains_key(&n)
}

/// Eviction promises: jobs in flight minus an active sliced gather's blocks,
/// which its entry's eviction abandons.
///
/// Upstream: `rows_slice.zig:325  pub fn promisedForEviction`.
pub fn promised_for_eviction(
    r: &Rows,
    w: &rows_io::Worker,
    set: &mut crate::rows_io::Promised,
) {
    match r.sliced.active.as_ref().and_then(|a| a.job.as_deref()) {
        Some(j) => w.promised_except(set, Some(j)),
        None => w.promised(set),
    }
}

/// The new bytes and file count a staged write needs.
///
/// Upstream: `rows_slice.zig:332  pub fn newBytes`.
pub fn new_bytes(
    r: &Rows,
    promised: &crate::rows_io::Promised,
    j: &crate::rows_write_sync::Job,
    metadata: u64,
    count: &mut usize,
) -> u64 {
    let mut bytes = tensorfold_core::rows_image::total(&j.own)
        + metadata
        + std::mem::size_of::<tensorfold_core::rows_file::Trailer>() as u64;
    *count = 1;
    for want in &j.wants {
        if lacks(r, promised, *want) {
            bytes += want.bytes;
            *count += 1;
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port-added walk pins the sliced record's empty start and the
    /// name-wait record (upstream's tests need the full store and follow).
    #[test]
    fn the_sliced_state_starts_empty() {
        let s = State::default();
        assert!(s.active.is_none() && s.waiting_name.is_none());
        assert_eq!(
            (s.eviction_bytes, s.waiting_used, s.waiting_slot, s.abandoned),
            (0, 0, false, 0)
        );
        let n = NameWait { entry: 4, name: [9; 32] };
        assert_eq!((n.entry, n.name), (4, [9; 32]));
    }
}

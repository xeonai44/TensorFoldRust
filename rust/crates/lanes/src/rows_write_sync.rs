//! Kept states written behind: a block (or a block's worth of a state's own
//! file) a step, only while the engine idles.
//!
//! Port of `zig/src/core/rows_write_sync.zig` (332 lines): the `Want`,
//! `Queued`, `Job` and `Queue` records stay in `tensorfold-core`; this module
//! adds the queue and synchronous writer over `Rows` and the prompt cache's
//! entries.

use tensorfold_core::rows_chain::{self, Stem};
use tensorfold_core::rows_file::{self, Kind, Trailer};
use tensorfold_core::rows_image;

use crate::prompt_cache::{Entry, Snapshots};
use crate::rows_io;
use crate::rows_store::{self, Block, Error, Rows, State};
use crate::rows_write::note;

pub use tensorfold_core::rows_write_sync::{Job, Queue, Queued, Want};

/// A state's own file goes out in pieces of this many bytes, so a request
/// waits for one piece at most.
///
/// Upstream: `rows_write_sync.zig:14  const piece`.
pub const PIECE: u64 = 16 << 20;

/// A newly kept entry joins the queue, with the request's chunk starts.
///
/// Upstream: `rows_write_sync.zig:48  pub fn queued`.
pub fn queued(r: &mut Rows, entries: &[Entry], e: &Entry, starts: &[u32]) {
    let _ = queued_gen(r, entries, e, starts, 0);
}

/// Queue a newly kept entry under request generation `request_gen`, applying
/// opt-in cadence when enabled.
///
/// Upstream: `rows_write_sync.zig:53  pub fn queuedGen`.
pub fn queued_gen(
    r: &mut Rows,
    entries: &[Entry],
    e: &Entry,
    starts: &[u32],
    request_gen: u64,
) -> Queue {
    if r.cadence.policy.min_tokens > 0 && e.at < r.cadence.policy.min_tokens {
        return Queue::Held;
    }
    let own = rows_store::starts_below(r, starts, e.at);
    if r.second_sight.enabled_now() {
        let name = rows_chain::state(r.keying, &e.tokens, &e.decode_spans, &own, e.at);
        if !r.second_sight.admit(name) {
            return Queue::Refused;
        }
        if r.queue.iter().any(|q| q.entry == e.id) {
            return Queue::Refused;
        }
        if r.job.as_ref().is_some_and(|j| j.entry == e.id) {
            return Queue::Refused;
        }
        if r.find(name).is_some() {
            return Queue::Refused;
        }
    }
    let own = if r.cadence.policy.enabled() {
        let mut cadence = std::mem::take(&mut r.cadence);
        let out = cadence.admit(r, entries, e, own, request_gen);
        r.cadence = cadence;
        match out {
            Some(own) => own,
            None => return Queue::Held,
        }
    } else {
        own
    };
    r.queue.push(Queued {
        entry: e.id,
        starts: own,
        waited: false,
    });
    Queue::Queued
}

/// An entry leaving the RAM store leaves the queue, and its write is given up
/// if under way.
///
/// Upstream: `rows_write_sync.zig:93  pub fn dropped`.
pub fn dropped(r: &mut Rows, e: &Entry) {
    if r.cadence.policy.enabled() {
        r.cadence.drop_entry(e.id);
    }
    if let Some(i) = r.queue.iter().position(|q| q.entry == e.id) {
        r.queue.remove(i);
    }
    if r.job.as_ref().is_some_and(|j| j.entry == e.id)
        && let Some(mut j) = r.job.take()
    {
        abort(r, &mut j);
    }
}

/// Whether writing waits; spill-only RAM entries wait for eviction or the
/// close-time flush.
///
/// Upstream: `rows_write_sync.zig:104  pub fn pending`.
pub fn pending(r: &Rows) -> bool {
    r.job.is_some()
        || ((r.spill != rows_store::Spill::Evicted || r.flush_clock.is_some())
            && !r.queue.is_empty())
}

/// Finish a readable image now, including one whose mutable rows cannot wait
/// for ordinary write-behind.
///
/// Upstream: `rows_write_sync.zig:109  pub fn preserve`.
pub fn preserve<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
    e: &Entry,
) {
    while r.job.as_ref().is_some_and(|j| j.entry != e.id) {
        let _ = step(r, family, entries);
    }
    if r.job.is_none()
        && let Some(i) = r.queue.iter().position(|q| q.entry == e.id)
    {
        let q = r.queue.remove(i);
        if !begin(r, family, entries, q) {
            return;
        }
    }
    while r.job.is_some() {
        let _ = step(r, family, entries);
    }
}

/// Whether the job under way names the block of stem `n` (collection keeps it
/// while its state is written).
///
/// Upstream: `rows_write_sync.zig:123  pub fn wanted`.
pub fn wanted(r: &Rows, n: Stem) -> bool {
    r.job
        .as_ref()
        .is_some_and(|j| j.wants.iter().any(|w| rows_chain::stem(w.name) == n))
}

/// One unit of writing: a job started, a block, or a piece of a state's file;
/// false when nothing was done.
///
/// Upstream: `rows_write_sync.zig:130  pub fn step`.
pub fn step<F: Snapshots>(r: &mut Rows, family: &mut F, entries: &[Entry]) -> bool {
    let Some(mut j) = r.job.take() else {
        return start(r, family, entries);
    };
    let entry = entries.iter().find(|e| e.id == j.entry);
    let result = match entry {
        Some(e) => unit(r, family, &mut j, e),
        None => Err(Error::RowsRead),
    };
    match result {
        Ok(UnitOutcome::Continue) => {
            r.job = Some(j);
        }
        Ok(UnitOutcome::Published(state)) => {
            r.states.push(state);
            let idx = r.states.len() - 1;
            r.refs(&j.wants, 1);
            r.touch(idx);
            r.counts.writes += 1;
            note_write_latency(r, rows_io::now_ns() - j.began);
            finish_job(r, &mut j, Outcome::Published);
            if r.verify
                && let Some(e) = entry
            {
                crate::rows_verify::state(r, family, idx, &e.saved);
            }
        }
        Err(err) => {
            let at = entry.map(|e| e.at).unwrap_or(0);
            r.counts.failed += 1;
            note(format_args!(
                "imprint: writing {at} tokens failed ({}); they stay in RAM only",
                err.name()
            ));
            finish_job(r, &mut j, Outcome::Failed);
            r.collect();
        }
    }
    true
}

/// Write until nothing waits or `deadline_ns` (monotonic) passes; the states
/// left unwritten.
///
/// Upstream: `rows_write_sync.zig:141  pub fn drain`.
pub fn drain<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
    deadline_ns: i128,
) -> usize {
    while pending(r) && now_ns() < deadline_ns {
        let _ = step(r, family, entries);
    }
    let left = r.queue.len() + usize::from(r.job.is_some());
    if left > 0 {
        note(format_args!(
            "imprint: the stop's deadline passed with {left} kept states unwritten"
        ));
    }
    left
}

/// Monotonic nanoseconds.
///
/// Upstream: `rows_write_sync.zig:148  pub fn nowNs`.
pub fn now_ns() -> i128 {
    rows_io::now_ns()
}

fn entry_of(entries: &[Entry], id: u64) -> Option<&Entry> {
    entries.iter().find(|e| e.id == id)
}

/// The newest queued entry made a job (its blocks serve older ones); one on
/// disk, or past budget, cap or floor, skips.
fn start<F: Snapshots>(r: &mut Rows, family: &mut F, entries: &[Entry]) -> bool {
    if r.spill == rows_store::Spill::Evicted && r.flush_clock.is_none() {
        return false;
    }
    let Some(q) = r.queue.pop() else {
        return false;
    };
    begin(r, family, entries, q)
}

/// `q` made the job under way; false when it is on disk already, or past
/// budget, cap or floor.
fn begin<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
    q: Queued,
) -> bool {
    let Some(e) = entry_of(entries, q.entry) else {
        return false;
    };
    let mut j = match prepare(r, family, e, q) {
        Ok(Some(j)) => j,
        Ok(None) => return false,
        Err(err) => {
            r.counts.skipped += 1;
            note(format_args!(
                "imprint: {} tokens stay in RAM only ({})",
                e.at,
                err.name()
            ));
            return false;
        }
    };
    if let Err(err) = admit(r, family, &mut j, e) {
        r.counts.skipped += 1;
        note(format_args!(
            "imprint: {} tokens stay in RAM only ({})",
            e.at,
            r.over.why(err.name()).format()
        ));
        finish_job(r, &mut j, Outcome::Neutral);
        return false;
    }
    r.job = Some(j);
    true
}

/// A job for `q` (its starts now the job's), or None when the disk holds its
/// state already.
///
/// Upstream: `rows_write_sync.zig:180  pub fn prepare`.
pub(crate) fn prepare<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    e: &Entry,
    q: Queued,
) -> Result<Option<Box<Job>>, Error> {
    let name = rows_chain::state(r.keying, &e.tokens, &e.decode_spans, &q.starts, e.at);
    if let Some(i) = r.find(name) {
        r.touch(i);
        return Ok(None);
    }
    if let Some(h) = family.rows_image()
        && !h.whole(&e.saved)
    {
        return Err(Error::NotWhole);
    }
    let parts = r.parts(family, e.at)?;
    let mut wants: Vec<Want> = Vec::new();
    r.block_names(&parts, &e.tokens, &e.decode_spans, &q.starts, e.at, &mut wants)?;
    let mut own = Vec::new();
    rows_image::own_ranges(&parts, e.at, r.keying.block, &mut own);
    Ok(Some(Box::new(Job {
        entry: e.id,
        starts: q.starts,
        name,
        parts,
        wants,
        own,
        began: now_ns(),
        ..Job::default()
    })))
}

/// The job's new bytes checked against today's budget, the cap (evicting by
/// value) and the free-disk floor.
fn admit<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    j: &mut Job,
    e: &Entry,
) -> Result<(), Error> {
    for w in &j.wants {
        if !r.blocks.contains_key(&rows_chain::stem(w.name)) {
            j.bytes += w.bytes;
        }
    }
    j.bytes += rows_image::total(&j.own)
        + 4 * (3
            + e.tokens.len() as u64
            + 2 * e.decode_spans.len() as u64
            + j.starts.len() as u64)
        + std::mem::size_of::<Trailer>() as u64;
    if !r.budget(j.bytes) {
        return Err(Error::DailyBudgetSpent);
    }
    // the free-disk floor first: a write the floor refuses anyway must not
    // evict states to make room for it
    if r.admission.waiting(&r.dir) {
        return Err(Error::UnderFreeDiskFloor);
    }
    if let Some(short) = r.admission.shortfall(&r.dir, j.bytes)
        && short > crate::rows_expiry::over_cap(r, j.bytes)
    {
        return Err(Error::UnderFreeDiskFloor);
    }
    if !r.room(family, j.bytes) {
        return Err(Error::OverCap);
    }
    match r.admission.reserve(&r.dir, j.bytes) {
        crate::learned_disk::Result_::Ready => {
            j.reserved = true;
            Ok(())
        }
        _ => Err(Error::UnderFreeDiskFloor),
    }
}

enum UnitOutcome {
    Continue,
    Published(State),
}

/// The job's next unit of work.
fn unit<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    j: &mut Job,
    e: &Entry,
) -> Result<UnitOutcome, Error> {
    if let Some(h) = family.rows_image()
        && !h.whole(&e.saved)
    {
        return Err(Error::NotWhole);
    }
    while j.next < j.wants.len()
        && r.blocks.contains_key(&rows_chain::stem(j.wants[j.next].name))
    {
        j.next += 1;
    }
    if j.next < j.wants.len() {
        let w = j.wants[j.next];
        let mut ranges = Vec::new();
        rows_image::block_ranges(&j.parts, r.keying.block, w.window, w.k, &mut ranges);
        let n = rows_image::total(&ranges) as usize;
        if r.stage.len() < n {
            r.stage = rows_file::stage(n as u64);
        }
        {
            let Some(h) = family.rows_image() else {
                return Err(Error::RowsUnsupported);
            };
            h.gather(&e.saved, &ranges, &mut r.stage[..n])?;
        }
        let hex = rows_chain::hex(&w.name);
        let stem = std::str::from_utf8(&hex).map_err(|_| Error::RowsWrite)?;
        let mut wr = rows_file::Writer::open(&r.dir, stem, ".blk")
            .map_err(|e| Error::from_io(&e))?;
        wr.io = r.file_io.clone();
        let written = (|| -> Result<u64, Error> {
            wr.append(&r.stage[..n]).map_err(|e| Error::from_io(&e))?;
            let trailer = Trailer {
                kind: Kind::Block.code(),
                name: w.name,
                block: r.keying.block,
                ..Trailer::default()
            };
            wr.finish(trailer, &[], false).map_err(|e| Error::from_io(&e))
        })();
        let bytes = match written {
            Ok(b) => b,
            Err(e) => {
                wr.abort();
                return Err(e);
            }
        };
        r.blocks.insert(
            rows_chain::stem(w.name),
            Block { bytes, refs: 0 },
        );
        r.spent(bytes);
        j.blocks += 1;
        j.next += 1;
        return Ok(UnitOutcome::Continue);
    }
    if j.writer.is_none() {
        let hex = rows_chain::hex(&j.name);
        let stem = std::str::from_utf8(&hex).map_err(|_| Error::RowsWrite)?;
        let mut w = rows_file::Writer::open(&r.dir, stem, ".st")
            .map_err(|e| Error::from_io(&e))?;
        w.io = r.file_io.clone();
        j.writer = Some(w);
    }
    if j.own_i < j.own.len() {
        let mut pieces = Vec::new();
        let mut n: u64 = 0;
        while j.own_i < j.own.len() && n < PIECE {
            let g = j.own[j.own_i];
            let take = std::cmp::min(g.len - j.own_off, PIECE - n);
            pieces.push(rows_image::Range {
                off: g.off + j.own_off,
                len: take,
            });
            n += take;
            j.own_off += take;
            if j.own_off == g.len {
                j.own_i += 1;
                j.own_off = 0;
            }
        }
        if r.stage.len() < n as usize {
            r.stage = rows_file::stage(n);
        }
        {
            let Some(h) = family.rows_image() else {
                return Err(Error::RowsUnsupported);
            };
            h.gather(&e.saved, &pieces, &mut r.stage[..n as usize])?;
        }
        j.writer
            .as_mut()
            .expect("an open writer")
            .append(&r.stage[..n as usize])
            .map_err(|e| Error::from_io(&e))?;
        return Ok(UnitOutcome::Continue);
    }
    let counts = [
        e.tokens.len() as u32,
        e.decode_spans.len() as u32,
        j.starts.len() as u32,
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
    for x in &j.starts {
        meta_starts.extend_from_slice(&x.to_ne_bytes());
    }
    let pieces = [
        meta_counts.as_slice(),
        meta_tokens.as_slice(),
        meta_spans.as_slice(),
        meta_starts.as_slice(),
    ];
    let trailer = Trailer {
        kind: Kind::State.code(),
        name: j.name,
        at: e.at,
        block: r.keying.block,
        flags: u32::from(e.shared),
        ..Trailer::default()
    };
    let bytes = j
        .writer
        .as_mut()
        .expect("an open writer")
        .finish(trailer, &pieces, true)
        .map_err(|e| Error::from_io(&e))?;
    j.writer = None;
    r.spent(bytes);
    let mut s = State {
        name: j.name,
        at: e.at,
        tokens: e.tokens.clone(),
        spans: e.decode_spans.clone(),
        starts: std::mem::take(&mut j.starts),
        own: bytes,
        rows: 0,
        used: 0,
        shared: e.shared,
        written_s: rows_store::wall_seconds(),
    };
    for w in &j.wants {
        s.rows += w.bytes;
    }
    Ok(UnitOutcome::Published(s))
}

/// The job under way given up (its entry left RAM, or the store closes): open
/// file gone, reservation returned.
///
/// Upstream: `rows_write_sync.zig:302  pub fn abort`.
pub fn abort(r: &mut Rows, j: &mut Job) {
    finish_job(r, j, Outcome::Neutral);
    r.collect();
}

enum Outcome {
    Published,
    Failed,
    Neutral,
}

/// A job ended; `failed` backs the free-disk floor off, `neutral` returns its
/// reservation without moving the brake.
fn finish_job(r: &mut Rows, j: &mut Job, outcome: Outcome) {
    if !matches!(outcome, Outcome::Published)
        && let Some(mut w) = j.writer.take()
    {
        w.abort();
    }
    if j.reserved {
        match outcome {
            Outcome::Published => r.admission.finish(&r.dir, j.bytes, true),
            Outcome::Failed => r.admission.finish(&r.dir, j.bytes, false),
            Outcome::Neutral => r.admission.release(j.bytes),
        }
    }
}

/// The most staging a state of `at` tokens charges: none of its blocks on
/// disk, spans and starts at most one a token.
///
/// Upstream: `rows_write_sync.zig:315  pub fn coldCharge`.
pub fn cold_charge<F: Snapshots>(
    r: &Rows,
    family: &mut F,
    at: u32,
) -> Result<u64, Error> {
    if at == 0 {
        return Ok(0);
    }
    let ps = r.parts(family, at)?;
    let mut gbuf = [0u32; 8];
    let groups = rows_image::groups(&ps, &mut gbuf).map_err(|e| match e {
        rows_image::GroupError::PooledRing => Error::PooledRing,
        rows_image::GroupError::TooManyGroups => Error::TooManyGroups,
    })?;
    let mut blocks: usize = 0;
    for g in groups.iter().copied() {
        let w = rows_image::whole_blocks(at, r.keying.block, g);
        blocks += (w.end - w.first) as usize;
    }
    let metadata = 4 * (4 + 4 * at as u64);
    Ok(charged(
        rows_image::image_bytes(&ps)
            + metadata
            + (blocks as u64 + 1) * std::mem::size_of::<Trailer>() as u64,
        blocks + 1,
        blocks,
    ))
}

fn charged(bytes: u64, files: usize, wants: usize) -> u64 {
    bytes
        + std::mem::size_of::<rows_io::Job>() as u64
        + files as u64 * std::mem::size_of::<tensorfold_core::rows_io::File>() as u64
        + wants as u64 * std::mem::size_of::<Want>() as u64
        + 4 * std::mem::size_of::<&[u8]>() as u64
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
    use crate::prompt_cache::{Saved, Seen};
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
        fn save(&mut self, _owner: *mut c_void, _at: u32) -> Result<Saved, crate::prompt_cache::StoreError> {
            Ok(Box::new(()))
        }
        fn restore(&mut self, _owner: *mut c_void, _saved: &Saved) -> Result<(), crate::prompt_cache::StoreError> {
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
            image_noted: false,
            expired: false,
            removed_as: Reason::default(),
            gone: crate::why::Reason::Evicted,
        }
    }

    /// The port-added walk drives the synchronous writer end to end: queue,
    /// step the two blocks and the state file out, then reopen and scan the
    /// written files back into the store.
    #[test]
    fn a_queued_state_writes_its_blocks_and_file_and_scans_back() {
        let root = std::env::temp_dir().join(format!("tf-rows-sync-{}", std::process::id()));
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
            sync_writes: true,
            staging_bytes: 2 << 20,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        };
        let tokens: Vec<u32> = (0..at).collect();
        let entries = vec![entry(1, tokens.clone(), at)];
        let mut r = Rows::open(&mut fake, opts.clone()).unwrap();
        assert_eq!(
            queued_gen(&mut r, &entries, &entries[0], &[], 0),
            Queue::Queued
        );
        assert_eq!(r.queue.len(), 1);
        let mut steps = 0;
        while step(&mut r, &mut fake, &entries) {
            steps += 1;
            assert!(steps < 10, "the writer did not finish");
        }
        assert_eq!(r.counts.writes, 1);
        assert_eq!(r.states.len(), 1);
        assert_eq!(r.states[0].tokens, tokens);
        assert_eq!(r.blocks.len(), 2);
        assert!(r.job.is_none() && r.queue.is_empty());
        let state_name = r.states[0].name;
        let hex = rows_chain::hex(&state_name);
        let stem = std::str::from_utf8(&hex).unwrap();
        let p = rows_file::path(&r.dir, stem, ".st", false);
        assert!(std::path::Path::new(&p).exists());
        for b in r.blocks.values() {
            assert_eq!(b.refs, 1);
        }
        drop(r);

        let r2 = Rows::open(&mut fake, opts).unwrap();
        assert_eq!(r2.states.len(), 1);
        assert_eq!(r2.states[0].name, state_name);
        assert_eq!(r2.states[0].tokens, tokens);
        assert_eq!(r2.blocks.len(), 2);
        for b in r2.blocks.values() {
            assert_eq!(b.refs, 1);
        }
        assert_eq!(
            r2.states[0].rows,
            2 * (256 * 8 + std::mem::size_of::<Trailer>() as u64)
        );
        drop(r2);
        let _ = std::fs::remove_dir_all(&root);
    }
}

//! Disk states read back: each block and the state's own file checked, then
//! copied into a new kept state of its family.
//!
//! Port of `zig/src/core/rows_read.zig` (240 lines): `read`, `one`, `scatter`,
//! `bad`, `present`, the read latency and the `Resume` record first; the store
//! recall selection follows with the store wiring.

use tensorfold_core::rows_chain::{self, Name};
use tensorfold_core::rows_file::{self, Kind};
use tensorfold_core::rows_image::{self, Range};

use crate::prompt_cache::{Saved, Snapshots};
use crate::rows_io;
use crate::rows_prefetch;
use crate::rows_store::{Error, Rows};
use crate::rows_write::note;

/// Disk state `i` read into a new kept state of its family; a file that
/// fails a check goes, with every state naming it.
///
/// Upstream: `rows_read.zig:16  pub fn read`.
pub fn read<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    i: usize,
) -> Result<Saved, Error> {
    let s = r.states[i].clone();
    let t0 = rows_io::now_ns();
    let plan = rows_prefetch::Plan::of(r, family, &s)?;
    let ahead = r
        .fetch
        .as_ref()
        .and_then(|p| p.take(s.name, &plan));
    let saved = {
        let Some(h) = family.rows_image() else {
            return Err(Error::RowsUnsupported);
        };
        h.blank(s.at)?
    };
    let mut bytes: u64 = 0;
    let mut ns: i128 = 0;
    let result = (|| -> Result<(), Error> {
        if let Some(a) = &ahead {
            for p in &plan.pieces {
                let ext = rows_prefetch::ext(p.kind);
                // The read's payload lock is held only for the copy, never
                // across `bad` (which forgets the read in the prefetcher).
                let scattered = a.with_payload(*p, |payload| {
                    scatter_raw(family, &saved, plan.ranges_of(*p), payload)
                });
                if let Err(err) = scattered {
                    return Err(if refused(&err) {
                        bad(r, family, p.name, ext, err)
                    } else {
                        err
                    });
                }
                a.with_payload(*p, |payload| {
                    r.read_cache.remember(p.name, p.kind, payload);
                });
            }
            bytes = a.disk();
            ns = a.ns();
        } else {
            for p in &plan.pieces {
                let ext = rows_prefetch::ext(p.kind);
                bytes += one(
                    r,
                    family,
                    p.name,
                    p.kind,
                    ext,
                    p.at,
                    plan.ranges_of(*p),
                    &saved,
                )?;
            }
        }
        Ok(())
    })();
    if let Err(err) = result {
        family.drop_saved(saved);
        return Err(err);
    }
    if ahead.is_none() {
        ns = rows_io::now_ns() - t0;
    }
    if ns > 0 && bytes > 64 << 20 {
        r.read_rate = 0.5 * r.read_rate
            + 0.5 * (bytes as f64) / (ns as f64 / 1e9);
    }
    note_read_latency(r, ns);
    r.counts.read += bytes;
    r.counts.reads += 1;
    r.touch(i);
    crate::rows_write::info(format_args!(
        "imprint: read {} tokens from disk ({} MiB in {:.0} ms{})",
        s.at,
        bytes >> 20,
        ns as f64 / 1e6,
        if ahead.is_some() { ", read ahead" } else { "" }
    ));
    Ok(saved)
}

/// One file's payload read, checked, and copied into `ranges` of `saved`; its
/// bytes on disk.
#[allow(clippy::too_many_arguments)] // upstream's own signature
fn one<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    name: Name,
    kind: Kind,
    ext: &str,
    at: u32,
    ranges: &[Range],
    saved: &Saved,
) -> Result<u64, Error> {
    let n = rows_image::total(ranges);
    if let Some(cached) = r.read_cache.get(name, kind).map(|c| c.to_vec()) {
        if cached.len() != n as usize {
            return Err(bad(r, family, name, ext, Error::RowsRead));
        }
        scatter(r, family, name, ext, saved, ranges, &cached)?;
        r.read_cache.enforce();
        return Ok(0);
    }
    let hex = rows_chain::hex(&name);
    let stem = std::str::from_utf8(&hex).map_err(|_| Error::RowsRead)?;
    let p = rows_file::path(&r.dir, stem, ext, false);
    let o = match rows_file::open(&p, kind, Some(name)) {
        Ok(o) => o,
        Err(e) => return Err(bad(r, family, name, ext, Error::from(e))),
    };
    if o.trailer.payload != n || o.trailer.block != r.keying.block || o.trailer.at != at {
        return Err(bad(r, family, name, ext, Error::RowsRead));
    }
    let mut stage = std::mem::take(&mut r.stage);
    if stage.len() < n as usize {
        stage = rows_file::stage(n);
    }
    let res = (|| -> Result<u64, Error> {
        let got = match o.payload(&mut stage) {
            Ok(g) => g,
            Err(e) => return Err(bad(r, family, name, ext, Error::from(e))),
        };
        scatter(r, family, name, ext, saved, ranges, got)?;
        r.read_cache.remember(name, kind, got);
        Ok(o.trailer.payload + o.trailer.meta
            + std::mem::size_of::<rows_file::Trailer>() as u64)
    })();
    r.stage = stage;
    res
}

/// Whether a family refused what a file holds (words that differ, of another
/// world or layout; a size or range unfit).
///
/// Upstream: `rows_read.zig:64  fn refused`.
fn refused(err: &Error) -> bool {
    matches!(
        err,
        Error::SnapshotSize
            | Error::BadKeptRange
            | Error::DiskWords
            | Error::KeptWordsDiffer
            | Error::DiskWorld
            | Error::DiskLayout
    )
}

/// A file's payload copied into `ranges` of `saved`; a refusal of its words
/// is a failed check of the file, any other scatter failure is a latent link
/// failure the caller keeps the state for.
fn scatter_raw<F: Snapshots>(
    family: &mut F,
    saved: &Saved,
    ranges: &[Range],
    input: &[u8],
) -> Result<(), Error> {
    let Some(h) = family.rows_image() else {
        return Err(Error::RowsUnsupported);
    };
    h.scatter(saved, ranges, input)
}

fn scatter<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    name: Name,
    ext: &str,
    saved: &Saved,
    ranges: &[Range],
    input: &[u8],
) -> Result<(), Error> {
    match scatter_raw(family, saved, ranges, input) {
        Ok(()) => Ok(()),
        Err(err) if refused(&err) => Err(bad(r, family, name, ext, err)),
        Err(err) => Err(err),
    }
}

/// A file that failed its checks deleted, with every state that names it; the
/// error passed on.
fn bad<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    name: Name,
    ext: &str,
    err: Error,
) -> Error {
    let is_blk = ext == ".blk";
    r.counts.failed += 1;
    note(format_args!(
        "imprint: a disk {} failed its check ({}); it and the states naming it are forgotten",
        if is_blk { "block" } else { "state" },
        err.name()
    ));
    r.read_cache
        .invalidate(name, if is_blk { Kind::Block } else { Kind::State });
    crate::rows_write::fence(r);
    crate::rows_store::unlink_name(&r.dir, &name, ext);
    if is_blk {
        r.blocks.remove(&rows_chain::stem(name));
    }
    let mut i: usize = 0;
    let mut wants = Vec::new();
    while i < r.states.len() {
        let mut names = r.states[i].name == name;
        if !names {
            wants.clear();
            if r.wants_of(family, &r.states[i], &mut wants).is_ok() {
                names = wants.iter().any(|w| w.name == name);
            }
        }
        if !names {
            i += 1;
            continue;
        }
        if let Some(f) = &r.fetch {
            f.forget(r.states[i].name);
        }
        r.remove(family, i);
    }
    err
}

/// State `i`'s own file still on disk with its trailer, checked before kept
/// states go to make room for reading it.
///
/// Upstream: `rows_read.zig:109  fn present`.
pub fn present<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    i: usize,
) -> Result<(), Error> {
    let st = r.states[i].clone();
    let hex = rows_chain::hex(&st.name);
    let stem = std::str::from_utf8(&hex).map_err(|_| Error::RowsRead)?;
    let p = rows_file::path(&r.dir, stem, ".st", false);
    let o = match rows_file::open(&p, Kind::State, Some(st.name)) {
        Ok(o) => o,
        Err(e) => return Err(bad(r, family, st.name, ".st", Error::from(e))),
    };
    if o.trailer.block != r.keying.block || o.trailer.at != st.at {
        return Err(bad(r, family, st.name, ".st", Error::RowsRead));
    }
    Ok(())
}


/// A disk state reaching further than `have`, read back into a new RAM entry
/// where that costs less than prefilling.
///
/// Upstream: `rows_read.zig:118  pub fn recall`.
pub fn recall<F: Snapshots>(
    s: &mut crate::prompt_cache::Store<F>,
    prompt: &[u32],
    born: u32,
    starts: &[u32],
    spans: &[crate::cache_modes::Span],
    have: Option<u64>,
) -> Option<u64> {
    let mut before: Option<u32> = None;
    match attempt(s, prompt, born, starts, spans, have, &mut before) {
        Ok(v) => v,
        Err(_) => match attempt(s, prompt, born, starts, spans, have, &mut before) {
            Ok(v) => v,
            Err(_) => have,
        },
    }
}

fn failed(before: &mut Option<u32>, at: u32, err: &Error, have: Option<u64>) -> Error {
    let retry = before.is_none();
    *before = Some(at);
    let then = if retry {
        "trying one shorter kept state"
    } else if have.is_some() {
        "resuming the shorter state kept in RAM"
    } else {
        "prefilling from the start"
    };
    note(format_args!(
        "disk restore of {at} tokens failed ({}); {then}",
        err.name()
    ));
    err.clone()
}

fn attempt<F: Snapshots>(
    s: &mut crate::prompt_cache::Store<F>,
    prompt: &[u32],
    born: u32,
    starts: &[u32],
    spans: &[crate::cache_modes::Span],
    have: Option<u64>,
    before: &mut Option<u32>,
) -> Result<Option<u64>, Error> {
    if s.disk.is_none() {
        return Ok(have);
    }
    {
        let crate::prompt_cache::Store {
            disk,
            family,
            entries,
            ..
        } = s;
        let r = disk.as_mut().expect("the disk is present");
        crate::rows_write::reap(r, family, entries);
    }
    let choice = if let Some(at) = *before {
        crate::rows_select::shorter(s, prompt, starts, spans, have, at)
    } else {
        crate::rows_select::choose(s, prompt, starts, spans, have)
    };
    let Some(chosen) = choice.restore else {
        return Ok(have);
    };
    let candidate = s
        .disk
        .as_ref()
        .expect("the disk is present")
        .states[chosen]
        .clone();
    if s.image_frame != 0 || !crate::cache_images::disk_safe(&candidate.tokens) {
        return Ok(have);
    }
    let name = candidate.name;
    let at = candidate.at;
    let bytes = {
        let crate::prompt_cache::Store { disk, family, .. } = s;
        disk.as_mut()
            .expect("the disk is present")
            .blank_bytes(family, at)
    };
    if bytes > s.budget || s.most == 0 {
        return Ok(have);
    }
    if !ready(s, at, bytes) {
        let result = {
            let crate::prompt_cache::Store { disk, family, .. } = s;
            let r = disk.as_mut().expect("the disk is present");
            present(r, family, chosen)
        };
        if let Err(err) = result {
            return Err(failed(before, at, &err, have));
        }
    }
    {
        let r = s.disk.as_mut().expect("the disk is present");
        if r.spill != crate::rows_store::Spill::Off {
            r.touch(chosen);
        }
    }
    while !ready(s, at, bytes) {
        if s.family.has_trim() {
            let spare = s.spare();
            let room = s.budget.saturating_sub(s.held).saturating_sub(bytes);
            s.family.trim(room);
            if s.spare() < spare {
                continue;
            }
        }
        let Some(i) = crate::prompt_cache_others::victim(s, have, prompt, born, bytes, 1) else {
            return Ok(have);
        };
        s.remove(i);
        s.counts.evicted += 1;
    }
    let Some(i) = s
        .disk
        .as_ref()
        .expect("the disk is present")
        .find(name)
    else {
        return Ok(have);
    };
    let st = s
        .disk
        .as_ref()
        .expect("the disk is present")
        .states[i]
        .clone();
    let saved = {
        let crate::prompt_cache::Store { disk, family, .. } = s;
        let r = disk.as_mut().expect("the disk is present");
        match read(r, family, i) {
            Ok(saved) => saved,
            Err(err) => return Err(failed(before, at, &err, have)),
        }
    };
    let charged = s.family.charged(&saved, at);
    s.next_id += 1;
    let id = s.next_id;
    let entry = crate::prompt_cache::Entry {
        id,
        serial: 0,
        tokens: st.tokens,
        salt: None,
        decode_spans: st.spans,
        at: st.at,
        saved,
        bytes: charged,
        born,
        used: s.clock,
        resume_credit: 0,
        last: prompt.to_vec(),
        shared: st.shared,
        seen: crate::prompt_cache::Seen::now(),
        branched: false,
        rewind: false,
        intermediate: false,
        ext: Vec::new(),
        borrowers: 0,
        images: Vec::new(),
        image_frame: 0,
        image_noted: false,
        expired: false,
        removed_as: crate::prompt_cache_miss::Reason::None,
        gone: crate::why::Reason::Evicted,
    };
    s.entries.push(entry);
    s.index_add(id);
    crate::prompt_cache_policy::link(s, id);
    s.held += charged;
    Ok(Some(id))
}

/// Room in `s` for a read state of `bytes` at `at` without evicting.
///
/// Upstream: `rows_read.zig:181  pub fn ready`.
pub fn ready<F: Snapshots>(
    s: &mut crate::prompt_cache::Store<F>,
    at: u32,
    bytes: u64,
) -> bool {
    if s.held > s.budget || s.entries.len() >= s.most {
        return false;
    }
    // a pool without trim reads into spare storage that takes the state, as
    // a keep would
    if !s.family.has_trim() && s.family.has_reuses() && s.family.reuses(at) {
        return true;
    }
    let room = s.budget.saturating_sub(s.held);
    let spare = s.spare();
    spare <= room && bytes <= room.saturating_sub(spare)
}

/// Where `prompt`'s next request would resume, read on the engine thread.
///
/// Upstream: `rows_read.zig:202  pub fn resumable`.
pub fn resumable<F: Snapshots>(
    s: &mut crate::prompt_cache::Store<F>,
    prompt: &[u32],
    starts: &[u32],
    spans: &[crate::cache_modes::Span],
) -> Resume {
    let mut out = Resume {
        tokens: prompt.len() as u32,
        ..Resume::default()
    };
    let have = s.find(prompt, starts, spans);
    if let Some(id) = have
        && let Some(e) = s.entries.iter().find(|e| e.id == id)
    {
        out.ram = e.at;
    }
    out.from = if out.ram > 0 {
        ResumeFrom::Ram
    } else {
        ResumeFrom::None
    };
    if s.disk.is_none() {
        return finish_resume(s, out);
    }
    let chosen = crate::rows_select::choose(s, prompt, starts, spans, have);
    if let Some(i) = chosen.disk {
        let st = &s.disk.as_ref().expect("disk").states[i];
        out.disk = st.at;
        out.disk_bytes = st.own.saturating_add(st.rows);
    }
    if chosen.restore.is_some() {
        out.from = ResumeFrom::Disk;
        out.seconds = chosen.read_seconds;
    }
    finish_resume(s, out)
}

fn finish_resume<F: Snapshots>(
    s: &crate::prompt_cache::Store<F>,
    x: Resume,
) -> Resume {
    let mut out = x;
    let start = if out.from == ResumeFrom::Disk {
        out.disk
    } else {
        out.ram
    };
    let rate = s.disk.as_ref().map_or(0.0, |r| r.prefill_rate);
    if crate::rows_select::known_rate(rate) {
        let total = out.seconds + (out.tokens.saturating_sub(start)) as f64 / rate;
        if total.is_finite() {
            out.seconds = total;
        }
    }
    out
}

/// How much of a prompt the server resumes, and from where, with the
/// estimated wait for the rest.
///
/// Upstream: `rows_read.zig:192  pub const Resume`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resume {
    pub tokens: u32,
    pub ram: u32,
    pub disk: u32,
    pub disk_bytes: u64,
    pub from: ResumeFrom,
    pub seconds: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResumeFrom {
    Ram,
    Disk,
    #[default]
    None,
}

impl Default for Resume {
    fn default() -> Resume {
        Resume {
            tokens: 0,
            ram: 0,
            disk: 0,
            disk_bytes: 0,
            from: ResumeFrom::None,
            seconds: 0.0,
        }
    }
}

/// Times a read took, in milliseconds: the last, the smoothed and the
/// histogram, and the wall time it landed.
fn note_read_latency(r: &mut Rows, ns: i128) {
    if ns <= 0 {
        return;
    }
    let ms = ns as f64 / 1e6;
    r.file_io.read_ms_last = ms;
    r.file_io.read_ms_ema = if r.file_io.read_ms_ema == 0.0 {
        ms
    } else {
        0.8 * r.file_io.read_ms_ema + 0.2 * ms
    };
    r.file_io.read_lat.observe(ms);
    r.file_io.last_read_ms = rows_io::wall_ms();
}

#[cfg(test)]
mod store_tests {
    use super::*;
    use crate::prompt_cache::{Rules, StoreError};
    use crate::rows_store::{Options, RowsImage};
    use std::ffi::c_void;

    struct Img(std::cell::RefCell<Vec<u8>>);

    struct FakeImage {
        parts: Vec<rows_image::Part>,
    }

    impl Snapshots for FakeImage {
        fn bytes(&self, _at: u32) -> u64 {
            100
        }
        fn save(&mut self, _owner: *mut c_void, _at: u32) -> Result<Saved, StoreError> {
            let n = rows_image::image_bytes(&self.parts) as usize;
            let v: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
            Ok(Box::new(Img(std::cell::RefCell::new(v))))
        }
        fn restore(&mut self, _owner: *mut c_void, _saved: &Saved) -> Result<(), StoreError> {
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
        fn gather(&mut self, saved: &Saved, ranges: &[Range], out: &mut [u8]) -> Result<(), Error> {
            let img = saved.downcast_ref::<Img>().ok_or(Error::RowsWrite)?;
            let bytes = img.0.borrow();
            let mut o = 0usize;
            for r in ranges {
                let len = r.len as usize;
                let off = r.off as usize;
                out[o..o + len].copy_from_slice(&bytes[off..off + len]);
                o += len;
            }
            Ok(())
        }
        fn blank(&mut self, _at: u32) -> Result<Saved, Error> {
            let n = rows_image::image_bytes(&self.parts) as usize;
            Ok(Box::new(Img(std::cell::RefCell::new(vec![0u8; n]))))
        }
        fn scatter(&mut self, saved: &Saved, ranges: &[Range], input: &[u8]) -> Result<(), Error> {
            let img = saved.downcast_ref::<Img>().ok_or(Error::RowsWrite)?;
            let mut bytes = img.0.borrow_mut();
            let mut i = 0usize;
            for r in ranges {
                let len = r.len as usize;
                let off = r.off as usize;
                bytes[off..off + len].copy_from_slice(&input[i..i + len]);
                i += len;
            }
            Ok(())
        }
    }

    /// The port-added walk attaches rows to a prompt-cache store, keeps a
    /// state, writes it to disk, removes the RAM entry, recalls it from disk
    /// and begins a pass that restores it at its position.
    #[test]
    fn attach_keep_write_remove_recall_and_begin() {
        let root = std::env::temp_dir().join(format!("tf-store-rows-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let at = 512u32;
        let fake = FakeImage {
            parts: vec![rows_image::Part {
                bytes: at as u64 * 8,
                row: 8,
                per: 1,
                window: 0,
            }],
        };
        let rules = Rules { lookahead: 0, min_prompt: 0, min_gap: 1, ..Rules::default() };
        let mut store: crate::prompt_cache::Store<FakeImage> =
            crate::prompt_cache::Store::new(fake, rules, 1 << 20);
        let opts = Options {
            root: root.to_str().unwrap().to_string(),
            identity: 7,
            cap: 1 << 30,
            floor: 0,
            daily: 1 << 40,
            sync_writes: true,
            staging_bytes: 2 << 20,
            slots: Some(4),
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..Options::default()
        };
        crate::rows_store::attach(&mut store, opts).unwrap();
        assert!(store.disk.is_some());
        assert_eq!(store.most, 4);
        let tokens: Vec<u32> = (0..520).collect();
        assert!(store.keep(&tokens, at, std::ptr::null_mut(), &[], &[]));
        assert_eq!(store.entries.len(), 1);
        assert_eq!(store.disk.as_ref().unwrap().queue.len(), 1);
        let mut steps = 0;
        while store.rows_step(40_000_000) {
            steps += 1;
            assert!(steps < 20);
        }
        assert_eq!(store.disk.as_ref().unwrap().states.len(), 1);
        assert_eq!(store.disk.as_ref().unwrap().counts.writes, 1);
        store.remove(0);
        assert!(store.entries.is_empty());
        assert_eq!(store.disk.as_ref().unwrap().states.len(), 1);
        let status = resumable(&mut store, &tokens, &[], &[]);
        assert_eq!(status.from, ResumeFrom::Disk);
        assert_eq!(status.disk, at);
        let got = recall(&mut store, &tokens, 520, &[], &[], None);
        assert!(got.is_some());
        assert_eq!(store.entries.len(), 1);
        assert_eq!(store.entries[0].at, at);
        assert_eq!(store.disk.as_ref().unwrap().counts.reads, 1);
        let plan = store.begin(&tokens, 520, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(plan.from, at);
        drop(store);
        let _ = std::fs::remove_dir_all(&root);
    }
}

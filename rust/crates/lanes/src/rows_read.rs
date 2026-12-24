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
    let saved = {
        let Some(h) = family.rows_image() else {
            return Err(Error::RowsUnsupported);
        };
        h.blank(s.at)?
    };
    let mut bytes: u64 = 0;
    let result = (|| -> Result<(), Error> {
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
        Ok(())
    })();
    if let Err(err) = result {
        family.drop_saved(saved);
        return Err(err);
    }
    let ns = rows_io::now_ns() - t0;
    if ns > 0 && bytes > 64 << 20 {
        r.read_rate = 0.5 * r.read_rate
            + 0.5 * (bytes as f64) / (ns as f64 / 1e9);
    }
    note_read_latency(r, ns);
    r.counts.read += bytes;
    r.counts.reads += 1;
    r.touch(i);
    note(format_args!(
        "imprint: read {} tokens from disk ({} MiB in {:.0} ms)",
        s.at,
        bytes >> 20,
        ns as f64 / 1e6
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
    if let Some(cached_len) = r.read_cache.get(name, kind).map(|c| c.len()) {
        if cached_len != n as usize {
            return Err(bad(r, family, name, ext, Error::RowsRead));
        }
        let scattered = {
            let cached = r.read_cache.get(name, kind).expect("cached");
            scatter(family, saved, ranges, cached)
        };
        if let Err(err) = scattered {
            return Err(bad(r, family, name, ext, err));
        }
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
            Err(e) => return Err(Error::from(e)),
        };
        scatter(family, saved, ranges, got)?;
        r.read_cache.remember(name, kind, got);
        Ok(o.trailer.payload + o.trailer.meta
            + std::mem::size_of::<rows_file::Trailer>() as u64)
    })();
    r.stage = stage;
    res.map_err(|e| bad(r, family, name, ext, e))
}

fn scatter<F: Snapshots>(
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

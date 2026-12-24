//! A model folder's original files, cloned once before --slide first teaches
//! it, and put back by `slide rollback`.
//!
//! Port of `zig/src/core/originals.zig` (524 lines). The allocator and `Io`
//! parameters are gone (Rust `std::fs`/`Path` do the filesystem work, and
//! `Instant` the timing); the snapshot, manifest, rollback, fact-graph and
//! hold semantics and their message text are upstream's. It lives in the
//! lanes crate because upstream imports `lanes.learned_disk.available`, while
//! the directory lease comes from `tensorfold_core::folder_lock`.

use crate::learned_disk;
use crate::originals_files as files;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::Path;
use std::time::Instant;

/// The snapshot's folder inside the model's: loaders read only the model
/// folder's own files, so none reads it. Upstream: `folder_name`
/// (originals.zig:10).
pub const FOLDER_NAME: &str = ".tensorfold-original";
/// A snapshot being made; the next attempt starts it again. Upstream:
/// `partial_name` (originals.zig:11).
const PARTIAL_NAME: &str = ".tensorfold-original.partial";
/// `shasum -a 256 -c SHA256SUMS` inside the snapshot checks it by hand.
/// Upstream: `manifest_name` (originals.zig:12).
const MANIFEST_NAME: &str = "SHA256SUMS";
/// The fact graph files --slide servers kept for the folder, one absolute
/// path a line. Upstream: `graphs_name` (originals.zig:13).
const GRAPHS_NAME: &str = "graphs";
/// Beside a fact graph: the folders that learned from it, one absolute path a
/// line; a snapshot's own list can lie. Upstream: `taught_suffix`
/// (originals.zig:15).
pub const TAUGHT_SUFFIX: &str = ".folders";
/// A file being put back, renamed over its name once whole. Upstream:
/// `put_back_suffix` (originals.zig:16).
const PUT_BACK_SUFFIX: &str = ".tensorfold-rollback";

/// Why an originals operation failed, keeping upstream's error names.
#[derive(Debug)]
pub enum Error {
    /// The folder is held by another lease (a server or a rollback).
    Busy,
    /// The folder cannot be opened or locked at all.
    Unlockable,
    CloneFailed,
    ReadFailed,
    WriteFailed,
    RenameFailed,
    ShardWrite,
    /// The snapshot folder could not be made or published.
    SnapshotFolder,
    /// The folder has no config.json or safetensors files to keep.
    NothingToKeep,
    /// The snapshot or manifest does not match / is unreadable.
    Damaged,
    /// A kept copy did not match its original.
    Mismatch,
    /// Copying the files would not fit in the file system's free space.
    NoSpace,
    /// A lesson file or fact graph could not be removed.
    RemoveFailed,
    /// Put-back files did not match the snapshot.
    NotRestored,
    /// There is no snapshot to roll back to.
    NoSnapshot,
    /// A path that should be the snapshot folder is something else.
    NotASnapshot,
    /// An OS error from an operation upstream propagates as `std.fs`'s error.
    Io(io::Error),
}

impl Error {
    /// The Zig error tag's name, as upstream logs and messages print it.
    pub fn name(&self) -> &'static str {
        match self {
            Error::Busy => "Busy",
            Error::Unlockable => "Unlockable",
            Error::CloneFailed => "CloneFailed",
            Error::ReadFailed => "ReadFailed",
            Error::WriteFailed => "WriteFailed",
            Error::RenameFailed => "RenameFailed",
            Error::ShardWrite => "ShardWrite",
            Error::SnapshotFolder => "SnapshotFolder",
            Error::NothingToKeep => "NothingToKeep",
            Error::Damaged => "Damaged",
            Error::Mismatch => "Mismatch",
            Error::NoSpace => "NoSpace",
            Error::RemoveFailed => "RemoveFailed",
            Error::NotRestored => "NotRestored",
            Error::NoSnapshot => "NoSnapshot",
            Error::NotASnapshot => "NotASnapshot",
            Error::Io(e) => match e.kind() {
                io::ErrorKind::NotFound => "FileNotFound",
                io::ErrorKind::PermissionDenied => "AccessDenied",
                io::ErrorKind::AlreadyExists => "PathAlreadyExists",
                io::ErrorKind::IsADirectory => "IsDir",
                io::ErrorKind::NotADirectory => "NotDir",
                io::ErrorKind::DirectoryNotEmpty => "DirNotEmpty",
                io::ErrorKind::InvalidInput => "InvalidArgument",
                _ => "Unexpected",
            },
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Error {
        Error::Io(e)
    }
}

/// A file a lesson may write: a safetensors file, the shard index or
/// config.json. Upstream: `learnable` (originals.zig:19).
pub fn learnable(name: &str) -> bool {
    if name.ends_with(".safetensors") {
        return true;
    }
    name == "model.safetensors.index.json" || name == "config.json"
}

/// How files are kept: clones where the file system makes them (tests turn
/// them off), free space as statvfs reads it. Upstream: `Options`
/// (originals.zig:25). The allocator is gone; callbacks take `&str` paths.
pub type FreeFn = fn(&str) -> Option<u64>;
pub type PathHook = fn(&str);
pub type UnclonedFn = fn(&str) -> bool;

#[derive(Clone, Copy)]
pub struct Options {
    pub clones: bool,
    pub free: FreeFn,
    pub tamper: Option<PathHook>,
    pub uncloned: Option<UnclonedFn>,
    pub checked: bool,
    pub graph_gone: Option<PathHook>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            clones: true,
            free: learned_disk::available,
            tamper: None,
            uncloned: None,
            checked: false,
            graph_gone: None,
        }
    }
}

/// A snapshot made now (`made`) or found (`checked`: hashed now), its files,
/// bytes, clones and seconds; `taught` too. Upstream: `Kept`
/// (originals.zig:35).
#[derive(Clone, Copy, Debug, Default)]
pub struct Kept {
    pub made: bool,
    pub checked: bool,
    pub files: usize,
    pub bytes: u64,
    pub cloned: usize,
    pub seconds: f64,
    /// Lessons reached the folder before its snapshot, which keeps them.
    pub taught: bool,
}

/// A rollback: the files put back (bytes, clones), the lesson files and fact
/// graphs it removed, and its seconds. Upstream: `Restored`
/// (originals.zig:46).
#[derive(Debug, Default)]
pub struct Restored {
    pub files: usize,
    pub bytes: u64,
    pub cloned: usize,
    pub removed: Vec<String>,
    /// Fact graphs removed; `err` is why the folders file beside one stayed.
    pub graphs: Vec<Graph>,
    /// Fact graphs the snapshot lists that stayed: nothing beside them names
    /// this folder, or (`err`) it was unreadable.
    pub left: Vec<Graph>,
    pub seconds: f64,
}

/// A fact graph a rollback removed or left, and the error from the folders
/// file beside it. Upstream: `Graph` (originals.zig:59).
#[derive(Debug)]
pub struct Graph {
    pub path: String,
    pub err: Option<Error>,
}

/// A process's hold on a model folder, gone when it is released or the
/// process ends. Upstream: `Hold` (originals.zig:62).
pub use tensorfold_core::folder_lock::Lease as Hold;

/// Hold a folder as a reader (`exclusive == false`) or writer; upstream:
/// `hold` (originals.zig:65) over `folder_lock.hold`.
///
/// # Errors
/// [`Error::Busy`] when held the other way, [`Error::Unlockable`] when it
/// cannot be opened or locked.
pub fn hold(dir: &str, exclusive: bool) -> Result<Hold, Error> {
    tensorfold_core::folder_lock::hold(Path::new(dir), exclusive).map_err(|e| match e {
        tensorfold_core::folder_lock::Error::Busy => Error::Busy,
        tensorfold_core::folder_lock::Error::Unlockable => Error::Unlockable,
    })
}

fn busy_teach(dir: &str) -> String {
    format!(
        "--slide rewrites the files in {dir}, and another TensorFold process has that folder open: stop it, or teach a copy"
    )
}

fn busy_serve(dir: &str) -> String {
    format!(
        "{dir} is held by a --slide server or a `tensorfold slide rollback`, either of which may be rewriting its files: stop that server or let the rollback finish, then serve it"
    )
}

fn unlocked_teach(dir: &str) -> String {
    format!(
        "{dir} cannot be locked, so a rollback could rewrite it while --slide teaches it: teach a copy on a disk that locks (APFS, ext4, Btrfs, XFS)"
    )
}

fn rollback_busy(dir: &str) -> String {
    format!("a TensorFold server or another rollback has {dir} open: stop it, then roll back")
}

fn unlocked_serve(dir: &str) -> String {
    format!(
        "note: {dir} cannot be locked, so `tensorfold slide rollback` cannot tell that this server has it open"
    )
}

/// A server's hold (exclusive to teach the folder); None: it serves unheld,
/// `why` the line to log; else refused, `why`. Upstream: `serving`
/// (originals.zig:68).
///
/// # Errors
/// [`Error::Busy`] or [`Error::Unlockable`] when `teach`, with `why` set to
/// upstream's refusal line.
pub fn serving(dir: &str, teach: bool, why: &mut String) -> Result<Option<Hold>, Error> {
    match hold(dir, teach) {
        Ok(h) => Ok(Some(h)),
        Err(e) => match e {
            Error::Busy => {
                *why = if teach {
                    busy_teach(dir)
                } else {
                    busy_serve(dir)
                };
                Err(Error::Busy)
            }
            Error::Unlockable => {
                *why = if teach {
                    unlocked_teach(dir)
                } else {
                    unlocked_serve(dir)
                };
                if teach {
                    Err(Error::Unlockable)
                } else {
                    Ok(None)
                }
            }
            other => Err(other),
        },
    }
}

/// The folder's snapshot: made from its learnable files the first time and
/// checked against its manifest, else reused. Upstream: `keep`
/// (originals.zig:95).
///
/// # Errors
/// Any [`Error`] from making or checking the snapshot, with `why` set when it
/// was empty.
pub fn keep(
    dir: &str,
    graph: Option<&str>,
    o: &Options,
    why: &mut String,
) -> Result<Kept, Error> {
    keep_files(dir, graph, o, why).inspect_err(|e| {
        if why.is_empty() {
            *why = format!(
                "{dir}'s original files could not be kept ({}), so nothing was taught",
                e.name()
            );
        }
    })
}

/// Upstream: `keepFiles` (originals.zig:103).
fn keep_files(
    dir: &str,
    graph: Option<&str>,
    o: &Options,
    why: &mut String,
) -> Result<Kept, Error> {
    let t0 = Instant::now();
    let snap = join(dir, FOLDER_NAME);
    if is_dir(&snap)? {
        let entries = read_manifest(&snap, why)?;
        if let Some(name) = unmatched(&snap, &entries, o.checked)? {
            *why = format!(
                "{snap}/{name} is missing or does not match its line in {MANIFEST_NAME}, so the way back is broken: move that folder aside to keep {dir} as it is now, then teach again"
            );
            return Err(Error::Damaged);
        }
        if let Some(g) = graph {
            note_graph(&snap, g, dir)?;
        }
        let mut out = Kept {
            checked: !o.checked,
            files: entries.len(),
            ..Kept::default()
        };
        for e in &entries {
            out.bytes += fs::metadata(join(&snap, &e.name))?.len();
        }
        out.seconds = t0.elapsed().as_secs_f64();
        return Ok(out);
    }
    let part = join(dir, PARTIAL_NAME);
    let _ = fs::remove_dir_all(&part);
    mkdir_0755(&part)?;
    let result = keep_partial(&part, &snap, dir, graph, o, why, t0);
    if result.is_err() {
        let _ = fs::remove_dir_all(&part);
    }
    result
}

/// The snapshot is being built in `part`: names, clones/copies, manifest,
/// graph note, then the folder rename. Upstream: `keepFiles`' body after
/// mkdir (originals.zig:124-169).
fn keep_partial(
    part: &str,
    snap: &str,
    dir: &str,
    graph: Option<&str>,
    o: &Options,
    why: &mut String,
    t0: Instant,
) -> Result<Kept, Error> {
    let names = learnables(dir)?;
    if names.is_empty() {
        *why = format!(
            "{dir} has no config.json or safetensors files to keep, so nothing was taught"
        );
        return Err(Error::NothingToKeep);
    }
    let mut out = Kept {
        made: true,
        files: names.len(),
        taught: taught_before(dir, &names),
        ..Kept::default()
    };
    let mut jobs = Vec::with_capacity(names.len());
    let mut copies: u64 = 0;
    let mut largest: u64 = 0;
    for name in &names {
        let src = join(dir, name);
        let dst = join(part, name);
        let size = fs::metadata(&src)?.len();
        out.bytes += size;
        let copy = !clone_if(o, &src, &dst)?;
        if !copy {
            out.cloned += 1;
        } else {
            copies += size;
            largest = largest.max(size);
        }
        jobs.push(Job {
            src,
            dst,
            copy,
            orig: [0u8; 32],
            kept: [0u8; 32],
            failed: None,
        });
    }
    if copies > 0 {
        room(o, part, copies + largest, dir, TEACH_FIX, why)?;
    }
    run_jobs(&mut jobs, o.tamper);
    for (name, j) in names.iter().zip(jobs.iter_mut()) {
        if let Some(e) = j.failed.take() {
            *why = format!(
                "{name} could not be kept ({}), so nothing was taught",
                e.name()
            );
            return Err(e);
        }
        if j.orig != j.kept {
            *why = format!(
                "the copy of {name} kept in {snap} does not match the original, so it was removed and nothing was taught"
            );
            return Err(Error::Mismatch);
        }
    }
    let mut text = String::new();
    for (name, j) in names.iter().zip(jobs.iter()) {
        text.push_str(&format!("{}  {name}\n", hex(&j.orig)));
    }
    files::write_whole(Path::new(&join(part, MANIFEST_NAME)), text.as_bytes())?;
    if let Some(g) = graph {
        note_graph(part, g, dir)?;
    }
    files::rename(Path::new(part), Path::new(snap)).map_err(|_| Error::SnapshotFolder)?;
    files::sync_dir(Path::new(dir));
    out.seconds = t0.elapsed().as_secs_f64();
    Ok(out)
}

/// The folder put back as its snapshot holds it, byte for byte, with what
/// lessons added removed; refused while held. Upstream: `rollback`
/// (originals.zig:173).
///
/// # Errors
/// Any [`Error`] from putting the folder back, with `why` set when it was
/// empty.
pub fn rollback(dir: &str, o: &Options, why: &mut String) -> Result<Restored, Error> {
    rollback_files(dir, o, why).inspect_err(|e| {
        if why.is_empty() {
            *why = format!(
                "{dir} could not be rolled back ({}): fix that, then roll back again",
                e.name()
            );
        }
    })
}

/// Upstream: `rollbackFiles` (originals.zig:181).
fn rollback_files(dir: &str, o: &Options, why: &mut String) -> Result<Restored, Error> {
    let t0 = Instant::now();
    let h = hold(dir, true).map_err(|e| {
        *why = match e {
            Error::Busy => rollback_busy(dir),
            _ => format!("{dir} cannot be opened and locked ({})", e.name()),
        };
        e
    })?;
    let out = rollback_held(dir, o, why, t0);
    h.release();
    out
}

fn rollback_held(
    dir: &str,
    o: &Options,
    why: &mut String,
    t0: Instant,
) -> Result<Restored, Error> {
    let snap = join(dir, FOLDER_NAME);
    if !is_dir(&snap)? {
        *why = format!(
            "{dir} has no {FOLDER_NAME} snapshot (--slide makes one before a folder's first lesson), so there is nothing to roll back to"
        );
        return Err(Error::NoSnapshot);
    }
    let entries = read_manifest(&snap, why)?;
    if let Some(name) = unmatched(&snap, &entries, false)? {
        *why = format!(
            "{snap}/{name} does not match its line in {MANIFEST_NAME}, so {dir} was left as it is"
        );
        return Err(Error::Damaged);
    }
    let mut out = Restored {
        files: entries.len(),
        ..Restored::default()
    };
    let mut backs = Vec::with_capacity(entries.len());
    for e in &entries {
        let tmp = format!("{dir}/{}{PUT_BACK_SUFFIX}", e.name);
        let src = join(&snap, &e.name);
        let live = join(dir, &e.name);
        let size = fs::metadata(&src)?.len();
        out.bytes += size;
        backs.push(Back {
            src,
            tmp,
            live,
            size,
            cloned: false,
        });
    }
    // Nothing is put back before every clone is made and the copies fit; a
    // stop at any point leaves no temp behind (upstream's errdefer).
    let prepared = (|| -> Result<(), Error> {
        let mut largest: u64 = 0;
        for b in &mut backs {
            let _ = fs::remove_file(&b.tmp); // an interrupted rollback's
            b.cloned = clone_if(o, &b.src, &b.tmp)?;
            if b.cloned {
                out.cloned += 1;
            } else {
                largest = largest.max(b.size);
            }
        }
        if out.cloned < backs.len() {
            room(o, dir, largest, dir, ROLLBACK_FIX, why)?;
        }
        for (e, b) in entries.iter().zip(backs.iter()) {
            if !b.cloned
                && files::copy_hashed(Path::new(&b.src), Path::new(&b.tmp))?
                    != e.digest
            {
                *why = format!("{} changed while it was copied back: roll back again", b.src);
                return Err(Error::Damaged);
            }
            files::rename(Path::new(&b.tmp), Path::new(&b.live))?;
        }
        Ok(())
    })();
    if let Err(e) = prepared {
        for b in &backs {
            let _ = fs::remove_file(&b.tmp);
        }
        return Err(e);
    }
    files::sync_dir(Path::new(dir));
    if let Some(t) = o.tamper {
        for b in &backs {
            t(&b.live);
        }
    }
    if let Some(name) = unmatched(dir, &entries, false)? {
        *why = format!(
            "{name} in {dir} does not match the snapshot after it was put back: roll back again"
        );
        return Err(Error::NotRestored);
    }
    out.removed = remove_added(dir, &entries)?;
    remove_graphs(&snap, dir, o, &mut out)?;
    files::sync_dir(Path::new(dir));
    out.seconds = t0.elapsed().as_secs_f64();
    Ok(out)
}

/// One file put back: its kept copy, the temp beside it (a clone, else a
/// checked copy) and the name it is renamed to. Upstream: `Back`
/// (originals.zig:245).
struct Back {
    src: String,
    tmp: String,
    live: String,
    size: u64,
    cloned: bool,
}

/// A clone of `src` at the new path `dst` where the options and the file
/// system allow one, else false. Upstream: `cloneIf` (originals.zig:248).
fn clone_if(o: &Options, src: &str, dst: &str) -> Result<bool, Error> {
    if !o.clones {
        return Ok(false);
    }
    if let Some(refuses) = o.uncloned
        && refuses(src)
    {
        return Ok(false);
    }
    files::clone(Path::new(src), Path::new(dst))
}

/// The first of `entries` missing from `at` or (unless `named_only`) not its
/// SHA-256 there, else None. Upstream: `unmatched` (originals.zig:255).
///
/// The port hashes the files one after another rather than on upstream's
/// eight-thread pool; the result order and checks are identical.
fn unmatched(
    at: &str,
    entries: &[Entry],
    named_only: bool,
) -> Result<Option<String>, Error> {
    if named_only {
        for e in entries {
            if fs::metadata(join(at, &e.name)).is_err() {
                return Ok(Some(e.name.clone()));
            }
        }
        return Ok(None);
    }
    for e in entries {
        let digest = match files::hash_file(Path::new(&join(at, &e.name))) {
            Ok(d) => d,
            Err(_) => return Ok(Some(e.name.clone())),
        };
        if digest != e.digest {
            return Ok(Some(e.name.clone()));
        }
    }
    Ok(None)
}

/// One file's hashing, and its keeping: `src` hashed (copied to `dst` first
/// when `copy`), then the kept `dst` hashed. Upstream: `Job`
/// (originals.zig:268).
struct Job {
    src: String,
    dst: String,
    copy: bool,
    orig: [u8; 32],
    kept: [u8; 32],
    failed: Option<Error>,
}

fn run_jobs(jobs: &mut [Job], tamper: Option<PathHook>) {
    for j in jobs {
        let orig = if j.copy {
            files::copy_hashed(Path::new(&j.src), Path::new(&j.dst))
        } else {
            files::hash_file(Path::new(&j.src))
        };
        match orig {
            Ok(d) => j.orig = d,
            Err(e) => {
                j.failed = Some(e);
                continue;
            }
        }
        if let Some(t) = tamper {
            t(&j.dst);
        }
        match files::hash_file(Path::new(&j.dst)) {
            Ok(d) => j.kept = d,
            Err(e) => j.failed = Some(e),
        }
    }
}

/// A kept file's name and SHA-256, as the snapshot's manifest lists it.
/// Upstream: `Entry` (originals.zig:315).
struct Entry {
    name: String,
    digest: [u8; 32],
}

/// The snapshot's manifest; a missing or malformed one, or a name no snapshot
/// keeps, is Damaged. Upstream: `readManifest` (originals.zig:318).
fn read_manifest(snap: &str, why: &mut String) -> Result<Vec<Entry>, Error> {
    let result = (|| -> Result<Vec<Entry>, Error> {
        let at = join(snap, MANIFEST_NAME);
        let text = read_file_limited(Path::new(&at), 1 << 20).map_err(|_| Error::Damaged)?;
        let mut out = Vec::new();
        for line in text.split(|b| *b == b'\n') {
            if line.is_empty() {
                continue;
            }
            if line.len() <= 66 || &line[64..66] != b"  " {
                return Err(Error::Damaged);
            }
            let mut digest = [0u8; 32];
            if !decode_hex(&line[..64], &mut digest) {
                return Err(Error::Damaged);
            }
            let name = std::str::from_utf8(&line[66..]).map_err(|_| Error::Damaged)?;
            let plain = !name.starts_with('.') && !name.contains('/') && !name.contains('\\');
            if !plain || !learnable(name) {
                return Err(Error::Damaged);
            }
            out.push(Entry {
                name: name.to_string(),
                digest,
            });
        }
        if out.is_empty() {
            return Err(Error::Damaged);
        }
        Ok(out)
    })();
    if result.is_err() && why.is_empty() {
        *why = format!(
            "{snap} has no readable {MANIFEST_NAME}, so the way back is broken: move that folder aside, then teach again"
        );
    }
    result
}

/// The folder's learnable regular files, in name order. Upstream:
/// `learnables` (originals.zig:341).
fn learnables(dir: &str) -> Result<Vec<String>, Error> {
    let mut names = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !learnable(&name) || name.starts_with('.') {
            continue;
        }
        let st = fs::symlink_metadata(entry.path())?;
        if !st.file_type().is_file() {
            continue;
        }
        names.push(name);
    }
    names.sort();
    Ok(names)
}

/// Whether lessons reached the folder before its snapshot: config.json names
/// learned neurons, or a lesson file exists. Upstream: `taughtBefore`
/// (originals.zig:360).
fn taught_before(dir: &str, names: &[String]) -> bool {
    if names.iter().any(|n| n.starts_with("living-weights")) {
        return true;
    }
    let at = join(dir, "config.json");
    let Ok(config) = read_file_limited(Path::new(&at), 1 << 24) else {
        return false;
    };
    const NEEDLE: &[u8] = b"\"tensorfold_learned_neurons\"";
    config.windows(NEEDLE.len()).any(|w| w == NEEDLE)
}

/// What only TensorFold writes in the folder and the snapshot does not list
/// (`added`); every other file stays. Upstream: `removeAdded`
/// (originals.zig:368).
fn remove_added(dir: &str, entries: &[Entry]) -> Result<Vec<String>, Error> {
    let mut gone = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if name.starts_with('.') || !added(&name, entries) {
            continue;
        }
        let st = fs::symlink_metadata(entry.path())?;
        if st.file_type().is_dir() {
            continue;
        }
        gone.push(name);
    }
    for name in &gone {
        if fs::remove_file(join(dir, name)).is_err() {
            return Err(Error::RemoveFailed);
        }
    }
    Ok(gone)
}

/// A lesson's file (living.zig), a write cut short (shard_edit's `NAME.tmp`)
/// or a put-back temp, none of them listed. Upstream: `added`
/// (originals.zig:383).
fn added(name: &str, entries: &[Entry]) -> bool {
    if listed(name, entries) {
        return false;
    }
    if lesson_file(name) {
        return true;
    }
    if let Some(of) = name.strip_suffix(".tmp") {
        return listed(of, entries) || lesson_file(of);
    }
    if let Some(of) = name.strip_suffix(PUT_BACK_SUFFIX) {
        return listed(of, entries);
    }
    false
}

fn listed(name: &str, entries: &[Entry]) -> bool {
    entries.iter().any(|e| e.name == name)
}

/// The names living.zig gives lessons: `living-weights-<digits>.safetensors`,
/// and every lesson in one older file. Upstream: `lessonFile`
/// (originals.zig:399).
fn lesson_file(name: &str) -> bool {
    if name == "living-weights.safetensors" {
        return true;
    }
    const HEAD: &str = "living-weights-";
    const TAIL: &str = ".safetensors";
    let bytes = name.as_bytes();
    if bytes.len() <= HEAD.len() + TAIL.len()
        || !name.starts_with(HEAD)
        || !name.ends_with(TAIL)
    {
        return false;
    }
    bytes[HEAD.len()..bytes.len() - TAIL.len()]
        .iter()
        .all(u8::is_ascii_digit)
}

/// The fact graphs the snapshot lists, removed where they still read as one
/// and their own folders file names `dir`. Upstream: `removeGraphs`
/// (originals.zig:411).
fn remove_graphs(
    snap: &str,
    dir: &str,
    o: &Options,
    out: &mut Restored,
) -> Result<(), Error> {
    let at = join(snap, GRAPHS_NAME);
    let list = match read_file_limited(Path::new(&at), 1 << 20) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(Error::Io(e)),
    };
    let list = String::from_utf8_lossy(&list);
    let home = real_path(dir)?;
    let mut gone = Vec::new();
    let mut left = Vec::new();
    for path in list.split('\n') {
        if !Path::new(path).is_absolute() {
            continue;
        }
        let Ok(text) = read_file_limited(Path::new(path), 1 << 26) else {
            continue;
        };
        let Ok(v) = serde_json::from_slice::<Value>(&text) else {
            continue;
        };
        let Some(obj) = v.as_object() else {
            continue;
        };
        if !obj.contains_key("facts") || !obj.contains_key("next") {
            continue;
        }
        // The snapshot's list sits in the folder, which a copied repository
        // fills: the graph's side decides.
        let taught = format!("{path}{TAUGHT_SUFFIX}");
        // The files are back already: a folders file that cannot be read
        // names no folder, and the graph stays.
        let folders = match line_list(&taught) {
            Ok(f) => f,
            Err(e) => {
                left.push(Graph {
                    path: path.to_string(),
                    err: Some(e),
                });
                continue;
            }
        };
        if !in_lines(&home, &folders) {
            left.push(Graph {
                path: path.to_string(),
                err: None,
            });
            continue;
        }
        if fs::remove_file(path).is_err() {
            return Err(Error::RemoveFailed);
        }
        if let Some(hook) = o.graph_gone {
            hook(&taught);
        }
        // Its folders go with it, or a graph made later at this path would
        // take them on; one left is only reported.
        let stayed = match fs::remove_file(&taught) {
            Ok(()) => None,
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => Some(Error::Io(e)),
        };
        gone.push(Graph {
            path: path.to_string(),
            err: stayed,
        });
    }
    out.graphs = gone;
    out.left = left;
    Ok(())
}

/// A list file's text, empty when there is none. Upstream: `lineList`
/// (originals.zig:451).
fn line_list(file: &str) -> Result<String, Error> {
    match read_file_limited(Path::new(file), 1 << 20) {
        Ok(b) => Ok(String::from_utf8_lossy(&b).into_owned()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(Error::Io(e)),
    }
}

/// Whether `line` is one of the lines of `list`. Upstream: `inLines`
/// (originals.zig:459).
fn in_lines(line: &str, list: &str) -> bool {
    list.split('\n').any(|l| l == line)
}

/// `graph`, made absolute, listed once in the snapshot's graphs file, and
/// `dir` once in the graph's folders file. Upstream: `noteGraph`
/// (originals.zig:466).
fn note_graph(snap: &str, graph: &str, dir: &str) -> Result<(), Error> {
    let path = if Path::new(graph).is_absolute() {
        graph.to_string()
    } else {
        let here = real_path(".")?;
        format!("{here}/{graph}")
    };
    let file = join(snap, GRAPHS_NAME);
    let old = line_list(&file)?;
    if !in_lines(&path, &old) {
        files::write_whole(Path::new(&file), format!("{old}{path}\n").as_bytes())?;
    }
    let home = real_path(dir)?;
    let taught = format!("{path}{TAUGHT_SUFFIX}");
    let folders = line_list(&taught)?;
    if in_lines(&home, &folders) {
        return Ok(());
    }
    if let Some(parent) = Path::new(&path).parent() {
        fs::create_dir_all(parent)?;
    }
    files::write_whole(
        Path::new(&taught),
        format!("{folders}{home}\n").as_bytes(),
    )?;
    Ok(())
}

const TEACH_FIX: &str = "free some space, or teach a copy on APFS, Btrfs or XFS";
const ROLLBACK_FIX: &str = "free some space, then roll back again";

/// Refused by name unless the file system under `at` has `need` bytes free;
/// `fix` is what the user can do. Upstream: `room` (originals.zig:486).
fn room(
    o: &Options,
    at: &str,
    need: u64,
    dir: &str,
    fix: &str,
    why: &mut String,
) -> Result<(), Error> {
    let free = (o.free)(at);
    if let Some(f) = free
        && f >= need
    {
        return Ok(());
    }
    let have = match free {
        Some(f) => format!("{:.1} GB are", gigabytes(f)),
        None => "its free space cannot be read".to_string(),
    };
    *why = format!(
        "{dir} is on a file system without clones, and copying its original files needs {:.1} GB free where {have}: {fix}",
        gigabytes(need)
    );
    Err(Error::NoSpace)
}

/// Upstream: `isDir` (originals.zig:505).
fn is_dir(path: &str) -> Result<bool, Error> {
    match fs::symlink_metadata(path) {
        Ok(st) => {
            if !st.file_type().is_dir() {
                return Err(Error::NotASnapshot);
            }
            Ok(true)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(Error::Io(e)),
    }
}

fn join(dir: &str, name: &str) -> String {
    format!("{dir}/{name}")
}

fn gigabytes(n: u64) -> f64 {
    n as f64 / 1e9
}

fn hex(digest: &[u8; 32]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn decode_hex(bytes: &[u8], out: &mut [u8; 32]) -> bool {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    }
    for (i, slot) in out.iter_mut().enumerate() {
        let Some(hi) = val(bytes[2 * i]) else {
            return false;
        };
        let Some(lo) = val(bytes[2 * i + 1]) else {
            return false;
        };
        *slot = (hi << 4) | lo;
    }
    true
}

/// A file read with upstream's `.limited` bound: over the bound is an I/O
/// error, and a directory's failed read stays an error.
fn read_file_limited(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let mut buf = Vec::new();
    file.take(limit + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file too long",
        ));
    }
    Ok(buf)
}

/// `realPathFileAlloc` on `dir`: the canonical path as a UTF-8 string.
fn real_path(path: &str) -> Result<String, Error> {
    let real = fs::canonicalize(path)?;
    real.into_os_string().into_string().map_err(|_| {
        Error::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            "non-UTF-8 path",
        ))
    })
}

/// Create `part` with mode 0755 (subject to umask), as upstream's
/// `mkdir(path, 0o755)`; failure is `SnapshotFolder`.
fn mkdir_0755(part: &str) -> Result<(), Error> {
    use std::os::unix::fs::DirBuilderExt;
    fs::DirBuilder::new()
        .mode(0o755)
        .create(part)
        .map_err(|_| Error::SnapshotFolder)
}

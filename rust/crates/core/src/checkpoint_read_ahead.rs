//! Checked load-time readers extending checkpoint_prefetch; uploads and
//! page-release policy stay with the loader.
//!
//! Port of `zig/src/core/checkpoint_read_ahead.zig` (202 lines), the reader
//! half: the pack walk follows.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::checkpoint::Checkpoint;
use crate::checkpoint_prefetch as prefetch;

pub use prefetch::{CHUNK, Keep, Span};

/// No failure recorded yet (checkpoint_read_ahead.zig:10).
const NONE: usize = usize::MAX;

/// The reader's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadLoadPrefetch,
    LoadPrefetchRead,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadLoadPrefetch => "BadLoadPrefetch",
            Error::LoadPrefetchRead => "LoadPrefetchRead",
        })
    }
}

impl std::error::Error for Error {}

impl From<prefetch::Error> for Error {
    fn from(_: prefetch::Error) -> Self {
        Error::BadLoadPrefetch
    }
}

/// This machine's TF_LOAD_PREFETCH readers (checkpoint_read_ahead.zig:12).
///
/// # Errors
/// [`Error::BadLoadPrefetch`] for a bad count.
pub fn readers() -> Result<usize, Error> {
    prefetch::configured().map_err(|_| Error::BadLoadPrefetch)
}

/// New CUDA ports stay opt-in until their checkpoint and topology have device
/// memory/load receipts: none without the variable
/// (checkpoint_read_ahead.zig:20).
///
/// # Errors
/// [`Error::BadLoadPrefetch`] for a word or a count past the limit.
pub fn opt_in_count(value: Option<&str>) -> Result<usize, Error> {
    match value {
        Some(v) => prefetch::reader_count(Some(v)).map_err(|_| Error::BadLoadPrefetch),
        None => Ok(0),
    }
}

/// This process's opt-in reader count (checkpoint_read_ahead.zig:24).
///
/// # Errors
/// [`Error::BadLoadPrefetch`] for a word.
pub fn opt_in_readers() -> Result<usize, Error> {
    match std::env::var_os("TF_LOAD_PREFETCH") {
        Some(v) => v
            .to_str()
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or(Error::BadLoadPrefetch),
        None => Ok(0),
    }
}

/// A read failure: the span's file and why (checkpoint_read_ahead.zig:47).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    pub path: PathBuf,
    pub reason: String,
}

/// The work the readers share (checkpoint_read_ahead.zig:31).
struct Work {
    spans: Vec<Span>,
    next: AtomicUsize,
    bytes: AtomicU64,
    completed: AtomicUsize,
    failed: AtomicUsize,
    reason: Mutex<Option<String>>,
}

impl Work {
    /// The first failure recorded wins.
    fn fail(&self, index: usize, reason: String) {
        if self
            .failed
            .compare_exchange(NONE, index, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            *self.reason.lock().expect("the reason lock") = Some(reason);
        }
    }
}

/// Readers `start` began; every span checked as it is read
/// (checkpoint_read_ahead.zig:48).
#[derive(Default)]
pub struct Reader {
    work: Option<Arc<Work>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Reader {
    fn join(&mut self) {
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }

    /// The first failure, after the readers joined; names live as long as the
    /// reader (checkpoint_read_ahead.zig:59).
    #[must_use]
    pub fn problem(&self) -> Option<Problem> {
        let w = self.work.as_ref()?;
        let index = w.failed.load(Ordering::Relaxed);
        if index == NONE {
            return None;
        }
        Some(Problem {
            path: w.spans[index].path.clone(),
            reason: w
                .reason
                .lock()
                .expect("the reason lock")
                .clone()
                .unwrap_or_default(),
        })
    }

    /// Waits for the readers and gives the bytes read, or the first failure
    /// (checkpoint_read_ahead.zig:64).
    ///
    /// # Errors
    /// [`Error::LoadPrefetchRead`] when a reader failed.
    pub fn check(&mut self) -> Result<u64, Error> {
        self.join();
        if let Some(p) = self.problem() {
            eprintln!("TF_LOAD_PREFETCH: {}: {}", p.path.display(), p.reason);
            return Err(Error::LoadPrefetchRead);
        }
        Ok(self
            .work
            .as_ref()
            .map_or(0, |w| w.bytes.load(Ordering::Relaxed)))
    }
}

/// Starts `count` readers over `spans` (owned from entry): every buffer is
/// allocated before its reader starts (checkpoint_read_ahead.zig:84).
///
/// # Errors
/// [`Error::BadLoadPrefetch`] past the reader limit or when a thread cannot
/// start.
pub fn start(spans: Vec<Span>, count: usize) -> Result<Reader, Error> {
    if count > prefetch::MAX_READERS {
        return Err(Error::BadLoadPrefetch);
    }
    if count == 0 || spans.is_empty() {
        return Ok(Reader::default());
    }
    let work = Arc::new(Work {
        spans,
        next: AtomicUsize::new(0),
        bytes: AtomicU64::new(0),
        completed: AtomicUsize::new(0),
        failed: AtomicUsize::new(NONE),
        reason: Mutex::new(None),
    });
    let mut r = Reader {
        work: Some(Arc::clone(&work)),
        threads: Vec::new(),
    };
    let n = count.min(work.spans.len());
    for _ in 0..n {
        // all scratch is allocated before its reader starts
        let buf = vec![0u8; CHUNK];
        let w = Arc::clone(&work);
        match std::thread::Builder::new().spawn(move || run(&w, buf)) {
            Ok(t) => r.threads.push(t),
            Err(_) => {
                r.join();
                return Err(Error::BadLoadPrefetch);
            }
        }
    }
    Ok(r)
}

/// One reader: pieces off the shared cursor, each file on a descriptor of its
/// own (checkpoint_read_ahead.zig:104).
fn run(w: &Work, mut buf: Vec<u8>) {
    use std::os::unix::fs::FileExt;
    let mut opened: Option<(PathBuf, std::fs::File)> = None;
    loop {
        let index = w.next.fetch_add(1, Ordering::Relaxed);
        if index >= w.spans.len() {
            return;
        }
        let span = &w.spans[index];
        if opened.as_ref().map(|(p, _)| p) != Some(&span.path) {
            match std::fs::File::open(&span.path) {
                Ok(f) => opened = Some((span.path.clone(), f)),
                Err(e) => {
                    w.fail(index, e.to_string());
                    return;
                }
            }
        }
        if span.hi < span.lo || span.hi - span.lo > buf.len() as u64 {
            w.fail(index, "BadLoadPrefetchRange".to_owned());
            return;
        }
        let len = (span.hi - span.lo) as usize;
        let file = &opened.as_ref().expect("opened above").1;
        if let Err(e) = file.read_exact_at(&mut buf[..len], span.lo) {
            w.fail(index, e.to_string());
            return;
        }
        w.bytes.fetch_add(len as u64, Ordering::Relaxed);
        w.completed.fetch_add(1, Ordering::Relaxed);
    }
}

/// A checkpoint's read-ahead: its reader, whose spans own their paths
/// (checkpoint_read_ahead.zig:140 Scope).
#[derive(Default)]
pub struct Scope {
    pub reader: Reader,
}

impl Scope {
    /// # Errors
    /// As [`Reader::check`].
    pub fn check(&mut self) -> Result<u64, Error> {
        self.reader.check()
    }
}

/// The read-ahead of a checkpoint's `prefix` tensors, `count` readers
/// (checkpoint_read_ahead.zig:158).
///
/// # Errors
/// [`Error::BadLoadPrefetch`] for a bad reader count or thread start.
pub fn checkpoint(
    ck: &Checkpoint,
    prefix: &str,
    count: usize,
    keep: Option<&dyn Keep>,
) -> Result<Scope, Error> {
    if count == 0 {
        return Ok(Scope::default());
    }
    let spans = prefetch::cut(ck, prefix, keep);
    Ok(Scope {
        reader: start(spans, count)?,
    })
}

/// One header-only pack entry as the pack read-ahead sees it: a tensor
/// name, its shard index, absolute start and byte count (upstream
/// `pack.zig`'s `Info` fields).
#[derive(Clone, Copy, Debug)]
pub struct PackEntry<'a> {
    pub name: &'a str,
    pub file: u32,
    pub start: u64,
    pub nbytes: u64,
}

/// Reads the span chunks of a header-only pack's `prefix` tensors, `count`
/// readers, without opening whole-shard mappings (upstream `pack`,
/// checkpoint_read_ahead.zig:158).
///
/// Labelled adaptation: the generic Zig `p: anytype` becomes the shard file
/// names plus an iterator of [`PackEntry`] values; spans own their paths.
///
/// # Errors
/// [`Error::BadLoadPrefetch`] for an overflow, a bad reader count or thread
/// start.
pub fn pack<'a, I>(
    dir: &std::path::Path,
    files: &[String],
    entries: I,
    prefix: &str,
    count: usize,
) -> Result<Scope, Error>
where
    I: IntoIterator<Item = PackEntry<'a>>,
{
    if count == 0 {
        return Ok(Scope::default());
    }
    let entries: Vec<PackEntry<'a>> = entries.into_iter().collect();
    let mut spans: Vec<Span> = Vec::new();
    for (i, file) in files.iter().enumerate() {
        let path = dir.join(file);
        for e in &entries {
            if e.file as usize != i || !e.name.starts_with(prefix) || e.nbytes == 0 {
                continue;
            }
            let end = e.start.checked_add(e.nbytes).ok_or(Error::BadLoadPrefetch)?;
            let mut lo = e.start;
            while lo < end {
                let hi = lo + (end - lo).min(CHUNK as u64);
                spans.push(Span {
                    path: path.clone(),
                    lo,
                    hi,
                });
                lo = hi;
            }
        }
    }
    Ok(Scope {
        reader: start(spans, count)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `checkpoint_read_ahead.zig:20`'s opt-in rules.
    #[test]
    fn the_opt_in_count_needs_the_variable() {
        assert_eq!(opt_in_count(None).unwrap(), 0);
        assert_eq!(opt_in_count(Some("0")).unwrap(), 0);
        assert_eq!(opt_in_count(Some("8")).unwrap(), 8);
        assert_eq!(opt_in_count(Some("17")).err(), Some(Error::BadLoadPrefetch));
        assert_eq!(
            opt_in_count(Some("eight")).err(),
            Some(Error::BadLoadPrefetch)
        );
    }

    /// A missing file is a named problem, and the bytes of a real one are counted
    /// (checkpoint_read_ahead.zig:64).
    #[test]
    fn a_missing_file_is_a_named_problem() {
        let dir = std::env::temp_dir().join(format!("tf-ahead-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let data = [5u8; 64];
        let header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[64],\"data_offsets\":[0,64]}}";
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), &file).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let spans = prefetch::cut(&ck, "w", None);
        let mut ok = start(spans, 2).unwrap();
        assert_eq!(ok.check().unwrap(), 64);
        let mut bad = start(
            vec![
                Span {
                    path: dir.join("missing.safetensors"),
                    lo: 0,
                    hi: 8,
                },
                Span {
                    path: dir.join("missing.safetensors"),
                    lo: 8,
                    hi: 16,
                },
            ],
            2,
        )
        .unwrap();
        assert_eq!(bad.check().err(), Some(Error::LoadPrefetchRead));
        assert!(bad.problem().is_some());
        assert_eq!(start(Vec::new(), 17).err(), Some(Error::BadLoadPrefetch));
        drop(ck);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

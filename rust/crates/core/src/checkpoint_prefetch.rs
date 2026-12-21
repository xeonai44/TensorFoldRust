//! Tensors under a name prefix read into the page cache ahead of a loader on
//! the mapping, by threads of their own.
//!
//! Port of `zig/src/core/checkpoint_prefetch.zig` (260 lines), the range half:
//! the reader count and `cut`; `Ahead` and its reader threads follow.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use tensorfold_safetensors::Entry;

use crate::checkpoint::Checkpoint;

/// The bytes of one reader's pread (checkpoint_prefetch.zig:10).
pub const CHUNK: usize = 8 << 20;
pub const MAX_READERS: usize = 16;
/// Readers a layer loader reads each layer ahead with when TF_LOAD_PREFETCH
/// is unset (checkpoint_prefetch.zig:14).
pub const DEFAULT_READERS: usize = 16;

/// The module's refusal, upstream's `BadLoadPrefetch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadLoadPrefetch,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadLoadPrefetch")
    }
}

impl std::error::Error for Error {}

/// TF_LOAD_PREFETCH as a reader count: unset for [`DEFAULT_READERS`], 0 for
/// none (checkpoint_prefetch.zig:17).
///
/// # Errors
/// [`Error::BadLoadPrefetch`] for a word or a count past [`MAX_READERS`].
pub fn reader_count(value: Option<&str>) -> Result<usize, Error> {
    let n = match value {
        None => return Ok(DEFAULT_READERS),
        Some(v) => v.parse::<usize>().map_err(|_| Error::BadLoadPrefetch)?,
    };
    if n <= MAX_READERS {
        Ok(n)
    } else {
        Err(Error::BadLoadPrefetch)
    }
}

/// This process's TF_LOAD_PREFETCH reader count
/// (checkpoint_prefetch.zig:23).
///
/// # Errors
/// [`Error::BadLoadPrefetch`] for a word or a count past [`MAX_READERS`].
pub fn configured() -> Result<usize, Error> {
    match std::env::var_os("TF_LOAD_PREFETCH") {
        Some(v) => reader_count(v.to_str()),
        None => Ok(DEFAULT_READERS),
    }
}

/// A piece of one file (checkpoint_prefetch.zig:28 Span).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Span {
    pub path: PathBuf,
    pub lo: u64,
    pub hi: u64,
}

/// A keep hook's refusal: the whole tensor is read
/// (checkpoint_prefetch.zig:31).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NotKept;

/// The tensor bytes a loader takes, when it takes less than the whole
/// tensor: a family's answer, by name (checkpoint_prefetch.zig:31 Keep).
pub trait Keep {
    /// Appends the file ranges of `name` the loader will read; appending
    /// nothing keeps the whole tensor.
    ///
    /// # Errors
    /// [`NotKept`] to keep the whole tensor.
    fn ranges(
        &self,
        name: &str,
        entry: &Entry,
        at: u64,
        out: &mut Vec<[u64; 2]>,
    ) -> Result<(), NotKept>;
}

/// The work the readers share (checkpoint_prefetch.zig:37).
struct Work {
    spans: Vec<Span>,
    next: AtomicUsize,
    read: AtomicU64,
}

/// Readers `start` began; a reader that fails stops, and the loader faults
/// those bytes in itself (checkpoint_prefetch.zig:45).
#[derive(Default)]
pub struct Ahead {
    work: Option<Arc<Work>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Ahead {
    /// Waits for the readers and frees their work: the bytes they read
    /// (checkpoint_prefetch.zig:50).
    pub fn join(&mut self) -> u64 {
        let Some(w) = self.work.take() else {
            return 0;
        };
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        w.read.load(Ordering::Relaxed)
    }
}

/// `readers` threads over every tensor named `prefix`..., 8 MiB at a time in
/// each file's order (checkpoint_prefetch.zig:65). No-op off Linux.
pub fn start(ck: &Checkpoint, prefix: &str, readers: usize) -> Ahead {
    let mut a = Ahead::default();
    if !cfg!(target_os = "linux") || readers == 0 {
        return a;
    }
    let spans = cut(ck, prefix, None);
    let work = Arc::new(Work {
        spans,
        next: AtomicUsize::new(0),
        read: AtomicU64::new(0),
    });
    let count = readers.min(MAX_READERS).min(work.spans.len());
    for _ in 0..count {
        let w = Arc::clone(&work);
        if let Ok(t) = std::thread::Builder::new().spawn(move || run(&w)) {
            a.threads.push(t);
        }
    }
    a.work = Some(work);
    a
}

/// One reader: pieces off the shared cursor, each file on a descriptor of its
/// own (checkpoint_prefetch.zig:130).
fn run(w: &Work) {
    use std::os::unix::fs::FileExt;
    let mut buf = vec![0u8; CHUNK];
    let mut path: Option<PathBuf> = None;
    let mut file: Option<std::fs::File> = None;
    loop {
        let i = w.next.fetch_add(1, Ordering::Relaxed);
        if i >= w.spans.len() {
            return;
        }
        let s = &w.spans[i];
        if path.as_deref() != Some(s.path.as_path()) {
            file = std::fs::File::open(&s.path).ok();
            path = Some(s.path.clone());
        }
        let Some(f) = file.as_ref() else {
            return;
        };
        let mut at = s.lo;
        while at < s.hi {
            let want = ((s.hi - at) as usize).min(buf.len());
            match f.read_at(&mut buf[..want], at) {
                Ok(n) if n > 0 => at += n as u64,
                _ => return,
            }
        }
        w.read.fetch_add(s.hi - s.lo, Ordering::Relaxed);
    }
}

/// The byte ranges of `prefix`'s tensors in each mapped file, joined where
/// they touch and cut into [`CHUNK`] pieces
/// (checkpoint_prefetch.zig:80).
#[must_use]
pub fn cut(ck: &Checkpoint, prefix: &str, keep: Option<&dyn Keep>) -> Vec<Span> {
    let mut out = Vec::new();
    let mut ranges: Vec<[u64; 2]> = Vec::new();
    for shard in ck.shards() {
        ranges.clear();
        for (name, e) in shard.entries {
            if !name.starts_with(prefix) {
                continue;
            }
            let at: u64 = (shard.data + e.start) as u64;
            let end: u64 = (shard.data + e.end) as u64;
            let had = ranges.len();
            if let Some(k) = keep {
                if k.ranges(name, e, at, &mut ranges).is_err() {
                    ranges.truncate(had);
                }
            }
            if ranges.len() == had {
                // nothing named: the whole tensor
                ranges.push([at, end]);
            }
            // a family's ranges stay inside its own tensor
            for r in &mut ranges[had..] {
                r[0] = r[0].max(at);
                r[1] = r[1].min(end);
            }
            let mut n = had;
            for i in had..ranges.len() {
                let r = ranges[i];
                if r[0] >= r[1] {
                    continue;
                }
                ranges[n] = r;
                n += 1;
            }
            ranges.truncate(n);
            if n == had {
                ranges.push([at, end]);
            }
        }
        ranges.sort_by_key(|r| r[0]);
        let mut k: usize = 0;
        while k < ranges.len() {
            let (mut lo, mut hi) = (ranges[k][0], ranges[k][1]);
            k += 1;
            while k < ranges.len() && ranges[k][0] <= hi {
                hi = hi.max(ranges[k][1]);
                k += 1;
            }
            while lo < hi {
                out.push(Span {
                    path: shard.path.to_path_buf(),
                    lo,
                    hi: (lo + CHUNK as u64).min(hi),
                });
                lo = (lo + CHUNK as u64).min(hi);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `checkpoint_prefetch.zig:162  test "TF_LOAD_PREFETCH: 16
    /// when unset, none at 0, a count up to the limit, a refusal past it or for
    /// a word"`.
    #[test]
    fn the_reader_count_is_checked() {
        assert_eq!(reader_count(None).unwrap(), 16);
        assert_eq!(reader_count(Some("0")).unwrap(), 0);
        assert_eq!(reader_count(Some("8")).unwrap(), 8);
        assert_eq!(reader_count(Some("16")).unwrap(), 16);
        assert_eq!(reader_count(Some("17")).err(), Some(Error::BadLoadPrefetch));
        assert_eq!(
            reader_count(Some("eight")).err(),
            Some(Error::BadLoadPrefetch)
        );
    }

    /// The four-tensor checkpoint of the walks: its directory and open reader.
    fn fixture(name: &str) -> (PathBuf, Checkpoint) {
        let dir = std::env::temp_dir().join(format!("tf-prefetch-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let big = vec![7u8; CHUNK + 3];
        let small = [1u8; 100];
        let header = format!(
            "{{\"layers.1.a\":{{\"dtype\":\"U8\",\"shape\":[100],\"data_offsets\":[0,100]}},\"layers.10.b\":{{\"dtype\":\"U8\",\"shape\":[50],\"data_offsets\":[100,150]}},\"layers.1.c\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[150,{}]}},\"layers.2.d\":{{\"dtype\":\"U8\",\"shape\":[7],\"data_offsets\":[{},{}]}}}}",
            big.len(),
            150 + big.len(),
            150 + big.len(),
            157 + big.len()
        );
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&small);
        file.extend_from_slice(&small[..50]);
        file.extend_from_slice(&big);
        file.extend_from_slice(&small[..7]);
        std::fs::write(dir.join("model.safetensors"), &file).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        (dir, ck)
    }

    /// One 100-byte tensor, a 50-byte one and a tensor past [`CHUNK`], the
    /// prefix's ranges joined and cut (checkpoint_prefetch.zig:171).
    #[test]
    fn cut_joins_the_prefixes_ranges_and_cuts_them_into_pieces() {
        let (dir, ck) = fixture("cut");
        let spans = cut(&ck, "layers.1.", None);
        // layers.1.a whole, then layers.1.c as 8 MiB and 3 bytes
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[1].hi - spans[1].lo, CHUNK as u64);
        drop(ck);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Upstream: `checkpoint_prefetch.zig:171  test "readers read every byte
    /// named under a prefix, a piece at a time, and none past it"`.
    #[cfg(target_os = "linux")]
    #[test]
    fn readers_read_every_byte_named_under_a_prefix() {
        let (dir, ck) = fixture("readers");
        let total = 100 + 50 + CHUNK + 3 + 7;
        for (prefix, readers, want) in [
            ("layers.1.", 3, 100 + CHUNK + 3),
            ("layers.", 2, total),
            ("layers.1.", 1, 100 + CHUNK + 3),
            ("layers.3.", 2, 0),
            ("layers.1.", 0, 0),
        ] {
            let mut ahead = start(&ck, prefix, readers);
            assert_eq!(ahead.join(), want as u64, "{prefix} {readers}");
        }
        drop(ck);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

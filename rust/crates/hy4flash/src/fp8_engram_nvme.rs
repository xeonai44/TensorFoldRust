//! Self-contained NVMe/file reader with a per-layer LRU row cache for packed
//! 100-byte Hy4-flash FP8 Engram tables.
//!
//! Port of the pure host half of
//! `zig/src/families/hy4_flash/fp8/engram_nvme.zig` (130 lines): [`OpenSpec`]
//! and the [`Table`]/[`Rows`] LRU reader over positional file reads. The
//! upstream allocator arguments disappear into owned `Vec`s; I/O failures
//! surface as [`Error::Io`]. `Rows.issue` is a no-op as upstream.

use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;

use crate::fp8_partition::Share;

/// Upstream: `engram_nvme.zig:7  pub const OpenSpec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenSpec {
    pub path: PathBuf,
    pub base_offset: u64,
    pub lo: u64,
    pub len: u64,
    pub row_bytes: u32,
}

impl OpenSpec {
    /// The default `base_offset` is the FP8 Engram header's 4160 bytes
    /// (`engram_fp8.header_bytes`, `engram_nvme.zig:9`).
    #[must_use]
    pub fn new(path: impl Into<PathBuf>, lo: u64, len: u64, row_bytes: u32) -> OpenSpec {
        OpenSpec {
            path: path.into(),
            base_offset: 4160,
            lo,
            len,
            row_bytes,
        }
    }
}

/// The module's refusals (upstream's error set plus the OS error).
#[derive(Debug)]
pub enum Error {
    BadEngramRows,
    ShortRead,
    Io(std::io::Error),
}

impl PartialEq for Error {
    fn eq(&self, other: &Error) -> bool {
        matches!(
            (self, other),
            (Error::BadEngramRows, Error::BadEngramRows)
                | (Error::ShortRead, Error::ShortRead)
        )
    }
}

impl Eq for Error {}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadEngramRows => f.write_str("BadEngramRows"),
            Error::ShortRead => f.write_str("ShortRead"),
            Error::Io(e) => write!(f, "Io({e})"),
        }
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

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    #[allow(dead_code)]
    slot: usize,
    prev: Option<usize>,
    next: Option<usize>,
    row_id: u64,
}

fn read_positional_all(file: &File, buf: &mut [u8], offset: u64) -> Result<usize, std::io::Error> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.read_at(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                break;
            }
            done += n;
        }
        Ok(done)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                break;
            }
            done += n;
        }
        Ok(done)
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = file.try_clone()?;
        file.seek(SeekFrom::Start(offset))?;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.read(&mut buf[done..])?;
            if n == 0 {
                break;
            }
            done += n;
        }
        Ok(done)
    }
}

#[derive(Debug)]
struct Table {
    file: File,
    base_offset: u64,
    lo: u64,
    len: u64,
    rb: usize,
    cap: usize,
    buf: Vec<u8>,
    entries: Vec<Entry>,
    map: HashMap<u64, usize>,
    head: Option<usize>,
    tail: Option<usize>,
    used: usize,
}

impl Table {
    fn open(spec: OpenSpec, cache_rows: u32) -> Result<Table, Error> {
        let rb = spec.row_bytes as usize;
        if rb == 0 || spec.len == 0 {
            return Err(Error::BadEngramRows);
        }
        let file = File::open(&spec.path)?;
        let cap = (cache_rows as usize).max(1);
        let bytes = cap.checked_mul(rb).ok_or(Error::BadEngramRows)?;
        let buf = vec![0u8; bytes];
        let entries = vec![Entry::default(); cap];
        Ok(Table {
            file,
            base_offset: spec.base_offset,
            lo: spec.lo,
            len: spec.len,
            rb,
            cap,
            buf,
            entries,
            map: HashMap::new(),
            head: None,
            tail: None,
            used: 0,
        })
    }

    fn touch(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        let e = self.entries[idx];
        if let Some(p) = e.prev {
            self.entries[p].next = e.next;
        }
        if let Some(n) = e.next {
            self.entries[n].prev = e.prev;
        } else {
            self.tail = e.prev;
        }
        self.entries[idx].prev = None;
        self.entries[idx].next = self.head;
        if let Some(h) = self.head {
            self.entries[h].prev = Some(idx);
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }

    fn fetch_one(&mut self, row_id: u64, dst: &mut [u8]) -> Result<(), Error> {
        if row_id < self.lo || row_id - self.lo >= self.len {
            return Err(Error::BadEngramRows);
        }
        if let Some(&slot) = self.map.get(&row_id) {
            self.touch(slot);
            dst.copy_from_slice(&self.buf[slot * self.rb..][..self.rb]);
            return Ok(());
        }
        let slot = if self.used < self.cap {
            let s = self.used;
            self.used += 1;
            self.entries[s] = Entry {
                slot: s,
                prev: None,
                next: self.head,
                row_id,
            };
            if let Some(h) = self.head {
                self.entries[h].prev = Some(s);
            } else {
                self.tail = Some(s);
            }
            self.head = Some(s);
            s
        } else {
            let victim = self.tail.ok_or(Error::BadEngramRows)?;
            self.map.remove(&self.entries[victim].row_id);
            self.entries[victim].row_id = row_id;
            self.touch(victim);
            victim
        };
        let off = self
            .base_offset
            .checked_add(row_id.checked_mul(self.rb as u64).ok_or(Error::BadEngramRows)?)
            .ok_or(Error::BadEngramRows)?;
        let rec = &mut self.buf[slot * self.rb..][..self.rb];
        if read_positional_all(&self.file, rec, off)? != self.rb {
            return Err(Error::ShortRead);
        }
        self.map.insert(row_id, slot);
        dst.copy_from_slice(rec);
        Ok(())
    }
}

/// Upstream: `engram_nvme.zig:92  pub const Rows`.
#[derive(Debug)]
pub struct Rows {
    tables: Vec<Table>,
}

impl Rows {
    /// Opens every spec's table with `cache_rows` LRU slots each (at least
    /// one).
    ///
    /// Upstream: `engram_nvme.zig:97  Rows.open`.
    ///
    /// # Errors
    /// [`Error::BadEngramRows`] for a zero row width/length, or [`Error::Io`].
    pub fn open(specs: &[OpenSpec], cache_rows: u32) -> Result<Rows, Error> {
        let mut tables = Vec::with_capacity(specs.len());
        for sp in specs {
            tables.push(Table::open(sp.clone(), cache_rows)?);
        }
        Ok(Rows { tables })
    }

    /// Starts async NVMe prefetch: a no-op as upstream
    /// (`engram_nvme.zig:119  Rows.issue`).
    ///
    /// # Errors
    /// Never.
    pub fn issue(&self, _li: usize, _idx: &[i64]) -> Result<(), Error> {
        Ok(())
    }

    /// Fetches `idx` rows of table `li` as contiguous `row_bytes` records into
    /// `out`.
    ///
    /// Upstream: `engram_nvme.zig:121  Rows.rawRows`.
    ///
    /// # Errors
    /// [`Error::BadEngramRows`] for an out-of-range table, negative id, wrong
    /// `out.len`, or row outside the table's `[lo, lo+len)`; [`Error::ShortRead`]
    /// or [`Error::Io`] from the file.
    pub fn raw_rows(&mut self, li: usize, idx: &[i64], out: &mut [u8]) -> Result<(), Error> {
        let Some(t) = self.tables.get_mut(li) else {
            return Err(Error::BadEngramRows);
        };
        let rb = t.rb;
        let want = idx.len().checked_mul(rb).ok_or(Error::BadEngramRows)?;
        if out.len() != want {
            return Err(Error::BadEngramRows);
        }
        for (i, &id) in idx.iter().enumerate() {
            if id < 0 {
                return Err(Error::BadEngramRows);
            }
            let t = &mut self.tables[li];
            t.fetch_one(id as u64, &mut out[i * rb..][..rb])?;
        }
        Ok(())
    }

    /// Number of open tables.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tables.len()
    }

    /// Whether no table is open.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }

    /// The share helper kept for callers' type inference (the reader treats
    /// `Share` values as plain lo/len).
    #[must_use]
    pub fn share_rows(share: Share, base: u64) -> (u64, u64) {
        (base + share.lo as u64, share.len as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Port-added: pins `Table`'s LRU fetch/eviction, row range refusal and
    /// short-read detection over a temporary file (engram_nvme.zig has no
    /// upstream test block).
    #[test]
    fn port_added_lru_rows_fetch_eviction_and_refusals() {
        let dir = std::env::temp_dir().join(format!(
            "tf-hy4-engram-nvme-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("rows.bin");
        let mut f = File::create(&path).expect("create");
        // 16-byte header, then 6 rows of 4 bytes: ids 0..6
        f.write_all(&[0xab; 16]).expect("header");
        for r in 0..6u8 {
            f.write_all(&[r, r + 1, r + 2, r + 3]).expect("row");
        }
        drop(f);
        let spec = OpenSpec {
            path,
            base_offset: 16,
            lo: 0,
            len: 6,
            row_bytes: 4,
        };
        let mut rows = Rows::open(std::slice::from_ref(&spec), 2).expect("open");
        assert_eq!(rows.len(), 1);
        assert!(!rows.is_empty());
        rows.issue(0, &[0]).expect("issue no-op");
        let mut one = [0u8; 4];
        rows.raw_rows(0, &[0], &mut one).expect("row 0");
        assert_eq!(one, [0, 1, 2, 3]);
        let mut two = [0u8; 8];
        rows.raw_rows(0, &[4, 5], &mut two).expect("two rows");
        assert_eq!(two, [4, 5, 6, 7, 5, 6, 7, 8]);
        // eviction: cache holds 2, fetch 0 again (evicts 4, then 5)
        rows.raw_rows(0, &[0], &mut one).expect("again");
        assert_eq!(one, [0, 1, 2, 3]);
        assert_eq!(
            rows.raw_rows(0, &[0], &mut one[..3]),
            Err(Error::BadEngramRows)
        );
        assert_eq!(
            rows.raw_rows(1, &[0], &mut one),
            Err(Error::BadEngramRows)
        );
        assert_eq!(
            rows.raw_rows(0, &[-1], &mut one),
            Err(Error::BadEngramRows)
        );
        assert_eq!(
            rows.raw_rows(0, &[6], &mut one),
            Err(Error::BadEngramRows)
        );
        // a truncated file refuses as ShortRead
        let short = dir.join("short.bin");
        File::create(&short)
            .and_then(|mut f| f.write_all(&[0u8; 18]))
            .expect("short file");
        let mut r = Rows::open(
            &[OpenSpec {
                path: short,
                base_offset: 16,
                lo: 0,
                len: 1,
                row_bytes: 4,
            }],
            1,
        )
        .expect("open short");
        assert!(matches!(
            r.raw_rows(0, &[0], &mut one),
            Err(Error::ShortRead)
        ));
        assert_eq!(
            Rows::open(
                &[OpenSpec {
                    path: dir.join("rows.bin"),
                    base_offset: 0,
                    lo: 0,
                    len: 0,
                    row_bytes: 4
                }],
                1
            )
            .err()
            .map(|e| matches!(e, Error::BadEngramRows)),
            Some(true)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

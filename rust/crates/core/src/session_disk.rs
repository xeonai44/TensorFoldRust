//! The NVMe tier: its records (what a park writes, what a restore reads), its
//! index bookkeeping, and the file layer's opening half over the locked rank
//! directory; the pump and the restart scan follow.
//!
//! Port of `zig/src/sessions/disk.zig` (598 lines).

use crate::disk_namespace::{self, Namespace};
use crate::session_format::{self as format, Head, Layout, Seg};
use crate::session_lanes::{pread_all, pwrite_all, up, DigestSlot, Job, Kind, Lanes, Op, Staging};
use crate::session_pagestore::PageStore;
use crate::session_pool::Family;
use crate::session_disk_pages::{logical_of, owned_in, ReadSink};
use crate::session_prefix::Digest;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// No page or record.
///
/// Upstream: `disk.zig:25  pub const none`.
pub const NONE: u32 = u32::MAX;

/// The NVMe tier's settings.
///
/// Upstream: `disk.zig:27  pub const Options`.
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    pub root: &'a str,
    pub compat: Digest,
    pub rank: u32,
    pub world: u32,
    /// Logical charges in split worlds, physical bytes otherwise; not a
    /// filesystem quota.
    pub budget: u64,
    /// Entries shorter than this are dropped, not parked.
    pub min_tokens: u64,
    /// O_DIRECT where the filesystem takes it (buffered otherwise).
    pub direct: bool,
    /// Staging buffers and their size: the host transient of any park or
    /// restore.
    pub staging: u32,
    pub chunk: u32,
    pub lanes: u32,
    /// Delta files a chain may stack before a park writes the entry whole.
    pub max_chain: u32,
    /// Disposable serving namespace; persistent callers keep this false.
    pub fresh_start: bool,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options {
            root: "",
            compat: [0; 16],
            rank: 0,
            world: 1,
            budget: 64 << 30,
            min_tokens: 1024,
            direct: true,
            staging: 16,
            chunk: 8 << 20,
            lanes: 4,
            max_chain: 8,
            fresh_start: false,
        }
    }
}

/// A piece of bounded state (rings, carries, taps): small, host bytes.
///
/// Upstream: `disk.zig:49  pub const Blob`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blob<'a> {
    pub name: &'a str,
    pub bytes: &'a [u8],
}

/// What a park writes: the entry, its tokens from first_page on, and this
/// rank's pages per family, in logical order.
///
/// Upstream: `disk.zig:55  pub const WriteSrc`.
pub struct WriteSrc<'a> {
    pub key: Digest,
    /// The file holding pages [0, first_page) (a delta), or None (a whole
    /// entry: first_page 0).
    pub base: Option<Digest>,
    pub tag: u32,
    pub kind: u32,
    pub page: u32,
    pub pos: u64,
    pub first_page: u32,
    pub npages: u32,
    /// Tokens [first_page x page, pos).
    pub ids: &'a [i32],
    pub store: &'a mut dyn PageStore,
    pub fence: u64,
    pub families: &'a [Family<'a>],
    /// Per family: family-tensor pages of this rank's logical pages
    /// [first_page, npages), in logical order.
    pub pages: &'a [&'a [u32]],
    pub blobs: &'a [Blob<'a>],
    /// Rank-independent bounded-state measure supplied by the store.
    pub measure: u64,
}

/// One file of a restore: read logical pages [lo, hi) of it into the slot.
///
/// Upstream: `disk.zig:78  pub const Extent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    pub key: Digest,
    pub first_page: u32,
    pub lo: u32,
    pub hi: u32,
}

/// The bounded state a restore returns (owned).
///
/// Upstream: `disk.zig:86  pub const Restored`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Restored {
    pub blobs: Vec<OwnedBlob>,
}

/// An owned blob: its name and bytes freed with it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OwnedBlob {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// The index record of one file.
///
/// Upstream: `disk.zig:99  pub const Rec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rec {
    pub key: Digest,
    pub base: u32,
    pub tag: u32,
    pub kind: u32,
    pub pos: u64,
    pub first_page: u32,
    pub npages: u32,
    pub size: u64,
    pub charge: u64,
    /// Files stacked on this one.
    pub refs: u32,
    /// Files under it, this one included.
    pub depth: u32,
    pub older: u32,
    pub newer: u32,
    pub live: bool,
}

impl Default for Rec {
    fn default() -> Self {
        Rec {
            key: [0; 16],
            base: NONE,
            tag: 0,
            kind: 0,
            pos: 0,
            first_page: 0,
            npages: 0,
            size: 0,
            charge: 0,
            refs: 0,
            depth: 1,
            older: NONE,
            newer: NONE,
            live: true,
        }
    }
}

/// The tier's counters.
///
/// Upstream: `disk.zig:118  pub const Stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub writes: u64,
    pub reads: u64,
    pub bytes_written: u64,
    pub bytes_read: u64,
    pub bad: u64,
    /// Files of another format version a restart left on disk unread.
    pub old_format: u64,
    pub evicted: u64,
}

/// Why an index operation refused.
///
/// Upstream: the `Disk`'s error set.
#[derive(Debug)]
pub enum Error {
    /// A delta names a base the index does not hold.
    NoBase,
    /// A key the index does not hold.
    FileNotFound,
    /// The namespace would not open or clean.
    Namespace(disk_namespace::Error),
    /// A file operation failed.
    Io(std::io::Error),
    /// The staging pool refused.
    BadStaging,
    /// A family page is larger than one staging buffer.
    PageTooLarge,
    /// The file header is short or malformed.
    BadHeader,
    /// The header is larger than one staging buffer.
    HeaderTooLarge,
    /// A file is shorter than its header says.
    Truncated,
    /// A file has dependents and cannot be removed.
    HasDependents,
    /// A split world's park had no logical charge for its bounded state.
    MissingLogicalCharge,
    /// The entry is not a parkable RAM entry (not RAM or already busy).
    NotParkable,
    /// A delta's base has no anchor node at its first page.
    BadChain,
    /// A lane job refused.
    Lane(crate::session_lanes::OpError),
    /// The file belongs to another model, rank, world or compatibility set.
    Foreign,
    /// The file is another session format version.
    UnsupportedSessionVersion,
    /// A chunk digest does not match the header.
    ChecksumMismatch,
    /// A job carries an owned store task and needs the page store: run it
    /// through [`crate::session_jobs::Job::run_task`] or
    /// [`crate::session_jobs::Runner::submit_task`], not the borrowed
    /// [`crate::session_jobs::Job::run`] path.
    TaskNeedsStore,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NoBase => f.write_str("NoBase"),
            Error::FileNotFound => f.write_str("FileNotFound"),
            Error::Namespace(e) => write!(f, "{e}"),
            Error::Io(e) => write!(f, "{e}"),
            Error::BadStaging => f.write_str("BadStaging"),
            Error::PageTooLarge => f.write_str("PageTooLarge"),
            Error::BadHeader => f.write_str("BadHeader"),
            Error::HeaderTooLarge => f.write_str("HeaderTooLarge"),
            Error::Truncated => f.write_str("Truncated"),
            Error::HasDependents => f.write_str("HasDependents"),
            Error::MissingLogicalCharge => f.write_str("MissingLogicalCharge"),
            Error::NotParkable => f.write_str("NotParkable"),
            Error::BadChain => f.write_str("BadChain"),
            Error::Lane(e) => write!(f, "{e}"),
            Error::Foreign => f.write_str("Foreign"),
            Error::UnsupportedSessionVersion => f.write_str("UnsupportedSessionVersion"),
            Error::ChecksumMismatch => f.write_str("ChecksumMismatch"),
            Error::TaskNeedsStore => f.write_str("TaskNeedsStore"),
        }
    }
}

impl std::error::Error for Error {}

/// The index half of the NVMe tier: one record a file, a chain by base, an LRU
/// order and the logical bytes used. The directory, staging and lanes follow
/// with the file layer.
///
/// Upstream: `disk.zig:129  pub const Disk`.
pub struct Disk<'a> {
    pub opts: Options<'a>,
    /// The locked owner-only rank directory.
    pub dir: Namespace,
    /// The bounded staging buffers the lanes and the pump share.
    pub staging: std::sync::Arc<Staging>,
    /// The lane threads hashing and writing chunks.
    pub lanes: std::sync::Arc<Lanes>,
    /// The sendable file-I/O half (also cloned into [`DiskIo`] handles).
    io: DiskIo,
    pub recs: Vec<Rec>,
    pub free_recs: Vec<u32>,
    pub by_key: std::collections::HashMap<Digest, u32>,
    /// Least recently used first.
    pub oldest: u32,
    pub newest: u32,
    pub used: u64,
    pub stats: Stats,
}

impl<'a> Disk<'a> {
    /// Opens the rank directory under `opts` and starts its lanes.
    ///
    /// Upstream: `disk.zig:145  pub fn open` (the platform's directory is
    /// `std::fs`; the tier's Linux-only file calls arrive with the pump).
    ///
    /// # Errors
    /// The namespace's refusal, a staging refusal or an I/O failure.
    pub fn open(opts: Options<'a>) -> Result<Disk<'a>, Error> {
        let sub = format!(
            "{}/rank{}",
            opts.compat[..8].iter().map(|b| format!("{b:02x}")).collect::<String>(),
            opts.rank
        );
        let path = std::path::Path::new(opts.root).join(sub);
        std::fs::create_dir_all(&path).map_err(Error::Io)?;
        let dir = Namespace::prepare(&path, opts.fresh_start).map_err(Error::Namespace)?;
        let staging = std::sync::Arc::new(
            Staging::init(opts.staging.max(2), up(u64::from(opts.chunk)) as usize)
                .map_err(|_| Error::BadStaging)?,
        );
        let lanes = Lanes::start(std::sync::Arc::clone(&staging), opts.lanes.max(1));
        let io = DiskIo {
            dir: path,
            compat: opts.compat,
            rank: opts.rank,
            world: opts.world,
            #[cfg(target_os = "linux")]
            direct: opts.direct,
            chunk: opts.chunk,
            staging: std::sync::Arc::clone(&staging),
            lanes: std::sync::Arc::clone(&lanes),
            bytes_read: Arc::new(AtomicU64::new(0)),
            bytes_written: Arc::new(AtomicU64::new(0)),
        };
        Ok(Disk {
            opts,
            dir,
            staging,
            lanes,
            io,
            recs: Vec::new(),
            free_recs: Vec::new(),
            by_key: std::collections::HashMap::new(),
            oldest: NONE,
            newest: NONE,
            used: 0,
            stats: Stats::default(),
        })
    }

    /// Whether the tier takes a state of `pos` tokens.
    ///
    /// Upstream: `disk.zig:173  pub fn accepts`.
    pub fn accepts(&self, pos: u64) -> bool {
        pos >= self.opts.min_tokens
    }

    /// The record of `key`, if held.
    ///
    /// Upstream: `disk.zig:177  pub fn get`.
    pub fn get(&self, key: Digest) -> Option<&Rec> {
        self.by_key.get(&key).map(|&i| &self.recs[i as usize])
    }

    /// Records a written file in the index (round thread, at the plan's
    /// point); its base gains a dependent.
    ///
    /// Upstream: `disk.zig:406  pub fn register`.
    ///
    /// # Errors
    /// As [`Disk::add`].
    pub fn register(&mut self, src: &WriteSrc<'_>, size: u64) -> Result<u32, Error> {
        let charge = crate::session_disk_charge::charge(src, self.opts.world, size);
        let id = self.add(
            src.key,
            src.base,
            src.tag,
            src.kind,
            src.pos,
            src.first_page,
            src.npages,
            size,
            charge,
        )?;
        self.stats.writes += 1;
        self.stats.bytes_written += size;
        Ok(id)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors upstream's Disk.add, whose fields are all explicit"
    )]
    fn add(
        &mut self,
        key: Digest,
        base: Option<Digest>,
        tag: u32,
        kind: u32,
        pos: u64,
        first_page: u32,
        npages: u32,
        size: u64,
        charge: u64,
    ) -> Result<u32, Error> {
        let mut r = Rec { key, tag, kind, pos, first_page, npages, size, charge, ..Rec::default() };
        if let Some(b) = base {
            let bi = *self.by_key.get(&b).ok_or(Error::NoBase)?;
            r.base = bi;
            r.depth = self.recs[bi as usize].depth + 1;
        }
        let id: u32 = match self.free_recs.pop() {
            Some(i) => i,
            None => {
                self.recs.push(Rec::default());
                (self.recs.len() - 1) as u32
            }
        };
        self.by_key.insert(key, id);
        if r.base != NONE {
            self.recs[r.base as usize].refs += 1;
        }
        self.recs[id as usize] = r;
        self.link(id);
        self.used += charge;
        Ok(id)
    }

    fn link(&mut self, id: u32) {
        self.recs[id as usize].older = self.newest;
        self.recs[id as usize].newer = NONE;
        if self.newest != NONE {
            self.recs[self.newest as usize].newer = id;
        } else {
            self.oldest = id;
        }
        self.newest = id;
    }

    fn unlink(&mut self, id: u32) {
        let r = self.recs[id as usize];
        if r.older != NONE {
            self.recs[r.older as usize].newer = r.newer;
        } else {
            self.oldest = r.newer;
        }
        if r.newer != NONE {
            self.recs[r.newer as usize].older = r.older;
        } else {
            self.newest = r.older;
        }
    }

    /// Moves a single file to the newest LRU slot so split ranks share one
    /// eviction order after reconcile.
    ///
    /// Upstream: `disk.zig:536  pub fn reorder`.
    pub fn reorder(&mut self, key: Digest) {
        let Some(&id) = self.by_key.get(&key) else {
            return;
        };
        self.unlink(id);
        self.link(id);
    }

    /// Marks a file (and its bases) used now: O(chain).
    ///
    /// Upstream: `disk.zig:543  pub fn touch`.
    pub fn touch(&mut self, key: Digest) {
        let Some(&id) = self.by_key.get(&key) else {
            return;
        };
        let mut id = id;
        while id != NONE {
            self.unlink(id);
            self.link(id);
            id = self.recs[id as usize].base;
        }
        // bases end up newest: walk order keeps the entry itself older than its
        // bases, so trims reach dependents first
    }

    /// The files a restore of key reads, base first, with the logical pages
    /// each gives.
    ///
    /// Upstream: `disk.zig:553  pub fn extents`.
    ///
    /// # Errors
    /// [`Error::FileNotFound`].
    pub fn extents(&self, key: Digest) -> Result<Vec<Extent>, Error> {
        let Some(&id) = self.by_key.get(&key) else {
            return Err(Error::FileNotFound);
        };
        let mut out = Vec::new();
        let mut id = id;
        let mut hi = self.recs[id as usize].npages;
        while id != NONE {
            let r = self.recs[id as usize];
            out.push(Extent { key: r.key, first_page: r.first_page, lo: r.first_page, hi });
            hi = r.first_page;
            id = r.base;
        }
        out.reverse();
        Ok(out)
    }
}

/// The sendable file-I/O half of the NVMe tier: the owned rank-directory path,
/// file options, shared staging/lanes and atomic byte counters. The round
/// thread keeps the index (`Disk.recs`/`by_key`/`stats`); a tier worker can own
/// a clone of this handle for [`DiskIo::write_file`]/[`DiskIo::read_file`]
/// without touching the index or a [`PageStore`] (the remaining Phase B
/// blocker, ADR-413).
///
/// `DiskIo` takes `&self` for all file I/O, so its methods compose with a
/// shared `Arc<DiskIo>` or a worker thread.
#[derive(Clone)]
pub struct DiskIo {
    dir: PathBuf,
    compat: Digest,
    rank: u32,
    world: u32,
    #[cfg(target_os = "linux")]
    direct: bool,
    chunk: u32,
    staging: std::sync::Arc<Staging>,
    lanes: std::sync::Arc<Lanes>,
    bytes_read: std::sync::Arc<AtomicU64>,
    bytes_written: std::sync::Arc<AtomicU64>,
}

impl DiskIo {
    /// The locked rank directory's path (the lock itself stays with `Disk`).
    pub fn dir(&self) -> &std::path::Path {
        &self.dir
    }

    /// Bytes read by successful file reads so far (all handles sharing this
    /// counter, including the owning disk's).
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    /// Bytes written by completed file writes so far (file I/O counter; the
    /// index's `Disk.stats.bytes_written` is still updated by `register`).
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written.load(Ordering::Relaxed)
    }
}

/// One opened file: the handle and whether the platform took O_DIRECT.
///
/// Upstream: `openFile`'s anonymous record.
pub struct Opened {
    pub file: std::fs::File,
    pub direct: bool,
}

impl Disk<'_> {
    /// Stops the lanes (dropping the disk releases the directory and staging).
    ///
    /// Upstream: `disk.zig:162  pub fn close`.
    pub fn close(self) {}

    /// `key`'s file name with `ext`: 32 hex digits, a dot, the extension.
    ///
    /// Upstream: `disk.zig:182  fn fileName`.
    pub fn file_name(key: Digest, ext: &str) -> String {
        format!(
            "{}.{ext}",
            key.iter().map(|b| format!("{b:02x}")).collect::<String>()
        )
    }

    /// A sendable clone of the file-I/O handle (shares staging, lanes and the
    /// byte counters; the index and lock stay with `Disk`).
    pub fn io_handle(&self) -> DiskIo {
        self.io.clone()
    }

    /// Merges the shared file-I/O byte read counter into `Disk.stats.bytes_read`.
    pub fn sync_io_stats(&mut self) {
        self.stats.bytes_read = self.io.bytes_read();
    }

    /// The file `name` opened for reading or writing (direct when the
    /// filesystem takes it), never through a link.
    ///
    /// Upstream: `disk.zig:188  fn openFile`.
    ///
    /// # Errors
    /// [`Error::Io`] with the OS refusal.
    pub fn open_file(&self, name: &str, write: bool) -> Result<Opened, Error> {
        self.io.open_file(name, write)
    }

    /// The layout a `WriteSrc` gets: segments, chunk sizes (whole pages a chunk
    /// for pool segments).
    ///
    /// Upstream: `disk.zig:206  pub fn plan`.
    ///
    /// # Errors
    /// [`Error::PageTooLarge`], [`Error::BadStaging`] or [`Error::BadHeader`]
    /// from the layout.
    pub fn plan(&self, src: &WriteSrc<'_>) -> Result<Layout, Error> {
        self.io.plan(src)
    }

    /// A file's header, checked.
    ///
    /// Upstream: `disk.zig:281  pub fn readHead`.
    ///
    /// # Errors
    /// A positional read's failure, [`Error::BadHeader`] for a short or
    /// malformed header, or the layout's refusal.
    pub fn read_head(&self, file: &std::fs::File) -> Result<Layout, Error> {
        self.io.read_head(file)
    }
}

impl DiskIo {
    /// The file `name` opened for reading or writing (direct when the
    /// filesystem takes it), never through a link.
    ///
    /// Upstream: `disk.zig:188  fn openFile`.
    ///
    /// # Errors
    /// [`Error::Io`] with the OS refusal.
    pub fn open_file(&self, name: &str, write: bool) -> Result<Opened, Error> {
        use std::os::unix::fs::OpenOptionsExt;
        let path = self.dir.join(name);
        let options = || {
            let mut o = std::fs::OpenOptions::new();
            if write {
                o.write(true).create(true).truncate(true);
            } else {
                o.read(true);
            }
            o
        };
        #[cfg(target_os = "linux")]
        if self.direct {
            let direct = options()
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_DIRECT)
                .open(&path);
            if let Ok(file) = direct {
                return Ok(Opened { file, direct: true });
            }
        }
        let file = options()
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&path)
            .map_err(Error::Io)?;
        Ok(Opened { file, direct: false })
    }

    /// The layout a `WriteSrc` gets: segments, chunk sizes (whole pages a chunk
    /// for pool segments).
    ///
    /// Upstream: `disk.zig:206  pub fn plan`.
    ///
    /// # Errors
    /// [`Error::PageTooLarge`], [`Error::BadStaging`] or [`Error::BadHeader`]
    /// from the layout.
    pub fn plan(&self, src: &WriteSrc<'_>) -> Result<Layout, Error> {
        let cap = self.chunk;
        let mut segs: Vec<Seg> = Vec::with_capacity(1 + src.families.len() + src.blobs.len());
        segs.push(Seg {
            name: format::seg_name(b"ids"),
            kind: format::SegKind::IDS,
            family: 0,
            nbytes: src.ids.len() as u64 * 4,
            chunk: cap,
            ..Seg::default()
        });
        for (i, f) in src.families.iter().enumerate() {
            let pb = f.page_bytes(src.page) as u32;
            let k = (cap / pb).max(1);
            if u64::from(k) * u64::from(pb) > self.staging.size() as u64 {
                return Err(Error::PageTooLarge);
            }
            segs.push(Seg {
                name: format::seg_name(f.name.as_bytes()),
                kind: format::SegKind::POOL,
                family: i as u32,
                nbytes: src.pages[i].len() as u64 * u64::from(pb),
                chunk: k * pb,
                ..Seg::default()
            });
        }
        for b in src.blobs {
            segs.push(Seg {
                name: format::seg_name(b.name.as_bytes()),
                kind: format::SegKind::BLOB,
                family: 0,
                nbytes: b.bytes.len() as u64,
                chunk: cap,
                ..Seg::default()
            });
        }
        let head = Head {
            key: src.key,
            base: src.base.unwrap_or([0; 16]),
            compat: self.compat,
            tag: src.tag,
            kind: src.kind,
            page: src.page,
            world: self.world,
            rank: self.rank,
            first_page: src.first_page,
            npages: src.npages,
            pos: src.pos,
            ..Head::default()
        };
        let mut lay = Layout::build(head, &segs).map_err(|e| match e {
            format::Error::BadSegment => Error::BadStaging,
            _ => Error::BadHeader,
        })?;
        lay.head.charge = crate::session_disk_charge::charge(src, self.world, lay.head.total);
        Ok(lay)
    }

    /// A file's header, checked.
    ///
    /// Upstream: `disk.zig:281  pub fn readHead`.
    ///
    /// # Errors
    /// A positional read's failure, [`Error::BadHeader`] for a short or
    /// malformed header, or the layout's refusal.
    pub fn read_head(&self, file: &std::fs::File) -> Result<Layout, Error> {
        use std::os::fd::AsRawFd;
        let fd = file.as_raw_fd();
        let hb = self.staging.get();
        let buf = self.staging.buf(hb);
        let result = (|| {
            pread_all(fd, &mut buf[..4096], 0)
                .map_err(|e| Error::Io(std::io::Error::other(e)))?;
            let hn = u32::from_le_bytes(buf[12..16].try_into().expect("4 bytes"));
            let whole = up(u64::from(hn)) as usize;
            if whole > buf.len() {
                return Err(Error::BadHeader);
            }
            if hn > 4096 {
                pread_all(fd, &mut buf[4096..whole], 4096)
                    .map_err(|e| Error::Io(std::io::Error::other(e)))?;
            }
            Layout::decode(&buf[..whole], self.staging.size() as u64).map_err(|e| match e {
                format::Error::UnsupportedSessionVersion => Error::UnsupportedSessionVersion,
                _ => Error::BadHeader,
            })
        })();
        self.staging.put(hb);
        result
    }
}

impl Disk<'_> {
    /// Writes an entry's file streamed (the pump copies pages to staging, the
    /// lanes hash and write); the file's bytes.
    ///
    /// Upstream: `disk.zig:225  pub fn writeFile`.
    ///
    /// # Errors
    /// The plan's, the page store's, a lane job's, or the file's I/O.
    pub fn write_file(&mut self, src: &mut WriteSrc<'_>) -> Result<u64, Error> {
        self.io.write_file(src)
    }
}

impl DiskIo {
    /// Writes an entry's file streamed (the pump copies pages to staging, the
    /// lanes hash and write); the file's bytes.
    ///
    /// Upstream: `disk.zig:225  pub fn writeFile`.
    ///
    /// # Errors
    /// The plan's, the page store's, a lane job's, or the file's I/O.
    pub fn write_file(&self, src: &mut WriteSrc<'_>) -> Result<u64, Error> {
        use std::os::fd::AsRawFd;
        let mut lay = self.plan(src)?;
        let tmp = Disk::file_name(src.key, "tmp");
        let target = Disk::file_name(src.key, "tfs");
        let opened = self.open_file(&tmp, true)?;
        let fd = opened.file.as_raw_fd();
        let written = self.write_stream(src, &mut lay, fd);
        let total = match written {
            Ok(total) => total,
            Err(e) => {
                let _ = std::fs::remove_file(self.dir.join(&tmp));
                return Err(e);
            }
        };
        opened.file.sync_data().map_err(Error::Io)?;
        std::fs::rename(self.dir.join(&tmp), self.dir.join(&target))
            .map_err(Error::Io)?;
        let _ = self.bytes_written.fetch_add(total, Ordering::Relaxed);
        Ok(total)
    }

    /// Every section's chunks queued to the lanes, then the header written.
    fn write_stream(
        &self,
        src: &mut WriteSrc<'_>,
        lay: &mut Layout,
        fd: std::os::fd::RawFd,
    ) -> Result<u64, Error> {
        use std::sync::Arc;
        src.store
            .wait_fence(src.fence)
            .map_err(|e| Error::Io(std::io::Error::other(e)))?;
        let id_bytes: Vec<u8> = src.ids.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let op = Arc::new(Op::init(Arc::clone(&self.staging)));
        let mut result = Ok(());
        for s in &lay.segs {
            for ci in 0..s.nchunks {
                if let Some(e) = op.failed() {
                    result = Err(Error::Lane(e));
                    break;
                }
                let c = s.chunk_at(ci);
                let sb = self.staging.get();
                let at = u64::from(ci) * u64::from(s.chunk);
                let buf = &mut self.staging.buf(sb)[..c.data as usize];
                if s.kind == format::SegKind::IDS {
                    buf[..c.data as usize]
                        .copy_from_slice(&id_bytes[at as usize..][..c.data as usize]);
                } else if s.kind == format::SegKind::BLOB {
                    let b = blob_of(src, s);
                    buf[..c.data as usize]
                        .copy_from_slice(&b.bytes[at as usize..][..c.data as usize]);
                } else if s.kind == format::SegKind::POOL {
                    let pb = src.families[s.family as usize].page_bytes(src.page);
                    let p0 = (at / pb) as usize;
                    let n = (u64::from(c.data) / pb) as usize;
                    if let Err(e) = src.store.read(
                        s.family,
                        &src.pages[s.family as usize][p0..][..n],
                        buf,
                    ) {
                        self.staging.put(sb);
                        result = Err(Error::Io(std::io::Error::other(e)));
                        break;
                    }
                } else {
                    unreachable!("a segment the plan wrote");
                }
                self.lanes.submit(Job {
                    kind: Kind::Write,
                    fd,
                    staging: sb,
                    data: c.data,
                    span: c.span,
                    off: c.off,
                    digest: DigestSlot(&raw mut lay.digests
                        [(s.first_digest + ci) as usize]),
                    op: Arc::clone(&op),
                    tag: 0,
                });
            }
            if result.is_err() {
                break;
            }
        }
        // every queued job drains before the header's digests are read
        op.wait().map_err(Error::Lane)?;
        result?;
        let hb = self.staging.get();
        if lay.head_span > self.staging.size() as u64 {
            self.staging.put(hb);
            return Err(Error::HeaderTooLarge);
        }
        lay.encode(self.staging.buf(hb));
        let span = lay.head_span as usize;
        let wrote = pwrite_all(fd, &self.staging.buf(hb)[..span], 0);
        self.staging.put(hb);
        wrote.map_err(|e| Error::Io(std::io::Error::other(e)))?;
        Ok(lay.head.total)
    }
}

/// The blob a blob segment names.
fn blob_of<'b>(src: &'b WriteSrc<'_>, s: &Seg) -> Blob<'b> {
    *src
        .blobs
        .iter()
        .find(|b| b.name.as_bytes() == s.name_of())
        .expect("a blob segment names a blob")
}


impl Disk<'_> {
    /// Reads pages [lo, hi) of one restore file into the sink, each chunk
    /// checked first; blobs too when `want_blobs`.
    ///
    /// Upstream: `disk.zig:294  pub fn readFile`.
    ///
    /// # Errors
    /// A file or header refusal, a lane job's, or the sink's write.
    pub fn read_file(
        &mut self,
        ext: Extent,
        sink: &mut ReadSink<'_>,
        want_blobs: bool,
    ) -> Result<Option<Restored>, Error> {
        let result = self.io.read_file(ext, sink, want_blobs);
        self.stats.bytes_read = self.io.bytes_read();
        result
    }
}

impl DiskIo {
    /// Reads pages [lo, hi) of one restore file into the sink, each chunk
    /// checked first; blobs too when `want_blobs`.
    ///
    /// Upstream: `disk.zig:294  pub fn readFile`.
    ///
    /// # Errors
    /// A file or header refusal, a lane job's, or the sink's write.
    #[allow(clippy::too_many_lines)]
    pub fn read_file(
        &self,
        ext: Extent,
        sink: &mut ReadSink<'_>,
        want_blobs: bool,
    ) -> Result<Option<Restored>, Error> {
        use std::os::fd::AsRawFd;
        use std::sync::Arc;
        let name = Disk::file_name(ext.key, "tfs");
        let opened = self.open_file(&name, false)?;
        let fd = opened.file.as_raw_fd();
        let mut lay = self.read_head(&opened.file)?;
        if lay.head.key != ext.key
            || lay.head.first_page != ext.first_page
            || lay.head.page != sink.page
        {
            return Err(Error::BadHeader);
        }
        let size = opened.file.metadata().map_err(Error::Io)?.len();
        if size < lay.head.total {
            return Err(Error::Truncated);
        }
        let mut out: Vec<(String, Vec<u8>)> = Vec::new();
        let op = Arc::new(Op::init(Arc::clone(&self.staging)));
        // (segment, chunk, blob output)
        let mut jobs: Vec<(usize, u32, usize)> = Vec::new();
        for (si, s) in lay.segs.iter().enumerate() {
            if s.kind == format::SegKind::POOL {
                if s.family as usize >= sink.families.len() {
                    return Err(Error::BadHeader);
                }
                let fam = sink.families[s.family as usize];
                let pb = fam.page_bytes(sink.page);
                if u64::from(s.chunk) % pb != 0 || s.name_of() != fam.name.as_bytes() {
                    return Err(Error::BadHeader);
                }
                let need = owned_in(fam, sink, ext.first_page, ext.hi)
                    - owned_in(fam, sink, ext.first_page, ext.lo);
                let skip = owned_in(fam, sink, ext.first_page, ext.lo);
                if s.nbytes < (u64::from(skip) + u64::from(need)) * pb {
                    return Err(Error::BadHeader);
                }
                let kpp = s.chunk / pb as u32;
                let c0 = skip / kpp;
                let c1 = if need == 0 { c0 } else { (skip + need).div_ceil(kpp) };
                for c in c0..c1 {
                    jobs.push((si, c, 0));
                }
            } else if s.kind == format::SegKind::BLOB && want_blobs {
                let output = out.len();
                out.push((
                    String::from_utf8_lossy(s.name_of()).into_owned(),
                    vec![0u8; s.nbytes as usize],
                ));
                for c in 0..s.nchunks {
                    jobs.push((si, c, output));
                }
            }
        }
        // the pump keeps at most staging - 1 in flight (one buffer for the
        // header path)
        let window = (self.staging.count() - 1) as usize;
        let mut sent: usize = 0;
        let mut seen: usize = 0;
        let mut bytes: u64 = 0;
        let mut result = Ok(());
        while seen < jobs.len() {
            while sent < jobs.len() && sent - seen < window && op.failed().is_none() {
                let (si, chunk, _) = jobs[sent];
                let s = &lay.segs[si];
                let c = s.chunk_at(chunk);
                let sb = self.staging.get();
                self.lanes.submit(Job {
                    kind: Kind::Read,
                    fd,
                    staging: sb,
                    data: c.data,
                    span: c.span,
                    off: c.off,
                    digest: DigestSlot(&raw mut lay.digests[(s.first_digest + chunk) as usize]),
                    op: Arc::clone(&op),
                    tag: sent as u32,
                });
                bytes += u64::from(c.span);
                sent += 1;
            }
            let Some(j) = op.next() else {
                break;
            };
            seen += 1;
            if op.failed().is_some() {
                self.staging.put(j.staging);
                continue;
            }
            let (si, chunk, output) = jobs[j.tag as usize];
            let s = &lay.segs[si];
            let data = self.staging.buf(j.staging)[..j.data as usize].to_vec();
            if s.kind == format::SegKind::BLOB {
                out[output].1[chunk as usize * s.chunk as usize..][..data.len()]
                    .copy_from_slice(&data);
                self.staging.put(j.staging);
                continue;
            }
            let drained = drain(s, chunk, &data, ext, sink);
            self.staging.put(j.staging);
            if let Err(e) = drained {
                result = Err(e);
                break;
            }
        }
        let waited = op.wait().map_err(|e| match e {
            crate::session_lanes::OpError::ChecksumMismatch => Error::ChecksumMismatch,
            other => Error::Lane(other),
        });
        // a failed restore still owns the finished reads' staging: give each
        // back, or the next pump waits for it forever
        while let Some(j) = op.next() {
            self.staging.put(j.staging);
        }
        result?;
        waited?;
        let _ = self.bytes_read.fetch_add(bytes, Ordering::Relaxed);
        if !want_blobs {
            return Ok(None);
        }
        Ok(Some(Restored {
            blobs: out
                .into_iter()
                .map(|(name, bytes)| OwnedBlob { name, bytes })
                .collect(),
        }))
    }
}

/// A checked pool chunk's pages that fall in [lo, hi) into the sink's pages.
///
/// Upstream: `disk.zig:381  fn drain`.
fn drain(
    s: &Seg,
    chunk: u32,
    data: &[u8],
    ext: Extent,
    sink: &mut ReadSink<'_>,
) -> Result<(), Error> {
    let fam = sink.families[s.family as usize];
    let pb = fam.page_bytes(sink.page) as u32;
    let kpp = s.chunk / pb;
    let skip = owned_in(fam, sink, ext.first_page, ext.lo);
    let end = owned_in(fam, sink, ext.first_page, ext.hi);
    let a = (chunk * kpp).max(skip);
    let b = (chunk * kpp + data.len() as u32 / pb).min(end);
    if a >= b {
        return Ok(());
    }
    let mut list = [0u32; 512];
    let mut n = 0usize;
    let mut j = a;
    while j < b {
        list[n] = sink.pages[s.family as usize][logical_of(fam, sink, ext.first_page, j) as usize];
        n += 1;
        if n == list.len() || j + 1 == b {
            let first = j + 1 - n as u32;
            sink.store
                .write(
                    s.family,
                    &list[..n],
                    &data[((first - chunk * kpp) * pb) as usize..][..n * pb as usize],
                )
                .map_err(|e| Error::Io(std::io::Error::other(e)))?;
            n = 0;
        }
        j += 1;
    }
    Ok(())
}


/// A valid file found on restart: its header, size and verified ids (tokens
/// [first_page x page, pos), owned).
///
/// Upstream: `disk.zig:433  pub const Found`.
#[derive(Clone, Debug)]
pub struct Found {
    pub head: Head,
    pub size: u64,
    pub mtime: i64,
    pub ids: Vec<i32>,
}

/// What a restart scan does with a file it cannot index: another format
/// version stays on disk, damage is deleted.
///
/// Upstream: `disk_refuse.zig:5  pub fn refused`.
fn refused(d: &mut Disk<'_>, name: &str, err: &Error) {
    if matches!(err, Error::UnsupportedSessionVersion) {
        d.stats.old_format += 1;
        return;
    }
    d.stats.bad += 1;
    let _ = std::fs::remove_file(d.dir.path().join(name));
}

impl Disk<'_> {
    /// Deletes a file without dependents (an error when one stacks on it).
    ///
    /// Upstream: `disk.zig:566  pub fn remove`.
    ///
    /// # Errors
    /// [`Error::HasDependents`].
    pub fn remove(&mut self, key: Digest) -> Result<(), Error> {
        let Some(&id) = self.by_key.get(&key) else {
            return Ok(());
        };
        let r = self.recs[id as usize];
        if r.refs > 0 {
            return Err(Error::HasDependents);
        }
        if r.base != NONE {
            self.recs[r.base as usize].refs -= 1;
        }
        self.unlink(id);
        self.by_key.remove(&key);
        self.used -= r.charge;
        self.recs[id as usize].live = false;
        let _ = std::fs::remove_file(self.dir.path().join(Disk::file_name(key, "tfs")));
        self.free_recs.push(id);
        Ok(())
    }

    /// Deletes least recently used files without dependents while over budget;
    /// their keys go to `out`.
    ///
    /// Upstream: `disk.zig:582  pub fn trim`.
    ///
    /// # Errors
    /// [`Error::HasDependents`] from a removal.
    pub fn trim(&mut self, out: &mut Vec<Digest>) -> Result<(), Error> {
        let mut id = self.oldest;
        while self.used > self.opts.budget && id != NONE {
            let next = self.recs[id as usize].newer;
            if self.recs[id as usize].refs == 0 {
                let key = self.recs[id as usize].key;
                self.remove(key)?;
                out.push(key);
                self.stats.evicted += 1;
                id = self.oldest; // a removed file may free its base
                continue;
            }
            id = next;
        }
        Ok(())
    }

    /// Indexes the directory on restart: drops `.tmp` and bad files, keeps other
    /// versions' unread, bases before deltas.
    ///
    /// Upstream: `disk.zig:444  pub fn scan`.
    ///
    /// # Errors
    /// The directory's or an index insertion's refusal.
    pub fn scan(&mut self, out: &mut Vec<Found>) -> Result<(), Error> {
        let entries = std::fs::read_dir(self.dir.path()).map_err(Error::Io)?;
        for entry in entries {
            let entry = entry.map_err(Error::Io)?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.ends_with(".tmp") {
                let _ = std::fs::remove_file(entry.path());
                continue;
            }
            if !name.ends_with(".tfs") {
                continue;
            }
            match self.found(&name) {
                Ok(f) => out.push(f),
                Err(e) => refused(self, &name, &e),
            }
        }
        out.sort_by(|a, b| {
            a.mtime
                .cmp(&b.mtime)
                .then(a.head.first_page.cmp(&b.head.first_page))
        });
        let mut i = 0;
        while i < out.len() {
            let f = &out[i];
            let base = if f.head.has_base() { Some(f.head.base) } else { None };
            let mut bad = base.is_some_and(|b| !self.by_key.contains_key(&b));
            let charged = match crate::session_disk_charge::charge_head(&f.head, f.size) {
                Ok(c) => c,
                Err(_) => {
                    bad = true;
                    0
                }
            };
            if bad {
                self.stats.bad += 1;
                let _ = std::fs::remove_file(
                    self.dir.path().join(Disk::file_name(f.head.key, "tfs")),
                );
                out.remove(i);
                continue;
            }
            let head = f.head;
            self.add(
                head.key,
                base,
                head.tag,
                head.kind,
                head.pos,
                head.first_page,
                head.npages,
                f.size,
                charged,
            )?;
            i += 1;
        }
        Ok(())
    }

    /// One named file indexed: its header, identity and checked ids.
    ///
    /// Upstream: `disk.zig:492  fn found`.
    ///
    /// # Errors
    /// The open's or header's refusal, [`Error::Foreign`] for another model or
    /// rank, [`Error::Truncated`] under the header's total, or a bad ids segment
    /// or digest.
    fn found(&mut self, name: &str) -> Result<Found, Error> {
        use std::os::fd::AsRawFd;
        let opened = self.open_file(name, false)?;
        let fd = opened.file.as_raw_fd();
        let lay = self.read_head(&opened.file)?;
        let h = lay.head;
        if Disk::file_name(h.key, "tfs") != name {
            return Err(Error::BadHeader);
        }
        if h.compat != self.opts.compat || h.rank != self.opts.rank || h.world != self.opts.world {
            return Err(Error::Foreign);
        }
        let md = opened.file.metadata().map_err(Error::Io)?;
        if md.len() < h.total {
            return Err(Error::Truncated);
        }
        let seg = lay.find(format::SegKind::IDS, b"ids").ok_or(Error::BadHeader)?;
        let rows = u64::from(h.first_page) * u64::from(h.page);
        if seg.nbytes % 4 != 0 || h.pos < rows || seg.nbytes / 4 != h.pos - rows {
            return Err(Error::BadHeader);
        }
        let mut ids = vec![0i32; (seg.nbytes / 4) as usize];
        let sb = self.staging.get();
        for ci in 0..seg.nchunks {
            let c = seg.chunk_at(ci);
            let buf = self.staging.buf(sb);
            let read = pread_all(fd, &mut buf[..c.span as usize], c.off);
            let ok = read.is_ok() && {
                use sha2::{Digest, Sha256};
                let d: [u8; 32] = Sha256::digest(&buf[..c.data as usize]).into();
                d == lay.digests[(seg.first_digest + ci) as usize]
            };
            if !ok {
                self.staging.put(sb);
                return Err(if read.is_err() { Error::Truncated } else { Error::ChecksumMismatch });
            }
            let at = ci as usize * seg.chunk as usize / 4;
            for k in 0..c.data as usize / 4 {
                ids[at + k] = i32::from_ne_bytes(buf[4 * k..][..4].try_into().expect("4 bytes"));
            }
        }
        self.staging.put(sb);
        let mtime = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as i64)
            .unwrap_or(0);
        Ok(Found { head: h, size: md.len(), mtime, ids })
    }
}

impl Drop for Disk<'_> {
    fn drop(&mut self) {
        self.lanes.shutdown();
    }
}

#[cfg(test)]
mod index_tests {
    use super::*;
    use crate::session_pagestore::{Error as StoreError, PageStore};

    struct NoStore;

    impl PageStore for NoStore {
        fn read(&mut self, _fam: u32, _pages: &[u32], _dst: &mut [u8]) -> Result<(), StoreError> {
            Ok(())
        }
        fn write(&mut self, _fam: u32, _pages: &[u32], _src: &[u8]) -> Result<(), StoreError> {
            Ok(())
        }
        fn copy_page(&mut self, _fam: u32, _src: u32, _dst: u32) -> Result<(), StoreError> {
            Ok(())
        }
        fn fence(&mut self) -> Result<u64, StoreError> {
            Ok(0)
        }
        fn wait_fence(&mut self, _token: u64) -> Result<(), StoreError> {
            Ok(())
        }
        fn publish(&mut self) -> Result<(), StoreError> {
            Ok(())
        }
    }

    fn src<'a>(
        key: u8,
        base: Option<u8>,
        first_page: u32,
        npages: u32,
        store: &'a mut NoStore,
    ) -> WriteSrc<'a> {
        WriteSrc {
            key: [key; 16],
            base: base.map(|b| [b; 16]),
            tag: 0,
            kind: 0,
            page: 256,
            pos: 1024,
            first_page,
            npages,
            ids: &[],
            store,
            fence: 0,
            families: &[],
            pages: &[],
            blobs: &[],
            measure: 0,
        }
    }

    /// The port adds this walk (upstream's rides the unported disk tests):
    /// registration links the LRU order and the base chain, a touch moves the
    /// chain newest-first, and a restore's extents are base first.
    #[test]
    fn records_chain_and_lru_order_follow_registration_and_touch() {
        let mut store = NoStore;
        let root = std::env::temp_dir().join(format!("tf-disk-index-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let mut d = Disk::open(Options { root: &root_text, world: 1, ..Options::default() }).unwrap();
        let a = d.register(&src(1, None, 0, 2, &mut store), 100).unwrap();
        let b = d.register(&src(2, Some(1), 2, 4, &mut store), 50).unwrap();
        assert_eq!((a, b), (0, 1));
        assert_eq!(d.get([2; 16]).unwrap().base, 0);
        assert_eq!(d.get([2; 16]).unwrap().depth, 2);
        assert_eq!(d.get([1; 16]).unwrap().refs, 1);
        assert_eq!(d.used, 150);
        assert_eq!((d.oldest, d.newest), (0, 1));
        d.touch([2; 16]);
        // the delta then its base end up newest, so the base is newest
        assert_eq!((d.oldest, d.newest), (1, 0));
        d.reorder([2; 16]);
        assert_eq!(d.newest, 1);
        assert_eq!(
            d.extents([2; 16]).unwrap(),
            [
                Extent { key: [1; 16], first_page: 0, lo: 0, hi: 2 },
                Extent { key: [2; 16], first_page: 2, lo: 2, hi: 4 }
            ]
        );
        assert!(matches!(d.extents([9; 16]).err(), Some(Error::FileNotFound)));
        // a delta whose base the index does not hold refuses
        assert!(matches!(d.register(&src(3, Some(9), 0, 2, &mut store), 10).err(), Some(Error::NoBase)));
        drop(d);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk too: a planned park encodes its header into staging and reads it back.
    #[test]
    fn a_planned_header_round_trips_through_the_file() {
        let mut store = NoStore;
        let root = std::env::temp_dir().join(format!("tf-disk-plan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let d = Disk::open(Options { root: &root_text, world: 1, ..Options::default() }).unwrap();
        let fams = [crate::session_pool::Family { name: "comp", ratio: 2, row_bytes: 8, split: false }];
        let pages = [&[1u32, 2, 3][..]];
        let mut src = src(7, None, 0, 4, &mut store);
        src.ids = &[1, 2, 3, 4, 5];
        src.families = &fams;
        src.pages = &pages;
        src.blobs = &[Blob { name: "taps", bytes: &[9; 4] }];
        let mut lay = d.plan(&src).unwrap();
        assert_eq!(lay.segs.len(), 3);
        assert_eq!(lay.segs[0].kind, format::SegKind::IDS);
        assert_eq!(lay.segs[0].nbytes, 20);
        assert_eq!(lay.segs[1].family, 0);
        assert_eq!(lay.segs[1].nbytes, 3 * 1024);
        assert_eq!(lay.segs[2].kind, format::SegKind::BLOB);
        let opened = d.open_file("head.tfs", true).unwrap();
        let hb = d.staging.get();
        lay.encode(d.staging.buf(hb));
        let span = lay.head_span as usize;
        crate::session_lanes::pwrite_all(std::os::fd::AsRawFd::as_raw_fd(&opened.file), &d.staging.buf(hb)[..span], 0).unwrap();
        d.staging.put(hb);
        let reader = d.open_file("head.tfs", false).unwrap();
        let back = d.read_head(&reader.file).unwrap();
        assert_eq!(back.head.key, [7; 16]);
        assert_eq!(back.head.total, lay.head.total);
        assert_eq!(back.head.charge, lay.head.charge);
        drop(d);
        std::fs::remove_dir_all(&root).unwrap();
    }
    /// A park streams its sections through the lanes, indexes the file, and
    /// the header reads back with the ids and blob intact.
    #[test]
    fn a_park_writes_its_file_and_index() {
        let mut store = NoStore;
        let root = std::env::temp_dir().join(format!("tf-disk-park-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let mut d = Disk::open(Options { root: &root_text, world: 1, ..Options::default() }).unwrap();
        let ids = [1i32, 2, 3];
        let mut src = WriteSrc {
            key: [5; 16],
            base: None,
            tag: 1,
            kind: 0,
            page: 256,
            pos: 512,
            first_page: 0,
            npages: 2,
            ids: &ids,
            store: &mut store,
            fence: 0,
            families: &[],
            pages: &[],
            blobs: &[Blob { name: "taps", bytes: &[9; 4] }],
            measure: 0,
        };
        let total = d.write_file(&mut src).unwrap();
        let name = Disk::file_name([5; 16], "tfs");
        let reader = d.open_file(&name, false).unwrap();
        let lay = d.read_head(&reader.file).unwrap();
        assert_eq!(lay.head.key, [5; 16]);
        assert_eq!(lay.head.pos, 512);
        assert_eq!(lay.head.npages, 2);
        assert_eq!(total, lay.head.total);
        assert_eq!(
            std::fs::metadata(d.dir.path().join(&name)).unwrap().len(),
            total
        );
        let fd = std::os::fd::AsRawFd::as_raw_fd(&reader.file);
        let ids_seg = lay.find(format::SegKind::IDS, b"ids").unwrap();
        let mut got = vec![0u8; ids_seg.nbytes as usize];
        pread_all(fd, &mut got, ids_seg.offset).unwrap();
        let want: Vec<u8> = ids.iter().flat_map(|v| v.to_ne_bytes()).collect();
        assert_eq!(got, want);
        let blob = lay.find(format::SegKind::BLOB, b"taps").unwrap();
        let mut b = vec![0u8; blob.nbytes as usize];
        pread_all(fd, &mut b, blob.offset).unwrap();
        assert_eq!(b, [9; 4]);
        drop(d);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A parked entry restores its blob through the read pump, and a key the
    /// file does not carry is refused.
    #[test]
    fn a_parked_entry_restores_its_blob() {
        let mut store = NoStore;
        let root = std::env::temp_dir().join(format!("tf-disk-restore-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let mut d = Disk::open(Options { root: &root_text, world: 1, ..Options::default() }).unwrap();
        let ids = [1i32, 2, 3];
        let mut src = WriteSrc {
            key: [5; 16],
            base: None,
            tag: 1,
            kind: 0,
            page: 256,
            pos: 512,
            first_page: 0,
            npages: 2,
            ids: &ids,
            store: &mut store,
            fence: 0,
            families: &[],
            pages: &[],
            blobs: &[Blob { name: "taps", bytes: &[9; 4] }],
            measure: 0,
        };
        d.write_file(&mut src).unwrap();
        let ext = Extent { key: [5; 16], first_page: 0, lo: 0, hi: 2 };
        let mut sink_store = NoStore;
        let mut sink = ReadSink {
            store: &mut sink_store,
            families: &[],
            page: 256,
            world: 1,
            rank: 0,
            pages: &[],
        };
        let restored = d.read_file(ext, &mut sink, true).unwrap().unwrap();
        assert_eq!(
            restored.blobs,
            [OwnedBlob { name: "taps".into(), bytes: vec![9; 4] }]
        );
        assert!(d.read_file(ext, &mut sink, false).unwrap().is_none());
        assert!(d
            .read_file(Extent { key: [6; 16], ..ext }, &mut sink, true)
            .is_err());
        drop(d);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A restart scans the parked files back into the index; a removal and a
    /// zero budget then unlink them.
    #[test]
    fn a_restart_scans_and_the_budget_trims() {
        let mut store = NoStore;
        let root = std::env::temp_dir().join(format!("tf-disk-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let mut d = Disk::open(Options { root: &root_text, world: 1, ..Options::default() }).unwrap();
        for k in [1u8, 2] {
            let ids = [1i32, 2];
            let mut src = WriteSrc {
                key: [k; 16],
                base: None,
                tag: 0,
                kind: 0,
                page: 256,
                pos: 2,
                first_page: 0,
                npages: 2,
                ids: &ids,
                store: &mut store,
                fence: 0,
                families: &[],
                pages: &[],
                blobs: &[],
                measure: 0,
            };
            d.write_file(&mut src).unwrap();
        }
        let mut found = Vec::new();
        d.scan(&mut found).unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(d.by_key.len(), 2);
        assert_eq!(found[0].ids, [1, 2]);
        d.remove([1; 16]).unwrap();
        assert!(!d.dir.path().join(Disk::file_name([1; 16], "tfs")).exists());
        d.opts.budget = 0;
        let mut out = Vec::new();
        d.trim(&mut out).unwrap();
        assert_eq!(out, [[2; 16]]);
        assert!(d.by_key.is_empty());
        assert_eq!(d.stats.evicted, 1);
        assert!(!d.dir.path().join(Disk::file_name([2; 16], "tfs")).exists());
        drop(d);
        std::fs::remove_dir_all(&root).unwrap();
    }

}


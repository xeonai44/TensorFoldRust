//! The NVMe tier's records: what a park writes, what a restore reads, and the
//! index bookkeeping (the `Disk` itself follows with its file I/O).
//!
//! Port of `zig/src/sessions/disk.zig`'s type declarations (598 lines: this is
//! the first slice, with `disk_charge`).

use crate::session_pagestore::PageStore;
use crate::session_pool::Family;
use crate::session_prefix::Digest;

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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A delta names a base the index does not hold.
    NoBase,
    /// A key the index does not hold.
    FileNotFound,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoBase => "NoBase",
            Error::FileNotFound => "FileNotFound",
        })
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
    /// An empty index under `opts`.
    ///
    /// Upstream: the fields `Disk.open` installs (disk.zig:145).
    pub fn new(opts: Options<'a>) -> Disk<'a> {
        Disk {
            opts,
            recs: Vec::new(),
            free_recs: Vec::new(),
            by_key: std::collections::HashMap::new(),
            oldest: NONE,
            newest: NONE,
            used: 0,
            stats: Stats::default(),
        }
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
        let mut d = Disk::new(Options { world: 1, ..Options::default() });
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
        assert_eq!(d.extents([9; 16]).err(), Some(Error::FileNotFound));
        // a delta whose base the index does not hold refuses
        assert_eq!(d.register(&src(3, Some(9), 0, 2, &mut store), 10).err(), Some(Error::NoBase));
    }
}

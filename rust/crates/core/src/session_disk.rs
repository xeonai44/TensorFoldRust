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

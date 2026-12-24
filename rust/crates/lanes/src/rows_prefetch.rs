//! Disk states read ahead on an I/O thread while their request waits: files
//! checked into host memory, scattered later.
//!
//! Port of `zig/src/core/rows_prefetch.zig` (518 lines): the limits, the
//! read plan and piece records first; the thread and the I/O worker follow.

use std::sync::atomic::AtomicBool;

use tensorfold_core::rows_chain::Name;
use tensorfold_core::rows_file::{self, Kind};
use tensorfold_core::rows_image::{self, Range};

use crate::prompt_cache::Snapshots;
use crate::rows_store::{Error, Rows, State};

/// The reads held at once (`TENSORFOLD_RESTORE_PREFETCH`, 0: off), their
/// bytes, and a request's wait for its read.
///
/// Upstream: `rows_prefetch.zig:14  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub reads: usize,
    pub bytes: u64,
    pub wait_ns: i128,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            reads: 2,
            bytes: 16 << 30,
            wait_ns: 30 * 1_000_000_000,
        }
    }
}

impl Limits {
    /// Reads the bounds from the environment; a malformed value keeps its
    /// default.
    ///
    /// Upstream: `rows_prefetch.zig:20  pub fn fromEnv`.
    pub fn from_env() -> Limits {
        let env = |name: &str| std::env::var(name).unwrap_or_default();
        Limits::from_text(
            &env("TENSORFOLD_RESTORE_PREFETCH"),
            &env("TENSORFOLD_RESTORE_PREFETCH_GIB"),
            &env("TENSORFOLD_RESTORE_PREFETCH_MS"),
        )
    }

    /// Each bound from its text: whole numbers (reads, GiB, milliseconds);
    /// anything else keeps its default.
    ///
    /// Upstream: `rows_prefetch.zig:25  pub fn fromText`.
    pub fn from_text(reads: &str, gib: &str, ms: &str) -> Limits {
        let mut l = Limits::default();
        if let Some(n) = whole(reads) {
            l.reads = n.min(1 << 16) as usize;
        }
        if let Some(n) = whole(gib) {
            l.bytes = n.min(1 << 24) << 30;
        }
        if let Some(n) = whole(ms) {
            l.wait_ns = n.min(1 << 40) as i128 * 1_000_000;
        }
        l
    }
}

fn whole(text: &str) -> Option<u64> {
    let t = text.trim_matches([' ', '\t']);
    let first = t.bytes().next()?;
    if !first.is_ascii_digit() {
        return None;
    }
    t.parse::<u64>().ok()
}

/// One file a state's read takes: name, kind, position, payload, its image
/// ranges and its place in a read's buffer.
///
/// Upstream: `rows_prefetch.zig:47  pub const Piece`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Piece {
    pub name: Name,
    pub kind: Kind,
    pub at: u32,
    pub len: u64,
    pub first: usize,
    pub end: usize,
    pub off: u64,
}

/// Every file a disk state's read takes, in the order `read` scatters them,
/// with their ranges of its image.
///
/// Upstream: `rows_prefetch.zig:50  pub const Plan`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub pieces: Vec<Piece>,
    pub ranges: Vec<Range>,
    /// A read-ahead buffer's bytes: each payload at an aligned offset.
    pub bytes: u64,
}

fn align_up(len: u64) -> u64 {
    len.next_multiple_of(rows_file::ALIGNMENT as u64)
}

impl Plan {
    /// The files of state `s`: its blocks, then its own file.
    ///
    /// Upstream: `rows_prefetch.zig:57  pub fn of`.
    pub fn of<F: Snapshots>(
        r: &Rows,
        family: &mut F,
        s: &State,
    ) -> Result<Plan, Error> {
        let parts = r.parts(family, s.at)?;
        let mut wants = Vec::new();
        r.block_names(&parts, &s.tokens, &s.spans, &s.starts, s.at, &mut wants)?;
        let mut pieces = Vec::new();
        let mut ranges: Vec<Range> = Vec::new();
        let mut off: u64 = 0;
        for w in &wants {
            let first = ranges.len();
            rows_image::block_ranges(
                &parts,
                r.keying.block,
                w.window,
                w.k,
                &mut ranges,
            );
            let len = rows_image::total(&ranges[first..]);
            pieces.push(Piece {
                name: w.name,
                kind: Kind::Block,
                at: 0,
                len,
                first,
                end: ranges.len(),
                off,
            });
            off = off.saturating_add(align_up(len));
        }
        let first = ranges.len();
        rows_image::own_ranges(&parts, s.at, r.keying.block, &mut ranges);
        let len = rows_image::total(&ranges[first..]);
        pieces.push(Piece {
            name: s.name,
            kind: Kind::State,
            at: s.at,
            len,
            first,
            end: ranges.len(),
            off,
        });
        off = off.saturating_add(align_up(len));
        Ok(Plan {
            pieces,
            ranges,
            bytes: off,
        })
    }

    /// Releases the plan's slices.
    ///
    /// Upstream: `rows_prefetch.zig:86  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.pieces.clear();
        self.ranges.clear();
        self.bytes = 0;
    }

    pub fn ranges_of(&self, x: Piece) -> &[Range] {
        &self.ranges[x.first..x.end]
    }

    /// Whether `o` reads the same files, each of the same payload.
    ///
    /// Upstream: `rows_prefetch.zig:96  pub fn same`.
    pub fn same(&self, o: &Plan) -> bool {
        if self.pieces.len() != o.pieces.len() {
            return false;
        }
        self.pieces.iter().zip(&o.pieces).all(|(x, y)| {
            x.name == y.name
                && x.kind == y.kind
                && x.at == y.at
                && x.len == y.len
        })
    }
}

/// A file's extension in the store by its kind.
///
/// Upstream: `rows_prefetch.zig:104  pub fn ext`.
pub fn ext(kind: Kind) -> &'static str {
    if kind == Kind::Block { ".blk" } else { ".st" }
}

/// One read's phase.
///
/// Upstream: `rows_prefetch.zig:108  pub const Phase`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Queued,
    Reading,
    Ready,
    Failed,
}

/// One state read ahead: its files, the buffer the I/O thread filled, and
/// what the read found.
///
/// Upstream: `rows_prefetch.zig:111  pub const Read`.
pub struct Read {
    pub name: Name,
    pub plan: Plan,
    pub buf: Vec<u8>,
    pub phase: Phase,
    pub borrowed: bool,
    pub cancel: AtomicBool,
    pub late: bool,
    pub used: bool,
    pub since: i128,
    pub disk: u64,
    pub ns: i128,
    pub err: Option<Error>,
}

impl Read {
    /// The bytes of `p`'s payload in the buffer.
    pub fn payload(&self, p: Piece) -> &[u8] {
        &self.buf[p.off as usize..][..p.len as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port-added walk pins the limits' parsing and the plan alignment.
    #[test]
    fn limits_parse_and_align_the_plan() {
        let l = Limits::from_text("4", "2", "100");
        assert_eq!(l.reads, 4);
        assert_eq!(l.bytes, 2 << 30);
        assert_eq!(l.wait_ns, 100_000_000);
        let d = Limits::from_text("x", " -1", "3ms");
        assert_eq!(d, Limits::default());
        assert_eq!(align_up(0), 0);
        assert_eq!(align_up(1), 16384);
        assert_eq!(align_up(16384), 16384);
        assert_eq!(ext(Kind::Block), ".blk");
        assert_eq!(ext(Kind::State), ".st");
    }
}

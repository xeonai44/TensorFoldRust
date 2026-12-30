//! Checkpoint descriptor owner and bounded Metal storage for exact expert and
//! n-gram residency.
//!
//! Port of `zig/src/families/flashnext/fsr_storage.zig` (139 lines): the
//! host logic of [`Source`] (rolling-read FSR reader over descriptors), the
//! [`Builder`] span resolver (descriptor to file-indexed validated
//! [`Span`]), the [`Pool`] planning records (`experts` catalog + core
//! `fsr_plan::pool` + stride/word table conversion + slab byte extents), the
//! `Ple` default width and buffer sizing, and the `expert` projection mapping.
//! The file carries no inline tests; port-added walks pin these host contracts.
//!
//! Labelled safe-Rust adaptations and device gaps:
//! - `Source.readMany` forwards to `fsr_io_macos.readMany`. The Rust
//!   `FsrReader` trait takes `&self`, while the ported `fsr_io_macos::Source`
//!   needs `&mut File`; the override stays absent (default `None`), so the
//!   core reader runs its per-request loop over the same `rolling_reads = true`
//!   batch width. This is a synchronous fallback, not a different read
//!   contract.
//! - `Builder.span` in upstream borrows `Run`'s live descriptor (`core.file.
//!   File.borrow(e.fd)`). Rust `fsr_file::File::borrow` takes ownership of the
//!   fd and closes it on drop, so this module keeps the descriptor identity and
//!   size through [`BuilderFile`] (callers borrow/map their own handles) and
//!   resolves the same dedup-by-fd, append, inode-indexed `Span` and
//!   `reader.validate` checks.
//! - `Arena` (core ported `fsr_arena::Arena<Source, 9>`), `Pool` Metal
//!   allocations (`fsr_buffer::allocate`, `Run::buffer` uploads),
//!   `Ple` Metal buffers/`rows.Table.gather` (Metal buffer API) and `expert`
//!   returning an `fz.Buf` stay with the unported Metal replay runtime; the
//!   host planning/selection functions they call are ported here.

use std::os::fd::RawFd;

use tensorfold_core::fsr_file::{File, FileError};
use tensorfold_core::fsr_plan::{self, PlanError, Pool as CorePool};
use tensorfold_core::fsr_reader::{self as reader, FsrReader, ReadError, Span};
use tensorfold_core::fsr_rows::Shard;

use crate::prompt::PMAX;
use crate::sources::LAYERS;

/// The most experts per routed layer (upstream `catalog.experts(..., 512, mtp)`).
pub const EXPERTS: usize = 512;
/// The PLE shard count and embedding width (upstream `catalog.ple(..., 128, 160, w[0], w[1])`).
pub const PLE_SHARDS: usize = 128;
pub const PLE_WIDTH: usize = 160;
/// Default PLE width pair `.{ 6, 32 }` (upstream `Ple.init`).
pub const PLE_DEFAULT_WIDTH: [usize; 2] = [6, 32];

/// Upstream: `fsr_storage.zig:14  pub const Source`.
///
/// The FSR reader over the checkpoint's descriptors: each descriptor is read
/// at offset 0 of its [`File`] (they are single-file handles).
pub struct Source<'a> {
    pub files: &'a [File],
}

impl FsrReader for Source<'_> {
    type Error = FileError;

    /// Upstream `Source.rolling_reads = true`.
    const ROLLING_READS: bool = true;

    /// Upstream: `fsr_storage.zig:17  pub fn fileSize`.
    ///
    /// # Errors
    /// [`ReadError::NoFile`] for a descriptor index past `files`.
    fn file_size(&self, which: usize) -> Result<u64, FileError> {
        if which >= self.files.len() {
            return Err(ReadError::NoFile.into());
        }
        self.files[which].file_size(0)
    }

    /// Upstream: `fsr_storage.zig:21  pub fn readAt`.
    ///
    /// # Errors
    /// [`ReadError::NoFile`] for a descriptor index past `files`, or the
    /// file's own read refusal.
    fn read_at(&self, which: usize, out: &mut [u8], offset: u64) -> Result<usize, FileError> {
        if which >= self.files.len() {
            return Err(ReadError::NoFile.into());
        }
        FsrReader::read_at(&self.files[which], 0, out, offset)
    }
}

/// One descriptor an upstream `fz.Run.entry(name)` yields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub fd: RawFd,
    pub at: u64,
    pub len: usize,
}

/// A borrowed descriptor identity and current size (upstream
/// `core.file.File.borrow(e.fd)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuilderFile {
    pub fd: RawFd,
    pub size: u64,
}

/// Upstream: `fsr_storage.zig:31  pub const Builder`.
#[derive(Default, Debug)]
pub struct Builder {
    pub files: Vec<BuilderFile>,
}

impl Builder {
    /// Upstream: `fsr_storage.zig:33  pub fn span`: a descriptor's file index
    /// (deduplicated by fd, appended in first-seen order), the span at
    /// `entry.at` of `entry.len`, validated against the file's size.
    ///
    /// `borrow` resolves a new fd to its borrowed file size (upstream
    /// `core.file.File.borrow(e.fd)`). `entry` is `Run::entry(name)`.
    ///
    /// # Errors
    /// The borrow closure's failure, or [`ReadError`] from `reader.validate`.
    pub fn span<E>(
        &mut self,
        entry: Entry,
        borrow: impl FnOnce(RawFd) -> Result<BuilderFile, E>,
    ) -> Result<Span, BuilderError<E>> {
        let file = match self.files.iter().position(|f| f.fd == entry.fd) {
            Some(i) => i,
            None => {
                let file = borrow(entry.fd).map_err(BuilderError::Borrow)?;
                let at = self.files.len();
                self.files.push(file);
                at
            }
        };
        let span = Span {
            file,
            offset: entry.at,
            length: entry.len,
        };
        reader::validate(span, self.files[file].size, entry.len)
            .map_err(BuilderError::Read)?;
        Ok(span)
    }
}

/// Why [`Builder::span`] refused.
#[derive(Debug)]
pub enum BuilderError<E> {
    Borrow(E),
    Read(ReadError),
}

impl<E: std::fmt::Display> std::fmt::Display for BuilderError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BuilderError::Borrow(e) => e.fmt(f),
            BuilderError::Read(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for BuilderError<E> {}

/// Upstream: `fsr_storage.zig:48  pub const Pool` host plan result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolPlan {
    /// Core `fsr_plan::pool` over the nine component strides.
    pub plan: CorePool,
    /// The nine `u32` stride words uploaded for the kernels: each component's
    /// stride divided by 4 for weights (`i % 3 == 0`) or 2 for scales/biases.
    pub stride_words: [u32; 9],
    /// Each component slab's bytes (`slots * stride`) checked.
    pub slab_bytes: [u64; 9],
    /// The resident-map words (`spans.len` i32 entries).
    pub map_entries: usize,
}

/// Upstream `Pool.init`'s plan: the pool over the routed experts' strides and
/// the kernel stride words/slab extents (Metal allocations excluded).
///
/// # Errors
/// [`PlanError`] from `fsr_plan::pool`, or [`PlanError::Overflow`] for an
/// overflowing slab byte extent.
pub fn pool_plan(
    budget: u64,
    strides: [u64; 9],
    keys: usize,
) -> Result<PoolPlan, PlanError> {
    let plan = fsr_plan::pool(budget, strides, keys, EXPERTS)?;
    let mut stride_words = [0u32; 9];
    let mut slab_bytes = [0u64; 9];
    for i in 0..9 {
        let divisor = if i % 3 == 0 { 4 } else { 2 };
        if strides[i] % divisor != 0 {
            return Err(PlanError::InvalidExpertStride);
        }
        stride_words[i] = u32::try_from(strides[i] / divisor).map_err(|_| PlanError::InvalidExpertStride)?;
        slab_bytes[i] = (plan.slots as u64)
            .checked_mul(strides[i])
            .ok_or(PlanError::Overflow)?;
    }
    Ok(PoolPlan {
        plan,
        stride_words,
        slab_bytes,
        map_entries: keys,
    })
}

/// The component index a projection's buffer sits at:
/// `0 => 0, 1 => 1, 4 => 2`, else `None` (upstream `expert`'s switch).
#[must_use]
pub fn expert_projection(projection: usize) -> Option<usize> {
    match projection {
        0 => Some(0),
        1 => Some(1),
        4 => Some(2),
        _ => None,
    }
}

/// `Pool.component(at, part)`: buffer index `at * 3 + part` of the nine
/// resident expert buffers (upstream `Pool.component`), or `None` when
/// `part >= 3` or the projection has no routed component.
#[must_use]
pub fn expert_buffer(projection: usize, part: usize) -> Option<usize> {
    let at = expert_projection(projection)?;
    (part < 3).then_some(at * 3 + part)
}

/// The `Ple.init` default width pair and maximum ids (upstream `width orelse
/// .{ 6, 32 }`, `maximum = fz.PMAX * 16`).
#[must_use]
pub fn ple_width(width: Option<[usize; 2]>) -> [usize; 2] {
    width.unwrap_or(PLE_DEFAULT_WIDTH)
}

#[must_use]
pub fn ple_maximum() -> usize {
    PMAX * 16
}

/// The `Ple.init` per-component buffer lengths (`maximum * parts[i].length /
/// shards[0].rows`, checked), or `None` for an empty shard list / zero rows.
#[must_use]
pub fn ple_buffer_lengths(shards: &[Shard]) -> Option<[usize; 3]> {
    let first = shards.first()?;
    if first.rows == 0 {
        return None;
    }
    let maximum = ple_maximum();
    let mut out = [0usize; 3];
    for (i, part) in first.parts.iter().enumerate() {
        out[i] = maximum.checked_mul(part.length)? / first.rows;
    }
    Some(out)
}

/// The fixed PLE buffers' entry counts: `starts` is `8 * 4` bytes of u32s and
/// `ids` is `maximum * 4` bytes (upstream `Ple.init`).
#[must_use]
pub fn ple_starts_words() -> usize {
    8
}

#[must_use]
pub fn ple_ids_words() -> usize {
    ple_maximum()
}

/// The layer count the `Pool.init` catalog walks (upstream `fz.LAYERS`).
#[must_use]
pub fn routed_layers() -> usize {
    LAYERS
}

/// The `Ple` table's max ids and shard recipe (upstream constants).
#[must_use]
pub fn ple_recipe() -> (usize, usize, usize) {
    (PLE_SHARDS, PLE_WIDTH, ple_maximum())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_file(name: &str, data: &[u8]) -> (PathBuf, File) {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "tf-flashnext-fsr-storage-{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, data).unwrap();
        let file = File::open(&path).unwrap();
        (path, file)
    }

    /// Port-added: `Source` reports `rolling_reads`, checks descriptor bounds
    /// with `NoFile`, and reads positional bytes from its files.
    #[test]
    fn source_reads_descriptors_and_refuses_missing_ones() {
        let (p0, f0) = temp_file("a", b"abcdef");
        let (p1, f1) = temp_file("b", b"0123456789");
        let files = [f0, f1];
        let source = Source { files: &files };
        const { assert!(<Source<'_> as FsrReader>::ROLLING_READS); }
        assert_eq!(source.file_size(0), Ok(6));
        assert_eq!(source.file_size(1), Ok(10));
        assert_eq!(source.file_size(2), Err(ReadError::NoFile.into()));
        let mut buf = [0u8; 3];
        assert_eq!(source.read_at(1, &mut buf, 4), Ok(3));
        assert_eq!(&buf, b"456");
        assert_eq!(source.read_at(2, &mut buf, 0), Err(ReadError::NoFile.into()));
        assert_eq!(source.read_many(&mut [], &mut reader::Stats::default()), None);
        // reader.read walks the same span through Source
        let mut whole = [0u8; 4];
        reader::read(
            &source,
            Span {
                file: 0,
                offset: 2,
                length: 4,
            },
            &mut whole,
        )
        .unwrap();
        assert_eq!(&whole, b"cdef");
        assert_eq!(
            reader::read(
                &source,
                Span {
                    file: 0,
                    offset: 4,
                    length: 4,
                },
                &mut whole,
            ),
            Err(ReadError::InvalidTensorSpan.into())
        );
        std::fs::remove_file(p0).unwrap();
        std::fs::remove_file(p1).unwrap();
    }

    /// Port-added: `Builder.span` deduplicates descriptors by fd in
    /// first-seen order, appends new files once, builds the file-indexed span
    /// and validates it against the file size.
    #[test]
    fn builder_spans_dedup_by_fd_and_validate() {
        let mut b = Builder::default();
        let e1 = Entry { fd: 7, at: 10, len: 20 };
        let e2 = Entry { fd: 7, at: 30, len: 5 };
        let e3 = Entry { fd: 9, at: 0, len: 4 };
        let s1 = b
            .span(e1, |fd| -> Result<BuilderFile, ()> {
                assert_eq!(fd, 7);
                Ok(BuilderFile { fd: 7, size: 100 })
            })
            .unwrap();
        assert_eq!(s1, Span { file: 0, offset: 10, length: 20 });
        let s2 = b
            .span(e2, |_| -> Result<BuilderFile, ()> { panic!("reused fd must not borrow again") })
            .unwrap();
        assert_eq!(s2.file, 0);
        let s3 = b
            .span(e3, |fd| Ok::<_, &'static str>(BuilderFile { fd, size: 4 }))
            .unwrap();
        assert_eq!(s3, Span { file: 1, offset: 0, length: 4 });
        assert_eq!(b.files.len(), 2);
        assert_eq!(b.files[1], BuilderFile { fd: 9, size: 4 });
        // past the end, zero length, and a bad borrow all refuse
        let bad = Entry { fd: 7, at: 90, len: 20 };
        assert!(matches!(
            b.span(bad, |_| -> Result<BuilderFile, ()> { unreachable!() }),
            Err(BuilderError::Read(ReadError::InvalidTensorSpan))
        ));
        let zero = Entry { fd: 7, at: 0, len: 0 };
        assert!(matches!(
            b.span(zero, |_| -> Result<BuilderFile, ()> { unreachable!() }),
            Err(BuilderError::Read(ReadError::InvalidTensorSpan))
        ));
        let other = Entry { fd: 11, at: 0, len: 1 };
        assert!(matches!(
            b.span(other, |_| Err("nope")),
            Err(BuilderError::Borrow("nope"))
        ));
        assert_eq!(b.files.len(), 2);
    }

    /// Port-added: `pool_plan` builds the core pool, divides weight strides by
    /// 4 and scale/bias strides by 2, checks slab extents and keeps the map
    /// entry count.
    #[test]
    fn pool_plan_words_slabs_and_map_entries() {
        // 9 components of 8 KiB expert stride (73,728-byte union); a 64 MiB budget over 1024 keys.
        let strides = [8192u64; 9];
        let plan = pool_plan(64 << 20, strides, 1024).unwrap();
        assert_eq!(plan.map_entries, 1024);
        for i in 0..9 {
            assert_eq!(plan.stride_words[i], if i % 3 == 0 { 2048 } else { 4096 });
            assert_eq!(plan.slab_bytes[i], plan.plan.slots as u64 * 8192);
            assert_eq!(plan.slab_bytes[i] % strides[i], 0);
        }
        // mixed strides keep each component's own size and alignment
        let mixed = [4096, 2048, 2048, 8192, 4096, 4096, 1024, 512, 512];
        let p2 = pool_plan(64 << 20, mixed, 1024).unwrap();
        assert_eq!(&p2.stride_words, &[1024, 1024, 1024, 2048, 2048, 2048, 256, 256, 256]);
        assert!(p2.plan.slots > 0);
        // misaligned weight stride (not /4) refuses
        let mut bad = strides;
        bad[0] = 2 * 3;
        assert_eq!(pool_plan(64 << 20, bad, 1024).err(), Some(PlanError::InvalidExpertStride));
        // too-small budget refuses through core pool
        assert!(pool_plan(1, strides, 1024).is_err());
        assert_eq!(routed_layers(), 48);
    }

    /// Port-added: `Pool.component`/`expert` projection mapping (0->0, 1->1,
    /// 4->2, other None) over the nine component buffers.
    #[test]
    fn expert_projection_maps_only_gate_up_down() {
        assert_eq!(expert_buffer(0, 0), Some(0));
        assert_eq!(expert_buffer(0, 2), Some(2));
        assert_eq!(expert_buffer(1, 1), Some(4));
        assert_eq!(expert_buffer(4, 2), Some(8));
        assert_eq!(expert_buffer(4, 3), None);
        assert_eq!(expert_buffer(2, 0), None);
        assert_eq!(expert_projection(3), None);
    }

    /// Port-added: PLE width default and per-component buffer lengths.
    #[test]
    fn ple_recipe_defaults_and_buffer_lengths() {
        assert_eq!(ple_width(None), [6, 32]);
        assert_eq!(ple_width(Some([4, 16])), [4, 16]);
        assert_eq!(ple_maximum(), 8192 * 16);
        assert_eq!(ple_starts_words(), 8);
        assert_eq!(ple_ids_words(), 8192 * 16);
        assert_eq!(ple_recipe(), (128, 160, 8192 * 16));
        let shards = [Shard {
            rows: 8,
            parts: [
                Span {
                    file: 0,
                    offset: 0,
                    length: 8 * 3,
                },
                Span {
                    file: 0,
                    offset: 0,
                    length: 8 * 2,
                },
                Span {
                    file: 0,
                    offset: 0,
                    length: 8,
                },
            ],
        }];
        assert_eq!(
            ple_buffer_lengths(&shards),
            Some([8192 * 16 * 3, 8192 * 16 * 2, 8192 * 16])
        );
        assert_eq!(ple_buffer_lengths(&[]), None);
    }
}

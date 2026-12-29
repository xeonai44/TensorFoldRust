//! Exact bounded positional reads; cache-bypass policy is enforced by the
//! platform file owner.
//!
//! Port of `zig/src/core/fsr/reader.zig` (124 lines). The file source is the
//! [`FsrReader`] trait (upstream's `anytype` with `fileSize`/`readAt` and the
//! optional `readMany`/`rolling_reads` declarations as defaulted methods).

/// One tensor's place in a file (upstream reader.zig:3 Span).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub file: usize,
    pub offset: u64,
    pub length: usize,
}

/// One bounded read (upstream reader.zig:4 Request).
pub struct Request<'a> {
    pub span: Span,
    pub destination: &'a mut [u8],
}

/// The largest single read request.
pub const MAX_READ_BYTES: usize = 4 * 1024 * 1024;
/// The proactive queue's width.
pub const WIDTH: usize = 9;
/// Bounded request metadata lets the asynchronous queue refill across
/// component groups.
pub const BATCH_WIDTH: usize = 8 * WIDTH;
pub const UNCHECKED: u64 = u64::MAX;

/// The counters a batch keeps (upstream reader.zig:10 Stats).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub calls: u64,
    pub bytes: u64,
    pub logical_bytes: u64,
    pub size_checks: u64,
}

/// The reader refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadError {
    InvalidTensorSpan,
    ShortRead,
    InvalidReadCount,
    CheckpointChanged,
    InvalidExpertComponents,
    NoFile,
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ReadError::InvalidTensorSpan => "InvalidTensorSpan",
            ReadError::ShortRead => "ShortRead",
            ReadError::InvalidReadCount => "InvalidReadCount",
            ReadError::CheckpointChanged => "CheckpointChanged",
            ReadError::InvalidExpertComponents => "InvalidExpertComponents",
            ReadError::NoFile => "NoFile",
        })
    }
}

impl std::error::Error for ReadError {}

/// The file source: its size and positional reads (upstream's `reader`).
pub trait FsrReader {
    /// The source's own failure joins the read refusals.
    type Error: From<ReadError>;

    /// Upstream's `pub const rolling_reads = true` declaration: a rolling
    /// source queues `BATCH_WIDTH` requests before flushing, every other
    /// source `WIDTH` (reader.zig:62).
    const ROLLING_READS: bool = false;

    fn file_size(&self, file: usize) -> Result<u64, Self::Error>;
    fn read_at(
        &self,
        file: usize,
        buf: &mut [u8],
        offset: u64,
    ) -> Result<usize, Self::Error>;

    /// A batched read, when the source has one (upstream's optional
    /// `readMany`): None runs the per-request loop.
    fn read_many(
        &self,
        _requests: &mut [Request<'_>],
        _stats: &mut Stats,
    ) -> Option<Result<(), Self::Error>> {
        None
    }
}

/// The span fits the file and the destination (upstream reader.zig:12
/// validate).
pub fn validate(span: Span, size: u64, destination: usize) -> Result<(), ReadError> {
    if span.length == 0 || span.length != destination {
        return Err(ReadError::InvalidTensorSpan);
    }
    let end = span
        .offset
        .checked_add(span.length as u64)
        .ok_or(ReadError::InvalidTensorSpan)?;
    if end > size || end > i64::MAX as u64 {
        return Err(ReadError::InvalidTensorSpan);
    }
    Ok(())
}

/// Read a whole span, retrying short successful reads and refusing zero progress; the
/// file's size is checked again after (upstream reader.zig:19 read).
pub fn read<R: FsrReader + ?Sized>(reader: &R, span: Span, destination: &mut [u8]) -> Result<(), R::Error> {
    let size = reader.file_size(span.file)?;
    validate(span, size, destination.len())?;
    let mut done: usize = 0;
    while done < destination.len() {
        let n = reader.read_at(span.file, &mut destination[done..], span.offset + done as u64)?;
        if n == 0 {
            return Err(ReadError::ShortRead.into());
        }
        if n > destination.len() - done {
            return Err(ReadError::InvalidReadCount.into());
        }
        done += n;
    }
    if reader.file_size(span.file)? != size {
        return Err(ReadError::CheckpointChanged.into());
    }
    Ok(())
}

/// Read every component of one expert; all are filled before the caller may publish the
/// address-map entry (upstream reader.zig:33 expert).
pub fn expert<R: FsrReader + ?Sized>(
    reader: &R,
    spans: &[Span],
    destinations: &mut [&mut [u8]],
) -> Result<(), R::Error> {
    if spans.is_empty() || spans.len() != destinations.len() {
        return Err(ReadError::InvalidExpertComponents.into());
    }
    for (span, dst) in spans.iter().zip(destinations.iter()) {
        validate(*span, reader.file_size(span.file)?, dst.len())?;
    }
    for (span, dst) in spans.iter().zip(destinations.iter_mut()) {
        read(reader, *span, dst)?;
    }
    Ok(())
}

/// One job's ticket: the expert it reads and the slab slot it lands in
/// (upstream's `job.ticket`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ticket {
    pub key: usize,
    pub slot: usize,
}

/// One batch job.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Job {
    pub ticket: Ticket,
}

/// A queued request: the span and where in the slabs it lands.
#[derive(Clone, Copy, Debug)]
struct Pending {
    span: Span,
    slab: usize,
    start: usize,
    len: usize,
}

/// One contiguous run of a part's spans.
#[derive(Clone, Copy, Debug)]
struct Run {
    span: Span,
    slab: usize,
    start: usize,
}

/// One bounded batch of nine-component experts (upstream reader.zig:40
/// batch).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn batch<R: FsrReader + ?Sized>(
    source: &R,
    jobs: &[Job],
    experts: &[[Span; 9]],
    strides: [usize; 9],
    slabs: &mut [&mut [u8]; 9],
    sizes: &mut [u64],
    stats: &mut Stats,
) -> Result<(), R::Error> {
    batch_of(source, jobs, experts, strides, slabs, sizes, stats)
}

/// A batch of `C`-component experts: every file validated before any read, then all
/// lengths checked again before publication (upstream reader.zig:44 batchOf).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn batch_of<const C: usize, R: FsrReader + ?Sized>(
    source: &R,
    jobs: &[Job],
    experts: &[[Span; C]],
    strides: [usize; C],
    slabs: &mut [&mut [u8]; C],
    sizes: &mut [u64],
    stats: &mut Stats,
) -> Result<(), R::Error> {
    const { assert!(C > 0, "an expert needs at least one stored component") };
    if jobs.is_empty() {
        return Ok(());
    }
    sizes.fill(UNCHECKED);
    for job in jobs {
        for span in &experts[job.ticket.key] {
            if span.file >= sizes.len() {
                return Err(ReadError::NoFile.into());
            }
            if sizes[span.file] == UNCHECKED {
                sizes[span.file] = source.file_size(span.file)?;
                stats.size_checks += 1;
            }
            validate(*span, sizes[span.file], span.length)?;
            stats.logical_bytes += span.length as u64;
        }
    }
    let mut requests: Vec<Pending> = Vec::new();
    for part in 0..C {
        let mut current: Option<Run> = None;
        for job in jobs {
            let span = experts[job.ticket.key][part];
            let start = job.ticket.slot * strides[part];
            if let Some(run) = current.as_mut() {
                let contiguous = run.span.file == span.file
                    && run.span.offset + run.span.length as u64 == span.offset
                    && run.start + run.span.length == start
                    && span.length <= MAX_READ_BYTES.saturating_sub(run.span.length);
                if contiguous {
                    run.span.length += span.length;
                    continue;
                }
                enqueue(&mut requests, current.take().expect("set"));
            }
            current = Some(Run {
                span,
                slab: part,
                start,
            });
        }
        if let Some(run) = current {
            enqueue(&mut requests, run);
        }
    }
    // Upstream queues at most `batch_width` (rolling) or `width`
    // (otherwise) requests before flushing (reader.zig:61-62, 93).
    let limit = if R::ROLLING_READS { BATCH_WIDTH } else { WIDTH };
    for group in requests.chunks(limit) {
        flush_pending(source, slabs, group, stats)?;
    }
    for (file, size) in sizes.iter().enumerate() {
        if *size != UNCHECKED {
            let actual = source.file_size(file)?;
            stats.size_checks += 1;
            if actual != *size {
                return Err(ReadError::CheckpointChanged.into());
            }
        }
    }
    Ok(())
}

/// Split one run into the queue's bounded requests (upstream reader.zig:92
/// enqueue).
fn enqueue(requests: &mut Vec<Pending>, run: Run) {
    let mut at: usize = 0;
    while at < run.span.length {
        let n = MAX_READ_BYTES.min(run.span.length - at);
        requests.push(Pending {
            span: Span {
                file: run.span.file,
                offset: run.span.offset + at as u64,
                length: n,
            },
            slab: run.slab,
            start: run.start + at,
            len: n,
        });
        at += n;
    }
}

/// One request's read, counting each call (the per-request loop of
/// upstream reader.zig:106 flush).
fn read_into<R: FsrReader + ?Sized>(
    source: &R,
    span: Span,
    destination: &mut [u8],
    stats: &mut Stats,
) -> Result<(), R::Error> {
    let mut at: usize = 0;
    while at < destination.len() {
        let n = source.read_at(span.file, &mut destination[at..], span.offset + at as u64)?;
        stats.calls += 1;
        if n == 0 {
            return Err(ReadError::ShortRead.into());
        }
        if n > destination.len() - at {
            return Err(ReadError::InvalidReadCount.into());
        }
        stats.bytes += n as u64;
        at += n;
    }
    Ok(())
}

/// Read a slice of requests, one at a time (upstream reader.zig:106 flush
/// without a batched source).
pub fn flush<R: FsrReader + ?Sized>(
    source: &R,
    requests: &mut [Request<'_>],
    stats: &mut Stats,
) -> Result<(), R::Error> {
    if requests.is_empty() {
        return Ok(());
    }
    if let Some(result) = source.read_many(requests, stats) {
        return result;
    }
    for request in requests.iter_mut() {
        read_into(source, request.span, request.destination, stats)?;
    }
    Ok(())
}

/// Flush one bounded group of queued slab reads, calling the source's
/// `readMany` when present and the `readAt` loop otherwise
/// (upstream reader.zig:106 flush). Cards the group's disjoint slab
/// destinations with safe splits; order is the queue's order.
fn flush_pending<R: FsrReader + ?Sized, const C: usize>(
    source: &R,
    slabs: &mut [&mut [u8]; C],
    group: &[Pending],
    stats: &mut Stats,
) -> Result<(), R::Error> {
    let mut destinations: Vec<Option<&mut [u8]>> =
        (0..group.len()).map(|_| None).collect();
    for (part, slab) in slabs.iter_mut().enumerate() {
        let mut items: Vec<(usize, usize, usize)> = group
            .iter()
            .enumerate()
            .filter(|(_, p)| p.slab == part)
            .map(|(i, p)| (p.start, p.len, i))
            .collect();
        items.sort_by_key(|(start, _, _)| *start);
        if items.is_empty() {
            continue;
        }
        let mut rest: &mut [u8] = slab;
        let mut cursor = 0usize;
        for (start, len, index) in items {
            let (_, tail) = rest.split_at_mut(start - cursor);
            let (piece, tail) = tail.split_at_mut(len);
            rest = tail;
            cursor = start + len;
            destinations[index] = Some(piece);
        }
    }
    let mut requests: Vec<Request<'_>> = Vec::with_capacity(group.len());
    for (p, destination) in group.iter().zip(destinations.iter_mut()) {
        requests.push(Request {
            span: p.span,
            destination: destination.take().expect("a pending slab destination"),
        });
    }
    flush(source, &mut requests, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An in-memory file set.
    struct Memory {
        files: Vec<Vec<u8>>,
        reads: std::cell::Cell<usize>,
    }

    impl FsrReader for Memory {
        type Error = ReadError;
        fn file_size(&self, file: usize) -> Result<u64, ReadError> {
            self.files
                .get(file)
                .map(|f| f.len() as u64)
                .ok_or(ReadError::NoFile)
        }
        fn read_at(&self, file: usize, buf: &mut [u8], offset: u64) -> Result<usize, ReadError> {
            self.reads.set(self.reads.get() + 1);
            let data = &self.files[file][offset as usize..];
            let n = buf.len().min(data.len());
            buf[..n].copy_from_slice(&data[..n]);
            Ok(n)
        }
    }

    fn memory() -> Memory {
        Memory {
            files: vec![(0..64).collect(), (100..164).collect()],
            reads: std::cell::Cell::new(0),
        }
    }

    #[test]
    fn a_span_reads_exactly_and_refuses_a_mismatch() {
        let m = memory();
        let mut out = [0u8; 8];
        read(&m, Span { file: 0, offset: 4, length: 8 }, &mut out).unwrap();
        assert_eq!(out, [4, 5, 6, 7, 8, 9, 10, 11]);
        // the destination must equal the span's length
        assert_eq!(
            read(&m, Span { file: 0, offset: 0, length: 8 }, &mut out[..4]).err(),
            Some(ReadError::InvalidTensorSpan)
        );
        // past the file end
        assert_eq!(
            read(&m, Span { file: 0, offset: 60, length: 8 }, &mut out).err(),
            Some(ReadError::InvalidTensorSpan)
        );
        let m = Memory { files: vec![vec![]], reads: std::cell::Cell::new(0) };
        assert_eq!(
            read(&m, Span { file: 0, offset: 0, length: 1 }, &mut [0u8; 1]).err(),
            Some(ReadError::InvalidTensorSpan)
        );
    }

    #[test]
    fn an_expert_reads_all_its_components_or_none() {
        let m = memory();
        let spans = [
            Span { file: 0, offset: 0, length: 4 },
            Span { file: 1, offset: 2, length: 4 },
        ];
        let (mut a, mut b) = ([0u8; 4], [0u8; 4]);
        expert(&m, &spans, &mut [&mut a, &mut b]).unwrap();
        assert_eq!(a, [0, 1, 2, 3]);
        assert_eq!(b, [102, 103, 104, 105]);
        assert_eq!(
            expert(&m, &spans[..1], &mut [&mut a, &mut b]).err(),
            Some(ReadError::InvalidExpertComponents)
        );
    }

    #[test]
    fn the_batch_merges_contiguous_runs_and_validates_every_file_first() {
        let m = memory();
        // two experts of two components over the two files
        let experts = [
            [
                Span { file: 0, offset: 0, length: 4 },
                Span { file: 1, offset: 0, length: 4 },
            ],
            [
                Span { file: 0, offset: 4, length: 4 },
                Span { file: 1, offset: 4, length: 4 },
            ],
        ];
        let jobs = [
            Job { ticket: Ticket { key: 0, slot: 0 } },
            Job { ticket: Ticket { key: 1, slot: 1 } },
        ];
        let (mut s0, mut s1) = ([0u8; 8], [0u8; 8]);
        let mut slabs: [&mut [u8]; 2] = [&mut s0, &mut s1];
        let mut sizes = [0u64; 2];
        let mut stats = Stats::default();
        batch_of(&m, &jobs, &experts, [4, 4], &mut slabs, &mut sizes, &mut stats).unwrap();
        assert_eq!(&s0[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&s1[..8], &[100, 101, 102, 103, 104, 105, 106, 107]);
        // the logical bytes are every span's
        assert_eq!(stats.logical_bytes, 16);
        assert_eq!(stats.size_checks, 4); // two validated, then two re-checked before publication
        // a span past its file refuses before any read
        let bad = [[Span { file: 0, offset: 60, length: 8 }, Span::default()]];
        let (mut a, mut b) = ([0u8; 8], [0u8; 0]);
        let mut slabs: [&mut [u8]; 2] = [&mut a, &mut b];
        let jobs = [Job { ticket: Ticket::default() }];
        assert_eq!(
            batch_of(&m, &jobs, &bad, [8, 0], &mut slabs, &mut sizes, &mut stats).err(),
            Some(ReadError::InvalidTensorSpan)
        );
    }

    /// Mirrors reader_test.zig:23 "FSR exact reader retries short reads and
    /// refuses truncation or changing files".
    #[test]
    fn fsr_exact_reader_retries_short_reads_and_refuses_truncation_or_changing_files() {
        use std::cell::Cell;

        struct Fake {
            bytes: &'static [u8],
            size: u64,
            reads: Cell<usize>,
            stop: usize,
            changed: bool,
        }

        impl Fake {
            fn new() -> Fake {
                Fake {
                    bytes: b"0123456789abcdef",
                    size: 16,
                    reads: Cell::new(0),
                    stop: usize::MAX,
                    changed: false,
                }
            }
        }

        impl FsrReader for Fake {
            type Error = ReadError;
            fn file_size(&self, file: usize) -> Result<u64, ReadError> {
                if file != 0 {
                    return Err(ReadError::NoFile);
                }
                Ok(self.size
                    + u64::from(self.changed && self.reads.get() > 0))
            }
            fn read_at(
                &self,
                _file: usize,
                dst: &mut [u8],
                offset: u64,
            ) -> Result<usize, ReadError> {
                self.reads.set(self.reads.get() + 1);
                if self.reads.get() > self.stop {
                    return Ok(0);
                }
                let at = offset as usize;
                let n = dst.len().min(3).min(self.bytes.len() - at);
                dst[..n].copy_from_slice(&self.bytes[at..at + n]);
                Ok(n)
            }
        }

        let f = Fake::new();
        let mut out = [0u8; 8];
        let span = Span { file: 0, offset: 3, length: out.len() };
        read(&f, span, &mut out).unwrap();
        assert_eq!(b"3456789a", &out);
        assert_eq!(3, f.reads.get());
        let f = Fake { stop: 1, ..Fake::new() };
        assert_eq!(read(&f, span, &mut out), Err(ReadError::ShortRead));
        let f = Fake { size: 10, ..Fake::new() };
        assert_eq!(read(&f, span, &mut out), Err(ReadError::InvalidTensorSpan));
        assert_eq!(0, f.reads.get());
        let f = Fake { changed: true, ..Fake::new() };
        assert_eq!(read(&f, span, &mut out), Err(ReadError::CheckpointChanged));
        assert_eq!(
            validate(
                Span { file: 0, offset: u64::MAX, length: 2 },
                u64::MAX,
                2
            ),
            Err(ReadError::InvalidTensorSpan)
        );
    }

    /// Mirrors reader_test.zig:40 "FSR component metadata is validated
    /// before any expert byte is read".
    #[test]
    fn fsr_component_metadata_is_validated_before_any_expert_byte_is_read() {
        use std::cell::Cell;

        struct Fake {
            reads: Cell<usize>,
        }
        impl FsrReader for Fake {
            type Error = ReadError;
            fn file_size(&self, _file: usize) -> Result<u64, ReadError> {
                Ok(16)
            }
            fn read_at(
                &self,
                _file: usize,
                dst: &mut [u8],
                _offset: u64,
            ) -> Result<usize, ReadError> {
                self.reads.set(self.reads.get() + 1);
                Ok(dst.len())
            }
        }
        let f = Fake { reads: Cell::new(0) };
        let mut a = [0u8; 4];
        let mut b = [0u8; 4];
        let spans = [
            Span { file: 0, offset: 0, length: 4 },
            Span { file: 0, offset: 15, length: 4 },
        ];
        let mut dst: [&mut [u8]; 2] = [&mut a, &mut b];
        assert_eq!(
            expert(&f, &spans, &mut dst),
            Err(ReadError::InvalidTensorSpan)
        );
        assert_eq!(0, f.reads.get());
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum BatchError {
        Read(ReadError),
        ReadFailed,
    }

    impl From<ReadError> for BatchError {
        fn from(e: ReadError) -> Self {
            BatchError::Read(e)
        }
    }

    /// The rolling readMany source (batch_reader_test.zig:4 Fake).
    #[derive(Clone)]
    struct BatchFake {
        data: std::sync::Arc<BatchState>,
    }

    struct BatchState {
        data: Vec<u8>,
        reads: std::sync::atomic::AtomicUsize,
        widest: std::sync::atomic::AtomicUsize,
        checks: std::sync::atomic::AtomicUsize,
        bytes: std::sync::atomic::AtomicUsize,
        fail: std::sync::atomic::AtomicBool,
        change: std::sync::atomic::AtomicBool,
    }

    impl BatchFake {
        fn new(data: Vec<u8>) -> BatchFake {
            use std::sync::atomic::{AtomicBool, AtomicUsize};
            BatchFake {
                data: std::sync::Arc::new(BatchState {
                    data,
                    reads: AtomicUsize::new(0),
                    widest: AtomicUsize::new(0),
                    checks: AtomicUsize::new(0),
                    bytes: AtomicUsize::new(0),
                    fail: AtomicBool::new(false),
                    change: AtomicBool::new(false),
                }),
            }
        }
        fn reset(&self) {
            use std::sync::atomic::Ordering;
            self.data.reads.store(0, Ordering::Relaxed);
            self.data.checks.store(0, Ordering::Relaxed);
            self.data.widest.store(0, Ordering::Relaxed);
            self.data.bytes.store(0, Ordering::Relaxed);
        }
        fn reads(&self) -> usize {
            self.data.reads.load(std::sync::atomic::Ordering::Relaxed)
        }
        fn checks(&self) -> usize {
            self.data.checks.load(std::sync::atomic::Ordering::Relaxed)
        }
        fn bytes(&self) -> usize {
            self.data.bytes.load(std::sync::atomic::Ordering::Relaxed)
        }
        fn widest(&self) -> usize {
            self.data.widest.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl FsrReader for BatchFake {
        type Error = BatchError;
        const ROLLING_READS: bool = true;
        fn file_size(&self, file: usize) -> Result<u64, BatchError> {
            use std::sync::atomic::Ordering;
            if file != 0 {
                return Err(ReadError::NoFile.into());
            }
            self.data.checks.fetch_add(1, Ordering::Relaxed);
            Ok(self.data.data.len() as u64
                + u64::from(
                    self.data.change.load(Ordering::Relaxed) && self.reads() > 0,
                ))
        }
        fn read_many(
            &self,
            work: &mut [Request<'_>],
            stats: &mut Stats,
        ) -> Option<Result<(), BatchError>> {
            use std::sync::atomic::Ordering;
            self.data
                .widest
                .fetch_max(work.len(), Ordering::Relaxed);
            for request in work.iter_mut() {
                let n = match self.read_at(0, request.destination, request.span.offset) {
                    Ok(n) => n,
                    Err(err) => return Some(Err(err)),
                };
                stats.bytes += n as u64;
                stats.calls += 1;
            }
            Some(Ok(()))
        }
        fn read_at(
            &self,
            _file: usize,
            dst: &mut [u8],
            at: u64,
        ) -> Result<usize, BatchError> {
            use std::sync::atomic::Ordering;
            self.data.reads.fetch_add(1, Ordering::Relaxed);
            if self.data.fail.load(Ordering::Relaxed) {
                return Err(BatchError::ReadFailed);
            }
            let at = at as usize;
            dst.copy_from_slice(&self.data.data[at..at + dst.len()]);
            self.data.bytes.fetch_add(dst.len(), Ordering::Relaxed);
            Ok(dst.len())
        }
    }

    fn arena_slabs<const N: usize, const S: usize>(
        memory: &mut [[u8; S]; N],
    ) -> [&mut [u8]; N] {
        let views: Vec<&mut [u8]> = memory.iter_mut().map(|m| m.as_mut_slice()).collect();
        views.try_into().expect("one slab per component")
    }

    /// Mirrors batch_reader_test.zig:34 "FSR full prompt union coalesces
    /// adjacent experts and validates files once per batch".
    #[test]
    fn fsr_full_prompt_union_coalesces_adjacent_experts_and_validates_files_once_per_batch() {
        use crate::fsr_arena::Arena;
        let count = 512usize;
        let data: Vec<u8> = (0..9 * count * 4).map(|i| (i * 17) as u8).collect();
        let mut ex = [[Span::default(); 9]; 512];
        for (key, expert) in ex.iter_mut().enumerate() {
            for (part, span) in expert.iter_mut().enumerate() {
                *span = Span {
                    file: 0,
                    offset: ((part * count + key) * 4) as u64,
                    length: 4,
                };
            }
        }
        let mut storage = [[0u8; 512 * 4]; 9];
        let slabs = arena_slabs(&mut storage);
        let source = BatchFake::new(data.clone());
        let mut s = Arena::init(source.clone(), &ex, [4; 9], slabs).unwrap();
        source.reset();
        let keys: Vec<usize> = (0..8192 * 10).map(|i| (i * 37) % count).collect();
        s.demand(&keys).unwrap();
        assert_eq!(9, source.reads());
        assert_eq!(2, source.checks());
        assert_eq!(data.len(), source.bytes());
        for key in 0..count {
            let slot = s.clock.map.as_slice()[key] as usize;
            for part in 0..9 {
                assert_eq!(
                    &s.slabs[part][slot * 4..][..4],
                    &data[(part * count + key) * 4..][..4]
                );
            }
        }
        s.demand(&keys).unwrap();
        assert_eq!(9, source.reads());
        assert_eq!(2, source.checks());
        s.deinit();
    }

    /// Mirrors batch_reader_test.zig:68 "FSR batched reads exclude sparse
    /// experts and unused mixed-width stride tails".
    #[test]
    fn fsr_batched_reads_exclude_sparse_experts_and_unused_mixed_width_stride_tails() {
        use crate::fsr_arena::Arena;
        let data: Vec<u8> = (0..9 * 4 * 8).map(|i| i as u8).collect();
        let mut ex = [[Span::default(); 9]; 4];
        for (key, expert) in ex.iter_mut().enumerate() {
            for (part, span) in expert.iter_mut().enumerate() {
                *span = Span {
                    file: 0,
                    offset: ((part * 4 + key) * 8) as u64,
                    length: if key == 0 { 4 } else { 8 },
                };
            }
        }
        let mut memory = [[0xa5u8; 16]; 9];
        let slabs = arena_slabs(&mut memory);
        let source = BatchFake::new(data.clone());
        let mut s = Arena::init(source.clone(), &ex, [8; 9], slabs).unwrap();
        s.demand(&[2, 0, 2]).unwrap();
        assert_eq!(9 * 12, source.bytes());
        assert_eq!(18, source.reads());
        assert_eq!(18, source.widest());
        let slot = s.clock.map.as_slice()[0] as usize;
        for (part, slab) in s.slabs.iter().enumerate() {
            assert_eq!(&slab[slot * 8..][..4], &data[part * 32..][..4]);
            assert!(slab[slot * 8 + 4..][..4].iter().all(|&b| b == 0xa5));
        }
        s.deinit();
    }

    /// Mirrors batch_reader_test.zig:92 "FSR failed batch aborts all new
    /// publications and keeps the previous leased bytes exact".
    #[test]
    fn fsr_failed_batch_aborts_all_new_publications_and_keeps_the_previous_leased_bytes_exact() {
        use crate::fsr_arena::{Arena, ArenaError};
        use std::sync::atomic::Ordering;
        let data = vec![7u8; 9 * 3 * 4];
        let mut ex = [[Span::default(); 9]; 3];
        for (key, expert) in ex.iter_mut().enumerate() {
            for (part, span) in expert.iter_mut().enumerate() {
                *span = Span {
                    file: 0,
                    offset: ((part * 3 + key) * 4) as u64,
                    length: 4,
                };
            }
        }
        let mut memory = [[0u8; 12]; 9];
        let slabs = arena_slabs(&mut memory);
        let source = BatchFake::new(data);
        let mut s = Arena::init(source.clone(), &ex, [4; 9], slabs).unwrap();
        s.demand(&[0]).unwrap();
        let before: Vec<Vec<u8>> = s.slabs.iter().map(|slab| slab.to_vec()).collect();
        let held = s.clock.map.as_slice()[0] as usize;
        source.data.fail.store(true, Ordering::Relaxed);
        assert_eq!(
            s.demand(&[0, 1, 2]),
            Err(ArenaError::Source(BatchError::ReadFailed))
        );
        assert!(s.clock.map.as_slice()[1] < 0 && s.clock.map.as_slice()[2] < 0);
        for part in 0..9 {
            assert_eq!(
                &s.slabs[part][held * 4..][..4],
                &before[part][held * 4..][..4]
            );
        }
        source.data.fail.store(false, Ordering::Relaxed);
        source.reset();
        source.data.change.store(true, Ordering::Relaxed);
        assert_eq!(
            s.demand(&[1, 2]),
            Err(ArenaError::Source(BatchError::Read(
                ReadError::CheckpointChanged
            )))
        );
        assert!(s.clock.map.as_slice()[1] < 0 && s.clock.map.as_slice()[2] < 0);
        s.deinit();
    }

    /// Mirrors batch_reader_test.zig:119 "FSR coalesced requests remain
    /// bounded at the same four MiB maximum".
    #[test]
    fn fsr_coalesced_requests_remain_bounded_at_the_same_four_mib_maximum() {
        use crate::fsr_arena::Arena;
        let size = MAX_READ_BYTES + 4;
        let data = vec![13u8; size + 8 * 4];
        let source = BatchFake::new(data.clone());
        let mut expert = [[Span::default(); 9]; 1];
        expert[0][0] = Span { file: 0, offset: 0, length: size };
        for (part, span) in expert[0].iter_mut().enumerate().skip(1) {
            *span = Span {
                file: 0,
                offset: (size + (part - 1) * 4) as u64,
                length: 4,
            };
        }
        let mut slab0 = vec![0u8; size];
        let mut small = [[0u8; 4]; 8];
        let mut views: Vec<&mut [u8]> = vec![slab0.as_mut_slice()];
        for bytes in small.iter_mut() {
            views.push(bytes.as_mut_slice());
        }
        let slabs: [&mut [u8]; 9] = views.try_into().expect("nine slabs");
        let mut strides = [4usize; 9];
        strides[0] = size;
        let mut s = Arena::init(source.clone(), &expert, strides, slabs).unwrap();
        s.demand(&[0]).unwrap();
        assert_eq!(10, source.reads());
        assert_eq!(&s.slabs[0][..], &data[..size]);
        assert_eq!(2, source.checks() - 1);
        s.deinit();
    }

    /// The six-component readMany source (six_reader_test.zig:4 Source).
    struct SixSource {
        data: Vec<u8>,
        reads: std::cell::RefCell<Vec<Span>>,
        groups: std::cell::RefCell<Vec<usize>>,
    }

    impl FsrReader for SixSource {
        type Error = BatchError;
        fn file_size(&self, _file: usize) -> Result<u64, BatchError> {
            Ok(self.data.len() as u64)
        }
        fn read_many(
            &self,
            requests: &mut [Request<'_>],
            stats: &mut Stats,
        ) -> Option<Result<(), BatchError>> {
            assert!(requests.len() <= 9);
            self.groups.borrow_mut().push(requests.len());
            for req in requests.iter_mut() {
                self.reads.borrow_mut().push(req.span);
                let at = req.span.offset as usize;
                req.destination
                    .copy_from_slice(&self.data[at..at + req.span.length]);
                stats.calls += 1;
                stats.bytes += req.span.length as u64;
            }
            Some(Ok(()))
        }
        fn read_at(
            &self,
            _file: usize,
            _dst: &mut [u8],
            _offset: u64,
        ) -> Result<usize, BatchError> {
            unreachable!("SixSource's readMany handles every flush")
        }
    }

    struct SixJob {
        ticket: Ticket,
    }

    /// Mirrors six_reader_test.zig:27 "FSR six-component reader merges only
    /// contiguous source and destination bytes in component order".
    #[test]
    fn fsr_six_component_reader_merges_only_contiguous_source_and_destination_bytes_in_component_order() {
        let data: Vec<u8> = (0..72).map(|i| (i * 13) as u8).collect();
        let mut experts = [[Span::default(); 6]; 3];
        for (key, ex) in experts.iter_mut().enumerate() {
            for (part, span) in ex.iter_mut().enumerate() {
                *span = Span {
                    file: 0,
                    offset: (part * 12 + key * 4) as u64,
                    length: 4,
                };
            }
        }
        let cases: [[SixJob; 2]; 3] = [
            [
                SixJob { ticket: Ticket { key: 0, slot: 0 } },
                SixJob { ticket: Ticket { key: 1, slot: 1 } },
            ],
            [
                SixJob { ticket: Ticket { key: 0, slot: 0 } },
                SixJob { ticket: Ticket { key: 1, slot: 2 } },
            ],
            [
                SixJob { ticket: Ticket { key: 0, slot: 0 } },
                SixJob { ticket: Ticket { key: 2, slot: 1 } },
            ],
        ];
        for (ci, jobs) in cases.iter().enumerate() {
            let mut memory = [[0xa5u8; 12]; 6];
            let mut slabs = arena_slabs(&mut memory);
            let source = SixSource {
                data: data.clone(),
                reads: std::cell::RefCell::new(Vec::new()),
                groups: std::cell::RefCell::new(Vec::new()),
            };
            let jobs_view: Vec<Job> = jobs
                .iter()
                .map(|j| Job { ticket: j.ticket })
                .collect();
            let mut sizes = [0u64; 1];
            let mut stats = Stats::default();
            batch_of(&source, &jobs_view, &experts, [4; 6], &mut slabs, &mut sizes, &mut stats)
                .unwrap();
            assert_eq!(if ci == 0 { 6 } else { 12 }, source.reads.borrow().len());
            assert_eq!(48, stats.logical_bytes);
            assert_eq!(48, stats.bytes);
            assert_eq!(2, stats.size_checks);
            let expected: &[usize] = if ci == 0 { &[6] } else { &[9, 3] };
            assert_eq!(expected, source.groups.borrow().as_slice());
            for part in 0..6 {
                let at = part * if ci == 0 { 1 } else { 2 };
                let reads = source.reads.borrow();
                assert_eq!(part as u64 * 12, reads[at].offset);
                assert_eq!(if ci == 0 { 8 } else { 4 }, reads[at].length);
                for job in jobs {
                    let key = job.ticket.key;
                    let slot = job.ticket.slot;
                    assert_eq!(
                        &slabs[part][slot * 4..][..4],
                        &data[part * 12 + key * 4..][..4]
                    );
                }
                if ci == 1 {
                    assert!(slabs[part][4..8].iter().all(|&b| b == 0xa5));
                }
            }
        }
    }

    /// Mirrors six_reader_test.zig:64 "FSR six-component reader keeps
    /// padding unread and large requests bounded".
    #[test]
    fn fsr_six_component_reader_keeps_padding_unread_and_large_requests_bounded() {
        let large = MAX_READ_BYTES + 4;
        let data = vec![13u8; large + 5 * 4];
        let mut experts = [[Span::default(); 6]; 1];
        experts[0][0] = Span { file: 0, offset: 0, length: large };
        for (part, span) in experts[0].iter_mut().enumerate().skip(1) {
            *span = Span {
                file: 0,
                offset: (large + (part - 1) * 4) as u64,
                length: 4,
            };
        }
        let mut slab0 = vec![0u8; large];
        let mut small = [[0xa5u8; 8]; 5];
        let mut views: Vec<&mut [u8]> = vec![slab0.as_mut_slice()];
        for bytes in small.iter_mut() {
            views.push(bytes.as_mut_slice());
        }
        let mut slabs: [&mut [u8]; 6] = views.try_into().expect("six slabs");
        let mut strides = [8usize; 6];
        strides[0] = large;
        let source = SixSource {
            data: data.clone(),
            reads: std::cell::RefCell::new(Vec::new()),
            groups: std::cell::RefCell::new(Vec::new()),
        };
        let jobs = [Job { ticket: Ticket { key: 0, slot: 0 } }];
        let mut sizes = [0u64; 1];
        let mut stats = Stats::default();
        batch_of(&source, &jobs, &experts, strides, &mut slabs, &mut sizes, &mut stats)
            .unwrap();
        assert_eq!(7, source.reads.borrow().len());
        assert_eq!(MAX_READ_BYTES, source.reads.borrow()[0].length);
        assert_eq!(4, source.reads.borrow()[1].length);
        assert_eq!(&slabs[0][..], &data[..large]);
        for bytes in &small {
            assert!(bytes[0..4].iter().all(|&b| b == 13));
            assert!(bytes[4..8].iter().all(|&b| b == 0xa5));
        }
    }
}

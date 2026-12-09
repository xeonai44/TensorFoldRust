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

    fn file_size(&mut self, file: usize) -> Result<u64, Self::Error>;
    fn read_at(
        &mut self,
        file: usize,
        buf: &mut [u8],
        offset: u64,
    ) -> Result<usize, Self::Error>;

    /// A batched read, when the source has one (upstream's optional
    /// `readMany`): None runs the per-request loop.
    fn read_many(
        &mut self,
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
pub fn read<R: FsrReader>(reader: &mut R, span: Span, destination: &mut [u8]) -> Result<(), R::Error> {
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
pub fn expert<R: FsrReader>(
    reader: &mut R,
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
pub fn batch<R: FsrReader>(
    source: &mut R,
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
pub fn batch_of<const C: usize, R: FsrReader>(
    source: &mut R,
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
    // One request read at a time: each slab borrow is short, and the
    // port's safe slices replace upstream's queued raw destinations (the
    // source's optional batched read is a later performance shape).
    for pending in requests {
        let slab = &mut slabs[pending.slab];
        let destination = &mut slab[pending.start..][..pending.len];
        read_into(source, pending.span, destination, stats)?;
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
fn read_into<R: FsrReader>(
    source: &mut R,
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
pub fn flush<R: FsrReader>(
    source: &mut R,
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

#[cfg(test)]
mod tests {
    use super::*;

    /// An in-memory file set.
    struct Memory {
        files: Vec<Vec<u8>>,
        reads: usize,
    }

    impl FsrReader for Memory {
        type Error = ReadError;
        fn file_size(&mut self, file: usize) -> Result<u64, ReadError> {
            self.files
                .get(file)
                .map(|f| f.len() as u64)
                .ok_or(ReadError::NoFile)
        }
        fn read_at(&mut self, file: usize, buf: &mut [u8], offset: u64) -> Result<usize, ReadError> {
            self.reads += 1;
            let data = &self.files[file][offset as usize..];
            let n = buf.len().min(data.len());
            buf[..n].copy_from_slice(&data[..n]);
            Ok(n)
        }
    }

    fn memory() -> Memory {
        Memory {
            files: vec![(0..64).collect(), (100..164).collect()],
            reads: 0,
        }
    }

    #[test]
    fn a_span_reads_exactly_and_refuses_a_mismatch() {
        let mut m = memory();
        let mut out = [0u8; 8];
        read(&mut m, Span { file: 0, offset: 4, length: 8 }, &mut out).unwrap();
        assert_eq!(out, [4, 5, 6, 7, 8, 9, 10, 11]);
        // the destination must equal the span's length
        assert_eq!(
            read(&mut m, Span { file: 0, offset: 0, length: 8 }, &mut out[..4]).err(),
            Some(ReadError::InvalidTensorSpan)
        );
        // past the file end
        assert_eq!(
            read(&mut m, Span { file: 0, offset: 60, length: 8 }, &mut out).err(),
            Some(ReadError::InvalidTensorSpan)
        );
        let mut m = Memory { files: vec![vec![]], reads: 0 };
        assert_eq!(
            read(&mut m, Span { file: 0, offset: 0, length: 1 }, &mut [0u8; 1]).err(),
            Some(ReadError::InvalidTensorSpan)
        );
    }

    #[test]
    fn an_expert_reads_all_its_components_or_none() {
        let mut m = memory();
        let spans = [
            Span { file: 0, offset: 0, length: 4 },
            Span { file: 1, offset: 2, length: 4 },
        ];
        let (mut a, mut b) = ([0u8; 4], [0u8; 4]);
        expert(&mut m, &spans, &mut [&mut a, &mut b]).unwrap();
        assert_eq!(a, [0, 1, 2, 3]);
        assert_eq!(b, [102, 103, 104, 105]);
        assert_eq!(
            expert(&mut m, &spans[..1], &mut [&mut a, &mut b]).err(),
            Some(ReadError::InvalidExpertComponents)
        );
    }

    #[test]
    fn the_batch_merges_contiguous_runs_and_validates_every_file_first() {
        let mut m = memory();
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
        batch_of(&mut m, &jobs, &experts, [4, 4], &mut slabs, &mut sizes, &mut stats).unwrap();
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
            batch_of(&mut m, &jobs, &bad, [8, 0], &mut slabs, &mut sizes, &mut stats).err(),
            Some(ReadError::InvalidTensorSpan)
        );
    }
}

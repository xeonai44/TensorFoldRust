//! PLE rows read from immutable tensor spans, deduplicated and coalesced
//! without a resident table.
//!
//! Port of `zig/src/core/fsr/rows.zig` (266 lines).

use crate::fsr_reader::{self as reader, Request, Span};

/// One stored shard: its rows and the three components' spans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shard {
    pub rows: usize,
    pub parts: [Span; 3],
}

/// The rows refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowsError {
    InvalidRowTable,
    InconsistentRowWidth,
    InvalidRowSlab,
    InvalidPleRow,
    InvalidRowCount,
    CheckpointChanged,
}

impl std::fmt::Display for RowsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RowsError::InvalidRowTable => "InvalidRowTable",
            RowsError::InconsistentRowWidth => "InconsistentRowWidth",
            RowsError::InvalidRowSlab => "InvalidRowSlab",
            RowsError::InvalidPleRow => "InvalidPleRow",
            RowsError::InvalidRowCount => "InvalidRowCount",
            RowsError::CheckpointChanged => "CheckpointChanged",
        })
    }
}

impl std::error::Error for RowsError {}

/// One queued read: the span and where in the slabs it lands (kept for the
/// one-split-per-part materialization).
#[derive(Clone, Copy, Debug)]
struct Pending {
    span: Span,
    part: usize,
    start: usize,
    len: usize,
    size: u64,
}

/// The deduplicated PLE row table over three caller slabs (upstream
/// rows.zig:5 Table).
pub struct Table<'a> {
    pub shards: &'a [Shard],
    pub row_bytes: [usize; 3],
    pub unique: Vec<u32>,
    pub inverse: Vec<u32>,
    pub slabs: [&'a mut [u8]; 3],
    pub used: usize,
    pub requests: usize,
    pub reads: usize,
    pub bytes: usize,
}

impl<'a> Table<'a> {
    /// The largest single coalesced read.
    const MAX_READ: usize = 1 << 20;
    /// Reads queued before a drain.
    pub const BATCH: usize = 1024;

    /// Check the shards and slabs against the maximum ids, allocating the
    /// dedup tables (upstream rows.zig:20 init).
    pub fn init(
        shards: &'a [Shard],
        maximum: usize,
        slabs: [&'a mut [u8]; 3],
    ) -> Result<Table<'a>, RowsError> {
        if shards.is_empty() || maximum == 0 {
            return Err(RowsError::InvalidRowTable);
        }
        let mut row_bytes = [0usize; 3];
        let mut total: usize = 0;
        for (si, shard) in shards.iter().enumerate() {
            if shard.rows == 0 {
                return Err(RowsError::InvalidRowTable);
            }
            total = total.checked_add(shard.rows).ok_or(RowsError::InvalidRowTable)?;
            for (j, span) in shard.parts.iter().enumerate() {
                if span.length == 0 || span.length % shard.rows != 0 {
                    return Err(RowsError::InvalidRowTable);
                }
                let width = span.length / shard.rows;
                if si == 0 {
                    row_bytes[j] = width;
                } else if width != row_bytes[j] {
                    return Err(RowsError::InconsistentRowWidth);
                }
                if width > Self::MAX_READ {
                    return Err(RowsError::InvalidRowTable);
                }
            }
        }
        if total > u32::MAX as usize {
            return Err(RowsError::InvalidRowTable);
        }
        for (slab, width) in slabs.iter().zip(row_bytes) {
            if slab.len() < maximum.checked_mul(width).ok_or(RowsError::InvalidRowTable)? {
                return Err(RowsError::InvalidRowSlab);
            }
        }
        Ok(Table {
            shards,
            row_bytes,
            unique: vec![0; maximum],
            inverse: vec![0; maximum],
            slabs,
            used: 0,
            requests: 0,
            reads: 0,
            bytes: 0,
        })
    }

    /// The shard and row of an id (upstream rows.zig:47 locate).
    fn locate(&self, id: u32) -> Result<(usize, usize), RowsError> {
        let mut row = id as usize;
        for (si, shard) in self.shards.iter().enumerate() {
            if row < shard.rows {
                return Ok((si, row));
            }
            row -= shard.rows;
        }
        Err(RowsError::InvalidPleRow)
    }

    /// Read the ids' rows into the slabs, deduplicated and coalesced
    /// (upstream rows.zig:57 gather). The slabs are not GPU-readable until
    /// this succeeds.
    pub fn gather<R: reader::FsrReader>(
        &mut self,
        source: &mut R,
        ids: &[u32],
    ) -> Result<(), R::Error>
    where
        R::Error: From<RowsError>,
    {
        self.used = 0;
        self.requests = 0;
        self.reads = 0;
        self.bytes = 0;
        if ids.is_empty() || ids.len() > self.unique.len() {
            return Err(RowsError::InvalidRowCount.into());
        }
        for id in ids {
            self.locate(*id)?;
        }
        self.unique[..ids.len()].copy_from_slice(ids);
        self.unique[..ids.len()].sort_unstable();
        let mut count: usize = 0;
        for i in 0..ids.len() {
            let id = self.unique[i];
            if count == 0 || id != self.unique[count - 1] {
                self.unique[count] = id;
                count += 1;
            }
        }
        for (id, inverse) in ids.iter().zip(self.inverse[..ids.len()].iter_mut()) {
            let at = self.unique[..count].partition_point(|x| x < id);
            *inverse = at as u32;
        }
        let mut pending: Vec<Pending> = Vec::new();
        let mut sizes_seen: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
        let mut stats = reader::Stats::default();
        for part in 0..3 {
            let width = self.row_bytes[part];
            let mut at: usize = 0;
            while at < count {
                let (shard, row) = self.locate(self.unique[at])?;
                let mut stop = at + 1;
                while stop < count && (stop - at + 1) * width <= Self::MAX_READ {
                    if self.unique[stop] != self.unique[stop - 1] + 1 {
                        break;
                    }
                    let (next_shard, _) = self.locate(self.unique[stop])?;
                    if next_shard != shard {
                        break;
                    }
                    stop += 1;
                }
                let mut span = self.shards[shard].parts[part];
                span.offset += (row as u64) * width as u64;
                span.length = (stop - at) * width;
                let size = match sizes_seen.get(&span.file) {
                    Some(size) => *size,
                    None => {
                        let size = source.file_size(span.file)?;
                        sizes_seen.insert(span.file, size);
                        size
                    }
                };
                reader::validate(span, size, span.length)?;
                pending.push(Pending {
                    span,
                    part,
                    start: at * width,
                    len: span.length,
                    size,
                });
                self.reads += 1;
                self.bytes += span.length;
                at = stop;
                if pending.len() == Self::BATCH {
                    drain(source, &mut pending, &mut self.slabs, &mut stats)?;
                }
            }
        }
        drain(source, &mut pending, &mut self.slabs, &mut stats)?;
        self.requests = ids.len();
        self.used = count;
        Ok(())
    }
}

/// Read a batch in flight together, then recheck each file's size once
/// (upstream rows.zig:127 drain).
fn drain<R: reader::FsrReader>(
    source: &mut R,
    pending: &mut Vec<Pending>,
    slabs: &mut [&mut [u8]; 3],
    stats: &mut reader::Stats,
) -> Result<(), R::Error>
where
    R::Error: From<RowsError>,
{
    if pending.is_empty() {
        return Ok(());
    }
    // the queued pieces of a part are disjoint ascending runs: one split a
    // part, the tail kept as every next piece splits again; the views are
    // then put back in queue order for the source. Each slab is taken as its
    // own borrow, so the pieces of the three never conflict.
    let [s0, s1, s2] = slabs;
    let mut ordered: Vec<(usize, Request<'_>)> = Vec::with_capacity(pending.len());
    push_part(0, s0, pending, &mut ordered);
    push_part(1, s1, pending, &mut ordered);
    push_part(2, s2, pending, &mut ordered);
    ordered.sort_by_key(|(i, _)| *i);
    let mut views: Vec<Request<'_>> = ordered.into_iter().map(|(_, r)| r).collect();
    reader::flush(source, &mut views, stats)?;
    let mut checked: Option<usize> = None;
    for p in pending.iter() {
        if checked == Some(p.span.file) {
            continue;
        }
        checked = Some(p.span.file);
        if source.file_size(p.span.file)? != p.size {
            return Err(RowsError::CheckpointChanged.into());
        }
    }
    pending.clear();
    Ok(())
}

/// Queue one part's pieces, splitting the slab in ascending run order.
fn push_part<'s>(
    part: usize,
    slab: &'s mut [u8],
    pending: &[Pending],
    ordered: &mut Vec<(usize, Request<'s>)>,
) {
    let mut rest: &'s mut [u8] = slab;
    let mut cursor = 0usize;
    for (i, p) in pending.iter().enumerate().filter(|(_, p)| p.part == part) {
        let (_, t) = rest.split_at_mut(p.start - cursor);
        let (piece, t) = t.split_at_mut(p.len);
        rest = t;
        cursor = p.start + p.len;
        ordered.push((
            i,
            Request {
                span: p.span,
                destination: piece,
            },
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fsr_reader::ReadError;

    /// The test source's error: the reader's and the rows'.
    #[derive(Debug, PartialEq, Eq)]
    enum TestError {
        Read(ReadError),
        Rows(RowsError),
    }

    impl From<ReadError> for TestError {
        fn from(e: ReadError) -> Self {
            TestError::Read(e)
        }
    }

    impl From<RowsError> for TestError {
        fn from(e: RowsError) -> Self {
            TestError::Rows(e)
        }
    }

    impl std::fmt::Display for TestError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                TestError::Read(e) => write!(f, "{e}"),
                TestError::Rows(e) => write!(f, "{e}"),
            }
        }
    }

    impl std::error::Error for TestError {}

    /// A source over fixed bytes.
    struct Fake<'d> {
        data: &'d [u8],
        batches: std::cell::Cell<usize>,
        widest: std::cell::Cell<usize>,
        singles: std::cell::Cell<usize>,
        sizes: std::cell::Cell<usize>,
        many: bool,
        no_single: bool,
    }

    impl reader::FsrReader for Fake<'_> {
        type Error = TestError;
        fn file_size(&self, _file: usize) -> Result<u64, TestError> {
            self.sizes.set(self.sizes.get() + 1);
            Ok(self.data.len() as u64)
        }
        fn read_at(
            &self,
            _file: usize,
            dst: &mut [u8],
            offset: u64,
        ) -> Result<usize, TestError> {
            self.singles.set(self.singles.get() + 1);
            if self.no_single {
                return Err(TestError::Read(ReadError::ShortRead));
            }
            dst.copy_from_slice(&self.data[offset as usize..][..dst.len()]);
            Ok(dst.len())
        }
        fn read_many(
            &self,
            requests: &mut [Request<'_>],
            _stats: &mut reader::Stats,
        ) -> Option<Result<(), TestError>> {
            if !self.many {
                return None;
            }
            self.batches.set(self.batches.get() + 1);
            self.widest.set(self.widest.get().max(requests.len()));
            for q in requests.iter_mut() {
                q.destination
                    .copy_from_slice(&self.data[q.span.offset as usize..][..q.destination.len()]);
            }
            Some(Ok(()))
        }
    }

    fn fake<'d>(data: &'d [u8]) -> Fake<'d> {
        Fake {
            data,
            batches: std::cell::Cell::new(0),
            widest: std::cell::Cell::new(0),
            singles: std::cell::Cell::new(0),
            sizes: std::cell::Cell::new(0),
            many: false,
            no_single: false,
        }
    }

    #[test]
    fn preserve_component_bytes_duplicate_order_and_shard_edges_without_full_tables() {
        // upstream rows.zig:139's test
        let data: [u8; 36] = std::array::from_fn(|i| i as u8);
        let shards = [
            Shard { rows: 3, parts: [Span { file: 0, offset: 0, length: 12 }, Span { file: 0, offset: 12, length: 6 }, Span { file: 0, offset: 18, length: 6 }] },
            Shard { rows: 1, parts: [Span { file: 0, offset: 24, length: 4 }, Span { file: 0, offset: 28, length: 2 }, Span { file: 0, offset: 30, length: 2 }] },
        ];
        let (mut w, mut s, mut b) = ([0u8; 16], [0u8; 8], [0u8; 8]);
        let mut t = Table::init(&shards, 4, [&mut w, &mut s, &mut b]).unwrap();
        let mut f = fake(&data);
        t.gather(&mut f, &[3, 1, 2, 1]).unwrap();
        assert_eq!(t.inverse[..4], [2, 0, 1, 0]);
        assert_eq!(t.used, 3);
        assert_eq!(t.reads, 6);
        assert_eq!(t.slabs[0][..12], [4, 5, 6, 7, 8, 9, 10, 11, 24, 25, 26, 27]);
        assert_eq!(t.slabs[1][..6], [14, 15, 16, 17, 28, 29]);
        assert_eq!(t.slabs[2][..6], [20, 21, 22, 23, 30, 31]);
        assert_eq!(t.gather(&mut f, &[4]), Err(TestError::Rows(RowsError::InvalidPleRow)));
        assert_eq!(t.used, 0);
        assert_eq!(t.reads, 0);
        let mut bad = shards;
        bad[1].parts[0].length = 8;
        let (mut w, mut s, mut b) = ([0u8; 16], [0u8; 8], [0u8; 8]);
        assert_eq!(
            Table::init(&bad, 4, [&mut w, &mut s, &mut b]).err(),
            Some(RowsError::InconsistentRowWidth)
        );
    }

    #[test]
    fn reach_the_sources_read_many_in_one_batch_with_one_size_check_before_and_after() {
        // upstream rows.zig:177's test
        let data: [u8; 256] = std::array::from_fn(|i| i as u8);
        let shards = [Shard {
            rows: 64,
            parts: [
                Span { file: 0, offset: 0, length: 128 },
                Span { file: 0, offset: 128, length: 64 },
                Span { file: 0, offset: 192, length: 64 },
            ],
        }];
        let (mut w, mut s, mut b) = ([0u8; 32], [0u8; 16], [0u8; 16]);
        let mut t = Table::init(&shards, 16, [&mut w, &mut s, &mut b]).unwrap();
        let mut f = Fake {
            many: true,
            ..fake(&data)
        };
        // apart, so each id is its own run: 8 runs x 3 parts
        t.gather(&mut f, &[0, 2, 4, 6, 8, 10, 12, 14]).unwrap();
        assert_eq!(t.reads, 24);
        assert_eq!(f.batches.get(), 1);
        assert_eq!(f.widest.get(), 24);
        assert_eq!(f.singles.get(), 0);
        assert_eq!(f.sizes.get(), 2);
        for k in 0..8 {
            assert_eq!(t.slabs[0][2 * k..][..2], data[4 * k..][..2]);
            assert_eq!(t.slabs[1][k], data[128 + 2 * k]);
            assert_eq!(t.slabs[2][k], data[192 + 2 * k]);
        }
    }

    #[test]
    fn split_more_than_one_batch_of_reads_and_every_byte_lands() {
        // upstream rows.zig:224's test
        let n = Table::BATCH / 3 + 8;
        let rows = 2 * n;
        let shards = [Shard {
            rows,
            parts: [
                Span { file: 0, offset: 0, length: 2 * rows },
                Span { file: 0, offset: 2 * rows as u64, length: rows },
                Span { file: 0, offset: 3 * rows as u64, length: rows },
            ],
        }];
        let full: Vec<u8> = (0..4 * rows)
            .map(|i| ((i.wrapping_mul(31)).wrapping_add(7)) as u8)
            .collect();
        let mut w = vec![0u8; 2 * n];
        let mut s = vec![0u8; n];
        let mut b = vec![0u8; n];
        let mut t = Table::init(&shards, n, [&mut w, &mut s, &mut b]).unwrap();
        let mut f = Fake {
            many: true,
            no_single: true,
            ..fake(&full)
        };
        let ids: Vec<u32> = (0..n).map(|k| 2 * k as u32).collect();
        t.gather(&mut f, &ids).unwrap();
        assert_eq!(t.reads, 3 * n);
        assert_eq!(f.batches.get(), 2);
        assert_eq!(f.widest.get(), Table::BATCH);
        for k in 0..n {
            assert_eq!(t.slabs[0][2 * k..][..2], full[4 * k..][..2]);
            assert_eq!(t.slabs[1][k], full[2 * rows + 2 * k]);
            assert_eq!(t.slabs[2][k], full[3 * rows + 2 * k]);
        }
    }
}

//! A window's PLE rows staged from the mapped table; with read-ahead their
//! pages are advised before the first read.
//!
//! Port of `zig/src/families/qwen4/ple_rows.zig` (38 lines) and the three
//! host walks of `ple_rows_test.zig` (:97, :125, :173). The allocator
//! disappears into owned `Vec`s, the `anytype` weights/sink become the
//! [`Rows`] and [`Sink`] traits, and the mapped page hint is the port's
//! `tensorfold_core::mapped_rows::Ahead`.
//!
//! Adaptations labelled in code: upstream's `@hasDecl(weights.*, "rowBytes")`
//! is the [`Rows::HAS_ROW_BYTES`] marker; upstream's borrowed `?[]const u8`
//! row view is the [`Rows::row_bytes`] borrow tied to the weights; the test
//! harness builds the same two-shard BF16 safetensors image in an owned
//! `Vec` instead of a file mapping (its page arithmetic still comes from the
//! row address alone, exactly as upstream's `Table.pages`).

use tensorfold_core::mapped_rows::{Advise, Ahead};
use tensorfold_flashnext::ngram_geometry::{NgramError, View};

use crate::fields::Problem;

/// Why staging refused.
#[derive(Debug)]
pub enum Error<WE, SE> {
    Ngram(NgramError),
    Rows(WE),
    Sink(SE),
}

impl<WE: std::fmt::Display, SE: std::fmt::Display> std::fmt::Display for Error<WE, SE> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Ngram(e) => write!(f, "{e}"),
            Error::Rows(e) => write!(f, "{e}"),
            Error::Sink(e) => write!(f, "{e}"),
        }
    }
}

impl<WE: std::error::Error + 'static, SE: std::error::Error + 'static> std::error::Error
    for Error<WE, SE>
{
}

/// The mapped table's rows and page hint (`weights` upstream).
pub trait Rows {
    type Error;
    /// Whether this source can return row bytes for read-ahead
    /// (upstream `@hasDecl(@TypeOf(weights.*), "rowBytes")`).
    const HAS_ROW_BYTES: bool = false;

    /// The row's values (`weights.lookup`).
    fn lookup(
        &mut self,
        table: &str,
        id: usize,
        out: &mut [u16],
        problem: &mut Problem,
    ) -> Result<(), Self::Error>;

    /// The row's stored bytes where they are one mapped range
    /// (`weights.rowBytes`); `Ok(None)` declines the hint for this row.
    fn row_bytes<'a>(
        &'a mut self,
        table: &str,
        id: usize,
        len: usize,
        problem: &mut Problem,
    ) -> Result<Option<&'a [u8]>, Self::Error> {
        let _ = (table, id, len, problem);
        Ok(None)
    }
}

/// Where a staged row goes (`sink.put`).
pub trait Sink {
    type Error;

    fn put(&mut self, r: usize, j: usize, row: &[u16]) -> Result<(), Self::Error>;
}

impl<'a, B: crate::device_weights::PlaceBackend> Rows for crate::device_weights::Placed<'a, B> {
    type Error = crate::device_weights::PlaceError;
    // `Placed::row_bytes` returns an owned copy of the row, not a borrowed
    // mapped range, so this placement declines read-ahead for now.
    const HAS_ROW_BYTES: bool = false;

    fn lookup(
        &mut self,
        table: &str,
        id: usize,
        out: &mut [u16],
        problem: &mut Problem,
    ) -> Result<(), Self::Error> {
        crate::device_weights::Placed::lookup(self, table, id, out, problem)
    }
}

/// Every row `tokens` read after `history` to `sink.put(token, head, row)`;
/// `advise` first advises all their pages (upstream `ple_rows.zig:7 stage`).
///
/// # Errors
/// The policy's n-gram refusal, the source's lookup refusal, or the sink's
/// refusal. A read-ahead refusal is ignored as upstream's `catch {}` does.
#[allow(clippy::too_many_arguments)] // upstream ple_rows.zig:7 stage signature
pub fn stage<W: Rows, S: Sink>(
    weights: &mut W,
    table: &str,
    policy: &View<'_>,
    eos: u32,
    history: &[u32],
    tokens: &[u32],
    width: usize,
    problem: &mut Problem,
    sink: &mut S,
    advise: Option<&Advise<'_>>,
) -> Result<(), Error<W::Error, S::Error>> {
    let heads = (policy.ngram - 1) * policy.heads_per_ngram;
    let mut ids = vec![0usize; heads];
    let mut tail = vec![0u32; policy.ngram - 1];
    if let Some(to) = advise {
        let _ = ahead(
            weights, table, policy, eos, history, tokens, width, problem, &mut ids, &mut tail, to,
        );
    }
    seed(&mut tail, eos, history);
    let mut row = vec![0u16; width];
    for (r, &token) in tokens.iter().enumerate() {
        policy
            .step(&mut tail, token, &mut ids)
            .map_err(Error::Ngram)?;
        for (j, &id) in ids.iter().enumerate() {
            weights
                .lookup(table, id, &mut row, problem)
                .map_err(Error::Rows)?;
            sink.put(r, j, &row).map_err(Error::Sink)?;
        }
    }
    Ok(())
}

/// The n-gram tail before the window: `history`'s last tokens,
/// end-of-sequence before them (upstream `ple_rows.zig:27 seed`).
fn seed(tail: &mut [u32], eos: u32, history: &[u32]) {
    tail.fill(eos);
    let kept = tail.len().min(history.len());
    let at = tail.len() - kept;
    tail[at..].copy_from_slice(&history[history.len() - kept..]);
}

/// The window's row ids hashed on a copy of the tail, their stored bytes'
/// pages advised at once; reads nothing (upstream `ple_rows.zig:34 ahead`).
#[allow(clippy::too_many_arguments)]
fn ahead<W: Rows>(
    weights: &mut W,
    table: &str,
    policy: &View<'_>,
    eos: u32,
    history: &[u32],
    tokens: &[u32],
    width: usize,
    problem: &mut Problem,
    ids: &mut [usize],
    tail: &mut [u32],
    to: &Advise<'_>,
) -> Result<(), Error<W::Error, ()>> {
    if !W::HAS_ROW_BYTES {
        return Ok(());
    }
    seed(tail, eos, history);
    let mut pages = Ahead::default();
    for &token in tokens {
        policy
            .step(tail, token, ids)
            .map_err(Error::Ngram)?;
        for &id in ids.iter() {
            if let Some(bytes) = weights
                .row_bytes(table, id, width, problem)
                .map_err(Error::Rows)?
            {
                pages.add(bytes);
            }
        }
    }
    pages.send(to);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_weights::{packed_shard, shard_row};
    use std::cell::RefCell;
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::PathBuf;
    use tensorfold_flashnext::ngram_geometry::Policy;
    use tensorfold_safetensors::safetensors::Metadata;
    use tensorfold_safetensors::{Entry, Tensor};

    /// BF16 values a row: 96 bytes, so some rows cross a page boundary at
    /// any page size.
    const WIDTH: usize = 48;
    const ROW_BYTES: usize = WIDTH * 2;

    /// The test's refusals (upstream's error names).
    #[derive(Debug, Clone, PartialEq, Eq)]
    enum TestError {
        Shard(crate::device_weights::ShardError),
        PlantedHintFailure,
    }

    impl std::fmt::Display for TestError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                TestError::Shard(e) => write!(f, "{e}"),
                TestError::PlantedHintFailure => f.write_str("PlantedHintFailure"),
            }
        }
    }

    impl std::error::Error for TestError {}

    impl From<crate::device_weights::ShardError> for TestError {
        fn from(e: crate::device_weights::ShardError) -> Self {
            TestError::Shard(e)
        }
    }

    /// A temporary directory removed on drop.
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            static SEQ: std::sync::atomic::AtomicUsize =
                std::sync::atomic::AtomicUsize::new(0);
            let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "q4-ple-rows-{}-{tag}-{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("temp dir");
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Two BF16 shards of a packed table in one safetensors file, read with
    /// the placement's own row arithmetic (upstream `Table`).
    struct Table {
        storage: Vec<u8>,
        image_start: usize,
        data_start: usize,
        shards: [Entry; 2],
        rows: usize,
    }

    impl Table {
        fn open(tmp: &TempDir, rows: usize, shift: usize) -> Table {
            let span = rows * ROW_BYTES;
            let header = format!(
                "{{\"shard_0.weight\":{{\"dtype\":\"BF16\",\"shape\":[{rows},{WIDTH}],\"data_offsets\":[0,{span}]}},\
                 \"shard_1.weight\":{{\"dtype\":\"BF16\",\"shape\":[{rows},{WIDTH}],\"data_offsets\":[{span},{}]}}}}",
                2 * span
            );
            let mut image = vec![0u8; 8 + header.len() + 2 * span];
            image[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
            image[8..][..header.len()].copy_from_slice(header.as_bytes());
            for k in 0..rows * WIDTH * 2 {
                let v = (k as u32).wrapping_mul(40503).wrapping_add(7) as u16;
                image[8 + header.len() + 2 * k..][..2].copy_from_slice(&v.to_le_bytes());
            }
            let path: PathBuf = tmp.path.join("table.safetensors");
            std::fs::write(&path, &image).expect("write table");
            let meta = Metadata::read(&path).expect("read metadata");
            let shards = [
                meta.names.get("shard_0.weight").expect("shard 0").clone(),
                meta.names.get("shard_1.weight").expect("shard 1").clone(),
            ];
            // Adaptation: a file mapping starts page-aligned; keep the image
            // at a page-aligned address inside an owned buffer.
            use tensorfold_core::mapped_rows::PAGE;
            let mut storage = vec![0u8; image.len() + 2 * PAGE];
            let pad = (PAGE - (storage.as_ptr() as usize) % PAGE) % PAGE + shift;
            storage[pad..pad + image.len()].copy_from_slice(&image);
            Table {
                storage,
                image_start: pad,
                data_start: meta.data,
                shards,
                rows,
            }
        }

        fn tensor(&self, shard: usize) -> Tensor<'_> {
            let e = &self.shards[shard];
            Tensor {
                dtype: e.dtype,
                shape: &e.shape,
                data: &self.storage[self.image_start + self.data_start + e.start
                    ..self.image_start + self.data_start + e.end],
            }
        }

        fn row_at(&self, id: usize, len: usize) -> Result<&[u8], TestError> {
            let first = self.tensor(0);
            let shard = packed_shard(&first, id, len, 2)?;
            let part = self.tensor(shard);
            // the placement's own arithmetic validates the range; the
            // returned borrow rides the image, not the local tensor view
            let _ = shard_row(&first, &part, id, len)?;
            let width = len * part.dtype.size();
            let start = (id % first.shape[0]) * width;
            let at = self.image_start + self.data_start + self.shards[shard].start + start;
            Ok(&self.storage[at..][..width])
        }

        /// Row `id`'s page numbers, from its address alone: the expectation
        /// the hint is held to.
        fn pages(&self, id: usize, into: &mut BTreeSet<usize>) {
            use tensorfold_core::mapped_rows::PAGE;
            let shard = id / self.rows;
            let e = &self.shards[shard];
            let base = self.storage[self.image_start + self.data_start + e.start..].as_ptr() as usize;
            let at = base + (id % self.rows) * ROW_BYTES;
            for p in at / PAGE..(at + ROW_BYTES - 1) / PAGE + 1 {
                into.insert(p);
            }
        }
    }

    impl Rows for Table {
        type Error = TestError;
        const HAS_ROW_BYTES: bool = true;

        fn row_bytes<'a>(
            &'a mut self,
            _table: &str,
            id: usize,
            len: usize,
            _problem: &mut Problem,
        ) -> Result<Option<&'a [u8]>, TestError> {
            Ok(Some(self.row_at(id, len)?))
        }

        fn lookup(
            &mut self,
            _table: &str,
            id: usize,
            out: &mut [u16],
            _problem: &mut Problem,
        ) -> Result<(), TestError> {
            let row = self.row_at(id, out.len())?.to_vec();
            for (v, i) in out.iter_mut().zip(0..) {
                *v = u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]);
            }
            Ok(())
        }
    }

    /// The table, but every row its hint reads fails: staging must not
    /// notice.
    struct FailingHint<'a> {
        table: &'a mut Table,
    }

    impl Rows for FailingHint<'_> {
        type Error = TestError;
        const HAS_ROW_BYTES: bool = true;

        fn row_bytes<'a>(
            &'a mut self,
            _table: &str,
            _id: usize,
            _len: usize,
            _problem: &mut Problem,
        ) -> Result<Option<&'a [u8]>, TestError> {
            Err(TestError::PlantedHintFailure)
        }

        fn lookup(
            &mut self,
            table: &str,
            id: usize,
            out: &mut [u16],
            problem: &mut Problem,
        ) -> Result<(), TestError> {
            self.table.lookup(table, id, out, problem)
        }
    }

    #[derive(Default)]
    struct Recorder {
        ranges: RefCell<Vec<(usize, usize)>>,
    }

    impl Recorder {
        fn advise_closure(&self) -> impl Fn(usize, usize) + '_ {
            |lo, len| self.ranges.borrow_mut().push((lo, lo + len))
        }

        /// The advised ranges are sorted, page-aligned and apart (every page
        /// once); `want` holds exactly their pages.
        fn expect_pages(&self, want: &BTreeSet<usize>) {
            use tensorfold_core::mapped_rows::PAGE;
            let ranges = self.ranges.borrow();
            let mut seen: usize = 0;
            for (i, &(lo, hi)) in ranges.iter().enumerate() {
                assert!(lo % PAGE == 0 && hi % PAGE == 0 && lo < hi);
                if i > 0 {
                    assert!(ranges[i - 1].1 < lo);
                }
                for p in lo / PAGE..hi / PAGE {
                    assert!(want.contains(&p));
                }
                seen += (hi - lo) / PAGE;
            }
            assert_eq!(want.len(), seen);
        }
    }

    #[derive(Default)]
    struct OutRows {
        values: Vec<u16>,
    }

    impl Sink for OutRows {
        type Error = TestError;

        fn put(&mut self, r: usize, j: usize, row: &[u16]) -> Result<(), TestError> {
            assert_eq!(self.values.len(), (r * 4 + j) * WIDTH);
            self.values.extend_from_slice(row);
            Ok(())
        }
    }

    /// Upstream `ple_rows_test.zig:97`: the hint covers exactly the pages of
    /// rows across a page boundary, in both shards, repeated.
    #[test]
    fn the_hint_covers_exactly_the_pages_of_rows_across_a_page_boundary_in_both_shards_repeated() {
        use tensorfold_core::mapped_rows::PAGE;
        let tmp = TempDir::new("hint");
        let rows = 3 * PAGE / ROW_BYTES + 5;
        let table = Table::open(&tmp, rows, 0);
        let across = (0..rows)
            .find(|&r| {
                let e = &table.shards[0];
                let base = table.storage[table.image_start + table.data_start + e.start..].as_ptr() as usize;
                let at = base + r * ROW_BYTES;
                at / PAGE != (at + ROW_BYTES - 1) / PAGE
            })
            .expect("a row crosses a page");
        let ids = [
            across,
            rows - 1,
            rows,
            rows + 1,
            across,
            across,
            rows,
            2 * rows - 1,
        ];
        let mut ahead = Ahead::default();
        let mut want = BTreeSet::new();
        for id in ids {
            ahead.add(table.row_at(id, WIDTH).unwrap());
            table.pages(id, &mut want);
        }
        let recorder = Recorder::default();
        let call = recorder.advise_closure();
        ahead.send(&Advise { call: &call });
        recorder.expect_pages(&want);
        assert!(want.len() >= 4); // the crossing row's two pages, and pages in each shard
        assert_eq!(0, ahead.ranges.len());
    }

    /// Upstream `ple_rows_test.zig:125`: a staged window's rows are identical
    /// on and off, and the hint covers exactly their pages.
    #[test]
    fn a_staged_windows_rows_are_identical_on_and_off_and_the_hint_covers_exactly_their_pages() {
        let policy = Policy::init(3, 2, 64, 0, 700, 7, 1).unwrap();
        let view = policy.view();
        let total = *view.offsets.last().unwrap() + *view.sizes.last().unwrap() as usize;
        let tmp = TempDir::new("window");
        let history = [3u32, 11];
        let tokens = [5u32, 9, 5, 9, 5, 0, 17, 5, 9, 33, 5];
        let rows = total.div_ceil(2);
        // Adaptation: the window's rows must include one crossing a page
        // boundary on whichever page phase the platform's owned buffer
        // lands on; choose the phase from the window's first id rather than
        // rely on mmap placement luck.
        let mut table = Table::open(&tmp, rows, 0);
        use tensorfold_core::mapped_rows::PAGE;
        let first_rows = {
            let mut tail = [3u32, 11];
            let mut ids = [0usize; 4];
            view.step(&mut tail, tokens[0], &mut ids).unwrap();
            ids
        };
        let first = first_rows[0];
        let shard = first / table.rows;
        let off = table.data_start + table.shards[shard].start + (first % table.rows) * ROW_BYTES;
        let shift = (PAGE - 1 - off % PAGE) % PAGE;
        table = Table::open(&tmp, rows, shift);
        let mut problem = Problem::new();
        let mut off = OutRows::default();
        stage(
            &mut table,
            "t",
            &view,
            0,
            &history,
            &tokens,
            WIDTH,
            &mut problem,
            &mut off,
            None,
        )
        .unwrap();
        let recorder = Recorder::default();
        let call = recorder.advise_closure();
        let advise = Advise { call: &call };
        let mut on = OutRows::default();
        stage(
            &mut table,
            "t",
            &view,
            0,
            &history,
            &tokens,
            WIDTH,
            &mut problem,
            &mut on,
            Some(&advise),
        )
        .unwrap();
        let mut real = OutRows::default();
        let noop = |_: usize, _: usize| {};
        stage(
            &mut table,
            "t",
            &view,
            0,
            &history,
            &tokens,
            WIDTH,
            &mut problem,
            &mut real,
            Some(&Advise { call: &noop }),
        )
        .unwrap();
        assert_eq!(tokens.len() * 4 * WIDTH, off.values.len());
        assert_eq!(off.values, on.values);
        assert_eq!(off.values, real.values);
        // the window's own ids, hashed here on a separate tail: rows in both
        // shards, one read twice, one across a page
        let mut tail = [3u32, 11];
        let mut ids = [0usize; 4];
        let mut want = BTreeSet::new();
        let mut count: BTreeMap<usize, usize> = BTreeMap::new();
        let mut shards = [false, false];
        let mut crossing = false;
        for &token in &tokens {
            view.step(&mut tail, token, &mut ids).unwrap();
            for &id in &ids {
                table.pages(id, &mut want);
                *count.entry(id).or_insert(0) += 1;
                shards[id / table.rows] = true;
                let shard = id / table.rows;
                let e = &table.shards[shard];
                let base = table.storage[table.image_start + table.data_start + e.start..].as_ptr() as usize;
                let at = base + (id % table.rows) * ROW_BYTES;
                crossing = crossing || at / PAGE != (at + ROW_BYTES - 1) / PAGE;
            }
        }
        assert!(shards[0] && shards[1] && crossing && count.len() < tokens.len() * 4);
        recorder.expect_pages(&want);
    }

    /// Upstream `ple_rows_test.zig:173`: a hint that fails leaves the staged
    /// rows as they are.
    #[test]
    fn a_hint_that_fails_leaves_the_staged_rows_as_they_are() {
        let policy = Policy::init(3, 2, 64, 0, 700, 7, 1).unwrap();
        let view = policy.view();
        let total = *view.offsets.last().unwrap() + *view.sizes.last().unwrap() as usize;
        let tmp = TempDir::new("failing");
        let mut table = Table::open(&tmp, total.div_ceil(2), 0);
        let tokens = [5u32, 9, 5, 17];
        let mut problem = Problem::new();
        let mut off = OutRows::default();
        stage(
            &mut table,
            "t",
            &view,
            0,
            &[],
            &tokens,
            WIDTH,
            &mut problem,
            &mut off,
            None,
        )
        .unwrap();
        let recorder = Recorder::default();
        let call = recorder.advise_closure();
        let advise = Advise { call: &call };
        let mut failing = FailingHint { table: &mut table };
        let mut on = OutRows::default();
        stage(
            &mut failing,
            "t",
            &view,
            0,
            &[],
            &tokens,
            WIDTH,
            &mut problem,
            &mut on,
            Some(&advise),
        )
        .unwrap();
        assert_eq!(off.values, on.values);
        assert_eq!(0, recorder.ranges.borrow().len());
    }
}

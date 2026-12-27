//! FlashNext's n-gram tables in host memory: a window's rows gathered from
//! mapped shards for the device.
//!
//! Host subset of `zig/src/families/flashnext/hip/tables.zig` (569 lines):
//! `Shard`, `Rows` (word/table bytes, shard split/locate, spans, gather),
//! `Workers` (page warmer and parked host pool) and the pure host tests. The
//! mapped-checkpoint `Tables.init/deinit` and device upload stay gaps.

use std::sync::{Arc, Mutex};

use crate::host_pages::Warmer;
use crate::host_pool::{Pool, Task, MAX_PARTS};

/// One shard's packed rows and their group tables, as mapped
/// (`tables.zig:13  pub const Shard`).
#[derive(Clone, Copy, Debug)]
pub struct Shard<'a> {
    pub words: &'a [u8],
    pub scales: &'a [u8],
    pub biases: &'a [u8],
}

/// Why a gather was refused (`tables.zig:16  const Error`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    StagingTooSmall,
    NgramRowOutOfRange,
    Pool(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::StagingTooSmall => f.write_str("StagingTooSmall"),
            Error::NgramRowOutOfRange => f.write_str("NgramRowOutOfRange"),
            Error::Pool(s) => write!(f, "Pool({s})"),
        }
    }
}

impl std::error::Error for Error {}

const ROWS_PER_PART: usize = 2;

/// The shard sizes `Rows::split` derives (`tables.zig:48  Split`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Split {
    pub wide: usize,
    pub narrow: usize,
    pub extra: usize,
}

/// A row's shard and its row in it (`tables.zig:63  locate`'s return).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Location {
    pub shard: usize,
    pub row: usize,
}

/// The shards' rows as mapped: what a gather reads, apart from the hasher
/// that names the rows (`tables.zig:23  pub const Rows`).
#[derive(Clone, Debug)]
pub struct Rows<'a> {
    pub shards: Vec<Shard<'a>>,
    /// The first row of each shard, and one past the last.
    pub starts: Vec<usize>,
    /// The first `extra` shards hold `wide` rows and the rest `narrow`;
    /// `wide` is 0 when the sizes do not fit.
    pub wide: usize,
    pub narrow: usize,
    pub extra: usize,
    pub dims: usize,
    pub bits: u8,
    pub group: usize,
}

impl<'a> Rows<'a> {
    /// Bytes of a row's packed words, and of its scales (as of its biases)
    /// (`tables.zig:32-37  wordBytes/tableBytes`).
    #[must_use]
    pub fn word_bytes(&self) -> usize {
        self.dims * usize::from(self.bits) / 8
    }

    #[must_use]
    pub fn table_bytes(&self) -> usize {
        self.dims / self.group * 2
    }

    /// The shard sizes `starts` shows, or zeros when they follow no such run
    /// and a row must be searched for (`tables.zig:48  pub fn split`).
    #[must_use]
    pub fn split(starts: &[usize]) -> Split {
        let zero = Split::default();
        if starts.len() < 2 {
            return zero;
        }
        let n = starts.len() - 1;
        if n == 0 || starts[1].saturating_sub(starts[0]) == 0 {
            return zero;
        }
        let wide = starts[1] - starts[0];
        let mut extra: usize = 1;
        while extra < n && starts[extra + 1].saturating_sub(starts[extra]) == wide {
            extra += 1;
        }
        let narrow = if extra < n {
            starts[extra + 1].saturating_sub(starts[extra])
        } else {
            wide
        };
        if narrow == 0 {
            return zero;
        }
        for i in extra..n {
            if starts[i + 1].saturating_sub(starts[i]) != narrow {
                return zero;
            }
        }
        Split { wide, narrow, extra }
    }

    /// Row `id`'s shard and its row in it: a shard's rows are a contiguous
    /// run, so the sizes need no search (`tables.zig:63  pub fn locate`).
    ///
    /// # Errors
    /// [`Error::NgramRowOutOfRange`] past the last shard's rows.
    pub fn locate(&self, id: u32) -> Result<Location, Error> {
        let at = id as usize;
        if self.shards.is_empty() || self.starts.len() < self.shards.len() + 1 {
            return Err(Error::NgramRowOutOfRange);
        }
        if at >= self.starts[self.shards.len()] {
            return Err(Error::NgramRowOutOfRange);
        }
        if self.wide != 0 {
            let first = self.wide * self.extra;
            if at < first {
                return Ok(Location {
                    shard: at / self.wide,
                    row: at % self.wide,
                });
            }
            let rem = at - first;
            return Ok(Location {
                shard: self.extra + rem / self.narrow,
                row: rem % self.narrow,
            });
        }
        let s = self
            .starts
            .partition_point(|&x| x <= at)
            .saturating_sub(1);
        if s >= self.shards.len() {
            return Err(Error::NgramRowOutOfRange);
        }
        Ok(Location {
            shard: s,
            row: at - self.starts[s],
        })
    }

    /// Every byte a gather reads (a shard's three arrays): the pages a
    /// checkpoint release over the weights keeps (`tables.zig:80  pub fn spans`).
    #[must_use]
    pub fn spans(&self) -> Vec<&'a [u8]> {
        let mut out = Vec::with_capacity(self.shards.len() * 3);
        for s in &self.shards {
            out.push(s.words);
            out.push(s.scales);
            out.push(s.biases);
        }
        out
    }

    /// Each id's packed words, scales and biases into the staging slices in id
    /// order; `w`'s parts warm first (`tables.zig:91  pub fn gather`).
    ///
    /// # Errors
    /// [`Error::StagingTooSmall`], [`Error::NgramRowOutOfRange`] or a pool
    /// failure.
    pub fn gather(
        &self,
        w: &mut Workers,
        ids: &[u32],
        words: &mut [u8],
        scales: &mut [u8],
        biases: &mut [u8],
    ) -> Result<(), Error> {
        let wb = self.word_bytes();
        let tb = self.table_bytes();
        let n = ids.len();
        let need_w = n.checked_mul(wb).ok_or(Error::StagingTooSmall)?;
        let need_t = n.checked_mul(tb).ok_or(Error::StagingTooSmall)?;
        if words.len() < need_w || scales.len() < need_t || biases.len() < need_t {
            return Err(Error::StagingTooSmall);
        }
        let parts = MAX_PARTS.min((n / ROWS_PER_PART).max(1));
        let per = n.div_ceil(parts);
        if w.cold(self, ids) && w.pool.is_some() {
            // Port adaptation: `host_pool::Pool` takes a `'static` task, so the
            // caller stages each part's rows into owned buffers (warming them
            // first, then locating) and the pool's workers copy their own part
            // into a per-part output buffer; `gather` then joins the parts in
            // order. This does not spread the page faults over workers the way
            // upstream's borrowed `Parts` does.
            let mut part_rows: Vec<Vec<RowBytes>> = Vec::with_capacity(parts);
            for p in 0..parts {
                let first = (p * per).min(n);
                let last = (first + per).min(n);
                let mut chunk = Vec::with_capacity(last - first);
                for &id in &ids[first..last] {
                    w.warm_row(self, id);
                    let at = self.locate(id)?;
                    let sh = self.shards[at.shard];
                    chunk.push(RowBytes {
                        words: sh.words[at.row * wb..][..wb].to_vec(),
                        scales: sh.scales[at.row * tb..][..tb].to_vec(),
                        biases: sh.biases[at.row * tb..][..tb].to_vec(),
                    });
                }
                part_rows.push(chunk);
            }
            let outs: Vec<Mutex<OutBufs>> = (0..parts)
                .map(|p| {
                    let first = (p * per).min(n);
                    let last = (first + per).min(n);
                    let rows = last - first;
                    Mutex::new(OutBufs {
                        words: vec![0u8; rows * wb],
                        scales: vec![0u8; rows * tb],
                        biases: vec![0u8; rows * tb],
                    })
                })
                .collect();
            let task = Arc::new(GatherTask {
                parts: part_rows,
                wb,
                tb,
                out: outs,
            });
            let pool = w.pool.as_ref().expect("checked");
            pool.run(parts, task.clone())
                .map_err(|e| Error::Pool(e.to_string()))?;
            for (p, slot) in task.out.iter().enumerate() {
                let first = (p * per).min(n);
                let last = (first + per).min(n);
                let out = slot
                    .lock()
                    .map_err(|_| Error::Pool("poisoned".to_string()))?;
                words[first * wb..last * wb].copy_from_slice(&out.words);
                scales[first * tb..last * tb].copy_from_slice(&out.scales);
                biases[first * tb..last * tb].copy_from_slice(&out.biases);
            }
            return Ok(());
        }
        // warm each part's rows immediately before copying that part, as
        // upstream `Parts.part` does: the reads of a part wait together
        let mut first = 0usize;
        while first < n {
            let last = (first + per).min(n);
            for &id in &ids[first..last] {
                w.warm_row(self, id);
            }
            for (idx, &id) in ids[first..last].iter().enumerate() {
                let at = self.locate(id)?;
                let sh = self.shards[at.shard];
                let i = first + idx;
                words[i * wb..][..wb].copy_from_slice(&sh.words[at.row * wb..][..wb]);
                scales[i * tb..][..tb].copy_from_slice(&sh.scales[at.row * tb..][..tb]);
                biases[i * tb..][..tb].copy_from_slice(&sh.biases[at.row * tb..][..tb]);
            }
            first = last;
        }
        Ok(())
    }
}

struct OutBufs {
    words: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
}

struct RowBytes {
    words: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
}

/// One gather part: copies the staged rows of `part` into that part's own
/// output buffer (no shared lock across parts); `gather` then joins them in
/// order into the caller's slices.
struct GatherTask {
    parts: Vec<Vec<RowBytes>>,
    wb: usize,
    tb: usize,
    out: Vec<Mutex<OutBufs>>,
}

impl Task for GatherTask {
    fn run(&self, part: usize) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let Some(rows) = self.parts.get(part) else {
            return Ok(());
        };
        if rows.is_empty() {
            return Ok(());
        }
        let mut out = self.out[part]
            .lock()
            .map_err(|_| Error::Pool("poisoned".to_string()))?;
        for (i, row) in rows.iter().enumerate() {
            out.words[i * self.wb..][..self.wb].copy_from_slice(&row.words);
            out.scales[i * self.tb..][..self.tb].copy_from_slice(&row.scales);
            out.biases[i * self.tb..][..self.tb].copy_from_slice(&row.biases);
        }
        Ok(())
    }
}

/// The parked workers a gather spreads its page faults over (none: the caller
/// gathers alone) and the pages it warms (`tables.zig:117  pub const Workers`).
pub struct Workers {
    pub pool: Option<Pool>,
    pub warmer: Warmer,
}

impl Workers {
    /// Whether a row of `ids` holds a page no gather asked for yet (a warm
    /// gather copies alone, waking no worker) (`tables.zig:122  pub fn cold`).
    pub fn cold(&mut self, r: &Rows<'_>, ids: &[u32]) -> bool {
        let wb = r.word_bytes();
        let tb = r.table_bytes();
        for &id in ids {
            let Ok(at) = r.locate(id) else { continue };
            let sh = r.shards[at.shard];
            let region = at.shard * 3;
            let words = sh.words.get(at.row * wb..).and_then(|s| s.get(..wb));
            let scales = sh.scales.get(at.row * tb..).and_then(|s| s.get(..tb));
            let biases = sh.biases.get(at.row * tb..).and_then(|s| s.get(..tb));
            if words.is_some_and(|b| self.warmer.cold(region, b))
                || scales.is_some_and(|b| self.warmer.cold(region + 1, b))
                || biases.is_some_and(|b| self.warmer.cold(region + 2, b))
            {
                return true;
            }
        }
        false
    }

    /// Row `id`'s three pages, best effort: a row past the last shard is
    /// refused by the copy (`tables.zig:169  fn ask`).
    fn warm_row(&mut self, r: &Rows<'_>, id: u32) {
        let Ok(at) = r.locate(id) else { return };
        let sh = r.shards[at.shard];
        let wb = r.word_bytes();
        let tb = r.table_bytes();
        let region = at.shard * 3;
        if let Some(b) = sh.words.get(at.row * wb..).and_then(|s| s.get(..wb)) {
            self.warmer.warm(region, b);
        }
        if let Some(b) = sh.scales.get(at.row * tb..).and_then(|s| s.get(..tb)) {
            self.warmer.warm(region + 1, b);
        }
        if let Some(b) = sh.biases.get(at.row * tb..).and_then(|s| s.get(..tb)) {
            self.warmer.warm(region + 2, b);
        }
    }
}

/// No kernel advice: tests only need the warmer's seen-page bookkeeping.
#[cfg(test)]
fn no_advise() -> crate::host_pages::Advise {
    std::rc::Rc::new(|_, _, _| crate::host_pages::Advised::Ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Staging {
        words: Vec<u8>,
        scales: Vec<u8>,
        biases: Vec<u8>,
    }

    /// Synthetic shards (`tables.zig:302  const Fake`): arrays leaked in the
    /// test process so the borrowed `Rows` can point at them.
    struct Fake {
        rows: Rows<'static>,
        workers: Workers,
        spans: Vec<&'static [u8]>,
    }

    impl Fake {
        fn init(sizes: &[usize], dims: usize, bits: u8, group: usize, with_pool: bool) -> Fake {
            let wb = dims * usize::from(bits) / 8;
            let tb = dims / group * 2;
            let total: usize = sizes.iter().sum();
            let a0: &'static mut [u8] = Box::leak(vec![0u8; total * wb].into_boxed_slice());
            for (i, b) in a0.iter_mut().enumerate() {
                *b = (i.wrapping_mul(7).wrapping_add(wb)) as u8;
            }
            let a1: &'static mut [u8] = Box::leak(vec![0u8; total * tb].into_boxed_slice());
            for (i, b) in a1.iter_mut().enumerate() {
                *b = (i.wrapping_mul(3).wrapping_add(tb)) as u8;
            }
            let a2: &'static mut [u8] = Box::leak(vec![0u8; total * tb].into_boxed_slice());
            for (i, b) in a2.iter_mut().enumerate() {
                *b = (i.wrapping_mul(11).wrapping_add(tb)) as u8;
            }
            let mut starts = vec![0usize; sizes.len() + 1];
            for (i, &n) in sizes.iter().enumerate() {
                starts[i + 1] = starts[i] + n;
            }
            let shards: Vec<Shard<'static>> = sizes
                .iter()
                .enumerate()
                .map(|(i, &n)| {
                    let from = starts[i];
                    Shard {
                        words: &a0[from * wb..][..n * wb],
                        scales: &a1[from * tb..][..n * tb],
                        biases: &a2[from * tb..][..n * tb],
                    }
                })
                .collect();
            let split = Rows::split(&starts);
            let rows = Rows {
                shards,
                starts,
                wide: split.wide,
                narrow: split.narrow,
                extra: split.extra,
                dims,
                bits,
                group,
            };
            let spans: Vec<&'static [u8]> = rows
                .shards
                .iter()
                .flat_map(|s| [s.words, s.scales, s.biases])
                .collect();
            let refs: Vec<&[u8]> = spans.clone();
            let warmer = Warmer::init(&refs, no_advise());
            let pool = if with_pool { Some(Pool::new()) } else { None };
            Fake {
                rows,
                workers: Workers { pool, warmer },
                spans,
            }
        }

        fn reset_warmer(&mut self) {
            let refs: Vec<&[u8]> = self.spans.clone();
            let warmer = Warmer::init(&refs, no_advise());
            self.workers.warmer = warmer;
        }

        fn gathered(&mut self, ids: &[u32]) -> Result<Staging, Error> {
            let wb = self.rows.word_bytes();
            let tb = self.rows.table_bytes();
            let mut st = Staging {
                words: vec![0u8; ids.len() * wb],
                scales: vec![0u8; ids.len() * tb],
                biases: vec![0u8; ids.len() * tb],
            };
            self.rows.gather(
                &mut self.workers,
                ids,
                &mut st.words,
                &mut st.scales,
                &mut st.biases,
            )?;
            Ok(st)
        }
    }

    /// The gather before the sizes were read off `starts`: one row at a time,
    /// its shard searched for (`tables.zig:281  fn searchedGather`).
    fn searched_gather(
        r: &Rows<'_>,
        ids: &[u32],
        words: &mut [u8],
        scales: &mut [u8],
        biases: &mut [u8],
    ) -> Result<(), Error> {
        let wb = r.word_bytes();
        let tb = r.table_bytes();
        if words.len() < ids.len() * wb || scales.len() < ids.len() * tb || biases.len() < ids.len() * tb
        {
            return Err(Error::StagingTooSmall);
        }
        for (i, &id) in ids.iter().enumerate() {
            let s = r
                .starts
                .partition_point(|&x| x <= id as usize)
                .saturating_sub(1);
            if s >= r.shards.len() {
                return Err(Error::NgramRowOutOfRange);
            }
            let row = id as usize - r.starts[s];
            let sh = r.shards[s];
            words[i * wb..][..wb].copy_from_slice(&sh.words[row * wb..][..wb]);
            scales[i * tb..][..tb].copy_from_slice(&sh.scales[row * tb..][..tb]);
            biases[i * tb..][..tb].copy_from_slice(&sh.biases[row * tb..][..tb]);
        }
        Ok(())
    }

    fn zeros(len: usize) -> Vec<u8> {
        vec![0u8; len]
    }

    /// Mirrors `tables.zig:393` test "a row's shard comes from the sizes alone:
    /// every id of a remainder split finds the searched shard".
    #[test]
    fn hip_tables_row_shard_from_remainder_split() {
        let mut sizes = [250usize; 128];
        for n in &mut sizes[..3] {
            *n = 251;
        }
        let total: usize = sizes.iter().sum();
        let ids: Vec<u32> = (0..total as u32).collect();
        let f = Fake::init(&sizes, 160, 4, 32, false);
        assert_eq!(251, f.rows.wide);
        assert_eq!(250, f.rows.narrow);
        assert_eq!(3, f.rows.extra);
        let mut shard = 0usize;
        for &id in &ids {
            let at = f.rows.locate(id).unwrap();
            if id as usize == f.rows.starts[shard + 1] {
                shard += 1;
            }
            assert_eq!(shard, at.shard);
            assert_eq!(id as usize - f.rows.starts[shard], at.row);
        }
        assert_eq!(
            Err(Error::NgramRowOutOfRange),
            f.rows.locate(f.rows.starts[128] as u32)
        );
    }

    /// Mirrors `tables.zig:418` test "gather: the sizes' fast path copies the
    /// same bytes as a shard search for every id".
    #[test]
    fn hip_tables_gather_fast_path_matches_shard_search() {
        let cases: &[&[usize]] = &[
            &[],
            &[97],
            &[40, 40, 40, 40],
            &[41, 41, 40, 40],
            &[40, 39, 41, 40],
            &[250, 250, 250],
        ];
        for sizes in cases {
            let mut ids = [0u32; 256];
            let mut n = 0usize;
            let total: usize = sizes.iter().sum();
            while n < ids.len() && n < total {
                ids[n] = ((n * 37) % total) as u32;
                n += 1;
            }
            let mut f = Fake::init(sizes, 160, 4, 32, false);
            let wb = f.rows.word_bytes();
            let tb = f.rows.table_bytes();
            let mut want = zeros(n * wb);
            let mut want_scales = zeros(n * tb);
            let mut want_biases = zeros(n * tb);
            searched_gather(
                &f.rows,
                &ids[..n],
                &mut want,
                &mut want_scales,
                &mut want_biases,
            )
            .unwrap();
            let got = f.gathered(&ids[..n]).unwrap();
            assert_eq!(want, got.words);
            assert_eq!(want_scales, got.scales);
            assert_eq!(want_biases, got.biases);
        }
    }

    /// Mirrors `tables.zig:451` test "gather: rows copied by several threads
    /// equal one thread's, and a bad row or a short staging is refused".
    #[test]
    fn hip_tables_gather_refuses_bad_row_and_short_staging() {
        let mut sizes = [300usize; 64];
        for s in &mut sizes[..8] {
            *s = 301;
        }
        let total: usize = sizes.iter().sum();
        let ids: Vec<u32> = (0..8192).map(|i| ((i * 7919) % total) as u32).collect();
        let mut f = Fake::init(&sizes, 160, 4, 32, false);
        let wb = f.rows.word_bytes();
        let tb = f.rows.table_bytes();
        let mut want = zeros(ids.len() * wb);
        let mut want_scales = zeros(ids.len() * tb);
        let mut want_biases = zeros(ids.len() * tb);
        searched_gather(
            &f.rows,
            &ids,
            &mut want,
            &mut want_scales,
            &mut want_biases,
        )
        .unwrap();
        let got = f.gathered(&ids).unwrap();
        assert_eq!(want, got.words);
        assert_eq!(want_scales, got.scales);
        assert_eq!(want_biases, got.biases);
        // an id past the last row, and staging that cannot hold the rows the ids ask for
        let mut past = ids.clone();
        past[0] = f.rows.starts[sizes.len()] as u32;
        let mut small = zeros(ids.len() * wb);
        assert_eq!(
            Err(Error::NgramRowOutOfRange),
            f.rows.gather(
                &mut f.workers,
                &past,
                &mut small,
                &mut want_scales,
                &mut want_biases
            )
        );
        let short_len = small.len() - 1;
        assert_eq!(
            Err(Error::StagingTooSmall),
            f.rows.gather(
                &mut f.workers,
                &ids,
                &mut small[..short_len],
                &mut want_scales,
                &mut want_biases
            )
        );
    }

    /// Mirrors `tables.zig:483` test "gather: the parked pool's parts copy the
    /// same bytes as one thread for every id count".
    #[test]
    fn hip_tables_pool_parts_equal_one_thread() {
        let mut sizes = [120usize; 48];
        for s in &mut sizes[..4] {
            *s = 121;
        }
        let total: usize = sizes.iter().sum();
        let all: Vec<u32> = (0..8193).map(|i| ((i * 7919) % total) as u32).collect();
        let one = Fake::init(&sizes, 160, 4, 32, false);
        let mut many = Fake::init(&sizes, 160, 4, 32, true);
        for n in [0usize, 1, 16, 17, 256, 4096, 8192] {
            let ids = &all[..n];
            many.reset_warmer();
            let got = many.gathered(ids).unwrap();
            let wb = one.rows.word_bytes();
            let tb = one.rows.table_bytes();
            let mut want = zeros(n * wb);
            let mut want_scales = zeros(n * tb);
            let mut want_biases = zeros(n * tb);
            searched_gather(
                &one.rows,
                ids,
                &mut want,
                &mut want_scales,
                &mut want_biases,
            )
            .unwrap();
            assert_eq!(want, got.words);
            assert_eq!(want_scales, got.scales);
            assert_eq!(want_biases, got.biases);
        }
        assert_eq!(
            MAX_PARTS - 1,
            many.workers.pool.as_ref().unwrap().spawned()
        );
    }

    /// Mirrors `tables.zig:517` test "gather: a cold call wakes the pool and
    /// the same ids gathered again stay on the caller".
    #[test]
    fn hip_tables_cold_call_wakes_pool_and_warm_stays_on_caller() {
        let sizes = [300usize; 4];
        let ids: Vec<u32> = (0..64u32).map(|i| (i * 7919) % 1200).collect();
        let mut f = Fake::init(&sizes, 160, 4, 32, true);
        let wb = f.rows.word_bytes();
        let tb = f.rows.table_bytes();
        let mut got = Staging {
            words: zeros(ids.len() * wb),
            scales: zeros(ids.len() * tb),
            biases: zeros(ids.len() * tb),
        };
        let mut want = zeros(ids.len() * wb);
        let mut want_scales = zeros(ids.len() * tb);
        let mut want_biases = zeros(ids.len() * tb);
        searched_gather(
            &f.rows,
            &ids,
            &mut want,
            &mut want_scales,
            &mut want_biases,
        )
        .unwrap();
        assert!(f.workers.cold(&f.rows, &ids));
        f.rows
            .gather(
                &mut f.workers,
                &ids,
                &mut got.words,
                &mut got.scales,
                &mut got.biases,
            )
            .unwrap();
        assert!(!f.workers.cold(&f.rows, &ids));
        assert_eq!(want, got.words);
        assert_eq!(want_scales, got.scales);
        assert_eq!(want_biases, got.biases);
        let cold_calls = f.workers.pool.as_ref().unwrap().calls();
        assert!(cold_calls >= 1);
        f.rows
            .gather(
                &mut f.workers,
                &ids,
                &mut got.words,
                &mut got.scales,
                &mut got.biases,
            )
            .unwrap();
        assert_eq!(want, got.words);
        assert_eq!(want_scales, got.scales);
        assert_eq!(want_biases, got.biases);
        assert_eq!(cold_calls, f.workers.pool.as_ref().unwrap().calls());
    }

    /// Mirrors `tables.552` test "spans: one byte range for each of the three
    /// tensors of every shard".
    #[test]
    fn hip_tables_spans_cover_three_tensors_each_shard() {
        let f = Fake::init(&[2, 2, 2], 160, 4, 32, false);
        let ranges = f.rows.spans();
        assert_eq!(9, ranges.len());
        for (i, r) in ranges.iter().enumerate() {
            let shard = f.rows.shards[i / 3];
            let want = match i % 3 {
                0 => shard.words,
                1 => shard.scales,
                _ => shard.biases,
            };
            assert_eq!(r.as_ptr(), want.as_ptr());
        }
    }
    /// Port-added: the pool cold path refuses an out-of-range id the same way
    /// the caller path does (the staged copy checks `locate` before `pool.run`).
    #[test]
    fn hip_tables_pool_cold_path_refuses_bad_row() {
        let sizes = [8usize; 4];
        let total: usize = sizes.iter().sum();
        let mut f = Fake::init(&sizes, 160, 4, 32, true);
        let wb = f.rows.word_bytes();
        let tb = f.rows.table_bytes();
        let mut ids = vec![0u32, 1, 2, 3];
        let mut words = zeros(ids.len() * wb);
        let mut scales = zeros(ids.len() * tb);
        let mut biases = zeros(ids.len() * tb);
        ids[2] = total as u32;
        assert_eq!(
            Err(Error::NgramRowOutOfRange),
            f.rows
                .gather(&mut f.workers, &ids, &mut words, &mut scales, &mut biases)
        );
        assert_eq!(0, f.workers.pool.as_ref().unwrap().calls());
    }

    /// Port-added: a shard run with unequal sizes (`wide == 0`) takes the
    /// pool path too and matches the searched gather.
    #[test]
    fn hip_tables_pool_non_wide_split_matches_searched_gather() {
        let sizes = [3usize, 5, 2, 7, 4];
        let total: usize = sizes.iter().sum();
        let ids: Vec<u32> = (0..64u32).map(|i| (i * 13) % total as u32).collect();
        let mut f = Fake::init(&sizes, 160, 4, 32, true);
        assert_eq!(0, f.rows.wide);
        let wb = f.rows.word_bytes();
        let tb = f.rows.table_bytes();
        let mut want = zeros(ids.len() * wb);
        let mut want_scales = zeros(ids.len() * tb);
        let mut want_biases = zeros(ids.len() * tb);
        searched_gather(
            &f.rows,
            &ids,
            &mut want,
            &mut want_scales,
            &mut want_biases,
        )
        .unwrap();
        let got = f.gathered(&ids).unwrap();
        assert_eq!(want, got.words);
        assert_eq!(want_scales, got.scales);
        assert_eq!(want_biases, got.biases);
        assert_eq!(1, f.workers.pool.as_ref().unwrap().calls());
    }
}

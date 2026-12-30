//! Read distinct PLE rows in table order, then copy duplicates after the parked
//! readers have joined.
//!
//! Port of `zig/src/families/flashnext/cuda_ple_gather.zig` (77 lines): `run`
//! (`:5`) and its inline walk (`:51`) over the crate's safe [`host_pool::Pool`].
//!
//! Labelled adaptations:
//! - The generic upstream reader's fields become the [`Reader`] trait
//!   (`dh`, `pool`, `fill`); errors are the shared [`Error`] enum rather than
//!   `anyerror`.
//! - `host_pool::Pool` tasks are owned `'static` trait objects, so `run` takes
//!   `Arc<R>` and fills one owned staging row buffer under a mutex, copying it
//!   back to `out` once; upstream borrows `out` directly across `Split.part`.

use std::error::Error as StdError;
use std::sync::{Arc, Mutex};

use crate::host_pool::{self, MAX_PARTS, Pool, Task};

/// The gather refusals and reader/pool errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    MissingTensor,
    BadSafetensors,
    Io(String),
    Json(String),
    DuplicateRead,
    Pool(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            Error::MissingTensor => f.write_str("MissingTensor"),
            Error::BadSafetensors => f.write_str("BadSafetensors"),
            Error::Io(e) | Error::Json(e) | Error::Pool(e) => f.write_str(e),
            Error::DuplicateRead => f.write_str("DuplicateRead"),
        }
    }
}

impl StdError for Error {}

/// The upstream generic reader's fields (`g.dh`, `g.pool`, `g.fill`).
pub trait Reader {
    /// One row's width (upstream `g.hash.dh`).
    fn dh(&self) -> usize;
    /// The parked worker pool, or None for the caller's thread alone.
    fn pool(&self) -> Option<&Pool>;
    /// Fill rows `lo..hi` of `ids` into `out`.
    ///
    /// # Errors
    /// The reader's refusal.
    fn fill(&self, ids: &[i64], out: &mut [u16], lo: usize, hi: usize) -> Result<(), Error>;
}

struct FillTask<R: Reader + Send + Sync + 'static> {
    reader: Arc<R>,
    ids: Arc<Vec<i64>>,
    out: Arc<Mutex<Vec<u16>>>,
    heads: Vec<usize>,
    per: usize,
}

impl<R: Reader + Send + Sync + 'static> Task for FillTask<R> {
    fn run(&self, part: usize) -> Result<(), Box<dyn StdError + Send + Sync>> {
        let lo = (part * self.per).min(self.heads.len());
        let hi = (lo + self.per).min(self.heads.len());
        let mut guard = self.out.lock().unwrap_or_else(|e| e.into_inner());
        for &index in &self.heads[lo..hi] {
            self.reader
                .fill(&self.ids, &mut guard, index, index + 1)
                .map_err(|e| Box::new(e) as Box<dyn StdError + Send + Sync>)?;
        }
        Ok(())
    }
}

fn from_pool(e: host_pool::Error) -> Error {
    match e {
        host_pool::Error::Part(boxed) => match boxed.downcast::<Error>() {
            Ok(own) => *own,
            Err(other) => Error::Pool(other.to_string()),
        },
        other => Error::Pool(other.to_string()),
    }
}

/// Read distinct PLE rows in table order, then copy duplicates after the parked
/// readers have joined.
///
/// Upstream: `cuda_ple_gather.zig:5  pub fn run`.
///
/// # Errors
/// The reader's or pool's refusal.
pub fn run<R: Reader + Send + Sync + 'static>(
    g: Arc<R>,
    ids: &[i64],
    out: &mut [u16],
) -> Result<(), Error> {
    let mut order: Vec<usize> = (0..ids.len()).collect();
    order.sort_by(|&a, &b| ids[a].cmp(&ids[b]).then(a.cmp(&b)));
    let mut heads: Vec<usize> = Vec::new();
    for (i, &index) in order.iter().enumerate() {
        if i == 0 || ids[index] != ids[order[i - 1]] {
            heads.push(index);
        }
    }
    let count = heads.len();
    let parts = if g.pool().is_none() {
        1
    } else {
        (count / 4).clamp(1, MAX_PARTS)
    };
    let per = count.div_ceil(parts);
    let staging = Arc::new(Mutex::new(out.to_vec()));
    let task: Arc<dyn Task> = Arc::new(FillTask {
        reader: g.clone(),
        ids: Arc::new(ids.to_vec()),
        out: staging.clone(),
        heads,
        per,
    });
    if let Some(pool) = g.pool() {
        pool.run(parts, task.clone()).map_err(from_pool)?;
    } else {
        task.run(0)
            .map_err(|boxed| match boxed.downcast::<Error>() {
                Ok(own) => *own,
                Err(other) => Error::Pool(other.to_string()),
            })?;
    }
    let copied = staging.lock().unwrap_or_else(|e| e.into_inner()).clone();
    out.copy_from_slice(&copied);
    let width = g.dh();
    let mut first = 0usize;
    for (i, &index) in order.iter().enumerate() {
        if i == 0 || ids[index] != ids[order[i - 1]] {
            first = index;
        } else {
            out.copy_within(first * width..first * width + width, index * width);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// Upstream: `cuda_ple_gather.zig:51  test "PLE distinct gather: each unique table row is read once and duplicates wait for every reader"`.
    #[test]
    fn ple_distinct_gather_reads_each_unique_row_once_and_duplicates_wait() {
        struct TestReader {
            pool: Option<Pool>,
            hits: [AtomicU32; 32],
        }
        impl Reader for TestReader {
            fn dh(&self) -> usize {
                2
            }
            fn pool(&self) -> Option<&Pool> {
                self.pool.as_ref()
            }
            fn fill(
                &self,
                ids: &[i64],
                out: &mut [u16],
                lo: usize,
                hi: usize,
            ) -> Result<(), Error> {
                for i in lo..hi {
                    let id = ids[i] as usize;
                    if self.hits[id].fetch_add(1, Ordering::Relaxed) != 0 {
                        return Err(Error::DuplicateRead);
                    }
                    out[2 * i] = (id * 17) as u16;
                    out[2 * i + 1] = (id * 19) as u16;
                }
                Ok(())
            }
        }
        let reader = Arc::new(TestReader {
            pool: Some(Pool::new()),
            hits: std::array::from_fn(|_| AtomicU32::new(0)),
        });
        let mut ids = [0i64; 257];
        for (i, v) in ids.iter_mut().enumerate() {
            *v = ((i * 13) % 32) as i64;
        }
        let mut out = [0xbeefu16; 2 * 257 + 2];
        let end = out.len() - 1;
        run(reader.clone(), &ids, &mut out[1..end]).unwrap();
        for (i, &id) in ids.iter().enumerate() {
            assert_eq!((id * 17) as u16, out[1 + 2 * i]);
            assert_eq!((id * 19) as u16, out[2 + 2 * i]);
        }
        for n in &reader.hits {
            assert_eq!(1, n.load(Ordering::Relaxed));
        }
        assert_eq!(0xbeef, out[0]);
        assert_eq!(0xbeef, out[out.len() - 1]);
    }
}

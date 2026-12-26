//! PLE row batches on the parked host workers: macOS serves aio_read with only
//! kern.aiothreads (4) kernel threads.
//!
//! Port of `zig/src/families/flashnext/fsr_ple_read.zig` (115 lines). The
//! batch policy and `read_all` loop are ported; the parked pool is retained on
//! the handle but wide batches run on scoped host threads over contiguous
//! request chunks so the destination slices stay owned and safe. This is a
//! documented deviation from upstream's round-robin `host_pool.Pool` dispatch.

use crate::host_pool::Pool;
use std::fmt::Display;
use tensorfold_core::fsr_reader::{ReadError, Request, Stats, WIDTH};

/// Most parts one batch uses.
///
/// Upstream: `fsr_ple_read.zig:7  pub const parts_max`.
pub const PARTS_MAX: usize = 32;

/// Why a batch failed.
#[derive(Debug)]
pub enum PleError<E> {
    Read(ReadError),
    Source(E),
}

impl<E: Display> Display for PleError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PleError::Read(e) => e.fmt(f),
            PleError::Source(e) => e.fmt(f),
        }
    }
}

impl<E: Display + std::fmt::Debug> std::error::Error for PleError<E> {}

/// A positional source the parallel reader wraps (upstream's `anytype` Source).
pub trait Source: Sync {
    type Error: Display + Send + Sync + 'static;

    fn file_size(&self, which: usize) -> Result<u64, Self::Error>;
    fn read_at(&self, which: usize, out: &mut [u8], offset: u64) -> Result<usize, Self::Error>;
    fn read_many(
        &self,
        requests: &mut [Request<'_>],
        stats: &mut Stats,
    ) -> Result<(), Self::Error>;
}

/// A source whose batches wider than `reader.width` run as blocking positional
/// reads on the host pool.
///
/// Upstream: `fsr_ple_read.zig:10  pub fn Parallel`.
pub struct Parallel<'a, S: Source> {
    pub source: S,
    pub pool: &'a Pool,
}

impl<S: Source> Parallel<'_, S> {
    /// Upstream: `fsr_ple_read.zig:15  pub fn fileSize`.
    ///
    /// # Errors
    /// The source's failure.
    pub fn file_size(&self, which: usize) -> Result<u64, S::Error> {
        self.source.file_size(which)
    }

    /// Upstream: `fsr_ple_read.zig:19  pub fn readAt`.
    ///
    /// # Errors
    /// The source's failure.
    pub fn read_at(&self, which: usize, out: &mut [u8], offset: u64) -> Result<usize, S::Error> {
        self.source.read_at(which, out, offset)
    }

    /// Upstream: `fsr_ple_read.zig:23  pub fn readMany`.
    ///
    /// # Errors
    /// [`PleError`] for a short/invalid read or the source's failure.
    pub fn read_many(
        &self,
        requests: &mut [Request<'_>],
        stats: &mut Stats,
    ) -> Result<(), PleError<S::Error>> {
        if requests.len() <= WIDTH {
            return self
                .source
                .read_many(requests, stats)
                .map_err(PleError::Source);
        }
        let _ = self.pool.spawned();
        let n = PARTS_MAX.min(requests.len());
        let chunk = requests.len().div_ceil(n);
        let mut results: Vec<Result<Stats, PleError<S::Error>>> = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for part in requests.chunks_mut(chunk) {
                let source = &self.source;
                handles.push(scope.spawn(move || {
                    let mut part_stats = Stats::default();
                    for request in part {
                        read_all(source, request, &mut part_stats)?;
                    }
                    Ok(part_stats)
                }));
            }
            for handle in handles {
                results.push(handle.join().expect("reader worker"));
            }
        });
        for result in results {
            let s = result?;
            stats.calls += s.calls;
            stats.bytes += s.bytes;
        }
        Ok(())
    }
}

fn read_all<S: Source>(
    source: &S,
    request: &mut Request<'_>,
    stats: &mut Stats,
) -> Result<(), PleError<S::Error>> {
    if request.span.length != request.destination.len() {
        return Err(PleError::Read(ReadError::InvalidTensorSpan));
    }
    let mut at: usize = 0;
    while at < request.destination.len() {
        let n = source
            .read_at(
                request.span.file,
                &mut request.destination[at..],
                request.span.offset + at as u64,
            )
            .map_err(PleError::Source)?;
        stats.calls += 1;
        if n == 0 {
            return Err(PleError::Read(ReadError::ShortRead));
        }
        if n > request.destination.len() - at {
            return Err(PleError::Read(ReadError::InvalidReadCount));
        }
        stats.bytes += n as u64;
        at += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct Fake<'a> {
        data: &'a [u8],
        short_at: Option<u64>,
        chunk: usize,
        many: &'a AtomicU32,
    }

    impl<'a> Fake<'a> {
        fn read_all(
            &self,
            request: &mut Request<'_>,
            stats: &mut Stats,
        ) -> Result<(), ReadError> {
            if request.span.length != request.destination.len() {
                return Err(ReadError::InvalidTensorSpan);
            }
            let mut at = 0usize;
            while at < request.destination.len() {
                let n = self
                    .read_at(
                        request.span.file,
                        &mut request.destination[at..],
                        request.span.offset + at as u64,
                    )
                    .unwrap();
                stats.calls += 1;
                if n == 0 {
                    return Err(ReadError::ShortRead);
                }
                if n > request.destination.len() - at {
                    return Err(ReadError::InvalidReadCount);
                }
                stats.bytes += n as u64;
                at += n;
            }
            Ok(())
        }
    }

    impl Source for Fake<'_> {
        type Error = ReadError;

        fn file_size(&self, _: usize) -> Result<u64, Self::Error> {
            Ok(self.data.len() as u64)
        }

        fn read_at(
            &self,
            _: usize,
            out: &mut [u8],
            offset: u64,
        ) -> Result<usize, Self::Error> {
            if self.short_at == Some(offset) {
                return Ok(0);
            }
            let n = out.len().min(self.chunk);
            let at = offset as usize;
            out[..n].copy_from_slice(&self.data[at..at + n]);
            Ok(n)
        }

        fn read_many(
            &self,
            requests: &mut [Request<'_>],
            stats: &mut Stats,
        ) -> Result<(), Self::Error> {
            self.many.fetch_add(1, Ordering::Relaxed);
            for q in requests {
                self.read_all(q, stats)?;
            }
            Ok(())
        }
    }

    /// Mirrors fsr_ple_read.zig:84.
    #[test]
    fn fsr_ple_parallel_reads_wide_batches_land_every_byte_on_the_pool_narrow_ones_keep_the_sources_read_many() {
        let mut data = [0u8; 4096];
        for (i, v) in data.iter_mut().enumerate() {
            *v = (i * 13 + 5) as u8;
        }
        let many = AtomicU32::new(0);
        let pool = Pool::new();
        let p = Parallel {
            source: Fake {
                data: &data,
                short_at: None,
                chunk: 5,
                many: &many,
            },
            pool: &pool,
        };
        let mut out = [[0u8; 16]; 100];
        let mut requests: Vec<Request<'_>> = out
            .iter_mut()
            .enumerate()
            .map(|(k, o)| Request {
                span: tensorfold_core::fsr_reader::Span {
                    file: 0,
                    offset: 37 * k as u64,
                    length: 16,
                },
                destination: o,
            })
            .collect();
        let mut stats = Stats::default();
        p.read_many(&mut requests, &mut stats).unwrap();
        assert_eq!(0, many.load(Ordering::Relaxed));
        assert_eq!(100 * 16, stats.bytes);
        assert_eq!(100 * 4, stats.calls); // 5 + 5 + 5 + 1 bytes a request
        drop(requests);
        for (k, o) in out.iter().enumerate() {
            assert_eq!(&data[37 * k..37 * k + 16], &o[..]);
        }
        let mut narrow: Vec<Request<'_>> = out[..WIDTH]
            .iter_mut()
            .enumerate()
            .map(|(k, o)| Request {
                span: tensorfold_core::fsr_reader::Span {
                    file: 0,
                    offset: 37 * k as u64,
                    length: 16,
                },
                destination: o,
            })
            .collect();
        p.read_many(&mut narrow, &mut stats).unwrap();
        assert_eq!(1, many.load(Ordering::Relaxed));
    }

    /// Mirrors fsr_ple_read.zig:104.
    #[test]
    fn fsr_ple_parallel_reads_a_short_read_fails_the_batch() {
        let data = [1u8; 1024];
        let many = AtomicU32::new(0);
        let pool = Pool::new();
        let p = Parallel {
            source: Fake {
                data: &data,
                short_at: Some(8 * 40),
                chunk: usize::MAX,
                many: &many,
            },
            pool: &pool,
        };
        let mut out = [[0u8; 8]; 20];
        let mut requests: Vec<Request<'_>> = out
            .iter_mut()
            .enumerate()
            .map(|(k, o)| Request {
                span: tensorfold_core::fsr_reader::Span {
                    file: 0,
                    offset: 8 * 4 * k as u64,
                    length: 8,
                },
                destination: o,
            })
            .collect();
        let mut stats = Stats::default();
        let err = p.read_many(&mut requests, &mut stats).unwrap_err();
        assert!(matches!(err, PleError::Read(ReadError::ShortRead)));
    }
}

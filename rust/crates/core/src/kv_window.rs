//! A stream's sliding-window pages (P4, #2444): bands of sliding layers in
//! pool pages, retired once no kernel reads it.
//!
//! Port of `zig/src/core/kv_window.zig` (138 lines).
//!
//! Adaptations to Rust:
//! - Allocator arguments are gone: `parts` returns owned [[`Band`]]s and a
//!   partial result is freed by `Drop` rather than an `errdefer`.
//! - `Tables` is a trait (upstream's ctx and function pointer); its write
//!   refusal stays a boxed error, like [`kv_pool::Table`].
//! - `Window::resume_at` is upstream's `resumeAt`.

use crate::kv_pool::{self as kv, Lease, Pool};
use crate::kv_pool_retire as retirement;

/// How a family's sliding layers sit in pool pages: `rows` a page (its full
/// pages'), `per_band` layers a page (kv_window.zig:7 Geometry).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Geometry {
    /// The window: a row at `p` reads keys from `p - w + 1`.
    pub w: u32,
    /// The widest first-key rounding of the family's sliding kernels (1: none).
    pub a: u32,
    pub rows: u32,
    pub bands: u32,
    pub per_band: u32,
    /// Bytes a page holds no row in.
    pub padding: u64,
}

/// A window geometry refusal (kv_window.zig:20).
#[derive(Debug)]
pub enum Error {
    WindowPageTooSmall,
    WindowPagesGone,
    PastReservation,
    Table(Box<dyn std::error::Error>),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::WindowPageTooSmall => f.write_str("WindowPageTooSmall"),
            Error::WindowPagesGone => f.write_str("WindowPagesGone"),
            Error::PastReservation => f.write_str("PastReservation"),
            Error::Table(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<kv::PastReservation> for Error {
    fn from(_: kv::PastReservation) -> Self {
        Error::PastReservation
    }
}

/// The geometry of `layers` sliding layers of `row_bytes` a row (K and V) in
/// pages of `page_bytes` and `rows` rows (kv_window.zig:20).
///
/// # Errors
/// [`Error::WindowPageTooSmall`] on a zero field or when a page cannot hold a
/// band of rows.
pub fn geometry(
    w: u32,
    a: u32,
    rows: u32,
    layers: u32,
    row_bytes: u64,
    page_bytes: u64,
) -> Result<Geometry, Error> {
    if w == 0 || a == 0 || rows == 0 || row_bytes == 0 || layers == 0 {
        return Err(Error::WindowPageTooSmall);
    }
    let band_rows = u64::from(rows) * row_bytes;
    let per = (page_bytes / band_rows).min(u64::from(layers)) as u32;
    if per == 0 {
        return Err(Error::WindowPageTooSmall);
    }
    Ok(Geometry {
        w,
        a,
        rows,
        bands: layers.div_ceil(per),
        per_band: per,
        padding: page_bytes - u64::from(per) * band_rows,
    })
}

/// The first row any sliding kernel loads for a forward whose first query sits
/// at `c` (kv_window.zig:29).
pub fn first(g: Geometry, c: u32) -> u32 {
    let lo = (c + 1).saturating_sub(g.w);
    lo - lo % g.a
}

/// Pages a window needs at most, for chunks of `chunk` rows and `drafts` past
/// them: held, and retired unsettled (kv_window.zig:35).
pub fn promise(g: Geometry, chunk: u32, drafts: u32) -> usize {
    let live = g.w - 1 + g.a - 1 + chunk + drafts;
    // one step's: first() moves a forward's rows and a tile
    let retired = (chunk + drafts + g.a - 1) / g.rows + 1;
    (g.bands * (live.div_ceil(g.rows) + 1 + retired)) as usize
}

/// Where a band's ids reach the device: logical pages from `from` of band
/// `band` (`kv.retirement.none`: never read) (kv_window.zig:42 Tables).
pub trait Tables {
    fn write(&mut self, band: u32, ids: &[u32], from: usize) -> Result<(), Box<dyn std::error::Error>>;
}

/// A band's pages a keep retains: logical pages from `base`, the last partial
/// when the keep is inside it (kv_window.zig:48 Band).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Band {
    pub base: u32,
    pub ids: Vec<u32>,
}

/// One stream's window pages, page-major (`ids[j * bands + b]`); it must not
/// move while credits point at its lease (kv_window.zig:51 Window).
pub struct Window {
    pub lease: Lease,
    pub g: Geometry,
    /// Logical pages below this one are retired (or were never held).
    pub low: u32,
}

impl Window {
    fn pages(&self) -> u32 {
        (self.lease.ids.len() / self.g.bands as usize) as u32
    }

    /// Before forward `token` over rows `[k, end)`: retire pages below
    /// `first(k)` under `token`, then cover `end` (kv_window.zig:62).
    ///
    /// # Errors
    /// [`Error::PastReservation`] when the takes pass the lease's promise, or
    /// the table's write refusal. A failure takes back every page this step
    /// took; pages already retired stay for the caller's settle.
    pub fn step(
        &mut self,
        pool: &mut Pool,
        k: u32,
        end: u32,
        token: u64,
        t: &mut dyn Tables,
    ) -> Result<(), Error> {
        let low = (first(self.g, k) / self.g.rows).min(self.pages());
        // the caller settles `token` after that forward's work (a later one
        // if it never runs), before the next step
        if low > self.low {
            // a retry passes retired entries by and writes their tables again
            for j in self.low..low {
                for b in 0..self.g.bands {
                    let i = (j * self.g.bands + b) as usize;
                    if self.lease.ids[i] != retirement::NONE {
                        retirement::retire(pool, &mut self.lease, i, token);
                    }
                }
            }
            self.reach(t, self.low as usize, low as usize)?;
            self.low = low;
        }
        let need = end.div_ceil(self.g.rows);
        let had = self.pages();
        if need <= had {
            return Ok(());
        }
        let old = self.lease.ids.len();
        // all or nothing: a retry takes and maps them afresh
        let mut refusal = None;
        'takes: for _ in had..need {
            for _ in 0..self.g.bands {
                if let Err(e) = pool.take(&mut self.lease) {
                    refusal = Some(Error::from(e));
                    break 'takes;
                }
            }
        }
        if refusal.is_none()
            && let Err(e) = self.reach(t, had as usize, need as usize)
        {
            refusal = Some(e);
        }
        if let Some(e) = refusal {
            pool.trim(&mut self.lease, old);
            return Err(e);
        }
        Ok(())
    }

    /// Band `b`'s ids of logical pages `[from, to)` to its table, one band at
    /// a time (kv_window.zig:85).
    fn reach(&self, t: &mut dyn Tables, from: usize, to: usize) -> Result<(), Error> {
        if to <= from {
            return Ok(());
        }
        let mut buf = [0u32; 64];
        let bands = self.g.bands as usize;
        for b in 0..bands {
            let mut j = from;
            while j < to {
                let n = (to - j).min(buf.len());
                for (o, jj) in buf[..n].iter_mut().zip(j..) {
                    *o = self.lease.ids[jj * bands + b];
                }
                t.write(b as u32, &buf[..n], j).map_err(Error::Table)?;
                j += n;
            }
        }
        Ok(())
    }

    /// A keep at `at`: each band's pages for rows `[first(at), at)` (ids in
    /// the bands, the caller frees them) (kv_window.zig:100).
    ///
    /// # Errors
    /// [`Error::WindowPagesGone`] when the range is retired or holds a hole.
    pub fn parts(&self, at: u32) -> Result<Vec<Band>, Error> {
        let base = first(self.g, at) / self.g.rows;
        let top = at.div_ceil(self.g.rows);
        if base < self.low || top > self.pages() {
            return Err(Error::WindowPagesGone);
        }
        let bands = self.g.bands as usize;
        let mut out = Vec::with_capacity(bands);
        for b in 0..bands {
            let ids: Vec<u32> = (base..top)
                .map(|j| self.lease.ids[j as usize * bands + b])
                .collect();
            // a hole: a retire that failed midway
            if ids.contains(&retirement::NONE) {
                return Err(Error::WindowPagesGone);
            }
            out.push(Band { base, ids });
        }
        Ok(out)
    }

    /// A resume at `from` into an empty window: entries below `first(from)`
    /// skipped, then pages for the store's copies (kv_window.zig:118).
    ///
    /// # Errors
    /// [`Error::PastReservation`] when the takes pass the lease's promise, or
    /// the table's write refusal.
    pub fn resume_at(
        &mut self,
        pool: &mut Pool,
        from: u32,
        per_band_pages: u32,
        t: &mut dyn Tables,
    ) -> Result<(), Error> {
        debug_assert!(self.lease.ids.is_empty());
        let base = first(self.g, from) / self.g.rows;
        retirement::skip(&mut self.lease, base as usize * self.g.bands as usize);
        self.low = base;
        for _ in 0..per_band_pages {
            for _ in 0..self.g.bands {
                pool.take(&mut self.lease)?;
            }
        }
        self.reach(t, base as usize, (base + per_band_pages) as usize)
    }

    /// The stream ended: its window pages and promise go back
    /// (kv_window.zig:130).
    pub fn finish(&mut self, pool: &mut Pool) {
        pool.finish(&mut self.lease);
        self.low = 0;
    }
}

//! The paged KV pool's host book: lowest-free pages per residue mod W, holder
//! counts, slot page tables, quotas.
//!
//! Port of `zig/src/sessions/pool.zig` (484 lines): this is the families and
//! layout half; the slot page tables and the pool book follow.

/// A cache family: rows of `row_bytes` every `ratio` tokens; `split` families
/// shard by logical page over the ranks.
///
/// Upstream: `pool.zig:9  pub const Family`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Family<'a> {
    pub name: &'a str,
    pub ratio: u32,
    pub row_bytes: u32,
    pub split: bool,
}

impl Family<'_> {
    /// The rows one page holds.
    ///
    /// Upstream: `pool.zig:15  pub fn pageRows`.
    #[must_use]
    pub fn page_rows(&self, page: u32) -> u32 {
        page / self.ratio
    }

    /// Bytes of one page of this family (a whole page's rows).
    ///
    /// Upstream: `pool.zig:20  pub fn pageBytes`.
    #[must_use]
    pub fn page_bytes(&self, page: u32) -> u64 {
        u64::from(self.page_rows(page)) * u64::from(self.row_bytes)
    }
}

/// The pool's families and page size: what a token costs and how pages are laid
/// out.
///
/// Upstream: `pool.zig:26  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout<'a> {
    pub families: &'a [Family<'a>],
    /// Tokens a page (a power of two; 256 for every family we serve).
    pub page: u32,
}

impl Default for Layout<'_> {
    fn default() -> Self {
        Layout { families: &[], page: 256 }
    }
}

impl Layout<'_> {
    /// A rank's bytes a token: the split families count 1 / W.
    ///
    /// Upstream: `pool.zig:32  pub fn bytesPerToken`.
    #[must_use]
    pub fn bytes_per_token(&self, world: u32) -> f64 {
        let mut b: f64 = 0.0;
        for f in self.families {
            b += f64::from(f.row_bytes)
                / f64::from(f.ratio)
                / f64::from(if f.split && world > 1 { world } else { 1 });
        }
        b
    }

    /// A rank's average bytes a page (split families 1 / W): what the residency
    /// budget counts.
    ///
    /// Upstream: `pool.zig:39  pub fn pageBytes`.
    #[must_use]
    pub fn page_bytes(&self, world: u32) -> u64 {
        let mut b: u64 = 0;
        for f in self.families {
            b += f.page_bytes(self.page) / u64::from(if f.split && world > 1 { world } else { 1 });
        }
        b
    }
}

/// Pages `tokens` take.
///
/// Upstream: `pool.zig:46  pub fn pagesFor`.
#[must_use]
pub fn pages_for(tokens: u64, page: u32) -> u32 {
    ((tokens + u64::from(page) - 1) / u64::from(page)) as u32
}

/// Logical pages [k0, k1) counted by residue mod `w` (O(w)).
///
/// Upstream: `pool.zig:51  pub fn span`.
pub fn span(k0: u32, k1: u32, w: u32, out: &mut [u32]) {
    for (r, o) in out[..w as usize].iter_mut().enumerate() {
        let rr = r as u32;
        let first = k0 + (rr + w - k0 % w) % w;
        *o = if first >= k1 { 0 } else { (k1 - 1 - first) / w + 1 };
    }
}

/// The most ranks a pool splits over.
///
/// Upstream: `pool.zig:59  pub const max_world`.
pub const MAX_WORLD: usize = 8;

/// A file whose logical pages [0, pages) match a slot's or entry's rows: a
/// later park writes only past it.
///
/// Upstream: `pool.zig:62  pub const Origin`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Origin {
    pub key: [u8; 16],
    pub pages: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port adds this walk while the pool book is still unported: the
    /// residue counts and the layout arithmetic the disk modules read.
    #[test]
    fn residue_spans_and_layout_arithmetic() {
        // [1, 6) over 2 ranks: pages 1,3,5 on residue 1 (3), 2,4 on residue 0 (2)
        let mut by = [0u32; 2];
        span(1, 6, 2, &mut by);
        assert_eq!(by, [2, 3]);
        // a span starting on a residue
        let mut four = [0u32; 4];
        span(4, 8, 4, &mut four);
        assert_eq!(four, [1, 1, 1, 1]);
        // empty
        span(7, 7, 2, &mut by);
        assert_eq!(by, [0, 0]);
        // pages round up
        assert_eq!(pages_for(0, 256), 0);
        assert_eq!(pages_for(1, 256), 1);
        assert_eq!(pages_for(256, 256), 1);
        assert_eq!(pages_for(257, 256), 2);
        let fams = [
            Family { name: "comp", ratio: 2, row_bytes: 584, split: true },
            Family { name: "index_k", ratio: 2, row_bytes: 132, split: false },
        ];
        let l = Layout { families: &fams, page: 256 };
        // 128 rows a page of 256 tokens
        assert_eq!(fams[0].page_rows(256), 128);
        assert_eq!(fams[0].page_bytes(256), 128 * 584);
        assert_eq!(fams[1].page_bytes(256), 128 * 132);
        // split 1/2 plus whole
        assert!((l.bytes_per_token(2) - (584.0 / 2.0 / 2.0 + 132.0 / 2.0)).abs() < 1e-9);
        assert_eq!(l.page_bytes(2), 128 * 584 / 2 + 128 * 132);
        assert_eq!(l.page_bytes(1), 128 * 584 + 128 * 132);
    }
}

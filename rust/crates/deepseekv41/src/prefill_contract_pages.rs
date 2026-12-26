//! The compressed pool paged as `_fused`'s `prow` reads it: a scrambled page
//! table, decoy pages, planted faults.
//!
//! Port of `zig/src/families/deepseek_v41/prefill_contract_pages.zig` (166
//! lines). The random fixture is the port's deterministic SplitMix64; the
//! tests assert the page-table invariants and planted faults, never a stored
//! stream.

use crate::prefill_contract_ref as rf;

/// The most edge rows `pageEdges` writes (at the smallest page)
/// (`prefill_contract_pages.zig:11  pub const edge_max`).
pub const EDGE_MAX: usize = 2 * MAX_PAGES + 2;

/// The logical rows on either side of each page edge, then the pool's first
/// and last: 2 x (pages - 1) + 2 rows
/// (`prefill_contract_pages.zig:14  pub fn pageEdges`).
#[must_use]
pub fn page_edges(psh: u8) -> Vec<i32> {
    let per = 1usize << psh;
    let mut out = Vec::with_capacity(EDGE_MAX);
    for p in 1..rf::POOL_ROWS / per {
        out.push((p * per - 1) as i32);
        out.push((p * per) as i32);
    }
    out.push(0);
    out.push((rf::POOL_ROWS - 1) as i32);
    out
}

/// A list's first entries set to the page edges, as many as it holds
/// (`prefill_contract_pages.zig:26  pub fn openOnEdges`).
pub fn open_on_edges(list: &mut [i32], psh: u8) {
    let edges = page_edges(psh);
    let n = list.len().min(edges.len());
    list[..n].copy_from_slice(&edges[..n]);
}

/// The served pool records: 576 value bytes, then 8 scale bytes, one 584-byte
/// row (`prefill_contract_pages.zig:33  pub const record_bytes`).
pub const RECORD_BYTES: usize = 584;
/// Pages that hold no logical row
/// (`prefill_contract_pages.zig:35  pub const decoy_pages`).
pub const DECOY_PAGES: usize = 3;
/// The smallest page the suite uses leaves the pool this many logical pages
/// (`prefill_contract_pages.zig:37  pub const max_pages`).
pub const MAX_PAGES: usize = rf::POOL_ROWS >> 7;

/// A planted fault in the pool's layout or its page table
/// (`prefill_contract_pages.zig:40  pub const PageFault`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageFault {
    None,
    Late,
    Swap,
    Row,
    Shift,
}

/// The pool `_fused` reads paged: logical row t at
/// (PT[t >> PSH] << PSH) + (t & mask), pages scrambled among decoys
/// (`prefill_contract_pages.zig:55  pub const Pages`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pages {
    pub psh: u8,
    /// the table the core reads: one entry a logical page, then one more
    /// naming a page no logical page maps to
    pub table: Vec<i32>,
    /// [physical rows][584]: values, then scales
    pub rec: Vec<u8>,
}

impl Pages {
    #[must_use]
    pub fn logical(psh: u8) -> usize {
        rf::POOL_ROWS >> psh
    }

    #[must_use]
    pub fn physical(psh: u8) -> usize {
        Self::logical(psh) + DECOY_PAGES
    }

    #[must_use]
    pub fn rows(psh: u8) -> usize {
        Self::physical(psh) << psh
    }

    /// The physical row the core reads for logical row t: `prow`'s formula
    /// (`prefill_contract_pages.zig:74  pub fn at`).
    #[must_use]
    pub fn at(&self, t: usize) -> usize {
        let mask = (1usize << self.psh) - 1;
        ((self.table[t >> self.psh] as usize) << self.psh) + (t & mask)
    }

    /// Stores f's compressed rows (cv, cs) through a scrambled table; every
    /// other physical row is a random decoy
    /// (`prefill_contract_pages.zig:79  pub fn init`).
    ///
    /// # Panics
    /// When `psh < 1` or the pool would have fewer than four logical pages.
    #[must_use]
    pub fn init(f: &rf::Fix, psh: u8, fault: PageFault, seed: u64) -> Pages {
        assert!(psh >= 1 && rf::POOL_ROWS >> psh >= 4);
        let mut rng = rf::Rng64::new(seed ^ 0x9a6e5);
        let lp = Self::logical(psh);
        let pp = Self::physical(psh);
        let mut perm: Vec<i32> = (0..pp as i32).collect();
        for i in (1..unsigned(pp)).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        // the last logical page at the last physical page (the pool's end);
        // page 0 never at physical 0
        let last = perm
            .iter()
            .position(|&x| x == (pp - 1) as i32)
            .expect("permutation holds the last page");
        perm.swap(last, lp - 1);
        if perm[0] == 0 {
            perm.swap(0, 1);
        }
        // the rows are stored through perm[0 .. lp]; the core reads p.table,
        // the same entries unless a fault moves them
        let mut table = perm[..lp + 1].to_vec();
        let mut rec = vec![0u8; Self::rows(psh) * RECORD_BYTES];
        for i in 0..Self::rows(psh) {
            let at = i * RECORD_BYTES;
            let (values, scales) = rec[at..at + RECORD_BYTES].split_at_mut(rf::ROW_BYTES);
            rf::Fix::random_row(values, scales, &mut rng);
        }
        let mask = (1usize << psh) - 1;
        for t in 0..rf::POOL_ROWS {
            let page = perm[t >> psh] as usize;
            let row = match fault {
                PageFault::None | PageFault::Swap | PageFault::Late => (page << psh) + (t & mask),
                PageFault::Row => (page << psh) + ((t + 1) & mask),
                PageFault::Shift => (page << (psh - 1)) + (t & (mask >> 1)),
            };
            let dst = row * RECORD_BYTES;
            let src = t * rf::ROW_BYTES;
            rec[dst..dst + rf::ROW_BYTES].copy_from_slice(&f.cv[src..src + rf::ROW_BYTES]);
            let ssrc = t * rf::SCALE_BYTES;
            rec[dst + rf::ROW_BYTES..dst + RECORD_BYTES]
                .copy_from_slice(&f.cs[ssrc..ssrc + rf::SCALE_BYTES]);
        }
        if fault == PageFault::Swap {
            table.swap(1, 2);
        }
        if fault == PageFault::Late {
            table = perm[1..lp + 2].to_vec();
        }
        Pages { psh, table, rec }
    }
}

fn unsigned(n: usize) -> usize {
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefill_contract_ref::{Fix, Opts};
    use tensorfold_core::contract::rows::Fill;
    use tensorfold_core::contract::Shape;

    const D: usize = rf::D;

    fn fix(rows: usize, heads: usize, psh: u8) -> Fix {
        let mut f = Fix::init(
            Shape {
                rows,
                n: heads * D,
                k: 37,
            },
            Opts {
                heads,
                comp: true,
                ring: 256,
                psh,
            },
        )
        .unwrap();
        f.fill(Fill::Random, 11).unwrap();
        f
    }

    /// Mirrors `prefill_contract_pages.zig:115  test "paged: each logical row's
    /// record sits where prow reads it, pages scrambled among decoys"`.
    #[test]
    fn paged_each_logical_rows_record_sits_where_prow_reads_it_pages_scrambled_among_decoys() {
        for psh in [7u8, 8] {
            let mut f = Fix::init(
                Shape {
                    rows: 3,
                    n: 24 * D,
                    k: 37,
                },
                Opts {
                    heads: 24,
                    comp: true,
                    ring: 256,
                    psh,
                },
            )
            .unwrap();
            f.fill(Fill::Random, 11).unwrap();
            let p = Pages::init(&f, psh, PageFault::None, 11);
            let lp = Pages::logical(psh);
            assert_eq!(lp + 1, p.table.len());
            assert_eq!(Pages::rows(psh) * RECORD_BYTES, p.rec.len());
            assert_ne!(p.table[0], 0);
            assert_eq!((Pages::physical(psh) - 1) as i32, p.table[lp - 1]);
            assert!(!p.table[..lp].contains(&p.table[lp]));
            let mask = (1usize << psh) - 1;
            for t in 0..rf::POOL_ROWS {
                let row = ((p.table[t >> psh] as usize) << psh) + (t & mask);
                assert_eq!(row, p.at(t));
                let r = &p.rec[row * RECORD_BYTES..][..RECORD_BYTES];
                assert_eq!(&f.cv[t * rf::ROW_BYTES..][..rf::ROW_BYTES], &r[..rf::ROW_BYTES]);
                assert_eq!(&f.cs[t * rf::SCALE_BYTES..][..rf::SCALE_BYTES], &r[rf::ROW_BYTES..]);
            }
        }
    }

    /// Mirrors `prefill_contract_pages.zig:141  test "paged: each planted
    /// layout fault leaves logical rows off where prow reads them"`.
    #[test]
    fn paged_each_planted_layout_fault_leaves_logical_rows_off_where_prow_reads_them() {
        let mut f = fix(3, 24, 7);
        f.fill(Fill::Random, 12).unwrap();
        for fault in [PageFault::Late, PageFault::Swap, PageFault::Row, PageFault::Shift] {
            let p = Pages::init(&f, 7, fault, 12);
            let mut off = 0usize;
            for t in 0..rf::POOL_ROWS {
                let row = p.at(t) * RECORD_BYTES;
                if f.cv[t * rf::ROW_BYTES..][..rf::ROW_BYTES] != p.rec[row..row + rf::ROW_BYTES] {
                    off += 1;
                }
            }
            assert!(off >= rf::POOL_ROWS / 4);
        }
    }

    /// Mirrors `prefill_contract_pages.zig:155  test "paged: every third row's
    /// list opens on the page edges, the others stay random"`.
    #[test]
    fn paged_every_third_rows_list_opens_on_the_page_edges_the_others_stay_random() {
        let mut f = fix(4, 16, 7);
        f.fill(Fill::Random, 13).unwrap();
        let edges = page_edges(7);
        assert_eq!(16, edges.len());
        assert_eq!(&[127, 128, 255, 256], &edges[..4]);
        assert_eq!(&edges[..], &f.tok[3 * rf::MAX_SELECTED..][..edges.len()]);
        assert_ne!(&edges[..], &f.tok[rf::MAX_SELECTED..][..edges.len()]);
    }
}

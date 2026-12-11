//! The core KV pool on Metal: every page in one arena buffer, each stream's
//! page table in one shared buffer.
//!
//! Port of `zig/src/core/metal_kv_pages.zig` (346 lines): the arena and page
//! tables, over a device buffer on macOS and host memory elsewhere, and the
//! `Pages` over the pool.

use crate::kv_pool::{self, CoverError, LaneMemory, Lease, Pool, Table};

#[cfg(target_os = "macos")]
use tensorfold_metal::{Buffer, Device, MTLResourceOptions};

/// Positions a page holds: a multiple of every Metal attention key tile, so
/// no tile spans two pages (metal_kv_pages.zig:8).
pub const PAGE_TOKENS: usize = 256;

/// A position's byte offset in the arena through its stream's table
/// (metal_kv_pages.zig:11 address_msl).
pub const ADDRESS_MSL: &str = include_str!("../../../kernels/metal/core/kv_pages.h");

/// The device buffer behind the arena and tables: Metal's on macOS, absent
/// on a host-only build.
#[cfg(target_os = "macos")]
pub type DeviceBuffer = Buffer;
#[cfg(not(target_os = "macos"))]
pub type DeviceBuffer = std::convert::Infallible;

/// The pages' refusals.
#[derive(Debug)]
pub enum Error {
    PageTokens,
    PastTable,
    LaneMemory,
    PastReservation,
    ArenaTooLarge,
    ArenaTooSmall,
    TablesTooSmall,
    Table(Box<dyn std::error::Error>),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::PageTokens => f.write_str("PageTokens"),
            Error::PastTable => f.write_str("PastTable"),
            Error::LaneMemory => f.write_str("LaneMemory"),
            Error::PastReservation => f.write_str("PastReservation"),
            Error::ArenaTooLarge => f.write_str("ArenaTooLarge"),
            Error::ArenaTooSmall => f.write_str("ArenaTooSmall"),
            Error::TablesTooSmall => f.write_str("TablesTooSmall"),
            Error::Table(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<LaneMemory> for Error {
    fn from(_: LaneMemory) -> Self {
        Error::LaneMemory
    }
}

impl From<kv_pool::PastReservation> for Error {
    fn from(_: kv_pool::PastReservation) -> Self {
        Error::PastReservation
    }
}

impl From<CoverError> for Error {
    fn from(e: CoverError) -> Self {
        match e {
            CoverError::PastReservation => Error::PastReservation,
            CoverError::Table(e) => Error::Table(e),
        }
    }
}

/// Every page in one arena, page `id` at `id x page_bytes`
/// (metal_kv_pages.zig:19 Arena).
#[derive(Clone, Default)]
pub struct Arena {
    /// The device buffer; absent on a host-only build or with no pages.
    pub buf: Option<DeviceBuffer>,
    pub pages: usize,
    pub page_bytes: u64,
}

impl Arena {
    /// A host-memory arena.
    pub fn init(pages: usize, page_bytes: u64) -> Arena {
        Arena {
            buf: None,
            pages,
            page_bytes,
        }
    }

    /// `pages` pages of `page_bytes` in one device buffer
    /// (metal_kv_pages.zig:26 init, the device path).
    ///
    /// # Errors
    /// [`Error::ArenaTooLarge`] past the device's longest buffer.
    #[cfg(target_os = "macos")]
    pub fn init_device(
        device: Option<&Device>,
        pages: usize,
        page_bytes: u64,
        options: MTLResourceOptions,
    ) -> Result<Arena, Error> {
        let Some(d) = device else {
            return Ok(Arena::init(pages, page_bytes));
        };
        if pages == 0 {
            return Ok(Arena {
                buf: None,
                pages: 0,
                page_bytes,
            });
        }
        let bytes = (pages as u64)
            .checked_mul(page_bytes)
            .ok_or(Error::ArenaTooLarge)?;
        if bytes > d.max_buffer_length() {
            return Err(Error::ArenaTooLarge);
        }
        Ok(Arena {
            buf: Some(d.buffer_with_options(bytes as usize, options)),
            pages,
            page_bytes,
        })
    }

    /// Page `id`'s first byte in the arena.
    pub fn offset(&self, id: u32) -> u64 {
        u64::from(id) * self.page_bytes
    }
}

/// Every stream's page table, `most` entries a stream, in one buffer the host
/// writes and the kernels read (metal_kv_pages.zig:46 Tables).
#[derive(Clone)]
pub struct Tables {
    /// The shared device buffer; absent on a host-only build.
    pub buf: Option<DeviceBuffer>,
    pub host: Vec<u32>,
    pub most: usize,
}

/// A stream's table, the context the pool writes through
/// (metal_kv_pages.zig:54 At).
pub struct LaneTable<'a> {
    entries: &'a mut [u32],
    buf: Option<&'a mut DeviceBuffer>,
    #[cfg_attr(
        not(target_os = "macos"),
        expect(dead_code, reason = "the device flush is macOS-only")
    )]
    base: usize,
}

impl Table for LaneTable<'_> {
    fn write(&mut self, ids: &[u32], from: usize) -> Result<(), Box<dyn std::error::Error>> {
        if ids.len() > self.entries.len() {
            return Err("PastTable".into());
        }
        self.entries[from..ids.len()].copy_from_slice(&ids[from..]);
        #[cfg(target_os = "macos")]
        if let Some(buf) = self.buf.as_deref_mut() {
            for (i, id) in ids[from..].iter().enumerate() {
                let at = self.base + (from + i) * 4;
                buf.bytes_mut()[at..at + 4].copy_from_slice(&id.to_le_bytes());
            }
        }
        Ok(())
    }
}

impl Tables {
    /// `lanes` tables of `most` entries, zeroed in host memory
    /// (metal_kv_pages.zig:56 init).
    pub fn init(lanes: usize, most: usize) -> Tables {
        Tables {
            buf: None,
            host: vec![0; lanes * most],
            most,
        }
    }

    /// The tables over a fresh shared device buffer, zeroed
    /// (metal_kv_pages.zig:56 init, the device path).
    #[cfg(target_os = "macos")]
    pub fn init_device(device: &Device, lanes: usize, most: usize) -> Tables {
        let n = lanes * most;
        Tables {
            buf: Some(device.buffer_with_len(n.max(1) * 4)),
            host: vec![0; n],
            most,
        }
    }

    /// The tables over a family's buffer, zeroed
    /// (metal_kv_pages.zig:66 on).
    #[cfg(target_os = "macos")]
    fn on(buf: Buffer, lanes: usize, most: usize) -> Tables {
        let mut t = Tables {
            buf: Some(buf),
            host: vec![0; lanes * most],
            most,
        };
        if let Some(b) = t.buf.as_mut() {
            b.bytes_mut().fill(0);
        }
        t
    }

    /// Lane `lane`'s table as the pool writes it
    /// (metal_kv_pages.zig:80 table).
    pub fn table(&mut self, lane: usize) -> LaneTable<'_> {
        let most = self.most;
        LaneTable {
            entries: &mut self.host[lane * most..][..most],
            buf: self.buf.as_mut(),
            base: lane * most * 4,
        }
    }

    /// Entry `i` of lane `lane` again, after a share swapped its page
    /// (metal_kv_pages.zig:91 set).
    pub fn set(&mut self, lane: usize, i: usize, id: u32) {
        self.host[lane * self.most + i] = id;
        #[cfg(target_os = "macos")]
        if let Some(buf) = self.buf.as_mut() {
            let at = (lane * self.most + i) * 4;
            buf.bytes_mut()[at..at + 4].copy_from_slice(&id.to_le_bytes());
        }
    }

    /// Lane `lane`'s table, `n` entries (metal_kv_pages.zig:96 entries).
    pub fn entries(&self, lane: usize, n: usize) -> &[u32] {
        &self.host[lane * self.most..][..n]
    }

    /// Where lane `lane`'s table starts, for a kernel's binding
    /// (metal_kv_pages.zig:101 offset).
    pub fn offset(&self, lane: usize) -> usize {
        lane * self.most * 4
    }
}

/// The pool, its arena and tables, and a lease a lane
/// (metal_kv_pages.zig:107 Pages).
pub struct Pages {
    pub layout: kv_pool::Layout,
    pub pool: Pool,
    pub arena: Arena,
    pub tables: Tables,
    pub leases: Vec<Lease>,
}

impl Pages {
    /// `lanes` streams over `pages` pages, each at most `most_tokens` rows
    /// (metal_kv_pages.zig:116 init, on host memory).
    ///
    /// # Errors
    /// [`Error::PageTokens`] when the layout's page tokens are not the
    /// kernels'.
    pub fn init(
        l: kv_pool::Layout,
        lanes: usize,
        pages: usize,
        most_tokens: u64,
    ) -> Result<Pages, Error> {
        if l.page_tokens as usize != PAGE_TOKENS {
            // the kernels' tables index 256 rows a page
            return Err(Error::PageTokens);
        }
        let pool = Pool::init(pages, l.page_bytes());
        let arena = Arena::init(pages, l.page_bytes());
        let tables = Tables::init(lanes, l.pages(most_tokens));
        Ok(Pages {
            layout: l,
            pool,
            arena,
            tables,
            leases: vec![Lease::default(); lanes],
        })
    }

    /// As [`Pages::init`] over device buffers (metal_kv_pages.zig:116 init
    /// with a device).
    ///
    /// # Errors
    /// [`Error::PageTokens`] or the arena's size refusal.
    #[cfg(target_os = "macos")]
    pub fn init_device(
        device: &Device,
        l: kv_pool::Layout,
        lanes: usize,
        pages: usize,
        most_tokens: u64,
        options: MTLResourceOptions,
    ) -> Result<Pages, Error> {
        if l.page_tokens as usize != PAGE_TOKENS {
            return Err(Error::PageTokens);
        }
        Ok(Pages {
            layout: l,
            pool: Pool::init(pages, l.page_bytes()),
            arena: Arena::init_device(Some(device), pages, l.page_bytes(), options)?,
            tables: Tables::init_device(device, lanes, l.pages(most_tokens)),
            leases: vec![Lease::default(); lanes],
        })
    }

    /// As [`Pages::init`] over a family's own buffers
    /// (metal_kv_pages.zig:138 initIn): it keeps and releases them.
    ///
    /// # Errors
    /// [`Error::PageTokens`], [`Error::ArenaTooSmall`] or
    /// [`Error::TablesTooSmall`].
    #[cfg(target_os = "macos")]
    pub fn init_in(
        l: kv_pool::Layout,
        lanes: usize,
        pages: usize,
        most_tokens: u64,
        arena: Option<Buffer>,
        tables: Buffer,
    ) -> Result<Pages, Error> {
        if l.page_tokens as usize != PAGE_TOKENS {
            return Err(Error::PageTokens);
        }
        let (arena_bytes, table_bytes) = Pages::bytes(l, lanes, pages, most_tokens);
        if pages > 0 && arena.as_ref().is_none_or(|a| (a.len as u64) < arena_bytes) {
            return Err(Error::ArenaTooSmall);
        }
        if (tables.len as u64) < table_bytes {
            return Err(Error::TablesTooSmall);
        }
        let most = l.pages(most_tokens);
        Ok(Pages {
            layout: l,
            pool: Pool::init(pages, l.page_bytes()),
            arena: Arena {
                buf: arena,
                pages,
                page_bytes: l.page_bytes(),
            },
            tables: Tables::on(tables, lanes, most),
            leases: vec![Lease::default(); lanes],
        })
    }

    /// The bytes the two buffers take (metal_kv_pages.zig:133 bytes).
    pub fn bytes(l: kv_pool::Layout, lanes: usize, pages: usize, most_tokens: u64) -> (u64, u64) {
        (
            pages as u64 * l.page_bytes(),
            (lanes * l.pages(most_tokens)).max(1) as u64 * 4,
        )
    }

    /// Lane `lane` reserves `need` pages
    /// (metal_kv_pages.zig:166 admit).
    ///
    /// # Errors
    /// [`Error::PastTable`] past a lane's table, or [`Error::LaneMemory`]
    /// when the pages do not fit now.
    pub fn admit(&mut self, lane: usize, need: usize) -> Result<(), Error> {
        if need > self.tables.most {
            return Err(Error::PastTable);
        }
        Ok(self.pool.promise(&mut self.leases[lane], need)?)
    }

    /// Lane `lane` holds the pages of `tokens` rows, the new ones written to
    /// its table; a failure takes them back (metal_kv_pages.zig:172 cover).
    ///
    /// # Errors
    /// The take's or the table's refusal.
    pub fn cover(&mut self, lane: usize, tokens: u64) -> Result<(), Error> {
        let n = self.layout.pages(tokens);
        let mut table = self.tables.table(lane);
        Ok(self
            .pool
            .cover(&mut self.leases[lane], n, Some(&mut table))?)
    }

    /// Lane `lane`'s page `i` becomes the store's page `id`, in its table too
    /// (metal_kv_pages.zig:177 share).
    pub fn share(&mut self, lane: usize, i: usize, id: u32) {
        self.pool.share(&mut self.leases[lane], i, id);
        self.tables.set(lane, i, id);
    }

    /// Lane `lane`'s table starts with a kept prompt's pages, held once more
    /// (metal_kv_pages.zig:183 adopt).
    ///
    /// # Errors
    /// [`Error::PastTable`] when they do not fit the table.
    pub fn adopt(&mut self, lane: usize, held: &[u32]) -> Result<(), Error> {
        let old = self.leases[lane].ids.len();
        if old + held.len() > self.tables.most {
            for id in held {
                self.pool.release(*id);
            }
            return Err(Error::PastTable);
        }
        self.pool.adopt(&mut self.leases[lane], held);
        for (i, id) in held.iter().enumerate() {
            self.tables.set(lane, old + i, *id);
        }
        Ok(())
    }

    /// Lane `lane` keeps the pages of its first `tokens` rows
    /// (metal_kv_pages.zig:194 trim).
    pub fn trim(&mut self, lane: usize, tokens: u64) {
        let n = self.layout.pages(tokens);
        self.pool.trim(&mut self.leases[lane], n);
    }

    /// Lane `lane`'s stream ended: its promise and pages go back
    /// (metal_kv_pages.zig:199 finish).
    pub fn finish(&mut self, lane: usize) {
        self.pool.finish(&mut self.leases[lane]);
    }

    /// Lane `lane`'s page ids in token order (metal_kv_pages.zig:204 ids).
    pub fn ids(&self, lane: usize) -> &[u32] {
        &self.leases[lane].ids
    }

    /// No lane holds or is promised a page (metal_kv_pages.zig:209 idle).
    pub fn idle(&self) -> bool {
        for l in &self.leases {
            if l.promised > 0 || !l.ids.is_empty() {
                return false;
            }
        }
        self.pool.idle()
    }
}

// The address helper's page arithmetic is the kernel text's (`kv_pages.h`),
// which the Metal source half embeds; its check is recorded there.
const _: () = ();

#[cfg(test)]
mod tests {
    use super::*;

    fn test_layout() -> kv_pool::Layout {
        kv_pool::Layout {
            fixed_bytes: 0,
            token_bytes: 64,
            page_tokens: PAGE_TOKENS as u32,
            snap_bytes: 0,
            run_bytes: 0,
            full_layers: 0,
            window: None,
        }
    }

    /// A lease's pages reach its table and go back when the stream ends
    /// (metal_kv_pages.zig:219).
    #[test]
    fn a_leases_pages_reach_its_table_and_go_back() {
        let mut p = Pages::init(test_layout(), 2, 8, 4 * PAGE_TOKENS as u64).unwrap();
        p.admit(0, 3).unwrap();
        p.cover(0, 3 * PAGE_TOKENS as u64).unwrap();
        assert_eq!(p.ids(0), p.tables.entries(0, 3));
        assert_eq!(p.pool.available(), 5);
        p.finish(0);
        assert!(p.idle());
        assert_eq!(p.pool.available(), 8);
    }

    /// A full pool refuses a lane until another lane's pages go back
    /// (metal_kv_pages.zig:231).
    #[test]
    fn a_full_pool_refuses_a_lane_until_pages_go_back() {
        let mut p = Pages::init(test_layout(), 2, 4, 4 * PAGE_TOKENS as u64).unwrap();
        p.admit(0, 3).unwrap();
        // a promise counts before its pages are taken
        assert!(matches!(p.admit(1, 2), Err(Error::LaneMemory)));
        p.cover(0, 2 * PAGE_TOKENS as u64).unwrap();
        assert!(matches!(p.admit(1, 2), Err(Error::LaneMemory)));
        p.finish(0);
        p.admit(1, 2).unwrap();
        p.cover(1, 2 * PAGE_TOKENS as u64).unwrap();
        p.finish(1);
        assert!(p.idle());
    }

    /// A partial page is a whole one, growth writes only the new entries, a
    /// table's end refuses (metal_kv_pages.zig:245).
    #[test]
    fn growth_writes_only_new_entries_and_a_table_end_refuses() {
        let mut p = Pages::init(test_layout(), 2, 8, 3 * PAGE_TOKENS as u64).unwrap();
        assert!(matches!(p.admit(0, 4), Err(Error::PastTable)));
        p.admit(0, 3).unwrap();
        p.cover(0, 1).unwrap();
        assert_eq!(p.ids(0).len(), 1);
        // a sentinel: growth leaves entries already written alone
        p.tables.set(0, 0, 77);
        p.cover(0, PAGE_TOKENS as u64 + 1).unwrap();
        assert_eq!(p.tables.entries(0, 2)[0], 77);
        assert_eq!(p.ids(0)[1], p.tables.entries(0, 2)[1]);
        // past its promise: none kept
        assert!(matches!(
            p.cover(0, 4 * PAGE_TOKENS as u64),
            Err(Error::PastReservation)
        ));
        assert_eq!(p.ids(0).len(), 2);
        p.finish(0);
        assert!(p.idle());
    }

    /// Interleaved lanes and a run between them: an idle pool holds no page
    /// (metal_kv_pages.zig:262).
    #[test]
    fn interleaved_lanes_and_a_run_come_back() {
        let mut p = Pages::init(test_layout(), 3, 6, 6 * PAGE_TOKENS as u64).unwrap();
        p.admit(0, 3).unwrap();
        p.admit(1, 3).unwrap();
        for n in 1..4 {
            p.cover(0, n * PAGE_TOKENS as u64).unwrap();
            p.cover(1, n * PAGE_TOKENS as u64).unwrap();
        }
        // every page held
        assert_eq!(p.pool.find_run(1), None);
        p.finish(0);
        // its pages are every other id: no run of two is free
        assert_eq!(p.pool.find_run(2), None);
        p.admit(2, 2).unwrap();
        p.cover(2, 2 * PAGE_TOKENS as u64).unwrap();
        assert!(!p.idle());
        p.finish(1);
        p.finish(2);
        assert!(p.idle());
        let c = p.pool.census();
        assert_eq!(c.total, c.free);
        assert_eq!(c.leased, 0);
    }

    /// A rolled-back window's pages go back to the promise and are taken
    /// again as the rows grow (metal_kv_pages.zig:285).
    #[test]
    fn a_rolled_back_window_goes_back_to_the_promise() {
        let mut p = Pages::init(test_layout(), 2, 6, 4 * PAGE_TOKENS as u64).unwrap();
        p.admit(0, 4).unwrap();
        p.cover(0, PAGE_TOKENS as u64 + 9).unwrap();
        assert_eq!(p.ids(0).len(), 2);
        p.trim(0, PAGE_TOKENS as u64 - 3);
        assert_eq!(p.ids(0).len(), 1);
        assert_eq!(p.leases[0].promised, 3);
        assert_eq!(p.pool.available(), 2);
        // a trim past the table keeps it
        p.trim(0, 2 * PAGE_TOKENS as u64);
        assert_eq!(p.ids(0).len(), 1);
        p.cover(0, 3 * PAGE_TOKENS as u64).unwrap();
        assert_eq!(p.ids(0), p.tables.entries(0, 3));
        p.finish(0);
        assert!(p.idle());
    }

    /// A page shared with the store's copy is written to the table
    /// (metal_kv_pages.zig:303).
    #[test]
    fn a_shared_page_is_written_to_the_table() {
        let mut p = Pages::init(test_layout(), 2, 4, 2 * PAGE_TOKENS as u64).unwrap();
        p.admit(0, 2).unwrap();
        p.cover(0, 2 * PAGE_TOKENS as u64).unwrap();
        p.admit(1, 1).unwrap();
        p.cover(1, PAGE_TOKENS as u64).unwrap();
        let kept = p.ids(1)[0];
        p.pool.retain(kept);
        p.share(0, 1, kept);
        assert_eq!(p.tables.entries(0, 2)[1], kept);
        p.finish(0);
        p.finish(1);
        p.pool.release(kept);
        assert!(p.idle());
    }

    /// A kept prompt's pages head a new lane's table, held by both, and stay
    /// the store's when the stream ends (metal_kv_pages.zig:329).
    #[test]
    fn a_kept_prompts_pages_head_a_new_lanes_table() {
        let mut p = Pages::init(test_layout(), 2, 6, 4 * PAGE_TOKENS as u64).unwrap();
        let mut kept = [0u32; 2];
        assert!(p.pool.hold(&mut kept));
        for id in kept {
            p.pool.retain(id);
        }
        p.admit(1, 4 - kept.len()).unwrap();
        p.adopt(1, &kept).unwrap();
        p.cover(1, 3 * PAGE_TOKENS as u64).unwrap();
        assert_eq!(&kept, p.tables.entries(1, 2));
        assert_eq!(p.ids(1), p.tables.entries(1, 3));
        assert_eq!(p.pool.holders(kept[0]), 2);
        p.finish(1);
        // kept pages are the store's, not a lane's
        assert!(p.idle());
        assert_eq!(p.pool.census().kept, 2);
        for id in kept {
            let _ = p.pool.drop(id);
        }
        assert_eq!(p.pool.census().free, 6);
    }

    /// The arena's page arithmetic is the page bytes a page
    /// (metal_kv_pages.zig:40).
    #[test]
    fn the_arena_offsets_by_page() {
        let a = Arena::init(4, 1024);
        assert_eq!(a.offset(0), 0);
        assert_eq!(a.offset(3), 3072);
        assert_eq!(format!("{}", Error::PastTable), "PastTable");
    }

    /// The kernels' address helper pages by the pool's page tokens
    /// (metal_kv_pages.zig:320).
    #[test]
    fn the_kernels_address_helper_pages_by_page_tokens() {
        assert!(ADDRESS_MSL.contains(&format!("#define TF_PAGE_TOKENS {PAGE_TOKENS}")));
        assert!(ADDRESS_MSL.contains("pos / TF_PAGE_TOKENS"));
        assert!(ADDRESS_MSL.contains("pos % TF_PAGE_TOKENS"));
    }

    /// A device-backed pool writes its tables into the shared buffer, and a
    /// pool over family buffers bounds-checks them first
    /// (metal_kv_pages.zig:116,138; upstream walks them with a null device).
    #[cfg(target_os = "macos")]
    #[test]
    fn the_device_arena_and_tables_carry_the_pages() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let l = test_layout();
        let mut p = Pages::init_device(
            gpu.device(),
            l,
            2,
            8,
            4 * PAGE_TOKENS as u64,
            tensorfold_metal::MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
        p.admit(0, 3).unwrap();
        p.cover(0, 3 * PAGE_TOKENS as u64).unwrap();
        let want = p.tables.entries(0, 3).to_vec();
        let buf = p.tables.buf.as_ref().unwrap();
        let got: Vec<u32> = buf.bytes()[..want.len() * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, want);
        p.finish(0);
        assert!(p.idle());

        // the family's buffers, sized by `bytes`
        let (arena_bytes, table_bytes) = Pages::bytes(l, 2, 8, 4 * PAGE_TOKENS as u64);
        let arena = gpu
            .device()
            .buffer_with_len(usize::try_from(arena_bytes).unwrap());
        let tables = gpu
            .device()
            .buffer_with_len(usize::try_from(table_bytes).unwrap());
        let mut q = Pages::init_in(l, 2, 8, 4 * PAGE_TOKENS as u64, Some(arena), tables).unwrap();
        q.admit(0, 1).unwrap();
        q.cover(0, PAGE_TOKENS as u64).unwrap();
        assert_eq!(q.ids(0), q.tables.entries(0, 1));
        q.finish(0);
        assert!(q.idle());

        // a short family buffer refuses
        let short = gpu.device().buffer_with_len(4);
        assert!(matches!(
            Pages::init_in(l, 2, 8, 4 * PAGE_TOKENS as u64, None, short),
            Err(Error::ArenaTooSmall)
        ));
    }
}

//! The paged KV pool's host book: lowest-free pages per residue mod W, holder
//! counts, slot page tables, quotas.
//!
//! Port of `zig/src/sessions/pool.zig` (484 lines).

use crate::freeset::FreeSet;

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

/// A pool refusal.
///
/// Upstream: `pool.zig:6  pub const Error` (the allocator's failure has no Rust
/// counterpart).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    PoolExhausted,
    PastCapacity,
    SlotNotEmpty,
    DoubleFree,
    BadPool,
    ResidueMismatch,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::PoolExhausted => "PoolExhausted",
            Error::PastCapacity => "PastCapacity",
            Error::SlotNotEmpty => "SlotNotEmpty",
            Error::DoubleFree => "DoubleFree",
            Error::BadPool => "BadPool",
            Error::ResidueMismatch => "ResidueMismatch",
        })
    }
}

impl std::error::Error for Error {}

/// One slot's page table: logical page i -> physical page; the device tables
/// follow through the dirty range.
///
/// Upstream: `pool.zig:68  pub const Slot` (its `pool` pointer is the `Book`
/// argument the port passes instead).
#[derive(Clone, Debug, Default)]
pub struct Slot {
    pub id: u32,
    pub capacity: u64,
    pub max_pages: u32,
    /// The physical page of each mapped logical page; len is the mapped count.
    pub pages: Vec<u32>,
    pub len: u32,
    /// Pages the admission reserved for this slot's request (None: no admission
    /// control).
    pub quota: Option<u32>,
    /// Pages taken past the quota, from pages nobody had reserved.
    pub over: u32,
    /// Table entries changed since the device side last synced them: [lo, hi).
    pub dirty_lo: u32,
    pub dirty_hi: u32,
    /// The file the leading pages came from (truncation shortens it, release
    /// clears it).
    pub origin: Option<Origin>,
}

impl Slot {
    /// The mapped pages.
    ///
    /// Upstream: `pool.zig:86  pub fn mapped`.
    pub fn mapped(&self) -> &[u32] {
        &self.pages[..self.len as usize]
    }

    /// The tokens the mapped pages hold.
    ///
    /// Upstream: `pool.zig:90  pub fn tokens`.
    pub fn tokens(&self, page: u32) -> u64 {
        u64::from(self.len) * u64::from(page)
    }

    fn mark(&mut self, lo: u32, hi: u32) {
        self.dirty_lo = self.dirty_lo.min(lo);
        self.dirty_hi = self.dirty_hi.max(hi);
    }

    /// The table range to upload since the last call (None when nothing
    /// changed): entries past len are the null page.
    ///
    /// Upstream: `pool.zig:100  pub fn takeDirty`.
    pub fn take_dirty(&mut self) -> Option<(u32, u32)> {
        if self.dirty_lo >= self.dirty_hi {
            return None;
        }
        let out = (self.dirty_lo, self.dirty_hi);
        self.dirty_lo = u32::MAX;
        self.dirty_hi = 0;
        Some(out)
    }

    /// The device table's value at logical page i (the page, or the null page
    /// past len).
    ///
    /// Upstream: `pool.zig:110  pub fn tableAt`.
    pub fn table_at(&self, book: &Book, i: u32) -> u32 {
        if i < self.len {
            self.pages[i as usize]
        } else {
            book.null_page
        }
    }

    /// The split families' device table at logical page i: the local page this
    /// rank stores, else the discard page.
    ///
    /// Upstream: `pool.zig:115  pub fn localTableAt`.
    pub fn local_table_at(&self, book: &Book, i: u32) -> u32 {
        book.local_page(self.table_at(book, i))
    }

    fn reserved_span(&self, book: &Book, out: &mut [u32]) {
        let q = self.quota.unwrap_or(0);
        span(self.len, self.len.max(q), book.world, out);
    }

    /// Maps every page holding positions < end (a no-op when they are: the
    /// common case).
    ///
    /// Upstream: `pool.zig:125  pub fn ensure`.
    pub fn ensure(&mut self, book: &mut Book, end: u64) -> Result<(), Error> {
        let need = pages_for(end, book.page);
        if need <= self.len {
            return Ok(());
        }
        if need > self.max_pages {
            return Err(Error::PastCapacity);
        }
        let w = book.world;
        let mut before = [0u32; MAX_WORLD];
        self.reserved_span(book, &mut before);
        if let Some(q) = self.quota
            && need > q
        {
            // past the reservation: only pages nobody else reserved, residue
            // by residue
            let mut extra = [0u32; MAX_WORLD];
            span(q.max(self.len), need, w, &mut extra);
            for r in 0..w as usize {
                if extra[r] > book.free[r].count().saturating_sub(book.reserved[r] - before[r]) {
                    return Err(Error::PoolExhausted);
                }
            }
            self.over += need - q.max(self.len);
        }
        let mut want = [0u32; MAX_WORLD];
        span(self.len, need, w, &mut want);
        for r in 0..w as usize {
            if want[r] > book.free[r].count() {
                return Err(Error::PoolExhausted);
            }
        }
        let lo = self.len;
        for k in lo..need {
            let pg = book.take_at(k).expect("counted above");
            book.hold(pg, 0, 1); // the taker's hold becomes the slot's
            self.pages[k as usize] = pg;
        }
        self.len = need;
        book.unreserve(&before);
        let mut after = [0u32; MAX_WORLD];
        self.reserved_span(book, &mut after);
        book.add_reserved(&after);
        self.mark(lo, need);
        Ok(())
    }

    /// Maps shared pages as the first pages of an empty slot (a RAM resume:
    /// read only, the slot writes past them).
    ///
    /// Upstream: `pool.zig:158  pub fn adopt`.
    pub fn adopt(&mut self, book: &mut Book, shared: &[u32]) -> Result<(), Error> {
        if self.len != 0 {
            return Err(Error::SlotNotEmpty);
        }
        if shared.len() > self.max_pages as usize {
            return Err(Error::PastCapacity);
        }
        let mut before = [0u32; MAX_WORLD];
        self.reserved_span(book, &mut before);
        for (k, pg) in shared.iter().enumerate() {
            if *pg >= book.npages || *pg % book.world != k as u32 % book.world {
                return Err(Error::ResidueMismatch);
            }
        }
        for (k, pg) in shared.iter().enumerate() {
            book.hold(*pg, 1, 1);
            self.pages[k] = *pg;
        }
        self.len = shared.len() as u32;
        book.unreserve(&before);
        let mut after = [0u32; MAX_WORLD];
        self.reserved_span(book, &mut after);
        book.add_reserved(&after);
        self.mark(0, self.len);
        Ok(())
    }

    /// Appends one page taken for logical page len (the copy-on-write page of a
    /// RAM resume).
    ///
    /// Upstream: `pool.zig:178  pub fn push`.
    pub fn push(&mut self, book: &mut Book, pg: u32) -> Result<(), Error> {
        if self.len >= self.max_pages {
            return Err(Error::PastCapacity);
        }
        if book.world > 1 && pg % book.world != self.len % book.world {
            return Err(Error::ResidueMismatch);
        }
        let mut before = [0u32; MAX_WORLD];
        self.reserved_span(book, &mut before);
        book.hold(pg, 0, 1); // the taker's hold becomes the slot's
        self.pages[self.len as usize] = pg;
        self.len += 1;
        book.unreserve(&before);
        let mut after = [0u32; MAX_WORLD];
        self.reserved_span(book, &mut after);
        book.add_reserved(&after);
        self.mark(self.len - 1, self.len);
        Ok(())
    }

    /// Lets go of the pages past position keep (rows nothing reads again);
    /// returns how many.
    ///
    /// Upstream: `pool.zig:195  pub fn truncate`.
    pub fn truncate(&mut self, book: &mut Book, keep: u64) -> Result<u32, Error> {
        // positions >= keep get written again: a page holding one no longer
        // equals the origin file's
        if let Some(o) = &mut self.origin {
            o.pages = o.pages.min((keep / u64::from(book.page)) as u32);
        }
        let k = pages_for(keep, book.page);
        if k >= self.len {
            return Ok(0);
        }
        let mut before = [0u32; MAX_WORLD];
        self.reserved_span(book, &mut before);
        let n = self.len - k;
        for i in k..self.len {
            book.release(self.pages[i as usize], true)?;
        }
        let old = self.len;
        self.len = k;
        book.unreserve(&before);
        let mut after = [0u32; MAX_WORLD];
        self.reserved_span(book, &mut after);
        book.add_reserved(&after);
        self.mark(k, old);
        Ok(n)
    }

    /// Sets the admission's reservation (None: none).
    ///
    /// Upstream: `pool.zig:216  pub fn reserve`.
    pub fn reserve(&mut self, book: &mut Book, quota: Option<u32>) {
        let mut before = [0u32; MAX_WORLD];
        self.reserved_span(book, &mut before);
        self.quota = quota;
        book.unreserve(&before);
        let mut after = [0u32; MAX_WORLD];
        self.reserved_span(book, &mut after);
        book.add_reserved(&after);
    }

    /// Frees the slot's pages and its reservation.
    ///
    /// Upstream: `pool.zig:227  pub fn releaseAll`.
    pub fn release_all(&mut self, book: &mut Book) -> Result<u32, Error> {
        self.reserve(book, None);
        self.over = 0;
        self.origin = None;
        self.truncate(book, 0)
    }
}

/// The pool's book: free sets by residue, holders a page, and the slots' reservations.
///
/// Upstream: `pool.zig:236  pub const Pool`'s fields (its slots are [`Pool`]'s).
pub struct Book {
    pub npages: u32,
    pub page: u32,
    /// Ranks the split families are sharded over (1: every rank stores every
    /// row).
    pub world: u32,
    pub rank: u32,
    /// The page unmapped table entries point at (all zeros: a stray read reads
    /// zeros).
    pub null_page: u32,
    /// A split family's local page count (npages / W), its local null page and
    /// its discard page (other ranks' rows).
    pub local_pages: u32,
    pub local_null: u32,
    pub discard: u32,
    pub free: [FreeSet; MAX_WORLD],
    /// Pages each residue's slots reserved and have not mapped yet.
    pub reserved: [u32; MAX_WORLD],
    /// Holders a page (slots + entries + in-flight jobs) and how many are slots.
    pub refs: Vec<u16>,
    pub slot_refs: Vec<u16>,
    /// Pages held by something and by no slot (session entries alone): what
    /// parking can free.
    pub entry_only: u32,
}

impl Book {
    /// A free physical page for logical page k (its residue when split), held
    /// once by the caller.
    ///
    /// Upstream: `pool.zig:316  pub fn takeAt`.
    pub fn take_at(&mut self, k: u32) -> Result<u32, Error> {
        let r = k % self.world;
        let local = self.free[r as usize].take_lowest().ok_or(Error::PoolExhausted)?;
        let pg = local * self.world + r;
        self.hold(pg, 1, 0); // the caller's hold (an entry-like holder until a slot maps it)
        Ok(pg)
    }

    /// Holders change on page pg: dref total, dslot of them slots; keeps
    /// entry_only and gives the page back at zero.
    ///
    /// Upstream: `pool.zig:325  fn hold`.
    fn hold(&mut self, pg: u32, dref: i32, dslot: i32) {
        let i = pg as usize;
        let r0 = self.refs[i];
        let s0 = self.slot_refs[i];
        let r1 = u16::try_from(i32::from(r0) + dref).expect("a holder count stays in its width");
        let s1 = u16::try_from(i32::from(s0) + dslot).expect("a holder count stays in its width");
        self.refs[i] = r1;
        self.slot_refs[i] = s1;
        let was = r0 > 0 && s0 == 0;
        let now = r1 > 0 && s1 == 0;
        if was && !now {
            self.entry_only -= 1;
        }
        if !was && now {
            self.entry_only += 1;
        }
    }

    /// One holder lets go (slot: from a slot's table); the page returns to its
    /// free set when nobody holds it.
    ///
    /// Upstream: `pool.zig:339  fn release`.
    fn release(&mut self, pg: u32, slot: bool) -> Result<(), Error> {
        if self.refs[pg as usize] == 0 {
            return Err(Error::DoubleFree);
        }
        self.hold(pg, -1, -i32::from(slot));
        if self.refs[pg as usize] == 0 {
            self.free[(pg % self.world) as usize]
                .give(pg / self.world)
                .map_err(|_| Error::DoubleFree)?;
        }
        Ok(())
    }

    /// One more holder (a session entry or an in-flight job) of each page.
    ///
    /// Upstream: `pool.zig:346  pub fn share`.
    pub fn share(&mut self, pages: &[u32]) {
        for pg in pages {
            self.hold(*pg, 1, 0);
        }
    }

    /// Those holders let go.
    ///
    /// Upstream: `pool.zig:351  pub fn drop`.
    pub fn drop(&mut self, pages: &[u32]) -> Result<(), Error> {
        for pg in pages {
            self.release(*pg, false)?;
        }
        Ok(())
    }

    /// The holders of one page.
    ///
    /// Upstream: `pool.zig:355  pub fn holders`.
    pub fn holders(&self, pg: u32) -> u16 {
        self.refs[pg as usize]
    }

    fn unreserve(&mut self, by: &[u32]) {
        for r in 0..self.world as usize {
            self.reserved[r] -= by[r];
        }
    }

    fn add_reserved(&mut self, by: &[u32]) {
        for r in 0..self.world as usize {
            self.reserved[r] += by[r];
        }
    }

    /// Free pages no admission reserved (split: W x the scarcer residue, so any
    /// logical run fits).
    ///
    /// Upstream: `pool.zig:368  pub fn available`.
    pub fn available(&self) -> u32 {
        let mut low = u32::MAX;
        for r in 0..self.world as usize {
            low = low.min(self.free[r].count().saturating_sub(self.reserved[r]));
        }
        low * self.world
    }

    /// Every free page.
    ///
    /// Upstream: `pool.zig:374  pub fn freePages`.
    pub fn free_pages(&self) -> u32 {
        (0..self.world as usize).map(|r| self.free[r].count()).sum()
    }

    /// Pages an admission needs for a request (prompt + reply + slack, at most
    /// the slot's capacity).
    ///
    /// Upstream: `pool.zig:381  pub fn needPages`.
    pub fn need_pages(&self, prompt: u64, max_tokens: u64, capacity: u64, slack: u64) -> u32 {
        let total = prompt + max_tokens + slack;
        pages_for(if capacity == 0 { total } else { total.min(capacity) }, self.page)
    }

    /// This rank stores the split families' rows of page pg.
    ///
    /// Upstream: `pool.zig:387  pub fn owns`.
    pub fn owns(&self, pg: u32) -> bool {
        pg != self.null_page && pg % self.world == self.rank
    }

    /// A split family's local page of pg: its own when owned, the local null
    /// for the null page, else the discard page.
    ///
    /// Upstream: `pool.zig:392  pub fn localPage`.
    pub fn local_page(&self, pg: u32) -> u32 {
        if pg == self.null_page {
            return self.local_null;
        }
        if pg % self.world == self.rank {
            pg / self.world
        } else {
            self.discard
        }
    }

    /// The page a family's tensor indexes for physical page pg (split families:
    /// localPage).
    ///
    /// Upstream: `pool.zig:398  pub fn familyPage`.
    pub fn family_page(&self, f: Family<'_>, pg: u32) -> u32 {
        if f.split && self.world > 1 {
            self.local_page(pg)
        } else {
            pg
        }
    }

    /// Pages a family's device tensor holds: npages + null, or (split) local
    /// pages + local null + discard page.
    ///
    /// Upstream: `pool.zig:403  pub fn familyTensorPages`.
    pub fn family_tensor_pages(&self, f: Family<'_>) -> u32 {
        if f.split && self.world > 1 {
            self.local_pages + 2
        } else {
            self.npages + 1
        }
    }

    /// Bytes this rank stores of family f for logical pages [first, first + n)
    /// of a slot or entry.
    ///
    /// Upstream: `pool.zig:408  pub fn familyBytes`.
    pub fn family_bytes(&self, f: Family<'_>, first: u32, n: u32) -> u64 {
        if !(f.split && self.world > 1) {
            return u64::from(n) * f.page_bytes(self.page);
        }
        let mut by = [0u32; MAX_WORLD];
        span(first, first + n, self.world, &mut by);
        u64::from(by[self.rank as usize]) * f.page_bytes(self.page)
    }

    /// Bytes of every family's device tensor on this rank.
    ///
    /// Upstream: `pool.zig:416  pub fn tensorBytes`.
    pub fn tensor_bytes(&self, families: &[Family<'_>]) -> u64 {
        families
            .iter()
            .map(|f| u64::from(self.family_tensor_pages(*f)) * f.page_bytes(self.page))
            .sum()
    }

    /// Pages held by session entries alone and their bytes on this rank (the
    /// residency budget's measure): O(1).
    ///
    /// Upstream: `pool.zig:423  pub fn entryOnlyBytes`.
    pub fn entry_only_bytes(&self, layout: &Layout<'_>) -> u64 {
        u64::from(self.entry_only) * layout.page_bytes(self.world)
    }
}

/// The pool: its layout, its book and its slots.
///
/// Upstream: `pool.zig:236  pub const Pool` (the slots are values here, not
/// pointers, and the book is passed to them).
pub struct Pool<'a> {
    pub layout: Layout<'a>,
    pub book: Book,
    pub slots: Vec<Slot>,
    /// log2 of the page's tokens.
    pub shift: u32,
}

impl<'a> Pool<'a> {
    /// A pool of `tokens` over `world` ranks.
    ///
    /// Upstream: `pool.zig:262  pub fn init`.
    ///
    /// # Errors
    /// [`Error::BadPool`] for a non-power-of-two page, tokens not whole pages
    /// or zero, a bad world, pages not divided by the world, or a family whose
    /// ratio does not divide the page.
    pub fn init(layout: Layout<'a>, tokens: u64, world: u32, rank: u32) -> Result<Pool<'a>, Error> {
        if layout.page == 0 || !layout.page.is_power_of_two() {
            return Err(Error::BadPool);
        }
        if tokens % u64::from(layout.page) != 0 || tokens == 0 {
            return Err(Error::BadPool);
        }
        if world == 0 || world as usize > MAX_WORLD || rank >= world {
            return Err(Error::BadPool);
        }
        let npages = u32::try_from(tokens / u64::from(layout.page)).map_err(|_| Error::BadPool)?;
        if npages % world != 0 {
            return Err(Error::BadPool);
        }
        for f in layout.families {
            if f.ratio == 0 || layout.page % f.ratio != 0 {
                return Err(Error::BadPool);
            }
        }
        let local = npages / world;
        let mut free: [FreeSet; MAX_WORLD] = std::array::from_fn(|_| FreeSet::default());
        for set in free.iter_mut().take(world as usize) {
            *set = FreeSet::new(local);
        }
        Ok(Pool {
            layout,
            book: Book {
                npages,
                page: layout.page,
                world,
                rank,
                null_page: npages,
                local_pages: local,
                local_null: local,
                discard: local + 1,
                free,
                reserved: [0; MAX_WORLD],
                refs: vec![0; npages as usize],
                slot_refs: vec![0; npages as usize],
                entry_only: 0,
            },
            slots: Vec::new(),
            shift: layout.page.trailing_zeros(),
        })
    }

    /// A new slot of `capacity` tokens; its id.
    ///
    /// Upstream: `pool.zig:305  pub fn newSlot`.
    pub fn new_slot(&mut self, capacity: u64) -> Result<u32, Error> {
        let max_pages = pages_for(capacity, self.book.page);
        let id = u32::try_from(self.slots.len()).map_err(|_| Error::BadPool)?;
        self.slots.push(Slot {
            id,
            capacity,
            max_pages,
            pages: vec![0; max_pages as usize],
            dirty_lo: u32::MAX,
            ..Slot::default()
        });
        Ok(id)
    }

    /// The slot `id`.
    pub fn slot(&self, id: u32) -> &Slot {
        &self.slots[id as usize]
    }

    /// The slot `id`, mutably.
    pub fn slot_mut(&mut self, id: u32) -> &mut Slot {
        &mut self.slots[id as usize]
    }

    /// [`Slot::ensure`] for slot `id`.
    ///
    /// # Errors
    /// As [`Slot::ensure`].
    pub fn ensure(&mut self, id: u32, end: u64) -> Result<(), Error> {
        self.slots[id as usize].ensure(&mut self.book, end)
    }

    /// [`Slot::adopt`] for slot `id`.
    ///
    /// # Errors
    /// As [`Slot::adopt`].
    pub fn adopt(&mut self, id: u32, shared: &[u32]) -> Result<(), Error> {
        self.slots[id as usize].adopt(&mut self.book, shared)
    }

    /// [`Slot::push`] for slot `id`.
    ///
    /// # Errors
    /// As [`Slot::push`].
    pub fn push(&mut self, id: u32, pg: u32) -> Result<(), Error> {
        self.slots[id as usize].push(&mut self.book, pg)
    }

    /// [`Slot::truncate`] for slot `id`.
    ///
    /// # Errors
    /// As [`Slot::truncate`].
    pub fn truncate(&mut self, id: u32, keep: u64) -> Result<u32, Error> {
        self.slots[id as usize].truncate(&mut self.book, keep)
    }

    /// [`Slot::reserve`] for slot `id`.
    pub fn reserve(&mut self, id: u32, quota: Option<u32>) {
        self.slots[id as usize].reserve(&mut self.book, quota);
    }

    /// [`Slot::release_all`] for slot `id`.
    ///
    /// # Errors
    /// As [`Slot::release_all`].
    pub fn release_all(&mut self, id: u32) -> Result<u32, Error> {
        self.slots[id as usize].release_all(&mut self.book)
    }

    /// [`Book::take_at`].
    ///
    /// # Errors
    /// As [`Book::take_at`].
    pub fn take_at(&mut self, k: u32) -> Result<u32, Error> {
        self.book.take_at(k)
    }
}

#[cfg(test)]
mod book_tests {
    use super::*;

    /// Mirrors `pool.zig:428`: residues, holders, quotas and the device tables.
    #[test]
    fn residues_holders_quotas_and_the_device_tables() {
        let fams = [
            Family { name: "comp", ratio: 2, row_bytes: 584, split: true },
            Family { name: "index_k", ratio: 2, row_bytes: 132, split: false },
        ];
        let mut p = Pool::init(Layout { families: &fams, page: 256 }, 16 * 256, 2, 1).unwrap();
        assert_eq!(p.book.family_tensor_pages(fams[0]), 8 + 2);
        assert_eq!(p.book.family_tensor_pages(fams[1]), 16 + 1);
        assert!((p.layout.bytes_per_token(2) - (146.0 + 66.0)).abs() < 1e-9);
        let a = p.new_slot(8 * 256).unwrap();
        let b = p.new_slot(8 * 256).unwrap();
        p.ensure(a, 3 * 256 + 1).unwrap(); // 4 pages: residues 0,1,0,1
        assert_eq!(p.slot(a).mapped(), [0, 1, 2, 3]);
        p.ensure(b, 256).unwrap();
        assert_eq!(p.slot(b).mapped(), [4]);
        assert_eq!(p.slot(a).local_table_at(&p.book, 0), p.book.discard); // page 0 is rank 0's
        assert_eq!(p.slot(a).local_table_at(&p.book, 1), 0); // page 1 -> rank 1's local page 0
        assert_eq!(p.slot(a).local_table_at(&p.book, 7), p.book.local_null);
        let d = p.slot_mut(a).take_dirty().unwrap();
        assert_eq!(d, (0, 4));
        assert!(p.slot_mut(a).take_dirty().is_none());
        // an entry shares a's pages; a lets go; the pages stay held by the
        // entry alone
        let mine = p.slot(a).mapped()[..3].to_vec();
        p.book.share(&mine);
        assert_eq!(p.book.entry_only, 0);
        p.release_all(a).unwrap();
        assert_eq!(p.book.entry_only, 3);
        assert_eq!(p.book.free_pages(), 16 - 1 - 3);
        p.book.drop(&[0, 1, 2]).unwrap();
        assert_eq!(p.book.entry_only, 0);
        assert_eq!(p.book.drop(&[0]).err(), Some(Error::DoubleFree));
        // quotas: b reserves 6 pages; available counts W x the scarcer residue
        p.reserve(b, Some(6));
        let mut by = [0u32; 2];
        span(1, 6, 2, &mut by);
        assert_eq!(by, [2, 3]);
        assert_eq!(p.book.available(), 2 * 5); // W x the scarcer residue: min(7-2, 8-3)
        p.ensure(b, 6 * 256).unwrap();
        assert_eq!(p.book.reserved[0] + p.book.reserved[1], 0);
        for (k, pg) in p.slot(b).mapped().iter().enumerate() {
            assert_eq!(*pg % 2, k as u32 % 2);
        }
        // RAM resume: adopt full pages of the right residues, refuse the wrong
        // ones
        let c = p.new_slot(8 * 256).unwrap();
        let one = [p.slot(b).pages[1]];
        assert_eq!(p.adopt(c, &one).err(), Some(Error::ResidueMismatch));
        let two = p.slot(b).mapped()[..2].to_vec();
        p.book.share(&two);
        p.adopt(c, &two).unwrap();
        let pg = p.take_at(2).unwrap();
        p.push(c, pg).unwrap();
        assert_eq!(p.book.holders(p.slot(b).pages[0]), 3);
        assert_eq!(p.slot(c).pages[2] % 2, 0);
    }

    /// Mirrors `pool.zig:478`: admission without a capacity still reserves
    /// prompt, reply and slack pages.
    #[test]
    fn admission_without_a_capacity_still_reserves_prompt_reply_and_slack() {
        let p = Pool::init(Layout { families: &[], page: 64 }, 1024, 1, 0).unwrap();
        assert_eq!(p.book.need_pages(65, 64, 0, 1), 3);
        assert_eq!(p.book.need_pages(65, 64, 64, 1), 1);
        assert_eq!(p.book.need_pages(0, 0, 0, 0), 0);
    }
}

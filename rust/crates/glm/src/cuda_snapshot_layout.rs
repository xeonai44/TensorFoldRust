//! A compact prefix of a rank's committed GLM state; live sequence addresses
//! and kernel layouts stay fixed.
//!
//! Port of the host layout/planning half of
//! `zig/src/families/glm/cuda_snapshot_layout.zig` (126 lines), with the
//! `cuda_state.zig` `Shape`/`State` geometry it reads represented as safe host
//! records (no device buffers): `Shape`, `halfOf`, `Plan` (`init`,
//! `initFor`, `withHalf`, `size`, `rows`, `addCache`, `add`) and the eight
//! upstream layout tests.

/// Rows one KV page holds (`cuda_latent.chunk`).
pub const PAGE_ROWS: usize = 512;
/// Index-key and gate rows a DSA cache holds (`cuda_state.index_ring`).
pub const INDEX_RING: usize = 4096;
/// Latent caches a plan carries at most: full GLM-5.3's 78 DSA layers and its
/// MTP layer (GLM-5.3-Flash: 12).
pub const MAX_CACHES: usize = 79;
/// The cache shape's shared-layer bitset width (`config.max_layers`).
pub const MAX_LAYERS: usize = 128;

/// The cache shape a state's caches take.
///
/// Upstream: `cuda_cache_shape.zig:7  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub caches: usize,
    /// kv_lora + qk_rope: 512 on GLM-5.3-Flash, 576 on full GLM-5.3
    pub row: usize,
    pub i_dim: usize,
    /// rows a pooled key sums: 4 on GLM-5.3-Flash, 1 on full GLM-5.3
    pub pool: usize,
    /// index key and gate rows a cache holds: a ring of index_ring
    pub keys: usize,
    /// caches whose layer keeps no index keys (full GLM-5.3's shared layers)
    pub shared: [bool; MAX_LAYERS],
}

impl Shape {
    /// A shape from its config parts.
    ///
    /// Upstream: `cuda_cache_shape.zig:18  Shape.of`.
    #[must_use]
    pub fn of_parts(
        caches: usize,
        row: usize,
        i_dim: usize,
        pool: usize,
        dsa: bool,
        shared_layers: &[bool],
    ) -> Shape {
        let mut s = Shape {
            caches,
            row,
            i_dim,
            pool,
            keys: INDEX_RING,
            shared: [false; MAX_LAYERS],
        };
        if dsa {
            for (j, flag) in s
                .shared
                .iter_mut()
                .enumerate()
                .take(caches.saturating_sub(1))
            {
                if shared_layers.get(j).copied().unwrap_or(false) {
                    *flag = true;
                }
            }
        }
        s
    }

    /// `caches` caches: the loaded layers', then the MTP layer's.
    ///
    /// Upstream: `cuda_cache_shape.zig:18  Shape.of` (with the Config's
    /// latent width, index dim and pool).
    #[must_use]
    pub fn of(c: &crate::config::Config, caches: usize) -> Shape {
        Shape::of_parts(
            caches,
            c.latent_row(),
            c.i_dim as usize,
            c.kpool as usize,
            false,
            &[],
        )
    }

    /// Cache `j` keeps index keys: its ring rows and pooled keys (the MTP
    /// layer's always does).
    #[must_use]
    pub fn pooled(&self, j: usize) -> bool {
        !self.shared.get(j).copied().unwrap_or(false)
    }

    /// The caches before `j` that keep index keys.
    #[must_use]
    pub fn pooled_before(&self, j: usize) -> usize {
        (0..j).filter(|&i| self.pooled(i)).count()
    }

    /// One cache's latent rows on a page, and their pooled keys.
    #[must_use]
    pub fn latent_bytes(&self) -> usize {
        PAGE_ROWS * self.row * 2
    }

    #[must_use]
    pub fn pk_bytes(&self) -> usize {
        (PAGE_ROWS / self.pool) * self.i_dim * 2
    }

    /// One keyed cache's part of a page: its latent rows, then their pools'
    /// keys.
    #[must_use]
    pub fn cache_bytes(&self) -> usize {
        self.latent_bytes() + self.pk_bytes()
    }

    /// Cache `j`'s part of a page from its start: the parts before it (a
    /// shared layer's has no keys).
    #[must_use]
    pub fn cache_at(&self, j: usize) -> usize {
        j * self.latent_bytes() + self.pooled_before(j) * self.pk_bytes()
    }

    fn gcd(a: usize, b: usize) -> usize {
        let (mut a, mut b) = (a, b);
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }

    /// A page's bytes: every cache's part, padded to whole latent rows
    /// (page_rows a page) and whole token bytes.
    ///
    /// Upstream: `cuda_cache_shape.zig:71  pageBytes`.
    #[must_use]
    pub fn page_bytes(&self) -> u64 {
        let row_bytes = self.row * 2;
        let unit = row_bytes / Self::gcd(row_bytes, PAGE_ROWS) * PAGE_ROWS;
        let total = self.cache_at(self.caches);
        (total.div_ceil(unit) * unit) as u64
    }

    /// TF_GLM_KV_HOST: every keyed cache's pooled keys on a device page of
    /// their own.
    ///
    /// Upstream: `cuda_cache_shape.zig:79  pkPageBytes`.
    #[must_use]
    pub fn pk_page_bytes(&self) -> u64 {
        (self.pooled_before(self.caches) * self.pk_bytes()) as u64
    }
}

/// The half a plan keeps: `on` with every KDA layer on the same half gives
/// that half; otherwise both (`None`).
///
/// Upstream: `cuda_snapshot_layout.zig:15  pub fn halfOf`.
#[must_use]
pub fn half_of(cur: &[u8], layers: usize, on: bool) -> Option<u8> {
    if !on || layers == 0 || cur.len() != layers {
        return None;
    }
    let h = cur[0];
    cur.iter().all(|&b| b == h).then_some(h)
}

/// `TF_GLM_KV_LIVE_HALF=1` (checked by cuda_ranks).
///
/// Upstream: `cuda_snapshot_layout.zig:11  liveHalfEnabled`.
#[must_use]
pub fn live_half_enabled(raw: Option<&str>) -> bool {
    raw == Some("1")
}

/// One part of a snapshot plan: an arena span or a paged sequence's rows.
///
/// Upstream: `state_walk.Part`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Part {
    pub live: u64,
    pub len: usize,
    pub span: usize,
    pub page: u64,
    pub from: usize,
}

/// A cache's addresses (the DSA block's `Caches` fields the plan reads).
///
/// Upstream: `cuda_dsa_block.zig  Caches`'s address fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cache {
    pub lc: u64,
    pub ls: u64,
    pub ik: u64,
    pub ig: u64,
    pub pk: u64,
    pub pks: u64,
    pub pt: u64,
    pub ps: u64,
    pub pk_rows: usize,
}

/// A paged sequence's cache placement.
///
/// Upstream: `cuda_state.zig:55  Paged`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Paged {
    pub kv: u64,
    pub pages: usize,
    pub page_bytes: u64,
    pub pk: u64,
    pub pk_page: u64,
}

/// The host state geometry the snapshot plan reads: a state's arena, caches,
/// rings and sequence addresses. Device buffers become plain addresses and
/// lengths.
///
/// Upstream: `cuda_state.zig:395  State` (the read fields).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapState {
    pub arena_base: u64,
    pub arena_len: usize,
    pub capacity: usize,
    pub rec: u64,
    pub kda_layers: usize,
    pub rec_layer: usize,
    pub caches: Vec<Cache>,
    pub mtp_caches: Cache,
    pub mtp_pos_dev: u64,
    pub rings: Vec<u64>,
    pub ring_rows: usize,
    pub ring_row: usize,
    pub pool: usize,
    pub cur: Vec<u8>,
    pub table: u64,
    pub pages: Vec<u32>,
}

fn align256(n: usize) -> usize {
    n.div_ceil(256) * 256
}

/// Build a host state with the arena layout `cuda_state.make` gives a rank
/// of `layers` layers (`kda_layers` KDA, the rest MLA + the MTP cache).
#[must_use]
pub fn host_state(
    shape: Shape,
    kda_layers: usize,
    capacity: usize,
    rec_layer: usize,
) -> SnapState {
    let mut used: usize = 0;
    let base: u64 = 0x2_0000_0000;
    let mut take = |bytes: usize| -> u64 {
        let at = align256(used);
        used = at + bytes;
        base + at as u64
    };
    let _pos_dev = take(4);
    let _conv = take(kda_layers * 3 * 3 * 32 * 2);
    let rec = take(2 * kda_layers * rec_layer);
    let _proj = take(kda_layers * 32 * 1024 * 2);
    let _save_k = take(kda_layers * 32 * 32 * 128 * 4);
    let _save_v = take(kda_layers * 32 * 32 * 128 * 2);
    let _save_g = take(kda_layers * 32 * 32 * 128 * 2);
    let _save_b = take(kda_layers * 32 * 32 * 4);
    let pk_rows = capacity.checked_div(shape.pool).map_or(0, |v| v + 2);
    let ring_rows = capacity.min(shape.keys);
    let ring_row = shape.i_dim * 2;
    let nd = shape.caches - 1;
    let mut caches = Vec::with_capacity(nd);
    let mut rings = Vec::with_capacity(2 * shape.caches);
    let place_cache = |pooled: bool, j: usize, take: &mut dyn FnMut(usize) -> u64| -> Cache {
        let lc = take(capacity * shape.row * 2);
        let k = usize::from(pooled);
        let ik = if k != 0 { take(ring_rows * ring_row) } else { take(0) };
        let ig = if k != 0 { take(ring_rows * ring_row) } else { take(0) };
        let pk = if k != 0 { take(pk_rows * shape.i_dim * 2) } else { take(0) };
        let _ = j;
        Cache { lc, ls: 0, ik, ig, pk, pks: 0, pt: 0, ps: 0, pk_rows: if pooled { pk_rows } else { 0 } }
    };
    for j in 0..nd {
        let x = place_cache(shape.pooled(j), j, &mut take);
        rings.push(x.ik);
        rings.push(x.ig);
        caches.push(x);
    }
    let mtp = place_cache(shape.pooled(nd), nd, &mut take);
    rings.push(mtp.ik);
    rings.push(mtp.ig);
    let mtp_pos_dev = take(4);
    let _prompt_hidden = take(512);
    let arena_len = align256(used).max(256);
    SnapState {
        arena_base: base,
        arena_len,
        capacity,
        rec,
        kda_layers,
        rec_layer,
        caches,
        mtp_caches: mtp,
        mtp_pos_dev,
        rings,
        ring_rows,
        ring_row,
        pool: shape.pool,
        cur: vec![0u8; kda_layers],
        table: 0,
        pages: Vec::new(),
    }
}

impl SnapState {
    /// A paged sequence's caches on pages `p`.
    ///
    /// Upstream: `cuda_state.zig:491  State.place`.
    pub fn place(&mut self, shape: Shape, p: Paged) {
        let on_pages = |x: &mut Cache, j: usize, table: u64| {
            x.lc = p.kv + shape.cache_at(j) as u64;
            x.pk = if !shape.pooled(j) {
                0
            } else if p.pk != 0 {
                p.pk + shape.pooled_before(j) as u64 * shape.pk_bytes() as u64
            } else {
                x.lc + shape.latent_bytes() as u64
            };
            x.pks = p.pk_page;
            x.pt = table;
            x.ps = p.page_bytes;
        };
        let table = self.table;
        for (j, x) in self.caches.iter_mut().enumerate() {
            on_pages(x, j, table);
        }
        on_pages(&mut self.mtp_caches, self.caches.len(), table);
    }
}

/// The plan's refusal name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotShape {
    SnapshotShape,
}

impl std::fmt::Display for SnapshotShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SnapshotShape")
    }
}

impl std::error::Error for SnapshotShape {}

type Result<T> = std::result::Result<T, SnapshotShape>;

/// A state's compact snapshot plan.
///
/// Upstream: `cuda_snapshot_layout.zig:27  pub const Plan`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub parts: Vec<Part>,
    pub len: usize,
    pub ids: Vec<u32>,
    pub sizing: bool,
    pub shared: usize,
    pub half: Option<u8>,
}

impl Plan {
    const CAPACITY: usize = 5 * MAX_CACHES + 2;

    /// The state at `at`; past `shared` pages only, on a paged sequence whose
    /// first pages the store holds.
    ///
    /// Upstream: `cuda_snapshot_layout.zig:39  Plan.init`.
    ///
    /// # Errors
    /// [`SnapshotShape`] when the state shape or addresses do not fit.
    pub fn init(st: &SnapState, c: Shape, at: usize, head: Option<usize>, shared: usize) -> Result<Plan> {
        let on = live_half_enabled(std::env::var("TF_GLM_KV_LIVE_HALF").ok().as_deref());
        Self::make(st, c, at, head, shared, false, half_of(&st.cur, st.kda_layers, on))
    }

    /// A restore's plan: the kept state's own `cur` bits say which half it
    /// carries (the slot's may differ by now).
    ///
    /// Upstream: `cuda_snapshot_layout.zig:44  Plan.initFor`.
    ///
    /// # Errors
    /// [`SnapshotShape`] when the state shape or addresses do not fit.
    pub fn init_for(
        st: &SnapState,
        c: Shape,
        at: usize,
        head: Option<usize>,
        shared: usize,
        cur: &[u8],
    ) -> Result<Plan> {
        let on = live_half_enabled(std::env::var("TF_GLM_KV_LIVE_HALF").ok().as_deref());
        Self::make(st, c, at, head, shared, false, half_of(cur, st.kda_layers, on))
    }

    /// The plan with a given half (tests and tools): both halves for `None`.
    ///
    /// Upstream: `cuda_snapshot_layout.zig:49  Plan.withHalf`.
    ///
    /// # Errors
    /// [`SnapshotShape`] when the state shape or addresses do not fit.
    pub fn with_half(
        st: &SnapState,
        c: Shape,
        at: usize,
        head: Option<usize>,
        shared: usize,
        half: Option<u8>,
    ) -> Result<Plan> {
        Self::make(st, c, at, head, shared, false, half)
    }

    /// A prefix's bytes at `at`, rows to `capacity` counted held or not (a
    /// paged sequence holds its request's alone).
    ///
    /// Upstream: `cuda_snapshot_layout.zig:54  Plan.size`.
    ///
    /// # Errors
    /// [`SnapshotShape`] when the state shape or addresses do not fit.
    pub fn size(
        st: &SnapState,
        c: Shape,
        capacity: usize,
        at: usize,
        head: Option<usize>,
        shared: usize,
    ) -> Result<usize> {
        let mut whole = st.clone();
        whole.capacity = capacity;
        let on = live_half_enabled(std::env::var("TF_GLM_KV_LIVE_HALF").ok().as_deref());
        Ok(Self::make(&whole, c, at, head, shared, true, half_of(&st.cur, st.kda_layers, on))?.len)
    }

    fn make(
        st: &SnapState,
        c: Shape,
        at: usize,
        head: Option<usize>,
        shared: usize,
        sizing: bool,
        half: Option<u8>,
    ) -> Result<Plan> {
        if at > st.capacity || st.caches.len() >= MAX_CACHES {
            return Err(SnapshotShape::SnapshotShape);
        }
        if st.rings.len() != 2 * (st.caches.len() + 1) {
            return Err(SnapshotShape::SnapshotShape);
        }
        if shared > 0 && (st.table == 0 || shared * PAGE_ROWS > at) {
            return Err(SnapshotShape::SnapshotShape);
        }
        let mut p = Plan {
            parts: Vec::new(),
            len: 0,
            ids: st.pages.clone(),
            sizing,
            shared,
            half,
        };
        let first = if st.table != 0 {
            st.rings[0]
        } else if !st.caches.is_empty() {
            st.caches[0].lc
        } else {
            st.mtp_caches.lc
        };
        if first < st.arena_base {
            return Err(SnapshotShape::SnapshotShape);
        }
        if let Some(h) = half {
            let len = st
                .kda_layers
                .checked_mul(st.rec_layer)
                .ok_or(SnapshotShape::SnapshotShape)?;
            let dead = st
                .rec
                .checked_add((1 - h) as u64 * len as u64)
                .ok_or(SnapshotShape::SnapshotShape)?;
            if dead < st.arena_base || dead > first || first - dead < len as u64 {
                return Err(SnapshotShape::SnapshotShape);
            }
            p.add(st, st.arena_base, (dead - st.arena_base) as usize)?;
            p.add(st, dead + len as u64, (first - (dead + len as u64)) as usize)?;
        } else {
            p.add(st, st.arena_base, (first - st.arena_base) as usize)?;
        }
        for (j, x) in st.caches.iter().enumerate() {
            p.rows(st, c, *x, j, at)?;
        }
        if let Some(n) = head {
            if n > st.capacity {
                return Err(SnapshotShape::SnapshotShape);
            }
            p.rows(st, c, st.mtp_caches, st.caches.len(), n)?;
        }
        if st.mtp_pos_dev < st.arena_base
            || st.mtp_pos_dev - st.arena_base > st.arena_len as u64
        {
            return Err(SnapshotShape::SnapshotShape);
        }
        let end = if st.table != 0 {
            st.table
        } else {
            st.arena_base + st.arena_len as u64
        };
        if end < st.mtp_pos_dev {
            return Err(SnapshotShape::SnapshotShape);
        }
        p.add(st, st.mtp_pos_dev, (end - st.mtp_pos_dev) as usize)?;
        Ok(p)
    }

    fn rows(&mut self, st: &SnapState, c: Shape, x: Cache, j: usize, at: usize) -> Result<()> {
        let s = Shape::of_parts(st.caches.len() + 1, c.row, c.i_dim, c.pool, false, &[]);
        let latent = at
            .checked_mul(s.row * if x.ls == 0 { 2 } else { 1 })
            .ok_or(SnapshotShape::SnapshotShape)?;
        let ring = if x.pk_rows == 0 {
            0
        } else {
            at.min(st.ring_rows)
                .checked_mul(st.ring_row)
                .ok_or(SnapshotShape::SnapshotShape)?
        };
        let pooled = (at / s.pool + 2)
            .min(x.pk_rows)
            .checked_mul(s.i_dim * 2)
            .ok_or(SnapshotShape::SnapshotShape)?;
        self.add_cache(st, x, x.lc, latent, s.latent_bytes(), x.ps)?;
        if x.ls != 0 {
            self.add(st, x.ls, at.checked_mul(4).ok_or(SnapshotShape::SnapshotShape)?)?;
        }
        self.add(st, st.rings[2 * j], ring)?;
        self.add(st, st.rings[2 * j + 1], ring)?;
        self.add_cache(st, x, x.pk, pooled, s.pk_bytes(), if x.pks != 0 { x.pks } else { x.ps })
    }

    /// A cache's rows: in the arena, or on the sequence's pages, `span` bytes
    /// a page (past the store's `shared`).
    fn add_cache(
        &mut self,
        st: &SnapState,
        x: Cache,
        live: u64,
        len: usize,
        span: usize,
        page: u64,
    ) -> Result<()> {
        if x.pt == 0 {
            return self.add(st, live, len);
        }
        let from = len.min(self.shared * span);
        if len == from {
            return Ok(());
        }
        if (!self.sizing && (len - 1) / span >= self.ids.len())
            || self.parts.len() == Self::CAPACITY
        {
            return Err(SnapshotShape::SnapshotShape);
        }
        self.len = self
            .len
            .checked_add(len - from)
            .ok_or(SnapshotShape::SnapshotShape)?;
        self.parts.push(Part {
            live,
            len: len - from,
            span,
            page,
            from,
        });
        Ok(())
    }

    fn add(&mut self, st: &SnapState, live: u64, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        if live < st.arena_base {
            return Err(SnapshotShape::SnapshotShape);
        }
        let off = live - st.arena_base;
        if off > st.arena_len as u64
            || len > st.arena_len.saturating_sub(off as usize)
            || self.parts.len() == Self::CAPACITY
        {
            return Err(SnapshotShape::SnapshotShape);
        }
        self.len = self
            .len
            .checked_add(len)
            .ok_or(SnapshotShape::SnapshotShape)?;
        self.parts.push(Part { live, len, span: 0, page: 0, from: 0 });
        Ok(())
    }

    /// Where a part's bytes from `done` on sit, as many as lie in a row there.
    ///
    /// Upstream: `cuda_snapshot_layout.zig:141  Plan.piece` (delegates to
    /// `core.state_walk.piece`).
    #[must_use]
    pub fn piece(&self, part: Part, done: usize) -> Part {
        if part.span == 0 || done >= part.len {
            return Part { live: part.live + done as u64, len: part.len - done, ..part };
        }
        let page_at = part.from + done;
        let page_idx = page_at / part.span;
        let within = page_at % part.span;
        let n = (part.span - within).min(part.len - done);
        let id = self.ids.get(page_idx).copied().unwrap_or(0);
        Part {
            live: part.page + u64::from(id) * part.span as u64 + within as u64,
            len: n,
            span: part.span,
            page: part.page,
            from: page_at,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (SnapState, Shape) {
        // 2 layers: one KDA and one DSA; 4,096 rows; TP=2's 32 KDA heads.
        let shape = Shape::of_parts(2, 512, 128, 4, false, &[]);
        let rec_layer = 32 * 128 * 128 * 4;
        (host_state(shape, 1, 4096, rec_layer), shape)
    }

    /// Full GLM-5.3's caches on a state: 78 DSA layers and no KDA, 576-wide
    /// latent rows, a pooled key a row.
    fn full_fixture() -> (SnapState, Shape) {
        let shape = Shape::of_parts(79, 576, 128, 1, false, &[]);
        (host_state(shape, 0, 4096, 0), shape)
    }

    /// Mirrors `cuda_snapshot_layout_test.zig:42  test "live half: the plan leaves the dead half out as one hole of the state's rec bytes, and nothing else changes"`.
    #[test]
    fn live_half_the_plan_leaves_the_dead_half_out_as_one_hole_of_the_states_rec_bytes_and_nothing_else_changes() {
        let (st, shape) = fixture();
        let whole = Plan::with_half(&st, shape, 2048, None, 0, None).unwrap();
        let len = st.kda_layers * st.rec_layer;
        assert!(len > 0);
        assert_eq!(None, whole.half);
        for h in [0u8, 1] {
            let half = Plan::with_half(&st, shape, 2048, None, 0, Some(h)).unwrap();
            assert_eq!(Some(h), half.half);
            assert_eq!(whole.len - len, half.len);
            assert_eq!(whole.parts.len() + 1, half.parts.len());
            let dead = st.rec + (1 - h) as u64 * len as u64;
            assert_eq!(st.arena_base, half.parts[0].live);
            assert_eq!((dead - st.arena_base) as usize, half.parts[0].len);
            assert_eq!(dead + len as u64, half.parts[1].live);
            assert_eq!(
                whole.parts[0].len - half.parts[0].len - len,
                half.parts[1].len
            );
            for (a, b) in whole.parts[1..].iter().zip(half.parts[2..].iter()) {
                assert_eq!(a, b);
            }
        }
    }

    /// Mirrors `cuda_snapshot_layout_test.zig:68  test "live half: the plan follows the parity it is given, not the slot's (a restore passes the kept state's)"`.
    #[test]
    fn live_half_the_plan_follows_the_parity_it_is_given_not_the_slots() {
        let (mut st, shape) = fixture();
        st.cur.fill(0); // the slot moved on since the keep: its live half is 0
        let len = st.kda_layers * st.rec_layer;
        let rec_at = (st.rec - st.arena_base) as usize;
        let kept = Plan::with_half(&st, shape, 2048, None, 0, Some(1)).unwrap();
        assert_eq!(rec_at, kept.parts[0].len);
        let slot = Plan::with_half(&st, shape, 2048, None, 0, Some(0)).unwrap();
        assert_eq!(rec_at + len, slot.parts[0].len);
        assert_ne!(kept.parts[0].len, slot.parts[0].len);
        assert_eq!(kept.len, slot.len);
    }

    /// Mirrors `cuda_snapshot_layout_test.zig:87  test "live half: halfOf keeps both halves when the flag is off, when a layer is on the other half, or without KDA layers"`.
    #[test]
    fn live_half_half_of_keeps_both_halves_when_the_flag_is_off_when_a_layer_is_on_the_other_half_or_without_kda_layers() {
        let same = [1u8, 1, 1];
        let mixed = [1u8, 0, 1];
        let zero = [0u8];
        assert_eq!(Some(1), half_of(&same, 3, true));
        assert_eq!(None, half_of(&same, 3, false));
        assert_eq!(None, half_of(&mixed, 3, true));
        assert_eq!(None, half_of(&same, 0, true));
        assert_eq!(None, half_of(&same, 2, true));
        assert_eq!(Some(0), half_of(&zero, 1, true));
    }

    /// Mirrors `cuda_snapshot_layout_test.zig:99  test "cache shape: GLM-5.3-Flash's pages keep their bytes, full GLM-5.3's 79 caches of 576-wide rows and pool 1 lay out"`.
    #[test]
    fn cache_shape_glm_53_flashs_pages_keep_their_bytes_full_glm_53s_79_caches_of_576_wide_rows_and_pool_1_lay_out() {
        let flash = Shape::of_parts(12, 512, 128, 4, false, &[]);
        assert_eq!(512, flash.row);
        assert_eq!(557_056, flash.cache_bytes());
        assert_eq!(13_056 * PAGE_ROWS as u64, flash.page_bytes());
        assert_eq!(12 * 32_768, flash.pk_page_bytes());
        let full = Shape::of_parts(79, 576, 128, 1, false, &[]);
        assert_eq!(576, full.row);
        assert_eq!(512 * 576 * 2, full.latent_bytes());
        assert_eq!(512 * 128 * 2, full.pk_bytes());
        // 79 caches' 56,950,784 bytes, padded to whole 576-wide rows and 512
        // tokens (4,608 bytes): 4,096 more
        assert_eq!(
            79 * (576 * 2 + 128 * 2) * PAGE_ROWS as u64 + 4096,
            full.page_bytes()
        );
        assert_eq!(0, full.page_bytes() % (576 * 2));
        assert_eq!(0, full.page_bytes() % PAGE_ROWS as u64);
        assert_eq!(49_440, full.page_bytes() / (576 * 2));
    }

    /// Mirrors `cuda_snapshot_layout_test.zig:125  test "cache shape: a full GLM-5.3 state's plan carries every cache's 576-wide rows and pooled keys, no KDA half"`.
    #[test]
    fn cache_shape_a_full_glm_53_states_plan_carries_every_caches_576_wide_rows_and_pooled_keys_no_kda_half() {
        let (st, shape) = full_fixture();
        assert_eq!(0, st.kda_layers);
        assert_eq!(78, st.caches.len());
        assert_eq!(4096 + 2, st.caches[0].pk_rows);
        let at = 2048;
        let plan = Plan::init(&st, shape, at, Some(at), 0).unwrap();
        assert_eq!(None, plan.half);
        assert_eq!(1 + 79 * 4 + 1, plan.parts.len());
        for j in 0..79usize {
            assert_eq!(at * 576 * 2, plan.parts[1 + 4 * j].len);
            assert_eq!(at * 128 * 2, plan.parts[2 + 4 * j].len);
            assert_eq!((at + 2) * 128 * 2, plan.parts[4 + 4 * j].len);
        }
    }

    /// Mirrors `cuda_snapshot_layout_test.zig:145  test "cache shape: on pages each cache's part is a 576-wide row's latent then its pooled keys"`.
    #[test]
    fn cache_shape_on_pages_each_caches_part_is_a_576_wide_rows_latent_then_its_pooled_keys() {
        let (mut st, shape) = full_fixture();
        assert_eq!(79, shape.caches);
        let kv: u64 = 1 << 40;
        st.place(
            shape,
            Paged {
                kv,
                pages: 4,
                page_bytes: shape.page_bytes(),
                pk: 0,
                pk_page: 0,
            },
        );
        for (j, x) in st.caches.iter().enumerate() {
            assert_eq!(
                kv + j as u64 * (512 * 576 * 2 + 512 * 128 * 2) as u64,
                x.lc
            );
            assert_eq!(x.lc + 512 * 576 * 2, x.pk);
        }
        assert_eq!(kv + 78 * shape.cache_bytes() as u64, st.mtp_caches.lc);
    }

    /// Mirrors `cuda_snapshot_layout_test.zig:162  test "cache shape: full GLM-5.3's 57 shared layers keep latent rows alone, on pages and in a plan"`.
    #[test]
    fn cache_shape_full_glm_53s_57_shared_layers_keep_latent_rows_alone_on_pages_and_in_a_plan() {
        let mut shared = [false; MAX_LAYERS];
        for (i, flag) in shared.iter_mut().enumerate().take(78).skip(3) {
            if i < 6 || (i - 6) % 4 != 0 {
                *flag = true;
            }
        }
        let shape = Shape::of_parts(79, 576, 128, 1, true, &shared);
        let mut st = host_state(shape, 0, 4096, 0);
        let s = Shape::of_parts(st.caches.len() + 1, 576, 128, 1, true, &shared);
        let lb = 512 * 576 * 2;
        let pb = 512 * 128 * 2;
        assert_eq!(22, s.pooled_before(79));
        assert_eq!(22 * pb as u64, s.pk_page_bytes());
        assert_eq!((79 * lb + 22 * pb + 1024) as u64, s.page_bytes());
        assert_eq!(0, st.caches[3].pk_rows);
        assert_eq!(4096 + 2, st.caches[6].pk_rows);
        let kv: u64 = 1 << 40;
        st.place(
            shape,
            Paged {
                kv,
                pages: 4,
                page_bytes: shape.page_bytes(),
                pk: 0,
                pk_page: 0,
            },
        );
        assert_eq!(kv + 7 * lb as u64 + 4 * pb as u64, st.caches[7].lc);
        assert_eq!(0, st.caches[7].pk);
        assert_eq!(st.caches[6].lc + lb as u64, st.caches[6].pk);
        assert_eq!(
            kv + 78 * lb as u64 + 21 * pb as u64,
            st.mtp_caches.lc
        );
        let arena = host_state(shape, 0, 4096, 0);
        let plan = Plan::init(&arena, shape, 2048, Some(2048), 0).unwrap();
        assert_eq!(1 + 22 * 4 + 57 + 1, plan.parts.len());
    }

    /// Mirrors `cuda_snapshot_layout_test.zig:192  test "cache shape: index keys stay in GLM-5.3-Flash's ring of index_ring rows, a rebase keeping whole pools"`.
    #[test]
    fn cache_shape_index_keys_stay_in_glm_53_flashs_ring_of_index_ring_rows_a_rebase_keeping_whole_pools() {
        let (st, shape) = fixture();
        assert_eq!(INDEX_RING, shape.keys);
        assert_eq!(INDEX_RING, st.ring_rows);
        assert_eq!(4, st.pool);
    }
}

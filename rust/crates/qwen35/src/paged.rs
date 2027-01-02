//! Qwen3.5 host page placement, `attachPages` planning and paged snapshot
//! placement.
//!
//! Port of the host-safe halves of `zig/src/families/qwen3_5/backend.zig:98
//! attachPages` / `:297 admitLane` / `:308 coverRows` / `:313 leaveLane`,
//! `zig/src/native/qwen35.zig:118 planPages`, `zig/src/families/qwen3_5/state.zig`
//! `:23 pagePart` / `:27 pagedLayout`, and the paged half of
//! `zig/src/families/qwen3_5/snapshot.zig:35 transfer` (walked at
//! `zig/src/qwen35_cache_test.zig:98`).
//!
//! Labelled adaptations: the backend's Metal arena/tables allocations become
//! the core host `Pages` (`tensorfold_core::metal_kv_pages::Pages` on host
//! memory) plus host byte vectors; no device buffer, pipeline or forward is
//! executed. `HostCache` is the host byte image of `state.Cache` used to walk
//! the snapshot placement (logits, delta recurrence/conv, attention keys and
//! values, or a paged arena with one lane's page table).

use crate::Error;
use crate::config;
use crate::state::{self, CONV_BYTES, DELTA_BYTES};
use tensorfold_core::kv_pool::{self, Budget};
use tensorfold_core::metal_kv_pages::{Error as PagesError, PAGE_TOKENS, Pages};

/// Why `plan_pages_with` refused (`native/qwen35.zig:125-133`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PagePlanError {
    /// `kv_pool.plan`'s `NoStream`, with upstream's refusal text.
    NoStream(String),
    /// `kv_pool.plan`'s `TooMany`, with upstream's refusal text.
    TooMany(String),
}

impl std::fmt::Display for PagePlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PagePlanError::NoStream(s) | PagePlanError::TooMany(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for PagePlanError {}

/// The planned page pool (`native/qwen35.zig:120-135`): streams, pages and the
/// two buffers `Pages.bytes` sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagePlan {
    pub lanes: u32,
    pub pages: usize,
    pub arena_bytes: u64,
    pub tables_bytes: u64,
    pub page_bytes: u64,
    pub room: u64,
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// Plan the Qwen3.5 KV-page pool from the room-left-under-limit reading
/// (`native/qwen35.zig:118 planPages`), with `lanes_n = max(o.lanes, 2)` and
/// `engine = pagedLayout().fixed_bytes`, `engine_paged = true`.
///
/// # Errors
/// Upstream's exact `TF_QWEN35_METAL_KV_PAGES` refusal text for
/// `kv_pool.plan`'s `NoStream` or `TooMany`.
pub fn plan_pages_with(
    room: u64,
    lanes: u32,
    lanes_fixed: bool,
    window: u64,
) -> Result<PagePlan, PagePlanError> {
    let l = state::paged_layout();
    let lanes_n = lanes.max(2);
    let budget = Budget {
        room,
        engine: l.fixed_bytes,
        lanes: lanes_n,
        fixed: lanes_fixed,
        window,
        engine_paged: true,
        ..Budget::default()
    };
    let p = kv_pool::plan(&l, &budget).map_err(|e| match e {
        kv_pool::Error::NoStream => PagePlanError::NoStream(format!(
            "TF_QWEN35_METAL_KV_PAGES: one stream's {window}-token window of KV pages ({:.2} GiB) does not fit the {:.2} GiB left under the load limit; lower --context",
            gib(l.pages(window) as u64 * l.page_bytes()),
            gib(room)
        )),
        kv_pool::Error::TooMany => PagePlanError::TooMany(format!(
            "TF_QWEN35_METAL_KV_PAGES: --parallel {lanes_n} needs a fixed part and a page for each stream beside the first, more than the {:.2} GiB left under the load limit",
            gib(room)
        )),
    })?;
    let (arena_bytes, tables_bytes) = Pages::bytes(l, p.lanes as usize, p.pages, window);
    Ok(PagePlan {
        lanes: p.lanes,
        pages: p.pages,
        arena_bytes,
        tables_bytes,
        page_bytes: l.page_bytes(),
        room,
    })
}

/// Why attaching the page pool refused (`backend.zig:98-107`'s error set).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PageError {
    ArenaTooLarge,
    LaneMemory,
    PastTable,
    PastReservation,
    PageTokens,
}

impl std::fmt::Display for PageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PageError::ArenaTooLarge => "ArenaTooLarge",
            PageError::LaneMemory => "LaneMemory",
            PageError::PastTable => "PastTable",
            PageError::PastReservation => "PastReservation",
            PageError::PageTokens => "PageTokens",
        })
    }
}

impl std::error::Error for PageError {}

impl From<PagesError> for PageError {
    fn from(e: PagesError) -> Self {
        match e {
            PagesError::LaneMemory => PageError::LaneMemory,
            PagesError::PastTable => PageError::PastTable,
            PagesError::PastReservation => PageError::PastReservation,
            PagesError::PageTokens => PageError::PageTokens,
            _ => PageError::LaneMemory,
        }
    }
}

/// The host `Metal.pages`/`taken`/`options.streams` state of
/// `backend.zig:98 attachPages`: the core `Pages` over host memory, the lane
/// ownership booleans and the plan's buffer sizes.
pub struct PagePool {
    pub pages: Pages,
    pub taken: Vec<bool>,
    /// `self.options.streams = lanes_n` (`backend.zig:106`).
    pub streams: u32,
    pub arena_bytes: u64,
    pub tables_bytes: u64,
}

/// `backend.zig:98 attachPages` over host memory: size the arena/tables from
/// `Pages.bytes(state::paged_layout(), lanes_n, pages, most_tokens)`, refuse
/// `ArenaTooLarge` when the arena passes the device's longest buffer, keep
/// the `taken` lane flags and set `streams = lanes_n`.
///
/// # Errors
/// [`PageError::ArenaTooLarge`] or the core `Pages::init` refusal.
pub fn attach_pages_with(
    max_buffer_length: u64,
    lanes_n: u32,
    pages: usize,
    most_tokens: u64,
) -> Result<PagePool, PageError> {
    let l = state::paged_layout();
    let (arena_bytes, tables_bytes) = Pages::bytes(l, lanes_n as usize, pages, most_tokens);
    if arena_bytes > max_buffer_length {
        return Err(PageError::ArenaTooLarge);
    }
    let p = Pages::init(l, lanes_n as usize, pages, most_tokens)?;
    Ok(PagePool {
        pages: p,
        taken: vec![false; lanes_n as usize],
        streams: lanes_n,
        arena_bytes,
        tables_bytes,
    })
}

impl PagePool {
    /// `backend.zig:297 admitLane`: first free lane with `capacity` rows'
    /// pages promised, or `LaneMemory` when every lane is taken or the pool
    /// cannot promise them now.
    ///
    /// # Errors
    /// [`PageError::LaneMemory`] / [`PageError::PastTable`].
    pub fn admit_lane(&mut self, capacity: usize) -> Result<u32, PageError> {
        let lane = self
            .taken
            .iter()
            .position(|t| !t)
            .ok_or(PageError::LaneMemory)?;
        let need = self.pages.layout.pages(capacity as u64);
        self.pages.admit(lane, need)?;
        self.taken[lane] = true;
        Ok(lane as u32)
    }

    /// `backend.zig:308 coverRows`: a paged stream holds the pages of its
    /// first `rows` rows before a pass writes them.
    ///
    /// # Errors
    /// The pool's reservation or table refusal.
    pub fn cover_rows(&mut self, lane: u32, rows: u64) -> Result<(), PageError> {
        Ok(self.pages.cover(lane as usize, rows)?)
    }

    /// `backend.zig:313 leaveLane`: the lane's stream ended; its pages and
    /// promise go back and the lane is free.
    pub fn leave_lane(&mut self, lane: u32) {
        self.pages.finish(lane as usize);
        if let Some(t) = self.taken.get_mut(lane as usize) {
            *t = false;
        }
    }

    /// Lane `lane`'s page ids in token order (`Pages::ids`).
    #[must_use]
    pub fn ids(&self, lane: u32) -> &[u32] {
        self.pages.ids(lane as usize)
    }

    /// No lane holds or is promised a page.
    #[must_use]
    pub fn idle(&self) -> bool {
        self.pages.idle()
    }
}

/// One host mixer block of the snapshot image (`state.zig:36-38`).
pub enum HostBlock {
    Delta { recurrence: Vec<u8>, conv: Vec<u8> },
    Attention { keys: Vec<u8>, values: Vec<u8> },
}

/// The paged placement of a host cache: the core page table/pool and the lane
/// whose table maps the arena.
pub struct HostPaged {
    pub pages: Pages,
    pub lane: usize,
}

/// A host byte image of `state.Cache` over `[layer]` blocks, used to walk the
/// snapshot placement without Metal buffers (`snapshot.zig:35 transfer`).
pub struct HostCache {
    pub capacity: usize,
    pub len: usize,
    pub logits: Vec<u8>,
    pub blocks: Vec<HostBlock>,
    pub paged: Option<HostPaged>,
    /// The paged arena bytes (`kv_pages` arena); empty for contiguous caches.
    pub arena: Vec<u8>,
}

fn blocks_for(capacity: usize, paged: bool) -> Vec<HostBlock> {
    (0..config::LAYERS)
        .map(|i| {
            if config::linear(i) {
                HostBlock::Delta {
                    recurrence: vec![0u8; DELTA_BYTES],
                    conv: vec![0u8; CONV_BYTES],
                }
            } else if paged {
                HostBlock::Attention {
                    keys: Vec::new(),
                    values: Vec::new(),
                }
            } else {
                let bytes = capacity * config::KV_HEADS * config::HEAD_DIM * 2;
                HostBlock::Attention {
                    keys: vec![0u8; bytes],
                    values: vec![0u8; bytes],
                }
            }
        })
        .collect()
}

impl HostCache {
    /// A contiguous host cache (`state.zig:41 init`).
    #[must_use]
    pub fn new_contiguous(capacity: usize) -> HostCache {
        HostCache {
            capacity,
            len: 0,
            logits: vec![0u8; config::VOCAB * 2],
            blocks: blocks_for(capacity, false),
            paged: None,
            arena: Vec::new(),
        }
    }

    /// A paged host cache (`state.zig:48 initPaged`): the attention layers'
    /// keys and values name the pool's arena, which `pages`/`lane` maps.
    #[must_use]
    pub fn new_paged(capacity: usize, pages: Pages, lane: usize, arena: Vec<u8>) -> HostCache {
        HostCache {
            capacity,
            len: 0,
            logits: vec![0u8; config::VOCAB * 2],
            blocks: blocks_for(capacity, true),
            paged: Some(HostPaged { pages, lane }),
            arena,
        }
    }
}

/// The paged byte offset of one attention row inside the arena
/// (`state.zig:23 pagePart` + `snapshot.zig:50-53`):
/// `id * pageBytes + pagePart(layer, values) + (head * pageTokens +
/// row % pageTokens) * headDim * 2`.
#[must_use]
pub fn paged_attention_offset(
    page_id: u32,
    page_bytes: u64,
    layer: usize,
    values: bool,
    head: usize,
    row: usize,
) -> usize {
    page_id as usize * page_bytes as usize
        + state::page_part(layer, values)
        + (head * PAGE_TOKENS + row % PAGE_TOKENS) * config::HEAD_DIM * 2
}

#[allow(clippy::too_many_arguments)]
fn transfer_blocks(
    len: usize,
    capacity: usize,
    logits: &mut [u8],
    blocks: &mut [HostBlock],
    paged: Option<(&Pages, usize)>,
    arena: &mut [u8],
    image: &mut [u8],
    restoring: bool,
) -> Result<(), Error> {
    let mut off = config::VOCAB * 2;
    copy_dir(&mut logits[..off], &mut image[..off], restoring);
    let at = len;
    let mut attention = 0usize;
    let paged_layout = paged.map(|(pages, _)| pages.layout);
    for block in blocks {
        match block {
            HostBlock::Delta { recurrence, conv } => {
                copy_dir(
                    &mut recurrence[..DELTA_BYTES],
                    &mut image[off..off + DELTA_BYTES],
                    restoring,
                );
                off += DELTA_BYTES;
                copy_dir(
                    &mut conv[..CONV_BYTES],
                    &mut image[off..off + CONV_BYTES],
                    restoring,
                );
                off += CONV_BYTES;
            }
            HostBlock::Attention { keys, values } => {
                let layer = attention;
                for (value_index, buffer) in [keys, values].into_iter().enumerate() {
                    for head in 0..config::KV_HEADS {
                        if let (Some(layout), Some((pages, lane))) = (paged_layout, paged) {
                            let page_bytes = layout.page_bytes();
                            let ids = pages.ids(lane);
                            let mut row = 0usize;
                            while row < at {
                                let n = (at - row).min(PAGE_TOKENS - row % PAGE_TOKENS);
                                let id = *ids
                                    .get(row / PAGE_TOKENS)
                                    .ok_or(Error::QwenSnapshotPosition)?;
                                let start = paged_attention_offset(
                                    id,
                                    page_bytes,
                                    layer,
                                    value_index == 1,
                                    head,
                                    row,
                                );
                                let size = n * config::HEAD_DIM * 2;
                                if start.checked_add(size).is_none_or(|end| end > arena.len()) {
                                    return Err(Error::QwenSnapshotPosition);
                                }
                                let live = &mut arena[start..start + size];
                                copy_dir(live, &mut image[off..off + size], restoring);
                                off += size;
                                row += n;
                            }
                        } else {
                            let start = (head * capacity) * config::HEAD_DIM * 2;
                            let size = at * config::HEAD_DIM * 2;
                            let live = &mut buffer[start..start + size];
                            copy_dir(live, &mut image[off..off + size], restoring);
                            off += size;
                        }
                    }
                }
                attention += 1;
            }
        }
    }
    debug_assert_eq!(off, image.len());
    Ok(())
}

fn transfer_host(cache: &mut HostCache, image: &mut [u8], restoring: bool) -> Result<(), Error> {
    let HostCache {
        capacity,
        len,
        logits,
        blocks,
        paged,
        arena,
    } = cache;
    let mapping = paged.as_ref().map(|p| (&p.pages, p.lane));
    transfer_blocks(
        *len, *capacity, logits, blocks, mapping, arena, image, restoring,
    )
}

fn copy_dir(live: &mut [u8], saved: &mut [u8], restoring: bool) {
    if restoring {
        live.copy_from_slice(saved);
    } else {
        saved.copy_from_slice(live);
    }
}

/// The stream's state after `at` tokens in a new host byte image
/// (`snapshot.zig:13 save` over `:35 transfer`), including the paged
/// page-table placement when the cache is paged.
///
/// # Errors
/// [`Error::QwenSnapshotPosition`] when the cache does not stand at `at`, or
/// the page table cannot map the saved rows.
pub fn save_host(cache: &mut HostCache, at: u32) -> Result<Vec<u8>, Error> {
    if cache.len != at as usize || at as usize > cache.capacity {
        return Err(Error::QwenSnapshotPosition);
    }
    let mut image = vec![0u8; crate::snapshot::bytes(at) as usize];
    transfer_host(cache, &mut image, false)?;
    Ok(image)
}

/// Make the fresh live cache `image`'s at `at`, covering the paged lane's
/// pages first (`snapshot.zig:21 restore`).
///
/// # Errors
/// [`Error::QwenSnapshotPosition`] when the live cache already holds rows,
/// the position exceeds capacity, the image length differs, or the page
/// table cannot cover the rows.
pub fn restore_host(cache: &mut HostCache, at: u32, image: &mut [u8]) -> Result<(), Error> {
    if cache.len != 0
        || at as usize > cache.capacity
        || image.len() as u64 != crate::snapshot::bytes(at)
    {
        return Err(Error::QwenSnapshotPosition);
    }
    if let Some(paged) = cache.paged.as_mut() {
        paged
            .pages
            .cover(paged.lane, u64::from(at))
            .map_err(|_| Error::QwenSnapshotPosition)?;
    }
    cache.len = at as usize;
    transfer_host(cache, image, true)
}

/// Why opening the host page-serving flow refused (`native/qwen35.zig:111`,
/// `:166`): the page plan's refusal or `attachPages`' arena refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostServeError {
    Plan(PagePlanError),
    Attach(PageError),
}

impl std::fmt::Display for HostServeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HostServeError::Plan(e) => e.fmt(f),
            HostServeError::Attach(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for HostServeError {}

impl From<PagePlanError> for HostServeError {
    fn from(e: PagePlanError) -> Self {
        HostServeError::Plan(e)
    }
}

impl From<PageError> for HostServeError {
    fn from(e: PageError) -> Self {
        HostServeError::Attach(e)
    }
}

/// One admitted lane's host cache state (`state.zig:33 Cache` without the
/// device buffers): the linear blocks plus its attention blocks mapped
/// through `HostServe`'s shared page pool and arena.
pub struct HostLane {
    pub capacity: usize,
    pub len: usize,
    pub logits: Vec<u8>,
    pub blocks: Vec<HostBlock>,
}

impl HostLane {
    fn new(capacity: usize) -> HostLane {
        HostLane {
            capacity,
            len: 0,
            logits: vec![0u8; config::VOCAB * 2],
            blocks: blocks_for(capacity, true),
        }
    }
}

/// The host page-serving flow: a planned/attached `PagePool` (`native/
/// qwen35.zig:118 planPages`, `backend.zig:98 attachPages`) with one shared
/// arena and per-lane host caches, admitting/covering/releasing lanes
/// (`backend.zig:297 admitLane`, `:308 coverRows`, `:313 leaveLane`) and
/// saving/restoring paged snapshots through `snapshot.rs`'s byte image
/// (`snapshot.zig:35-55`). No live Metal backend, buffer or kernel runs.
pub struct HostServe {
    pub pool: PagePool,
    pub arena: Vec<u8>,
    pub lanes: Vec<Option<HostLane>>,
    pub window: u64,
    pub chunk: usize,
}

impl HostServe {
    /// Plan and attach the page pool under the room reading
    /// (`native/qwen35.zig:118-135`, `backend.zig:98 attachPages`), sizing
    /// the shared host arena from `Pages::bytes`.
    ///
    /// # Errors
    /// [`HostServeError::Plan`] for the load-limit refusals or
    /// [`HostServeError::Attach`] for an arena past the buffer bound or a
    /// page refusal.
    pub fn open(
        room: u64,
        lanes: u32,
        lanes_fixed: bool,
        window: u64,
        max_buffer_length: u64,
        chunk: usize,
    ) -> Result<HostServe, HostServeError> {
        let plan = plan_pages_with(room, lanes, lanes_fixed, window)?;
        let pool = attach_pages_with(max_buffer_length, plan.lanes, plan.pages, window)?;
        let arena_bytes = usize::try_from(pool.arena_bytes)
            .map_err(|_| HostServeError::Attach(PageError::ArenaTooLarge))?;
        let arena = vec![0u8; arena_bytes];
        Ok(HostServe {
            pool,
            arena,
            lanes: (0..plan.lanes as usize).map(|_| None).collect(),
            window,
            chunk,
        })
    }

    /// Admit a free lane with `capacity` rows' pages promised and a fresh
    /// host cache (`backend.zig:297 admitLane`).
    ///
    /// # Errors
    /// [`PageError::LaneMemory`] when no lane is free or the pool cannot
    /// promise the pages now, or the table refusal.
    pub fn admit_lane(&mut self, capacity: usize) -> Result<u32, PageError> {
        let lane = self.pool.admit_lane(capacity)?;
        self.lanes[lane as usize] = Some(HostLane::new(capacity));
        Ok(lane)
    }

    /// Cover `rows` for a paged pass (`backend.zig:308 coverRows`).
    ///
    /// # Errors
    /// The pool's reservation or table refusal.
    pub fn cover_rows(&mut self, lane: u32, rows: u64) -> Result<(), PageError> {
        self.pool.cover_rows(lane, rows)
    }

    /// Advance a lane's host cache by `rows` committed prompt/reply rows:
    /// covers the lane's pages for the new length first (`backend.zig:308`)
    /// and then records the length.
    ///
    /// # Errors
    /// [`PageError::LaneMemory`] for a lane not admitted, or the pool's
    /// reservation/table refusal.
    pub fn step_rows(&mut self, lane: u32, rows: usize) -> Result<(), PageError> {
        let Some(Some(state)) = self.lanes.get(lane as usize) else {
            return Err(PageError::LaneMemory);
        };
        let next = state
            .len
            .checked_add(rows)
            .ok_or(PageError::PastReservation)?;
        if next > state.capacity {
            return Err(PageError::PastReservation);
        }
        self.pool.cover_rows(lane, next as u64)?;
        if let Some(Some(state)) = self.lanes.get_mut(lane as usize) {
            state.len = next;
        }
        Ok(())
    }

    /// Save the lane's paged state at `at` into a host snapshot
    /// (`snapshot.zig:13 save` over the paged `:48-55 transfer` branch).
    ///
    /// # Errors
    /// [`Error::QwenSnapshotPosition`] when the lane is unknown, not at `at`,
    /// or the page table cannot map the saved rows.
    pub fn save_snap(&mut self, lane: u32, at: u32) -> Result<crate::snapshot::Snap, Error> {
        let Some(Some(state)) = self.lanes.get(lane as usize) else {
            return Err(Error::QwenSnapshotPosition);
        };
        if state.len != at as usize || at as usize > state.capacity {
            return Err(Error::QwenSnapshotPosition);
        }
        let mut bytes = vec![0u8; crate::snapshot::bytes(at) as usize];
        let Self {
            pool, arena, lanes, ..
        } = self;
        let Some(Some(state)) = lanes.get_mut(lane as usize) else {
            return Err(Error::QwenSnapshotPosition);
        };
        transfer_blocks(
            state.len,
            state.capacity,
            &mut state.logits,
            &mut state.blocks,
            Some((&pool.pages, lane as usize)),
            arena,
            &mut bytes,
            false,
        )?;
        Ok(crate::snapshot::Snap { at, bytes })
    }

    /// Restore a paged host snapshot into a fresh lane: cover its pages for
    /// `snap.at` (`snapshot.zig:22`) then copy the saved image.
    ///
    /// # Errors
    /// [`Error::QwenSnapshotPosition`] when the lane is unknown or not fresh,
    /// the position exceeds capacity, the image length differs, or the page
    /// table cannot cover the rows.
    pub fn restore_snap(&mut self, lane: u32, snap: &crate::snapshot::Snap) -> Result<(), Error> {
        let Some(Some(state)) = self.lanes.get(lane as usize) else {
            return Err(Error::QwenSnapshotPosition);
        };
        if state.len != 0
            || snap.at as usize > state.capacity
            || snap.bytes.len() as u64 != crate::snapshot::bytes(snap.at)
        {
            return Err(Error::QwenSnapshotPosition);
        }
        self.pool
            .pages
            .cover(lane as usize, u64::from(snap.at))
            .map_err(|_| Error::QwenSnapshotPosition)?;
        let Self {
            pool, arena, lanes, ..
        } = self;
        let Some(Some(state)) = lanes.get_mut(lane as usize) else {
            return Err(Error::QwenSnapshotPosition);
        };
        state.len = snap.at as usize;
        let mut image = snap.bytes.clone();
        transfer_blocks(
            state.len,
            state.capacity,
            &mut state.logits,
            &mut state.blocks,
            Some((&pool.pages, lane as usize)),
            arena,
            &mut image,
            true,
        )
    }

    /// The lane's stream ended: drop its host cache and return its pages
    /// (`backend.zig:313 leaveLane`).
    pub fn release_lane(&mut self, lane: u32) {
        if let Some(slot) = self.lanes.get_mut(lane as usize) {
            *slot = None;
        }
        self.pool.leave_lane(lane);
    }

    /// No lane holds a cache or is promised a page.
    #[must_use]
    pub fn idle(&self) -> bool {
        self.pool.idle() && self.lanes.iter().all(Option::is_none)
    }

    /// The `--prompt-cache-gib` later-bytes price beside this paged flow
    /// (`native/qwen35.zig:186-189`): each served stream's fixed state bytes.
    #[must_use]
    pub fn later_bytes(&self, streams: u32) -> u64 {
        crate::cache_arm::later_bytes(streams, self.window as usize, true)
    }
}

/// Why planning the host paged serve configuration refused
/// (`native/qwen35.zig:118-135` page plan, `:184-196` cache arm).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostPagedConfigError {
    Plan(PagePlanError),
    Cache(String),
}

impl std::fmt::Display for HostPagedConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HostPagedConfigError::Plan(e) => e.fmt(f),
            HostPagedConfigError::Cache(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for HostPagedConfigError {}

impl From<PagePlanError> for HostPagedConfigError {
    fn from(e: PagePlanError) -> Self {
        HostPagedConfigError::Plan(e)
    }
}

/// The host room left under the load ceiling beside the process footprint
/// and the device's allocated bytes (`native/qwen35.zig:120-123`):
/// `limit = min(ram, maxWorkingSet, 70% of ram)`, `used = max(footprint,
/// device.allocated)`, `room = limit - used` saturating at zero. Unknown
/// readings count as 0, matching upstream's `orelse 0`/`orelse` defaults.
#[must_use]
pub fn host_plan_room(
    ram: Option<u64>,
    footprint: Option<u64>,
    device_allocated: Option<u64>,
    max_working_set: u64,
) -> u64 {
    let total = ram.unwrap_or(0);
    let default = total / 100 * tensorfold_qwen27::cache_fit::SHARE_PERCENT;
    let ceiling = total.min(max_working_set).min(default);
    let used = footprint.unwrap_or(0).max(device_allocated.unwrap_or(0));
    ceiling.saturating_sub(used)
}

/// The host-serve paged configuration that pairs `planPages` with the
/// `--prompt-cache-gib` arm: the page plan, its later bytes and the cache
/// arm planned with `paged = true`.
#[derive(Clone, Debug, PartialEq)]
pub struct HostPagedConfig {
    pub plan: PagePlan,
    pub later: u64,
    pub cache_arm: Option<crate::cache_arm::CacheArm>,
}

/// Plan the Qwen3.5 host paged serve configuration without allocating device
/// or host arena bytes (`native/qwen35.zig:118-135` then `:184-196`): the
/// page plan sets the stream count, `later` prices each stream's paged fixed
/// bytes, and the cache arm uses `paged = true` beside `plan.lanes`.
///
/// # Errors
/// [`HostPagedConfigError::Plan`] for the page plan's refusals or
/// [`HostPagedConfigError::Cache`] for the cache arm's budget refusal.
#[allow(clippy::too_many_arguments)] // upstream's planPages/cache-arm inputs
pub fn host_paged_config(
    room: u64,
    lanes: u32,
    lanes_fixed: bool,
    window: u64,
    chunk: usize,
    total_ram: u64,
    loaded: u64,
    gib: Option<f64>,
    over_cap: bool,
) -> Result<HostPagedConfig, HostPagedConfigError> {
    let plan = plan_pages_with(room, lanes, lanes_fixed, window)?;
    let later = crate::cache_arm::later_bytes(plan.lanes, window as usize, true);
    let cache_arm = crate::cache_arm::arm_plan_with(
        total_ram,
        loaded,
        None,
        gib,
        over_cap,
        plan.lanes,
        window as usize,
        true,
        chunk as u32,
    )
    .map_err(HostPagedConfigError::Cache)?;
    Ok(HostPagedConfig {
        plan,
        later,
        cache_arm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot;
    use crate::state::cache_bytes;

    const GIB: u64 = 1 << 30;

    /// Mirrors `native/qwen35.zig:118 planPages`: the page plan sets the
    /// streams, refuses a room that cannot hold one window (`NoStream`) or a
    /// fixed --parallel whose streams do not fit (`TooMany`) with upstream's
    /// exact text.
    #[test]
    fn plan_pages_with_matches_the_load_limit_refusals_and_page_geometry() {
        let l = state::paged_layout();
        let window = 512u64;
        let room = 8 * GIB;
        let plan = plan_pages_with(room, 2, false, window).expect("roomy plan");
        assert!(plan.lanes >= 2);
        assert!(plan.pages > 0);
        assert_eq!(plan.page_bytes, l.page_bytes());
        assert_eq!(plan.arena_bytes, plan.pages as u64 * l.page_bytes());
        assert_eq!(
            plan.tables_bytes,
            (plan.lanes as usize * l.pages(window)).max(1) as u64 * 4
        );
        // lanes max(o.lanes, 2): --parallel 1 still plans two streams.
        assert_eq!(
            plan_pages_with(room, 1, false, window).unwrap().lanes,
            plan_pages_with(room, 2, false, window).unwrap().lanes
        );

        let need = l.pages(window) as u64 * l.page_bytes();
        let refused = plan_pages_with(need - 1, 2, false, window).expect_err("no window");
        let text = refused.to_string();
        assert!(
            text.starts_with(
                "TF_QWEN35_METAL_KV_PAGES: one stream's 512-token window of KV pages ("
            )
        );
        assert!(text.contains("does not fit the"));
        assert!(text.contains("GiB left under the load limit; lower --context"));
        assert_eq!(
            text,
            format!(
                "TF_QWEN35_METAL_KV_PAGES: one stream's 512-token window of KV pages ({:.2} GiB) does not fit the {:.2} GiB left under the load limit; lower --context",
                gib(need),
                gib(need - 1)
            )
        );

        // A fixed --parallel larger than the room holds refuses TooMany.
        // The room must first hold the engine and its own window (`ownPages`).
        let small = l.fixed_bytes + l.pages(window) as u64 * l.page_bytes() + 1;
        let refused = plan_pages_with(small, 4, true, window).expect_err("fixed parallel");
        assert_eq!(
            refused.to_string(),
            format!(
                "TF_QWEN35_METAL_KV_PAGES: --parallel 4 needs a fixed part and a page for each stream beside the first, more than the {:.2} GiB left under the load limit",
                gib(small)
            )
        );
        // Without -fixed the plan serves fewer streams.
        assert!(plan_pages_with(small, 4, false, window).is_ok());
    }

    /// Port-added: `backend.zig:98 attachPages` sizes and refuses an arena
    /// past the device's longest buffer, records `streams = lanes_n`, and the
    /// admit/cover/leave lane walk frees every page when a stream ends.
    #[test]
    fn attach_pages_checks_the_arena_bound_and_admits_covers_and_leaves_lanes() {
        let l = state::paged_layout();
        let window = 512u64;
        let pages = 4usize;
        let (arena_bytes, tables_bytes) = Pages::bytes(l, 2, pages, window);
        assert_eq!(
            attach_pages_with(arena_bytes - 1, 2, pages, window)
                .err()
                .unwrap(),
            PageError::ArenaTooLarge
        );
        let mut pool = attach_pages_with(arena_bytes, 2, pages, window).unwrap();
        assert_eq!(pool.streams, 2);
        assert_eq!(pool.arena_bytes, arena_bytes);
        assert_eq!(pool.tables_bytes, tables_bytes);
        assert!(pool.idle());
        let lane0 = pool.admit_lane(512).unwrap();
        assert_eq!(lane0, 0);
        let lane1 = pool.admit_lane(512).unwrap();
        assert_eq!(lane1, 1);
        assert_eq!(pool.admit_lane(512).unwrap_err(), PageError::LaneMemory);
        pool.cover_rows(0, 257).unwrap();
        assert_eq!(pool.ids(0).len(), 2);
        pool.cover_rows(1, 256).unwrap();
        assert_eq!(pool.ids(1).len(), 1);
        // past the promise: PastReservation, ids stay
        assert_eq!(
            pool.cover_rows(1, 1025).unwrap_err(),
            PageError::PastReservation
        );
        assert_eq!(pool.ids(1).len(), 1);
        pool.leave_lane(0);
        pool.leave_lane(1);
        assert!(pool.idle());
        assert!(pool.taken.iter().all(|t| !t));
        // table past a lane's reservation
        let mut pool = attach_pages_with(arena_bytes, 1, pages, window).unwrap();
        assert_eq!(pool.admit_lane(2048).unwrap_err(), PageError::PastTable);
    }

    /// Mirrors `qwen35_cache_test.zig:71` "Qwen retained: snapshot copies all
    /// committed bytes across unequal capacities" over the host byte image:
    /// a 257-row state saved from a 320-row cache restores into a 384-row
    /// cache (its uncommitted rows stay 0xe7), round-trips to the same
    /// snapshot bytes, and mutating a conv byte or a committed logit changes
    /// the saved image (the recurrence and committed-logits mismatches).
    #[test]
    fn snapshot_copies_all_committed_bytes_across_unequal_capacities() {
        let mut source = HostCache::new_contiguous(320);
        for (k, block) in source.blocks.iter_mut().enumerate() {
            match block {
                HostBlock::Delta { recurrence, conv } => {
                    for (i, b) in recurrence.iter_mut().enumerate() {
                        *b = (i * 7 + k * 19) as u8;
                    }
                    for (i, b) in conv.iter_mut().enumerate() {
                        *b = (i * 5 + k * 13) as u8;
                    }
                }
                HostBlock::Attention { keys, values } => {
                    for (i, b) in keys.iter_mut().enumerate() {
                        *b = (i * 7 + k * 19) as u8;
                    }
                    for (i, b) in values.iter_mut().enumerate() {
                        *b = (i * 11 + k * 23) as u8;
                    }
                }
            }
        }
        for (i, b) in source.logits.iter_mut().enumerate() {
            *b = (i * 3 + 1) as u8;
        }
        source.len = 257;
        let saved = crate::snapshot::save_host(&mut source, 257).unwrap();
        assert_eq!(saved.at, 257);
        assert_eq!(saved.bytes.len() as u64, cache_bytes(257));

        let mut restored = HostCache::new_contiguous(384);
        for block in restored.blocks.iter_mut() {
            match block {
                HostBlock::Delta { recurrence, conv } => {
                    recurrence.fill(0xe7);
                    conv.fill(0xe7);
                }
                HostBlock::Attention { keys, values } => {
                    keys.fill(0xe7);
                    values.fill(0xe7);
                }
            }
        }
        restored.logits.fill(0xe7);
        crate::snapshot::restore_host(&mut restored, &saved).unwrap();
        assert_eq!(restored.len, 257);
        // All committed bytes equal the source's, in the restored capacity's
        // attention head stride; uncommitted attention tail rows stay 0xe7.
        let restored_saved = crate::snapshot::save_host(&mut restored, 257).unwrap();
        assert_eq!(restored_saved.bytes, saved.bytes);
        let mut saw_tail = false;
        for block in &restored.blocks {
            if let HostBlock::Attention { keys, .. } = block {
                let start = (config::KV_HEADS - 1) * restored.capacity * config::HEAD_DIM * 2
                    + restored.len * config::HEAD_DIM * 2;
                let end = (config::KV_HEADS - 1) * restored.capacity * config::HEAD_DIM * 2
                    + restored.capacity * config::HEAD_DIM * 2;
                assert!(keys[start..end].iter().all(|&b| b == 0xe7));
                saw_tail = true;
            }
        }
        assert!(saw_tail);
        // A changed conv byte (recurrence mismatch) or committed logit
        // (committed-logits mismatch) changes the saved image.
        if let Some(HostBlock::Delta { conv, .. }) = restored
            .blocks
            .iter_mut()
            .find(|b| matches!(b, HostBlock::Delta { .. }))
        {
            let last = conv.len() - 1;
            conv[last] ^= 1;
        }
        let changed = crate::snapshot::save_host(&mut restored, 257).unwrap();
        assert_ne!(changed.bytes, saved.bytes);
        if let Some(HostBlock::Delta { conv, .. }) = restored
            .blocks
            .iter_mut()
            .find(|b| matches!(b, HostBlock::Delta { .. }))
        {
            let last = conv.len() - 1;
            conv[last] ^= 1;
        }
        let last = restored.logits.len() - 1;
        restored.logits[last] ^= 1;
        let changed = crate::snapshot::save_host(&mut restored, 257).unwrap();
        assert_ne!(changed.bytes, saved.bytes);
    }

    /// Port-added: the host page-serving flow plans and attaches pages,
    /// admits/advances lane caches through `coverRows`, saves and restores
    /// paged snapshots through the shared arena, refuses malformed snapshots
    /// and frees the lane's pages on release (`native/qwen35.zig:118`,
    /// `backend.zig:98`, `:297`, `:308`, `:313`, `snapshot.zig:35-55`).
    #[test]
    fn host_serve_plans_attaches_covers_snapshots_and_releases_lanes() {
        let window = 512u64;
        let room = 8 * GIB;
        let plan = plan_pages_with(room, 2, false, window).unwrap();
        assert_eq!(
            HostServe::open(room, 2, false, window, plan.arena_bytes - 1, 128).err(),
            Some(HostServeError::Attach(PageError::ArenaTooLarge))
        );
        let mut serve = HostServe::open(room, 2, false, window, plan.arena_bytes, 128).unwrap();
        assert_eq!(serve.pool.streams, plan.lanes);
        assert_eq!(serve.arena.len() as u64, plan.arena_bytes);
        assert_eq!(serve.window, window);
        assert_eq!(serve.chunk, 128);
        assert_eq!(
            serve.later_bytes(2),
            crate::cache_arm::later_bytes(2, window as usize, true)
        );
        assert!(serve.idle());
        let lane = serve.admit_lane(512).unwrap();
        assert_eq!(lane, 0);
        assert_eq!(serve.step_rows(lane, 257).unwrap(), ());
        assert_eq!(serve.lanes[0].as_ref().unwrap().len, 257);
        assert_eq!(serve.pool.ids(lane).len(), 2);
        assert!(!serve.idle());
        let snap = serve.save_snap(lane, 257).unwrap();
        assert_eq!(snap.at, 257);
        assert_eq!(snap.bytes.len() as u64, cache_bytes(257));
        assert_eq!(
            serve.save_snap(lane, 256).err(),
            Some(Error::QwenSnapshotPosition)
        );
        let lane1 = serve.admit_lane(512).unwrap();
        assert_eq!(lane1, 1);
        serve.restore_snap(lane1, &snap).unwrap();
        assert_eq!(serve.lanes[1].as_ref().unwrap().len, 257);
        let snap1 = serve.save_snap(lane1, 257).unwrap();
        assert_eq!(snap1.bytes, snap.bytes);
        // A malformed restore leaves a fresh lane untouched.
        serve.release_lane(lane);
        let lane0 = serve.admit_lane(512).unwrap();
        let mut bad = crate::snapshot::Snap {
            at: 257,
            bytes: snap.bytes[..snap.bytes.len() - 1].to_vec(),
        };
        assert_eq!(
            serve.restore_snap(lane0, &bad).err(),
            Some(Error::QwenSnapshotPosition)
        );
        bad.at = 513;
        bad.bytes = snap.bytes.clone();
        assert_eq!(
            serve.restore_snap(lane0, &bad).err(),
            Some(Error::QwenSnapshotPosition)
        );
        assert_eq!(serve.lanes[0].as_ref().unwrap().len, 0);
        // The pool holds only the planned lanes.
        assert_eq!(serve.admit_lane(512).unwrap_err(), PageError::LaneMemory);
        serve.release_lane(lane0);
        serve.release_lane(lane1);
        assert!(serve.idle());
        assert!(serve.pool.taken.iter().all(|t| !t));
    }

    /// Mirrors `qwen35_cache_test.zig:98` "Qwen retained: paged attention
    /// restores head strides, page boundaries and untouched tails" without
    /// Metal: contiguous host cache saved at 257, restored into a shuffled
    /// two-page-table lane over a 0xd7 arena; lane 0's pages and every row
    /// past 257 stay untouched, saved bytes round-trip, and restoring into a
    /// 400-row contiguous cache equals the source state.
    #[test]
    fn paged_attention_restores_head_strides_page_boundaries_and_untouched_tails() {
        let mut source = HostCache::new_contiguous(300);
        let mut seed = 0u32;
        for (k, block) in source.blocks.iter_mut().enumerate() {
            match block {
                HostBlock::Delta { recurrence, conv } => {
                    for (i, b) in recurrence.iter_mut().enumerate() {
                        *b = (i * 11 + k * 23) as u8;
                    }
                    for (i, b) in conv.iter_mut().enumerate() {
                        *b = (i * 7 + k * 19) as u8;
                    }
                }
                HostBlock::Attention { keys, values } => {
                    for (i, b) in keys.iter_mut().enumerate() {
                        *b = (i * 11 + k * 23) as u8;
                    }
                    for (i, b) in values.iter_mut().enumerate() {
                        *b = (i * 13 + k * 29) as u8;
                    }
                }
            }
        }
        for (i, b) in source.logits.iter_mut().enumerate() {
            seed = seed.wrapping_add((i * 5 + 1) as u32);
            *b = seed as u8;
        }
        source.len = 257;
        let saved = save_host(&mut source, 257).unwrap();
        assert_eq!(saved.len() as u64, cache_bytes(257));
        let source_snapshot = snapshot::bytes(257);
        assert_eq!(source_snapshot as usize, saved.len());

        let layout = state::paged_layout();
        let mut paged_pages = Pages::init(layout, 2, 4, 512).unwrap();
        let arena = vec![0xd7u8; 4 * layout.page_bytes() as usize];
        paged_pages.admit(0, 2).unwrap();
        paged_pages.cover(0, 256).unwrap();
        paged_pages.admit(1, 2).unwrap();
        paged_pages.cover(1, 512).unwrap();
        assert_eq!(paged_pages.ids(0).len(), 1);
        assert_eq!(paged_pages.ids(1).len(), 2);
        // swap the two page ids on lane 1 and write the table, as upstream
        {
            let lease = &mut paged_pages.leases[1];
            lease.ids.swap(0, 1);
            let id0 = lease.ids[0];
            let id1 = lease.ids[1];
            paged_pages.tables.set(1, 0, id0);
            paged_pages.tables.set(1, 1, id1);
        }
        let lane0_first = paged_pages.ids(0)[0] as usize;
        let page_bytes = layout.page_bytes() as usize;
        let mut paged = HostCache::new_paged(512, paged_pages, 1, arena.clone());
        let mut image = saved.clone();
        restore_host(&mut paged, 257, &mut image).unwrap();
        // lane 0's page (the unassigned one) is stale 0xd7.
        let other = &paged.arena[lane0_first * page_bytes..][..page_bytes];
        assert!(other.iter().all(|&b| b == 0xd7));

        let mut layer = 0usize;
        for block in &source.blocks {
            if let HostBlock::Attention { keys, values } = block {
                for (value_index, buffer) in [keys, values].into_iter().enumerate() {
                    for head in 0..config::KV_HEADS {
                        for r in 0..512usize {
                            let page_id =
                                paged.paged.as_ref().unwrap().pages.ids(1)[r / PAGE_TOKENS];
                            let offset = paged_attention_offset(
                                page_id,
                                layout.page_bytes(),
                                layer,
                                value_index == 1,
                                head,
                                r,
                            );
                            let got = &paged.arena[offset..offset + config::HEAD_DIM * 2];
                            if r < source.len {
                                let at = (head * source.capacity + r) * config::HEAD_DIM * 2;
                                let expected = &buffer[at..at + config::HEAD_DIM * 2];
                                assert_eq!(expected, got, "row {r} head {head}");
                            } else {
                                assert!(got.iter().all(|&b| b == 0xd7), "tail row {r}");
                            }
                        }
                    }
                }
                layer += 1;
            }
        }
        // save from the paged cache matches the contiguous saved bytes.
        let copied = save_host(&mut paged, 257).unwrap();
        assert_eq!(saved, copied);
        let mut contiguous = HostCache::new_contiguous(400);
        let mut copied_image = copied.clone();
        restore_host(&mut contiguous, 257, &mut copied_image).unwrap();
        assert_eq!(contiguous.len, source.len);
        assert_eq!(contiguous.logits, source.logits);
        for (a, b) in contiguous.blocks.iter().zip(&source.blocks) {
            match (a, b) {
                (
                    HostBlock::Delta {
                        recurrence: ar,
                        conv: ac,
                    },
                    HostBlock::Delta {
                        recurrence: br,
                        conv: bc,
                    },
                ) => {
                    assert_eq!(ar, br);
                    assert_eq!(ac, bc);
                }
                (
                    HostBlock::Attention {
                        keys: ak,
                        values: av,
                    },
                    HostBlock::Attention {
                        keys: bk,
                        values: bv,
                    },
                ) => {
                    for head in 0..config::KV_HEADS {
                        let a_at = (head * contiguous.capacity) * config::HEAD_DIM * 2;
                        let b_at = (head * source.capacity) * config::HEAD_DIM * 2;
                        let n = source.len * config::HEAD_DIM * 2;
                        assert_eq!(&ak[a_at..a_at + n], &bk[b_at..b_at + n]);
                        assert_eq!(&av[a_at..a_at + n], &bv[b_at..b_at + n]);
                    }
                }
                _ => panic!("block kinds differ"),
            }
        }
        // malformed positions and lengths refuse before changing the cache
        let mut short = HostCache::new_contiguous(2);
        let mut img = saved.clone();
        assert_eq!(
            restore_host(&mut short, 257, &mut img),
            Err(Error::QwenSnapshotPosition)
        );
        let mut bad_len = saved.clone();
        bad_len.pop();
        let mut target = HostCache::new_contiguous(5);
        assert_eq!(
            restore_host(&mut target, 3, &mut bad_len),
            Err(Error::QwenSnapshotPosition)
        );
        assert_eq!(target.len, 0);
        // source must stand at `at`
        assert_eq!(
            save_host(&mut source, 256).unwrap_err(),
            Error::QwenSnapshotPosition
        );
    }

    /// Port-added: the CLI/host paged serve configuration mirrors
    /// `native/qwen35.zig:118-135 planPages`'s room arithmetic and cache arm
    /// (`:184-196`) without allocating device or host arena bytes; its plan
    /// agrees with `HostServe::open`'s planned/attached pool.
    #[test]
    fn host_paged_room_and_config_match_plan_pages_and_the_cache_arm() {
        let gib = 1u64 << 30;
        let total = 64 * gib;
        let default = total / 100 * tensorfold_qwen27::cache_fit::SHARE_PERCENT;
        let max_ws = 48 * gib;
        assert_eq!(
            host_plan_room(Some(total), Some(8 * gib), None, max_ws),
            default.min(max_ws).saturating_sub(8 * gib)
        );
        assert_eq!(
            host_plan_room(Some(total), Some(8 * gib), Some(30 * gib), max_ws),
            default.min(max_ws).saturating_sub(30 * gib)
        );
        assert_eq!(host_plan_room(None, Some(8 * gib), None, max_ws), 0);
        assert_eq!(host_plan_room(Some(0), Some(8 * gib), None, max_ws), 0);
        assert_eq!(
            host_plan_room(Some(16 * gib), Some(20 * gib), None, max_ws),
            0
        );

        let window = 512u64;
        let room = 8 * gib;
        let config = host_paged_config(
            room,
            2,
            false,
            window,
            128,
            total,
            4 * gib,
            Some(4.0),
            false,
        )
        .unwrap();
        let expected = plan_pages_with(room, 2, false, window).unwrap();
        assert_eq!(config.plan, expected);
        assert_eq!(
            config.later,
            crate::cache_arm::later_bytes(expected.lanes, window as usize, true)
        );
        assert_eq!(
            config.later,
            u64::from(expected.lanes) * state::paged_fixed_bytes()
        );
        let arm = config.cache_arm.expect("explicit arm");
        assert_eq!(arm.plan.budget_bytes, 4 * gib);
        assert_eq!(arm.rules.grid, 128);
        assert_eq!(arm.rules.chunk, 128);
        assert!(arm.rules.warm_usable);

        // Without --prompt-cache-gib the plan still carries the paged layout,
        // but no store arm attaches (`qwen35.zig:184-196`).
        let no_arm =
            host_paged_config(room, 2, false, window, 128, total, 4 * gib, None, false).unwrap();
        assert!(no_arm.cache_arm.is_none());
        assert_eq!(no_arm.plan, expected);

        // A budget past the 70% cap propagates the cache arm's refusal.
        let refused = host_paged_config(
            room,
            2,
            false,
            window,
            128,
            total,
            4 * gib,
            Some(60.0),
            false,
        )
        .expect_err("past cap");
        assert!(matches!(refused, HostPagedConfigError::Cache(_)));
        assert!(refused.to_string().contains("--prompt-cache-gib 60"));

        // The config's plan equals a HostServe opening the same page pool.
        let serve = HostServe::open(room, 2, false, window, u64::MAX, 128).unwrap();
        assert_eq!(serve.pool.streams, config.plan.lanes);
        assert_eq!(serve.pool.arena_bytes, config.plan.arena_bytes);
        assert_eq!(serve.pool.tables_bytes, config.plan.tables_bytes);
        assert_eq!(serve.later_bytes(serve.pool.streams), config.later);
    }
}

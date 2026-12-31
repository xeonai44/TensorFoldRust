//! LFM2.5-24B-A2B's kept states on CUDA: host copy planning, page runs and
//! the keeps' stream ordering.
//!
//! Port of the host planning of `zig/src/families/lfm2_moe/cuda_snap.zig`
//! (188 lines), `zig/src/families/liquid/cuda_snap.zig` (`page`, `Side`,
//! `Pages`, `pageRuns`, `States(mdl).{bytes, each, save, restore, drop}`) and
//! the fence walk in `zig/src/families/lfm2_moe/cuda_backend.zig:36`. Device
//! buffers, CUDA driver calls and the async copies themselves need a driver
//! and are replaced by [`Queue`] recording of the same stream/event order.
//!
//! Labelled adaptations:
//! - `mdl.Model` is the host subset the kept-state walk reads (`context`,
//!   `slots`, `arena`, `states`, `ids`, `caps`, `perSlot`, `fixed`); the
//!   device model allocations, kernels and forward stay unported.
//! - The CUDA `Driver`/`Stream`/`Event` handles become opaque stream/event ids
//!   in [`Queue`] and [`Side`]; `Leased` copies log their source and
//!   destination addresses instead of calling `cuMemcpyDtoDAsync_v2`.
//! - `Pages` replaces `core.kv_pool.Pool` + `cuda.DeviceBuffer` with an owned
//!   free-page list and an optional arena base address; leases are owned
//!   [`Lease`] vectors and `drop` returns them explicitly.

/// A snapshot page: the unit the prompt-cache budget is cut into.
///
/// Upstream: `liquid/cuda_snap.zig:8  pub const page: usize = 2 << 20`.
pub const PAGE: usize = 2 << 20;
/// Positions a KV page holds (`cuda_kernels.zig`'s `page`).
pub const ROWS_PAGE: usize = 512;
/// Rows a prompt chunk takes.
pub const PROMPT_ROWS: usize = 1024;
/// Rows a round of windows takes over every stream.
pub const ROUND_ROWS: usize = 128;
/// Conv layers (every layer that is not attention).
pub const CONV_LAYERS: usize = 30;
/// Attention layers of the admitted geometry.
pub const ATTENTION_LAYERS: usize = crate::config::LAYERS - CONV_LAYERS;
/// The layers whose keys and values live in pages.
pub const PAGED_LAYERS: usize = ATTENTION_LAYERS;
/// Elements a KV row holds (8 heads of 64).
pub const KV_WIDTH: usize = crate::config::KV_HEADS * crate::config::HEAD_DIM;
/// Elements a page holds over every attention layer's keys and values.
pub const PAGE_ELEMS: usize = PAGED_LAYERS * 2 * ROWS_PAGE * KV_WIDTH;
/// Bytes of one snapshot page of slots.
pub const PAGE_BYTES: usize = PAGE_ELEMS * 2;
/// Bytes of one KV row.
pub const ROW_BYTES: usize = KV_WIDTH * 2;
/// Elements a slot's conv states hold: two bx rows per conv layer.
pub const SLOT_ELEMS: usize = CONV_LAYERS * 2 * crate::config::HIDDEN;
/// Bytes of a slot's conv states.
pub const SLOT_BYTES: usize = SLOT_ELEMS * 2;
/// Bytes a stream's fixed part takes: its conv states.
///
/// Upstream: `cuda_model.zig:86  pub const fixed_bytes = slot_elems * 2`.
pub const FIXED_BYTES: usize = SLOT_BYTES;

/// Why a kept-state host plan was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    PastPages,
    NotAtMark,
    NoSnapshotRoom,
    PastContext,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::PastPages => "PastPages",
            Error::NotAtMark => "NotAtMark",
            Error::NoSnapshotRoom => "NoSnapshotRoom",
            Error::PastContext => "PastContext",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The host subset of the CUDA model the kept-state walk reads.
///
/// Upstream: `cuda_model.zig`'s `Model` fields `context`, `slots`, `arena`,
/// `states`, `ids`, `caps`, `perSlot` and `fixed`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    pub context: usize,
    pub slots: usize,
    pub arena: u64,
    pub states: u64,
    pub ids: Vec<u32>,
    pub caps: Vec<usize>,
}

impl Model {
    /// Pages a slot holds.
    ///
    /// Upstream: `cuda_model.zig:81  pub fn perSlot`.
    #[must_use]
    pub fn per_slot(&self) -> usize {
        self.context / ROWS_PAGE
    }

    /// A slot's regions outside its pages: its conv states.
    ///
    /// Upstream: `cuda_model.zig:88  pub fn fixed`.
    #[must_use]
    pub fn fixed(&self, slot: usize, i: usize) -> Option<(u64, usize)> {
        if i == 0 {
            Some((self.states + (slot * SLOT_BYTES) as u64, SLOT_BYTES))
        } else {
            None
        }
    }

    /// Slot `slot`'s page-table row.
    #[must_use]
    pub fn ids_of(&self, slot: usize) -> &[u32] {
        &self.ids[slot * self.per_slot()..]
    }
}

/// One copy run: device address, snapshot offset, byte length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub dev: u64,
    pub off: usize,
    pub len: usize,
}

/// Bytes a state at `at` holds: whole snapshot pages.
///
/// Upstream: `liquid/cuda_snap.zig:134  pub fn bytes`.
#[must_use]
pub fn bytes(at: usize) -> u64 {
    let n = FIXED_BYTES + at * (PAGE_BYTES / ROWS_PAGE);
    (n.div_ceil(PAGE) * PAGE) as u64
}

/// `slot`'s state at `at`: fixed regions (the first from `tap` if set), a
/// copy per run of consecutive whole pages, then the partial page's rows
/// (keys at block `2a`, values at `2a + 1` for each paged layer `a`).
///
/// Upstream: `liquid/cuda_snap.zig:140  pub fn each`.
///
/// # Errors
/// [`Error::PastPages`] when `at` exceeds the slot's page coverage.
pub fn each(m: &Model, slot: usize, at: usize, tap: Option<u64>) -> Result<Vec<Run>, Error> {
    if at > m.caps[slot] {
        return Err(Error::PastPages);
    }
    let mut runs = Vec::new();
    let mut off: usize = 0;
    let mut i: usize = 0;
    while let Some((addr, len)) = m.fixed(slot, i) {
        let dev = if i == 0 { tap.unwrap_or(addr) } else { addr };
        runs.push(Run { dev, off, len });
        off += len;
        i += 1;
    }
    let ids = m.ids_of(slot);
    let whole = at / ROWS_PAGE;
    let mut q: usize = 0;
    while q < whole {
        let mut n: usize = 1;
        while q + n < whole && ids[q + n] == ids[q] + n as u32 {
            n += 1;
        }
        runs.push(Run {
            dev: m.arena + u64::from(ids[q]) * PAGE_BYTES as u64,
            off,
            len: n * PAGE_BYTES,
        });
        off += n * PAGE_BYTES;
        q += n;
    }
    let rows = at % ROWS_PAGE;
    if rows == 0 {
        return Ok(runs);
    }
    let last = m.arena + u64::from(ids[whole]) * PAGE_BYTES as u64;
    for l in 0..2 * PAGED_LAYERS {
        let len = rows * ROW_BYTES;
        runs.push(Run {
            dev: last + (l * ROWS_PAGE * ROW_BYTES) as u64,
            off,
            len,
        });
        off += len;
    }
    Ok(runs)
}

/// One region of bytes over a state's snapshot pages: the arena offset of
/// its first page (plus the starting offset inside it), the snapshot offset
/// already done, and its length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRun {
    pub held: u64,
    pub done: usize,
    pub len: usize,
}

/// Region bytes `[off, off + len)` over a state's pages, split where page ids
/// jump (a run of consecutive ids is one copy).
///
/// Upstream: `liquid/cuda_snap.zig:97  fn pageRuns`.
#[must_use]
pub fn page_runs(ids: &[u32], off: usize, len: usize) -> Vec<PageRun> {
    let mut out = Vec::new();
    let mut done: usize = 0;
    while done < len {
        let at = off + done;
        let mut q = at / PAGE;
        let mut n = (len - done).min(PAGE - at % PAGE);
        while done + n < len && ids[q + 1] == ids[q] + 1 {
            q += 1;
            n = (len - done).min(n + PAGE);
        }
        out.push(PageRun {
            held: u64::from(ids[at / PAGE]) * PAGE as u64 + (at % PAGE) as u64,
            done,
            len: n,
        });
        done += n;
    }
    out
}

/// What queued an operation on a CUDA stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    Copy,
    Record,
    Wait,
    Sample,
}

/// One driver call in queue order: its kind, stream, event (records/waits)
/// and, for copies, source/destination addresses and length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Op {
    pub kind: OpKind,
    pub stream: usize,
    pub event: usize,
    pub src: u64,
    pub dst: u64,
    pub len: usize,
}

/// A fake driver's queue log: which stream each copy, record and wait went
/// to, and the sampler's mark.
///
/// Upstream: `cuda_snap.zig:96  const Order`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Queue {
    pub ops: Vec<Op>,
}

impl Queue {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.ops.clear();
    }

    /// `cuEventRecord(ev, st)`.
    pub fn record(&mut self, stream: usize, event: usize) {
        self.ops.push(Op {
            kind: OpKind::Record,
            stream,
            event,
            src: 0,
            dst: 0,
            len: 0,
        });
    }

    /// `cuStreamWaitEvent(st, ev)`.
    pub fn wait(&mut self, stream: usize, event: usize) {
        self.ops.push(Op {
            kind: OpKind::Wait,
            stream,
            event,
            src: 0,
            dst: 0,
            len: 0,
        });
    }

    /// The sampler's mark between a keep and a restore.
    pub fn sample(&mut self, stream: usize) {
        self.ops.push(Op {
            kind: OpKind::Sample,
            stream,
            event: 0,
            src: 0,
            dst: 0,
            len: 0,
        });
    }

    /// One `cuMemcpyDtoDAsync_v2(dst, src, len, stream)`.
    pub fn copy(&mut self, stream: usize, src: u64, dst: u64, len: usize) {
        self.ops.push(Op {
            kind: OpKind::Copy,
            stream,
            event: 0,
            src,
            dst,
            len,
        });
    }

    /// Whether the first token waits for a keep: before the sampler, `main`
    /// has a copy or waits for `done`.
    ///
    /// Upstream: `cuda_snap.zig:123  fn firstWaits`.
    #[must_use]
    pub fn first_waits(&self, main: usize, done: usize) -> bool {
        for op in &self.ops {
            if op.kind == OpKind::Sample {
                return false;
            }
            if op.stream == main
                && (op.kind == OpKind::Copy || (op.kind == OpKind::Wait && op.event == done))
            {
                return true;
            }
        }
        true
    }

    /// Whether a restore's copies on `main` (after the sampler) come after
    /// `main` waited for every keep's `done`.
    ///
    /// Upstream: `cuda_snap.zig:132  fn restoreWaits`.
    #[must_use]
    pub fn restore_waits(&self, main: usize, done: usize) -> bool {
        let mut last_done: Option<usize> = None;
        let mut waited: Option<usize> = None;
        let mut sampled = false;
        for (i, op) in self.ops.iter().enumerate() {
            match op.kind {
                OpKind::Sample => sampled = true,
                OpKind::Record => {
                    if op.event == done {
                        last_done = Some(i);
                    }
                }
                OpKind::Wait => {
                    if op.stream == main && op.event == done {
                        waited = Some(i);
                    }
                }
                OpKind::Copy => {
                    if sampled && op.stream == main {
                        return match last_done {
                            Some(d) => waited.is_some_and(|w| w > d),
                            None => true,
                        };
                    }
                }
            }
        }
        true
    }

    /// Every keep copy on the keeps' stream comes after it waited for `ready`,
    /// recorded on `main`.
    ///
    /// Upstream: `cuda_snap.zig:147  fn keepAfterPass`.
    #[must_use]
    pub fn keep_after_pass(&self, side: usize, ready: usize) -> bool {
        let mut armed = false;
        for op in &self.ops {
            if op.kind == OpKind::Wait && op.stream == side && op.event == ready {
                armed = true;
            } else if op.kind == OpKind::Copy && op.stream == side && !armed {
                return false;
            }
        }
        true
    }
}

/// The keeps' own stream: copies start after the prompt pass (`ready`);
/// `main` waits (`done`) before its next write.
///
/// Upstream: `liquid/cuda_snap.zig:11  pub const Side`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Side {
    pub stream: usize,
    pub ready: usize,
    pub done: usize,
    /// Copies queued that the prompt stream has not waited for yet.
    pub pending: bool,
}

impl Side {
    /// Before a keep's copies: they start after everything queued on `main`
    /// so far.
    ///
    /// Upstream: `liquid/cuda_snap.zig:32  fn begin`.
    pub fn begin(&mut self, q: &mut Queue, main: usize) {
        q.record(main, self.ready);
        q.wait(self.stream, self.ready);
    }

    /// After a keep's copies (or some of them): `done` marks them.
    ///
    /// Upstream: `liquid/cuda_snap.zig:38  fn end`.
    pub fn end(&mut self, q: &mut Queue) {
        q.record(self.stream, self.done);
        self.pending = true;
    }

    /// Before `main` writes what a keep reads or reads what it wrote: wait on
    /// the device for the keeps queued so far. Returns whether it waited.
    ///
    /// Upstream: `liquid/cuda_snap.zig:47  pub fn fence`.
    pub fn fence(&mut self, q: &mut Queue, main: usize) -> bool {
        if !self.pending {
            return false;
        }
        q.wait(main, self.done);
        self.pending = false;
        true
    }
}

/// One copy between a slot's region at `dev` and a lease's pages.
///
/// Upstream: `liquid/cuda_snap.zig:118  const Leased`.
#[derive(Clone, Copy, Debug)]
pub struct Leased<'a> {
    pub stream: usize,
    pub arena: u64,
    pub ids: &'a [u32],
    pub out: bool,
}

/// Queue the page-run copies for bytes `[off, off + len)` between `dev` and
/// the lease's pages (snapshot out, restore in).
///
/// Upstream: `liquid/cuda_snap.zig:120  pub fn copy`.
pub fn copy(q: &mut Queue, leased: &Leased<'_>, dev: u64, off: usize, len: usize) {
    for r in page_runs(leased.ids, off, len) {
        let base = leased.arena + r.held;
        let target = dev + r.done as u64;
        let (src, dst) = if leased.out {
            (target, base)
        } else {
            (base, target)
        };
        q.copy(leased.stream, src, dst, r.len);
    }
}

/// A state's leased snapshot pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lease {
    pub ids: Vec<u32>,
}

/// A kept state: its position and the snapshot pages that hold it, in order.
///
/// Upstream: `liquid/cuda_snap.zig:128  pub const Saved`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Saved {
    pub at: u32,
    pub lease: Lease,
}

/// The budget's pages, their free list, optional arena base and the keeps'
/// stream.
///
/// Upstream: `liquid/cuda_snap.zig:55  pub const Pages`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pages {
    pub free: Vec<u32>,
    pub arena: Option<u64>,
    pub side: Option<Side>,
}

impl Pages {
    /// `total` free pages over an optional arena base address.
    #[must_use]
    pub fn new(total: usize, arena: Option<u64>) -> Self {
        let mut free: Vec<u32> = (0..total as u32).collect();
        free.reverse();
        Pages {
            free,
            arena,
            side: None,
        }
    }

    /// Pages no state holds.
    #[must_use]
    pub fn available(&self) -> usize {
        self.free.len()
    }

    /// Bytes of pages no state holds.
    ///
    /// Upstream: `liquid/cuda_snap.zig:82  pub fn spare`.
    #[must_use]
    pub fn spare(&self) -> u64 {
        (self.free.len() * PAGE) as u64
    }

    /// Take `n` pages, or [`Error::NoSnapshotRoom`] when zero, past the free
    /// pages, or without an arena.
    ///
    /// Upstream: `liquid/cuda_snap.zig:86  pub fn take`.
    ///
    /// # Errors
    /// [`Error::NoSnapshotRoom`] when the lease cannot be served.
    pub fn take(&mut self, n: usize) -> Result<Lease, Error> {
        if n == 0 || n > self.free.len() || self.arena.is_none() {
            return Err(Error::NoSnapshotRoom);
        }
        let ids: Vec<u32> = self.free.split_off(self.free.len() - n);
        Ok(Lease { ids })
    }

    /// Give a lease's pages back.
    ///
    /// Upstream: `core/kv_pool.zig  Pool.finish` (the pages return to the free
    /// list).
    pub fn finish(&mut self, lease: Lease) {
        self.free.extend(lease.ids);
    }

    /// Before `main` writes a slot's caches or reads snapshot pages: the keeps
    /// queued so far land first. Returns whether it waited.
    ///
    /// Upstream: `liquid/cuda_snap.zig:77  pub fn fence`.
    pub fn fence(&mut self, q: &mut Queue, main: usize) -> bool {
        match self.side.as_mut() {
            Some(side) => side.fence(q, main),
            None => false,
        }
    }
}

/// `slot`'s state at `at` (the first fixed region from `tap` if set) copied on
/// the keeps' stream, after `main`.
///
/// Upstream: `liquid/cuda_snap.zig:168  pub fn save`.
///
/// # Errors
/// `NotAtMark` when `at` is zero or past the context; `NoSnapshotRoom` when
/// there is no keeps' side or enough pages; [`Error::PastPages`] from `each`.
pub fn save(
    p: &mut Pages,
    m: &Model,
    q: &mut Queue,
    main: usize,
    slot: usize,
    at: u32,
    tap: Option<u64>,
) -> Result<Saved, Error> {
    if at == 0 || at as usize > m.context {
        return Err(Error::NotAtMark);
    }
    let mut side = p.side.ok_or(Error::NoSnapshotRoom)?;
    let pages = (bytes(at as usize) / PAGE as u64) as usize;
    let lease = p.take(pages)?;
    side.begin(q, main);
    let mut result = Ok(());
    {
        let arena = p.arena.ok_or(Error::NoSnapshotRoom)?;
        let leased = Leased {
            stream: side.stream,
            arena,
            ids: &lease.ids,
            out: true,
        };
        match each(m, slot, at as usize, tap) {
            Ok(runs) => {
                for r in runs {
                    copy(q, &leased, r.dev, r.off, r.len);
                }
            }
            Err(e) => result = Err(e),
        }
    }
    side.end(q);
    p.side = Some(side);
    if let Err(e) = result {
        p.finish(lease);
        return Err(e);
    }
    Ok(Saved { at, lease })
}

/// `slot`'s pages and fixed regions made to hold `k`'s state, on `main` after
/// the keeps, before the next chunk.
///
/// Upstream: `liquid/cuda_snap.zig:182  pub fn restore`.
///
/// # Errors
/// `PastContext` when the state is past the model's context;
/// `NoSnapshotRoom` without an arena; [`Error::PastPages`] from `each`.
pub fn restore(
    p: &mut Pages,
    m: &Model,
    q: &mut Queue,
    main: usize,
    slot: usize,
    k: &Saved,
) -> Result<(), Error> {
    if k.at as usize > m.context {
        return Err(Error::PastContext);
    }
    p.fence(q, main);
    let arena = p.arena.ok_or(Error::NoSnapshotRoom)?;
    let leased = Leased {
        stream: main,
        arena,
        ids: &k.lease.ids,
        out: false,
    };
    for r in each(m, slot, k.at as usize, None)? {
        copy(q, &leased, r.dev, r.off, r.len);
    }
    Ok(())
}

/// Give a state's pages back: a later keep writes them after what `main`
/// queued before it (a restore's reads).
///
/// Upstream: `liquid/cuda_snap.zig:189  pub fn drop`.
pub fn drop(p: &mut Pages, k: Saved) {
    p.finish(k.lease);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    const MAIN: usize = 1;
    const SIDE_STREAM: usize = 2;
    const READY: usize = 3;
    const DONE: usize = 4;

    fn fake(ids: Vec<u32>, caps: Vec<usize>) -> Model {
        Model {
            context: 4 * ROWS_PAGE,
            slots: caps.len(),
            arena: 1 << 40,
            states: 1 << 36,
            ids,
            caps,
        }
    }

    fn side_pages(total: usize) -> Pages {
        let mut p = Pages::new(total, Some(1 << 44));
        p.side = Some(Side {
            stream: SIDE_STREAM,
            ready: READY,
            done: DONE,
            pending: false,
        });
        p
    }

    /// Upstream: `liquid/cuda_snap.zig:205  test "a region over snapshot pages: one copy a run of consecutive ids, split where the ids jump"`.
    #[test]
    fn a_region_over_snapshot_pages_one_copy_a_run_of_consecutive_ids_split_where_the_ids_jump() {
        let ids = [4u32, 5, 9, 10, 11, 2];
        let out = page_runs(&ids, PAGE / 2, 4 * PAGE + PAGE / 2 + 10);
        assert_eq!(out.len(), 3);
        assert_eq!(
            out[0],
            PageRun {
                held: 4 * PAGE as u64 + (PAGE / 2) as u64,
                done: 0,
                len: PAGE + PAGE / 2,
            }
        );
        assert_eq!(
            out[1],
            PageRun {
                held: 9 * PAGE as u64,
                done: PAGE + PAGE / 2,
                len: 3 * PAGE,
            }
        );
        assert_eq!(
            out[2],
            PageRun {
                held: 2 * PAGE as u64,
                done: 4 * PAGE + PAGE / 2,
                len: 10,
            }
        );
        let inside = page_runs(&ids, 3 * PAGE + 7, 100);
        assert_eq!(
            inside[0],
            PageRun {
                held: 10 * PAGE as u64 + 7,
                done: 0,
                len: 100,
            }
        );
    }

    /// Upstream: `cuda_snap.zig:40  test "a state: the conv states, consecutive whole pages as one copy, the last page's rows a layer's K and V"`.
    #[test]
    fn a_state_the_conv_states_consecutive_whole_pages_as_one_copy_the_last_pages_rows_a_layers_k_and_v()
     {
        let ids = vec![0u32, 0, 0, 0, 7, 8, 3, 9];
        let caps = vec![0usize, 4 * ROWS_PAGE];
        let m = fake(ids, caps);
        let at = 3 * ROWS_PAGE + 100;
        let runs = each(&m, 1, at, None).expect("within the slot's pages");
        assert_eq!(runs.len(), 1 + 2 + 20);
        assert_eq!(
            runs[0],
            Run {
                dev: (1 << 36) + SLOT_BYTES as u64,
                off: 0,
                len: SLOT_BYTES,
            }
        );
        assert_eq!(
            runs[1],
            Run {
                dev: (1 << 40) + 7 * PAGE_BYTES as u64,
                off: SLOT_BYTES,
                len: 2 * PAGE_BYTES,
            }
        );
        assert_eq!(
            runs[2],
            Run {
                dev: (1 << 40) + 3 * PAGE_BYTES as u64,
                off: SLOT_BYTES + 2 * PAGE_BYTES,
                len: PAGE_BYTES,
            }
        );
        let v9 = (1 << 40) + 9 * PAGE_BYTES as u64 + (ROWS_PAGE * ROW_BYTES) as u64;
        assert_eq!(
            runs[4],
            Run {
                dev: v9,
                off: SLOT_BYTES + 3 * PAGE_BYTES + 100 * ROW_BYTES,
                len: 100 * ROW_BYTES,
            }
        );
        let total: usize = runs.iter().map(|r| r.len).sum();
        assert_eq!(total, SLOT_BYTES + at * 20 * 1024);
        assert_eq!((total.div_ceil(PAGE) * PAGE) as u64, bytes(at));
    }

    /// Upstream: `cuda_snap.zig:61  test "a state on whole pages has no partial copies; one past a slot's pages is refused"`.
    #[test]
    fn a_state_on_whole_pages_has_no_partial_copies_one_past_a_slots_pages_is_refused() {
        let m = fake(vec![4, 5, 6, 7], vec![2 * ROWS_PAGE]);
        let runs = each(&m, 0, 2 * ROWS_PAGE, None).expect("exact pages");
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[1].len, 2 * PAGE_BYTES);
        assert_eq!(each(&m, 0, 2 * ROWS_PAGE + 1, None), Err(Error::PastPages));
    }

    /// Upstream: `cuda_snap.zig:144  test "a keep's copies run beside the first token's draw, after the prompt pass, and a restore waits for them"`.
    #[test]
    fn a_keeps_copies_run_beside_the_first_tokens_draw_after_the_prompt_pass_and_a_restore_waits_for_them()
     {
        let m = fake(vec![4, 5, 6, 7], vec![2 * ROWS_PAGE]);
        let mut pages = side_pages(16);
        let mut q = Queue::new();
        // the real order: keep, the sampler, then a restore
        let k = save(
            &mut pages,
            &m,
            &mut q,
            MAIN,
            0,
            (ROWS_PAGE + 7) as u32,
            None,
        )
        .expect("a keep fits");
        q.sample(MAIN);
        restore(&mut pages, &m, &mut q, MAIN, 0, &k).expect("a restore fits");
        assert!(!q.first_waits(MAIN, DONE));
        assert!(q.restore_waits(MAIN, DONE));
        assert!(q.keep_after_pass(SIDE_STREAM, READY));
        assert!(!pages.side.expect("a side").pending);
        drop(&mut pages, k);

        // planted: the copies back on `main` ahead of the sampler (as before
        // this change); the check must see the wait
        q.clear();
        let lease = pages
            .take((bytes(ROWS_PAGE + 7) / PAGE as u64) as usize)
            .expect("a lease fits");
        {
            let leased = Leased {
                stream: MAIN,
                arena: 1 << 44,
                ids: &lease.ids,
                out: true,
            };
            for r in each(&m, 0, ROWS_PAGE + 7, None).expect("runs") {
                copy(&mut q, &leased, r.dev, r.off, r.len);
            }
        }
        q.sample(MAIN);
        assert!(q.first_waits(MAIN, DONE));

        // planted: a restore without the fence reads the pages while the
        // keeps' copies may still run
        q.clear();
        let k2 = save(
            &mut pages,
            &m,
            &mut q,
            MAIN,
            0,
            (ROWS_PAGE + 7) as u32,
            None,
        )
        .expect("a second keep fits");
        q.sample(MAIN);
        {
            let leased = Leased {
                stream: MAIN,
                arena: 1 << 44,
                ids: &k2.lease.ids,
                out: false,
            };
            for r in each(&m, 0, k2.at as usize, None).expect("runs") {
                copy(&mut q, &leased, r.dev, r.off, r.len);
            }
        }
        assert!(!q.restore_waits(MAIN, DONE));
        if let Some(side) = pages.side.as_mut() {
            side.pending = false;
        }
        drop(&mut pages, k2);

        // planted: the copies on the keeps' stream before it waited for the
        // prompt pass
        q.clear();
        {
            let leased = Leased {
                stream: SIDE_STREAM,
                arena: 1 << 44,
                ids: &lease.ids,
                out: true,
            };
            for r in each(&m, 0, ROWS_PAGE + 7, None).expect("runs") {
                copy(&mut q, &leased, r.dev, r.off, r.len);
            }
        }
        assert!(!q.keep_after_pass(SIDE_STREAM, READY));
        pages.finish(lease);
    }

    /// Upstream: `cuda_backend.zig:36  test "fenced: the prompt stream waits for the keeps' done once a keep is queued, and not again until the next"`.
    #[test]
    fn fenced_the_prompt_stream_waits_for_the_keeps_done_once_a_keep_is_queued_and_not_again_until_the_next()
     {
        let mut q = Queue::new();
        // no prompt cache: nothing to wait for
        let mut no_snaps = Pages::new(1, None);
        assert!(!no_snaps.fence(&mut q, MAIN));
        assert!(q.ops.is_empty());
        // a queued keep: one wait on main for done, then nothing queued since
        let mut pages = Pages::new(1, None);
        pages.side = Some(Side {
            stream: SIDE_STREAM,
            ready: READY,
            done: DONE,
            pending: true,
        });
        assert!(pages.fence(&mut q, MAIN));
        assert_eq!(q.ops.len(), 1);
        assert_eq!(
            q.ops[0],
            Op {
                kind: OpKind::Wait,
                stream: MAIN,
                event: DONE,
                src: 0,
                dst: 0,
                len: 0,
            }
        );
        assert!(!pages.fence(&mut q, MAIN));
        assert_eq!(q.ops.len(), 1);
    }

    /// Port-added: the host constants match the admitted geometry
    /// (`lm2_moe` 30 conv + 10 attention layers, 10 MiB pages, 20 KiB rows).
    #[test]
    fn port_added_host_geometry_matches_the_admitted_schedule() {
        assert_eq!(CONV_LAYERS, 30);
        assert_eq!(ATTENTION_LAYERS, 10);
        assert_eq!(PAGED_LAYERS, 10);
        assert_eq!(KV_WIDTH, 512);
        assert_eq!(PAGE_ELEMS * 2, 10 << 20);
        assert_eq!(ROW_BYTES, 1024);
        assert_eq!(SLOT_ELEMS * 2, 30 * 2 * config::HIDDEN * 2);
        assert_eq!(FIXED_BYTES, SLOT_BYTES);
        assert_eq!(PAGE_BYTES / ROWS_PAGE, 20 * 1024);
    }

    /// Port-added: `save` refuses the mark bounds, missing side/arena, past
    /// pages and restores past the context, without leaking pages.
    #[test]
    fn port_added_save_restore_refusals_leave_the_page_pool_unchanged() {
        let m = fake(vec![4, 5, 6, 7], vec![2 * ROWS_PAGE]);
        let mut pages = Pages::new(16, Some(1 << 44));
        let mut q = Queue::new();
        assert_eq!(
            save(&mut pages, &m, &mut q, MAIN, 0, 0, None),
            Err(Error::NotAtMark)
        );
        assert_eq!(
            save(
                &mut pages,
                &m,
                &mut q,
                MAIN,
                0,
                (m.context + 1) as u32,
                None
            ),
            Err(Error::NotAtMark)
        );
        // no side yet: refused even for a valid mark
        assert_eq!(
            save(&mut pages, &m, &mut q, MAIN, 0, ROWS_PAGE as u32, None),
            Err(Error::NoSnapshotRoom)
        );
        pages.side = Some(Side {
            stream: SIDE_STREAM,
            ready: READY,
            done: DONE,
            pending: false,
        });
        // past the slot's pages: the lease is returned and done is still marked
        let free_before = pages.available();
        assert_eq!(
            save(
                &mut pages,
                &m,
                &mut q,
                MAIN,
                0,
                2 * ROWS_PAGE as u32 + 1,
                None
            ),
            Err(Error::PastPages)
        );
        assert_eq!(pages.available(), free_before);
        assert!(pages.side.expect("side").pending);
        // a saved state past the context is refused by restore without copies
        let k =
            save(&mut pages, &m, &mut q, MAIN, 0, ROWS_PAGE as u32, None).expect("a valid keep");
        let mut smaller = m.clone();
        smaller.context = ROWS_PAGE - 1;
        q.clear();
        assert_eq!(
            restore(&mut pages, &smaller, &mut q, MAIN, 0, &k),
            Err(Error::PastContext)
        );
        assert!(q.ops.is_empty());
        // tap overrides only the first fixed region
        let runs = each(&m, 0, ROWS_PAGE, Some(999)).expect("runs");
        assert_eq!(runs[0].dev, 999);
        assert_eq!(runs[0].len, SLOT_BYTES);
        drop(&mut pages, k);
        assert_eq!(pages.available(), 16);
    }
}

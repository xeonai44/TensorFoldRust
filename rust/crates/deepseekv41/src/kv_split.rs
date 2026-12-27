//! Split KV row exchange: host geometry, ABI records, union planning and the
//! host reference gathers.
//!
//! Port of the host half of `zig/src/families/deepseek_v41/kv/split.zig` (476
//! lines): `DenseArgs`/`PackArgs`/`DedupArgs`/`HistArgs` layouts, `Dedup`
//! coverage, `historyRows`/`historyIndex`/`ownerOf`/`denseBytes`, the env
//! switches, `planUnion`/`planRange` (pure host), and the `HostKernels`
//! reference gathers rewritten over safe slices. The host `Exchange` runs over
//! `HostMemory` and the fabric host collective; device kernels and NCCL/RoCE
//! transports stay gaps.
//!
//! The env switch parsers (`dedup_on`/`early_on`/`history_on`/`compact_mode_from`)
//! parse an injected `raw` value; they do not read the process environment.
//! `HostMemory` owns its buffers and ignores ABI-record pointer addresses;
//! `rslot` mode follows `Args.rslot != 0` as upstream's kernels do.
//!
//! Gaps: device kernel vtables and `split_roce_test.zig`'s transport/MR
//! tests; `split_test.zig`'s host exchanges are ported in `kv_split_host.rs`.

use tensorfold_core::environment_read;
use tensorfold_fabric::tp::collective::{Collective, DType, Error as CollectiveError, Stream};

/// One selection's dense gather: `[R, K]` logical comp rows -> this rank's
/// owned rows into `send`, and remapped tokens.
///
/// Upstream: `split.zig:9  pub const DenseArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseArgs {
    /// `int32 [R, K]` logical rows (`-1`: none)
    pub sel: u64,
    pub rows: u32,
    pub k: u32,
    /// `int32` split page tables (`Slot.localTableAt`): one `[pages]` table, or
    /// row mode's stacked `[S, pts]`
    pub table: u64,
    pub pts: u32,
    /// `int32 [R]`: each row's slot in the stacked tables (`0`: every row
    /// reads table row 0)
    pub rslot: u64,
    /// log2 of rows a page
    pub psh: u32,
    /// the family's local tensor and its row bytes
    pub base: u64,
    pub row_bytes: u32,
    pub world: u32,
    /// out: `[R x K, row bytes]` and `int32 [R, K]`
    pub send: u64,
    pub tok: u64,
}

/// One selection's packed gather (`Exchange.densePacked`): [`DenseArgs`]'
/// fields at the same offsets, plus rank and lens.
///
/// Upstream: `split.zig:31  pub const PackArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackArgs {
    /// `int32 [R, K]` logical rows (`-1`: none)
    pub sel: u64,
    pub rows: u32,
    pub k: u32,
    /// `int32` split page tables, as [`DenseArgs`]
    pub table: u64,
    pub pts: u32,
    /// `int32 [R]` or `0`, as [`DenseArgs`]
    pub rslot: u64,
    pub psh: u32,
    /// this rank (sends the entries whose owner it is)
    pub rank: u32,
    pub base: u64,
    pub row_bytes: u32,
    pub world: u32,
    /// out: `[R x K, row bytes]` (own rows first `c_rank`, list order),
    /// `int32 [R, K]` tokens, `int32 [world]` count x rb
    pub send: u64,
    pub tok: u64,
    pub lens: u64,
}

impl PackArgs {
    /// Upstream: `split.zig:50  PackArgs.of`.
    #[must_use]
    pub fn of(a: DenseArgs, rank: u32, lens: u64) -> PackArgs {
        PackArgs {
            sel: a.sel,
            rows: a.rows,
            k: a.k,
            table: a.table,
            pts: a.pts,
            rslot: a.rslot,
            psh: a.psh,
            rank,
            base: a.base,
            row_bytes: a.row_bytes,
            world: a.world,
            send: a.send,
            tok: a.tok,
            lens,
        }
    }

    /// Upstream: `split.zig:54  PackArgs.dense`.
    #[must_use]
    pub fn dense(self) -> DenseArgs {
        DenseArgs {
            sel: self.sel,
            rows: self.rows,
            k: self.k,
            table: self.table,
            pts: self.pts,
            rslot: self.rslot,
            psh: self.psh,
            base: self.base,
            row_bytes: self.row_bytes,
            world: self.world,
            send: self.send,
            tok: self.tok,
        }
    }
}

/// `TF_DSV41_KV_SPLIT_DEDUP`'s pack (`kvsplit.cu dedup_*`): a slot's row sent
/// once, its entries read one place.
///
/// Upstream: `split.zig:62  pub const DedupArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DedupArgs {
    pub p: PackArgs,
    /// `int32 [map rows]`: key slot x `(pts << psh) + logical row`
    pub map: u64,
    /// `int32 [R x K]` each, and `uint32 [blocks of 256 entries, max_world]`
    pub first: u64,
    pub place: u64,
    pub bcnt: u64,
}

/// The dedup knob's device scratch (`Kv`'s), and what its map covers.
///
/// Upstream: `split.zig:73  pub const Dedup`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dedup {
    pub map: u64,
    pub map_rows: u64,
    pub first: u64,
    pub place: u64,
    pub bcnt: u64,
    /// entries the scratch takes (`R x K`)
    pub entries: u64,
    /// slots the map holds (row mode's rslot values below it)
    pub slots: u32,
}

impl Dedup {
    /// A row-mode window (one stream's exchanges) whose keys fit the map and
    /// entries the scratch: alike on every rank.
    ///
    /// Upstream: `split.zig:85  Dedup.covers`.
    #[must_use]
    pub fn covers(&self, a: &PackArgs) -> bool {
        let n = u64::from(a.rows) * u64::from(a.k);
        let keys = u64::from(self.slots) * (u64::from(a.pts) << a.psh);
        a.rslot != 0 && n > 0 && n <= self.entries && keys <= self.map_rows
    }

    /// Upstream: `split.zig:92  Dedup.args`.
    #[must_use]
    pub fn args(&self, a: PackArgs) -> DedupArgs {
        DedupArgs {
            p: a,
            map: self.map,
            first: self.first,
            place: self.place,
            bcnt: self.bcnt,
        }
    }
}

/// The split env knobs' error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvError {
    InvalidEnvironment,
}

impl std::fmt::Display for EnvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidEnvironment")
    }
}

impl std::error::Error for EnvError {}

/// `TF_DSV41_KV_SPLIT_DEDUP=1`: packed exchanges send each slot's unique rows
/// (default off).
///
/// Upstream: `split.zig:97  pub fn dedupOn`.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`] for a malformed switch.
pub fn dedup_on(raw: Option<&str>) -> Result<bool, EnvError> {
    environment_read::value::<bool>("TF_DSV41_KV_SPLIT_DEDUP", raw, false)
        .map_err(|_| EnvError::InvalidEnvironment)
}

/// `TF_DSV41_KV_SPLIT_EARLY=1`: an index layer's exchange issued right after
/// its selection (default off).
///
/// Upstream: `split.zig:102  pub fn earlyOn`.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`] for a malformed switch.
pub fn early_on(raw: Option<&str>) -> Result<bool, EnvError> {
    environment_read::value::<bool>("TF_DSV41_KV_SPLIT_EARLY", raw, false)
        .map_err(|_| EnvError::InvalidEnvironment)
}

/// A prefill union by history (`Exchange.history`): owner o's rows of the
/// mapped pages at `o x M`, in page order.
///
/// Upstream: `split.zig:107  pub const HistArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HistArgs {
    /// `int32 [R, K]` logical rows (`-1`: none)
    pub sel: u64,
    pub rows: u32,
    pub k: u32,
    /// `int32 [pages]` split page table (`Slot.localTableAt`)
    pub table: u64,
    /// the slot's mapped pages (`Slot.len`): every row a selection names is
    /// below `pages << psh`
    pub pages: u32,
    pub psh: u32,
    pub rank: u32,
    pub world: u32,
    /// rows an owner (`historyRows`): owner o's row list fills recv rows
    /// `[o M, o M + M)`
    pub m: u32,
    pub row_bytes: u32,
    pub base: u64,
    /// out: `[M, row bytes]` (this rank's rows in page order, the padding
    /// unspecified) and `int32 [R, K]` tokens
    pub send: u64,
    pub tok: u64,
}

/// Rows an owner in a history union of `pages` mapped pages: owner 0's pages
/// (the most), whole.
///
/// Upstream: `split.zig:129  pub fn historyRows`.
#[must_use]
pub fn history_rows(pages: u32, psh: u32, world: u32) -> u32 {
    pages.div_ceil(world) << psh
}

/// A row's place in its owner's history list: its page's turn among the
/// owner's pages, then its row in it.
///
/// Upstream: `split.zig:134  pub fn historyIndex`.
#[must_use]
pub fn history_index(t: u32, psh: u32, world: u32) -> u32 {
    let mask = (1u32 << psh) - 1;
    (((t >> psh) / world) << psh) | (t & mask)
}

/// `TF_DSV41_KV_SPLIT_HISTORY=1`: a prefill union under the cap sends the owned
/// rows; no plan, no host sync.
///
/// Upstream: `split.zig:140  pub fn historyOn`.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`] for a malformed switch.
pub fn history_on(raw: Option<&str>) -> Result<bool, EnvError> {
    environment_read::value::<bool>("TF_DSV41_KV_SPLIT_HISTORY", raw, false)
        .map_err(|_| EnvError::InvalidEnvironment)
}

/// The rank that stores logical row `t` of a split family: its logical page's
/// residue.
///
/// Upstream: `split.zig:314  pub fn ownerOf`.
#[must_use]
pub fn owner_of(t: u32, psh: u32, world: u32) -> u32 {
    (t >> psh) % world
}

/// Send and receive bytes of a dense exchange of `R x K` entries.
///
/// Upstream: `split.zig:319  pub fn denseBytes`.
#[must_use]
pub fn dense_bytes(rows: u32, k: u32, row_bytes: u32, world: u32) -> (u64, u64) {
    let s = u64::from(rows) * u64::from(k) * u64::from(row_bytes);
    (s, s * u64::from(world))
}

/// A prefill union block: rows `[a, b)`, `m` rows an owner (padded), this
/// rank's local rows to send, the block's tokens.
///
/// Upstream: `split.zig:325  pub const Block`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub a: u32,
    pub b: u32,
    pub m: u32,
    pub phys: Vec<u32>,
    pub tokens: Vec<i32>,
}

/// A segment's union-exchange input.
///
/// Upstream: `split.zig:338  pub const UnionIn`.
#[derive(Clone, Copy, Debug)]
pub struct UnionIn<'a> {
    /// `[rows, k]` logical rows (`-1`: none), host
    pub sel: &'a [i32],
    pub k: u32,
    /// the slot's split table (local page by logical page), host
    pub table: &'a [u32],
    pub psh: u32,
    pub world: u32,
    pub rank: u32,
    pub row_bytes: u32,
    /// send + receive bytes a block may take (`TF_DSV41_KV_SPLIT_UNION_MIB`)
    pub cap: u64,
}

/// Ranks a split exchange plans for (the session pool's bound:
/// `sessions.pool.max_world`).
///
/// Upstream: `split.zig:353  pub const max_world`.
pub const MAX_WORLD: usize = 8;

/// Union-plan refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadWorld,
    BadShape,
    BadPsh,
    RowOutsideTable,
    BufferTooShort,
    Comm(CollectiveError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadWorld => "BadWorld",
            Error::BadShape => "BadShape",
            Error::BadPsh => "BadPsh",
            Error::RowOutsideTable => "RowOutsideTable",
            Error::BufferTooShort => "BufferTooShort",
            Error::Comm(e) => return write!(f, "Comm({e})"),
        })
    }
}

impl std::error::Error for Error {}

/// Plans a segment's union exchange: blocks of rows whose `(W + 1) x M` rows
/// fit the cap; `O(entries + rows)`, no sort.
///
/// Upstream: `split.zig:356  pub fn planUnion`.
///
/// # Errors
/// [`Error::BadWorld`] for a world outside `1..=8` or a rank past `world`,
/// [`Error::RowOutsideTable`] when a selection names a row past the table.
pub fn plan_union(input: UnionIn<'_>) -> Result<Vec<Block>, Error> {
    if input.world < 1 || input.world as usize > MAX_WORLD || input.rank >= input.world {
        return Err(Error::BadWorld);
    }
    if input.k == 0 || input.sel.len() % input.k as usize != 0 {
        return Err(Error::BadShape);
    }
    if input.psh >= 32 {
        return Err(Error::BadPsh);
    }
    let rows = u32::try_from(input.sel.len() / input.k as usize).map_err(|_| Error::BadShape)?;
    let seen_len = (input.table.len() as u64)
        .checked_shl(input.psh)
        .ok_or(Error::BadShape)?;
    let mut seen = vec![0u32; usize::try_from(seen_len).map_err(|_| Error::BadShape)?];
    let mut out = Vec::new();
    plan_range(&input, &mut seen, 0, rows, &mut out)?;
    Ok(out)
}

fn plan_range(
    input: &UnionIn<'_>,
    seen: &mut [u32],
    a: u32,
    b: u32,
    out: &mut Vec<Block>,
) -> Result<(), Error> {
    let start = a as usize * input.k as usize;
    let end = b as usize * input.k as usize;
    let part = &input.sel[start..end];
    seen.fill(0);
    for &t in part {
        if t >= 0 {
            let u = t as usize;
            if u >= seen.len() {
                return Err(Error::RowOutsideTable);
            }
            seen[u] = 1;
        }
    }
    // each owner's rows in ascending order (the sorted unique union,
    // partitioned by owner): a row's index is a count
    let mut sizes = [0u32; MAX_WORLD];
    for (t, x) in seen.iter_mut().enumerate() {
        if *x != 0 {
            let r = owner_of(t as u32, input.psh, input.world) as usize;
            sizes[r] += 1;
            *x = sizes[r];
        }
    }
    let mut m = 1u32;
    for &sz in &sizes[..input.world as usize] {
        m = m.max(sz);
    }
    if (u64::from(input.world) + 1) * u64::from(m) * u64::from(input.row_bytes) > input.cap
        && b - a > 1
    {
        let h = a + (b - a) / 2;
        plan_range(input, seen, a, h, out)?;
        return plan_range(input, seen, h, b, out);
    }
    let mut phys = vec![0u32; m as usize]; // padding: any stored row
    let mask = (1u32 << input.psh) - 1;
    for (t, &x) in seen.iter().enumerate() {
        if x != 0 && owner_of(t as u32, input.psh, input.world) == input.rank {
            let u = t as u32;
            phys[(x - 1) as usize] =
                (input.table[(u >> input.psh) as usize] << input.psh) | (u & mask);
        }
    }
    let mut tokens = vec![0i32; part.len()];
    for (&t, o) in part.iter().zip(tokens.iter_mut()) {
        if t < 0 {
            *o = -1;
            continue;
        }
        let u = t as u32;
        *o = (owner_of(u, input.psh, input.world) * m + seen[u as usize] - 1) as i32;
    }
    out.push(Block {
        a,
        b,
        m,
        phys,
        tokens,
    });
    Ok(())
}

/// `TF_DSV41_KV_SPLIT_COMPACT`: off (0, dense), on (1: packed where all
/// transports take lengths and it fits), force.
///
/// Upstream: `split.zig:406  pub const Compact`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compact {
    Off,
    On,
    Force,
}

/// Upstream: `split.zig:408  pub const compact_env`.
pub const COMPACT_ENV: &str = "TF_DSV41_KV_SPLIT_COMPACT";

/// Upstream: `split.zig:410  pub fn parseCompact`.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`] for a value outside the three modes.
pub fn parse_compact(text: &str) -> Result<Compact, EnvError> {
    match text
        .trim_matches([' ', '\t'])
        .to_ascii_lowercase()
        .as_str()
    {
        "" | "0" | "off" | "no" | "false" => Ok(Compact::Off),
        "1" | "on" | "yes" | "true" => Ok(Compact::On),
        "force" => Ok(Compact::Force),
        _ => Err(EnvError::InvalidEnvironment),
    }
}

/// The knob from the environment (unset: off).
///
/// Upstream: `split.zig:415  pub fn compactMode`.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`] for a value outside the three modes.
pub fn compact_mode_from(raw: Option<&str>) -> Result<Compact, EnvError> {
    parse_compact(raw.unwrap_or(""))
}

/// The host reference gathers (`HostKernels`), written over safe owned slices
/// instead of raw device pointers.
///
/// Upstream: `split.zig:168  pub const HostKernels`.
#[derive(Clone, Debug, Default)]
pub struct HostMemory {
    pub base: Vec<u8>,
    pub table: Vec<i32>,
    pub sel: Vec<i32>,
    pub rslot: Vec<i32>,
    pub send: Vec<u8>,
    pub tok: Vec<i32>,
    pub lens: Vec<i32>,
    pub map: Vec<i32>,
    pub first: Vec<i32>,
    pub place: Vec<i32>,
}

impl HostMemory {
    fn psh_mask(psh: u32) -> Result<u32, Error> {
        if psh >= 32 {
            return Err(Error::BadPsh);
        }
        Ok((1u32 << psh) - 1)
    }

    fn slot_of(&self, row_mode: bool, row: usize) -> Result<usize, Error> {
        if !row_mode {
            return Ok(0);
        }
        let v = *self.rslot.get(row).ok_or(Error::BufferTooShort)?;
        if v < 0 {
            return Err(Error::RowOutsideTable);
        }
        usize::try_from(v).map_err(|_| Error::RowOutsideTable)
    }

    fn table_value(&self, slot: usize, page: usize, pts: u32) -> Result<u32, Error> {
        let at = slot
            .checked_mul(pts as usize)
            .and_then(|x| x.checked_add(page))
            .ok_or(Error::RowOutsideTable)?;
        let v = *self.table.get(at).ok_or(Error::RowOutsideTable)?;
        u32::try_from(v).map_err(|_| Error::RowOutsideTable)
    }

    fn phys_of(local: u32, psh: u32, row: u32) -> Result<usize, Error> {
        let high = local.checked_shl(psh).ok_or(Error::RowOutsideTable)?;
        let low = row & ((1u32 << psh) - 1);
        usize::try_from(high | low).map_err(|_| Error::RowOutsideTable)
    }

    fn copy_row(&mut self, dst_slot: usize, phys: usize, row_bytes: u32) -> Result<(), Error> {
        let rb = usize::try_from(row_bytes).map_err(|_| Error::BadShape)?;
        let p = phys.checked_mul(rb).ok_or(Error::BufferTooShort)?;
        let d = dst_slot.checked_mul(rb).ok_or(Error::BufferTooShort)?;
        let src = self
            .base
            .get(p..p.checked_add(rb).ok_or(Error::BufferTooShort)?)
            .ok_or(Error::BufferTooShort)?;
        let dst = self
            .send
            .get_mut(d..d.checked_add(rb).ok_or(Error::BufferTooShort)?)
            .ok_or(Error::BufferTooShort)?;
        dst.copy_from_slice(src);
        Ok(())
    }

    /// The host reference of `dense`: reads `sel`/`rslot`/`table`/`base` from
    /// this struct's owned fields and writes `send`/`tok` (the ABI record's
    /// addresses are ignored by the port).
    ///
    /// Upstream: `split.zig:285  HostKernels.dense`.
    ///
    /// # Errors
    /// [`Error::RowOutsideTable`] for a negative `rslot` or a page outside the
    /// table; [`Error::BadPsh`] for `psh >= 32`; [`Error::BadWorld`] for
    /// `world == 0`; [`Error::BufferTooShort`] for short buffers.
    pub fn dense(&mut self, a: DenseArgs) -> Result<(), Error> {
        if a.world == 0 {
            return Err(Error::BadWorld);
        }
        Self::psh_mask(a.psh)?;
        let k = a.k as usize;
        let n = (a.rows as usize)
            .checked_mul(k)
            .ok_or(Error::BadShape)?;
        if self.sel.len() < n {
            return Err(Error::BufferTooShort);
        }
        let rb = usize::try_from(a.row_bytes).map_err(|_| Error::BadShape)?;
        if self.send.len() < n.checked_mul(rb).ok_or(Error::BufferTooShort)? {
            return Err(Error::BufferTooShort);
        }
        self.tok.resize(n, 0);
        let row_mode = a.rslot != 0;
        for i in 0..n {
            let sel = self.sel[i];
            let t = sel.max(0) as u32;
            let row = i.checked_div(k).unwrap_or(0);
            let s = self.slot_of(row_mode, row)?;
            let page = (t >> a.psh) as usize;
            let local = self.table_value(s, page, a.pts)?;
            let phys = Self::phys_of(local, a.psh, t)?;
            self.copy_row(i, phys, a.row_bytes)?;
            self.tok[i] = if sel < 0 {
                -1
            } else {
                let token = owner_of(t, a.psh, a.world)
                    .checked_mul(u32::try_from(n).map_err(|_| Error::BadShape)?)
                    .and_then(|x| x.checked_add(u32::try_from(i).ok()?))
                    .ok_or(Error::RowOutsideTable)?;
                i32::try_from(token).map_err(|_| Error::RowOutsideTable)?
            };
        }
        Ok(())
    }

    /// Upstream: `split.zig:305  HostKernels.gather`.
    ///
    /// # Errors
    /// [`Error::BufferTooShort`] when `phys` or `send` is short.
    pub fn gather(&mut self, phys: &[u32], row_bytes: u32, n: u32) -> Result<(), Error> {
        let rb = usize::try_from(row_bytes).map_err(|_| Error::BadShape)?;
        let count = n as usize;
        if phys.len() < count {
            return Err(Error::BufferTooShort);
        }
        if self.send.len() < count.checked_mul(rb).ok_or(Error::BufferTooShort)? {
            return Err(Error::BufferTooShort);
        }
        for (i, &row) in phys.iter().take(count).enumerate() {
            self.copy_row(i, row as usize, row_bytes)?;
        }
        Ok(())
    }

    /// Upstream: `split.zig:254  HostKernels.pack`.
    ///
    /// # Errors
    /// [`Error::BadWorld`] for an invalid world/rank, [`Error::BadPsh`],
    /// [`Error::RowOutsideTable`] or [`Error::BufferTooShort`].
    pub fn pack(&mut self, a: PackArgs) -> Result<(), Error> {
        if a.world < 1 || a.world as usize > MAX_WORLD || a.rank >= a.world {
            return Err(Error::BadWorld);
        }
        Self::psh_mask(a.psh)?;
        let k = a.k as usize;
        let n = (a.rows as usize)
            .checked_mul(k)
            .ok_or(Error::BadShape)?;
        if self.sel.len() < n {
            return Err(Error::BufferTooShort);
        }
        let rb = usize::try_from(a.row_bytes).map_err(|_| Error::BadShape)?;
        if self.send.len() < n.checked_mul(rb).ok_or(Error::BufferTooShort)? {
            return Err(Error::BufferTooShort);
        }
        let row_mode = a.rslot != 0;
        if row_mode && self.rslot.len() < a.rows as usize {
            return Err(Error::BufferTooShort);
        }
        self.tok.resize(n, 0);
        self.lens.resize(a.world as usize, 0);
        let mut count = [0u32; MAX_WORLD];
        for i in 0..n {
            let sel = self.sel[i];
            if sel < 0 {
                self.tok[i] = -1;
                continue;
            }
            let t = u32::try_from(sel).map_err(|_| Error::RowOutsideTable)?;
            let o = owner_of(t, a.psh, a.world) as usize;
            let at = count[o];
            count[o] = count[o].checked_add(1).ok_or(Error::RowOutsideTable)?;
            let token = o
                .checked_mul(n)
                .and_then(|x| x.checked_add(at as usize))
                .ok_or(Error::RowOutsideTable)?;
            self.tok[i] = i32::try_from(token).map_err(|_| Error::RowOutsideTable)?;
            if o != a.rank as usize {
                continue;
            }
            let row = i.checked_div(k).unwrap_or(0);
            let s = self.slot_of(row_mode, row)?;
            let page = (t >> a.psh) as usize;
            let local = self.table_value(s, page, a.pts)?;
            let phys = Self::phys_of(local, a.psh, t)?;
                self.copy_row(at as usize, phys, a.row_bytes)?;
        }
        for o in 0..a.world as usize {
            self.lens[o] = i32::try_from(u64::from(count[o]) * u64::from(a.row_bytes))
                .map_err(|_| Error::RowOutsideTable)?;
        }
        Ok(())
    }

    /// Upstream: `split.zig:199  HostKernels.dedup` (`dedup_*`'s steps in
    /// order on host memory: the first entry of each key, places among each
    /// owner's first entries).
    ///
    /// # Errors
    /// [`Error::BadWorld`], [`Error::BadPsh`], [`Error::RowOutsideTable`] or
    /// [`Error::BufferTooShort`].
    pub fn dedup(&mut self, d: DedupArgs) -> Result<(), Error> {
        let a = d.p;
        if a.world < 1 || a.world as usize > MAX_WORLD || a.rank >= a.world {
            return Err(Error::BadWorld);
        }
        Self::psh_mask(a.psh)?;
        let k = a.k as usize;
        let n = (a.rows as usize)
            .checked_mul(k)
            .ok_or(Error::BadShape)?;
        if self.sel.len() < n {
            return Err(Error::BufferTooShort);
        }
        let rb = usize::try_from(a.row_bytes).map_err(|_| Error::BadShape)?;
        if self.send.len() < n.checked_mul(rb).ok_or(Error::BufferTooShort)? {
            return Err(Error::BufferTooShort);
        }
        let row_mode = a.rslot != 0;
        if row_mode && self.rslot.len() < a.rows as usize {
            return Err(Error::BufferTooShort);
        }
        let span = (a.pts as usize)
            .checked_shl(a.psh)
            .ok_or(Error::RowOutsideTable)?;
        let key = |rslot: &[i32], k: usize, span: usize, i: usize, t: i32| -> Result<usize, Error> {
            let s = if row_mode {
                let v = *rslot.get(i / k.max(1)).ok_or(Error::BufferTooShort)?;
                if v < 0 {
                    return Err(Error::RowOutsideTable);
                }
                usize::try_from(v).map_err(|_| Error::RowOutsideTable)?
            } else {
                0
            };
            s.checked_mul(span)
                .and_then(|x| x.checked_add(t as usize))
                .ok_or(Error::RowOutsideTable)
        };
        self.tok.resize(n, 0);
        self.first.resize(n, -1);
        self.place.resize(n, 0);
        self.lens.resize(a.world as usize, 0);
        for i in 0..n {
            if self.sel[i] >= 0 {
                let at = key(&self.rslot, k, span, i, self.sel[i])?;
                let m = self.map.get_mut(at).ok_or(Error::RowOutsideTable)?;
                *m = (*m).min(i as i32);
            }
        }
        let mut count = [0u32; MAX_WORLD];
        for i in 0..n {
            self.first[i] = if self.sel[i] < 0 {
                -1
            } else {
                let at = key(&self.rslot, k, span, i, self.sel[i])?;
                *self.map.get(at).ok_or(Error::RowOutsideTable)?
            };
            if self.first[i] != i as i32 {
                continue;
            }
            let t = u32::try_from(self.sel[i]).map_err(|_| Error::RowOutsideTable)?;
            let o = owner_of(t, a.psh, a.world) as usize;
            self.place[i] = count[o] as i32;
            if o == a.rank as usize {
                let s = self.slot_of(row_mode, i / k.max(1))?;
                let page = (t >> a.psh) as usize;
                let local = self.table_value(s, page, a.pts)?;
                let phys = Self::phys_of(local, a.psh, t)?;
                self.copy_row(count[o] as usize, phys, a.row_bytes)?;
            }
            count[o] = count[o].checked_add(1).ok_or(Error::RowOutsideTable)?;
            }
        for i in 0..n {
            if self.first[i] < 0 {
                self.tok[i] = -1;
                continue;
            }
            let t = u32::try_from(self.sel[i]).map_err(|_| Error::RowOutsideTable)?;
            let owner = owner_of(t, a.psh, a.world);
            let first = self.first[i] as usize;
            let place = *self.place.get(first).ok_or(Error::RowOutsideTable)?;
            let token = (owner as usize)
                .checked_mul(n)
                .and_then(|x| x.checked_add(usize::try_from(place).ok()?))
                .ok_or(Error::RowOutsideTable)?;
            self.tok[i] = i32::try_from(token).map_err(|_| Error::RowOutsideTable)?;
        }
        for i in 0..n {
            if self.first[i] == i as i32 {
                let t = self.sel[i];
                if t >= 0 {
                    let at = key(&self.rslot, k, span, i, t)?;
                    *self.map.get_mut(at).ok_or(Error::RowOutsideTable)? = i32::MAX;
                }
            }
        }
        for o in 0..a.world as usize {
            self.lens[o] = i32::try_from(u64::from(count[o]) * u64::from(a.row_bytes))
                .map_err(|_| Error::RowOutsideTable)?;
        }
        Ok(())
    }

    /// Upstream: `split.zig:174  HostKernels.history`.
    ///
    /// # Errors
    /// [`Error::BadWorld`], [`Error::BadPsh`], [`Error::RowOutsideTable`] or
    /// [`Error::BufferTooShort`].
    pub fn history(&mut self, a: HistArgs) -> Result<(), Error> {
        if a.world == 0 {
            return Err(Error::BadWorld);
        }
        Self::psh_mask(a.psh)?;
        let k = a.k as usize;
        let n = (a.rows as usize)
            .checked_mul(k)
            .ok_or(Error::BadShape)?;
        if self.sel.len() < n {
            return Err(Error::BufferTooShort);
        }
        let rb = usize::try_from(a.row_bytes).map_err(|_| Error::BadShape)?;
        if self.send.len() < (a.m as usize).checked_mul(rb).ok_or(Error::BufferTooShort)? {
            return Err(Error::BufferTooShort);
        }
        if self.table.len() < a.pages as usize {
            return Err(Error::RowOutsideTable);
        }
        self.tok.resize(n, 0);
        for i in 0..a.m as usize {
            let lp = a.rank as usize + a.world as usize * (i >> a.psh);
            if lp >= a.pages as usize {
                continue;
            }
            let local = u32::try_from(self.table[lp]).map_err(|_| Error::RowOutsideTable)?;
            let phys = Self::phys_of(local, a.psh, u32::try_from(i).map_err(|_| Error::BadShape)?)?;
            self.copy_row(i, phys, a.row_bytes)?;
        }
        for i in 0..n {
            let t = self.sel[i];
            if t < 0 {
                self.tok[i] = -1;
                continue;
            }
            let u = u32::try_from(t).map_err(|_| Error::RowOutsideTable)?;
            if (u >> a.psh) >= a.pages {
                return Err(Error::RowOutsideTable);
            }
            let token = owner_of(u, a.psh, a.world)
                .checked_mul(a.m)
                .and_then(|x| x.checked_add(history_index(u, a.psh, a.world)))
                .ok_or(Error::RowOutsideTable)?;
            self.tok[i] = i32::try_from(token).map_err(|_| Error::RowOutsideTable)?;
        }
        Ok(())
    }
}

/// The host exchange: reference gathers over [`HostMemory`] and the
/// communicator's all-gathers, mirroring `split.zig:420  pub const Exchange`
/// for the host path. Device kernels and transports remain gaps.
///
/// The port's `HostMemory` owns its input and output buffers, so the exchange
/// reads them from there rather than from raw addresses in the ABI records.
#[derive(Clone, Copy)]
pub struct Exchange {
    pub comm: Collective,
    pub compact: Compact,
    /// every rank's transport takes device lengths (asked once at init when
    /// compact is on).
    pub var_ok: bool,
    /// the deduplicated pack's scratch and coverage (`None`: off).
    pub dedup: Option<Dedup>,
}

impl Exchange {
    /// An exchange under `mode`; every rank calls it alike outside graphs
    /// (`On` asks the communicator once) (`split.zig:430  pub fn init`).
    ///
    /// # Errors
    /// [`Error::Comm`] when the communicator refuses the agreement.
    pub fn init(comm: Collective, mode: Compact) -> Result<Exchange, Error> {
        let var_ok = mode == Compact::On && comm.var_agreed().map_err(Error::Comm)?;
        Ok(Exchange {
            comm,
            compact: mode,
            var_ok,
            dedup: None,
        })
    }

    /// Whether a dense exchange of `nbytes`-byte shards (`R x K x row bytes`)
    /// goes packed: the same answer on every rank (`split.zig:435  pub fn packs`).
    #[must_use]
    pub fn packs(&self, nbytes: u64) -> bool {
        self.compact == Compact::Force
            || (self.compact == Compact::On
                && self.var_ok
                && self.comm.var_fits(usize::try_from(nbytes).unwrap_or(usize::MAX)))
    }

    fn check_world(&self, world: u32) -> Result<(), Error> {
        if world != self.comm.world() {
            return Err(Error::BadWorld);
        }
        Ok(())
    }

    fn all_gather_bytes(
        &self,
        mem: &HostMemory,
        shard: usize,
        recv: &mut [u8],
        stream: Stream,
    ) -> Result<(), Error> {
        let world = self.comm.world() as usize;
        let total = shard.checked_mul(world).ok_or(Error::BufferTooShort)?;
        if mem.send.len() < shard || recv.len() < total {
            return Err(Error::BufferTooShort);
        }
        self.comm
            .all_gather(
                mem.send.as_ptr() as u64,
                recv.as_mut_ptr() as u64,
                shard,
                DType::U8,
                stream,
            )
            .map_err(Error::Comm)
    }

    fn all_gather_v_bytes(
        &self,
        mem: &HostMemory,
        stride: usize,
        recv: &mut [u8],
        stream: Stream,
    ) -> Result<(), Error> {
        let world = self.comm.world() as usize;
        let total = stride.checked_mul(world).ok_or(Error::BufferTooShort)?;
        if mem.send.len() < stride || mem.lens.len() < world || recv.len() < total {
            return Err(Error::BufferTooShort);
        }
        self.comm
            .all_gather_v(
                mem.send.as_ptr() as u64,
                recv.as_mut_ptr() as u64,
                stride,
                mem.lens.as_ptr() as u64,
                DType::U8,
                stream,
            )
            .map_err(Error::Comm)
    }

    /// The window's exchange as the knob says: `dense_packed` where `packs`,
    /// plus the deduplicated pack when its scratch covers the window, else
    /// `dense` (`split.zig:440  pub fn window`).
    ///
    /// # Errors
    /// [`Error`] from the host gather, buffers or communicator.
    pub fn window(
        &self,
        mem: &mut HostMemory,
        a: PackArgs,
        recv: &mut [u8],
        stream: Stream,
    ) -> Result<(), Error> {
        self.check_world(a.world)?;
        let nbytes = u64::from(a.rows) * u64::from(a.k) * u64::from(a.row_bytes);
        if self.packs(nbytes) {
            if let Some(d) = self.dedup {
                if d.covers(&a) {
                    let n = (a.rows as usize) * (a.k as usize) * (a.row_bytes as usize);
                    if mem.send.len() < n {
                        return Err(Error::BufferTooShort);
                    }
                    mem.dedup(d.args(a))?;
                    return self.all_gather_v_bytes(mem, n, recv, stream);
                }
            }
            return self.dense_packed(mem, a, recv, stream);
        }
        self.dense(mem, a.dense(), recv, stream)
    }

    /// Packed: send (own `c_rank` rows first), tokens, lens, then
    /// `recv [W, R x K, rb]` (`split.zig:452  pub fn densePacked`).
    ///
    /// # Errors
    /// [`Error`] from the host gather, buffers or communicator.
    pub fn dense_packed(
        &self,
        mem: &mut HostMemory,
        a: PackArgs,
        recv: &mut [u8],
        stream: Stream,
    ) -> Result<(), Error> {
        self.check_world(a.world)?;
        let n = (a.rows as usize)
            .checked_mul(a.k as usize)
            .and_then(|x| x.checked_mul(a.row_bytes as usize))
            .ok_or(Error::BufferTooShort)?;
        if mem.send.len() < n {
            return Err(Error::BufferTooShort);
        }
        mem.pack(a)?;
        self.all_gather_v_bytes(mem, n, recv, stream)
    }

    /// Dense: send `[R x K, rb]` gathered, tokens remapped, then
    /// `recv [W, R x K, rb]` (`split.zig:459  pub fn dense`).
    ///
    /// # Errors
    /// [`Error`] from the host gather, buffers or communicator.
    pub fn dense(
        &self,
        mem: &mut HostMemory,
        a: DenseArgs,
        recv: &mut [u8],
        stream: Stream,
    ) -> Result<(), Error> {
        self.check_world(a.world)?;
        let n = (a.rows as usize)
            .checked_mul(a.k as usize)
            .and_then(|x| x.checked_mul(a.row_bytes as usize))
            .ok_or(Error::BufferTooShort)?;
        if mem.send.len() < n {
            return Err(Error::BufferTooShort);
        }
        mem.dense(a)?;
        self.all_gather_bytes(mem, n, recv, stream)
    }

    /// A history union: this rank's M rows and the tokens, then
    /// `recv [W, M, rb]` (`split.zig:465  pub fn history`).
    ///
    /// # Errors
    /// [`Error`] from the host gather, buffers or communicator.
    pub fn history(
        &self,
        mem: &mut HostMemory,
        a: HistArgs,
        recv: &mut [u8],
        stream: Stream,
    ) -> Result<(), Error> {
        self.check_world(a.world)?;
        let n = (a.m as usize)
            .checked_mul(a.row_bytes as usize)
            .ok_or(Error::BufferTooShort)?;
        if mem.send.len() < n {
            return Err(Error::BufferTooShort);
        }
        mem.history(a)?;
        self.all_gather_bytes(mem, n, recv, stream)
    }

    /// One union block: this rank's M rows (`phys` its local row list) to
    /// send, `recv [W, M, rb]` (`split.zig:472  pub fn unionBlock`).
    ///
    /// # Errors
    /// [`Error`] from the host gather, buffers or communicator.
    pub fn union_block(
        &self,
        mem: &mut HostMemory,
        phys: &[u32],
        row_bytes: u32,
        m: u32,
        recv: &mut [u8],
        stream: Stream,
    ) -> Result<(), Error> {
        let n = (m as usize)
            .checked_mul(row_bytes as usize)
            .ok_or(Error::BufferTooShort)?;
        if mem.send.len() < n {
            return Err(Error::BufferTooShort);
        }
        mem.gather(phys, row_bytes, m)?;
        self.all_gather_bytes(mem, n, recv, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_layout_matches_upstream_offsets() {
        assert_eq!(size_of::<DenseArgs>(), 80);
        assert_eq!(size_of::<PackArgs>(), 88);
        assert_eq!(size_of::<DedupArgs>(), 120);
        assert_eq!(size_of::<HistArgs>(), 72);
        assert_eq!(std::mem::offset_of!(PackArgs, rank), 44);
        assert_eq!(
            std::mem::offset_of!(PackArgs, base),
            std::mem::offset_of!(DenseArgs, base)
        );
        assert_eq!(std::mem::offset_of!(PackArgs, lens), 80);
    }

    #[test]
    fn compact_values_match_upstream() {
        assert_eq!(parse_compact(""), Ok(Compact::Off));
        assert_eq!(parse_compact("0"), Ok(Compact::Off));
        assert_eq!(parse_compact(" ON "), Ok(Compact::On));
        assert_eq!(parse_compact("1"), Ok(Compact::On));
        assert_eq!(parse_compact("force"), Ok(Compact::Force));
        assert_eq!(parse_compact("\tYES "), Ok(Compact::On));
        assert_eq!(parse_compact("true"), Ok(Compact::On));
        assert_eq!(parse_compact("no"), Ok(Compact::Off));
        assert_eq!(parse_compact("FALSE"), Ok(Compact::Off));
        assert_eq!(parse_compact("on\n"), Err(EnvError::InvalidEnvironment));
        assert_eq!(parse_compact("2"), Err(EnvError::InvalidEnvironment));
    }

    #[test]
    fn geometry_helpers_agree() {
        assert_eq!(history_rows(5, 6, 2), 3 << 6);
        assert_eq!(history_rows(6, 6, 2), 3 << 6);
        assert_eq!(history_index((1 << 6) + 7, 6, 2), 7);
        assert_eq!(history_index((2 << 6) + 9, 6, 2), (1 << 6) + 9);
        assert_eq!(owner_of(0, 6, 2), 0);
        assert_eq!(owner_of(64, 6, 2), 1);
        assert_eq!(dense_bytes(4, 8, 584, 2), (4 * 8 * 584, 4 * 8 * 584 * 2));
        let pa = PackArgs::of(
            DenseArgs {
                rows: 3,
                k: 2,
                psh: 6,
                ..DenseArgs::default()
            },
            1,
            99,
        );
        assert_eq!(pa.rank, 1);
        assert_eq!(pa.dense().rows, 3);
    }

    /// Mirrors `union_plan_test.zig`: the union plan against the
    /// sort-and-search oracle (reference kept in-test), including the tight cap
    /// that splits down to single rows.
    #[test]
    fn union_plan_matches_sort_and_search_reference() {
        fn ref_range(
            input: &UnionIn<'_>,
            a: u32,
            b: u32,
            out: &mut Vec<Block>,
        ) -> Vec<Block> {
            let start = a as usize * input.k as usize;
            let end = b as usize * input.k as usize;
            let part = &input.sel[start..end];
            let mut uniq: Vec<u32> = part.iter().filter(|&&t| t >= 0).map(|&t| t as u32).collect();
            uniq.sort_unstable();
            uniq.dedup();
            let mut sizes = [0u32; MAX_WORLD];
            for &t in &uniq {
                sizes[owner_of(t, input.psh, input.world) as usize] += 1;
            }
            let mut m = 1u32;
            for &sz in &sizes[..input.world as usize] {
                m = m.max(sz);
            }
            if (u64::from(input.world) + 1) * u64::from(m) * u64::from(input.row_bytes) > input.cap
                && b - a > 1
            {
                let h = a + (b - a) / 2;
                ref_range(input, a, h, out);
                ref_range(input, h, b, out);
                return Vec::new();
            }
            let mut starts = [0u32; MAX_WORLD];
            let mut acc = 0u32;
            for r in 0..input.world as usize {
                starts[r] = acc;
                acc += sizes[r];
            }
            let mut at = starts;
            let mut lists = vec![0u32; uniq.len()];
            for &t in &uniq {
                let r = owner_of(t, input.psh, input.world) as usize;
                lists[at[r] as usize] = t;
                at[r] += 1;
            }
            let mask = (1u32 << input.psh) - 1;
            let mine_start = starts[input.rank as usize] as usize;
            let mine_len = sizes[input.rank as usize] as usize;
            let mine = &lists[mine_start..mine_start + mine_len];
            let mut phys = vec![0u32; m as usize];
            for (i, p) in phys.iter_mut().enumerate() {
                if i < mine.len() {
                    let t = mine[i];
                    *p = (input.table[(t >> input.psh) as usize] << input.psh) | (t & mask);
                }
            }
            let mut tokens = vec![0i32; part.len()];
            for (&t, o) in part.iter().zip(tokens.iter_mut()) {
                if t < 0 {
                    *o = -1;
                    continue;
                }
                let u = t as u32;
                let r = owner_of(u, input.psh, input.world) as usize;
                let list = &lists[starts[r] as usize..starts[r] as usize + sizes[r] as usize];
                let idx = list.binary_search(&u).expect("selected row in list");
                *o = (r as u32 * m + idx as u32) as i32;
            }
            out.push(Block { a, b, m, phys, tokens });
            Vec::new()
        }

        // splitmix64 keeps the port deterministic without extra deps
        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
            fn below(&mut self, n: u32) -> u32 {
                (self.next() % u64::from(n)) as u32
            }
            fn shuffle(&mut self, v: &mut [u32]) {
                for i in (1..v.len()).rev() {
                    let j = self.below(i as u32 + 1) as usize;
                    v.swap(i, j);
                }
            }
        }
        fn selections(rng: &mut Rng, rows: u32, k: u32, kv_rows: u32) -> Vec<i32> {
            let mut sel = vec![0i32; rows as usize * k as usize];
            for i in 0..rows as usize {
                let row = &mut sel[i * k as usize..(i + 1) * k as usize];
                let have = (k as usize).min(kv_rows as usize);
                for x in &mut row[..have] {
                    *x = rng.below(kv_rows) as i32;
                }
                if kv_rows <= k {
                    for (j, x) in row[..have].iter_mut().enumerate() {
                        *x = j as i32;
                    }
                }
                for x in &mut row[have..] {
                    *x = -1;
                }
                if i % 7 == 3 {
                    row[k as usize - 1] = -1;
                }
            }
            sel
        }

        let mut rng = Rng(0x5eed);
        let psh = 6u32;
        let cases: [(u32, u32, Option<usize>); 4] = [
            (7000, 2, Some(1)),
            (184_000, 2, Some(1)),
            (1_000_000, 2, Some(8)),
            (184_000, 3, None),
        ];
        for (ctx, world, blocks) in cases {
            let kv_rows = ctx / 4;
            let sel = selections(&mut rng, 2048, 512, kv_rows);
            let mut table: Vec<u32> = (0..ctx / 256 + 1).map(|i| i / world).collect();
            rng.shuffle(&mut table);
            for rank in 0..world {
                let input = UnionIn {
                    sel: &sel,
                    k: 512,
                    table: &table,
                    psh,
                    world,
                    rank,
                    row_bytes: 584,
                    cap: 128 << 20,
                };
                let got = plan_union(input).expect("plan");
                let mut want = Vec::new();
                ref_range(&input, 0, 2048, &mut want);
                if let Some(n) = blocks {
                    assert_eq!(want.len(), n);
                }
                assert_eq!(got.len(), want.len());
                for (g, r) in got.iter().zip(want.iter()) {
                    assert_eq!(g.a, r.a);
                    assert_eq!(g.b, r.b);
                    assert_eq!(g.m, r.m);
                    assert_eq!(g.phys, r.phys);
                    assert_eq!(g.tokens, r.tokens);
                }
            }
        }
        let sel = selections(&mut rng, 64, 512, 30_000);
        let table: Vec<u32> = (0..30_000 / 64 + 1).map(|i| i as u32).collect();
        let input = UnionIn {
            sel: &sel,
            k: 512,
            table: &table,
            psh,
            world: 2,
            rank: 1,
            row_bytes: 584,
            cap: 3 * 300 * 584,
        };
        let got = plan_union(input).expect("plan");
        let mut want = Vec::new();
        ref_range(&input, 0, 64, &mut want);
        assert_eq!(got.len(), want.len());
        assert!(got.len() > 1);
        for (g, r) in got.iter().zip(want.iter()) {
            assert_eq!(g.phys, r.phys);
            assert_eq!(g.tokens, r.tokens);
        }
    }

    /// Port-added: the dedup host kernel sends each slot's unique row once and
    /// remaps every entry to its first, matching the dense gather by token.
    #[test]
    fn host_dedup_matches_dense_by_token() {
        let row_bytes = 4u32;
        let rows = 4u32;
        let k = 3u32;
        let psh = 1u32;
        let world = 2u32;
        let rank = 0u32;
        // 8 pages of 2 rows; owner 0 holds even logical pages
        let table = [0i32, 1, 2, 3, 4, 5, 6, 7];
        let base: Vec<u8> = (0..(8 * 2 * row_bytes) as usize)
            .map(|i| (i * 37 + 5) as u8)
            .collect();
        // rank 0 owns even logical pages (rows 0,1,4,5,8,9,12,13)
        let sel = [0, 4, 4, 5, -1, 0, 8, 9, 12, 13, 5, 8];
        let rslot = [0i32; 4];
        let n = sel.len();
        let mut dense = HostMemory {
            base: base.clone(),
            table: table.to_vec(),
            sel: sel.to_vec(),
            rslot: rslot.to_vec(),
            send: vec![0; n * row_bytes as usize],
            ..HostMemory::default()
        };
        let mut pack = HostMemory {
            base: base.clone(),
            table: table.to_vec(),
            sel: sel.to_vec(),
            rslot: rslot.to_vec(),
            send: vec![0; n * row_bytes as usize],
            ..HostMemory::default()
        };
        let mut ded = HostMemory {
            base,
            table: table.to_vec(),
            sel: sel.to_vec(),
            rslot: rslot.to_vec(),
            send: vec![0; n * row_bytes as usize],
            map: vec![i32::MAX; 64],
            ..HostMemory::default()
        };
        let dargs = DenseArgs {
            rows,
            k,
            pts: 8,
            psh,
            row_bytes,
            world,
            rslot: 1,
            ..DenseArgs::default()
        };
        dense.dense(dargs).expect("dense");
        let pargs = PackArgs::of(dargs, rank, 0);
        pack.pack(pargs).expect("pack");
        let dedup = Dedup {
            map: 0,
            map_rows: 64,
            first: 0,
            place: 0,
            bcnt: 0,
            entries: n as u64,
            slots: 3,
        };
        assert!(dedup.covers(&pargs));
        ded.dedup(dedup.args(pargs)).expect("dedup");
        // token o in packed/dedup indexes recv[o], where dense's token was
        // row*W + rank; map each by token value
        for i in 0..n {
            if sel[i] < 0 {
                assert_eq!(dense.tok[i], -1);
                assert_eq!(pack.tok[i], -1);
                assert_eq!(ded.tok[i], -1);
                continue;
            }
            let dense_bytes = &dense.send[i * row_bytes as usize..][..row_bytes as usize];
            // all selected rows are owned by rank 0, so tokens are list places
            let p_off = (pack.tok[i] as usize) * row_bytes as usize;
            assert_eq!(&pack.send[p_off..][..row_bytes as usize], dense_bytes);
            let d_off = (ded.tok[i] as usize) * row_bytes as usize;
            assert_eq!(&ded.send[d_off..][..row_bytes as usize], dense_bytes);
        }
        // same-key entries share one token in dedup but not in dense
        assert_eq!(ded.tok[0], ded.tok[5]);
        assert_ne!(pack.tok[0], pack.tok[5]);
        // lens count unique owned rows x row_bytes (7 unique rows), others 0
        assert_eq!(ded.lens[0], 7 * row_bytes as i32);
        assert_eq!(ded.lens[1], 0);
        // map reset after dedup
        assert!(ded.map.iter().all(|&m| m == i32::MAX));
    }

    /// Port-added: a history union addresses each row within its owner's M
    /// rows and copies this rank's rows in page order.
    #[test]
    fn host_history_tokens_and_rows() {
        let row_bytes = 2u32;
        let psh = 1u32;
        let world = 2u32;
        let pages = 5u32;
        let m = history_rows(pages, psh, world);
        assert_eq!(m, 3 << psh);
        let table = [0i32, 1, 2, 3, 4];
        let base: Vec<u8> = (0..(5 * 2 * row_bytes) as usize).map(|i| i as u8).collect();
        let sel = [0i32, 8, 9, -1];
        let mut h = HostMemory {
            base,
            table: table.to_vec(),
            sel: sel.to_vec(),
            send: vec![0; m as usize * row_bytes as usize],
            ..HostMemory::default()
        };
        let args = HistArgs {
            rows: 1,
            k: 4,
            pages,
            psh,
            rank: 0,
            world,
            m,
            row_bytes,
            ..HistArgs::default()
        };
        h.history(args).expect("history");
        for (i, &t) in sel.iter().enumerate() {
            if t < 0 {
                assert_eq!(h.tok[i], -1);
                continue;
            }
            let u = t as u32;
            let own = owner_of(u, psh, world);
            assert!(h.tok[i] >= (own * m) as i32);
            assert!(h.tok[i] < ((own + 1) * m) as i32);
        }
        // owner 0's mapped pages: lp 0, 2, 4 hold table values 0, 2, 4, so
        // the m = 6 rows copy physical rows 0,1,4,5,8,9 in order
        let rb = row_bytes as usize;
        for (i, phys) in [0usize, 1, 4, 5, 8, 9].into_iter().enumerate() {
            assert_eq!(&h.send[i * rb..(i + 1) * rb], &h.base[phys * rb..(phys + 1) * rb]);
        }
    }
    /// Port-added (audit follow-up): single-table `rslot == 0` dense/pack mode
    /// ignores the row list, guards short buffers/channels, and plan_union
    /// refuses malformed shapes.
    #[test]
    fn host_memory_single_table_and_guards() {
        let base: Vec<u8> = (0..32u8).collect();
        let make = || HostMemory {
            base: base.clone(),
            table: vec![0, 1],
            sel: vec![0, 3],
            rslot: vec![9], // ignored when a.rslot == 0
            send: vec![0; 8],
            lens: vec![-7; 2],
            ..HostMemory::default()
        };
        let da = DenseArgs {
            rows: 1,
            k: 2,
            pts: 2,
            rslot: 0,
            psh: 1,
            row_bytes: 4,
            world: 2,
            ..DenseArgs::default()
        };
        let mut m = make();
        m.dense(da).expect("dense single table");
        assert_eq!(m.tok, [0, 3]);
        assert_eq!(&m.send[0..4], &base[0..4]);
        assert_eq!(&m.send[4..8], &base[12..16]);
        let pa = PackArgs::of(da, 0, 0);
        let mut m = make();
        m.pack(pa).expect("pack single table");
        assert_eq!(m.tok, [0, 2]);
        assert_eq!(m.lens, [4, 4]);
        assert_eq!(&m.send[0..4], &base[0..4]);
        // short phys, short send, high psh and short base are refused
        let mut m = make();
        assert_eq!(Err(Error::BufferTooShort), m.gather(&[0], 4, 2));
        let mut short = make();
        short.send = vec![0; 1];
        assert_eq!(Err(Error::BufferTooShort), short.dense(da));
        let mut psh = make();
        assert_eq!(Err(Error::BadPsh), psh.dense(DenseArgs { psh: 32, ..da }));
        let mut base = make();
        base.base = vec![0; 4];
        assert_eq!(Err(Error::BufferTooShort), base.dense(da));
        // plan_union refuses k=0, a remainder, psh >= 32 and world/rank
        let empty_sel: [i32; 0] = [];
        let bad_world = plan_union(UnionIn {
            sel: &empty_sel,
            k: 1,
            table: &[],
            psh: 1,
            world: 0,
            rank: 0,
            row_bytes: 4,
            cap: 4,
        });
        assert_eq!(Err(Error::BadWorld), bad_world);
        let bad_k = plan_union(UnionIn {
            sel: &empty_sel,
            k: 0,
            table: &[],
            psh: 1,
            world: 1,
            rank: 0,
            row_bytes: 4,
            cap: 4,
        });
        assert_eq!(Err(Error::BadShape), bad_k);
        let rem = plan_union(UnionIn {
            sel: &[0],
            k: 2,
            table: &[0],
            psh: 1,
            world: 1,
            rank: 0,
            row_bytes: 4,
            cap: 4,
        });
        assert_eq!(Err(Error::BadShape), rem);
        let psh = plan_union(UnionIn {
            sel: &empty_sel,
            k: 1,
            table: &[],
            psh: 32,
            world: 1,
            rank: 0,
            row_bytes: 4,
            cap: 4,
        });
        assert_eq!(Err(Error::BadPsh), psh);
    }

}

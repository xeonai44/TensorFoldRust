//! Inkling 2's attention on HIP (`zig/kernels/hip/inkling2`): the launch
//! plan's geometry and the four launches.
//!
//! Port of `zig/src/families/inkling2/hip_attention.zig` (272 lines).

use crate::config;
use crate::hip_device::{self, Arg, Device};

pub const HEAD_DIM: u32 = 128;
pub const D_REL: u32 = 16;
/// Distances a bias-table row holds (`tile.hpp` kTabRow): a layer's extent
/// fills its first ones, zeros the rest.
pub const TABLE_ROW: u32 = 1024;
/// The extents `tf_ink2_rel_table` is built at: Mini's 1,024,
/// tiny-inkling2-mini's 256 (global) and 128 (local).
pub const EXTENTS: [u32; 3] = [1024, 256, 128];
/// Each extent's table kernel in the image: Mini's carries no suffix.
pub const TABLE_NAMES: [&str; 3] = [
    "tf_ink2_rel_table",
    "tf_ink2_rel_table_e256",
    "tf_ink2_rel_table_e128",
];
/// Keys a K/V tile holds (`tile.hpp` kKeys); a ring holds whole tiles.
pub const TILE_KEYS: u32 = 64;
/// (row, head) pairs a decode block holds, one wave each (`kWaves`), and a
/// prompt block's (`kPromptWaves`).
pub const TILE_PAIRS: u32 = 4;
pub const PROMPT_PAIRS: u32 = 8;
/// Key chunks: a chunk is one block's keys; rows fold their chunks in order, so
/// a row's bits never depend on its call.
pub const SLIDING_CHUNK: u32 = 256;
pub const GLOBAL_CHUNK: u32 = 16384;
/// A global chunk's keys fold in sub-chunks of this many: small calls run each
/// in its own block (`tile.hpp` kSub).
pub const GLOBAL_SUB: u32 = 1024;
pub const SUBS: u32 = GLOBAL_CHUNK / GLOBAL_SUB;
/// Most rows a call splits its global chunks for.
pub const SPLIT_ROWS: u32 = 64;

/// The attention module's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooManyTiles,
    UnsupportedRelExtent,
    Inkling2Streams,
    Inkling2Partials,
    Inkling2PartialRoom,
    Inkling2RingTiles,
    Inkling2RingShort,
    BuiltWithoutKernels,
    HipFailed,
    Invalid,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::TooManyTiles => "TooManyTiles",
            Error::UnsupportedRelExtent => "UnsupportedRelExtent",
            Error::Inkling2Streams => "Inkling2Streams",
            Error::Inkling2Partials => "Inkling2Partials",
            Error::Inkling2PartialRoom => "Inkling2PartialRoom",
            Error::Inkling2RingTiles => "Inkling2RingTiles",
            Error::Inkling2RingShort => "Inkling2RingShort",
            Error::BuiltWithoutKernels => "BuiltWithoutKernels",
            Error::HipFailed => "HipFailed",
            Error::Invalid => "Invalid",
        })
    }
}

impl std::error::Error for Error {}

impl From<hip_device::Error> for Error {
    fn from(e: hip_device::Error) -> Error {
        match e {
            hip_device::Error::HipFailed => Error::HipFailed,
            hip_device::Error::Invalid => Error::Invalid,
        }
    }
}

/// One stream's rows in a call (`tile.hpp`'s Seg): rows row0.. at positions
/// p0.., its caches `off` elements in.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seg {
    pub row0: i32,
    pub n: i32,
    pub p0: i32,
    pub pad: i32,
    pub off: i64,
}

/// A decode block's (row, head) pairs: segment `seg`, pairs m0..m0+3 of it
/// (`tile.hpp`'s Tile).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tile {
    pub seg: i32,
    pub m0: i32,
}

/// A layer's cache shape: `window` 0 is a global layer; `ring` slots a key head
/// (a multiple of 64).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub window: u32,
    pub ring: u32,
    pub chunk: u32,
    pub tau: bool,
}

impl Layer {
    /// Upstream: `hip_attention.zig:40  pub fn sliding`.
    pub fn sliding(window: u32, rows: u32) -> Layer {
        Layer {
            window,
            ring: ring_for(window, rows),
            chunk: SLIDING_CHUNK,
            tau: false,
        }
    }

    /// The engine keeps a global layer's positions inside its ring; the
    /// contract's 4,096-slot ring wraps on purpose.
    ///
    /// Upstream: `hip_attention.zig:45  pub fn global`.
    pub fn global(capacity: u32) -> Layer {
        Layer {
            window: 0,
            ring: align_forward(capacity as usize, TILE_KEYS as usize) as u32,
            chunk: GLOBAL_CHUNK,
            tau: true,
        }
    }

    /// Bytes of one stream's K (or V) cache with `kv` key heads: [kv][ring][128]
    /// bf16, as #4125's and #4387's.
    ///
    /// Upstream: `hip_attention.zig:50  pub fn cacheBytes`.
    pub fn cache_bytes(self, kv: usize) -> usize {
        self.ring as usize * kv * HEAD_DIM as usize * 2
    }
}

fn align_forward(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

/// A layer's caches (addresses): K and V rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cache {
    pub k: u64,
    pub v: u64,
}

/// Sliding ring slots: the window plus a call's rows less one, so a chunk
/// never overwrites keys it still reads.
///
/// Upstream: `hip_attention.zig:59  pub fn ringFor`.
pub fn ring_for(window: u32, rows: u32) -> u32 {
    align_forward(window as usize + rows as usize - 1, TILE_KEYS as usize) as u32
}

/// The decode tiles of a call's segments, `group` query heads a key head;
/// returns how many were written.
///
/// Upstream: `hip_attention.zig:64  pub fn tiles`.
pub fn tiles(segs: &[Seg], group: u32, out: &mut [Tile]) -> Result<usize, Error> {
    let mut n = 0usize;
    for (i, s) in segs.iter().enumerate() {
        let mut m = 0usize;
        while m < s.n as usize * group as usize {
            if n == out.len() {
                return Err(Error::TooManyTiles);
            }
            out[n] = Tile {
                seg: i as i32,
                m0: m as i32,
            };
            n += 1;
            m += TILE_PAIRS as usize;
        }
    }
    Ok(n)
}

/// Tiles of `rows` rows in one segment; a call's total is at most the sum over
/// its segments.
///
/// Upstream: `hip_attention.zig:78  pub fn tileCount`.
pub fn tile_count(rows: usize, group: u32) -> usize {
    (rows * group as usize).div_ceil(TILE_PAIRS as usize)
}

/// Chunks a call addresses: up to its last position's.
///
/// Upstream: `hip_attention.zig:83  pub fn chunks`.
pub fn chunks(last_pos: usize, chunk: u32) -> u32 {
    (last_pos / chunk as usize + 1) as u32
}

/// Scratch bytes of a call: the bias table (bf16) and the partials (fp32 sums
/// plus each chunk's max and total).
///
/// Upstream: `hip_attention.zig:88  pub fn tableBytes`.
pub fn table_bytes(rows: usize, heads: u32) -> usize {
    rows * heads as usize * TABLE_ROW as usize * 2
}

/// Upstream: `hip_attention.zig:92  pub fn partialBytes`.
pub fn partial_bytes(rows: usize, heads: u32, n_chunks: u32) -> usize {
    rows * heads as usize * n_chunks as usize * (HEAD_DIM as usize * 4 + 8)
}

/// The `inkling2` image's launches (`hip.kernels.Group.inkling2`).
pub struct Kernels<D: Device> {
    pub mod_: D::Module,
    pub prep: D::Function,
    /// In `extents` order.
    pub rel_tables: [D::Function; 3],
    pub attn: D::Function,
    pub attn_fold: D::Function,
    pub attn_prompt: D::Function,
    pub merge: D::Function,
}

impl<D: Device> Kernels<D> {
    /// Upstream: `hip_attention.zig:106  pub fn load`.
    pub fn load(ctx: &D::Context, image: &[u8]) -> Result<Kernels<D>, Error> {
        if image.is_empty() {
            return Err(Error::BuiltWithoutKernels);
        }
        let mod_ = D::load(ctx, image)?;
        let load = |name: &str| -> Result<D::Function, Error> {
            match D::function(&mod_, name) {
                Ok(f) => Ok(f),
                Err(e) => {
                    D::unload(&mod_);
                    Err(e.into())
                }
            }
        };
        let prep = load("tf_ink2_prep")?;
        let attn = load("tf_ink2_attn")?;
        let attn_fold = load("tf_ink2_attn_fold")?;
        let attn_prompt = load("tf_ink2_attn_prompt")?;
        let merge = load("tf_ink2_merge")?;
        let mut rel_tables: [Option<D::Function>; 3] = [None; 3];
        for (i, name) in TABLE_NAMES.iter().enumerate() {
            match D::function(&mod_, name) {
                Ok(f) => rel_tables[i] = Some(f),
                Err(e) => {
                    D::unload(&mod_);
                    return Err(e.into());
                }
            }
        }
        Ok(Kernels {
            mod_,
            prep,
            rel_tables: rel_tables.map(|f| f.expect("table loaded")),
            attn,
            attn_fold,
            attn_prompt,
            merge,
        })
    }

    pub fn unload(self) {
        D::unload(&self.mod_);
    }
}

/// The constants `tf_ink2_prep` takes from config.json (Mini: qk 22.63, rel 8,
/// floor 8,192, alpha 0.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prep {
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub floor: f32,
    pub alpha: f32,
    pub eps: f32,
}

/// The rows' device inputs and outputs (addresses); row arrays are `rows`
/// long, the caches the layer's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    pub rows: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub pos: u64,
    pub seg_of: u64,
    pub segs: u64,
    pub tiles: u64,
    pub n_tiles: u32,
    /// the call's latest row position (a global layer's chunks run to it)
    pub last_pos: u32,
    /// segments in `segs`, stated by every caller: only one stream's rows take
    /// the prompt kernel
    pub streams: u32,
}

fn go<D: Device>(
    f: &D::Function,
    s: D::Stream,
    grid: [u32; 3],
    threads: u32,
    args: &[Arg],
) -> Result<(), Error> {
    D::launch(f, s, grid, [threads, 1, 1], args).map_err(Error::from)
}

/// q, rel (per head) and k, v (per key head, written at slot pos % ring of the
/// row's segment) from the projections.
///
/// Upstream: `hip_attention.zig:159  pub fn prep`.
#[allow(clippy::too_many_arguments)]
pub fn prep<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    r: Rows,
    l: Layer,
    c: Prep,
    raw: [u64; 4],
    scales: [u64; 2],
    q: u64,
    rel: u64,
    kv: Cache,
) -> Result<(), Error> {
    let mut args = Vec::with_capacity(22);
    for v in raw {
        args.push(Arg::Ptr(v));
    }
    for v in scales {
        args.push(Arg::Ptr(v));
    }
    for v in [r.pos, r.seg_of, r.segs, q, rel, kv.k, kv.v] {
        args.push(Arg::Ptr(v));
    }
    for v in [
        r.heads as i32,
        r.kv_heads as i32,
        l.ring as i32,
        i32::from(l.tau),
    ] {
        args.push(Arg::I32(v));
    }
    for v in [c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps] {
        args.push(Arg::F32(v));
    }
    go::<D>(&k.prep, s, [r.rows, r.heads + 2 * r.kv_heads, 1], 32, &args)
}

/// The bias table of each (row, head): its rel vector against the layer's
/// `rel_logits_proj` [16][extent], 0 past it.
///
/// Upstream: `hip_attention.zig:170  pub fn relTable`.
pub fn rel_table<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    r: Rows,
    extent: u32,
    rel: u64,
    proj: u64,
    tab: u64,
) -> Result<(), Error> {
    let i = extent_index(extent).ok_or(Error::UnsupportedRelExtent)?;
    let args = [Arg::Ptr(rel), Arg::Ptr(proj), Arg::Ptr(tab)];
    go::<D>(&k.rel_tables[i], s, [r.rows * r.heads, 1, 1], 256, &args)
}

/// Where `extent` sits in `extents`; `None` when no table kernel is built at
/// it.
///
/// Upstream: `hip_attention.zig:178  pub fn extentIndex`.
pub fn extent_index(extent: u32) -> Option<usize> {
    EXTENTS.iter().position(|e| *e == extent)
}

/// Layer i's bias extent from a parsed text config, refused by name, `why` set,
/// when no table kernel serves it.
///
/// Upstream: `hip_attention.zig:184  pub fn layerExtent`.
pub fn layer_extent(t: &config::Text, i: u32, why: &mut config::Why) -> Result<u32, Error> {
    let e = t.extent(i);
    if extent_index(e).is_none() {
        why.set(format!(
            "layer {i}'s relative-bias extent {e} has no HIP bias table: tf_ink2_rel_table is built at extents {}, {} and {}",
            EXTENTS[0], EXTENTS[1], EXTENTS[2]
        ));
        return Err(Error::UnsupportedRelExtent);
    }
    Ok(e)
}

/// Chunk partials (`slots` of 520 bytes held), then the ordered merge; sink
/// and gate RAW (no glue sigmoid: #4387).
///
/// Upstream: `hip_attention.zig:194  pub fn attend`.
#[allow(clippy::too_many_arguments)]
pub fn attend<D: Device>(
    k: &Kernels<D>,
    s: D::Stream,
    r: Rows,
    l: Layer,
    stride: u32,
    slots: usize,
    q: u64,
    kv: Cache,
    tab: u64,
    part_o: u64,
    part_ml: u64,
    sink: u64,
    gate: u64,
    out: u64,
) -> Result<(), Error> {
    ring_fits(l, r.rows)?;
    if r.streams == 0 {
        return Err(Error::Inkling2Streams);
    }
    if slots_for(l, r.last_pos as usize + 1) > stride {
        return Err(Error::Inkling2Partials);
    }
    if slots < r.rows as usize * r.heads as usize * stride as usize {
        return Err(Error::Inkling2PartialRoom);
    }
    let scale: f32 = 1.0 / (HEAD_DIM as f32).sqrt();
    let threads = TILE_PAIRS * 32;
    let mut a: Vec<Arg> = Vec::with_capacity(18);
    for v in [q, kv.k, kv.v, tab, r.segs] {
        a.push(Arg::Ptr(v));
    }
    let mut slots_rh = stride; // partials a row and head
    let mut per: u32 = 1; // partials a chunk: its sub-chunks' when split
    if l.window > 0 {
        for v in [r.tiles, part_o, part_ml] {
            a.push(Arg::Ptr(v));
        }
        for v in [r.heads, r.kv_heads, l.ring, l.window, l.chunk, 0, stride] {
            a.push(Arg::I32(v as i32));
        }
        a.push(Arg::F32(scale));
        a.push(Arg::I32(0));
        go::<D>(
            &k.attn,
            s,
            [r.n_tiles, r.kv_heads, tile_chunks(r.heads / r.kv_heads, l)],
            threads,
            &a,
        )?;
    } else if split(r, stride, slots) {
        // every sub-chunk of `stride` chunks (past the rows return at once), so
        // graphs replay by stride
        per = SUBS;
        slots_rh = stride * SUBS;
        for v in [r.tiles, part_o, part_ml] {
            a.push(Arg::Ptr(v));
        }
        for v in [r.heads, r.kv_heads, l.ring, 0, l.chunk, 0, slots_rh] {
            a.push(Arg::I32(v as i32));
        }
        a.push(Arg::F32(scale));
        a.push(Arg::I32(1));
        go::<D>(&k.attn, s, [r.n_tiles, r.kv_heads, slots_rh], threads, &a)?;
    } else if r.streams == 1 {
        // one stream's rows: 8 pairs a block share each K/V tile, the fold's bits
        for v in [part_o, part_ml] {
            a.push(Arg::Ptr(v));
        }
        for v in [r.heads, r.kv_heads, l.ring, l.chunk, 0, stride] {
            a.push(Arg::I32(v as i32));
        }
        a.push(Arg::F32(scale));
        let blocks = (r.rows * (r.heads / r.kv_heads)).div_ceil(PROMPT_PAIRS);
        go::<D>(
            &k.attn_prompt,
            s,
            [blocks, r.kv_heads, stride],
            PROMPT_PAIRS * 32,
            &a,
        )?;
    } else {
        // a block a chunk, its sub-chunks folded in order
        for v in [r.tiles, part_o, part_ml] {
            a.push(Arg::Ptr(v));
        }
        for v in [r.heads, r.kv_heads, l.ring, l.chunk, 0, stride] {
            a.push(Arg::I32(v as i32));
        }
        a.push(Arg::F32(scale));
        go::<D>(
            &k.attn_fold,
            s,
            [r.n_tiles, r.kv_heads, stride],
            threads,
            &a,
        )?;
    }
    let mut b: Vec<Arg> = Vec::with_capacity(12);
    for v in [part_o, part_ml, sink, gate, r.pos, out] {
        b.push(Arg::Ptr(v));
    }
    for v in [r.heads, l.window, l.chunk, 0, slots_rh, per] {
        b.push(Arg::I32(v as i32));
    }
    go::<D>(&k.merge, s, [r.rows * r.heads, 1, 1], HEAD_DIM, &b)
}

/// The ring the tiles assume: whole 64-key tiles (`Stage::load` never wraps
/// one), and a window plus the rows less one.
///
/// Upstream: `hip_attention.zig:237  pub fn ringFits`.
pub fn ring_fits(l: Layer, rows: u32) -> Result<(), Error> {
    if l.ring == 0 || l.ring % TILE_KEYS != 0 {
        return Err(Error::Inkling2RingTiles);
    }
    if u64::from(l.window) + u64::from(rows) > u64::from(l.ring) + 1 {
        return Err(Error::Inkling2RingShort);
    }
    Ok(())
}

/// Whether a global call runs a block a sub-chunk: few rows, and partials for
/// every row, head and sub-chunk.
///
/// Upstream: `hip_attention.zig:243  pub fn split`.
pub fn split(r: Rows, stride: u32, slots: usize) -> bool {
    r.rows <= SPLIT_ROWS
        && r.rows as usize * r.heads as usize * stride as usize * SUBS as usize <= slots
}

/// Chunks a sliding tile's keys span at most: its rows (4 pairs over `group`
/// heads) plus the window before them.
///
/// Upstream: `hip_attention.zig:248  pub fn tileChunks`.
pub fn tile_chunks(group: u32, l: Layer) -> u32 {
    ((TILE_PAIRS - 1) / group + l.window) / l.chunk + 2
}

/// Partials a (row, head) needs on a layer for positions below `context`: a
/// sliding row's window, every global chunk.
///
/// Upstream: `hip_attention.zig:253  pub fn slotsFor`.
pub fn slots_for(l: Layer, context: usize) -> u32 {
    if l.window > 0 {
        return (l.window - 1) / l.chunk + 2;
    }
    chunks(context - 1, l.chunk)
}

/// The key chunk block `z` of a tile reads (`tile.hpp`): a sliding tile counts
/// from its first row's first key.
///
/// Upstream: `hip_attention.zig:259  pub fn tileChunk`.
pub fn tile_chunk(l: Layer, first_pos: usize, z: usize) -> usize {
    if l.window > 0 {
        (((first_pos + 1).saturating_sub(l.window as usize)) / l.chunk as usize) + z
    } else {
        z
    }
}

/// The partial slot chunk `c` of a row at `pos` is stored in; `None` outside
/// the row's keys (stores nothing).
///
/// Upstream: `hip_attention.zig:264  pub fn partialSlot`.
pub fn partial_slot(l: Layer, c: usize, pos: usize) -> Option<usize> {
    let lo = if l.window > 0 {
        (pos + 1).saturating_sub(l.window as usize)
    } else {
        0
    };
    if c < lo / l.chunk as usize || c > pos / l.chunk as usize {
        return None;
    }
    Some(c - lo / l.chunk as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hip_device::test_support::{self, Mock};

    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");
    const TINY_MINI: &[u8] = include_bytes!("../tests/fixtures/tiny_mini_config.json");
    type K = Kernels<Mock>;
    const STREAM: u64 = 32;

    fn parsed(json: &[u8]) -> config::Text {
        let mut why = config::Why::default();
        config::parse(json, &mut why).expect("fixture parses").text
    }

    fn mocked() -> K {
        test_support::reset();
        K {
            mod_: 0,
            prep: 1,
            rel_tables: [2, 7, 8],
            attn: 3,
            attn_fold: 4,
            attn_prompt: 5,
            merge: 6,
        }
    }

    const NO_CACHE: Cache = Cache { k: 0, v: 0 };
    const FOUR_ROWS: Rows = Rows {
        rows: 4,
        heads: 24,
        kv_heads: 8,
        pos: 0,
        seg_of: 0,
        segs: 0,
        tiles: 0,
        n_tiles: 1,
        last_pos: 5000,
        streams: 1,
    };

    fn attend_call(kern: &K, r: Rows, l: Layer, stride: u32, slots: usize) -> Result<(), Error> {
        attend(
            kern, STREAM, r, l, stride, slots, 0, NO_CACHE, 0, 0, 0, 0, 0, 0,
        )
    }

    #[test]
    fn inkling2_hip_tiles_hold_4_pairs_cover_each_segments_pairs_and_never_span_two_streams() {
        // Upstream hip_attention_test.zig:8
        let mut out = [Tile::default(); 16];
        let segs = [
            Seg {
                row0: 0,
                n: 3,
                p0: 0,
                pad: 0,
                off: 0,
            },
            Seg {
                row0: 3,
                n: 1,
                p0: 900,
                pad: 0,
                off: 1 << 20,
            },
        ];
        let n = tiles(&segs, 3, &mut out).unwrap();
        assert_eq!(n, 4);
        assert_eq!(
            &out[..4],
            &[
                Tile { seg: 0, m0: 0 },
                Tile { seg: 0, m0: 4 },
                Tile { seg: 0, m0: 8 },
                Tile { seg: 1, m0: 0 },
            ]
        );
        assert_eq!(tiles(&segs, 3, &mut out[..3]), Err(Error::TooManyTiles));
        assert_eq!(tile_count(2048, 3), 1536);
        assert_eq!(std::mem::size_of::<Seg>(), 24);
    }

    #[test]
    fn inkling2_hip_rings_hold_whole_tiles_scratch_and_chunks_at_minis_1m_context() {
        // Upstream hip_attention_test.zig:19
        assert_eq!(chunks(1048575, GLOBAL_CHUNK), 64);
        assert_eq!(partial_bytes(1, 24, 64), 24 * 64 * 520);
        assert_eq!(table_bytes(2048, 24), 100_663_296);
        let s = Layer::sliding(1024, 2048);
        assert_eq!(s.ring, 3072);
        assert_eq!(s.cache_bytes(8), 3072 * 8 * 256);
        assert_eq!(Layer::global(131073).ring, 131136);
    }

    #[test]
    fn inkling2_hip_every_chunk_a_row_reads_has_a_partial_slot_and_a_tiles_blocks_reach_its_last_rows_chunk()
     {
        // Upstream hip_attention_test.zig:29
        let l = Layer::sliding(1024, 2048);
        for pos in [0usize, 1, 255, 256, 1023, 1024, 1025, 5000, 70001] {
            let lo = (pos + 1).saturating_sub(l.window as usize);
            for c in (lo / l.chunk as usize)..(pos / l.chunk as usize + 1) {
                assert!(partial_slot(l, c, pos).unwrap() < slots_for(l, pos + 1) as usize);
            }
            assert_eq!(partial_slot(l, pos / l.chunk as usize + 1, pos), None);
            for group in [1u32, 3, 6] {
                let last = pos + (TILE_PAIRS as usize - 1) / group as usize;
                assert!(
                    last / (l.chunk as usize) < tile_chunk(l, pos, tile_chunks(group, l) as usize)
                );
            }
        }
        let g = Layer::global(1 << 20);
        assert_eq!(slots_for(g, 1 << 20), 64);
        assert_eq!(partial_slot(g, 63, (1 << 20) - 1), Some(63));
    }

    #[test]
    fn inkling2_hip_the_dispatcher_picks_split_fold_or_prompt_by_rows_streams_and_partial_room() {
        // Upstream hip_attention_test.zig:69
        let kern = mocked();
        let mut row = Rows {
            rows: 1,
            heads: 24,
            kv_heads: 8,
            pos: 0,
            seg_of: 0,
            segs: 0,
            tiles: 0,
            n_tiles: 1,
            last_pos: 1048575,
            streams: 1,
        };
        let g = Layer::global(1048576);
        prep(
            &kern,
            STREAM,
            row,
            g,
            Prep {
                qk_clip: 22.63,
                rel_clip: 8.0,
                floor: 8192.0,
                alpha: 0.1,
                eps: 1e-6,
            },
            [0; 4],
            [0; 2],
            0,
            0,
            NO_CACHE,
        )
        .unwrap();
        rel_table(&kern, STREAM, row, 1024, 0, 0, 0).unwrap();
        let all = 24 * 64 * SUBS as usize;
        attend_call(&kern, row, g, 64, all).unwrap();
        assert_eq!(
            attend_call(&kern, row, g, 63, all),
            Err(Error::Inkling2Partials)
        );
        let ls = test_support::launches();
        assert_eq!(ls.len(), 4);
        assert_eq!(ls[0].grid, [1, 40, 1]);
        assert_eq!(ls[1].grid, [24, 1, 1]);
        assert_eq!(ls[2].grid, [1, 8, 64 * SUBS]);
        let blocks = [
            ls[0].block[0],
            ls[1].block[0],
            ls[2].block[0],
            ls[3].block[0],
        ];
        assert_eq!(blocks, [32, 256, 128, 128]);
        let which = [
            ls[0].function,
            ls[1].function,
            ls[2].function,
            ls[3].function,
        ];
        assert_eq!(which, [1, 2, 3, 6]);
        test_support::reset();
        let kern = mocked();
        attend_call(&kern, row, g, 64, all - 1).unwrap();
        row.rows = 130;
        row.streams = 2;
        row.n_tiles = 98;
        attend_call(&kern, row, g, 64, 130 * 24 * 64).unwrap();
        let ls = test_support::launches();
        let which = [
            ls[0].function,
            ls[1].function,
            ls[2].function,
            ls[3].function,
        ];
        assert_eq!(which, [5, 6, 4, 6]);
        assert_eq!(ls[0].grid, [1, 8, 64]);
        assert_eq!(ls[0].block[0], 256);
        assert_eq!(ls[2].grid, [98, 8, 64]);
        test_support::reset();
        let kern = mocked();
        let sl = Layer::sliding(1024, 2048);
        let stride = slots_for(sl, 1);
        attend_call(&kern, row, sl, stride, 130 * 24 * stride as usize).unwrap();
        let ls = test_support::launches();
        assert_eq!(ls[0].grid, [98, 8, 6]);
        assert_eq!(ls[0].function, 3);
    }

    #[test]
    fn inkling2_hip_attend_refuses_a_ring_that_is_not_whole_64_key_tiles_and_launches_nothing() {
        // Upstream hip_attention_test.zig:108
        let kern = mocked();
        let mut g = Layer::global(8192);
        g.ring = 8191;
        assert_eq!(
            attend_call(&kern, FOUR_ROWS, g, 1, 0),
            Err(Error::Inkling2RingTiles)
        );
        assert_eq!(test_support::count(), 0);
        g.ring = 8192;
        attend_call(&kern, FOUR_ROWS, g, 1, 4 * 24).unwrap();
        assert_eq!(test_support::count(), 2);
    }

    #[test]
    fn inkling2_hip_attend_refuses_a_sliding_ring_shorter_than_the_window_plus_the_calls_rows_less_one()
     {
        // Upstream hip_attention_test.zig:123
        let kern = mocked();
        let mut l = Layer::sliding(1024, 4);
        assert_eq!(l.ring, 1088);
        l.ring = 1024;
        assert_eq!(
            attend_call(&kern, FOUR_ROWS, l, slots_for(l, 1), 0),
            Err(Error::Inkling2RingShort)
        );
        assert_eq!(test_support::count(), 0);
        l.ring = 1088;
        attend_call(
            &kern,
            FOUR_ROWS,
            l,
            slots_for(l, 1),
            4 * 24 * slots_for(l, 1) as usize,
        )
        .unwrap();
        assert_eq!(test_support::count(), 2);
    }

    #[test]
    fn inkling2_hip_a_multi_stream_call_never_takes_the_one_stream_prompt_kernel_zero_streams_is_refused()
     {
        // Upstream hip_attention_test.zig:139
        let kern = mocked();
        let g = Layer::global(1048576);
        let mut row = Rows {
            rows: 70,
            heads: 24,
            kv_heads: 8,
            pos: 0,
            seg_of: 0,
            segs: 0,
            tiles: 0,
            n_tiles: 53,
            last_pos: 1048575,
            streams: 0,
        };
        let room = 70 * 24 * 64;
        assert_eq!(
            attend_call(&kern, row, g, 64, room),
            Err(Error::Inkling2Streams)
        );
        assert_eq!(test_support::count(), 0);
        row.streams = 3;
        attend_call(&kern, row, g, 64, room).unwrap();
        let ls = test_support::launches();
        assert_eq!([ls[0].function, ls[1].function], [4, 6]);
    }

    #[test]
    fn inkling2_hip_attend_refuses_partial_buffers_smaller_than_rows_x_heads_x_stride_before_any_launch()
     {
        // Upstream hip_attention_test.zig:155
        let kern = mocked();
        let sl = Layer::sliding(1024, 2048);
        let stride = slots_for(sl, 1);
        let row = Rows {
            rows: 16,
            heads: 24,
            kv_heads: 8,
            pos: 0,
            seg_of: 0,
            segs: 0,
            tiles: 0,
            n_tiles: 12,
            last_pos: 4095,
            streams: 2,
        };
        assert_eq!(
            attend_call(&kern, row, sl, stride, 16 * 24 * stride as usize - 1),
            Err(Error::Inkling2PartialRoom)
        );
        let g = Layer::global(1048576);
        let mut one = row;
        one.streams = 1;
        assert_eq!(
            attend_call(&kern, one, g, 64, 16 * 24 * 64 - 1),
            Err(Error::Inkling2PartialRoom)
        );
        assert_eq!(test_support::count(), 0);
        attend_call(&kern, row, sl, stride, 16 * 24 * stride as usize).unwrap();
        attend_call(&kern, one, g, 64, 16 * 24 * 64).unwrap();
        let ls = test_support::launches();
        let which = [
            ls[0].function,
            ls[1].function,
            ls[2].function,
            ls[3].function,
        ];
        assert_eq!(which, [3, 6, 5, 6]);
    }

    #[test]
    fn inkling2_hip_the_bias_table_launches_its_extents_kernel_minis_1024_or_tiny_minis_256_and_128_all_at_one_row_length()
     {
        // Upstream hip_attention_test.zig:175
        let kern = mocked();
        let row = Rows {
            rows: 3,
            heads: 4,
            kv_heads: 2,
            pos: 0,
            seg_of: 0,
            segs: 0,
            tiles: 0,
            n_tiles: 0,
            last_pos: 2,
            streams: 1,
        };
        for e in [1024u32, 256, 128] {
            rel_table(&kern, STREAM, row, e, 0, 0, 0).unwrap();
        }
        let ls = test_support::launches();
        assert_eq!([ls[0].function, ls[1].function, ls[2].function], [2, 7, 8]);
        for l in &ls {
            assert_eq!(l.grid, [12, 1, 1]);
            assert_eq!(l.block[0], 256);
        }
        assert_eq!(table_bytes(3, 4), 3 * 4 * 1024 * 2);
    }

    #[test]
    fn inkling2_hip_the_bias_table_refuses_an_extent_it_is_not_built_at_and_launches_nothing() {
        // Upstream hip_attention_test.zig:191
        let kern = mocked();
        let row = Rows {
            rows: 1,
            heads: 4,
            kv_heads: 2,
            pos: 0,
            seg_of: 0,
            segs: 0,
            tiles: 0,
            n_tiles: 0,
            last_pos: 0,
            streams: 1,
        };
        for e in [0u32, 64, 512, 2048, 1025] {
            assert_eq!(
                rel_table(&kern, STREAM, row, e, 0, 0, 0),
                Err(Error::UnsupportedRelExtent)
            );
        }
        assert_eq!(test_support::count(), 0);
    }

    #[test]
    fn inkling2_hip_each_layers_extent_from_the_config_minis_1024_and_tiny_minis_128_local_and_256_global()
     {
        // Upstream hip_attention_test.zig:213
        let text = parsed(MINI);
        let mut why = config::Why::default();
        for i in [0u32, 4, 5, 11, 23] {
            assert_eq!(layer_extent(&text, i, &mut why).unwrap(), 1024);
        }
        let tiny = parsed(TINY_MINI);
        for i in [0u32, 4, 6, 16] {
            assert_eq!(layer_extent(&tiny, i, &mut why).unwrap(), 128);
        }
        for i in [5u32, 11, 17] {
            assert_eq!(layer_extent(&tiny, i, &mut why).unwrap(), 256);
        }
    }

    #[test]
    fn inkling2_hip_a_layer_extent_with_no_table_kernel_is_refused_by_name_naming_it_and_the_1024_256_and_128_built()
     {
        // Upstream hip_attention_test.zig:222
        let mut text = parsed(MINI);
        for (e, i) in [(512u32, 5u32), (2048, 0), (64, 11)] {
            if i == 0 {
                text.window = e;
            } else {
                text.rel_extent = e;
            }
            let mut why = config::Why::default();
            assert_eq!(
                layer_extent(&text, i, &mut why),
                Err(Error::UnsupportedRelExtent)
            );
            assert!(
                why.text()
                    .contains(&format!("layer {i}'s relative-bias extent {e} "))
            );
            assert!(why.text().contains("1024, 256 and 128"));
        }
    }

    #[test]
    fn inkling2_hip_rel_table_refuses_every_extent_but_1024_256_and_128_launching_nothing_also_between_served_ones()
     {
        // Upstream hip_attention_test.zig:234
        let kern = mocked();
        let row = Rows {
            rows: 2,
            heads: 4,
            kv_heads: 2,
            pos: 0,
            seg_of: 0,
            segs: 0,
            tiles: 0,
            n_tiles: 0,
            last_pos: 1,
            streams: 1,
        };
        for e in [0u32, 1, 127, 129, 255, 257, 1023, 1025, u32::MAX] {
            assert_eq!(
                rel_table(&kern, STREAM, row, e, 0, 0, 0),
                Err(Error::UnsupportedRelExtent)
            );
            assert_eq!(extent_index(e), None);
        }
        assert_eq!(test_support::count(), 0);
        for (e, served) in [
            (1024u32, true),
            (512, false),
            (256, true),
            (0, false),
            (128, true),
            (129, false),
        ] {
            if served {
                rel_table(&kern, STREAM, row, e, 0, 0, 0).unwrap();
            } else {
                assert_eq!(
                    rel_table(&kern, STREAM, row, e, 0, 0, 0),
                    Err(Error::UnsupportedRelExtent)
                );
            }
        }
        let ls = test_support::launches();
        assert_eq!(ls.len(), 3);
        assert_eq!([ls[0].function, ls[1].function, ls[2].function], [2, 7, 8]);
    }

    #[test]
    fn inkling2_hip_every_layer_of_tiny_minis_text_config_takes_128_or_256_and_an_extent_with_no_table_names_layer_extent_and_the_three_built()
     {
        // Upstream hip_attention_test.zig:253
        let mut text = parsed(TINY_MINI);
        assert_eq!(text.layers, 18);
        for li in 0..18u32 {
            let mut why = config::Why::default();
            assert_eq!(
                layer_extent(&text, li, &mut why).unwrap(),
                if (li + 1) % 6 == 0 { 256 } else { 128 }
            );
            assert_eq!(why.text(), "");
        }
        text.rel_extent = 512;
        let mut why = config::Why::default();
        assert_eq!(
            layer_extent(&text, 17, &mut why),
            Err(Error::UnsupportedRelExtent)
        );
        assert_eq!(
            why.text(),
            "layer 17's relative-bias extent 512 has no HIP bias table: tf_ink2_rel_table is built at extents 1024, 256 and 128"
        );
        text.window = 129;
        let mut why = config::Why::default();
        assert_eq!(
            layer_extent(&text, 0, &mut why),
            Err(Error::UnsupportedRelExtent)
        );
        assert_eq!(
            why.text(),
            "layer 0's relative-bias extent 129 has no HIP bias table: tf_ink2_rel_table is built at extents 1024, 256 and 128"
        );
    }
}

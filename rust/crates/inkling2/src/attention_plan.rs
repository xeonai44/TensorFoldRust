//! Host-testable port of `zig/src/families/inkling2/metal_exl3/attention_plan.zig`
//! (340 lines) and its host tests `attention_test.zig` (395 lines).
//!
//! What is ported: Mini's attention geometry constants, the kernel argument ABI
//! structs (with their compile-time size checks), window/ring/tau layout helpers,
//! adaptive decode chunk sizing, prompt/decode dispatch planning, GQA 3:1 batched
//! launch planning, and the pure reference merge/tile arithmetic the host tests
//! compare against.
//!
//! Gaps (GPU-only, intentionally omitted): no Metal shaders are compiled or
//! dispatched, no `mtl::Buffer` or `ComputeEncoder` is created, and the
//! `error{Inkling2Partials}` set is surfaced as [`Error::Inkling2Partials`].

/// Upstream: `attention_plan.zig:4  pub const head_dim`.
pub const HEAD_DIM: u32 = 128;
/// Upstream: `attention_plan.zig:5  pub const d_rel`.
pub const D_REL: u32 = 16;
/// Upstream: `attention_plan.zig:6  pub const extent`.
pub const EXTENT: u32 = 1024;
/// Upstream: `attention_plan.zig:7  pub const tile_keys`.
pub const TILE_KEYS: u32 = 64;
/// Upstream: `attention_plan.zig:8  pub const sliding_chunk`.
pub const SLIDING_CHUNK: u32 = 32;
/// Upstream: `attention_plan.zig:9  pub const global_chunk`.
pub const GLOBAL_CHUNK: u32 = 16384;
/// Upstream: `attention_plan.zig:10  pub const global_sub`.
pub const GLOBAL_SUB: u32 = 1024;
/// Upstream: `attention_plan.zig:11  pub const subs`.
pub const SUBS: u32 = GLOBAL_CHUNK / GLOBAL_SUB;
/// Upstream: `attention_plan.zig:12  pub const split_rows`.
pub const SPLIT_ROWS: u32 = 64;
/// Upstream: `attention_plan.zig:13  pub const prompt_pairs`.
pub const PROMPT_PAIRS: u32 = 128;
/// Upstream: `attention_plan.zig:14  pub const prompt_threads`.
pub const PROMPT_THREADS: u32 = 256;
/// Upstream: `attention_plan.zig:15  pub const prefill_m5u_pairs`.
pub const PREFILL_M5U_PAIRS: u32 = 64;
/// Upstream: `attention_plan.zig:16  pub const prefill_m5u_threads`.
pub const PREFILL_M5U_THREADS: u32 = 128;
/// Upstream: `attention_plan.zig:17  pub const decode_threads`.
pub const DECODE_THREADS: u32 = 192;
/// Upstream: `attention_plan.zig:18  pub const decode_row_block`.
pub const DECODE_ROW_BLOCK: u32 = 2;
/// Upstream: `attention_plan.zig:19  pub const decode_min_chunk`.
pub const DECODE_MIN_CHUNK: u32 = 32;
/// Upstream: `attention_plan.zig:20  pub const decode_tile_keys`.
pub const DECODE_TILE_KEYS: u32 = 32;
/// Upstream: `attention_plan.zig:21  pub const decode_cap_pos`.
pub const DECODE_CAP_POS: u32 = 4096;
/// Upstream: `attention_plan.zig:22  pub const decode_base_stride`.
pub const DECODE_BASE_STRIDE: u32 = 64;
/// Upstream: `attention_plan.zig:23  pub const decode_chunk_min_cap`.
pub const DECODE_CHUNK_MIN_CAP: u32 = 64;
/// Upstream: `attention_plan.zig:24  pub const max_decode_stride`.
pub const MAX_DECODE_STRIDE: u32 = 1024;
/// Upstream: `attention_plan.zig:25  pub const merge_threads`.
pub const MERGE_THREADS: u32 = HEAD_DIM;
/// Upstream: `attention_plan.zig:26  pub const rel_table_threads`.
pub const REL_TABLE_THREADS: u32 = 256;
/// Upstream: `attention_plan.zig:27  pub const max_slots`.
pub const MAX_SLOTS: usize = 8;
/// Upstream: `attention_plan.zig:28  pub const max_kv_targets`.
pub const MAX_KV_TARGETS: usize = 64;
/// Upstream: `attention_plan.zig:29  pub const max_batched_segments`.
pub const MAX_BATCHED_SEGMENTS: usize = 64;
/// Upstream: `attention_plan.zig:30  pub const gqa3_threads`.
pub const GQA3_THREADS: u32 = 32;
/// Upstream: `attention_plan.zig:31  pub const gqa3_direct_threads`.
pub const GQA3_DIRECT_THREADS: u32 = 128;
/// Upstream: `attention_plan.zig:32  pub const direct_max_chunks`.
pub const DIRECT_MAX_CHUNKS: u32 = 33;
/// Upstream: `attention_plan.zig:33  pub const direct_small_row_chunks`.
pub const DIRECT_SMALL_ROW_CHUNKS: u32 = 8;
/// Upstream: `attention_plan.zig:34  pub const direct_min_rows_wide`.
pub const DIRECT_MIN_ROWS_WIDE: u32 = 4;
/// Upstream: `attention_plan.zig:86  pub const w4_min_keys`.
pub const W4_MIN_KEYS: u32 = 4096;
/// Upstream: `attention_plan.zig:104  pub const rel_table_v4_threads`.
pub const REL_TABLE_V4_THREADS: usize = 128;

/// One segment of a batched decode.
///
/// Upstream: `attention_plan.zig:36  pub const Seg`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seg {
    pub row0: i32,
    pub n: i32,
    pub p0: i32,
    pub pad: i32,
    pub off: i64,
}

/// A batched segment's K/V targets.
///
/// Upstream: `attention_plan.zig:37  pub const BatchedSeg`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchedSeg {
    pub k_cache: u64,
    pub v_cache: u64,
    pub row0: i32,
    pub n: i32,
    pub p0: i32,
    pub ring: u32,
}

/// One slot's ring metadata.
///
/// Upstream: `attention_plan.zig:38  pub const SlotMeta`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotMeta {
    pub ring: u32,
    pub chunk: u32,
    pub chunk_max: u32,
    pub pad1: u32,
}

/// Q/K/V prep arguments.
///
/// Upstream: `attention_plan.zig:39  pub const PrepArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrepArgs {
    pub heads: u32,
    pub kv_heads: u32,
    pub ring: u32,
    pub global: u32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub floor_pos: f32,
    pub alpha: f32,
    pub eps: f32,
}

/// Multi-slot Q/K/V prep arguments.
///
/// Upstream: `attention_plan.zig:50  pub const PrepSlotsArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrepSlotsArgs {
    pub heads: u32,
    pub kv_heads: u32,
    pub global: u32,
    pub n_slots: u32,
    pub rings: [u32; MAX_SLOTS],
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub floor_pos: f32,
    pub alpha: f32,
    pub eps: f32,
}

/// Decode attention arguments.
///
/// Upstream: `attention_plan.zig:62  pub const AttnArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttnArgs {
    pub heads: u32,
    pub kv_heads: u32,
    pub ring: u32,
    pub window: u32,
    pub chunk: u32,
    pub c0: u32,
    pub chunks: u32,
    pub scale: f32,
    pub rows: u32,
    pub chunk_max: u32,
}

/// Multi-slot decode attention arguments.
///
/// Upstream: `attention_plan.zig:74  pub const AttnSlotsArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttnSlotsArgs {
    pub heads: u32,
    pub kv_heads: u32,
    pub window: u32,
    pub c0: u32,
    pub chunks: u32,
    pub n_slots: u32,
    pub scale: f32,
    pub rows: u32,
    pub slots: [SlotMeta; MAX_SLOTS],
}

/// Partial-merge arguments.
///
/// Upstream: `attention_plan.zig:85  pub const MergeArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MergeArgs {
    pub heads: u32,
    pub window: u32,
    pub chunk: u32,
    pub c0: u32,
    pub chunks: u32,
    pub subs: u32,
    pub chunk_max: u32,
}

/// Prompt attention arguments.
///
/// Upstream: `attention_plan.zig:87  pub const PromptArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PromptArgs {
    pub heads: u32,
    pub kv_heads: u32,
    pub ring: u32,
    pub window: u32,
    pub chunk: u32,
    pub c0: u32,
    pub chunks: u32,
    pub scale: f32,
}

/// Sliding-window prompt attention arguments with persisted prefix.
///
/// Upstream: `attention_plan.zig:88  pub const SwaPromptArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SwaPromptArgs {
    pub heads: u32,
    pub kv_heads: u32,
    pub ring: u32,
    pub window: u32,
    pub chunk: u32,
    pub c0: u32,
    pub chunks: u32,
    pub scale: f32,
    pub persist_lo: u32,
    pub swa_stride: u32,
    pub pad0: u32,
    pub pad1: u32,
}

/// Relative-bias table construction arguments.
///
/// Upstream: `attention_plan.zig:89  pub const RelTableFromRawArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RelTableFromRawArgs {
    pub heads: u32,
    pub global: u32,
    pub rel_clip: f32,
    pub floor_pos: f32,
    pub alpha: f32,
}

/// Batched relative-bias table construction arguments.
///
/// Upstream: `attention_plan.zig:96  pub const RelTableFromRawV4Args`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RelTableFromRawV4Args {
    pub rows: u32,
    pub heads: u32,
    pub global: u32,
    pub rel_clip: f32,
    pub floor_pos: f32,
    pub alpha: f32,
}

/// One K/V target of a batched visit.
///
/// Upstream: `attention_plan.zig:105  pub const KvTarget`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvTarget {
    pub kc: u64,
    pub vc: u64,
    pub row0: u32,
    pub ring: u32,
}

/// Static KV short-conv + Q/K/V prep fusion arguments.
///
/// Upstream: `attention_plan.zig:111  pub const StaticKvConvPrepArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StaticKvConvPrepArgs {
    pub heads: u32,
    pub kv_heads: u32,
    pub global: u32,
    pub write_rel: u32,
    pub n_segs: u32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub floor_pos: f32,
    pub alpha: f32,
    pub eps: f32,
}

// Upstream's comptime block, attention_plan.zig:123.
const _: () = assert!(
    std::mem::size_of::<Seg>() == 24
        && std::mem::size_of::<PrepArgs>() == 36
        && std::mem::size_of::<AttnArgs>() == 40
);
const _: () = assert!(
    std::mem::size_of::<MergeArgs>() == 28
        && std::mem::size_of::<PromptArgs>() == 32
        && std::mem::size_of::<SwaPromptArgs>() == 48
);
const _: () = assert!(
    std::mem::size_of::<SlotMeta>() == 16
        && std::mem::size_of::<PrepSlotsArgs>() == 68
        && std::mem::size_of::<AttnSlotsArgs>() == 160
        && std::mem::offset_of!(AttnSlotsArgs, slots) == 32
);
const _: () = assert!(
    std::mem::size_of::<RelTableFromRawArgs>() == 20
        && std::mem::size_of::<RelTableFromRawV4Args>() == 24
        && std::mem::size_of::<KvTarget>() == 24
        && std::mem::size_of::<StaticKvConvPrepArgs>() == 40
);
const _: () = assert!(MAX_KV_TARGETS * std::mem::size_of::<KvTarget>() <= 4096);
const _: () = assert!(
    std::mem::size_of::<BatchedSeg>() == 32
        && MAX_BATCHED_SEGMENTS * std::mem::size_of::<BatchedSeg>() <= 4096
);

/// Whether `TF_INK_FUSE_KV_CONV_PREP` can fuse static KV short-conv with
/// Q/K/V prep for this visit.
///
/// Upstream: `attention_plan.zig:133  pub fn canFuseKvConvPrep`.
pub fn can_fuse_kv_conv_prep(
    enabled: bool,
    is_static: bool,
    n_segs: usize,
    total_rows: usize,
    window_rows: usize,
    is_ordered: bool,
) -> bool {
    enabled
        && is_static
        && (n_segs > 1 || total_rows <= window_rows)
        && !is_ordered
        && n_segs > 0
        && n_segs <= MAX_KV_TARGETS
}

/// One attention layer's geometry.
///
/// Upstream: `attention_plan.zig:137  pub const Layer`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layer {
    pub window: u32,
    pub ring: u32,
    pub chunk: u32,
    pub tau: bool,
}

impl Layer {
    /// A sliding-window layer.
    ///
    /// Upstream: `attention_plan.zig:142  pub fn sliding`.
    pub fn sliding(window: u32, rows: u32) -> Layer {
        Layer {
            window,
            ring: ring_for(window, rows),
            chunk: SLIDING_CHUNK,
            tau: false,
        }
    }

    /// A global layer sized for `capacity` keys.
    ///
    /// Upstream: `attention_plan.zig:145  pub fn global`.
    pub fn global(capacity: u32) -> Layer {
        Layer {
            window: 0,
            ring: (capacity as usize).next_multiple_of(TILE_KEYS as usize) as u32,
            chunk: global_chunk(capacity),
            tau: true,
        }
    }

    /// The K/V bytes a layer's ring holds (`kv` heads).
    ///
    /// Upstream: `attention_plan.zig:148  pub fn cacheBytes`.
    pub fn cache_bytes(self: Layer, kv: usize) -> usize {
        self.ring as usize * kv * HEAD_DIM as usize * 2
    }
}

/// The Q/K/V prep constants.
///
/// Upstream: `attention_plan.zig:152  pub const Prep`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prep {
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub floor: f32,
    pub alpha: f32,
    pub eps: f32,
}

impl Default for Prep {
    fn default() -> Prep {
        Prep {
            qk_clip: 22.627_417,
            rel_clip: 8.0,
            floor: 8192.0,
            alpha: 0.1,
            eps: 1e-6,
        }
    }
}

/// One decode/prompt row's heads and last position.
///
/// Upstream: `attention_plan.zig:153  pub const Rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub rows: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub last_pos: u32,
    pub streams: u32,
}

impl Default for Rows {
    fn default() -> Rows {
        Rows {
            rows: 0,
            heads: 24,
            kv_heads: 8,
            last_pos: 0,
            streams: 1,
        }
    }
}

/// The fewest keys a slot that fits `capacity` in 64 slots; any whole number
/// of 1,024-key folds gives the same bits.
///
/// Upstream: `attention_plan.zig:156  pub fn globalChunk`.
pub fn global_chunk(capacity: u32) -> u32 {
    let mut chunk: u32 = GLOBAL_SUB;
    while chunk as u64 * 64 < capacity as u64 && chunk < GLOBAL_CHUNK {
        chunk *= 2;
    }
    chunk
}

/// Adaptive per-row split-KV chunk size for global decode saturating cores
/// across all context lengths.
///
/// Upstream: `attention_plan.zig:163  pub fn decodeChunk`.
pub fn decode_chunk(last_pos: usize, stride: u32) -> u32 {
    decode_chunk_capped(last_pos, stride, 0)
}

/// Global decode split-KV chunk size with an optional ceiling applied at
/// position >= 4096 while fitting within `stride`.
///
/// Upstream: `attention_plan.zig:168  pub fn decodeChunkCapped`.
pub fn decode_chunk_capped(last_pos: usize, stride: u32, chunk_max: u32) -> u32 {
    assert!(stride > 0);
    let base_cap: u32 = if chunk_max > 0 {
        stride.min(DECODE_BASE_STRIDE)
    } else {
        stride
    };
    let mut chunk: u32 = DECODE_MIN_CHUNK;
    while chunk < GLOBAL_CHUNK
        && (last_pos / chunk as usize) as u64 >= base_cap as u64
    {
        chunk *= 2;
    }
    if chunk_max > 0 && last_pos >= DECODE_CAP_POS as usize && chunk > chunk_max {
        chunk = chunk_max;
    }
    while chunk < GLOBAL_CHUNK && last_pos / chunk as usize >= stride as usize {
        chunk *= 2;
    }
    chunk
}

/// Upper bound on active global decode chunks across every position
/// `0..=max_pos` for grid trimming.
///
/// Upstream: `attention_plan.zig:179  pub fn activeGlobalChunks`.
pub fn active_global_chunks(max_pos: usize, stride: u32, chunk_max: u32) -> u32 {
    assert!(stride > 0);
    if chunk_max == 0 {
        return stride;
    }
    let cap_need: usize = max_pos / chunk_max as usize + 1;
    (stride as usize).min((DECODE_BASE_STRIDE as usize).max(cap_need)) as u32
}

/// The ring slots a sliding layer needs for `rows` rows.
///
/// Upstream: `attention_plan.zig:186  pub fn ringFor`.
pub fn ring_for(window: u32, rows: u32) -> u32 {
    (window as usize + rows as usize - 1).next_multiple_of(TILE_KEYS as usize) as u32
}

/// Chunks needed for `last_pos`.
///
/// Upstream: `attention_plan.zig:189  pub fn chunks`.
pub fn chunks(last_pos: usize, chunk: u32) -> u32 {
    (last_pos / chunk as usize + 1) as u32
}

/// Slots a layer needs at `context`.
///
/// Upstream: `attention_plan.zig:192  pub fn slotsFor`.
pub fn slots_for(l: Layer, context: usize) -> u32 {
    if l.window > 0 {
        return (l.window - 1) / l.chunk + 2;
    }
    if l.chunk == 0 {
        return chunks(context - 1, GLOBAL_CHUNK);
    }
    chunks(context - 1, l.chunk)
}

/// Whether decode can stay in the per-row split path.
///
/// Upstream: `attention_plan.zig:197  pub fn split`.
pub fn split(r: Rows, stride: u32, slots: usize) -> bool {
    r.rows <= SPLIT_ROWS
        && r.rows as usize * r.heads as usize * stride as usize * SUBS as usize <= slots
}

/// Whether a row batch takes the prompt path.
///
/// Upstream: `attention_plan.zig:200  pub fn usePrompt`.
pub fn use_prompt(r: Rows, l: Layer, stride: u32, slots: usize) -> bool {
    if r.streams != 1 {
        return false;
    }
    if l.window > 0 {
        return r.rows > SPLIT_ROWS || slots_for(l, r.last_pos as usize + 1) as usize > stride as usize;
    }
    !split(r, stride, slots)
}

/// The partial slot a chunk lands in, if any.
///
/// Upstream: `attention_plan.zig:205  pub fn partialSlot`.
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

/// Relative-bias table bytes.
///
/// Upstream: `attention_plan.zig:210  pub fn tableBytes`.
pub fn table_bytes(rows: usize, heads: u32) -> usize {
    rows * heads as usize * EXTENT as usize * 2
}

/// Partial attention buffer bytes.
///
/// Upstream: `attention_plan.zig:213  pub fn partialBytes`.
pub fn partial_bytes(rows: usize, heads: u32, n_chunks: u32) -> usize {
    rows * heads as usize * n_chunks as usize * (HEAD_DIM as usize * 4 + 8)
}

/// Whether the heads/kv-heads ratio is exactly 3:1.
///
/// Upstream: `attention_plan.zig:217  pub fn useGqa3`.
pub fn use_gqa3(r: Rows) -> bool {
    r.kv_heads > 0 && r.heads == 3 * r.kv_heads
}

/// Active chunks for one row position.
///
/// Upstream: `attention_plan.zig:221  pub fn rowActiveChunks`.
pub fn row_active_chunks(
    pos: u32,
    window: u32,
    layer_chunk: u32,
    stride: u32,
    chunk_max: u32,
) -> u32 {
    if window > 0 {
        let lo: u32 = (pos + 1).saturating_sub(window);
        return pos / layer_chunk - lo / layer_chunk + 1;
    }
    let c = decode_chunk_capped(pos as usize, stride, chunk_max);
    pos / c + 1
}

/// Active chunks for a segment of rows starting at `pos0`.
///
/// Upstream: `attention_plan.zig:230  pub fn segActiveChunks`.
pub fn seg_active_chunks(
    pos0: u32,
    rows: u32,
    window: u32,
    layer_chunk: u32,
    stride: u32,
    chunk_max: u32,
) -> u32 {
    let mut best: u32 = 1;
    for i in 0..rows {
        let pos = pos0 + i;
        best = best.max(row_active_chunks(pos, window, layer_chunk, stride, chunk_max));
    }
    best.min(stride)
}

/// Direct GQA3 attention mode.
///
/// Upstream: `attention_plan.zig:239  pub const DirectMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectMode {
    None,
    Direct1,
    Direct4,
}

/// Selects 0-ULP single-pass direct GQA3 attention (0B-TG 1-chunk or
/// 6.1KB-TG 4-SG wave-folded).
///
/// Upstream: `attention_plan.zig:242  pub fn directMode`.
pub fn direct_mode(total_rows: u32, max_chunks: u32, heads: u32, kv_heads: u32) -> DirectMode {
    if total_rows == 0 || max_chunks == 0 || kv_heads == 0 || heads != 3 * kv_heads {
        return DirectMode::None;
    }
    if max_chunks == 1 {
        return DirectMode::Direct1;
    }
    if max_chunks <= DIRECT_MAX_CHUNKS
        && (total_rows >= DIRECT_MIN_ROWS_WIDE || max_chunks <= DIRECT_SMALL_ROW_CHUNKS)
    {
        return DirectMode::Direct4;
    }
    DirectMode::None
}

/// One batched segment's spec.
///
/// Upstream: `attention_plan.zig:249  pub const BatchedSegSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedSegSpec {
    pub rows: u32,
    pub pos0: u32,
    pub last_pos: u32,
    pub layer: Layer,
}

/// A planned batched GQA 3:1 decode launch.
///
/// Upstream: `attention_plan.zig:256  pub const BatchedLaunch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedLaunch {
    pub total_rows: u32,
    pub window: u32,
    pub chunk: u32,
    pub tau: bool,
    pub max_chunks: u32,
    pub grid: [u32; 3],
    pub threads: u32,
    pub merge_grid: [u32; 3],
}

/// Plans one batched GQA 3:1 decode launch when >= 2 segments share
/// window/tau (and chunk for sliding).
///
/// Upstream: `attention_plan.zig:268  pub fn planBatched`.
pub fn plan_batched(
    segs: &[BatchedSegSpec],
    heads: u32,
    kv_heads: u32,
    stride: u32,
    chunk_max: u32,
) -> Option<BatchedLaunch> {
    if segs.len() < 2 || segs.len() > MAX_BATCHED_SEGMENTS || stride == 0 {
        return None;
    }
    if !use_gqa3(Rows {
        rows: 1,
        heads,
        kv_heads,
        last_pos: 0,
        streams: 1,
    }) {
        return None;
    }
    let first = segs[0].layer;
    let mut total_rows: u32 = 0;
    let mut max_chunks: u32 = 0;
    for seg in segs {
        if seg.rows == 0 || seg.layer.ring == 0 {
            return None;
        }
        if seg.layer.window != first.window || seg.layer.tau != first.tau {
            return None;
        }
        if first.window > 0 && seg.layer.chunk != first.chunk {
            return None;
        }
        let need = slots_for(seg.layer, seg.last_pos as usize + 1);
        if need > stride {
            return None;
        }
        let act = seg_active_chunks(
            seg.pos0,
            seg.rows,
            seg.layer.window,
            seg.layer.chunk,
            stride,
            chunk_max,
        );
        if act == 0 || act > stride {
            return None;
        }
        total_rows += seg.rows;
        max_chunks = max_chunks.max(act);
    }
    Some(BatchedLaunch {
        total_rows,
        window: first.window,
        chunk: if first.window == 0 { 0 } else { first.chunk },
        tau: first.tau,
        max_chunks,
        grid: [total_rows * kv_heads, max_chunks, 1],
        threads: GQA3_THREADS,
        merge_grid: [total_rows * heads, 1, 1],
    })
}

/// The chosen attention path.
///
/// Upstream: `attention_plan.zig:297  pub const Path`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Decode,
    DecodeGqa,
    Prompt,
}

/// Optional dispatch switches.
///
/// Upstream: `attention_plan.zig:298  pub const AttendOpts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttendOpts {
    pub decode_chunk_max: u32,
    pub prefill_m5u: bool,
    pub prefill_w4: bool,
    pub gqa3: bool,
}

/// A planned attention launch.
///
/// Upstream: `attention_plan.zig:299  pub const Launch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub path: Path,
    pub grid: [u32; 3],
    pub threads: u32,
    pub merge_grid: [u32; 3],
    pub partials_rh: u32,
    pub subs: u32,
    pub w4_sub: bool,
}

/// The attention planner's refusals.
///
/// Upstream: `error{Inkling2Partials}` (attention_plan.zig:300).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Inkling2Partials,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Inkling2Partials")
    }
}

impl std::error::Error for Error {}

/// Plan an attention launch with default options.
///
/// Upstream: `attention_plan.zig:300  pub fn attend`.
///
/// # Errors
/// [`Error::Inkling2Partials`] when the layer needs more partial slots than
/// `stride` holds.
pub fn attend(r: Rows, l: Layer, stride: u32, slots: usize) -> Result<Launch, Error> {
    attend_with(r, l, stride, slots, AttendOpts::default())
}

/// Plan an attention launch with explicit options.
///
/// Upstream: `attention_plan.zig:303  pub fn attendWith`.
///
/// # Errors
/// [`Error::Inkling2Partials`] when the layer needs more partial slots than
/// `stride` holds.
pub fn attend_with(
    r: Rows,
    l: Layer,
    stride: u32,
    slots: usize,
    opts: AttendOpts,
) -> Result<Launch, Error> {
    let prompt = use_prompt(r, l, stride, slots);
    let need = if prompt && l.window > 0 {
        1
    } else {
        slots_for(l, r.last_pos as usize + 1)
    };
    if need > stride {
        return Err(Error::Inkling2Partials);
    }
    let merge_grid = [r.rows * r.heads, 1, 1];
    if prompt {
        let use_m5u = opts.prefill_m5u || opts.prefill_w4;
        let pairs: u32 = if use_m5u {
            PREFILL_M5U_PAIRS
        } else {
            PROMPT_PAIRS
        };
        let threads: u32 = if use_m5u {
            PREFILL_M5U_THREADS
        } else {
            PROMPT_THREADS
        };
        let blocks = (r.rows * (r.heads / r.kv_heads)).div_ceil(pairs);
        if l.window == 0
            && opts.prefill_w4
            && r.last_pos as usize + 1 >= W4_MIN_KEYS as usize
            && l.chunk > GLOBAL_SUB
        {
            let total_subs = chunks(r.last_pos as usize, GLOBAL_SUB);
            if total_subs <= stride {
                return Ok(Launch {
                    path: Path::Prompt,
                    grid: [blocks, r.kv_heads, total_subs],
                    threads: PREFILL_M5U_THREADS,
                    merge_grid,
                    partials_rh: stride,
                    subs: l.chunk / GLOBAL_SUB,
                    w4_sub: true,
                });
            }
        }
        let parts: u32 = if l.window > 0 { 1 } else { stride };
        let grid_z: u32 = if l.window > 0 {
            1
        } else if opts.prefill_m5u {
            need
        } else {
            parts
        };
        return Ok(Launch {
            path: Path::Prompt,
            grid: [blocks, r.kv_heads, grid_z],
            threads,
            merge_grid,
            partials_rh: parts,
            subs: 1,
            w4_sub: false,
        });
    }
    if opts.gqa3 && use_gqa3(r) {
        let pos0: u32 = (r.last_pos + 1).saturating_sub(r.rows);
        let act = seg_active_chunks(
            pos0,
            r.rows,
            l.window,
            l.chunk,
            stride,
            opts.decode_chunk_max,
        );
        return Ok(Launch {
            path: Path::DecodeGqa,
            grid: [r.rows * r.kv_heads, act, 1],
            threads: GQA3_THREADS,
            merge_grid,
            partials_rh: stride,
            subs: 1,
            w4_sub: false,
        });
    }
    let row_blocks = r.rows.div_ceil(DECODE_ROW_BLOCK);
    let grid_chunks: u32 = if opts.decode_chunk_max == 0 {
        stride
    } else if l.window > 0 {
        stride.min(slots_for(l, r.last_pos as usize + 1))
    } else {
        active_global_chunks(r.last_pos as usize, stride, opts.decode_chunk_max)
    };
    Ok(Launch {
        path: Path::Decode,
        grid: [r.kv_heads, grid_chunks, row_blocks],
        threads: DECODE_THREADS,
        merge_grid,
        partials_rh: stride,
        subs: 1,
        w4_sub: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tau(pos: usize) -> f64 {
        1.0 + 0.1 * ((pos as f64 + 1.0) / 8192.0).max(1.0).ln()
    }

    /// Mirrors `attention_test.zig:10`.
    #[test]
    fn inkling2_metal_abi_matches_the_shaders() {
        assert_eq!(std::mem::size_of::<Seg>(), 24);
        assert_eq!(std::mem::size_of::<PrepArgs>(), 36);
        assert_eq!(std::mem::size_of::<AttnArgs>(), 40);
        assert_eq!(std::mem::size_of::<AttnSlotsArgs>(), 160);
        assert_eq!(std::mem::size_of::<MergeArgs>(), 28);
        assert_eq!(std::mem::size_of::<PromptArgs>(), 32);
        assert_eq!(std::mem::size_of::<RelTableFromRawArgs>(), 20);
        assert_eq!(std::mem::size_of::<KvTarget>(), 24);
        assert_eq!(std::mem::size_of::<StaticKvConvPrepArgs>(), 40);
        let rows = Rows {
            rows: 1,
            ..Rows::default()
        };
        assert_eq!(rows.heads, 24);
        assert_eq!(rows.kv_heads, 8);
        assert_eq!(Prep::default().floor, 8192.0);
    }

    /// Mirrors `attention_test.zig:25`.
    #[test]
    fn inkling2_metal_mini_ring_and_window_boundaries() {
        assert_eq!(ring_for(1024, 1), 1024);
        assert_eq!(ring_for(1024, 2), 1088);
        assert_eq!(Layer::sliding(1024, 2048).ring, 3072);
        let l = Layer::sliding(1024, 1);
        assert_eq!(slots_for(l, 1048576), 33);
        assert_eq!(partial_slot(l, 31, 1023), Some(31));
        assert_eq!(partial_slot(l, 32, 1023), None);
        assert_eq!(partial_slot(l, 32, 1024), Some(32));
        assert_eq!(partial_slot(l, 63, 2047), Some(31));
        assert_eq!(8191usize % 1024, 1023);
        assert_eq!(8192usize % 8192, 0);
    }

    /// Mirrors `attention_test.zig:39`.
    #[test]
    fn inkling2_metal_tau_starts_strictly_above_its_8192_floor() {
        assert_eq!(tau(0), 1.0);
        assert_eq!(tau(8191), 1.0);
        assert!(tau(8192) > 1.0);
        let want = 1.0 + 0.1 * 2f64.ln();
        assert!((tau(16383) - want).abs() < 1e-15);
    }

    /// Mirrors `attention_test.zig:46`.
    #[test]
    fn inkling2_metal_decode_and_prompt_dispatch_geometry() {
        let sl = Layer::sliding(1024, 8);
        let sr = Rows {
            rows: 8,
            last_pos: 4095,
            streams: 2,
            ..Rows::default()
        };
        let sd = attend(sr, sl, 33, 8 * 24 * 33).unwrap();
        assert_eq!(sd.path, Path::Decode);
        assert_eq!(sd.grid, [8, 33, 4]);
        assert_eq!(sd.merge_grid, [192, 1, 1]);
        assert_eq!(sd.threads, 192);
        let gl = Layer::global(1048576);
        assert_eq!(gl.chunk, 16384);
        assert_eq!(Layer::global(65536).chunk, 1024);
        assert_eq!(Layer::global(262144).chunk, 4096);
        assert_eq!(decode_chunk(1023, 64), 32);
        assert_eq!(decode_chunk(2047, 64), 32);
        assert_eq!(decode_chunk(2048, 64), 64);
        assert_eq!(decode_chunk(8191, 64), 128);
        assert_eq!(decode_chunk(32767, 64), 512);
        assert_eq!(decode_chunk(1048575, 64), 16384);
        let one = Rows {
            rows: 1,
            last_pos: 1048575,
            ..Rows::default()
        };
        let gd = attend(one, gl, 64, 24 * 64 * SUBS as usize - 1).unwrap();
        assert_eq!(gd.path, Path::Prompt);
        assert_eq!(gd.grid, [1, 8, 64]);
        assert_eq!(gd.threads, 256);
        let streamed = Rows {
            rows: 1,
            last_pos: 1048575,
            streams: 2,
            ..Rows::default()
        };
        let scalar = attend(streamed, gl, 64, 0).unwrap();
        assert_eq!(scalar.path, Path::Decode);
        assert_eq!(scalar.grid, [8, 64, 1]);
        let nine = attend(
            Rows {
                rows: 9,
                last_pos: 1048575,
                ..Rows::default()
            },
            gl,
            64,
            9 * 24 * 64 * SUBS as usize,
        )
        .unwrap();
        assert_eq!(nine.grid, [8, 64, 5]);
        let sixteen = attend(
            Rows {
                rows: 16,
                last_pos: 1048575,
                ..Rows::default()
            },
            gl,
            64,
            16 * 24 * 64 * SUBS as usize,
        )
        .unwrap();
        assert_eq!(sixteen.grid, [8, 64, 8]);
        assert_eq!(attend(streamed, gl, 63, 0), Err(Error::Inkling2Partials));
        let prompt = attend(
            Rows {
                rows: 130,
                last_pos: 20000,
                ..Rows::default()
            },
            gl,
            2,
            130 * 24 * 2,
        )
        .unwrap();
        assert_eq!(prompt.path, Path::Prompt);
        assert_eq!(prompt.grid, [4, 8, 2]); // ceil(130 * 3 / 128)
        let sl_prompt = attend(
            Rows {
                rows: 512,
                last_pos: 20000,
                ..Rows::default()
            },
            Layer::sliding(1024, 512),
            64,
            0,
        )
        .unwrap();
        assert_eq!(sl_prompt.path, Path::Prompt);
        assert_eq!(sl_prompt.grid, [12, 8, 1]);
        assert_eq!(sl_prompt.partials_rh, 1);
        let sl_mid = attend(
            Rows {
                rows: 40,
                last_pos: 20000,
                ..Rows::default()
            },
            Layer::sliding(1024, 40),
            2,
            0,
        )
        .unwrap();
        assert_eq!(sl_mid.path, Path::Prompt);
        assert_eq!(sl_mid.partials_rh, 1);
        let sl_decode = attend(
            Rows {
                rows: 32,
                last_pos: 20000,
                ..Rows::default()
            },
            Layer::sliding(1024, 32),
            64,
            0,
        )
        .unwrap();
        assert_eq!(sl_decode.path, Path::Decode);
    }

    fn round_bf16(x: f32) -> f32 {
        let u = x.to_bits();
        if (u & 0x7f80_0000) == 0x7f80_0000 {
            if (u & 0x007f_ffff) != 0 {
                return f32::from_bits((u & 0xffff_0000) | 0x0040_0000);
            }
            return x;
        }
        let r = u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1);
        f32::from_bits(r & 0xffff_0000)
    }

    struct Partial {
        m: f32,
        l: f32,
        o: f32,
    }

    fn scalar_chunk_partial(scores_log2: &[f32], vals: &[f32], from: usize, to: usize) -> Partial {
        let mut top = f32::NEG_INFINITY;
        let mut total: f32 = 0.0;
        let mut acc: f32 = 0.0;
        for kp in from..to {
            let s = scores_log2[kp];
            let next = top.max(s);
            let a0 = (top - next).exp2();
            let b0 = round_bf16((s - next).exp2());
            total = total * a0 + b0;
            acc = acc * a0 + b0 * vals[kp];
            top = next;
        }
        Partial {
            m: top,
            l: total,
            o: acc,
        }
    }

    fn merge_ordered(
        scores_log2: &[f32],
        vals: &[f32],
        pos: usize,
        stride: u32,
        chunk_max: u32,
        sink_log2: f32,
        gate: f32,
    ) -> f32 {
        let chunk = decode_chunk_capped(pos, stride, chunk_max);
        let mut mm = f32::NEG_INFINITY;
        let mut ll: f32 = 0.0;
        let mut o: f32 = 0.0;
        let last_c = pos / chunk as usize;
        for c in 0..=last_c {
            let from = c * chunk as usize;
            let to = (pos + 1).min((c + 1) * chunk as usize);
            let part = scalar_chunk_partial(scores_log2, vals, from, to);
            let mn = mm.max(part.m);
            let x = (mm - mn).exp2();
            let y = (part.m - mn).exp2();
            ll = ll * x + part.l * y;
            o = o * x + part.o * y;
            mm = mn;
        }
        let mf = mm.max(sink_log2);
        let a0 = (mm - mf).exp2();
        let out = o * a0 / (ll * a0 + (sink_log2 - mf).exp2());
        round_bf16(out * (1.0 / (1.0 + (-gate).exp())))
    }

    /// Mirrors `attention_test.zig:141`.
    #[test]
    fn decode_chunk_max_chunk_sizing_active_grid_bounds_and_ascending_merge_parity() {
        assert_eq!(decode_chunk_capped(511, 256, 256), 32);
        assert_eq!(decode_chunk_capped(4095, 256, 256), 64);
        assert_eq!(decode_chunk_capped(4096, 256, 64), 64);
        assert_eq!(decode_chunk_capped(4096, 256, 256), 128);
        assert_eq!(decode_chunk_capped(16383, 256, 256), 256);
        assert_eq!(decode_chunk_capped(16383, 512, 128), 128);
        assert_eq!(decode_chunk_capped(32767, 256, 256), 256);
        assert_eq!(decode_chunk_capped(32767, 512, 128), 128);
        assert_eq!(decode_chunk_capped(65535, 256, 256), 256);
        assert_eq!(decode_chunk_capped(65535, 512, 128), 128);
        assert_eq!(decode_chunk_capped(131071, 512, 256), 256);
        assert_eq!(decode_chunk_capped(131071, 256, 512), 512);
        assert_eq!(decode_chunk_capped(131071, 1024, 64), 128);
        assert_eq!(decode_chunk_capped(1048575, 1024, 64), 1024);
        assert_eq!(decode_chunk_capped(32767, 64, 256), 512);

        // Exhaustive grid-trimming bound.
        for cmax in [64u32, 128, 256, 512, 1024] {
            let stride: u32 = (131072usize - 1)
                .div_ceil(cmax as usize)
                .clamp(64, 1024) as u32;
            for max_pos in [511usize, 4095, 4096, 16383, 32767, 32768, 65535, 65536, 131071] {
                let active = active_global_chunks(max_pos, stride, cmax);
                assert!(active <= stride);
                let c_at_max = decode_chunk_capped(max_pos, stride, cmax);
                assert!((max_pos / c_at_max as usize) < active as usize);
                if max_pos >= 4095 {
                    let c_prev = decode_chunk_capped(4095, stride, cmax);
                    assert!((4095 / c_prev as usize) < active as usize);
                }
            }
        }

        // Active grid trimming on sliding and global decode launches.
        let sl = Layer::sliding(1024, 8);
        let sd = attend_with(
            Rows {
                rows: 4,
                last_pos: 32767,
                ..Rows::default()
            },
            sl,
            512,
            4 * 24 * 512 * SUBS as usize,
            AttendOpts {
                decode_chunk_max: 128,
                ..AttendOpts::default()
            },
        )
        .unwrap();
        assert_eq!(sd.grid, [8, 33, 2]);
        assert_eq!(sd.partials_rh, 512);
        let gl = Layer::global(65536);
        let gd = attend_with(
            Rows {
                rows: 4,
                last_pos: 32767,
                ..Rows::default()
            },
            gl,
            512,
            4 * 24 * 512 * SUBS as usize,
            AttendOpts {
                decode_chunk_max: 128,
                ..AttendOpts::default()
            },
        )
        .unwrap();
        assert_eq!(gd.grid, [8, 256, 2]);
        assert_eq!(gd.partials_rh, 512);

        // Ascending chunk-index merge determinism and numerical parity.
        let mut scores = [0f32; 8192];
        let mut vals = [0f32; 8192];
        let mut rng: u64 = 0x051a_7c0d_e127;
        for i in 0..scores.len() {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let s_raw = (((rng >> 40) & 0x3ff) as i32 - 512) as f32;
            scores[i] = s_raw * 0.015;
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v_raw = (((rng >> 40) & 0x3ff) as i32 - 512) as f32;
            vals[i] = round_bf16(v_raw * 0.01);
        }
        let base_out = merge_ordered(&scores, &vals, 8191, 64, 0, -0.5, 0.35);
        let cap_out_a = merge_ordered(&scores, &vals, 8191, 256, 64, -0.5, 0.35);
        let cap_out_b = merge_ordered(&scores, &vals, 8191, 256, 64, -0.5, 0.35);
        assert_eq!(cap_out_a.to_bits(), cap_out_b.to_bits());
        assert!((base_out - cap_out_a).abs() <= 1e-2);
        let low_base = merge_ordered(&scores, &vals, 4095, 64, 0, -0.5, 0.35);
        let low_cap = merge_ordered(&scores, &vals, 4095, 256, 64, -0.5, 0.35);
        assert_eq!(low_base.to_bits(), low_cap.to_bits());
    }

    struct PromptRefResult {
        m: f32,
        l: f32,
        o: f32,
        bf_out: u16,
    }

    #[allow(clippy::too_many_arguments)]
    fn prompt_tile_ref(
        scores_raw: &[f32],
        vals: &[f32],
        tab: &[f32],
        pos: usize,
        window: usize,
        b_lo: usize,
        k_hi: usize,
        scale: f32,
        sink_v: f32,
        gate_v: f32,
        finish: bool,
        multi_sub: bool,
        m5u_mode: bool,
    ) -> PromptRefResult {
        let log2e: f32 = std::f32::consts::LOG2_E;
        let extent = EXTENT as usize;
        let keys = TILE_KEYS as usize;
        let win_lo: usize = if window > 0 && pos + 1 > window {
            pos + 1 - window
        } else {
            0
        };
        let mut acc: f32 = 0.0;
        let mut out: f32 = 0.0;
        let mut top = f32::NEG_INFINITY;
        let mut mass: f32 = 0.0;
        let mut upper = f32::NEG_INFINITY;
        let mut whole: f32 = 0.0;
        let mut kt = b_lo;
        while kt <= k_hi {
            if m5u_mode && window > 0 && kt + keys <= win_lo {
                kt += keys;
                continue;
            }
            if (!m5u_mode || multi_sub) && window == 0 && (kt - b_lo) % 1024 == 0 {
                acc = 0.0;
                top = f32::NEG_INFINITY;
                mass = 0.0;
            }
            let run_tile = kt <= pos && (window == 0 || kt + keys > win_lo);
            if run_tile {
                let sub_lo = if !m5u_mode || multi_sub {
                    b_lo + ((kt - b_lo) / 1024) * 1024
                } else {
                    b_lo
                };
                let sub_hi = sub_lo + 1023;
                let lo = if window > 0 { win_lo } else { sub_lo };
                let hi = if window > 0 { pos } else { pos.min(sub_hi) };
                let mut tile_s = [0f32; 64];
                let mut peak = top;
                let interior = m5u_mode && kt >= lo && kt + (keys - 1) <= hi;
                for (off, score) in tile_s[..keys].iter_mut().enumerate() {
                    let kp = kt + off;
                    if interior {
                        let bias: f32 = if window == 0 && pos >= kt + (keys - 1) + extent {
                            0.0
                        } else if pos < kt + extent || pos - kp < extent {
                            tab[pos - kp]
                        } else {
                            0.0
                        };
                        *score = (scores_raw[kp] * scale + bias) * log2e;
                    } else {
                        let live = kp >= lo && kp <= hi;
                        let dist = if live { pos - kp } else { 0 };
                        let bias: f32 = if live && dist < extent { tab[dist] } else { 0.0 };
                        *score = if live {
                            (scores_raw[kp] * scale + bias) * log2e
                        } else {
                            f32::NEG_INFINITY
                        };
                    }
                    peak = peak.max(*score);
                }
                let mu: f32 = if peak == f32::NEG_INFINITY { 0.0 } else { peak };
                let keep = (top - mu).exp2();
                top = peak;
                mass *= keep;
                acc *= keep;
                for (off, &score) in tile_s[..keys].iter().enumerate() {
                    let pr = round_bf16((score - mu).exp2());
                    mass += pr;
                    let kp = kt + off;
                    let v_val: f32 = if kp <= k_hi { vals[kp] } else { 0.0 };
                    acc += pr * v_val;
                }
            }
            if !m5u_mode || multi_sub {
                let fold_now = (window == 0 && (kt - b_lo) % 1024 == 960) || kt + keys > k_hi;
                if fold_now {
                    if top == f32::NEG_INFINITY {
                        if mass.is_nan() {
                            upper = f32::NAN;
                            whole = f32::NAN;
                            out = f32::NAN;
                        }
                        kt += keys;
                        continue;
                    }
                    let mn = upper.max(top);
                    let x = (upper - mn).exp2();
                    let y = (top - mn).exp2();
                    whole = whole * x + mass * y;
                    out = out * x + acc * y;
                    upper = mn;
                }
            }
            kt += keys;
        }
        if m5u_mode && !multi_sub {
            if top == f32::NEG_INFINITY {
                if mass.is_nan() {
                    top = f32::NAN;
                    mass = f32::NAN;
                    acc = f32::NAN;
                }
            } else if !top.is_finite() {
                top = f32::NAN;
                mass = f32::NAN;
                acc = f32::NAN;
            } else {
                mass += 0.0;
                acc += 0.0;
            }
            upper = top;
            whole = mass;
            out = acc;
        }
        if finish {
            let sk = sink_v * log2e;
            let mf = upper.max(sk);
            let a0 = (upper - mf).exp2();
            let den = whole * a0 + (sk - mf).exp2();
            let y = round_bf16((out * a0 / den) * (1.0 / (1.0 + (-gate_v).exp())));
            return PromptRefResult {
                m: upper,
                l: whole,
                o: out,
                bf_out: (y.to_bits() >> 16) as u16,
            };
        }
        PromptRefResult {
            m: upper,
            l: whole,
            o: out,
            bf_out: 0,
        }
    }

    /// Mirrors `attention_test.zig:319`.
    #[test]
    fn prefill_attn_m5u_dispatch_geometry_and_bit_for_bit_prompt_reference_parity() {
        let sl512 = attend_with(
            Rows {
                rows: 512,
                last_pos: 8191,
                ..Rows::default()
            },
            Layer::sliding(1024, 512),
            64,
            0,
            AttendOpts {
                prefill_m5u: true,
                ..AttendOpts::default()
            },
        )
        .unwrap();
        assert_eq!(sl512.path, Path::Prompt);
        assert_eq!(sl512.grid, [24, 8, 1]);
        assert_eq!(sl512.threads, 128);
        let sl1024 = attend_with(
            Rows {
                rows: 1024,
                last_pos: 32767,
                ..Rows::default()
            },
            Layer::sliding(1024, 1024),
            64,
            0,
            AttendOpts {
                prefill_m5u: true,
                ..AttendOpts::default()
            },
        )
        .unwrap();
        assert_eq!(sl1024.grid, [48, 8, 1]);

        let gl64k = Layer::global(65536);
        let g8k = attend_with(
            Rows {
                rows: 512,
                last_pos: 8191,
                ..Rows::default()
            },
            gl64k,
            64,
            512 * 24 * 64,
            AttendOpts {
                prefill_m5u: true,
                ..AttendOpts::default()
            },
        )
        .unwrap();
        assert_eq!(g8k.path, Path::Prompt);
        assert_eq!(g8k.grid, [24, 8, 8]);
        assert_eq!(g8k.partials_rh, 64);
        let g32k = attend_with(
            Rows {
                rows: 1024,
                last_pos: 32767,
                ..Rows::default()
            },
            gl64k,
            64,
            1024 * 24 * 64,
            AttendOpts {
                prefill_m5u: true,
                ..AttendOpts::default()
            },
        )
        .unwrap();
        assert_eq!(g32k.grid, [48, 8, 32]);

        let mut raw = [0f32; 4096];
        let mut vals = [0f32; 4096];
        let mut tab = [0f32; 1024];
        let mut rng: u64 = 0x212_175_206;
        for i in 0..raw.len() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            raw[i] = (((rng >> 40) & 0x3ff) as i32 - 512) as f32 * 0.02;
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            vals[i] = round_bf16((((rng >> 40) & 0x3ff) as i32 - 512) as f32 * 0.01);
        }
        for t in &mut tab {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *t = round_bf16((((rng >> 40) & 0xff) as i32 - 128) as f32 * 0.01);
        }
        let scale: f32 = 1.0 / (HEAD_DIM as f32).sqrt();
        for m0_off in [0usize, 64] {
            let ref_lo_pos = 2000 + (m0_off & !127usize) / 3;
            let b_lo = ref_lo_pos + 1 - 1024;
            let pos = 2000 + (m0_off + 17) / 3;
            let a = prompt_tile_ref(
                &raw, &vals, &tab, pos, 1024, b_lo, pos, scale, -0.25, 0.4, true, false, false,
            );
            let b = prompt_tile_ref(
                &raw, &vals, &tab, pos, 1024, b_lo, pos, scale, -0.25, 0.4, true, false, true,
            );
            assert_eq!(a.bf_out, b.bf_out);
        }
        for tc in [(0usize, 3500usize), (2, 3500), (3, 3500)] {
            let (c, pos) = tc;
            let b_lo = c * 1024;
            let k_hi = (b_lo + 1023).min(pos);
            let a = prompt_tile_ref(
                &raw, &vals, &tab, pos, 0, b_lo, k_hi, scale, 0.0, 0.0, false, false, false,
            );
            let b = prompt_tile_ref(
                &raw, &vals, &tab, pos, 0, b_lo, k_hi, scale, 0.0, 0.0, false, false, true,
            );
            assert_eq!(a.m.to_bits(), b.m.to_bits());
            assert_eq!(a.l.to_bits(), b.l.to_bits());
            assert_eq!(a.o.to_bits(), b.o.to_bits());
        }
        let ma = prompt_tile_ref(
            &raw, &vals, &tab, 3500, 0, 0, 2047, scale, 0.0, 0.0, false, true, false,
        );
        let mb = prompt_tile_ref(
            &raw, &vals, &tab, 3500, 0, 0, 2047, scale, 0.0, 0.0, false, true, true,
        );
        assert_eq!(ma.m.to_bits(), mb.m.to_bits());
        assert_eq!(ma.l.to_bits(), mb.l.to_bits());
        assert_eq!(ma.o.to_bits(), mb.o.to_bits());
    }

    /// Mirrors `attention_test.zig:384`.
    #[test]
    fn inkling2_metal_split_rows_64_keeps_at_most_64_rows_on_decode_and_more_on_prompt() {
        let sl = Layer::sliding(1024, 64);
        let gl = Layer::global(16384);
        let sl64 = attend(
            Rows {
                rows: 64,
                last_pos: 127,
                ..Rows::default()
            },
            sl,
            64,
            64 * 24 * 64 * SUBS as usize,
        )
        .unwrap();
        assert_eq!(Path::Decode, sl64.path);
        let sl65 = attend(
            Rows {
                rows: 65,
                last_pos: 127,
                ..Rows::default()
            },
            sl,
            64,
            65 * 24 * 64 * SUBS as usize,
        )
        .unwrap();
        assert_eq!(Path::Prompt, sl65.path);
        let gl64 = attend(
            Rows {
                rows: 64,
                last_pos: 127,
                ..Rows::default()
            },
            gl,
            64,
            64 * 24 * 64 * SUBS as usize,
        )
        .unwrap();
        assert_eq!(Path::Decode, gl64.path);
        let gl65 = attend(
            Rows {
                rows: 65,
                last_pos: 127,
                ..Rows::default()
            },
            gl,
            64,
            65 * 24 * 64 * SUBS as usize,
        )
        .unwrap();
        assert_eq!(Path::Prompt, gl65.path);
    }

    /// Port-added: `canFuseKvConvPrep` has no walk upstream; this pins its
    /// guard conditions and the batched/direct planners.
    #[test]
    fn port_added_fusion_guard_batched_and_direct_planners() {
        assert!(can_fuse_kv_conv_prep(true, true, 2, 16, 16, false));
        assert!(can_fuse_kv_conv_prep(true, true, 1, 8, 16, false));
        assert!(!can_fuse_kv_conv_prep(false, true, 2, 16, 16, false));
        assert!(!can_fuse_kv_conv_prep(true, false, 2, 16, 16, false));
        assert!(!can_fuse_kv_conv_prep(true, true, 1, 32, 16, false));
        assert!(!can_fuse_kv_conv_prep(true, true, 2, 16, 16, true));
        assert!(!can_fuse_kv_conv_prep(true, true, 0, 16, 16, false));
        assert!(!can_fuse_kv_conv_prep(true, true, 65, 16, 16, false));

        assert_eq!(direct_mode(0, 1, 24, 8), DirectMode::None);
        assert_eq!(direct_mode(1, 0, 24, 8), DirectMode::None);
        assert_eq!(direct_mode(1, 1, 24, 8), DirectMode::Direct1);
        assert_eq!(direct_mode(4, 33, 24, 8), DirectMode::Direct4);
        assert_eq!(direct_mode(3, 33, 24, 8), DirectMode::None);
        assert_eq!(direct_mode(1, 8, 24, 8), DirectMode::Direct4);
        assert_eq!(direct_mode(1, 9, 24, 8), DirectMode::None);
        assert_eq!(direct_mode(1, 1, 16, 8), DirectMode::None);

        let segs = [
            BatchedSegSpec {
                rows: 1,
                pos0: 40,
                last_pos: 40,
                layer: Layer {
                    window: 1024,
                    ring: 1536,
                    chunk: 32,
                    tau: false,
                },
            },
            BatchedSegSpec {
                rows: 3,
                pos0: 100,
                last_pos: 102,
                layer: Layer {
                    window: 1024,
                    ring: 1536,
                    chunk: 32,
                    tau: false,
                },
            },
        ];
        let b = plan_batched(&segs, 24, 8, 64, 0).unwrap();
        assert_eq!(b.total_rows, 4);
        assert_eq!(b.max_chunks, 4);
        assert_eq!(b.grid, [32, 4, 1]);
        assert_eq!(b.merge_grid, [96, 1, 1]);
        assert_eq!(b.threads, 32);
        assert!(plan_batched(&segs[..1], 24, 8, 64, 0).is_none());
        assert!(plan_batched(&segs, 16, 8, 64, 0).is_none());
        let mut mis = segs;
        mis[1].layer.window = 0;
        assert!(plan_batched(&mis, 24, 8, 64, 0).is_none());
        assert_eq!(Layer::sliding(1024, 1).cache_bytes(1), 1024 * 128 * 2);
        assert_eq!(table_bytes(2, 24), 2 * 24 * 1024 * 2);
        assert_eq!(partial_bytes(2, 24, 3), 2 * 24 * 3 * (128 * 4 + 8));
    }
}

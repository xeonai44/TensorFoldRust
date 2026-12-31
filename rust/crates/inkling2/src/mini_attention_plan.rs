//! Pure host geometry and ABI declarations for Inkling 2 Mini Metal attention.
//!
//! Port of `zig/src/families/inkling2/metal/attention_plan.zig` (229 lines) and
//! its host walks `metal/attention_test.zig` (6 tests).
//!
//! Labelled adaptation: the existing Rust [`crate::attention_plan`] ports
//! `zig/src/families/inkling2/metal_exl3/attention_plan.zig` (adaptive
//! `globalChunk(capacity)`, `sliding_chunk = 32`, different `launch.threads`),
//! while this module ports the Mini Metal sibling `metal/attention_plan.zig`
//! (fixed `global_chunk = 16384`, `sliding_chunk = 256`, `decode_threads = 32`).
//! `crate::decode_depth::mini_attention` carries only the small subset
//! `decode_depth` needs; this module completes the file and adds the batched
//! and tree planners plus the host tests. No Metal shaders are compiled or
//! dispatched here.

/// Upstream: `attention_plan.zig:4  pub const head_dim`.
pub const HEAD_DIM: u32 = 128;
/// Upstream: `attention_plan.zig:5  pub const d_rel`.
pub const D_REL: u32 = 16;
/// Upstream: `attention_plan.zig:6  pub const extent`.
pub const EXTENT: u32 = 1024;
/// Upstream: `attention_plan.zig:7  pub const tile_keys`.
pub const TILE_KEYS: u32 = 64;
/// Upstream: `attention_plan.zig:8  pub const sliding_chunk`.
pub const SLIDING_CHUNK: u32 = 256;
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
/// Upstream: `attention_plan.zig:17  pub const sliding_prompt_tg_rows`.
pub const SLIDING_PROMPT_TG_ROWS: u32 = 2;
/// Upstream: `attention_plan.zig:18  pub const sliding_prompt_min_rows`.
pub const SLIDING_PROMPT_MIN_ROWS: u32 = 2;
/// Upstream: `attention_plan.zig:19  pub const sliding_prompt_threads`.
pub const SLIDING_PROMPT_THREADS: u32 = 256;
/// Upstream: `attention_plan.zig:20  pub const decode_threads`.
pub const DECODE_THREADS: u32 = 32;
/// Upstream: `attention_plan.zig:21  pub const decode_fast_threads`.
pub const DECODE_FAST_THREADS: u32 = 128;
/// Upstream: `attention_plan.zig:22  pub const merge_threads`.
pub const MERGE_THREADS: u32 = HEAD_DIM;
/// Upstream: `attention_plan.zig:23  pub const max_batched_segments`.
pub const MAX_BATCHED_SEGMENTS: usize = 32;

/// Upstream: `attention_plan.zig:25  pub const Seg`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seg {
    pub row0: i32,
    pub n: i32,
    pub p0: i32,
    pub pad: i32,
    pub off: i64,
}

/// Upstream: `attention_plan.zig:26  pub const BatchedSeg`.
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

/// Upstream: `attention_plan.zig:27  pub const PrepArgs`.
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

/// Upstream: `attention_plan.zig:28  pub const AttnArgs`.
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
}

/// Upstream: `attention_plan.zig:29  pub const MergeArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergeArgs {
    pub heads: u32,
    pub window: u32,
    pub chunk: u32,
    pub c0: u32,
    pub chunks: u32,
    pub subs: u32,
}

/// Upstream: `attention_plan.zig:30  pub const PromptArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptArgs {
    pub heads: u32,
    pub kv_heads: u32,
    pub ring: u32,
    pub chunk: u32,
    pub c0: u32,
    pub chunks: u32,
    pub scale: f32,
}

/// Upstream: `attention_plan.zig:31  pub const PromptTreeArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptTreeArgs {
    pub heads: u32,
    pub kv_heads: u32,
    pub ring: u32,
    pub chunk: u32,
    pub c0: u32,
    pub chunks: u32,
    pub scale: f32,
    pub p_tile: u32,
    pub c_off: u32,
    pub max_pos: u32,
}

// Upstream `comptime` ABI drift checks at `attention_plan.zig:32-34`.
const _: () = {
    assert!(std::mem::size_of::<Seg>() == 24);
    assert!(std::mem::size_of::<BatchedSeg>() == 32);
    assert!(std::mem::size_of::<PrepArgs>() == 36);
    assert!(std::mem::size_of::<AttnArgs>() == 32);
    assert!(std::mem::size_of::<MergeArgs>() == 24);
    assert!(std::mem::size_of::<PromptArgs>() == 28);
    assert!(std::mem::size_of::<PromptTreeArgs>() == 40);
};

/// Upstream: `attention_plan.zig:36  pub const Layer`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layer {
    pub window: u32,
    pub ring: u32,
    pub chunk: u32,
    pub tau: bool,
}

impl Layer {
    /// Upstream: `attention_plan.zig:41  pub fn sliding`.
    #[must_use]
    pub fn sliding(window: u32, rows: u32) -> Layer {
        Layer {
            window,
            ring: ring_for(window, rows),
            chunk: SLIDING_CHUNK,
            tau: false,
        }
    }

    /// Upstream: `attention_plan.zig:44  pub fn global`.
    #[must_use]
    pub fn global(capacity: u32) -> Layer {
        Layer {
            window: 0,
            ring: (capacity as usize).next_multiple_of(TILE_KEYS as usize) as u32,
            chunk: GLOBAL_CHUNK,
            tau: true,
        }
    }

    /// Upstream: `attention_plan.zig:47  pub fn cacheBytes`.
    #[must_use]
    pub fn cache_bytes(self: Layer, kv: usize) -> usize {
        self.ring as usize * kv * HEAD_DIM as usize * 2
    }
}

/// Upstream: `attention_plan.zig:49  pub const Prep`.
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
            qk_clip: 22.627_417_f32,
            rel_clip: 8.0,
            floor: 8192.0,
            alpha: 0.1,
            eps: 1e-6,
        }
    }
}

/// Upstream: `attention_plan.zig:50  pub const Rows`.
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

/// Upstream: `attention_plan.zig:52  pub fn ringFor`.
#[must_use]
pub fn ring_for(window: u32, rows: u32) -> u32 {
    (window as usize + rows as usize - 1).next_multiple_of(TILE_KEYS as usize) as u32
}

/// Upstream: `attention_plan.zig:55  pub fn chunks`.
#[must_use]
pub fn chunks(last_pos: usize, chunk: u32) -> u32 {
    (last_pos / chunk as usize + 1) as u32
}

/// Upstream: `attention_plan.zig:58  pub fn slotsFor`.
#[must_use]
pub fn slots_for(l: Layer, context: usize) -> u32 {
    if l.window > 0 {
        return (l.window - 1) / l.chunk + 2;
    }
    chunks(context - 1, l.chunk)
}

/// Upstream: `attention_plan.zig:62  pub fn split`.
#[must_use]
pub fn split(r: Rows, stride: u32, slots: usize) -> bool {
    r.rows <= SPLIT_ROWS
        && r.rows as usize * r.heads as usize * stride as usize * SUBS as usize <= slots
}

/// On M5 the prompt kernel reads a 64-key tile straight from the ring, so tiles
/// must start and rings end on tile edges.
///
/// Upstream: `attention_plan.zig:66  pub fn tilesStayInRing`.
#[must_use]
pub fn tiles_stay_in_ring(l: Layer) -> bool {
    l.ring % TILE_KEYS == 0 && l.chunk % TILE_KEYS == 0
}

/// Upstream: `attention_plan.zig:69  pub fn usePrompt`.
#[must_use]
pub fn use_prompt(r: Rows, l: Layer, stride: u32, slots: usize) -> bool {
    l.window == 0 && r.streams == 1 && !split(r, stride, slots)
}

/// Upstream: `attention_plan.zig:72  pub fn useSlidingPrompt`.
#[must_use]
pub fn use_sliding_prompt(r: Rows, l: Layer) -> bool {
    l.window > 0
        && r.streams == 1
        && r.rows >= SLIDING_PROMPT_MIN_ROWS
        && r.kv_heads > 0
        && r.heads == r.kv_heads * 3
}

/// Upstream: `attention_plan.zig:75  pub fn partialSlot`.
#[must_use]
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

/// Upstream: `attention_plan.zig:80  pub fn partialBytes`.
#[must_use]
pub fn partial_bytes(rows: usize, heads: u32, n_chunks: u32) -> usize {
    rows * heads as usize * n_chunks as usize * (HEAD_DIM as usize * 4 + 8)
}

/// Upstream: `attention_plan.zig:83  pub fn useGqa3`.
#[must_use]
pub fn use_gqa3(r: Rows) -> bool {
    r.kv_heads > 0 && r.heads == 3 * r.kv_heads
}

/// Upstream: `attention_plan.zig:87  pub fn activeChunks`.
#[must_use]
pub fn active_chunks(l: Layer, last_pos: usize) -> u32 {
    let needed = chunks(last_pos, l.chunk);
    if l.window > 0 {
        needed.min(slots_for(l, last_pos + 1))
    } else {
        needed
    }
}

/// Upstream: `attention_plan.zig:91  pub const Path`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Decode,
    DecodeGqa,
    Prompt,
    SlidingPrompt,
}

/// Upstream: `attention_plan.zig:92  pub const Launch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub path: Path,
    pub grid: [u32; 3],
    pub threads: u32,
    pub merge_grid: [u32; 3],
    pub partials_rh: u32,
    pub c0: u32,
    pub subs: u32,
}

/// Upstream: `error{Inkling2Partials}`.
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

/// Upstream: `attention_plan.zig:95  pub fn attendSlidingPrompt`.
fn attend_sliding_prompt(r: Rows, l: Layer, stride: u32) -> Result<Launch, Error> {
    if slots_for(l, r.last_pos as usize + 1) > stride {
        return Err(Error::Inkling2Partials);
    }
    let first_pos = (r.last_pos + 1).saturating_sub(r.rows.max(1));
    let min_lo = if l.window > 0 {
        (first_pos + 1).saturating_sub(l.window)
    } else {
        0
    };
    let c0 = min_lo / l.chunk;
    let c1 = r.last_pos / l.chunk;
    let blocks = r.rows.div_ceil(SLIDING_PROMPT_TG_ROWS);
    Ok(Launch {
        path: Path::SlidingPrompt,
        grid: [blocks, r.kv_heads, c1 - c0 + 1],
        threads: SLIDING_PROMPT_THREADS,
        merge_grid: [r.rows * r.heads, 1, 1],
        partials_rh: stride,
        c0,
        subs: 1,
    })
}

/// Upstream: `attention_plan.zig:125  pub fn attend`.
///
/// # Errors
/// [`Error::Inkling2Partials`] when the layer needs more partial slots than
/// `stride` holds.
pub fn attend(r: Rows, l: Layer, stride: u32, slots: usize) -> Result<Launch, Error> {
    if slots_for(l, r.last_pos as usize + 1) > stride {
        return Err(Error::Inkling2Partials);
    }
    let merge_grid = [r.rows * r.heads, 1, 1];
    if use_prompt(r, l, stride, slots) {
        assert!(tiles_stay_in_ring(l));
        let blocks = (r.rows * (r.heads / r.kv_heads)).div_ceil(PROMPT_PAIRS);
        return Ok(Launch {
            path: Path::Prompt,
            grid: [blocks, r.kv_heads, stride],
            threads: PROMPT_THREADS,
            merge_grid,
            partials_rh: stride,
            c0: 0,
            subs: 1,
        });
    }
    if use_sliding_prompt(r, l) {
        return attend_sliding_prompt(r, l, stride);
    }
    if use_gqa3(r) && (r.rows >= 2 || active_chunks(l, r.last_pos as usize) >= 16) {
        return Ok(Launch {
            path: Path::DecodeGqa,
            grid: [r.rows * r.kv_heads, stride, 1],
            threads: DECODE_THREADS,
            merge_grid,
            partials_rh: stride,
            c0: 0,
            subs: 1,
        });
    }
    Ok(Launch {
        path: Path::Decode,
        grid: [r.rows * r.heads, stride, 1],
        threads: DECODE_FAST_THREADS,
        merge_grid,
        partials_rh: stride,
        c0: 0,
        subs: 1,
    })
}

/// Upstream: `attention_plan.zig:137  pub const BatchedSegSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedSegSpec {
    pub rows: u32,
    pub last_pos: u32,
    pub layer: Layer,
    pub is_tree: bool,
}

/// Upstream: `attention_plan.zig:144  pub const BatchedLaunch`.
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

/// Plans one batched GQA 3:1 decode launch when >= 2 non-tree segments share
/// window/chunk/tau and take `.decode`.
///
/// Upstream: `attention_plan.zig:155  pub fn planBatched`.
#[must_use]
pub fn plan_batched(
    segs: &[BatchedSegSpec],
    heads: u32,
    kv_heads: u32,
    max_stride: u32,
    slots: usize,
) -> Option<BatchedLaunch> {
    if segs.len() < 2 || segs.len() > MAX_BATCHED_SEGMENTS {
        return None;
    }
    if !use_gqa3(Rows {
        rows: 1,
        heads,
        kv_heads,
        last_pos: 0,
        streams: 0,
    }) {
        return None;
    }
    let first = segs[0].layer;
    let mut total_rows: u32 = 0;
    let mut max_chunks: u32 = 0;
    for seg in segs {
        if seg.is_tree || seg.rows == 0 || seg.layer.ring == 0 {
            return None;
        }
        if seg.layer.window != first.window
            || seg.layer.chunk != first.chunk
            || seg.layer.tau != first.tau
        {
            return None;
        }
        let need = slots_for(seg.layer, seg.last_pos as usize + 1);
        if need > max_stride {
            return None;
        }
        let rr = Rows {
            rows: seg.rows,
            heads,
            kv_heads,
            last_pos: seg.last_pos,
            streams: 1,
        };
        if use_prompt(rr, seg.layer, need, slots) {
            return None;
        }
        total_rows += seg.rows;
        max_chunks = max_chunks.max(active_chunks(seg.layer, seg.last_pos as usize));
    }
    if max_chunks == 0 || max_chunks > max_stride {
        return None;
    }
    Some(BatchedLaunch {
        total_rows,
        window: first.window,
        chunk: first.chunk,
        tau: first.tau,
        max_chunks,
        grid: [total_rows * kv_heads, max_chunks, 1],
        threads: DECODE_THREADS,
        merge_grid: [total_rows * heads, 1, 1],
    })
}

/// Upstream: `attention_plan.zig:184  pub const TreeLaunch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeLaunch {
    pub global: bool,
    pub p_tile: u32,
    pub c_off: u32,
    pub prefix_grid: [u32; 3],
    pub tail_grid: [u32; 3],
    pub threads: u32,
    pub merge_grid: [u32; 3],
    pub partials_rh: u32,
}

/// Upstream: `attention_plan.zig:195  pub fn attendTree`.
///
/// # Errors
/// [`Error::Inkling2Partials`] when the layer needs more partial slots than
/// `stride` holds.
pub fn attend_tree(r: Rows, l: Layer, stride: u32, start: u32) -> Result<TreeLaunch, Error> {
    if slots_for(l, r.last_pos as usize + 1) > stride {
        return Err(Error::Inkling2Partials);
    }
    let merge_grid = [r.rows * r.heads, 1, 1];
    if l.window == 0 {
        let p_tile = (start / TILE_KEYS) * TILE_KEYS;
        let prefix_chunks: u32 = if p_tile > 0 {
            (p_tile - 1) / l.chunk + 1
        } else {
            0
        };
        let c_off = p_tile / l.chunk;
        let c_hi = r.last_pos / l.chunk;
        return Ok(TreeLaunch {
            global: true,
            p_tile,
            c_off,
            prefix_grid: [1, r.kv_heads, prefix_chunks],
            tail_grid: [r.rows, r.kv_heads, c_hi - c_off + 1],
            threads: PROMPT_THREADS,
            merge_grid,
            partials_rh: stride,
        });
    }
    Ok(TreeLaunch {
        global: false,
        p_tile: 0,
        c_off: 0,
        prefix_grid: [0, 0, 0],
        tail_grid: [r.rows * r.heads, stride, 1],
        threads: DECODE_THREADS,
        merge_grid,
        partials_rh: stride,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    fn rows(rows: u32, last_pos: u32) -> Rows {
        Rows {
            rows,
            last_pos,
            ..Rows::default()
        }
    }

    fn tau(pos: usize) -> f64 {
        1.0 + 0.1 * (((pos + 1) as f64) / 8192.0).max(1.0).ln()
    }

    /// Mirrors `attention_test.zig:11  test "inkling2 metal ABI matches the shaders"`.
    #[test]
    fn metal_abi_matches_the_shaders() {
        assert_eq!(24, size_of::<Seg>());
        assert_eq!(32, size_of::<BatchedSeg>());
        assert_eq!(0, offset_of!(BatchedSeg, k_cache));
        assert_eq!(8, offset_of!(BatchedSeg, v_cache));
        assert_eq!(16, offset_of!(BatchedSeg, row0));
        assert_eq!(20, offset_of!(BatchedSeg, n));
        assert_eq!(24, offset_of!(BatchedSeg, p0));
        assert_eq!(28, offset_of!(BatchedSeg, ring));
        assert_eq!(36, size_of::<PrepArgs>());
        assert_eq!(8, size_of::<crate::relbias_plan::Args>());
        assert_eq!(245_761, crate::relbias_plan::DEFAULT_MIN_CONTEXT);
        assert_eq!(24, size_of::<MergeArgs>());
        assert_eq!(28, size_of::<PromptArgs>());
        assert_eq!(24, rows(1, 0).heads);
        assert_eq!(8, rows(1, 0).kv_heads);
        assert_eq!(8192.0f32, Prep::default().floor);
    }

    /// Mirrors `attention_test.zig:30  test "inkling2 metal Mini ring and window boundaries"`.
    #[test]
    fn metal_mini_ring_and_window_boundaries() {
        assert_eq!(1024, ring_for(1024, 1));
        assert_eq!(1088, ring_for(1024, 2));
        assert_eq!(3072, Layer::sliding(1024, 2048).ring);
        let l = Layer::sliding(1024, 1);
        assert_eq!(5, slots_for(l, 1_048_576));
        assert_eq!(Some(3), partial_slot(l, 3, 1023));
        assert_eq!(None, partial_slot(l, 4, 1023));
        assert_eq!(Some(4), partial_slot(l, 4, 1024));
        assert_eq!(Some(3), partial_slot(l, 7, 2047));
        assert_eq!(1023, 8191usize % 1024);
        assert_eq!(0, 8192usize % 8192);
    }

    /// Mirrors `attention_test.zig:44  test "inkling2 metal tau starts strictly above its 8192 floor"`.
    #[test]
    fn metal_tau_starts_strictly_above_its_8192_floor() {
        assert_eq!(1.0, tau(0));
        assert_eq!(1.0, tau(8191));
        assert!(tau(8192) > 1.0);
        assert!((1.0 + 0.1 * 2.0f64.ln() - tau(16383)).abs() <= 1e-15);
    }

    /// Mirrors `attention_test.zig:51  test "inkling2 metal decode and prompt dispatch geometry"`.
    #[test]
    fn metal_decode_and_prompt_dispatch_geometry() {
        let sl = Layer::sliding(1024, 8);
        let sr = Rows {
            rows: 8,
            last_pos: 4095,
            streams: 2,
            ..Rows::default()
        };
        let sd = attend(sr, sl, 5, 8 * 24 * 5).unwrap();
        assert_eq!(Path::DecodeGqa, sd.path);
        assert_eq!([64, 5, 1], sd.grid);
        assert_eq!([192, 1, 1], sd.merge_grid);
        assert_eq!(32, sd.threads);
        let general = attend(
            Rows {
                rows: 4,
                heads: 16,
                kv_heads: 8,
                last_pos: 4095,
                streams: 1,
            },
            sl,
            5,
            0,
        )
        .unwrap();
        assert_eq!(Path::Decode, general.path);
        assert_eq!([64, 5, 1], general.grid);
        // Single-row sliding/short decode keeps 24 scalar TGs to avoid under-occupying wide GPUs.
        let lone_sl = attend(rows(1, 500), sl, 5, 0).unwrap();
        assert_eq!(Path::Decode, lone_sl.path);
        assert_eq!([24, 5, 1], lone_sl.grid);
        assert_eq!(DECODE_FAST_THREADS, lone_sl.threads);
        let gl = Layer::global(1_048_576);
        let one = rows(1, 1_048_575);
        let gd = attend(one, gl, 64, 24 * 64 * SUBS as usize - 1).unwrap();
        assert_eq!(Path::Prompt, gd.path);
        assert_eq!([1, 8, 64], gd.grid);
        assert_eq!(256, gd.threads);
        let streamed = Rows {
            rows: 1,
            last_pos: 1_048_575,
            streams: 2,
            ..Rows::default()
        };
        let scalar = attend(streamed, gl, 64, 0).unwrap();
        assert_eq!(Path::DecodeGqa, scalar.path);
        assert_eq!([8, 64, 1], scalar.grid);
        assert_eq!(Err(Error::Inkling2Partials), attend(streamed, gl, 63, 0));
        let prompt = attend(rows(130, 20000), gl, 2, 130 * 24 * 2).unwrap();
        assert_eq!(Path::Prompt, prompt.path);
        assert_eq!([4, 8, 2], prompt.grid);
        let sl256 = Layer::sliding(1024, 256);
        let s1 = attend(rows(1, 1024), sl, 5, 0).unwrap();
        assert_eq!(Path::Decode, s1.path);
        let sp2 = attend(rows(2, 1024), sl, 5, 0).unwrap();
        assert_eq!(Path::SlidingPrompt, sp2.path);
        assert_eq!([1, 8, 5], sp2.grid);
        assert_eq!(0, sp2.c0);
        assert_eq!(256, sp2.threads);
        let sp8 = attend(rows(8, 1024), sl, 5, 0).unwrap();
        assert_eq!(Path::SlidingPrompt, sp8.path);
        assert_eq!([4, 8, 5], sp8.grid);
        assert_eq!(0, sp8.c0);
        assert_eq!(256, sp8.threads);
        let sp256 = attend(rows(256, 2255), sl256, 5, 0).unwrap();
        assert_eq!(Path::SlidingPrompt, sp256.path);
        assert_eq!([128, 8, 6], sp256.grid);
        assert_eq!(3, sp256.c0);
        let sp_short = attend(rows(64, 500), Layer::sliding(1024, 64), 5, 0).unwrap();
        assert_eq!(Path::SlidingPrompt, sp_short.path);
        assert_eq!([32, 8, 2], sp_short.grid);
        assert_eq!(0, sp_short.c0);
    }

    /// Mirrors `attention_test.zig:104  test "inkling2 metal GQA 3:1 guard, activeChunks, and batched segment planning"`.
    #[test]
    fn metal_gqa_guard_active_chunks_and_batched_segment_planning() {
        assert!(use_gqa3(Rows {
            rows: 1,
            heads: 24,
            kv_heads: 8,
            ..Rows::default()
        }));
        assert!(!use_gqa3(Rows {
            rows: 1,
            heads: 16,
            kv_heads: 8,
            ..Rows::default()
        }));
        assert!(!use_gqa3(Rows {
            rows: 1,
            heads: 0,
            kv_heads: 0,
            ..Rows::default()
        }));

        let sl = Layer::sliding(1024, 1);
        assert_eq!(1, active_chunks(sl, 0));
        assert_eq!(1, active_chunks(sl, 255));
        assert_eq!(2, active_chunks(sl, 256));
        assert_eq!(4, active_chunks(sl, 1023));
        assert_eq!(5, active_chunks(sl, 1024));
        assert_eq!(5, active_chunks(sl, 99999));

        let gl = Layer::global(65536);
        assert_eq!(1, active_chunks(gl, 16383));
        assert_eq!(2, active_chunks(gl, 16384));

        let sl_segs = [
            BatchedSegSpec {
                rows: 1,
                last_pos: 40,
                layer: Layer {
                    window: 1024,
                    ring: 1280,
                    chunk: 256,
                    tau: false,
                },
                is_tree: false,
            },
            BatchedSegSpec {
                rows: 2,
                last_pos: 600,
                layer: Layer {
                    window: 1024,
                    ring: 1408,
                    chunk: 256,
                    tau: false,
                },
                is_tree: false,
            },
            BatchedSegSpec {
                rows: 1,
                last_pos: 5000,
                layer: Layer {
                    window: 1024,
                    ring: 1536,
                    chunk: 256,
                    tau: false,
                },
                is_tree: false,
            },
        ];
        let b = plan_batched(&sl_segs, 24, 8, 64, 0).unwrap();
        assert_eq!(4, b.total_rows);
        assert_eq!(1024, b.window);
        assert_eq!(256, b.chunk);
        assert!(!b.tau);
        assert_eq!(5, b.max_chunks);
        assert_eq!([32, 5, 1], b.grid);
        assert_eq!([96, 1, 1], b.merge_grid);
        assert_eq!(32, b.threads);

        // Short-context batch uses tight max_chunks = 2 instead of 5 or 64.
        let short_b = plan_batched(&sl_segs[0..2], 24, 8, 64, 0).unwrap();
        assert_eq!(3, short_b.max_chunks);
        assert_eq!([24, 3, 1], short_b.grid);

        // Reject single-segment, non-3:1 GQA, tree segment, mismatched layer, or stride overflow.
        assert!(plan_batched(&sl_segs[0..1], 24, 8, 64, 0).is_none());
        assert!(plan_batched(&sl_segs, 16, 8, 64, 0).is_none());
        assert!(plan_batched(&sl_segs, 24, 8, 4, 0).is_none());
        let mut with_tree = sl_segs;
        with_tree[1].is_tree = true;
        assert!(plan_batched(&with_tree, 24, 8, 64, 0).is_none());
        let mut mismatched = sl_segs;
        mismatched[2].layer.window = 0;
        assert!(plan_batched(&mismatched, 24, 8, 64, 0).is_none());

        // Global segments fall back when slots == 0 (preserves prompt path), and batch when split decode is active.
        let gl_segs = [
            BatchedSegSpec {
                rows: 1,
                last_pos: 500,
                layer: Layer::global(4096),
                is_tree: false,
            },
            BatchedSegSpec {
                rows: 2,
                last_pos: 17450,
                layer: Layer::global(32768),
                is_tree: false,
            },
        ];
        assert!(plan_batched(&gl_segs, 24, 8, 64, 0).is_none());
        let gl_b = plan_batched(&gl_segs, 24, 8, 64, 64 * 24 * 64 * SUBS as usize).unwrap();
        assert_eq!(3, gl_b.total_rows);
        assert_eq!(2, gl_b.max_chunks);
        assert!(gl_b.tau);
        assert_eq!([24, 2, 1], gl_b.grid);
    }

    /// Mirrors `attention_test.zig:165  test "inkling2 metal a prompt-kernel layer's tiles never cross its ring's wrap"`.
    #[test]
    fn metal_prompt_kernel_tiles_never_cross_the_ring_wrap() {
        let mut capacity: u32 = 1;
        while capacity <= 1 << 20 {
            let l = Layer::global(capacity);
            assert!(tiles_stay_in_ring(l));
            assert!(l.ring >= capacity);
            let r = Rows {
                rows: 256,
                last_pos: capacity - 1,
                ..Rows::default()
            };
            let stride = slots_for(l, capacity as usize);
            if use_prompt(r, l, stride, 0) {
                let _ = attend(r, l, stride, 0).unwrap();
            }
            capacity = capacity * 3 / 2 + 7;
        }
        for rows in [1u32, 16, 256, 1024] {
            assert!(tiles_stay_in_ring(Layer::sliding(1024, rows)));
        }
        assert!(!tiles_stay_in_ring(Layer {
            window: 0,
            ring: 1000,
            chunk: GLOBAL_CHUNK,
            tau: true,
        }));
    }
}

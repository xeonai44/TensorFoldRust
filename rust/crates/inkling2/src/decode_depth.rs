//! Parallelize main's independent 1,024-key raw states while preserving both
//! ordered folds.
//!
//! Port of `zig/src/families/inkling2/metal/decode_depth.zig` (59 lines) and
//! its host walks `decode_depth_test.zig` (111 lines, 6 tests).
//!
//! Labelled adaptation: upstream `decode_depth.zig` imports
//! `metal/attention_plan.zig` (`const p = @import("attention_plan.zig");`).
//! The existing Rust [`crate::attention_plan`] ports
//! `metal_exl3/attention_plan.zig` instead, whose `Layer.global` chunk is
//! adaptive (`globalChunk(capacity)`) rather than the Mini plan's fixed
//! `global_chunk = 16384`; its `slotsFor` therefore produces different
//! strides for the 64K stages these walks cover. The subset of
//! `metal/attention_plan.zig` that `decode_depth` reads is ported here as
//! [`mini_attention`] with the upstream line citations, leaving the existing
//! `metal_exl3` port untouched.

/// The subset of `zig/src/families/inkling2/metal/attention_plan.zig` this
/// module reads, cited by upstream line.
pub mod mini_attention {
    /// Upstream: `metal/attention_plan.zig:5  pub const head_dim`.
    pub const HEAD_DIM: u32 = 128;
    /// Upstream: `metal/attention_plan.zig:8  pub const tile_keys`.
    pub const TILE_KEYS: u32 = 64;
    /// Upstream: `metal/attention_plan.zig:9  pub const sliding_chunk`.
    pub const SLIDING_CHUNK: u32 = 256;
    /// Upstream: `metal/attention_plan.zig:10  pub const global_chunk`.
    pub const GLOBAL_CHUNK: u32 = 16384;
    /// Upstream: `metal/attention_plan.zig:11  pub const global_sub`.
    pub const GLOBAL_SUB: u32 = 1024;
    /// Upstream: `metal/attention_plan.zig:12  pub const subs`.
    pub const SUBS: u32 = GLOBAL_CHUNK / GLOBAL_SUB;
    /// Upstream: `metal/attention_plan.zig:13  pub const split_rows`.
    pub const SPLIT_ROWS: u32 = 64;
    /// Upstream: `metal/attention_plan.zig:14  pub const prompt_pairs`.
    pub const PROMPT_PAIRS: u32 = 128;
    /// Upstream: `metal/attention_plan.zig:15  pub const prompt_threads`.
    pub const PROMPT_THREADS: u32 = 256;
    /// Upstream: `metal/attention_plan.zig:18  pub const sliding_prompt_min_rows`.
    pub const SLIDING_PROMPT_MIN_ROWS: u32 = 2;
    /// Upstream: `metal/attention_plan.zig:19  pub const sliding_prompt_threads`.
    pub const SLIDING_PROMPT_THREADS: u32 = 256;
    /// Upstream: `metal/attention_plan.zig:21  pub const decode_threads`.
    pub const DECODE_THREADS: u32 = 32;
    /// Upstream: `metal/attention_plan.zig:22  pub const decode_fast_threads`.
    pub const DECODE_FAST_THREADS: u32 = 128;
    /// Upstream: `metal/attention_plan.zig:23  pub const merge_threads`.
    pub const MERGE_THREADS: u32 = HEAD_DIM;

    /// Upstream: `metal/attention_plan.zig:45  pub const Layer`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Layer {
        pub window: u32,
        pub ring: u32,
        pub chunk: u32,
        pub tau: bool,
    }

    impl Layer {
        /// Upstream: `metal/attention_plan.zig:47  pub fn sliding`.
        #[must_use]
        pub fn sliding(window: u32, rows: u32) -> Layer {
            Layer {
                window,
                ring: ring_for(window, rows),
                chunk: SLIDING_CHUNK,
                tau: false,
            }
        }

        /// Upstream: `metal/attention_plan.zig:50  pub fn global`.
        #[must_use]
        pub fn global(capacity: u32) -> Layer {
            Layer {
                window: 0,
                ring: (capacity as usize).next_multiple_of(TILE_KEYS as usize) as u32,
                chunk: GLOBAL_CHUNK,
                tau: true,
            }
        }
    }

    /// Upstream: `metal/attention_plan.zig:56  pub const Rows`.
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

    /// Upstream: `metal/attention_plan.zig:58  pub fn ringFor`.
    #[must_use]
    pub fn ring_for(window: u32, rows: u32) -> u32 {
        (window as usize + rows as usize - 1).next_multiple_of(TILE_KEYS as usize) as u32
    }

    /// Upstream: `metal/attention_plan.zig:61  pub fn chunks`.
    #[must_use]
    pub fn chunks(last_pos: usize, chunk: u32) -> u32 {
        (last_pos / chunk as usize + 1) as u32
    }

    /// Upstream: `metal/attention_plan.zig:64  pub fn slotsFor`.
    #[must_use]
    pub fn slots_for(l: Layer, context: usize) -> u32 {
        if l.window > 0 {
            return (l.window - 1) / l.chunk + 2;
        }
        chunks(context - 1, l.chunk)
    }

    /// Upstream: `metal/attention_plan.zig:68  pub fn split`.
    #[must_use]
    pub fn split(r: Rows, stride: u32, slots: usize) -> bool {
        r.rows <= SPLIT_ROWS
            && r.rows as usize * r.heads as usize * stride as usize * SUBS as usize <= slots
    }

    /// Upstream: `metal/attention_plan.zig:71  pub fn usePrompt`.
    #[must_use]
    pub fn use_prompt(r: Rows, l: Layer, stride: u32, slots: usize) -> bool {
        l.window == 0 && r.streams == 1 && !split(r, stride, slots)
    }

    /// Upstream: `metal/attention_plan.zig:72  pub fn useSlidingPrompt`.
    #[must_use]
    pub fn use_sliding_prompt(r: Rows, l: Layer) -> bool {
        l.window > 0
            && r.streams == 1
            && r.rows >= SLIDING_PROMPT_MIN_ROWS
            && r.kv_heads > 0
            && r.heads == r.kv_heads * 3
    }

    /// Upstream: `metal/attention_plan.zig:75  pub fn partialSlot`.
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

    /// Upstream: `metal/attention_plan.zig:83  pub fn useGqa3`.
    #[must_use]
    pub fn use_gqa3(r: Rows) -> bool {
        r.kv_heads > 0 && r.heads == 3 * r.kv_heads
    }

    /// Upstream: `metal/attention_plan.zig:88  pub fn activeChunks`.
    #[must_use]
    pub fn active_chunks(l: Layer, last_pos: usize) -> u32 {
        let needed = chunks(last_pos, l.chunk);
        if l.window > 0 {
            needed.min(slots_for(l, last_pos + 1))
        } else {
            needed
        }
    }

    /// Upstream: `metal/attention_plan.zig:92  pub const Path`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Path {
        Decode,
        DecodeGqa,
        Prompt,
        SlidingPrompt,
    }

    /// Upstream: `metal/attention_plan.zig:93  pub const Launch`.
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

    /// Upstream: `metal/attention_plan.zig:95  pub fn attendSlidingPrompt`.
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
        let blocks = r.rows.div_ceil(2);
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

    /// Upstream: `metal/attention_plan.zig:125  pub fn attend`.
    ///
    /// # Errors
    /// [`Error::Inkling2Partials`] when the layer needs more partial slots
    /// than `stride` holds.
    pub fn attend(r: Rows, l: Layer, stride: u32, slots: usize) -> Result<Launch, Error> {
        if slots_for(l, r.last_pos as usize + 1) > stride {
            return Err(Error::Inkling2Partials);
        }
        let merge_grid = [r.rows * r.heads, 1, 1];
        if use_prompt(r, l, stride, slots) {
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
}

use mini_attention as p;

/// Upstream: `decode_depth.zig:4  pub const min_context`.
pub const MIN_CONTEXT: u32 = 1024;
/// Upstream: `decode_depth.zig:5  pub const max_context`.
pub const MAX_CONTEXT: u32 = 1_048_576;
/// Upstream: `decode_depth.zig:7  pub const raw_chunk`.
pub const RAW_CHUNK: u32 = p::GLOBAL_SUB;
/// Upstream: `decode_depth.zig:8  pub const per_chunk`.
pub const PER_CHUNK: u32 = p::SUBS;
/// Upstream: `decode_depth.zig:6  pub const max_stride`.
pub const MAX_STRIDE: u32 = MAX_CONTEXT / RAW_CHUNK;

/// Upstream: `decode_depth.zig:9  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub live_keys: u32,
    pub raw_stride: u32,
    pub active_subs: u32,
    pub original_chunks: u32,
    pub raw_grid: [u32; 3],
    pub fold_grid: [u32; 3],
}

/// Upstream: `decode_depth.zig:18  pub const Request`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub decode: bool,
    pub pending_rows: Option<usize>,
    pub original: bool,
    pub segments: usize,
}

/// Bound the raw layout by the served context and the partial slots actually
/// allocated per head.
///
/// Upstream: `decode_depth.zig:21  pub fn capacity`.
#[must_use]
pub fn capacity(context: usize, allocated: u32) -> u32 {
    if context == 0 || context > MAX_CONTEXT as usize {
        return 0;
    }
    let chunks = ((context - 1) / p::GLOBAL_CHUNK as usize + 1) as u32;
    allocated.min(chunks * PER_CHUNK)
}

/// Keep the served request gate beside the geometry so dispatch tests
/// exercise both.
///
/// Upstream: `decode_depth.zig:28  pub fn selectServed`.
#[must_use]
pub fn select_served(
    request: Request,
    r: p::Rows,
    l: p::Layer,
    stride: u32,
    allocated_stride: u32,
) -> Option<Plan> {
    if !(request.decode || request.pending_rows == Some(1))
        || !request.original
        || request.segments != 1
    {
        return None;
    }
    select(r, l, stride, allocated_stride)
}

/// The explicit capacity is the caller's real allocation, not the number of
/// currently active chunks.
///
/// Upstream: `decode_depth.zig:34  pub fn geometry`.
#[must_use]
pub fn geometry(last_pos: u32, original_stride: u32, capacity_stride: u32) -> Option<Plan> {
    if last_pos >= MAX_CONTEXT {
        return None;
    }
    let cap = capacity_stride.min(MAX_STRIDE);
    let needed = last_pos / p::GLOBAL_CHUNK + 1;
    if original_stride != needed || original_stride > cap / PER_CHUNK {
        return None;
    }
    Some(Plan {
        live_keys: last_pos + 1,
        raw_stride: original_stride * PER_CHUNK,
        active_subs: last_pos / RAW_CHUNK + 1,
        original_chunks: original_stride,
        raw_grid: [1, 8, last_pos / RAW_CHUNK + 1],
        fold_grid: [24, 1, 1],
    })
}

/// Upstream: `decode_depth.zig:49  pub fn select`.
#[must_use]
pub fn select(r: p::Rows, l: p::Layer, original_stride: u32, capacity_stride: u32) -> Option<Plan> {
    if r.rows != 1 || r.streams != 1 || r.heads != 24 || r.kv_heads != 8 {
        return None;
    }
    if l.window != 0 || !l.tau || l.ring == 0 || l.chunk != p::GLOBAL_CHUNK {
        return None;
    }
    if r.last_pos < MIN_CONTEXT - 1 {
        return None;
    }
    geometry(r.last_pos, original_stride, capacity_stride)
}

#[cfg(test)]
mod tests {
    use super::p;
    use super::*;

    /// Upstream: `decode_depth_test.zig:6`.
    #[test]
    fn depth_decode_admits_one_row_global_raw_states_from_1k_through_the_allocated_limit() {
        let l = p::Layer::global(65536);
        assert_eq!(
            select(
                p::Rows {
                    rows: 1,
                    last_pos: 1022,
                    ..Default::default()
                },
                l,
                1,
                64
            ),
            None
        );
        for pos in [
            1023u32, 1024, 2047, 4095, 7167, 8190, 8191, 8192, 16383, 16384, 32767, 65535,
        ] {
            let stride = p::slots_for(l, pos as usize + 1);
            let rows = p::Rows {
                rows: 1,
                last_pos: pos,
                ..Default::default()
            };
            assert!(select(rows, l, stride, 64).is_some());
            let got = select(rows, l, stride, 64).unwrap();
            assert_eq!([1, 8, pos / 1024 + 1], got.raw_grid);
            assert_eq!([24, 1, 1], got.fold_grid);
            assert_eq!(stride * 16, got.raw_stride);
            assert_eq!(pos + 1, got.live_keys);
            assert!(got.raw_stride <= 64 && got.active_subs <= got.raw_stride);
        }
    }

    /// Upstream: `decode_depth_test.zig:21`.
    #[test]
    fn short_depth_replaces_the_served_prompt_route_and_keeps_wider_verification_windows_on_their_old_paths()
     {
        let l = p::Layer::global(65536);
        let request = Request {
            decode: false,
            pending_rows: Some(1),
            original: true,
            segments: 1,
        };
        for keys in [1024u32, 2048, 4096, 7168] {
            let rows = p::Rows {
                rows: 1,
                last_pos: keys - 1,
                ..Default::default()
            };
            let old = p::attend(rows, l, 1, 0).unwrap();
            assert_eq!(p::Path::Prompt, old.path);
            assert_eq!([1, 8, 1], old.grid);
            assert!(select_served(request, rows, l, 1, 64).is_some());
            let launch = select_served(request, rows, l, 1, 64).unwrap();
            assert_eq!([1, 8, keys / 1024], launch.raw_grid);
            assert_eq!(1, launch.original_chunks);
        }
        for rows in [2u32, 4, 8, 16] {
            let verify = Request {
                decode: false,
                pending_rows: Some(rows as usize),
                original: true,
                segments: 1,
            };
            assert_eq!(
                select_served(
                    verify,
                    p::Rows {
                        rows,
                        last_pos: 2047,
                        ..Default::default()
                    },
                    l,
                    1,
                    64
                ),
                None
            );
        }
    }

    /// Upstream: `decode_depth_test.zig:40`.
    #[test]
    fn depth_decode_refuses_insufficient_storage_and_leaves_every_other_route_unchanged() {
        let r = p::Rows {
            rows: 1,
            last_pos: 16384,
            ..Default::default()
        };
        let l = p::Layer::global(131072);
        assert_eq!(select(r, l, 2, 31), None);
        assert_eq!(select(r, l, 1, 64), None);
        assert_eq!(
            select(
                p::Rows {
                    rows: 1,
                    last_pos: 65536,
                    ..Default::default()
                },
                l,
                5,
                64
            ),
            None
        );
        assert_eq!(
            select(
                p::Rows {
                    rows: 2,
                    last_pos: 16384,
                    ..Default::default()
                },
                l,
                2,
                64
            ),
            None
        );
        assert_eq!(
            select(
                p::Rows {
                    rows: 1,
                    last_pos: 16384,
                    streams: 2,
                    ..Default::default()
                },
                l,
                2,
                64
            ),
            None
        );
        assert_eq!(
            select(
                p::Rows {
                    rows: 1,
                    heads: 12,
                    kv_heads: 4,
                    last_pos: 16384,
                    ..Default::default()
                },
                l,
                2,
                64
            ),
            None
        );
        assert_eq!(select(r, p::Layer::sliding(1024, 1), 5, 64), None);
    }

    /// Upstream: `decode_depth_test.zig:52`.
    #[test]
    fn depth_decode_borrows_the_row_partial_pool_through_the_served_context_ceiling() {
        let l = p::Layer::global(1048576);
        let request = Request {
            decode: false,
            pending_rows: Some(1),
            original: true,
            segments: 1,
        };
        for keys in [65536u32, 65537, 131072, 1048576] {
            let stride = p::slots_for(l, keys as usize);
            let rows = p::Rows {
                rows: 1,
                last_pos: keys - 1,
                ..Default::default()
            };
            assert!(select_served(request, rows, l, stride, 32 * 64).is_some());
            let got = select_served(request, rows, l, stride, 32 * 64).unwrap();
            assert_eq!(stride * 16, got.raw_stride);
            assert_eq!((keys - 1) / 1024 + 1, got.active_subs);
            assert_eq!(keys, got.live_keys);
            assert_eq!([1, 8, got.active_subs], got.raw_grid);
            let mut visited: u32 = 0;
            for chunk in 0..got.original_chunks {
                let last = 15u32.min((keys - 1 - chunk * 16384) / 1024);
                for sub in 0..=last {
                    assert_eq!(visited * 1024, chunk * 16384 + sub * 1024);
                    visited += 1;
                }
                assert!(chunk < (chunk + 1) * 16);
            }
            assert_eq!(got.active_subs, visited);
        }
        assert_eq!(
            select(
                p::Rows {
                    rows: 1,
                    last_pos: 1048576,
                    ..Default::default()
                },
                l,
                65,
                2048
            ),
            None
        );
        assert_eq!(
            select(
                p::Rows {
                    rows: 1,
                    last_pos: 65536,
                    ..Default::default()
                },
                l,
                5,
                79
            ),
            None
        );
    }

    /// Upstream: `decode_depth_test.zig:80`.
    #[test]
    fn depth_capacity_rounds_by_original_chunks_and_never_exceeds_the_allocated_scratch() {
        for (keys, raw) in [
            (65536usize, 64u32),
            (65537, 80),
            (131072, 128),
            (1048576, 1024),
        ] {
            assert_eq!(raw, capacity(keys, 2048));
            assert_eq!(raw.min(64), capacity(keys, 64));
        }
        assert_eq!(0, capacity(0, 2048));
        assert_eq!(0, capacity(1048577, 2048));
    }

    /// Upstream: `decode_depth_test.zig:92`.
    #[test]
    fn depth_raw_tiles_match_mains_subchunk_boundaries_and_in_place_folds_cannot_overwrite_unread_states()
     {
        for pos in 0..65536u32 {
            let stride = pos / p::GLOBAL_CHUNK + 1;
            let got = geometry(pos, stride, 64).unwrap();
            let mut visited: u32 = 0;
            for c in 0..got.original_chunks {
                let last = 15u32.min((pos - c * p::GLOBAL_CHUNK) / 1024);
                for u in 0..=last {
                    assert_eq!(visited * 1024, c * p::GLOBAL_CHUNK + u * 1024);
                    assert!(c <= c * 16 + u);
                    visited += 1;
                }
                assert!(c < (c + 1) * 16);
            }
            assert_eq!(got.active_subs, visited);
        }
    }
}

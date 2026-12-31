//! Host half of Gemma 4's CUDA forward: the prompt/round constants, the
//! embedding scale, the RoPE inverse-frequency tables and a stream's cache
//! byte count.
//!
//! Port of the host arithmetic of `zig/src/families/gemma4/cuda_forward.zig`:
//! `prompt_rows` `:16`, `round_rows` `:17`, `attend_rows` `:18`, `ring` `:21`,
//! `embedScale` `:31`, `inverseFrequencies` `:37` and `Model.streamBytes`
//! `:123`, with all four host inline walks (`:462`, `:473`, `:478`, `:491`)
//! mirrored. The CUDA `Model` (`init`/`build`/forward), kernels, buffers,
//! graph captures and the paged window view stay device-bound gaps.

use tensorfold_core::rope_freq;

use crate::config::{self, Geometry};

/// Rows a prompt chunk takes (`cuda_forward.zig:16  prompt_rows`).
pub const PROMPT_ROWS: usize = 512;
/// Rows a decode forward takes over every stream's window
/// (`cuda_forward.zig:17  round_rows`).
pub const ROUND_ROWS: usize = 128;
/// Rows a decode attention call takes (`cuda_forward.zig:18  attend_rows`).
pub const ATTEND_ROWS: usize = 16;
/// A sliding layer's ring: the window plus a prompt chunk, so a chunk never
/// overwrites keys its first row reads (`cuda_forward.zig:21  ring`).
pub const RING: usize = config::WINDOW + PROMPT_ROWS;

/// `sqrt(hidden)` as MLX multiplies by it: a weak-typed scalar rounded to bf16
/// first (`cuda_forward.zig:31  embedScale`).
///
/// Labelled adaptation: the weak-typed `sqrt` is Rust's `f32::sqrt` and the
/// bf16 round is the same integer add of `0x7FFF + ((b >> 16) & 1)`.
#[must_use]
pub fn embed_scale(hidden: usize) -> f32 {
    let x: f32 = (hidden as f32).sqrt();
    let b: u32 = x.to_bits();
    f32::from_bits((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF_0000)
}

/// fp32 inverse RoPE frequencies `[dim / 2]`: sliding as the Metal host
/// table; global core's proportional table, zero past 64 pairs
/// (`cuda_forward.zig:37  inverseFrequencies`).
pub fn inverse_frequencies(is_global: bool, out: &mut [f32]) {
    if !is_global {
        config::inverse_frequencies(false, out);
        return;
    }
    rope_freq::proportional(
        config::GLOBAL_THETA,
        config::GLOBAL_DIM,
        config::GLOBAL_ROTATED,
        out,
    );
}

/// Bytes one stream's caches take: the owning layers' (a shared layer reads
/// its owner's), rings `rings` rows each.
///
/// Upstream: `cuda_forward.zig:123  Model.streamBytes`.
///
/// Labelled adaptation: a free function over [`Geometry`] replaces the
/// `Model` method; the byte sum is identical.
#[must_use]
pub fn stream_bytes(geo: Geometry, layers: usize, context: usize, rings: usize) -> usize {
    let mut total: usize = 0;
    for i in 0..layers.min(geo.cache_layers()) {
        total += 2
            * (if config::global(i) { context } else { rings })
            * geo.kv_heads(i)
            * config::head_dim(i)
            * 2;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{E4B, GLOBAL_DIM, GLOBAL_ROTATED, GLOBAL_THETA, cache_owner};

    /// Mirrors `cuda_forward.zig:462  test "a stream's caches count the owning
    /// layers only: the E4B's 24 of 42"`.
    #[test]
    fn a_streams_caches_count_the_owning_layers_only_the_e4bs_24_of_42() {
        let g = E4B;
        let mut own: usize = 0;
        for i in 0..g.cache_layers() {
            own += 2
                * (if config::global(i) { 4096 } else { RING })
                * g.kv_heads(i)
                * config::head_dim(i)
                * 2;
        }
        assert_eq!(own, stream_bytes(g, g.layers, 4096, RING));
        assert_eq!(
            stream_bytes(g, 24, 4096, RING),
            stream_bytes(g, 42, 4096, RING)
        );
        assert!(stream_bytes(g, 23, 4096, RING) < stream_bytes(g, 24, 4096, RING));
        assert_eq!(Some(22), cache_owner(40, g.cache_layers()));
        assert_eq!(Some(23), cache_owner(41, g.cache_layers()));
    }

    /// Mirrors `cuda_forward.zig:473  test "the embedding scale is
    /// bf16(sqrt(hidden)): 62 for the 12B, 73.5 for the 31B"`.
    #[test]
    fn the_embedding_scale_is_bf16_sqrt_hidden_62_for_the_12b_73_5_for_the_31b() {
        assert_eq!(62.0_f32, embed_scale(3840));
        assert_eq!(73.5_f32, embed_scale(5376));
    }

    /// Mirrors `cuda_forward.zig:478  test "RoPE tables: sliding as Metal's
    /// host table, global zero past 64 pairs and decreasing before"`.
    #[test]
    fn rope_tables_sliding_as_metals_host_table_global_zero_past_64_pairs_and_decreasing_before() {
        let mut sl = [0f32; 128];
        let mut reference = [0f32; 128];
        inverse_frequencies(false, &mut sl);
        config::inverse_frequencies(false, &mut reference);
        assert_eq!(&reference, &sl);
        let mut gl = [0f32; 256];
        inverse_frequencies(true, &mut gl);
        assert_eq!(1.0_f32, gl[0]);
        for i in 1..64 {
            assert!(gl[i] < gl[i - 1] && gl[i] > 0.0);
        }
        for v in &gl[64..] {
            assert_eq!(0.0_f32, *v);
        }
    }

    /// Mirrors `cuda_forward.zig:491  test "the global table is core's
    /// proportional one, word for word the expression it replaced"`.
    #[test]
    fn the_global_table_is_cores_proportional_one_word_for_word_the_expression_it_replaced() {
        let mut gl = [0f32; 256];
        inverse_frequencies(true, &mut gl);
        for (i, v) in gl.iter().enumerate() {
            let mut old: f32 = 0.0; // the replaced form: 1 / f32(1e6^f32(2i / 512)), the reciprocal in f64
            if i < GLOBAL_ROTATED {
                let e: f32 = (2 * i) as f32 / GLOBAL_DIM as f32;
                let p: f32 = GLOBAL_THETA.powf(f64::from(e)) as f32;
                old = (1.0_f64 / f64::from(p)) as f32;
            }
            assert_eq!(old.to_bits(), v.to_bits(), "word {i}");
        }
    }
}

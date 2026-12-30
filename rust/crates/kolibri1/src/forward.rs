//! Kolibri-1's layer graph host side: prompt/decode row grids, ring sizing,
//! stream cache bytes, the host plan accounting and the RoPE frequency table.
//!
//! Port of the host-portable half of `zig/src/families/kolibri1/forward.zig`
//! (`elementsFrom` `:13`, `prompt_rows` `:18`, `round_rows` `:20`,
//! `page_tokens` `:22`, `rowsFor` `:25`, `ringSize` `:29`, `streamBytes`
//! `:117`, `Model.alloc` `:83`, `Model.denseSlots` `:332` and the host test
//! walks of `forward_test.zig`, `forward_rope_test.zig` and
//! `forward_offsets_test.zig`). CUDA device allocation/build, uploads,
//! kernels, graph capture/replay, the Metal forward and live checkpoint
//! binding need a driver and are not part of this slice.

use crate::config::{Config, MAX_LAYERS};

/// Prompt rows a forward takes: the chunk grid, from position 0.
///
/// Upstream: `forward.zig:18  pub const prompt_rows`.
pub const PROMPT_ROWS: usize = 8192;
/// Decode rows a forward takes over every stream's window.
///
/// Upstream: `forward.zig:20  pub const round_rows`.
pub const ROUND_ROWS: usize = 64;
/// Positions a full layer's page holds: tree attention's key group (512),
/// whole prompt tiles (64) and step rows (1).
///
/// Upstream: `forward.zig:22  pub const page_tokens`.
pub const PAGE_TOKENS: usize = 512;

/// bf16 elements from `origin` to `at`, signed: a cache made after `origin`
/// (attach's rings) may sit below it.
///
/// Upstream: `forward.zig:13  pub fn elementsFrom`.
#[must_use]
pub fn elements_from(origin: u64, at: u64) -> i64 {
    // `at -% origin` bit-cast to i64, then exact division by two bf16 bytes.
    (at.wrapping_sub(origin) as i64) / 2
}

/// Prompt rows a forward of a `context`-position model takes at most: the
/// chunk grid, or the whole context if less.
///
/// Upstream: `forward.zig:25  pub fn rowsFor`.
#[must_use]
pub fn rows_for(context: usize) -> usize {
    PROMPT_ROWS.min(context.saturating_add(63) / 64 * 64)
}

/// Keys a sliding layer keeps: a chunk's rows written before its first row
/// reads back its window.
///
/// Upstream: `forward.zig:29  pub fn ringSize`.
#[must_use]
pub fn ring_size(rows: usize, window: usize) -> usize {
    // 64: the window kernels' key tile.
    rows.saturating_add(window).saturating_add(63) / 64 * 64
}

/// A stream's rows in one forward: its cache slot, first position, tokens.
///
/// Upstream: `forward.zig:34  pub const Chain`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chain<'a> {
    pub slot: usize,
    pub p0: usize,
    pub tokens: &'a [u32],
}

/// Bytes one stream's caches take: full layers hold `context` positions,
/// sliding layers the ring (upstream `forward.zig:117  pub fn streamBytes`).
///
/// Layers reading another layer's cache (`kv_source_layers`) take none.
#[must_use]
pub fn stream_bytes(c: &Config, context: usize) -> usize {
    let mut total: usize = 0;
    for i in 0..c.layers {
        if c.kv_from[i].is_some() {
            continue;
        }
        let len = if c.full[i] {
            context
        } else {
            ring_size(rows_for(context), c.window)
        };
        total += 2 * len * c.kv_heads * c.head_dim * 2;
    }
    total
}

/// The site's f64 RoPE frequency rounded once to fp32:
/// `1 / theta^(2 j / D)` (the table `forward.zig:263  fn rope` builds from).
#[must_use]
pub fn rope_frequency(theta: f64, head_dim: usize, j: usize) -> f32 {
    let frac = (2 * j) as f64 / head_dim as f64;
    (1.0 / theta.powf(frac)) as f32
}

/// The host planning subset of `forward.zig`'s `Model`: the config, cache
/// geometry, `alloc`'s plan counter and the dense layers' slots.
///
/// Device pointers (`k`, `v`, `norms`, scratch buffers, RoPE tables, tap
/// rows) and `build`/`attach`/`stage`/`launch`/`captureStep`/`step` need
/// CUDA and are documented exclusions.
#[derive(Clone, Debug)]
pub struct Model {
    pub c: Config,
    pub context: usize,
    pub slots: usize,
    pub ring: usize,
    pub max_rows: usize,
    pub paged: bool,
    pub pages: usize,
    pub table: u64,
    pub origin: u64,
    pub planned: Option<usize>,
    pub dense: [u64; 2],
    pub k: Vec<u64>,
    pub v: Vec<u64>,
    pub caps: Vec<usize>,
}

impl Model {
    /// A host model with an empty plan (`planned: None`) or an on-plan
    /// model (`planned: Some(0)`) over `c`.
    #[must_use]
    pub fn host(c: Config, context: usize, slots: usize, max_rows: usize, paged: bool) -> Model {
        let ring = ring_size(max_rows, c.window);
        let k = vec![0u64; c.layers.min(MAX_LAYERS)];
        let v = k.clone();
        Model {
            c,
            context,
            slots,
            ring,
            max_rows,
            paged,
            pages: 0,
            table: 0,
            origin: 0,
            planned: None,
            dense: [0, 0],
            k,
            v,
            caps: if paged { vec![0; slots] } else { Vec::new() },
        }
    }

    /// `alloc`'s plan path: counts `max(bytes, 256)` when planning and hands
    /// back address 0 (nothing is allocated); device buffers are a gap.
    ///
    /// Upstream: `forward.zig:83  pub fn alloc`.
    pub fn alloc(&mut self, bytes: usize) -> u64 {
        if let Some(p) = &mut self.planned {
            *p += bytes.max(256);
        }
        0
    }

    /// The dense layers' one slot a row (expert 0 at weight 1), counted
    /// once for all (a plan's addresses are all 0).
    ///
    /// Upstream: `forward.zig:332  pub fn denseSlots`.
    pub fn dense_slots(&mut self, rows: usize) {
        if !self.c.dense[..self.c.layers].contains(&true) {
            return;
        }
        let ids = self.alloc(rows * 4);
        let weights = self.alloc(rows * 4);
        self.dense = [ids, weights];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};
    use crate::config_v11;
    use crate::paging;

    fn pinned() -> Config {
        let mut why = Why::default();
        config::parse(config::PINNED, &mut why).expect("pinned config")
    }

    fn pinned_v11() -> Config {
        let mut why = Why::default();
        config::parse(config_v11::PINNED, &mut why).expect("pinned 1.1 config")
    }

    /// Upstream: `forward_test.zig:6  test "kolibri1_1 plan: the two dense
    /// layers count their slot ids and weights once (8,192 rows: 65,536 bytes)"`.
    #[test]
    fn kolibri1_1_plan_the_two_dense_layers_count_their_slot_ids_and_weights_once() {
        let mut m = Model::host(pinned_v11(), 0, 1, ROUND_ROWS, false);
        m.dense = [0, 0];
        m.planned = Some(0);
        m.dense_slots(8192);
        assert_eq!(m.planned, Some(2 * 8192 * 4));
    }

    /// Upstream: `forward_test.zig:19  test "the ring holds a prompt chunk and
    /// a window, in whole key tiles"`.
    #[test]
    fn the_ring_holds_a_prompt_chunk_and_a_window_in_whole_key_tiles() {
        assert_eq!(ring_size(PROMPT_ROWS, 513), 8768);
        assert!(ring_size(PROMPT_ROWS, 513) - 513 >= PROMPT_ROWS);
    }

    /// Upstream: `forward_test.zig:24` (also `forward_rope_test.zig:4`) "the
    /// f64 angle table against core's words: 19 of 64 differ, first at 7".
    #[test]
    fn the_f64_angle_table_against_cores_words_19_of_64_differ_first_at_7() {
        const SITE_WORDS: [u32; 64] = [
            0x3f800000, 0x3f5dafd7, 0x3f3ff911, 0x3f263de0, 0x3f0ff59a, 0x3ef953cf, 0x3ed7e89b,
            0x3ebaf81a, 0x3ea1e89b, 0x3e8c3504, 0x3e72d424, 0x3e5247ed, 0x3e361887, 0x3e1db040,
            0x3e088d77, 0x3dec7fd5, 0x3dcccccd, 0x3db15978, 0x3d99940e, 0x3d84fe4d, 0x3d6655c3,
            0x3d47763f, 0x3d2cba15, 0x3d159348, 0x3d0186e2, 0x3ce054d2, 0x3cc24350, 0x3ca8398b,
            0x3c91ad39, 0x3c7c4d33, 0x3c5a7bf1, 0x3c3d3311, 0x3c23d70a, 0x3c0de12d, 0x3bf5b9b0,
            0x3bd4ca14, 0x3bb8449c, 0x3b9f91cc, 0x3b8a2e77, 0x3b6f520d, 0x3b4f3e37, 0x3b33770f,
            0x3b1b690d, 0x3b06946f, 0x3ae91528, 0x3ac9d75c, 0x3aaec98e, 0x3a975c0e, 0x3a83126f,
            0x3a6301e2, 0x3a44948c, 0x3a2a3b43, 0x3a136a16, 0x39ff4fad, 0x39dd1726, 0x39bf74d7,
            0x39a5cb5f, 0x398f9272, 0x3978a814, 0x395753e5, 0x393a7753, 0x39217917, 0x390bd472,
            0x38f22ce3,
        ];
        const CORE_WORDS: [u32; 64] = [
            0x3f800000, 0x3f5dafd7, 0x3f3ff911, 0x3f263de0, 0x3f0ff59a, 0x3ef953cf, 0x3ed7e89b,
            0x3ebaf81b, 0x3ea1e89b, 0x3e8c3504, 0x3e72d423, 0x3e5247ed, 0x3e361887, 0x3e1db040,
            0x3e088d77, 0x3dec7fd6, 0x3dcccccd, 0x3db15978, 0x3d99940d, 0x3d84fe4d, 0x3d6655c2,
            0x3d47763f, 0x3d2cba15, 0x3d159348, 0x3d0186e3, 0x3ce054d2, 0x3cc2434f, 0x3ca8398b,
            0x3c91ad39, 0x3c7c4d33, 0x3c5a7bf2, 0x3c3d3311, 0x3c23d70a, 0x3c0de12d, 0x3bf5b9b0,
            0x3bd4ca15, 0x3bb8449c, 0x3b9f91cc, 0x3b8a2e77, 0x3b6f520e, 0x3b4f3e38, 0x3b33770f,
            0x3b1b690d, 0x3b06946f, 0x3ae91528, 0x3ac9d75c, 0x3aaec98e, 0x3a975c0e, 0x3a83126f,
            0x3a6301e2, 0x3a44948c, 0x3a2a3b44, 0x3a136a16, 0x39ff4fac, 0x39dd1725, 0x39bf74d7,
            0x39a5cb60, 0x398f9272, 0x3978a815, 0x395753e4, 0x393a7753, 0x39217916, 0x390bd472,
            0x38f22ce2,
        ];
        let theta = 1e4f64;
        let dh = 128usize;
        let mut core = [0f32; 64];
        tensorfold_core::rope_freq::inverse_frequencies(theta, dh, &mut core);
        let mut differ = 0usize;
        let mut first: Option<usize> = None;
        let mut max_ulp: u32 = 0;
        for j in 0..64 {
            let site = rope_frequency(theta, dh, j);
            assert_eq!(SITE_WORDS[j], site.to_bits(), "site word {j}");
            assert_eq!(CORE_WORDS[j], core[j].to_bits(), "core word {j}");
            let a = site.to_bits();
            let b = core[j].to_bits();
            if a != b {
                differ += 1;
                if first.is_none() {
                    first = Some(j);
                }
                max_ulp = max_ulp.max(a.abs_diff(b));
            }
        }
        assert_eq!(differ, 19);
        assert_eq!(first, Some(7));
        assert_eq!(max_ulp, 1);
    }

    /// Upstream: `forward_rope_test.zig:4` is the same walk declared in its
    /// own root test file.
    #[test]
    fn forward_rope_table_matches_the_forward_test_walk() {
        let theta = 1e4f64;
        let mut core = [0f32; 64];
        tensorfold_core::rope_freq::inverse_frequencies(theta, 128, &mut core);
        assert_eq!(core[7].to_bits(), 0x3ebaf81b);
        assert_eq!(rope_frequency(theta, 128, 7).to_bits(), 0x3ebaf81a);
        let differ = (0..64)
            .filter(|&j| rope_frequency(theta, 128, j).to_bits() != core[j].to_bits())
            .count();
        assert_eq!(differ, 19);
    }

    /// Upstream: `forward_test.zig:75  test "a page's bytes: the pool's layout
    /// and the kernels' stride agree"`.
    #[test]
    fn a_pages_bytes_the_pools_layout_and_the_kernels_stride_agree() {
        let c = pinned();
        let mut m = Model::host(c, 32768, 1, ROUND_ROWS, false);
        m.context = 32768;
        m.ring = ring_size(PROMPT_ROWS, m.c.window);
        assert_eq!(paging::page_bytes(&m), paging::layout(&m).page_bytes());
        assert_eq!(paging::layout(&m).group().layers, 10);
    }

    /// Upstream: `forward_test.zig:85  test "kolibri1_1 sizing: a
    /// 2,048-token window's 3,072 positions take 3,072-row chunks and a
    /// 3,648-key ring, not 8,768"`.
    #[test]
    fn kolibri1_1_sizing_a_3072_position_context_takes_3072_row_chunks_and_a_3648_key_ring() {
        let c = pinned_v11();
        assert_eq!(rows_for(3072), 3072);
        assert_eq!(rows_for(17408), PROMPT_ROWS);
        assert_eq!(ring_size(rows_for(3072), c.window), 3648);
        // the served stream's bytes: 40 sliding rings of 3,648 keys and 4
        // indexed owners of 3,072, K and V, bf16
        let per = 2 * c.kv_heads * c.head_dim * 2;
        assert_eq!(stream_bytes(&c, 3072), per * (40 * 3648 + 4 * 3072));
    }

    /// Upstream: `forward_test.zig:96  test "context sizing: every context's
    /// chunk fits its rows, a round fits the ring past the window, 8,192 on
    /// keeps the grid"`.
    #[test]
    fn context_sizing_every_chunk_fits_a_round_fits_the_ring_and_8192_on_keeps_the_grid() {
        let mut c = 1usize;
        while c <= 20000 {
            let rows = rows_for(c);
            assert!(rows >= c.min(PROMPT_ROWS) && rows >= ROUND_ROWS);
            assert!(ring_size(rows, 513) - 513 >= rows);
            if c >= PROMPT_ROWS {
                assert_eq!(rows, PROMPT_ROWS);
            }
            c += 1;
        }
    }

    /// Upstream: `forward_offsets_test.zig:4  test "cache offsets from the
    /// tree origin are signed: a ring made below the origin counts back"`.
    #[test]
    fn cache_offsets_from_the_tree_origin_are_signed() {
        assert_eq!(elements_from(0x1000, 0x1100), 128);
        assert_eq!(elements_from(0x1100, 0x1000), -128);
        assert_eq!(elements_from(0x7f00_0000_0000, 0x7f00_0000_0000), 0);
    }
}

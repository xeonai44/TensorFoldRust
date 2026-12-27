//! Per-sequence multimodal prompt state for Hy4-flash: ViT features, 4-stream splice map, and 3D M-RoPE positions.
//!
//! Port of `zig/src/families/hy4_flash/fp8/media.zig` (296 lines). The host
//! planning surface is ported: placeholder validation and plan
//! (`validatePlaceholders`), layout token refusal (`checkLayoutTokens`),
//! `deltaAt`, `shiftSkippedSrc`, and the host byte lengths of `SeqMedia`.
//! `SeqMedia`'s device buffers, `spliceChunk`, `prepareRank0` and
//! `receiveFollower` (ViT encode, rope table, TP broadcast) are CUDA runtime
//! and omitted. `cuda_index.rope_pairs` is 32 (`index_weights.zig:17`).
#![allow(non_upper_case_globals)]

use crate::vision_config::{Config, MAX_PATCHES, MERGE, PATCH_WIDTH, Run};

pub const rope_pairs: usize = 32;

/// Why prompt media planning refuses the request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadImageCount,
    BadImageGrid,
    BadImagePatches,
    BadImagePlaceholders,
    Hy4VideoUnsupported,
    MissingLayerSrc,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadImageCount => "BadImageCount",
            Error::BadImageGrid => "BadImageGrid",
            Error::BadImagePatches => "BadImagePatches",
            Error::BadImagePlaceholders => "BadImagePlaceholders",
            Error::Hy4VideoUnsupported => "Hy4VideoUnsupported",
            Error::MissingLayerSrc => "MissingLayerSrc",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// One prompt image: tower input `pixels` for the `tokens` placeholder rows from `at`.
///
/// Upstream: `core/lanes/stream.zig:104  pub const Image` (the fields media reads).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Image<'a> {
    pub pixels: &'a [f32],
    pub gh: u32,
    pub gw: u32,
    pub at: u32,
    pub tokens: u32,
}

/// Exact 3D M-RoPE shift for prompt prefix `[0, at)` (0 before any image; matches `vcfg.layout` at `prompt_len`).
///
/// Upstream: `media.zig:91  pub fn deltaAt`.
#[must_use]
pub fn delta_at(pos3_host: &[i32], prompt_len: usize, at: usize) -> i32 {
    if at == 0 || prompt_len == 0 {
        return 0;
    }
    let n = at.min(prompt_len);
    let mut max_p: i32 = -1;
    for plane in 0..3 {
        let base = plane * prompt_len;
        for &pv in &pos3_host[base..base + n] {
            max_p = max_p.max(pv);
        }
    }
    (max_p + 1) - n as i32
}

/// Upstream: `media.zig:104  pub fn shiftSkippedSrc`.
///
/// # Panics
/// When `skip_feat_rows` does not fit in `i32`.
pub fn shift_skipped_src(src: &mut [i32], skip_feat_rows: usize) {
    if skip_feat_rows == 0 {
        return;
    }
    let skip_i32 = i32::try_from(skip_feat_rows).expect("skip_feat_rows fits i32");
    for idx in src.iter_mut() {
        if *idx >= 0 {
            *idx = if *idx < skip_i32 { -1 } else { *idx - skip_i32 };
        }
    }
}

/// Upstream: `media.zig:111  pub const PlaceholderPlan`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlaceholderPlan {
    pub runs: Vec<Run>,
    pub count: usize,
    pub total_patches: usize,
    pub skip_imgs: usize,
    pub skip_feat_rows: usize,
    pub enc_feat_rows: usize,
}

/// Validates image runs, markers, non-overlap, and patch budget against `ids` without needing a GPU.
///
/// Upstream: `media.zig:121  pub fn validatePlaceholders`.
///
/// # Errors
/// `BadImageCount`, `BadImageGrid`, `BadImagePatches` or
/// `BadImagePlaceholders` as upstream.
pub fn validate_placeholders(
    c: &Config,
    max_images: u32,
    ids: &[u32],
    images: &[Image<'_>],
    resumed_at: usize,
) -> Result<PlaceholderPlan, Error> {
    if images.is_empty() || images.len() > max_images as usize || images.len() > 64 {
        return Err(Error::BadImageCount);
    }
    let mut plan = PlaceholderPlan {
        runs: vec![
            Run {
                at: 0,
                gh: 0,
                gw: 0,
            };
            images.len()
        ],
        count: images.len(),
        ..PlaceholderPlan::default()
    };
    let mut prev_end = 0usize;
    for (i, im) in images.iter().enumerate() {
        let r = Run {
            at: im.at,
            gh: im.gh,
            gw: im.gw,
        };
        if r.gh == 0 || r.gw == 0 || r.gh % MERGE != 0 || r.gw % MERGE != 0 {
            return Err(Error::BadImageGrid);
        }
        let tokens = Run::tokens(r);
        if im.tokens as usize != tokens || im.pixels.len() != Run::patches_count(r) * PATCH_WIDTH {
            return Err(Error::BadImagePatches);
        }
        let begin = r.at as usize;
        if r.at == 0 || begin <= prev_end || begin + tokens >= ids.len() {
            return Err(Error::BadImagePlaceholders);
        }
        if ids[begin - 1] != c.image_start || ids[begin + tokens] != c.image_end {
            return Err(Error::BadImagePlaceholders);
        }
        for &tok in &ids[begin..begin + tokens] {
            if tok != c.image_token {
                return Err(Error::BadImagePlaceholders);
            }
        }
        prev_end = begin + tokens;
        plan.total_patches += Run::patches_count(r);
        plan.runs[i] = r;
        if plan.skip_imgs == i && prev_end <= resumed_at {
            plan.skip_imgs += 1;
            plan.skip_feat_rows += tokens;
        } else {
            plan.enc_feat_rows += tokens;
        }
    }
    if plan.total_patches > MAX_PATCHES {
        return Err(Error::BadImageGrid);
    }
    Ok(plan)
}

/// Refuses stray `image_token` outside validated runs and any `video_token` in the prompt.
///
/// Upstream: `media.zig:153  pub fn checkLayoutTokens`.
///
/// # Errors
/// `Hy4VideoUnsupported` for any video token; `BadImagePlaceholders` for an
/// image token whose `src` is `-1`; `MissingLayerSrc` when `src` is shorter
/// than `ids`.
pub fn check_layout_tokens(c: &Config, ids: &[u32], src: &[i32]) -> Result<(), Error> {
    if src.len() < ids.len() {
        return Err(Error::MissingLayerSrc);
    }
    for (at, &tok) in ids.iter().enumerate() {
        if tok == c.video_token {
            return Err(Error::Hy4VideoUnsupported);
        }
        if tok == c.image_token && src[at] < 0 {
            return Err(Error::BadImagePlaceholders);
        }
    }
    Ok(())
}

/// Host byte lengths of `SeqMedia.allocate`'s buffers (no device allocation).
///
/// Upstream: `media.zig:21  SeqMedia.allocate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeqMediaPlan {
    pub prompt_cap: usize,
    pub feat_bytes: usize,
    pub src_idx_bytes: usize,
    pub pos3_bytes: usize,
    pub mrope_cs_bytes: usize,
    pub src_host_len: usize,
    pub pos3_host_len: usize,
}

#[must_use]
pub fn seq_media_plan(prompt_len: usize, feat_rows: usize, out_hidden: usize) -> SeqMediaPlan {
    let prompt_cap = (prompt_len.max(4)).div_ceil(4) * 4;
    SeqMediaPlan {
        prompt_cap,
        feat_bytes: (feat_rows * out_hidden * 2).max(16),
        src_idx_bytes: (prompt_len * 4).max(16),
        pos3_bytes: (3 * prompt_len * 4).max(16),
        mrope_cs_bytes: prompt_cap * rope_pairs * 8,
        src_host_len: prompt_len,
        pos3_host_len: 3 * prompt_len,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision_config;

    /// Upstream: `media.zig:238  test "cuda_media partial ViT skip shifts uncached src_idx while preserving 3D M-RoPE"`.
    #[test]
    fn partial_vit_skip_shifts_uncached_src_idx_while_preserving_3d_mrope() {
        let runs = [
            Run {
                at: 1,
                gh: 4,
                gw: 4,
            },
            Run {
                at: 9,
                gh: 4,
                gw: 4,
            },
        ];
        let mut src = [0i32; 16];
        let mut pos3 = [0i32; 48];
        let delta = vision_config::layout(16, &runs, &mut src, &mut pos3).expect("layout");
        assert_eq!(delta, -6);
        assert_eq!(delta_at(&pos3, 16, 1), 0);
        assert_eq!(delta_at(&pos3, 16, 8), -3);
        assert_eq!(delta_at(&pos3, 16, 16), delta);
        shift_skipped_src(&mut src, Run::tokens(runs[0]));
        assert_eq!(
            src,
            [-1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, -1]
        );
    }

    /// Upstream: `media.zig:254  test "cuda_media placeholder validation refuses missing markers, overlaps, stray image tokens and video tokens"`.
    #[test]
    fn placeholder_validation_refuses_missing_markers_overlaps_stray_image_tokens_and_video_tokens() {
        let c = Config::default();
        let px = vec![0.0f32; 16 * PATCH_WIDTH];
        // Valid prompt: [text, text, image_start, 6x image_token, image_end, text]
        let ids = [
            10u32,
            11,
            c.image_start,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_end,
            12,
        ];
        let good = [Image {
            pixels: &px,
            gh: 4,
            gw: 4,
            at: 3,
            tokens: 6,
        }];
        let plan = validate_placeholders(&c, 4, &ids, &good, 0).expect("valid plan");
        assert_eq!(plan.enc_feat_rows, 6);
        assert_eq!(plan.count, 1);
        let mut src = [0i32; 11];
        let mut pos3 = [0i32; 33];
        vision_config::layout(ids.len(), &plan.runs[..plan.count], &mut src, &mut pos3)
            .expect("layout");
        check_layout_tokens(&c, &ids, &src).expect("tokens match layout");
        // Prefix mark at 2 (before image) keeps shift 0 so a text-only request resuming it does not shift.
        assert_eq!(delta_at(&pos3, ids.len(), 2), 0);

        // Missing begin marker.
        let mut bad_begin = ids;
        bad_begin[2] = 99;
        assert_eq!(
            validate_placeholders(&c, 4, &bad_begin, &good, 0),
            Err(Error::BadImagePlaceholders)
        );

        // Missing end marker.
        let mut bad_end = ids;
        bad_end[9] = 99;
        assert_eq!(
            validate_placeholders(&c, 4, &bad_end, &good, 0),
            Err(Error::BadImagePlaceholders)
        );

        // Overlapping image runs.
        let overlap = [
            Image {
                pixels: &px,
                gh: 4,
                gw: 4,
                at: 3,
                tokens: 6,
            },
            Image {
                pixels: &px,
                gh: 4,
                gw: 4,
                at: 5,
                tokens: 6,
            },
        ];
        assert_eq!(
            validate_placeholders(&c, 4, &ids, &overlap, 0),
            Err(Error::BadImagePlaceholders)
        );

        // Stray image token outside a run.
        let mut stray = ids;
        stray[0] = c.image_token;
        assert_eq!(
            check_layout_tokens(&c, &stray, &src),
            Err(Error::BadImagePlaceholders)
        );

        // Video token in an image prompt.
        let mut vid = ids;
        vid[10] = c.video_token;
        assert_eq!(
            check_layout_tokens(&c, &vid, &src),
            Err(Error::Hy4VideoUnsupported)
        );
    }

    /// Port-added: refusal paths for counts/grids/patches, the resumed-prefix
    /// skip accounting, and the `SeqMediaPlan` buffer sizes.
    #[test]
    fn port_added_placeholder_refusals_skip_accounting_and_media_plan() {
        let c = Config::default();
        let px = vec![0.0f32; 16 * PATCH_WIDTH];
        let ids = [
            10u32,
            11,
            c.image_start,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_end,
            12,
        ];
        let good = [Image {
            pixels: &px,
            gh: 4,
            gw: 4,
            at: 3,
            tokens: 6,
        }];
        assert_eq!(
            validate_placeholders(&c, 4, &ids, &[], 0),
            Err(Error::BadImageCount)
        );
        assert_eq!(
            validate_placeholders(&c, 0, &ids, &good, 0),
            Err(Error::BadImageCount)
        );
        let odd_grid = [Image {
            pixels: &px,
            gh: 3,
            gw: 4,
            at: 3,
            tokens: 6,
        }];
        assert_eq!(
            validate_placeholders(&c, 4, &ids, &odd_grid, 0),
            Err(Error::BadImageGrid)
        );
        let mut short_px = [Image {
            pixels: &px[..8],
            gh: 4,
            gw: 4,
            at: 3,
            tokens: 6,
        }];
        assert_eq!(
            validate_placeholders(&c, 4, &ids, &short_px, 0),
            Err(Error::BadImagePatches)
        );
        short_px[0].pixels = &px;
        short_px[0].tokens = 5;
        assert_eq!(
            validate_placeholders(&c, 4, &ids, &short_px, 0),
            Err(Error::BadImagePatches)
        );
        // A prefix resume at/after the image's end skips its ViT rows.
        let skipped = validate_placeholders(&c, 4, &ids, &good, 9).expect("skipped");
        assert_eq!(skipped.skip_imgs, 1);
        assert_eq!(skipped.skip_feat_rows, 6);
        assert_eq!(skipped.enc_feat_rows, 0);
        let resumed_mid = validate_placeholders(&c, 4, &ids, &good, 8).expect("mid");
        assert_eq!(resumed_mid.skip_imgs, 0);
        assert_eq!(resumed_mid.enc_feat_rows, 6);
        // Layout token check refuses a short src slice.
        assert_eq!(
            check_layout_tokens(&c, &ids, &[0i32; 4]),
            Err(Error::MissingLayerSrc)
        );
        // Two images: second placeholder run begins at 11 after its begin marker at 10.
        let mut two = [
            10u32,
            11,
            c.image_start,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_end,
            c.image_start,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_token,
            c.image_end,
            12,
        ];
        let both = [
            Image {
                pixels: &px,
                gh: 4,
                gw: 4,
                at: 3,
                tokens: 6,
            },
            Image {
                pixels: &px,
                gh: 4,
                gw: 4,
                at: 11,
                tokens: 6,
            },
        ];
        let plan = validate_placeholders(&c, 4, &two, &both, 0).expect("two images");
        assert_eq!(plan.enc_feat_rows, 12);
        assert_eq!(plan.total_patches, 32);
        // Break the second image's placeholder to pin the check over both runs.
        let mut src2 = vec![0i32; two.len()];
        let mut pos2 = vec![0i32; 3 * two.len()];
        vision_config::layout(two.len(), &plan.runs, &mut src2, &mut pos2).expect("layout 2");
        check_layout_tokens(&c, &two, &src2).expect("two-image layout tokens");
        two[14] = 77;
        assert_eq!(
            validate_placeholders(&c, 4, &two, &both, 0),
            Err(Error::BadImagePlaceholders)
        );

        let plan = seq_media_plan(11, 6, 3072);
        assert_eq!(plan.prompt_cap, 12);
        assert_eq!(plan.feat_bytes, 6 * 3072 * 2);
        assert_eq!(plan.src_idx_bytes, 44);
        assert_eq!(plan.pos3_bytes, 3 * 11 * 4);
        assert_eq!(plan.mrope_cs_bytes, 12 * 32 * 8);
        assert_eq!(plan.src_host_len, 11);
        assert_eq!(plan.pos3_host_len, 33);
        let empty = seq_media_plan(0, 0, 3072);
        assert_eq!(empty.prompt_cap, 4);
        assert_eq!(empty.feat_bytes, 16);
        assert_eq!(empty.src_idx_bytes, 16);
        assert_eq!(empty.pos3_bytes, 16);
    }
}

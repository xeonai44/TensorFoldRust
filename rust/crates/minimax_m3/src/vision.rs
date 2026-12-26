//! MiniMax-M3's image tower on Metal: patch embedding, 32 CLIP layers with
//! axial RoPE, the merging projector.
//!
//! Port of `zig/src/families/minimax_m3/vision.zig` (386 lines): the processor
//! settings and image preparation, the moved head dims, the axial tables and
//! the scratch layout. Metal pipelines, checkpoints and launches (`Vision.load`,
//! `encode`, `inject`, `layer`) need a device and stay gaps.

use tensorfold_core::picture::Rgb;
use tensorfold_core::picture_identity;
use tensorfold_core::picture_patches::{self as patches, Patches, Prepared};
use tensorfold_core::picture_resample::Kind;

/// Upstream: `vision.zig:11  pub const width`.
pub const WIDTH: u32 = 1280;
/// Upstream: `vision.zig:12  pub const heads`.
pub const HEADS: u32 = 16;
/// Upstream: `vision.zig:13  pub const head_dim`.
pub const HEAD_DIM: u32 = 80;
/// Upstream: `vision.zig:14  pub const depth`.
pub const DEPTH: u32 = 32;
/// Upstream: `vision.zig:15  pub const mlp_inter`.
pub const MLP_INTER: u32 = 5120;
/// The projector's width and the language model's.
///
/// Upstream: `vision.zig:16  pub const hidden`.
pub const HIDDEN: u32 = 6144;
/// Upstream: `vision.zig:17  pub const merge`.
pub const MERGE: u32 = 2;
/// Channel by frame by row by column, the conv's own order.
///
/// Upstream: `vision.zig:18  pub const patch_width`.
pub const PATCH_WIDTH: usize = 3 * 2 * 14 * 14;
/// Each axis's frequencies: 2 * ((head_dim / 3) / 2) / 2.
///
/// Upstream: `vision.zig:19  const freqs`.
pub const FREQS: usize = 13;
/// 78 of the 80 head dims turn; the last two pass.
///
/// Upstream: `vision.zig:20  const rotated`.
pub const ROTATED: usize = 6 * FREQS;
/// Upstream: `vision.zig:21  const theta`.
pub const THETA: f64 = 10000.0;
/// Upstream: `vision.zig:22  const eps`.
pub const EPS: f32 = 1e-5;
/// The processor's max_pixels, 672 x 672: 48 x 48 patches.
///
/// Upstream: `vision.zig:23  pub const max_tokens`.
pub const MAX_TOKENS: u32 = 576;
/// Upstream: `vision.zig:24  const max_patches`.
pub const MAX_PATCHES: u32 = MAX_TOKENS * MERGE * MERGE;
/// Upstream: `vision.zig:25  pub const shard`.
pub const SHARD: &str = "model-vision.safetensors";
/// The tokenizer's image markers: the processor writes start, the image's
/// tokens, end (the template the token alone).
///
/// Upstream: `vision.zig:27  pub const image_start`.
pub const IMAGE_START: u32 = 200_029;
/// Upstream: `vision.zig:28  pub const image_end`.
pub const IMAGE_END: u32 = 200_030;

/// The image hash's family tag (`vision.zig:59  identity.ofBytes(0x3a3a, bytes)`).
pub const IMAGE_HASH_TAG: u64 = 0x3a3a;

/// The processor's settings as the shared Qwen-VL geometry reads them
/// (smart_resize by 28, CLIP's mean and std).
///
/// Upstream: `vision.zig:31  pub const image_config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageConfig {
    pub depth: u32,
    pub hidden: u32,
    pub heads: u32,
    pub intermediate: u32,
    pub out_hidden: u32,
    pub patch: u32,
    pub temporal: u32,
    pub merge: u32,
    pub positions: u32,
    pub image_token: u32,
    pub vision_start: u32,
    pub vision_end: u32,
    pub min_pixels: u64,
    pub max_pixels: u64,
    pub rescale: f64,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// Upstream: `vision.zig:31  pub const image_config`.
#[expect(
    clippy::excessive_precision,
    reason = "upstream's CLIP mean/std literals, rounded to f32"
)]
pub const IMAGE_CONFIG: ImageConfig = ImageConfig {
    depth: DEPTH,
    hidden: WIDTH,
    heads: HEADS,
    intermediate: MLP_INTER,
    out_hidden: HIDDEN,
    patch: 14,
    temporal: 2,
    merge: MERGE,
    positions: 0,
    image_token: 0,
    vision_start: 0,
    vision_end: 0,
    min_pixels: 4 * 28 * 28,
    max_pixels: 672 * 672,
    rescale: 1.0 / 255.0,
    mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
    std: [0.268_629_54, 0.261_302_58, 0.275_777_11],
};

impl ImageConfig {
    /// The processor's settings for `core/picture/patches`: Qwen2-VL's
    /// torchvision resize, fused normalization.
    ///
    /// Upstream: `core/qwen_vl/config.zig  Config.patches`.
    #[must_use]
    pub fn patches(&self) -> Patches {
        Patches {
            patch: self.patch,
            temporal: self.temporal,
            merge: self.merge,
            min_pixels: self.min_pixels,
            max_pixels: self.max_pixels,
            rescale: self.rescale,
            mean: self.mean,
            std: self.std,
            resize: Kind::Torch,
            fused: true,
        }
    }

    /// Image sides are multiples of this many pixels.
    ///
    /// Upstream: `core/qwen_vl/config.zig  Config.factor`.
    #[must_use]
    pub fn factor(&self) -> u32 {
        self.patch * self.merge
    }

    /// A patch's width: channel by frame by row by column.
    ///
    /// Upstream: `core/qwen_vl/config.zig  Config.patchWidth`.
    #[must_use]
    pub fn patch_width(&self) -> u32 {
        3 * self.temporal * self.patch * self.patch
    }
}

/// Binary size of a side that failed the grid checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionError {
    ImageGrid,
    ImageTooLarge,
}

impl std::fmt::Display for VisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VisionError::ImageGrid => "ImageGrid",
            VisionError::ImageTooLarge => "ImageTooLarge",
        })
    }
}

impl std::error::Error for VisionError {}

/// An image's bytes to patches in merge order: torchvision's antialiased
/// bicubic (the fast processor's), then CLIP's.
///
/// Upstream: `vision.zig:47  pub fn prepare` (the host preparation through
/// `picture.decode`, `vl.geometry.bounds`, `vl.geometry.smartResize`,
/// `picture.resample.resize(.torch)` and `vl.geometry.patchify`).
///
/// # Errors
/// The decoder's refusal, a zero budget, or the aspect bound.
pub fn prepare(bytes: &[u8], budget: u32) -> Result<Prepared, patches::Error> {
    let rgb: Rgb = tensorfold_core::picture::decode(bytes).map_err(patches::Error::Picture)?;
    let id = picture_identity::of_bytes(IMAGE_HASH_TAG, bytes);
    patches::prepare_rgb(
        rgb,
        id,
        &IMAGE_CONFIG.patches(),
        budget.min(MAX_TOKENS),
    )
}

/// Head dims moved so the core qkv kernel's pairs (d, d + 40) are MiniMax's
/// (i, i + 39); q . k is unchanged.
///
/// Upstream: `vision.zig:62  fn moved`.
#[must_use]
pub fn moved(j: usize) -> usize {
    if j < 39 {
        j
    } else if j == 39 {
        78
    } else if j < 79 {
        j - 1
    } else {
        79
    }
}

/// Patch `i` of a grid `gw` patches wide, in merge order: its (row, column).
///
/// Upstream: `core/qwen_vl/grid.zig:5  pub fn place`.
#[must_use]
pub fn place(i: usize, gw: u32, merge: u32) -> [u32; 2] {
    let blocks_w = gw / merge;
    let merge32 = merge.max(1);
    let in_col: u32 = (i % merge32 as usize) as u32;
    let in_row: u32 = ((i / merge32 as usize) % merge32 as usize) as u32;
    let block_col: u32 = ((i / (merge32 * merge32) as usize) % blocks_w.max(1) as usize) as u32;
    let block_row: u32 = (i / (merge32 * merge32 * blocks_w.max(1)) as usize) as u32;
    [
        block_row * merge32 + in_row,
        block_col * merge32 + in_col,
    ]
}

/// The grid checks `encode` makes before touching the scratch.
///
/// Upstream: `vision.zig:243  pub fn encode` (its guard).
///
/// # Errors
/// `ImageGrid` for an empty or unmerged grid or the wrong patch count;
/// `ImageTooLarge` past `max_patches`.
pub fn check_grid(gh: u32, gw: u32, pixels_len: usize) -> Result<usize, VisionError> {
    let p = gh as usize * gw as usize;
    if p == 0 || gh % MERGE != 0 || gw % MERGE != 0 || pixels_len != p * PATCH_WIDTH {
        return Err(VisionError::ImageGrid);
    }
    if p > MAX_PATCHES as usize {
        return Err(VisionError::ImageTooLarge);
    }
    Ok(p)
}

/// Each patch's cos and sin over the moved head dims, for a `gh` x `gw` grid.
///
/// Upstream: `vision.zig:284  fn tables`.
///
/// # Errors
/// `ImageGrid` for an empty or unmerged grid, `ImageTooLarge` past
/// `max_patches`.
pub fn tables(gh: u32, gw: u32) -> Result<AxialTables, VisionError> {
    let p = gh as usize * gw as usize;
    if p == 0 || gh % MERGE != 0 || gw % MERGE != 0 {
        return Err(VisionError::ImageGrid);
    }
    if p > MAX_PATCHES as usize {
        return Err(VisionError::ImageTooLarge);
    }
    let mut inv = [0f64; FREQS];
    for (i, f) in inv.iter_mut().enumerate() {
        *f = 1.0 / THETA.powf((2 * i) as f64 / (2 * FREQS) as f64);
    }
    let dim = HEAD_DIM as usize;
    let mut cos = vec![0f32; p * dim];
    let mut sin = vec![0f32; p * dim];
    for i in 0..p {
        let at = place(i, gw, MERGE);
        // t, h, w: an image is frame 0
        let pos = [0f32, at[0] as f32, at[1] as f32];
        for j in 0..dim / 2 {
            // slot j and j + 40 hold MiniMax's dims j and j + 39 (j < 39):
            // axis j / 13, frequency j % 13
            let a: f32 = if j < ROTATED / 2 {
                pos[j / FREQS] * inv[j % FREQS] as f32
            } else {
                0.0
            };
            let (c, s) = (a.cos(), a.sin());
            for d in [j, j + dim / 2] {
                cos[i * dim + d] = c;
                sin[i * dim + d] = s;
            }
        }
    }
    Ok(AxialTables { cos, sin })
}

/// Each patch's cos and sin over a head, `[P, head_dim]` fp32.
#[derive(Clone, Debug, PartialEq)]
pub struct AxialTables {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

/// The scratch layout `Vision.load` makes at the largest image: the query rows
/// an attention pass scores, each view's bytes and its 256-byte-aligned offset.
///
/// Upstream: `vision.zig:224  Vision.load` (the `chunk` clamp and `parts`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScratchPlan {
    /// Query rows an attention pass scores.
    pub chunk: u32,
    /// Bytes of each view, in upstream's order.
    pub parts: [usize; 15],
    /// Each view's offset in the scratch, every part 256-byte aligned.
    pub offsets: [usize; 15],
    /// Total scratch bytes.
    pub total: usize,
}

/// Upstream: `vision.zig:224  Vision.load` (chunk and parts).
#[must_use]
pub fn scratch_plan() -> ScratchPlan {
    let p: usize = MAX_PATCHES as usize;
    let heads = HEADS as usize;
    let head_dim = HEAD_DIM as usize;
    let width = WIDTH as usize;
    let hidden = HIDDEN as usize;
    let mlp_inter = MLP_INTER as usize;
    // the scores take at most 256 MiB: every head's `chunk` query rows by P
    // keys in fp32
    let chunk = ((256usize << 20) / (heads * p * 4) / 64 * 64).clamp(64, p) as u32;
    let parts = [
        p * PATCH_WIDTH * 4,
        p * head_dim * 4,
        p * head_dim * 4,
        p * width * 4,
        p * width * 2,
        p * width * 2,
        p * 3 * width * 2,
        heads * p * head_dim * 4,
        heads * p * head_dim * 4,
        heads * p * head_dim * 4,
        heads * chunk as usize * p * 4,
        heads * chunk as usize * head_dim * 4,
        p * mlp_inter * 2,
        p * hidden * 2,
        p * hidden * 2,
    ];
    let mut offsets = [0usize; 15];
    let mut total: usize = 0;
    for (i, n) in parts.iter().enumerate() {
        offsets[i] = total;
        total += n.next_multiple_of(256);
    }
    ScratchPlan {
        chunk,
        parts,
        offsets,
        total,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors vision.zig:380: the moved head dims pair MiniMax's rotary halves
    /// and keep every dim once.
    #[test]
    fn the_moved_head_dims_pair_minimaxs_rotary_halves_and_keep_every_dim_once() {
        let mut seen = [false; HEAD_DIM as usize];
        for j in 0..HEAD_DIM as usize {
            seen[moved(j)] = true;
        }
        for s in seen {
            assert!(s);
        }
        for j in 0..39 {
            assert_eq!(moved(j) + 39, moved(j + HEAD_DIM as usize / 2));
        }
        assert_eq!([moved(39), moved(79)], [78, 79]);
    }

    /// Port-added: the processor settings and grid checks match the release
    /// and refuse empty, unmerged, wrong-sized or oversized images.
    #[test]
    fn port_added_processor_settings_and_grid_checks_match_the_release() {
        let c = IMAGE_CONFIG;
        assert_eq!(c.factor(), 28);
        assert_eq!(c.patch_width() as usize, PATCH_WIDTH);
        assert_eq!(MAX_PATCHES, 2304);
        assert_eq!(SHARD, "model-vision.safetensors");
        assert_eq!([IMAGE_START, IMAGE_END], [200_029, 200_030]);
        let p = c.patches();
        assert_eq!(p.resize, Kind::Torch);
        assert!(p.fused);
        assert_eq!(patches::bounds(&p, MAX_TOKENS), [3136, 451_584]);
        assert_eq!(check_grid(4, 6, 24 * PATCH_WIDTH), Ok(24));
        assert_eq!(check_grid(0, 4, 0), Err(VisionError::ImageGrid));
        assert_eq!(check_grid(3, 4, 12 * PATCH_WIDTH), Err(VisionError::ImageGrid));
        assert_eq!(check_grid(4, 6, 0), Err(VisionError::ImageGrid));
        assert_eq!(
            check_grid(50, 48, 2400 * PATCH_WIDTH),
            Err(VisionError::ImageTooLarge)
        );
        assert_eq!(
            check_grid(48, 48, MAX_PATCHES as usize * PATCH_WIDTH),
            Ok(MAX_PATCHES as usize)
        );
        // a 4 x 6 grid holds 6 merged rows, 2 x 3 blocks
        assert_eq!(
            check_grid(4, 6, 24 * PATCH_WIDTH).map(|p| p / (MERGE * MERGE) as usize),
            Ok(6)
        );
        // invalid bytes are refused by the decoder before any budget check
        assert!(matches!(
            prepare(b"not an image", 64),
            Err(patches::Error::Picture(_))
        ));
    }

    /// Port-added: the scratch plan at the largest image keeps 256-byte aligned
    /// views, the score cap at 256 MiB and every upstream part in order.
    #[test]
    fn port_added_scratch_plan_aligns_every_view_and_caps_the_scores() {
        let plan = scratch_plan();
        assert_eq!(plan.chunk, 1792);
        let p = MAX_PATCHES as usize;
        assert!(plan.chunk as usize >= 64 && plan.chunk as usize <= p);
        assert_eq!(
            plan.parts[10],
            HEADS as usize * plan.chunk as usize * p * 4
        );
        assert!(plan.parts[10] <= 256 << 20);
        let mut at = 0usize;
        for (i, n) in plan.parts.iter().enumerate() {
            assert_eq!(plan.offsets[i], at);
            assert_eq!(at % 256, 0);
            at += n.next_multiple_of(256);
        }
        assert_eq!(plan.total, at);
        assert_eq!(plan.parts.len(), 15);
        assert_eq!(plan.parts[0], p * PATCH_WIDTH * 4);
        assert_eq!(plan.parts[14], p * HIDDEN as usize * 2);
    }

    /// Port-added: the axial tables follow merge order, the moved head dims,
    /// and leave the first time axis and the last two dims unturned.
    #[test]
    fn port_added_axial_tables_follow_merge_order_and_the_moved_head_dims() {
        assert_eq!(place(0, 6, 2), [0, 0]);
        assert_eq!(place(4, 6, 2), [0, 2]);
        assert_eq!(place(12, 6, 2), [2, 0]);
        assert_eq!(place(23, 6, 2), [3, 5]);
        let t = tables(2, 2).expect("a merged grid");
        let dim = HEAD_DIM as usize;
        assert_eq!(t.cos.len(), 4 * dim);
        assert_eq!(t.sin.len(), 4 * dim);
        // patch 0 sits at (0, 0): every angle is zero
        for d in 0..dim {
            assert_eq!(t.cos[d], 1.0);
            assert_eq!(t.sin[d], 0.0);
        }
        // patch 3 sits at (1, 1) of the 2 x 2 grid
        let base = 3 * dim;
        let one_cos = 1f32.cos();
        let one_sin = 1f32.sin();
        assert_eq!(t.cos[base + 13], one_cos);
        assert_eq!(t.sin[base + 13], one_sin);
        assert_eq!(t.cos[base + 13 + 40], one_cos);
        assert_eq!(t.sin[base + 13 + 40], one_sin);
        assert_eq!(t.cos[base + 26], one_cos);
        assert_eq!(t.cos[base + 26 + 40], one_cos);
        // the time axis's slots and the last two dims do not turn
        for j in [0usize, 12, 39, 79] {
            assert_eq!(t.cos[base + j], 1.0, "dim {j}");
            assert_eq!(t.sin[base + j], 0.0, "dim {j}");
        }
        assert_eq!(tables(3, 4).err(), Some(VisionError::ImageGrid));
        assert_eq!(tables(0, 0).err(), Some(VisionError::ImageGrid));
    }
}

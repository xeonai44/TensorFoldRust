//! dots.mocr's CUDA image tower host slice: contract constants, scratch
//! geometry, patch rows, rotary frequencies, refusals and weight bytes.
//!
//! Port of the host-testable parts of
//! `zig/src/families/dots_mocr/cuda_tower.zig` (353 lines) and its tests
//! (`cuda_tower_test.zig`): the CUDA device launch, tower loading and shard
//! walks stay device/OS gaps.

use tensorfold_core::bf16_round;
use tensorfold_core::picture_patches;

use crate::config::{Config, Vision};
use crate::weights;

/// The largest image one call admits: the processor's 11,289,600 pixels in
/// 14 x 14 patches (HIP's max_patches).
///
/// Upstream: `cuda_tower.zig:18  pub const max_patches`.
pub const MAX_PATCHES: usize = 57_600;
/// `vit.Gemms`' own workspace.
pub const WORKSPACE_BYTES: u64 = 32 << 20;
/// The GEMM plans the tower keeps: each image size adds its own, so past
/// this many they go.
pub const MAX_PLANS: usize = 32;
/// The rotary's inverse frequencies: head dim 128 over (row, column), 32 an
/// axis.
pub const ROPE_PAIRS: usize = 32;
/// The patch projection's K on the device: 3 x 14 x 14 = 588 zero-padded to
/// a multiple of 8 for cuBLASLt's BF16 rows.
///
/// Upstream: `cuda_tower_weights.zig:14  pub const patch_k`.
pub const PATCH_K: usize = 592;

/// The chat template's image marks.
///
/// Upstream: `cuda_tower.zig:29  pub const Marks`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Marks {
    pub open: u32,
    pub image: u32,
    pub close: u32,
}

/// tokenizer.json's `<|img|>`, `<|imgpad|>` (config's image_token_id) and
/// `<|endofimg|>`.
pub const MARKS: Marks = Marks { open: 151_666, image: 151_665, close: 151_667 };
/// The marks the server checks are the tokenizer's added tokens.
pub const MARK_IDS: [u32; 3] = [MARKS.open, MARKS.image, MARKS.close];

/// Transformers' own float32 rotary inv_freq for the tower (theta 10,000,
/// dim 64), `fixtures/vision_inv_freq.txt`.
pub const INV_FREQ_BITS: [u32; ROPE_PAIRS] = parse_inv_freq(include_str!("../fixtures/vision_inv_freq.txt"));

const fn parse_inv_freq(text: &str) -> [u32; ROPE_PAIRS] {
    let bytes = text.as_bytes();
    let mut out = [0u32; ROPE_PAIRS];
    let mut i = 0usize;
    let mut at = 0usize;
    while at < bytes.len() && i < ROPE_PAIRS {
        while at < bytes.len()
            && (bytes[at] == b' ' || bytes[at] == b'\n' || bytes[at] == b',' || bytes[at] == b'\r')
        {
            at += 1;
        }
        if at + 2 > bytes.len() || bytes[at] != b'0' || (bytes[at + 1] != b'x' && bytes[at + 1] != b'X')
        {
            break;
        }
        at += 2;
        let mut v = 0u32;
        while at < bytes.len() {
            let d = match bytes[at] {
                b'0'..=b'9' => (bytes[at] - b'0') as u32,
                b'a'..=b'f' => (bytes[at] - b'a' + 10) as u32,
                b'A'..=b'F' => (bytes[at] - b'A' + 10) as u32,
                _ => break,
            };
            v = (v << 4) | d;
            at += 1;
        }
        out[i] = v;
        i += 1;
    }
    assert!(i == ROPE_PAIRS);
    out
}

/// The tower's rotary frequencies as float32 values.
#[must_use]
pub fn inv_freq() -> [f32; ROPE_PAIRS] {
    let mut out = [0f32; ROPE_PAIRS];
    for (o, b) in out.iter_mut().zip(INV_FREQ_BITS) {
        *o = f32::from_bits(b);
    }
    out
}

/// One call's device buffers at `patches` rows, each 256-byte aligned in one
/// allocation; the merger reuses them.
///
/// Upstream: `cuda_tower.zig:46  pub const Scratch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub px: u64,
    pub hw: u64,
    pub h: u64,
    pub xn: u64,
    pub r: u64,
    pub qkv: u64,
    pub att: u64,
    pub gu: u64,
    pub inv: u64,
    pub bytes: u64,
}

fn align256(n: u64) -> u64 {
    n.div_ceil(256) * 256
}

impl Scratch {
    /// The scratch layout for `patches` rows.
    ///
    /// Upstream: `cuda_tower.zig:61  pub fn of`.
    #[must_use]
    pub fn of(v: Vision, patches: u64) -> Scratch {
        let h = u64::from(v.hidden);
        let m = u64::from(v.intermediate);
        let mut s = Scratch::default();
        let parts = [
            (patches * PATCH_K as u64 * 2),
            (patches * 8),
            (patches * h * 2),
            (patches * h * 2),
            (patches * h * 2),
            (patches * 3 * h * 2),
            (patches * h * 2),
            (patches * 2 * m * 2),
            (ROPE_PAIRS as u64 * 4),
        ];
        let fields = [
            &mut s.px,
            &mut s.hw,
            &mut s.h,
            &mut s.xn,
            &mut s.r,
            &mut s.qkv,
            &mut s.att,
            &mut s.gu,
            &mut s.inv,
        ];
        for (field, bytes) in fields.into_iter().zip(parts) {
            *field = s.bytes;
            s.bytes += align256(bytes);
        }
        s
    }
}

/// A request's image tokens over all its images (--vision-image-tokens):
/// one largest image, as HIP.
pub const DEFAULT_IMAGE_TOKENS: u32 = (MAX_PATCHES / 4) as u32;
/// The chat template writes each image's open and close marks itself.
pub const TEMPLATE_WRAPS: bool = true;
/// The template's name for an image part.
pub const PART_TYPE: &str = "image";

/// The vision request limits.
///
/// Upstream: `cuda_tower.zig:95  Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub image_tokens: u32,
    pub max_images: u32,
}

/// The hours' refusal names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TowerError {
    DotsImageSize,
    DotsImageBudget,
    DotsGrid,
    DotsVisionLimits,
    AspectRatio,
    DotsTowerUnheardOf,
}

impl std::fmt::Display for TowerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TowerError::DotsImageSize => f.write_str("DotsImageSize"),
            TowerError::DotsImageBudget => f.write_str("DotsImageBudget"),
            TowerError::DotsGrid => f.write_str("DotsGrid"),
            TowerError::DotsVisionLimits => f.write_str("DotsVisionLimits"),
            TowerError::AspectRatio => f.write_str("AspectRatio"),
            TowerError::DotsTowerUnheardOf => f.write_str("DotsTowerUnheardOf"),
        }
    }
}

impl std::error::Error for TowerError {}

/// The words for the tower's refusals, through the engine's explain when
/// known.
///
/// Upstream: `cuda_tower.zig:143  pub fn explain`.
#[must_use]
pub fn explain(err: TowerError) -> Option<&'static str> {
    match err {
        TowerError::DotsImageSize => Some("dots.mocr reads images of at least 28 pixels a side"),
        TowerError::DotsImageBudget => Some(
            "the image takes more image tokens than the request's budget (--vision-image-tokens) or dots.mocr's 14,400 an image",
        ),
        TowerError::DotsGrid => {
            Some("the image's patches do not fill its grid in whole 2 x 2 merge blocks")
        }
        TowerError::DotsVisionLimits => {
            Some("--vision: dots.mocr takes at least one image token and one image a request")
        }
        TowerError::AspectRatio => picture_patches::problem(&picture_patches::Error::AspectRatio),
        TowerError::DotsTowerUnheardOf => None,
    }
}

/// A tower image's grid and pixels.
///
/// Upstream: `cuda_dense/recipe.zig  Image`'s read fields.
#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    pub pixels: &'a [f32],
    pub gh: u32,
    pub gw: u32,
    pub at: u64,
    pub tokens: u32,
}

/// A patch's values: 3 channels of patch x patch pixels (588).
fn patch_width(v: Vision) -> usize {
    3 * v.patch as usize * v.patch as usize
}

/// The image's patch rows, refused by name: a grid of whole merge blocks
/// whose pixels and tokens it fills.
///
/// Upstream: `cuda_tower.zig:253  pub fn rowsOf`.
///
/// # Errors
/// [`TowerError::DotsGrid`] for an unfilled or non-merge-block grid, or
/// [`TowerError::DotsImageBudget`] past [`MAX_PATCHES`].
pub fn rows_of_pixels(
    v: Vision,
    gh: u32,
    gw: u32,
    pixel_len: usize,
    tokens: u32,
) -> Result<usize, TowerError> {
    let n = gh as usize * gw as usize;
    let blocks = v.merge as usize * v.merge as usize;
    if n == 0 || gh % v.merge != 0 || gw % v.merge != 0 {
        return Err(TowerError::DotsGrid);
    }
    if n > MAX_PATCHES {
        return Err(TowerError::DotsImageBudget);
    }
    if pixel_len != n * patch_width(v) || tokens as usize != n / blocks {
        return Err(TowerError::DotsGrid);
    }
    Ok(n)
}

/// The image's patch rows, checking its pixel slice length.
///
/// Upstream: `cuda_tower.zig:253  pub fn rowsOf`.
///
/// # Errors
/// As [`rows_of_pixels`].
pub fn rows_of(v: Vision, im: &Image<'_>) -> Result<usize, TowerError> {
    rows_of_pixels(v, im.gh, im.gw, im.pixels.len(), im.tokens)
}

/// Patches `[n, k]` f32 to bf16 rows of `PATCH_K`, rounded to nearest even,
/// the columns past `k` zero.
///
/// Upstream: `cuda_tower.zig:264  pub fn patchRows`.
pub fn patch_rows(dst: &mut [u16], src: &[f32], k: usize) {
    dst.fill(0);
    for r in 0..dst.len() / PATCH_K {
        for c in 0..k {
            dst[r * PATCH_K + c] = bf16_round::bits(src[r * k + c]);
        }
    }
}

/// Zero limits are refused before the config is read.
///
/// Upstream: `cuda_tower.zig:108  Tower.open`'s first check.
///
/// # Errors
/// [`TowerError::DotsVisionLimits`] when either limit is zero.
pub fn check_limits(limits: Limits) -> Result<(), TowerError> {
    if limits.image_tokens == 0 || limits.max_images == 0 {
        return Err(TowerError::DotsVisionLimits);
    }
    Ok(())
}

/// The tower's tensors' bytes as stored in the checkpoint.
///
/// Upstream: `cuda_tower_weights.zig:51  pub fn storedBytes`.
///
/// # Errors
/// [`crate::weights::WeightError`] never (the inventory is static); kept for
/// symmetry with the device loader.
pub fn stored_bytes(c: &Config) -> u64 {
    weights::inventory(c)
        .iter()
        .filter(|s| s.name.starts_with("vision_tower."))
        .map(|s| s.bytes() as u64)
        .sum()
}

/// The tower's device bytes: as stored, but for the patch weight's padded
/// columns.
///
/// Upstream: `cuda_tower_weights.zig:61  pub fn deviceBytes`.
///
/// # Errors
/// [`crate::weights::WeightError::DotsShape`] when the patch width exceeds
/// [`PATCH_K`].
pub fn device_bytes(c: &Config) -> Result<u64, crate::weights::WeightError> {
    let v = c.vision;
    let k = 3 * v.patch as u64 * v.patch as u64;
    if k > PATCH_K as u64 {
        return Err(crate::weights::WeightError::DotsShape);
    }
    Ok(stored_bytes(c) + u64::from(v.hidden) * (PATCH_K as u64 - k) * 2)
}

/// The scratch at `MAX_PATCHES` and the GEMM workspace (open's bytes beside
/// the weights).
///
/// Upstream: `cuda_tower.zig:132  pub fn openBytes`.
#[must_use]
pub fn open_bytes(c: &Config) -> u64 {
    Scratch::of(c.vision, MAX_PATCHES as u64).bytes + WORKSPACE_BYTES
}

/// The tower's weights plus its open bytes.
pub fn vision_bytes(c: &Config) -> Result<u64, crate::weights::WeightError> {
    Ok(device_bytes(c)? + open_bytes(c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, GENERATION, SAMPLE};
    use crate::image::Processor;
    use tensorfold_core::rope_freq;

    const PREPROCESSOR: &str = include_str!("../fixtures/preprocessor_config.json");

    fn config() -> Config {
        Config::parse(SAMPLE, GENERATION).unwrap()
    }

    /// Mirrors `cuda_tower_test.zig:23  test "dots tower: the engine's contract, the host's vision decls, its marks and the template's own wrapping"`.
    /// The dense recipe's compile-time tower contract is device-side and not
    /// part of this host slice; the host declarations are pinned here.
    #[test]
    fn dots_tower_the_engines_contract_the_hosts_vision_decls_its_marks_and_the_templates_own_wrapping() {
        assert_eq!(14_400, DEFAULT_IMAGE_TOKENS);
        assert_eq!(
            Marks { open: 151_666, image: 151_665, close: 151_667 },
            MARKS
        );
        assert_eq!([151_666, 151_665, 151_667], MARK_IDS);
        assert_eq!(config().image_token, MARKS.image);
        assert!(TEMPLATE_WRAPS && PART_TYPE == "image");
    }

    /// Mirrors `cuda_tower_test.zig:36  test "dots tower: the largest image is the processor's own, 14,400 tokens of 2 x 2 patches"`.
    #[test]
    fn dots_tower_the_largest_image_is_the_processors_own_14400_tokens_of_2x2_patches() {
        let c = config();
        let p = Processor::parse(PREPROCESSOR, &c).unwrap();
        let patch = u64::from(c.vision.patch) * u64::from(c.vision.patch);
        assert_eq!(MAX_PATCHES as u64, p.patches.max_pixels / patch);
        assert_eq!((MAX_PATCHES / 4) as u32, DEFAULT_IMAGE_TOKENS);
    }

    /// Mirrors `cuda_tower_test.zig:43  test "dots tower scratch: 39,592 bytes a patch, the merger's buffers inside the blocks' own"`.
    #[test]
    fn dots_tower_scratch_39592_bytes_a_patch_the_mergers_buffers_inside_the_blocks_own() {
        let v = config().vision;
        let one = Scratch::of(v, 256);
        assert_eq!(256 * 39_592 + 256, one.bytes);
        let p = MAX_PATCHES as u64;
        let s = Scratch::of(v, p);
        let h = u64::from(v.hidden);
        assert_eq!(
            p * (592 * 2 + 8 + 4 * 1536 * 2 + 3 * 1536 * 2 + 2 * 4224 * 2) + 256,
            s.bytes
        );
        assert_eq!(2_280_499_456, s.bytes);
        assert!(s.px == 0 && s.hw == p * 592 * 2 && s.inv == s.bytes - 256);
        assert!(s.qkv + p * u64::from(v.intermediate) * 2 <= s.att);
        assert!(s.gu + p / 4 * u64::from(v.merged()) * 4 <= s.inv);
        assert!(s.att + p / 4 * u64::from(v.merged()) * 2 <= s.gu);
        assert!(s.r + p / 4 * u64::from(v.merged()) * 2 <= s.qkv && s.h + p * h * 2 <= s.xn);
    }

    /// Mirrors `cuda_tower_test.zig:59  test "dots tower bytes: weights 2,524,194,816 on the device, the scratch and workspace beside them, visionBytes their sum"`.
    /// The checkpoint directory walks (FileNotFound/short-tensor refusals) are
    /// OS-host gaps; the pure byte sums are pinned here.
    #[test]
    fn dots_tower_bytes_weights_2524194816_on_the_device_the_scratch_and_workspace_beside_them_vision_bytes_their_sum() {
        let c = config();
        let open = 57_600 * 39_592 + 256 + (32 << 20);
        assert_eq!(2_524_194_816, device_bytes(&c).unwrap());
        assert_eq!(2_314_053_888, open);
        assert_eq!(open, open_bytes(&c));
        assert_eq!(2_524_194_816 + open, vision_bytes(&c).unwrap());
        assert_eq!(2_524_182_528, stored_bytes(&c));
    }

    fn first_diff(x: &[f32], y: &[f32]) -> Option<usize> {
        x.iter()
            .zip(y)
            .position(|(p, q)| p.to_bits() != q.to_bits())
    }

    /// Mirrors `cuda_tower_test.zig:84  test "dots tower rotary: the fixture's 32 frequencies equal the float32 table 1 / 10000^(2i / 64) bit for bit"`.
    #[test]
    fn dots_tower_rotary_the_fixtures_32_frequencies_equal_the_float32_table_bit_for_bit() {
        let mut host = [0f32; ROPE_PAIRS];
        rope_freq::inverse_frequencies(10_000.0, 64, &mut host);
        let fixture = inv_freq();
        assert_eq!(None, first_diff(&fixture, &host));
        assert_eq!(1.0, fixture[0]);
        let mut off = host;
        off[27] = f32::from_bits(off[27].to_bits() + 1);
        assert_eq!(Some(27), first_diff(&fixture, &off));
    }

    /// Mirrors `cuda_tower_test.zig:94  test "dots tower refusals: each new error worded through the engine's explain, an unknown one not"`.
    #[test]
    fn dots_tower_refusals_each_new_error_worded_through_the_engines_explain_an_unknown_one_not() {
        for e in [
            TowerError::DotsImageSize,
            TowerError::DotsImageBudget,
            TowerError::DotsGrid,
            TowerError::DotsVisionLimits,
        ] {
            assert!(explain(e).is_some());
        }
        assert!(explain(TowerError::DotsImageBudget)
            .unwrap()
            .contains("(--vision-image-tokens)"));
        assert!(explain(TowerError::AspectRatio)
            .unwrap()
            .starts_with("its longer side"));
        assert_eq!(explain(TowerError::DotsTowerUnheardOf), None);
    }

    fn grid<'a>(gh: u32, gw: u32, pixels: &'a [f32], tokens: u32) -> Image<'a> {
        Image { pixels, gh, gw, at: 0, tokens }
    }

    /// Mirrors `cuda_tower_test.zig:109  test "dots tower images: whole 2 x 2 merge blocks whose pixels and tokens fill the grid, at most 57,600 patches"`.
    #[test]
    fn dots_tower_images_whole_2x2_merge_blocks_whose_pixels_and_tokens_fill_the_grid_at_most_57600_patches() {
        let v = config().vision;
        let px = vec![0f32; 4 * 6 * 588];
        assert_eq!(24, rows_of(v, &grid(4, 6, &px, 6)).unwrap());
        assert_eq!(Err(TowerError::DotsGrid), rows_of(v, &grid(3, 8, &px, 6)));
        assert_eq!(Err(TowerError::DotsGrid), rows_of(v, &grid(4, 6, &px, 5)));
        assert_eq!(Err(TowerError::DotsGrid), rows_of(v, &grid(4, 6, &px[1..], 6)));
        assert_eq!(Err(TowerError::DotsGrid), rows_of(v, &grid(0, 6, &px, 0)));
        // the largest grid's length alone is read (240 x 240 x 588 pixels)
        let most_len = 240 * 240 * patch_width(v);
        assert_eq!(57_600, rows_of_pixels(v, 240, 240, most_len, 14_400).unwrap());
        assert_eq!(
            Err(TowerError::DotsImageBudget),
            rows_of_pixels(v, 240, 242, most_len, 14_520)
        );
    }

    #[allow(clippy::excessive_precision)]
    /// Mirrors `cuda_tower_test.zig:123  test "dots tower patches: bf16 rows of 592, rounded to nearest even, the four columns past 588 zero"`.
    #[test]
    fn dots_tower_patches_bf16_rows_of_592_rounded_to_nearest_even_the_four_columns_past_588_zero() {
        let mut src = [0f32; 2 * 588];
        for (i, x) in src.iter_mut().enumerate() {
            *x = i as f32 * 0.001 - 0.5;
        }
        src[0] = 1.003_906_25; // half a bf16 step above 1: ties to even, to 1
        src[1] = 1.011_718_75; // half a step above 1.0078125: to 1.015625
        let mut dst = [0xAAAAu16; 2 * PATCH_K];
        patch_rows(&mut dst, &src, 588);
        assert_eq!(0x3f80, dst[0]);
        assert_eq!(0x3f82, dst[1]);
        for r in 0..2 {
            for c in 0..588 {
                assert_eq!(bf16_round::bits(src[r * 588 + c]), dst[r * PATCH_K + c]);
            }
            for c in 588..PATCH_K {
                assert_eq!(0, dst[r * PATCH_K + c]);
            }
        }
    }

    /// Mirrors `cuda_tower_test.zig:138  test "dots tower open: zero limits refused before the config is read; valid ones read the processor's file"`.
    /// The live checkpoint/device open is a device gap; the pure limits
    /// ordering and processor parse are pinned here.
    #[test]
    fn dots_tower_open_zero_limits_refused_before_the_config_is_read_valid_ones_read_the_processors_file() {
        assert_eq!(
            Err(TowerError::DotsVisionLimits),
            check_limits(Limits { image_tokens: 0, max_images: 1 })
        );
        assert_eq!(
            Err(TowerError::DotsVisionLimits),
            check_limits(Limits { image_tokens: 14_400, max_images: 0 })
        );
        assert_eq!(
            Ok(()),
            check_limits(Limits { image_tokens: 14_400, max_images: 1 })
        );
        let c = config();
        assert!(Processor::parse(PREPROCESSOR, &c).is_ok());
        assert!(Processor::parse("memory missing", &c).is_err());
    }
}

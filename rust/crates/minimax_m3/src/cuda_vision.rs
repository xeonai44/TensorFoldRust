//! MiniMax-M3.1-Flash's image tower on CUDA: patch embedding, 32 CLIP layers,
//! axial RoPE, the merging projector.
//!
//! Port of the host-only surface of `zig/src/families/minimax_m3/cuda_vision.zig`
//! (lines 12-37, 156-160, 272-275 and its two inline walks at `:288`, `:293`):
//! the tower constants, processor settings, prepared-image preparation, axial
//! frequency table, scratch byte count and stream bytes. `Tower` (device
//! buffers, uploads, encoders), `Images` (rank buffers/limits owner) and
//! `splice` (CUDA kernel launch) need a driver and stay device-bound gaps.

use tensorfold_core::picture_patches::{self as patches, Prepared};

use crate::vision::ImageConfig;

/// Upstream: `cuda_vision.zig:12  pub const width`.
pub const WIDTH: u32 = 1280;
/// Upstream: `cuda_vision.zig:13  pub const heads`.
pub const HEADS: u32 = 16;
/// Upstream: `cuda_vision.zig:14  pub const head_dim`.
pub const HEAD_DIM: u32 = 80;
/// Upstream: `cuda_vision.zig:15  pub const depth`.
pub const DEPTH: u32 = 32;
/// Upstream: `cuda_vision.zig:16  pub const mlp_inter`.
pub const MLP_INTER: u32 = 5120;
/// The projector's width and the language model's.
///
/// Upstream: `cuda_vision.zig:17  pub const hidden`.
pub const HIDDEN: u32 = 6144;
/// Upstream: `cuda_vision.zig:18  pub const merge`.
pub const MERGE: u32 = 2;
/// Channel by frame by row by column, the conv's own order.
///
/// Upstream: `cuda_vision.zig:19  pub const patch_width`.
pub const PATCH_WIDTH: usize = 3 * 2 * 14 * 14;
/// Each axis's frequencies.
///
/// Upstream: `cuda_vision.zig:20  const freqs`.
pub const FREQS: usize = 13;
/// Upstream: `cuda_vision.zig:21  const theta`.
pub const THETA: f64 = 10000.0;
/// Upstream: `cuda_vision.zig:22  const eps`.
pub const EPS: f32 = 1e-5;
/// The processor's max_pixels, 672 x 672: 48 x 48 patches.
///
/// Upstream: `cuda_vision.zig:23  pub const max_tokens`.
pub const MAX_TOKENS: u32 = 576;
/// Upstream: `cuda_vision.zig:24  pub const max_patches`.
pub const MAX_PATCHES: u32 = MAX_TOKENS * MERGE * MERGE;
/// Upstream: `cuda_vision.zig:25  pub const image_start`.
pub const IMAGE_START: u32 = 200_029;
/// Upstream: `cuda_vision.zig:26  pub const image_end`.
pub const IMAGE_END: u32 = 200_030;
/// Upstream: `cuda_vision.zig:27  pub const image_token`.
pub const IMAGE_TOKEN: u32 = 200_025;

/// The processor's settings as the shared Qwen-VL geometry reads them.
///
/// Upstream: `cuda_vision.zig:29  pub const image_config`.
///
/// Labelled adaptation: the identical already-ported `vision::IMAGE_CONFIG`
/// is reused instead of duplicating the literal table.
pub const IMAGE_CONFIG: ImageConfig = crate::vision::IMAGE_CONFIG;

/// A request's image limits (--vision): image tokens in all and images.
///
/// Upstream: `cuda_vision.zig:32  pub const Limits`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    pub image_tokens: u32,
    pub max_images: u32,
}

/// An image's row span in a prompt (`core.image_rows.Span`).
///
/// Upstream: `cuda_vision.zig:34  pub const Span = core.image_rows.Span`.
pub type Span = tensorfold_core::image_rows::Span;

/// An image's bytes to patches in merge order: torchvision's antialiased
/// bicubic, then CLIP's mean and std.
///
/// Upstream: `cuda_vision.zig:37  pub fn prepare` (identical to
/// `vision.zig:47  pub fn prepare`, already ported in `crate::vision`).
///
/// # Errors
/// The decoder's refusal, a zero budget, or the aspect bound.
pub fn prepare(bytes: &[u8], budget: u32) -> Result<Prepared, patches::Error> {
    crate::vision::prepare(bytes, budget)
}

/// The tower's scratch at the largest image, buffer by buffer: px32; x, xn, o;
/// qkv; mid; p1, p2; acc; cs, sn.
///
/// Upstream: `cuda_vision.zig:160  pub const scratch_bytes`.
#[must_use]
pub const fn scratch_bytes() -> u64 {
    MAX_PATCHES as u64
        * (PATCH_WIDTH as u64 * 4
            + 3 * WIDTH as u64 * 2
            + 3 * WIDTH as u64 * 2
            + MLP_INTER as u64 * 2
            + 2 * HIDDEN as u64 * 2
            + HIDDEN as u64 * 4
            + 2 * 39 * 4)
}

/// Bytes a stream's image rows take beside the tower: a pass's image tokens
/// at the request limit, in bf16.
///
/// Upstream: `cuda_vision.zig:273  Images.streamBytes`.
///
/// Labelled adaptation: a free function over [`Limits`] replaces the method on
/// the device-owning `Images`; the count is identical.
#[must_use]
pub fn stream_bytes(limits: Limits) -> usize {
    limits.image_tokens as usize * HIDDEN as usize * 2
}

/// The axial table's f64 inverse frequencies rounded to fp32, one per axis
/// frequency (`i % 13`).
///
/// Extracted from `cuda_vision.zig:217`-`:218` (`Tower.tables`), the f64
/// expression `1 / theta^(2i / (2*freqs))` rounded once to fp32.
#[must_use]
pub fn frequencies() -> [f32; FREQS] {
    let mut out = [0f32; FREQS];
    for (i, f) in out.iter_mut().enumerate() {
        let frac = (2 * i) as f64 / (2 * FREQS) as f64;
        *f = (1.0 / THETA.powf(frac)) as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_vision.zig:288  test "the tower's processor settings:
    /// 672 x 672 at most, 576 tokens an image"`.
    #[test]
    fn the_towers_processor_settings_672_x_672_at_most_576_tokens_an_image() {
        assert_eq!(2304, MAX_PATCHES);
        assert_eq!(672 * 672, IMAGE_CONFIG.max_pixels);
        assert_eq!(MAX_TOKENS, IMAGE_CONFIG.max_pixels as u32 / (28 * 28));
        assert_eq!(MAX_PATCHES, MAX_TOKENS * MERGE * MERGE);
        assert_eq!(IMAGE_TOKEN, 200_025);
        assert_eq!([IMAGE_START, IMAGE_END], [200_029, 200_030]);
    }

    /// Mirrors `cuda_vision.zig:293  test "the f64 axial table against core's
    /// words: 10 of 13 differ, first at 2"`.
    #[test]
    fn the_f64_axial_table_against_cores_words_10_of_13_differ_first_at_2() {
        let site_words = [
            0x3f80_0000u32,
            0x3efc_1a50,
            0x3e78_43d1,
            0x3df4_7c47,
            0x3d70_c377,
            0x3ced_1929,
            0x3c69_7d23,
            0x3be5_ef2f,
            0x3b62_6f15,
            0x3ade_fc9f,
            0x3a5b_9798,
            0x39d8_3fcc,
            0x3954_f508,
        ];
        let core_words = [
            0x3f80_0000u32,
            0x3efc_1a50,
            0x3e78_43d0,
            0x3df4_7c46,
            0x3d70_c376,
            0x3ced_1928,
            0x3c69_7d22,
            0x3be5_ef2c,
            0x3b62_6f12,
            0x3ade_fc9d,
            0x3a5b_9797,
            0x39d8_3fcc,
            0x3954_f507,
        ];
        let site = frequencies();
        let mut words = [0f32; FREQS];
        tensorfold_core::rope_freq::inverse_frequencies(THETA, 2 * FREQS, &mut words);
        let mut differ: usize = 0;
        let mut first: Option<usize> = None;
        let mut max_ulp: u32 = 0;
        for i in 0..FREQS {
            assert_eq!(site_words[i], site[i].to_bits());
            assert_eq!(core_words[i], words[i].to_bits());
            let a = site[i].to_bits();
            let b = words[i].to_bits();
            if a != b {
                differ += 1;
                if first.is_none() {
                    first = Some(i);
                }
                max_ulp = max_ulp.max(a.abs_diff(b));
            }
        }
        assert_eq!(10, differ);
        assert_eq!(Some(2), first);
        assert_eq!(3, max_ulp);
    }

    /// Port-added: scratch bytes equal the sum of the load buffers at the
    /// largest image, and stream bytes follow the request's image tokens.
    #[test]
    fn port_added_scratch_and_stream_bytes_follow_the_largest_image_and_request_limits() {
        let p = MAX_PATCHES as u64;
        let expected = p
            * (PATCH_WIDTH as u64 * 4
                + 3 * WIDTH as u64 * 2
                + 3 * WIDTH as u64 * 2
                + MLP_INTER as u64 * 2
                + 2 * HIDDEN as u64 * 2
                + HIDDEN as u64 * 4
                + 2 * 39 * 4);
        assert_eq!(expected, scratch_bytes());
        assert_eq!(2_304 * 79_768, scratch_bytes());
        let limits = Limits {
            image_tokens: 576,
            max_images: 4,
        };
        assert_eq!(576 * HIDDEN as usize * 2, stream_bytes(limits));
        assert_eq!(
            0,
            stream_bytes(Limits {
                image_tokens: 0,
                max_images: 4
            })
        );
    }
}

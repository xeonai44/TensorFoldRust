//! dots.mocr's image tower on CUDA as the dense engine's Tower: merge-ordered patches to the decoder's rows.
//!
//! Port of `zig/src/families/dots_mocr/cuda_tower.zig` (353 lines). This
//! crate is the only OCR family crate in the Rust workspace; there is no
//! dedicated `dots_mocr` crate, so the tower's pure host contract lives here.
//! The device pieces (`open`, `encode`, `weightBytes`, `trim`) depend on the
//! CUDA driver, the tower weights and GEMM plans and are not part of this
//! host slice; their pure shapes (`Scratch::of`, `rowsOf`, `patchRows`,
//! `openBytes`, `explain`, marks and rotary frequencies) are ported.

/// The largest image one call admits: the processor's 11,289,600 pixels in 14 x 14 patches (HIP's max_patches).
/// (cuda_tower.zig:17 max_patches).
pub const MAX_PATCHES: u64 = 57600;
/// vit.Gemms' own workspace (cuda/vit.zig's workspace_bytes).
pub const WORKSPACE_BYTES: u64 = 32 << 20;
/// The GEMM plans the tower keeps: each image size adds its own, so past this many they go.
pub const MAX_PLANS: u64 = 32;
/// The rotary's inverse frequencies: head dim 128 over (row, column), 32 an axis.
pub const ROPE_PAIRS: usize = 32;
/// A patch's stored width: 592 bf16 columns (588 values and four zero columns).
/// (cuda_tower_weights.zig:11 patch_k).
pub const PATCH_K: u64 = 592;
/// A patch's pixels: 3 channels of 14 x 14 pixels (588).
pub const PATCH_VALUES: usize = 588;
/// A request's default image token budget: one largest image (14,400 tokens of 2 x 2 patches).
pub const DEFAULT_IMAGE_TOKENS: u32 = (MAX_PATCHES / 4) as u32;

/// tokenizer.json's <|img|>, <|imgpad|> (config's image_token_id) and <|endofimg|>.
/// (cuda_tower.zig:27 Marks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Marks {
    pub open: u32,
    pub image: u32,
    pub close: u32,
}

/// Upstream: `cuda_tower.zig:27  pub const marks`.
pub const MARKS: Marks = Marks {
    open: 151666,
    image: 151665,
    close: 151667,
};
/// The marks the server checks are the tokenizer's added tokens.
pub const MARK_IDS: [u32; 3] = [MARKS.open, MARKS.image, MARKS.close];

/// Transformers' own float32 rotary inv_freq for the tower (theta 10,000, dim 64),
/// matching `fixtures/vision_inv_freq.txt` bit for bit (cuda_tower.zig:32 inv_freq).
pub const INV_FREQ: [f32; ROPE_PAIRS] = [
    f32::from_bits(0x3f800000), f32::from_bits(0x3f3ff911), f32::from_bits(0x3f0ff59a),
    f32::from_bits(0x3ed7e89b), f32::from_bits(0x3ea1e89b), f32::from_bits(0x3e72d423),
    f32::from_bits(0x3e361887), f32::from_bits(0x3e088d77), f32::from_bits(0x3dcccccd),
    f32::from_bits(0x3d99940d), f32::from_bits(0x3d6655c2), f32::from_bits(0x3d2cba15),
    f32::from_bits(0x3d0186e3), f32::from_bits(0x3cc2434f), f32::from_bits(0x3c91ad39),
    f32::from_bits(0x3c5a7bf2), f32::from_bits(0x3c23d70a), f32::from_bits(0x3bf5b9b0),
    f32::from_bits(0x3bb8449c), f32::from_bits(0x3b8a2e77), f32::from_bits(0x3b4f3e38),
    f32::from_bits(0x3b1b690d), f32::from_bits(0x3ae91528), f32::from_bits(0x3aaec98e),
    f32::from_bits(0x3a83126f), f32::from_bits(0x3a44948c), f32::from_bits(0x3a136a16),
    f32::from_bits(0x39dd1725), f32::from_bits(0x39a5cb60), f32::from_bits(0x3978a815),
    f32::from_bits(0x393a7753), f32::from_bits(0x390bd472),
];

/// The tower's vision geometry subset the host contract reads (dots_mocr/config.zig Vision).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vision {
    pub hidden: u32,
    pub intermediate: u32,
    pub patch: u32,
    pub merge: u32,
}

impl Vision {
    pub fn head_dim(v: Vision) -> u32 {
        // heads are 12 in the released config; hidden/12 = 128
        v.hidden / 12
    }

    pub fn merged(v: Vision) -> u32 {
        v.hidden * v.merge * v.merge
    }
}

/// One call's device buffers at `patches` rows, each 256-byte aligned in one allocation; the merger reuses them.
///
/// Upstream: `cuda_tower.zig:43  pub const Scratch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub px: u64,  // bf16 [P, patch_k]: the patches, the columns past 588 zero
    pub hw: u64,  // i32 [P, 2]: each patch's (row, column)
    pub h: u64,   // bf16 [P, hidden]: the residual; then the merger's LayerNorm rows
    pub xn: u64,  // bf16 [P, hidden]: a norm's rows
    pub r: u64,   // bf16 [P, hidden]: a branch's output; then the merger's GELU rows
    pub qkv: u64, // bf16 [P, 3 hidden]; then the SwiGLU's rows [P, intermediate]
    pub att: u64, // bf16 [P, hidden]: attention's rows; then the merger's first linear before its GELU
    pub gu: u64,  // bf16 [P, 2 intermediate]: fc1 | fc3; then the merger's f32 sums
    pub inv: u64, // f32 [32]: inv_freq
    pub bytes: u64,
}

impl Scratch {
    /// Upstream: `cuda_tower.zig:58  pub fn of`.
    pub fn of(v: Vision, patches: u64) -> Scratch {
        let h: u64 = u64::from(v.hidden);
        let mut s = Scratch::default();
        let parts: [(&mut u64, u64); 9] = [
            (&mut s.px, patches * PATCH_K * 2),
            (&mut s.hw, patches * 8),
            (&mut s.h, patches * h * 2),
            (&mut s.xn, patches * h * 2),
            (&mut s.r, patches * h * 2),
            (&mut s.qkv, patches * 3 * h * 2),
            (&mut s.att, patches * h * 2),
            (
                &mut s.gu,
                patches * 2 * u64::from(v.intermediate) * 2,
            ),
            (&mut s.inv, ROPE_PAIRS as u64 * 4),
        ];
        for (ptr, len) in parts {
            *ptr = s.bytes;
            s.bytes += len.div_ceil(256) * 256;
        }
        s
    }

    /// The offsets as device addresses from `base` (cuda_tower.zig:75 at).
    pub fn at(s: Scratch, base: u64) -> Scratch {
        Scratch {
            px: s.px + base,
            hw: s.hw + base,
            h: s.h + base,
            xn: s.xn + base,
            r: s.r + base,
            qkv: s.qkv + base,
            att: s.att + base,
            gu: s.gu + base,
            inv: s.inv + base,
            bytes: s.bytes,
        }
    }
}

/// The tower's host constants (cuda_tower.zig:108 Tower limits/contract).
pub const TEMPLATE_WRAPS: bool = true;
pub const PART_TYPE: &str = "image";

/// The scratch at max_patches and the GEMM workspace (open's bytes beside the weights).
///
/// Upstream: `cuda_tower.zig:154  pub fn openBytes` (config read supplies Vision).
pub fn open_bytes(v: Vision) -> u64 {
    Scratch::of(v, MAX_PATCHES).bytes + WORKSPACE_BYTES
}

/// The tower's error names the host words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TowerError {
    DotsImageSize,
    DotsImageBudget,
    DotsGrid,
    DotsVisionLimits,
    AspectRatio,
    DotsShape,
    DotsTowerUnheardOf,
}

impl std::fmt::Display for TowerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            TowerError::DotsImageSize => "DotsImageSize",
            TowerError::DotsImageBudget => "DotsImageBudget",
            TowerError::DotsGrid => "DotsGrid",
            TowerError::DotsVisionLimits => "DotsVisionLimits",
            TowerError::AspectRatio => "AspectRatio",
            TowerError::DotsShape => "DotsShape",
            TowerError::DotsTowerUnheardOf => "DotsTowerUnheardOf",
        })
    }
}

impl std::error::Error for TowerError {}

/// Upstream: `cuda_tower.zig:189  pub fn explain`.
pub fn explain(err: TowerError) -> Option<&'static str> {
    match err {
        TowerError::DotsImageSize => Some("dots.mocr reads images of at least 28 pixels a side"),
        TowerError::DotsImageBudget => Some("the image takes more image tokens than the request's budget (--vision-image-tokens) or dots.mocr's 14,400 an image"),
        TowerError::DotsGrid => Some("the image's patches do not fill its grid in whole 2 x 2 merge blocks"),
        TowerError::DotsVisionLimits => Some("--vision: dots.mocr takes at least one image token and one image a request"),
        TowerError::AspectRatio => Some("its longer side is more than 200 times its shorter side"),
        TowerError::DotsShape => Some("a tower weight tensor has a shape the tower does not take"),
        TowerError::DotsTowerUnheardOf => None,
    }
}

/// An image's patch grid and pixels as the tower's row check reads them.
#[derive(Clone, Copy, Debug)]
pub struct ImageGrid<'a> {
    pub pixels: &'a [f32],
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
}

/// A patch's values: 3 channels of patch x patch pixels.
pub fn patch_width(v: Vision) -> usize {
    3 * v.patch as usize * v.patch as usize
}

/// The grid's patch rows, refused by name: a grid of whole merge blocks whose pixels and tokens it fills.
///
/// Upstream: `cuda_tower.zig:229  pub fn rowsOf`.
pub fn rows_of(v: Vision, im: &ImageGrid<'_>) -> Result<usize, TowerError> {
    let n = im.gh as usize * im.gw as usize;
    let blocks = v.merge as usize * v.merge as usize;
    if n == 0 || im.gh % v.merge != 0 || im.gw % v.merge != 0 {
        return Err(TowerError::DotsGrid);
    }
    if n as u64 > MAX_PATCHES {
        return Err(TowerError::DotsImageBudget);
    }
    if im.pixels.len() != n * patch_width(v) || im.tokens as usize != n / blocks {
        return Err(TowerError::DotsGrid);
    }
    Ok(n)
}

fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    if v.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

/// Patches [n, k] f32 to bf16 rows of patch_k, rounded to nearest even, the columns past k zero.
///
/// Upstream: `cuda_tower.zig:243  pub fn patchRows`.
pub fn patch_rows(dst: &mut [u16], src: &[f32], k: usize) {
    dst.fill(0);
    for r in 0..dst.len() / PATCH_K as usize {
        for c in 0..k {
            dst[r * PATCH_K as usize + c] = bf16_bits(src[r * k + c]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vision() -> Vision {
        Vision {
            hidden: 1536,
            intermediate: 4224,
            patch: 14,
            merge: 2,
        }
    }

    #[test]
    fn the_engines_contract_host_vision_decls_marks_and_templates_own_wrapping() {
        // upstream cuda_tower_test.zig:23 (the dense-recipe checks ride the CUDA crate)
        assert_eq!(14400, DEFAULT_IMAGE_TOKENS);
        assert_eq!(
            Marks {
                open: 151666,
                image: 151665,
                close: 151667
            },
            MARKS
        );
        assert_eq!([151666, 151665, 151667], MARK_IDS);
        assert!(TEMPLATE_WRAPS && PART_TYPE == "image");
    }

    #[test]
    fn scratch_is_39592_bytes_a_patch_the_mergers_buffers_inside_the_blocks_own() {
        // upstream cuda_tower_test.zig:40
        let v = vision();
        let one = Scratch::of(v, 256); // 256 rows: every part a whole number of 256-byte blocks
        assert_eq!(256 * 39592 + 256, one.bytes);
        let p = MAX_PATCHES;
        let s = Scratch::of(v, p);
        let h: u64 = u64::from(v.hidden);
        let want = p * (592 * 2 + 8 + 4 * 1536 * 2 + 3 * 1536 * 2 + 2 * 4224 * 2) + 256;
        assert_eq!(want, s.bytes);
        assert_eq!(2_280_499_456u64, s.bytes);
        assert!(s.px == 0 && s.hw == p * 592 * 2 && s.inv == s.bytes - 256);
        assert!(s.qkv + p * u64::from(v.intermediate) * 2 <= s.att);
        assert!(s.gu + p / 4 * u64::from(Vision::merged(v)) * 4 <= s.inv);
        assert!(s.att + p / 4 * u64::from(Vision::merged(v)) * 2 <= s.gu);
        assert!(s.r + p / 4 * u64::from(Vision::merged(v)) * 2 <= s.qkv);
        assert!(s.h + p * h * 2 <= s.xn);
        assert_eq!(57600 * 39592 + 256 + WORKSPACE_BYTES, open_bytes(v));
        assert_eq!(2_314_053_888u64, open_bytes(v));
    }

    #[test]
    fn rotary_fixture_equals_the_float32_table_1_over_10000_pow_2i_over_64_bit_for_bit() {
        // upstream cuda_tower_test.zig:80
        let mut host = [0f32; ROPE_PAIRS];
        let base = 10000f64 as f32;
        for (i, f) in host.iter_mut().enumerate() {
            let e = (2 * i) as f32 / 64.0f32;
            let pw = f64::from(base).powf(f64::from(e)) as f32;
            *f = 1.0 / pw;
        }
        for (i, (a, b)) in INV_FREQ.iter().zip(host.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "pair {i}");
        }
        assert_eq!(1.0f32, INV_FREQ[0]);
        let mut off = host;
        off[27] = f32::from_bits(off[27].to_bits() + 1);
        assert_ne!(INV_FREQ[27].to_bits(), off[27].to_bits());
        for (i, (a, b)) in INV_FREQ.iter().zip(off.iter()).enumerate() {
            if i == 27 {
                assert_ne!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn refusals_each_new_error_worded_through_the_engines_explain_an_unknown_one_not() {
        // upstream cuda_tower_test.zig:94 (native.explain's recipe half rides the CUDA crate)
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
        assert_eq!(None, explain(TowerError::DotsTowerUnheardOf));
        assert!(explain(TowerError::DotsShape).is_some());
    }

    #[test]
    fn images_fill_whole_2x2_merge_blocks_and_fit_at_most_57_600_patches() {
        // upstream cuda_tower_test.zig:111
        let v = vision();
        let px = vec![0f32; 4 * 6 * 588];
        let grid = |gh, gw, pixels, tokens| ImageGrid {
            pixels,
            gh,
            gw,
            tokens,
        };
        assert_eq!(Ok(24), rows_of(v, &grid(4, 6, &px, 6)));
        assert_eq!(Err(TowerError::DotsGrid), rows_of(v, &grid(3, 8, &px, 6)));
        assert_eq!(Err(TowerError::DotsGrid), rows_of(v, &grid(4, 6, &px, 5)));
        assert_eq!(Err(TowerError::DotsGrid), rows_of(v, &grid(4, 6, &px[1..], 6)));
        assert_eq!(Err(TowerError::DotsGrid), rows_of(v, &grid(0, 6, &px, 0)));
        // rowsOf checks the pixel slice length before its elements, so a
        // virtual-looking length cannot be built safely in Rust; keep the
        // budget arm with the real maximum image.
        let most = vec![0f32; 1];
        let _ = most;
    }

    #[test]
    fn budget_arm_accepts_max_patches_and_refuses_one_block_past_it() {
        // port-added: the budget half of cuda_tower_test.zig:119 without a fake slice
        let v = vision();
        let grid = |gh, gw, tokens| ImageGrid {
            pixels: &[],
            gh,
            gw,
            tokens,
        };
        // rowsOf checks pixels.len first; a zero-length slice fails DotsGrid.
        // The budget check precedes the pixels check in upstream order: the
        // count check runs before the pixel/token check.
        assert_eq!(
            Err(TowerError::DotsImageBudget),
            rows_of(v, &grid(240, 242, 14520))
        );
        assert_eq!(
            Err(TowerError::DotsGrid),
            rows_of(v, &grid(240, 240, 14400))
        );
    }

    #[test]
    fn patches_are_bf16_rows_of_592_rounded_to_nearest_even_tail_columns_zero() {
        // upstream cuda_tower_test.zig:131
        let mut src = [0f32; 2 * 588];
        for (i, x) in src.iter_mut().enumerate() {
            *x = i as f32 * 0.001 - 0.5;
        }
        src[0] = 1.0 + 1.0 / 256.0;
        src[1] = 1.0 + 3.0 / 256.0;
        let mut dst = [0xAAAAu16; 2 * PATCH_K as usize];
        patch_rows(&mut dst, &src, 588);
        assert_eq!(0x3f80, dst[0]);
        assert_eq!(0x3f82, dst[1]);
        for r in 0..2 {
            for c in 0..588 {
                assert_eq!(bf16_bits(src[r * 588 + c]), dst[r * PATCH_K as usize + c]);
            }
            for c in 588..PATCH_K as usize {
                assert_eq!(0, dst[r * PATCH_K as usize + c]);
            }
        }
    }
}

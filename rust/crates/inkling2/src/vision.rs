//! Inkling 2's vision tower on CUDA in bf16: patch embedding, 23 ViT layers
//! with axial rotary, the 2 x 2 projector.
//!
//! Port of `zig/src/families/inkling2/vision.zig` (417 lines). The host
//! planning, scratch sizing, placeholder-span mapping and admission checks
//! are ported; the CUDA tower (`Kernels`, `Tower::load/encode/encodeWith/
//! stage/layer`, `openTower`, `bytes_for` tensor walks, `splice`'s device
//! copies) stays a documented GPU/runtime gap.

use tensorfold_core::image_rows::{self, Cut, Span};

use crate::config::Vision;
use crate::metal::vision_image::{MERGE, PATCH_WIDTH};

/// The tower's width, heads, head width, depth and MLP width
/// (upstream `vision.zig:10-14`).
pub const WIDTH: u32 = 1024;
pub const HEADS: u32 = 16;
pub const HEAD_DIM: u32 = 64;
pub const DEPTH: u32 = 23;
pub const MLP_INTER: u32 = 4096;
/// A token's four patch rows side by side
/// (upstream `vision.zig:15  const merged`).
pub const MERGED: u64 = MERGE as u64 * MERGE as u64 * WIDTH as u64;
/// The checkpoint name prefix of a native patch
/// (upstream `vision.zig:16  const pre`).
pub const PRE: &str = "model.visual.backbone.";
/// The checkpoint names the tower reads
/// (upstream `vision.zig:18  pub const prefixes`).
pub const PREFIXES: [&str; 1] = ["model.visual."];
/// Image tokens a tower's scratch covers when the caller names no limit
/// (upstream `vision.zig:20  pub const default_tokens`).
pub const DEFAULT_TOKENS: u32 = 1024;
/// The file a pack carries the tower in
/// (upstream `vision.zig:58  pub const sidecar`).
pub const SIDECAR: &str = "vision.safetensors";

/// The image processor's fixed geometry from `image.zig` (lines 8-13).
pub const IMAGE_SIDE: usize = 40;
pub const IMAGE_PATCH: usize = 20;
pub const IMAGE_GRID: usize = 32;
pub const IMAGE_PAIRS: usize = 32;
/// The release's image placeholder token (`image.zig:20  pub const image_token`).
pub const IMAGE_TOKEN: u32 = 200054;

/// What one image row of scratch costs: patch inputs, x/xn/att/y, qkv, mid,
/// the f32 bias sums, tables (upstream `vision.zig:67  const row_bytes`).
pub const ROW_BYTES: u64 = PATCH_WIDTH as u64 * 2
    + 4 * WIDTH as u64 * 2
    + 3 * WIDTH as u64 * 2
    + MLP_INTER as u64 * 2
    + MLP_INTER as u64 * 4
    + 4 * 4
    + 4 * 4
    + 2 * IMAGE_PAIRS as u64 * 4;

/// Scratch for pictures of up to `tokens` decoder tokens, plus cuBLASLt's
/// workspace (upstream `vision.zig:70  pub fn scratchBytes`).
#[must_use]
pub fn scratch_bytes(v: &Vision, tokens: u32) -> u64 {
    let rows: u64 = u64::from(tokens) * u64::from(MERGE) * u64::from(MERGE) + 1;
    rows * ROW_BYTES + u64::from(tokens) * u64::from(v.proj_hidden) * 2 + (32 << 20)
}

/// The tower's refusal of a zero-token load before any device work
/// (upstream `vision.zig:134  Tower.load`'s `max_tokens == 0` guard).
///
/// # Errors
/// [`Error::ImageTokens`].
pub fn check_load_tokens(max_tokens: u32) -> Result<(), Error> {
    if max_tokens == 0 {
        return Err(Error::ImageTokens);
    }
    Ok(())
}

/// Why a picture was refused by the tower's admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ImageGrid,
    ImageTooLarge,
    ImageTokens,
    ImagePlaceholders,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ImageGrid => "ImageGrid",
            Error::ImageTooLarge => "ImageTooLarge",
            Error::ImageTokens => "ImageTokens",
            Error::ImagePlaceholders => "ImagePlaceholders",
        })
    }
}

impl std::error::Error for Error {}

/// One picture's normalized patches and grid
/// (upstream `image.zig:25  pub const Prepared`, host view borrowing the
/// pixel buffer).
pub struct Prepared<'a> {
    pub pixels: &'a [f32],
    pub rows: u32,
    pub cols: u32,
}

impl Prepared<'_> {
    /// Decoder tokens the picture covers
    /// (upstream `image.zig:30  pub fn tokens`).
    #[must_use]
    pub fn tokens(&self) -> u32 {
        self.rows * self.cols
    }
}

/// A picture encode takes: pixels that fill its grid, and no more tokens than
/// the tower's scratch covers (upstream `vision.zig:296  fn admit`).
///
/// # Errors
/// [`Error::ImageGrid`] for empty or misfilled pixels, [`Error::ImageTooLarge`]
/// past `max_tokens`.
pub fn admit(p: &Prepared<'_>, max_tokens: u32) -> Result<(), Error> {
    let t = p.tokens() as usize;
    if t == 0 || p.pixels.len() != t * IMAGE_SIDE * IMAGE_SIDE * 3 {
        return Err(Error::ImageGrid);
    }
    if t as u32 > max_tokens {
        return Err(Error::ImageTooLarge);
    }
    Ok(())
}

/// The placeholder runs of a prompt's ids: each maximal run of `image_token`
/// is one picture's rows, in order (upstream `vision.zig:306  pub fn spans`).
#[must_use]
pub fn spans(ids: &[u32]) -> Vec<Span> {
    let mut out = Vec::new();
    let mut row: u32 = 0;
    let mut i = 0usize;
    while i < ids.len() {
        if ids[i] != IMAGE_TOKEN {
            i += 1;
            continue;
        }
        let at = i;
        while i < ids.len() && ids[i] == IMAGE_TOKEN {
            i += 1;
        }
        out.push(Span {
            at: at as u32,
            n: (i - at) as u32,
            row,
            image: 0,
        });
        row += (i - at) as u32;
    }
    out
}

/// The prompt's placeholders must equal the encoded pictures' rows
/// (upstream `vision.zig:322  pub fn check`).
///
/// # Errors
/// [`Error::ImagePlaceholders`] when the totals differ.
pub fn check(list: &[Span], pictures: &[Prepared<'_>]) -> Result<(), Error> {
    let mut want: usize = 0;
    for p in pictures {
        want += p.tokens() as usize;
    }
    if image_rows::total(list) as usize != want {
        return Err(Error::ImagePlaceholders);
    }
    Ok(())
}

/// A cut's bytes for a pass from `lo`, bf16 rows `hidden` wide: offsets into
/// the pass and the image rows, the length (upstream `vision.zig:329
/// pub fn copyBytes`).
#[must_use]
pub fn copy_bytes(c: Cut, lo: usize, hidden: u32) -> [u64; 3] {
    let row: u64 = u64::from(hidden) * 2;
    [
        (c.at - lo) as u64 * row,
        c.row as u64 * row,
        c.n as u64 * row,
    ]
}

#[cfg(test)]
fn test_vision(text_hidden: u32) -> Vision {
    Vision {
        hidden: WIDTH,
        layers: DEPTH,
        heads: HEADS,
        patch: IMAGE_PATCH as u32,
        merge: MERGE,
        grid: IMAGE_GRID as u32,
        mlp_ratio: 4,
        proj_hidden: 4096,
        text_hidden,
        eps: 1e-5,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `vision.zig:342  test "placeholder runs map to picture rows in prompt order"`.
    #[test]
    fn placeholder_runs_map_to_picture_rows_in_prompt_order() {
        let t = IMAGE_TOKEN;
        let got = spans(&[1, t, t, t, 2, 3, t, t, 4]);
        assert_eq!(2, got.len());
        assert_eq!(
            Span {
                at: 1,
                n: 3,
                row: 0,
                image: 0
            },
            got[0]
        );
        assert_eq!(
            Span {
                at: 6,
                n: 2,
                row: 3,
                image: 0
            },
            got[1]
        );
        let px = [0f32; 2 * IMAGE_SIDE * IMAGE_SIDE * 3];
        let two = [
            Prepared {
                pixels: &px,
                rows: 1,
                cols: 3,
            },
            Prepared {
                pixels: &px,
                rows: 1,
                cols: 2,
            },
        ];
        check(&got, &two).unwrap();
        assert_eq!(
            Err(Error::ImagePlaceholders),
            check(&got, &two[..1])
        );
    }

    /// Mirrors `vision.zig:356  test "chunked passes give every placeholder the row masked_scatter gives it"`.
    #[test]
    fn chunked_passes_give_every_placeholder_the_row_masked_scatter_gives_it() {
        let t = IMAGE_TOKEN;
        let ids = [7u32, t, t, t, t, t, 9, 9, t, 4, t, t, t, t, t, t, t, 3, 2];
        let list = spans(&ids);
        for chunk in [1usize, 2, 3, 5, 8, ids.len()] {
            let mut got = [-1i32; 19];
            let mut lo = 0usize;
            while lo < ids.len() {
                let hi = ids.len().min(lo + chunk);
                for &sp in &list {
                    if let Some(c) = image_rows::cut(sp, lo, hi) {
                        for i in 0..c.n {
                            got[c.at + i] = (c.row + i) as i32;
                        }
                    }
                }
                lo += chunk;
            }
            let mut next = 0i32;
            for (&id, got) in ids.iter().zip(got) {
                assert_eq!(if id == t { next } else { -1 }, got);
                if id == t {
                    next += 1;
                }
            }
        }
    }

    /// Mirrors `vision.zig:384  test "scratch for the default limit stays under 256 MiB"`.
    #[test]
    fn scratch_for_the_default_limit_stays_under_256_mib() {
        assert!(scratch_bytes(&test_vision(4608), DEFAULT_TOKENS) < 256 << 20);
    }

    /// Mirrors `vision.zig:388  test "the splice copies rows as wide as the config's decoder, Small's 4608 and Mini's 2304"`.
    #[test]
    fn the_splice_copies_rows_as_wide_as_the_configs_decoder_smalls_4608_and_minis_2304() {
        let sp = Span {
            at: 3,
            n: 5,
            row: 7,
            image: 0,
        };
        for h in [4608u32, 2304] {
            let v = test_vision(h);
            let b = copy_bytes(image_rows::cut(sp, 4, 6).unwrap(), 4, v.text_hidden);
            assert_eq!(
                [0u64, 8 * u64::from(h) * 2, 2 * u64::from(h) * 2],
                b
            );
        }
        // the projector's scratch row is projection_hidden_dim wide (4096 in both releases)
        let mut v = test_vision(2304);
        let wide = scratch_bytes(&v, 16);
        v.proj_hidden = 2048;
        assert_eq!(16u64 * 2048 * 2, wide - scratch_bytes(&v, 16));
    }

    /// Mirrors `vision.zig:402  test "encode refuses a picture whose pixels do not fill its grid"`.
    #[test]
    fn encode_refuses_a_picture_whose_pixels_do_not_fill_its_grid() {
        let px = [0f32; 2 * IMAGE_SIDE * IMAGE_SIDE * 3];
        admit(
            &Prepared {
                pixels: &px,
                rows: 1,
                cols: 2,
            },
            2,
        )
        .unwrap();
        assert_eq!(
            Err(Error::ImageGrid),
            admit(
                &Prepared {
                    pixels: &px,
                    rows: 1,
                    cols: 3,
                },
                4,
            )
        );
        assert_eq!(
            Err(Error::ImageGrid),
            admit(
                &Prepared {
                    pixels: &px[..0],
                    rows: 0,
                    cols: 2,
                },
                4,
            )
        );
    }

    /// Mirrors `vision.zig:409  test "encode refuses a picture with more tokens than the tower's scratch covers"`.
    #[test]
    fn encode_refuses_a_picture_with_more_tokens_than_the_towers_scratch_covers() {
        let px = [0f32; 2 * IMAGE_SIDE * IMAGE_SIDE * 3];
        assert_eq!(
            Err(Error::ImageTooLarge),
            admit(
                &Prepared {
                    pixels: &px,
                    rows: 2,
                    cols: 1,
                },
                1,
            )
        );
    }

    /// Mirrors `vision.zig:414  test "a tower with scratch for no image tokens is refused before any device work"`.
    #[test]
    fn a_tower_with_scratch_for_no_image_tokens_is_refused_before_any_device_work() {
        assert_eq!(Err(Error::ImageTokens), check_load_tokens(0));
        check_load_tokens(1).unwrap();
    }
}

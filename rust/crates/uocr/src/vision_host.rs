//! Host planning of `zig/src/families/uocr/vision.zig`: view sizes, the 640
//! tile table offsets, the encoder scratch layout and the page-row layout.
//!
//! Upstream has no inline walks in `vision.zig`; the port adds walks pinning
//! its size and row formulas. The Metal encoder, pipelines, buffers, uploads
//! and kernels stay device gaps.

use crate::config as cfg;

const H: usize = cfg::HIDDEN;
const S: usize = cfg::SAM_WIDTH;
const C: usize = cfg::CLIP_WIDTH;
const N: usize = cfg::NECK_WIDTH;

/// SAM's stride after the two stride-2 convolutions: `config.zig:99 side`.
const fn side(size: usize) -> usize {
    size / cfg::PATCH / 4
}

/// A view's sizes: its patch grid, the padded window grid, and the feature
/// side after the neck (`vision.zig:16 View`, `:22 View.of`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub size: usize,
    pub grid: usize,
    pub padded: usize,
    pub side: usize,
}

impl View {
    /// Upstream: `vision.zig:22  fn of`. The caller's `size` is not validated
    /// here; `Encoder.encode` / `step` check it against `base_size` and
    /// `tile_size` (`vision.zig:56`, `:89`).
    #[must_use]
    pub fn of(size: usize) -> View {
        let grid = size / cfg::PATCH;
        let padded = grid.div_ceil(cfg::SAM_WINDOW) * cfg::SAM_WINDOW;
        View {
            size,
            grid,
            padded,
            side: cfg::side(size),
        }
    }
}

/// The 640 tile's grid side (`vision.zig:322 tile_grid`).
pub const TILE_GRID: usize = cfg::TILE_SIZE / cfg::PATCH;
/// The relative-position table length (`vision.zig:323 tile_rel`).
pub const TILE_REL: usize = 2 * TILE_GRID - 1;
/// The 640 tile's feature side (`config.zig:99 side(640)`).
pub const TILE_SIDE: usize = side(cfg::TILE_SIZE);
/// The 1024 view's feature side (`config.zig:99 side(1024)`).
pub const BASE_SIDE: usize = side(cfg::BASE_SIZE);
/// The 640 tile's CLIP position rows (`vision.zig:324 tile_clip`).
pub const TILE_CLIP: usize = TILE_SIDE * TILE_SIDE + 1;
/// Relative-position tables kept for the global blocks (`vision.zig:325 tile_rels`).
pub const TILE_RELS: usize = 2 * cfg::SAM_GLOBAL.len();
/// One relative-position table's u16 rows (`vision.zig:326 tile_rel_parts`).
pub const TILE_REL_ROWS: usize = TILE_REL * cfg::SAM_HEAD_DIM;
/// The tile tables' u16 lengths in `Encoder.tile` (`vision.zig:327 tile_parts`).
pub const TILE_PARTS: [usize; 2 + TILE_RELS] = [
    TILE_GRID * TILE_GRID * S,
    TILE_CLIP * C,
    TILE_REL_ROWS,
    TILE_REL_ROWS,
    TILE_REL_ROWS,
    TILE_REL_ROWS,
    TILE_REL_ROWS,
    TILE_REL_ROWS,
    TILE_REL_ROWS,
    TILE_REL_ROWS,
];

/// The u16 length of tile table `part`, or `None` past the table end
/// (`vision.zig:327`).
#[must_use]
pub fn tile_part_rows(part: usize) -> Option<usize> {
    TILE_PARTS.get(part).copied()
}

/// A tile table's byte offset (`vision.zig:329 tileOffset`); each table
/// starts 256-aligned.
///
/// # Panics
/// Panics when `part` is past `TILE_PARTS.len()` (upstream's slice bound).
#[must_use]
pub fn tile_offset(part: usize) -> usize {
    assert!(part <= TILE_PARTS.len(), "tile table part out of range");
    TILE_PARTS[..part]
        .iter()
        .map(|&n| (n * 2).div_ceil(256) * 256)
        .sum()
}

/// Where the 640 tile's CLIP position table starts (`vision.zig:336 clipPosOffset`).
#[must_use]
pub fn clip_pos_offset() -> usize {
    tile_offset(1)
}

/// The relative-position tables `(h, w)` of the `nth` global block
/// (`vision.zig:341 relTiles`), as byte offsets into `Encoder.tile`.
///
/// # Panics
/// Panics when `nth` is past `cfg::SAM_GLOBAL.len()`.
#[must_use]
pub fn rel_tile_offsets(nth: usize) -> (usize, usize) {
    assert!(nth < cfg::SAM_GLOBAL.len(), "global block out of range");
    (tile_offset(2 + 2 * nth), tile_offset(3 + 2 * nth))
}

/// Bytes of the whole 640 tile table buffer (`vision.zig:347`).
#[must_use]
pub fn tile_table_bytes() -> usize {
    tile_offset(TILE_PARTS.len())
}

/// One part of the encoder scratch (`vision.zig:376 Scratch.Part`) in
/// upstream's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Part {
    Pix = 0,
    Cols,
    X,
    Ln,
    Win,
    Qkv,
    Att,
    Proj,
    Hid,
    Sum,
    RelH,
    RelW,
    N0,
    N1,
    M2,
    M3,
    Cx,
    Cln,
    Fused,
    ProjOut,
}

/// Every part in upstream's enum order (`vision.zig:376`).
pub const PARTS: [Part; 20] = [
    Part::Pix,
    Part::Cols,
    Part::X,
    Part::Ln,
    Part::Win,
    Part::Qkv,
    Part::Att,
    Part::Proj,
    Part::Hid,
    Part::Sum,
    Part::RelH,
    Part::RelW,
    Part::N0,
    Part::N1,
    Part::M2,
    Part::M3,
    Part::Cx,
    Part::Cln,
    Part::Fused,
    Part::ProjOut,
];

impl Part {
    /// The part's byte count for `v` (`vision.zig:380 Scratch.bytes`).
    /// Checked: `None` on overflow instead of upstream's trapping multiply.
    #[must_use]
    pub fn bytes(self, v: View) -> Option<usize> {
        let g2 = v.grid.checked_mul(v.grid)?;
        let p2 = v.padded.checked_mul(v.padded)?;
        let side2 = v.side.checked_mul(v.side)?;
        let l = side2.checked_add(1)?;
        let some = Some;
        match self {
            Part::Pix => some(
                3usize
                    .checked_mul(v.size)?
                    .checked_mul(v.size)?
                    .checked_mul(2)?,
            ),
            Part::Cols => {
                let a = g2.checked_mul(N)?.checked_mul(9)?;
                let b = g2
                    .checked_mul(3)?
                    .checked_mul(cfg::PATCH)?
                    .checked_mul(cfg::PATCH)?;
                some(a.max(b).checked_mul(2)?)
            }
            Part::X => g2.checked_mul(S)?.checked_mul(2),
            Part::Ln | Part::Win | Part::Att | Part::Proj => {
                let a = p2.checked_mul(S)?;
                let b = l.checked_mul(C)?;
                some(a.max(b).checked_mul(2)?)
            }
            Part::Qkv => {
                let a = p2.checked_mul(3)?.checked_mul(S)?;
                let b = l.checked_mul(3)?.checked_mul(C)?;
                some(a.max(b).checked_mul(2)?)
            }
            Part::Hid => {
                let a = g2.checked_mul(cfg::SAM_FFN)?;
                let b = l.checked_mul(cfg::CLIP_FFN)?;
                some(a.max(b).checked_mul(2)?)
            }
            Part::Sum => {
                let a = p2.checked_mul(3)?.checked_mul(S)?;
                let b = g2.checked_mul(cfg::SAM_FFN)?;
                some(a.max(b).checked_mul(4)?)
            }
            Part::RelH | Part::RelW => {
                let a = g2.checked_mul(v.grid)?;
                let b = p2.checked_mul(cfg::SAM_WINDOW)?;
                some(cfg::SAM_HEADS.checked_mul(a.max(b))?.checked_mul(2)?)
            }
            Part::N0 | Part::N1 => g2.checked_mul(N)?.checked_mul(2),
            Part::M2 => {
                let half = v.grid / 2;
                some(
                    half.checked_mul(half)?
                        .checked_mul(cfg::NET2_WIDTH)?
                        .checked_mul(2)?,
                )
            }
            Part::M3 => some(side2.checked_mul(cfg::NET3_WIDTH)?.checked_mul(2)?),
            Part::Cx | Part::Cln => l.checked_mul(C)?.checked_mul(2),
            Part::Fused => l.checked_sub(1)?.checked_mul(cfg::FUSED)?.checked_mul(2),
            Part::ProjOut => l.checked_sub(1)?.checked_mul(H)?.checked_mul(2),
        }
    }
}

/// The encoder scratch buffer plan: each part 256-aligned, in enum order
/// (`vision.zig:402 Scratch.make`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchPlan {
    pub offsets: [usize; 20],
    pub total: usize,
}

impl ScratchPlan {
    /// The offsets and total bytes of `v`'s scratch, or `None` on overflow.
    #[must_use]
    pub fn of(v: View) -> Option<ScratchPlan> {
        let mut offsets = [0usize; 20];
        let mut total = 0usize;
        for (i, part) in PARTS.into_iter().enumerate() {
            offsets[i] = total;
            let aligned = (part.bytes(v)?.checked_add(255)?) & !255usize;
            total = total.checked_add(aligned)?;
        }
        Some(ScratchPlan { offsets, total })
    }

    /// The byte offset of `part` (`Scratch.at`).
    #[must_use]
    pub fn offset(&self, part: Part) -> usize {
        self.offsets[part as usize]
    }

    /// The buffer's total bytes.
    #[must_use]
    pub fn total(&self) -> usize {
        self.total
    }
}

/// Layout refusals from checking the caller's buffers before filling `out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    BadNewline,
    BadSeparator,
    BadGlobal,
    BadTiles,
    BadOutput { expected: usize, got: usize },
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LayoutError::BadNewline => f.write_str("BadNewline"),
            LayoutError::BadSeparator => f.write_str("BadSeparator"),
            LayoutError::BadGlobal => f.write_str("BadGlobal"),
            LayoutError::BadTiles => f.write_str("BadTiles"),
            LayoutError::BadOutput { expected, got } => {
                write!(f, "BadOutput({expected} != {got})")
            }
        }
    }
}

impl std::error::Error for LayoutError {}

/// The number of `H`-wide rows `layout` writes for an `across` x `down`
/// tile grid (`vision.zig:265`-`:278`).
#[must_use]
pub fn layout_rows(across: usize, down: usize) -> Option<usize> {
    let tile_side = cfg::side(cfg::TILE_SIZE);
    let base_side = cfg::side(cfg::BASE_SIZE);
    let mut rows = base_side.checked_mul(base_side.checked_add(1)?)?;
    rows = rows.checked_add(1)?;
    if let Some(pairs) = across.checked_mul(down) {
        if pairs > 1 {
            let per_row = across.checked_mul(tile_side)?.checked_add(1)?;
            rows = rows.checked_add(tile_side.checked_mul(down)?.checked_mul(per_row)?)?;
        }
    }
    Some(rows)
}

/// A page's image-token rows in the publisher's order: tile rows with
/// newlines, the global view's, the separator (`vision.zig:255 layout`).
///
/// Labelled adaptation: upstream reads `newline` and `separator` from
/// `weights.Weights`; the host function takes them as `H`-wide slices and
/// checks the buffer lengths instead of trapping. The row order is exact.
///
/// # Errors
/// [`LayoutError`] when a row slice or `out` has the wrong length.
pub fn layout(
    newline: &[u16],
    separator: &[u16],
    global: &[u16],
    tiles: &[u16],
    across: usize,
    down: usize,
    out: &mut [u16],
) -> Result<(), LayoutError> {
    if newline.len() != H {
        return Err(LayoutError::BadNewline);
    }
    if separator.len() != H {
        return Err(LayoutError::BadSeparator);
    }
    let g = cfg::side(cfg::BASE_SIZE);
    if global.len() != g * g * H {
        return Err(LayoutError::BadGlobal);
    }
    let t = cfg::side(cfg::TILE_SIZE);
    if across * down > 1 {
        let need = across * down * t * t * H;
        if tiles.len() < need {
            return Err(LayoutError::BadTiles);
        }
    }
    let expected = layout_rows(across, down)
        .and_then(|r| r.checked_mul(H))
        .ok_or(LayoutError::BadOutput {
            expected: usize::MAX,
            got: out.len(),
        })?;
    if out.len() != expected {
        return Err(LayoutError::BadOutput {
            expected,
            got: out.len(),
        });
    }
    let mut at = 0usize;
    let put = |out: &mut [u16], at: &mut usize, row: &[u16]| {
        out[*at * H..][..H].copy_from_slice(row);
        *at += 1;
    };
    if across * down > 1 {
        for r in 0..t * down {
            for tc in 0..across {
                for c in 0..t {
                    let tile = (r / t) * across + tc;
                    let row = (tile * t * t + (r % t) * t + c) * H;
                    put(out, &mut at, &tiles[row..][..H]);
                }
            }
            put(out, &mut at, newline);
        }
    }
    for r in 0..g {
        for c in 0..g {
            put(out, &mut at, &global[(r * g + c) * H..][..H]);
        }
        put(out, &mut at, newline);
    }
    put(out, &mut at, separator);
    assert_eq!(at * H, out.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_and_tile_table_constants_pin_the_release_formulas() {
        let base = View::of(cfg::BASE_SIZE);
        assert_eq!(
            base,
            View {
                size: 1024,
                grid: 64,
                padded: 70,
                side: 16
            }
        );
        let tile = View::of(cfg::TILE_SIZE);
        assert_eq!(
            tile,
            View {
                size: 640,
                grid: 40,
                padded: 42,
                side: 10
            }
        );
        assert_eq!(TILE_GRID, 40);
        assert_eq!(TILE_REL, 79);
        assert_eq!(TILE_CLIP, 101);
        assert_eq!(TILE_RELS, 8);
        assert_eq!(TILE_REL_ROWS, 5056);
        assert_eq!(TILE_PARTS[0], 1_228_800);
        assert_eq!(TILE_PARTS[1], 103_424);
        assert_eq!(tile_part_rows(10), None);
        assert_eq!(clip_pos_offset(), 2_457_600);
        assert_eq!(rel_tile_offsets(0), (2_664_448, 2_674_688));
        assert_eq!(rel_tile_offsets(3), (2_725_888, 2_736_128));
        assert_eq!(tile_table_bytes(), 2_746_368);
    }

    #[test]
    fn vision_scratch_plan_matches_the_256_aligned_part_layout() {
        let base = ScratchPlan::of(View::of(cfg::BASE_SIZE)).unwrap();
        assert_eq!(base.offsets[0], 0);
        assert_eq!(base.offsets[1], 6_291_456);
        assert_eq!(base.offsets[19], 180_090_880);
        assert_eq!(base.total(), 180_746_240);
        assert_eq!(base.offset(Part::ProjOut), 180_090_880);
        let tile = ScratchPlan::of(View::of(cfg::TILE_SIZE)).unwrap();
        assert_eq!(tile.offsets[2], 9_830_400);
        assert_eq!(tile.offsets[7], 28_545_024);
        assert_eq!(tile.total(), 67_149_824);
        for (i, part) in PARTS.into_iter().enumerate() {
            assert_eq!(tile.offsets[i], tile.offset(part));
            assert_eq!(tile.offsets[i] % 256, 0);
        }
    }

    #[test]
    fn layout_orders_tiles_then_global_rows_with_newlines_and_separator() {
        let h = H;
        let newline: Vec<u16> = vec![0xffff; h];
        let separator: Vec<u16> = vec![0xeeee; h];
        let g = 16usize;
        let global: Vec<u16> = (0..g * g)
            .flat_map(|i| std::iter::repeat_n(0x1000 + i as u16, h))
            .collect();
        let t = 10usize;
        let across = 2usize;
        let down = 1usize;
        let tiles: Vec<u16> = (0..across * down * t * t)
            .flat_map(|i| std::iter::repeat_n(i as u16, h))
            .collect();
        let rows = layout_rows(across, down).unwrap();
        assert_eq!(rows, t * down * (across * t + 1) + g * (g + 1) + 1);
        let mut out = vec![0u16; rows * h];
        layout(
            &newline, &separator, &global, &tiles, across, down, &mut out,
        )
        .unwrap();
        let row = |r: usize| &out[r * h..][..h];
        // Tile row 0: tile 0's row 0 columns 0..10, tile 1's row 0, then newline.
        assert_eq!(row(0)[0], 0);
        assert_eq!(row(9)[0], 9);
        assert_eq!(row(10)[0], 100);
        assert_eq!(row(19)[0], 109);
        assert_eq!(row(20), newline.as_slice());
        // Row 1 of the tile block stays in tile row 0: tile 0's row 1 starts at 10.
        assert_eq!(row(21)[0], 10);
        assert_eq!(row(29)[0], 18);
        // Then the global grid, each row followed by a newline.
        let base = t * down * (across * t + 1);
        assert_eq!(row(base)[0], 0x1000);
        assert_eq!(row(base + 16), newline.as_slice());
        assert_eq!(row(base + 1)[0], 0x1000 + 1);
        assert_eq!(row(base + 17)[0], 0x1000 + g as u16);
        assert_eq!(
            row(base + (g - 1) * (g + 1) + (g - 1))[0],
            0x1000 + (g * g - 1) as u16
        );
        assert_eq!(row(rows - 1), separator.as_slice());
    }

    #[test]
    fn layout_single_view_skips_tiles_and_refuses_bad_lengths() {
        let h = H;
        let newline = vec![1u16; h];
        let separator = vec![2u16; h];
        let global = vec![3u16; 16 * 16 * h];
        let tiles: Vec<u16> = vec![];
        let rows = layout_rows(1, 1).unwrap();
        assert_eq!(rows, 16 * 17 + 1);
        let mut out = vec![0u16; rows * h];
        layout(&newline, &separator, &global, &tiles, 1, 1, &mut out).unwrap();
        assert_eq!(&out[..h], &global[..h]);
        assert_eq!(&out[(rows - 1) * h..], separator.as_slice());
        assert_eq!(
            layout(&[0; 1], &separator, &global, &tiles, 1, 1, &mut out),
            Err(LayoutError::BadNewline)
        );
        assert_eq!(
            layout(&newline, &separator, &global[1..], &tiles, 1, 1, &mut out),
            Err(LayoutError::BadGlobal)
        );
        assert_eq!(
            layout(&newline, &separator, &global, &tiles, 2, 1, &mut out),
            Err(LayoutError::BadTiles)
        );
        assert_eq!(
            layout(&newline, &separator, &global, &tiles, 1, 1, &mut out[1..]),
            Err(LayoutError::BadOutput {
                expected: rows * h,
                got: rows * h - 1
            })
        );
    }
}

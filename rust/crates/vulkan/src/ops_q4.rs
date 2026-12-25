//! The composed stage 1 closures: Q4 affine projection and Q4-table embedding
//! over gathered, dequantized rows.
//!
//! Port of `zig/src/vulkan/ops_q4.zig` (390 lines), including its eleven host
//! tests. The pure geometry and validation half is complete; the GPU dispatch
//! bodies (`project`, `projectTiled`, `projectAs`, `embedding`) depend on
//! `Ops::init`/`Arena` device allocation and stay unported with that
//! hardware-only layer.

use crate::dispatch::Error;
use crate::ops::cast32;
use crate::params::Params;
use crate::tensor::{Kind, View};
use crate::tile;

/// Stage 1 serves Q4, group 64, transposed weights only; wider coverage is
/// later work, not a silent pass.
///
/// Upstream: `ops_q4.zig:17  pub const group_size`.
pub const GROUP_SIZE: u64 = 64;
/// Upstream: `ops_q4.zig:18  pub const bits`.
pub const BITS: u64 = 4;

/// The device numbers the chunk planner shapes itself around.
///
/// Upstream: `ops_q4.zig:21  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_range: u64,
    pub alignment: u64,
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// n rows per qmm chunk (0 if w fits one binding); k%64==0; w/scale starts
/// stay aligned and even for bf16 views.
///
/// Upstream: `ops_q4.zig:24  pub fn chunkRows`.
pub fn chunk_rows(l: Limits, k: u64, n: u64) -> Result<u64, Error> {
    let row_w = k / 2; // k/8 u32 words per row
    let row_s = k / 32; // k/64 bf16 scales (or biases) per row
    if n.saturating_mul(row_w) <= l.max_range {
        return Ok(0);
    }
    let step_w = l.alignment / gcd(l.alignment, row_w);
    let step_s = l.alignment / gcd(l.alignment, row_s);
    let raw_step = (step_w / gcd(step_w, step_s))
        .checked_mul(step_s)
        .ok_or(Error::TooLarge)?;
    let step = if raw_step % 2 == 1 {
        raw_step.checked_mul(2).ok_or(Error::TooLarge)?
    } else {
        raw_step
    };
    let group_bytes = step.checked_mul(row_w).ok_or(Error::TooLarge)?;
    if group_bytes > l.max_range {
        return Err(Error::TooLarge);
    }
    Ok((l.max_range / group_bytes) * step)
}

/// Rejects any byte-range intersection between output and projection inputs
/// before single or chunked dispatch.
///
/// Upstream: `ops_q4.zig:41  pub fn checkProjectAliasing`.
pub fn check_project_aliasing(
    out: View,
    x: View,
    w: View,
    scales: View,
    biases: View,
) -> Result<(), Error> {
    if out.overlaps(&x) || out.overlaps(&w) || out.overlaps(&scales) || out.overlaps(&biases) {
        return Err(Error::Aliased);
    }
    Ok(())
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Geometry {
    m: u64,
    n: u64,
}

/// How w, scales and biases are stored: one row a column, or tiles of 32
/// columns with the last tile padded.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Storage {
    Rows,
    Tiles,
}

/// The projection's m and n from the views and k, or the named reason it
/// cannot run; x/out bf16 or f32; weights u32.
#[allow(dead_code)]
fn project_geometry(
    out: View,
    x: View,
    w: View,
    scales: View,
    biases: View,
    k: u64,
    storage: Storage,
) -> Result<Geometry, Error> {
    if out.kind != x.kind || (out.kind != Kind::Bf16 && out.kind != Kind::F32) {
        return Err(Error::Invalid);
    }
    if w.kind != Kind::U32 || scales.kind != Kind::Bf16 || biases.kind != Kind::Bf16 {
        return Err(Error::Invalid);
    }
    if k < GROUP_SIZE || k % GROUP_SIZE != 0 {
        return Err(Error::Invalid);
    }
    if x.elements == 0 || x.elements % k != 0 {
        return Err(Error::Invalid);
    }
    let m = x.elements / k;
    if out.elements == 0 || out.elements % m != 0 {
        return Err(Error::Invalid);
    }
    let n = out.elements / m;
    let stored: u64 = if storage == Storage::Tiles {
        tile::padded(n as usize) as u64
    } else {
        n
    };
    let per_row_w = k / 8;
    let per_row_p = k / 64;
    let want_w = stored.checked_mul(per_row_w).ok_or(Error::Invalid)?;
    let want_p = stored.checked_mul(per_row_p).ok_or(Error::Invalid)?;
    if w.elements != want_w || scales.elements != want_p || biases.elements != want_p {
        return Err(Error::Invalid);
    }
    Ok(Geometry { m, n })
}

#[allow(dead_code)]
fn q4_push(m: u64, n: u64, k: u64) -> Result<Params, Error> {
    let cells = m.checked_mul(n).ok_or(Error::TooLarge)?;
    let count = cast32(cells)?;
    Ok(Params {
        count,
        operation: BITS as u32,
        reduce_size: GROUP_SIZE as u32,
        output_size: count,
        matrix_m: cast32(m)?,
        matrix_n: cast32(n)?,
        matrix_k: cast32(k)?,
        shape: [1, 0, 0, 0], // one x batch, shared w and per-row params
        ..Default::default()
    })
}

/// Which qmm image a dispatch runs: `scalar` is qmm.comp, `vec4` is
/// qmm_q4_vec4.comp (same arithmetic, 16-byte loads).
///
/// Upstream: `ops_q4.zig:102  pub const Qmm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qmm {
    Scalar,
    Vec4,
}

// vec4 loads uvec4 from x and w: both windows must start 16-byte aligned
// (k % 64 keeps strides and ranges aligned).
/// Upstream: `ops_q4.zig:107  pub fn qmmVariant`.
pub fn qmm_variant(x: View, w: View) -> Qmm {
    if x.byte_offset % 16 == 0 && w.byte_offset % 16 == 0 {
        Qmm::Vec4
    } else {
        Qmm::Scalar
    }
}

/// The tiled images take bf16, or f32 for both x and out; qmm_q4_tile_rows
/// is bf16 only.
///
/// Upstream: `ops_q4.zig:124  pub fn tiledActivation`.
pub fn tiled_activation(out: View, x: View) -> Result<(), Error> {
    if out.kind != x.kind || (x.kind != Kind::Bf16 && x.kind != Kind::F32) {
        return Err(Error::Invalid);
    }
    Ok(())
}

/// Rows of x one thread of qmm_q4_tile_rows computes (it also takes two
/// columns); a chunk this long takes that image.
///
/// Upstream: `ops_q4.zig:131  pub const tile_rows`.
pub const TILE_ROWS: u64 = 4;

/// The tiled images: f32 activations take `tile_f32`, bf16 chunks of
/// `tile_rows` or more `tile_rows`, else `tile`.
///
/// Upstream: `ops_q4.zig:135  pub const TileImage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileImage {
    TileF32,
    TileRows,
    Tile,
}

/// Upstream: `ops_q4.zig:137  pub fn tileImage`.
pub fn tile_image(act_f32: bool, m: u64) -> TileImage {
    if act_f32 {
        return TileImage::TileF32;
    }
    if m >= TILE_ROWS {
        TileImage::TileRows
    } else {
        TileImage::Tile
    }
}

/// Rows image X groups for an m x n grid; past max_x_groups, the previous
/// tile image must serve.
///
/// Upstream: `ops_q4.zig:143  pub fn rowsGroups`.
pub fn rows_groups(m: u64, n: u64, local: u64) -> u64 {
    let threads = m.div_ceil(TILE_ROWS) * (n.div_ceil(32) * 16);
    threads.div_ceil(local)
}

/// `tileImage`, but the previous tile image serves any rows grid that would
/// not fit the device's X group limit.
///
/// Upstream: `ops_q4.zig:149  pub fn tileImageFits`.
pub fn tile_image_fits(act_f32: bool, m: u64, n: u64, local: u64, max_x_groups: u64) -> TileImage {
    let image = tile_image(act_f32, m);
    if image == TileImage::TileRows && rows_groups(m, n, local) > max_x_groups {
        return TileImage::Tile;
    }
    image
}

/// Host token validation: every id must index a table row, checked before
/// upload; out-of-range ids gather to zero.
///
/// Upstream: `ops_q4.zig:216  pub fn checkIds`.
pub fn check_ids(ids: &[u32], rows: u64) -> Result<(), Error> {
    for &id in ids {
        if u64::from(id) >= rows {
            return Err(Error::OutOfRange);
        }
    }
    Ok(())
}

/// Embedding rows/tokens or why not; scales/biases ride the 32-bit transport,
/// so tokens*(k/64) fills whole words.
#[allow(dead_code)]
fn embedding_geometry(
    out: View,
    ids: View,
    table_w: View,
    table_s: View,
    table_b: View,
    k: u64,
) -> Result<(u64, u64), Error> {
    if out.kind != Kind::Bf16
        || ids.kind != Kind::U32
        || table_w.kind != Kind::U32
        || table_s.kind != Kind::Bf16
        || table_b.kind != Kind::Bf16
    {
        return Err(Error::Invalid);
    }
    if k < GROUP_SIZE || k % GROUP_SIZE != 0 || ids.elements == 0 {
        return Err(Error::Invalid);
    }
    let tokens = ids.elements;
    let want_out = tokens.checked_mul(k).ok_or(Error::Invalid)?;
    if out.elements != want_out {
        return Err(Error::Invalid);
    }
    let row_words = k / 8;
    let row_groups = k / 64;
    if (tokens.checked_mul(row_groups).ok_or(Error::Invalid)?) % 2 != 0 {
        return Err(Error::Invalid);
    }
    if table_w.elements == 0 || table_w.elements % row_words != 0 {
        return Err(Error::Invalid);
    }
    let rows = table_w.elements / row_words;
    let want_p = rows.checked_mul(row_groups).ok_or(Error::Invalid)?;
    if table_s.elements != want_p || table_b.elements != want_p {
        return Err(Error::Invalid);
    }
    Ok((rows, tokens))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::memory::{Buffer, Kind as BufferKind};

    fn fake_buffer(dev: &Device, len: u64) -> Buffer {
        Buffer {
            dev: dev as *const Device,
            handle: std::ptr::null_mut(),
            memory: std::ptr::null_mut(),
            len,
            kind: BufferKind::Device,
            mapped: None,
            coherent: false,
        }
    }

    fn view(buf: &Buffer, kind: Kind, offset: u64, elements: u64) -> View {
        View::init(buf, kind, offset, elements).expect("view")
    }

    /// Mirrors ops_q4.zig:242: chunkRows returns zero when one binding fits
    /// and aligned groups when it does not.
    #[test]
    fn chunkrows_returns_zero_when_one_binding_fits_and_aligned_groups_when_it_does_not() {
        let fits = Limits {
            max_range: 1 << 30,
            alignment: 256,
        };
        assert_eq!(chunk_rows(fits, 4096, 1000), Ok(0));
        let tight = Limits {
            max_range: 1 << 27,
            alignment: 256,
        };
        assert_eq!(chunk_rows(tight, 4096, 100_000), Ok(65536)); // 128 MiB fills
        let small = Limits {
            max_range: 1 << 16,
            alignment: 256,
        };
        let rows = chunk_rows(small, 64, 1 << 20).expect("rows"); // 16 steps fill 64 KiB
        assert_eq!(rows, 2048);
        assert_eq!(rows % 128, 0);
        assert!(rows * 32 <= small.max_range);
    }

    /// Mirrors ops_q4.zig:254: chunkRows refuses an aligned group larger than
    /// the range.
    #[test]
    fn chunkrows_refuses_an_aligned_group_larger_than_the_range() {
        let absurd = Limits {
            max_range: 1 << 12,
            alignment: 1 << 12,
        };
        assert_eq!(chunk_rows(absurd, 64, 1 << 20), Err(Error::TooLarge));
    }

    /// Mirrors ops_q4.zig:259: chunkRows enforces even BF16 chunk parity and
    /// checkProjectAliasing catches overlaps.
    #[test]
    fn chunkrows_enforces_even_bf16_chunk_parity_and_checkprojectaliasing_catches_overlaps() {
        let dev = Device::default();
        let lim = Limits {
            max_range: 2147483647,
            alignment: 16,
        };
        let rows = chunk_rows(lim, 2048, 2097152).expect("rows");
        assert_eq!(rows % 2, 0);
        assert_eq!(rows, 2097150);
        let buf = fake_buffer(&dev, 1 << 20);
        let x = view(&buf, Kind::Bf16, 0, 128);
        let w = view(&buf, Kind::U32, 1024, 16 * 16);
        let s = view(&buf, Kind::Bf16, 4096, 16 * 2);
        let b = view(&buf, Kind::Bf16, 8192, 16 * 2);
        let ok_out = view(&buf, Kind::Bf16, 16384, 16);
        assert!(check_project_aliasing(ok_out, x, w, s, b).is_ok());
        assert_eq!(
            check_project_aliasing(view(&buf, Kind::Bf16, 0, 16), x, w, s, b),
            Err(Error::Aliased)
        );
        assert_eq!(
            check_project_aliasing(view(&buf, Kind::Bf16, 1024, 16), x, w, s, b),
            Err(Error::Aliased)
        );
    }

    /// Mirrors ops_q4.zig:276: project geometry derives m and n and refuses
    /// torn or wrong-kind views.
    #[test]
    fn project_geometry_derives_m_and_n_and_refuses_torn_or_wrong_kind_views() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 1 << 20);
        let x = view(&buf, Kind::Bf16, 0, 3 * 128);
        let out = view(&buf, Kind::Bf16, 1024, 3 * 100);
        let w = view(&buf, Kind::U32, 2048, 100 * 16);
        let scales = view(&buf, Kind::Bf16, 4096, 100 * 2);
        let biases = view(&buf, Kind::Bf16, 4096, 100 * 2);
        let g = project_geometry(out, x, w, scales, biases, 128, Storage::Rows).expect("g");
        assert_eq!(g.m, 3);
        assert_eq!(g.n, 100);
        assert_eq!(
            project_geometry(out, x, w, scales, biases, 100, Storage::Rows),
            Err(Error::Invalid)
        );
        assert_eq!(
            project_geometry(out, x, w, scales, biases, 256, Storage::Rows),
            Err(Error::Invalid)
        );
        let f32x = view(&buf, Kind::F32, 1024, 3 * 128);
        assert_eq!(
            project_geometry(out, f32x, w, scales, biases, 128, Storage::Rows),
            Err(Error::Invalid)
        ); // mixed kinds
           // the wide combination: f32 x and f32 out over the same bf16 scales
           // and biases
        let f32out = view(&buf, Kind::F32, 8192, 3 * 100);
        let g32 = project_geometry(f32out, f32x, w, scales, biases, 128, Storage::Rows)
            .expect("g32");
        assert_eq!(g32.m, 3);
        assert_eq!(g32.n, 100);
        let torn = view(&buf, Kind::U32, 2048, 100 * 16 + 1);
        assert_eq!(
            project_geometry(out, x, torn, scales, biases, 128, Storage::Rows),
            Err(Error::Invalid)
        );
    }

    /// Mirrors ops_q4.zig:300: tiled storage holds n rounded up to whole
    /// tiles of columns.
    #[test]
    fn tiled_storage_holds_n_rounded_up_to_whole_tiles_of_columns() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 1 << 20);
        let out = view(&buf, Kind::Bf16, 0, 3 * 100);
        let x = view(&buf, Kind::Bf16, 1024, 3 * 128);
        let w = view(&buf, Kind::U32, 2048, 128 * 16);
        let scales = view(&buf, Kind::Bf16, 16384, 128 * 2);
        let biases = view(&buf, Kind::Bf16, 32768, 128 * 2);
        let g = project_geometry(out, x, w, scales, biases, 128, Storage::Tiles).expect("g");
        assert_eq!(g.n, 100);
        assert_eq!(
            project_geometry(out, x, w, scales, biases, 128, Storage::Rows),
            Err(Error::Invalid)
        );
    }

    /// Mirrors ops_q4.zig:313: the tiled image takes matching bf16 or f32
    /// activations and refuses a mix.
    #[test]
    fn the_tiled_image_takes_matching_bf16_or_f32_activations_and_refuses_a_mix() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 1 << 20);
        let out = view(&buf, Kind::Bf16, 0, 3 * 100);
        let x = view(&buf, Kind::Bf16, 1024, 3 * 128);
        assert!(tiled_activation(out, x).is_ok());
        let f32x = view(&buf, Kind::F32, 8192, 3 * 128);
        let f32out = view(&buf, Kind::F32, 16384, 3 * 100);
        assert!(tiled_activation(f32out, f32x).is_ok());
        assert_eq!(tiled_activation(f32out, x), Err(Error::Invalid));
        assert_eq!(tiled_activation(out, f32x), Err(Error::Invalid));
    }

    /// Mirrors ops_q4.zig:326: the tile image follows the activation kind and
    /// the chunk rows.
    #[test]
    fn the_tile_image_follows_the_activation_kind_and_the_chunk_rows() {
        assert_eq!(tile_image(true, 1), TileImage::TileF32);
        assert_eq!(tile_image(true, 33), TileImage::TileF32);
        assert_eq!(tile_image(false, 1), TileImage::Tile);
        assert_eq!(tile_image(false, 3), TileImage::Tile);
        assert_eq!(tile_image(false, 4), TileImage::TileRows);
        assert_eq!(tile_image(false, 33), TileImage::TileRows);
    }

    /// Mirrors ops_q4.zig:335: the rows image yields to the tile when its grid
    /// cannot fit the X limit.
    #[test]
    fn the_rows_image_yields_to_the_tile_when_its_grid_cannot_fit_the_x_limit() {
        // BF16 aligned m=4194304, n=1, k=64: rows needs 65,536 groups; tile's
        // 16,384 fit.
        assert_eq!(rows_groups(4194304, 1, 256), 65536);
        assert_eq!(
            tile_image_fits(false, 4194304, 1, 256, 65535),
            TileImage::Tile
        );
        assert_eq!(
            tile_image_fits(false, 4194304, 1, 256, 65536),
            TileImage::TileRows
        );
        // Small grids and f32 activations are untouched by the limit.
        assert_eq!(
            tile_image_fits(false, 33, 64, 256, 65535),
            TileImage::TileRows
        );
        assert_eq!(tile_image_fits(false, 3, 64, 256, 65535), TileImage::Tile);
        assert_eq!(
            tile_image_fits(true, 4194304, 1, 256, 65535),
            TileImage::TileF32
        );
    }

    /// Mirrors ops_q4.zig:346: the vec4 qmm image is chosen only when every
    /// vector load is 16-byte aligned.
    #[test]
    fn the_vec4_qmm_image_is_chosen_only_when_every_vector_load_is_16_byte_aligned() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 1 << 20);
        let w = view(&buf, Kind::U32, 2048, 100 * 16);
        let x = view(&buf, Kind::Bf16, 64, 3 * 128);
        assert_eq!(qmm_variant(x, w), Qmm::Vec4);
        // 4-byte windows are legal views, but a uvec4 load through them would
        // be misaligned.
        assert_eq!(
            qmm_variant(view(&buf, Kind::Bf16, 68, 3 * 128), w),
            Qmm::Scalar
        );
        assert_eq!(
            qmm_variant(view(&buf, Kind::Bf16, 72, 3 * 128), w),
            Qmm::Scalar
        );
        assert_eq!(
            qmm_variant(x, view(&buf, Kind::U32, 2052, 100 * 16)),
            Qmm::Scalar
        );
        assert_eq!(
            qmm_variant(x, view(&buf, Kind::U32, 2056, 100 * 16)),
            Qmm::Scalar
        );
        assert_eq!(
            qmm_variant(
                view(&buf, Kind::Bf16, 16, 3 * 128),
                view(&buf, Kind::U32, 32, 100 * 16)
            ),
            Qmm::Vec4
        );
    }

    /// Mirrors ops_q4.zig:360: embedding geometry derives rows and tokens and
    /// refuses torn tables.
    #[test]
    fn embedding_geometry_derives_rows_and_tokens_and_refuses_torn_tables() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 1 << 20);
        let ids = view(&buf, Kind::U32, 0, 5);
        let out = view(&buf, Kind::Bf16, 64, 5 * 128);
        let w = view(&buf, Kind::U32, 2048, 100 * 16);
        let scales = view(&buf, Kind::Bf16, 4096, 100 * 2);
        let biases = view(&buf, Kind::Bf16, 4096, 100 * 2);
        let g = embedding_geometry(out, ids, w, scales, biases, 128).expect("g");
        assert_eq!(g, (100, 5));
        assert_eq!(
            embedding_geometry(out, ids, w, scales, biases, 64),
            Err(Error::Invalid)
        ); // out rows torn
        let torn_s = view(&buf, Kind::Bf16, 4096, 99 * 2);
        assert_eq!(
            embedding_geometry(out, ids, w, torn_s, biases, 128),
            Err(Error::Invalid)
        );
        // k 64 gathers one scale a token: five tokens leave a ragged bf16
        // pair, six fill whole words.
        let k64_out5 = view(&buf, Kind::Bf16, 8192, 5 * 64);
        let ids6 = view(&buf, Kind::U32, 0, 6);
        let k64_out6 = view(&buf, Kind::Bf16, 8192, 6 * 64);
        let w64 = view(&buf, Kind::U32, 8704, 100 * 8);
        let s64 = view(&buf, Kind::Bf16, 8704, 100);
        assert_eq!(
            embedding_geometry(k64_out5, ids, w64, s64, s64, 64),
            Err(Error::Invalid)
        );
        let g64 = embedding_geometry(k64_out6, ids6, w64, s64, s64, 64).expect("g64");
        assert_eq!(g64, (100, 6));
    }

    /// Mirrors ops_q4.zig:386: checkIds refuses any id past the table.
    #[test]
    fn checkids_refuses_any_id_past_the_table() {
        assert!(check_ids(&[0, 3, 99], 100).is_ok());
        assert!(check_ids(&[], 1).is_ok());
        assert_eq!(check_ids(&[0, 100], 100), Err(Error::OutOfRange));
    }
}

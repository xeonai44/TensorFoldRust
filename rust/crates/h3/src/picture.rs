//! MiniMax-H3-Image's picture rules on the host: canvas, distilled schedule,
//! positions, rotary, packing, tiles.
//!
//! Port of `zig/src/families/h3/picture.zig` (349 lines).

use serde_json::{Map, Value};

use crate::geometry;

/// One transformer row covers this many pixels a side: the VAE's 16 and the
/// 2 x 2 patch (picture.zig:6).
pub const ROW_PIXELS: usize = 32;
/// Latent cells a side per pixel side: the VAE's downsampling
/// (picture.zig:8).
pub const CELL_PIXELS: usize = 16;
/// Values of one row: 24 latent channels times the 2 x 2 patch
/// (picture.zig:10).
pub const CHANNELS: usize = 24;
pub const ROW_WIDTH: usize = CHANNELS * 4;
/// The smallest area drawn by default (2048 x 2048); smaller requests are
/// drawn larger and resized back (picture.zig:13).
pub const DEFAULT_MIN_AREA: u64 = 2048 * 2048;
pub const MIN_AREA_FLOOR: u64 = (ROW_PIXELS * ROW_PIXELS) as u64;
pub const MIN_AREA_CEILING: u64 = (4096 * 4096) as u64;
/// Reference rows are held at this timestep (noise 0.001) at every step
/// (picture.zig:17).
pub const REFERENCE_TIME: f32 = 0.999;
/// Frequencies a rotary axis has (`rope_inv_freq_len`), three axes, so 48
/// angles a row and 96 rotated dims (picture.zig:19).
pub const AXIS_FREQS: usize = 16;
pub const ANGLES: usize = 3 * AXIS_FREQS;
pub const ROTATED: usize = 2 * ANGLES;

/// The picture rules' refusals: their own and the geometry's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    H3BadPictureSize,
    H3BadMinArea,
    H3BadPdd,
    H3PddSigmaCount,
    H3PddEnds,
    H3PddNotFalling,
    H3BadPictureGrid,
    H3BadLatentLength,
    H3BadRotary,
    H3EmptyMedia,
    H3BadTiles,
    H3NotPictureModel,
    H3PictureHasAudio,
    H3UnsupportedPictureModel,
    H3BadShardIndex,
    H3BufferSizeOverflow,
    H3RowCountOverflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::H3BadPictureSize => "H3BadPictureSize",
            Error::H3BadMinArea => "H3BadMinArea",
            Error::H3BadPdd => "H3BadPdd",
            Error::H3PddSigmaCount => "H3PddSigmaCount",
            Error::H3PddEnds => "H3PddEnds",
            Error::H3PddNotFalling => "H3PddNotFalling",
            Error::H3BadPictureGrid => "H3BadPictureGrid",
            Error::H3BadLatentLength => "H3BadLatentLength",
            Error::H3BadRotary => "H3BadRotary",
            Error::H3EmptyMedia => "H3EmptyMedia",
            Error::H3BadTiles => "H3BadTiles",
            Error::H3NotPictureModel => "H3NotPictureModel",
            Error::H3PictureHasAudio => "H3PictureHasAudio",
            Error::H3UnsupportedPictureModel => "H3UnsupportedPictureModel",
            Error::H3BadShardIndex => "H3BadShardIndex",
            Error::H3BufferSizeOverflow => "H3BufferSizeOverflow",
            Error::H3RowCountOverflow => "H3RowCountOverflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<geometry::Error> for Error {
    fn from(e: geometry::Error) -> Self {
        match e {
            geometry::Error::H3BufferSizeOverflow => Error::H3BufferSizeOverflow,
            geometry::Error::H3RowCountOverflow => Error::H3RowCountOverflow,
            _ => Error::H3BadPictureSize,
        }
    }
}

/// `x` rounded to the nearest integer, ties to even, as Python's round() does
/// on a float64 (picture.zig:23).
#[must_use]
pub fn round_even(x: f64) -> f64 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 {
        return f + 1.0;
    }
    if d < 0.5 {
        return f;
    }
    if f % 2.0 == 0.0 { f } else { f + 1.0 }
}

/// A picture's width and height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub width: usize,
    pub height: usize,
}

/// The canvas a picture is drawn on: grown to `min_area` at its ratio when
/// smaller, sides snapped to 32 (half even) (picture.zig:34).
///
/// # Errors
/// [`Error::H3BadPictureSize`] for a zero side or an unsnappable one,
/// [`Error::H3BadMinArea`] outside the bounds.
pub fn canvas(width: usize, height: usize, min_area: u64) -> Result<Size, Error> {
    if width == 0 || height == 0 {
        return Err(Error::H3BadPictureSize);
    }
    if !(MIN_AREA_FLOOR..=MIN_AREA_CEILING).contains(&min_area) {
        return Err(Error::H3BadMinArea);
    }
    let w = width as f64;
    let h = height as f64;
    let scale = 1.0f64.max((min_area as f64 / (w * h)).sqrt());
    let snap = |v: f64| -> Result<usize, Error> {
        let n = 1.0f64.max(round_even(v / ROW_PIXELS as f64));
        if n > f64::from(geometry::SCALAR_MAX / ROW_PIXELS as i32) {
            return Err(Error::H3BadPictureSize);
        }
        Ok(n as usize * ROW_PIXELS)
    };
    Ok(Size {
        width: snap(w * scale)?,
        height: snap(h * scale)?,
    })
}

/// The distilled schedule (`pdd_config.json`): its sigmas round-tripped
/// through f32 timesteps (picture.zig:52).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pdd {
    /// The run's sigmas (steps + 1, the last 0) and the timesteps the model
    /// sees, t = 1 - sigma exactly.
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
    /// Each step's Euler size, sigma_k - sigma_k+1 in f32.
    pub deltas: Vec<f32>,
}

impl Pdd {
    #[must_use]
    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }
}

/// A JSON number as f64 (picture.zig:64).
fn number(v: &Value) -> Result<f64, Error> {
    v.as_f64().ok_or(Error::H3BadPdd)
}

/// `pdd_config.json`: `num_inference_steps` and its steps + 1 `sigmas`,
/// falling strictly from 1 to 0 (picture.zig:72).
///
/// # Errors
/// A malformed document, a wrong sigma count, bad ends or a non-falling list.
pub fn pdd(json: &str) -> Result<Pdd, Error> {
    let doc: Value = serde_json::from_str(json).map_err(|_| Error::H3BadPdd)?;
    let o = doc.as_object().ok_or(Error::H3BadPdd)?;
    let n_field = o.get("num_inference_steps").ok_or(Error::H3BadPdd)?;
    let n = match n_field.as_i64() {
        Some(n) if (1..=1024).contains(&n) => n as usize,
        _ => return Err(Error::H3BadPdd),
    };
    let list = o
        .get("sigmas")
        .ok_or(Error::H3BadPdd)?
        .as_array()
        .ok_or(Error::H3BadPdd)?;
    if list.len() != n + 1 {
        return Err(Error::H3PddSigmaCount);
    }
    let mut raw = Vec::with_capacity(n + 1);
    for v in list {
        let r = number(v)?;
        if !r.is_finite() {
            return Err(Error::H3BadPdd);
        }
        raw.push(r);
    }
    if raw[0] != 1.0 || raw[n] != 0.0 {
        return Err(Error::H3PddEnds);
    }
    for pair in raw[..n].windows(2) {
        if pair[1] >= pair[0] {
            return Err(Error::H3PddNotFalling);
        }
    }
    round_trip(&raw)
}

/// Each sigma through an f32 timestep: u = f32(1 - sigma), sigma' = 1 - u and
/// t = 1 - sigma' in f32 (picture.zig:91).
///
/// # Errors
/// [`Error::H3BadPdd`] for no sigmas.
pub fn round_trip(raw: &[f64]) -> Result<Pdd, Error> {
    if raw.is_empty() {
        return Err(Error::H3BadPdd);
    }
    let n = raw.len() - 1;
    let mut sigmas = vec![0f32; n + 1];
    let mut timesteps = vec![0f32; n];
    let mut deltas = vec![0f32; n];
    for (k, s) in raw[..n].iter().enumerate() {
        let u: f32 = (1.0 - s) as f32;
        sigmas[k] = 1.0 - u;
        timesteps[k] = 1.0 - sigmas[k];
    }
    sigmas[n] = 0.0;
    for (k, d) in deltas.iter_mut().enumerate() {
        *d = sigmas[k] - sigmas[k + 1];
    }
    Ok(Pdd {
        sigmas,
        timesteps,
        deltas,
    })
}

/// The plain Euler step the distilled heads were trained with: x + delta * v,
/// in f32 (picture.zig:107).
pub fn euler(x: &mut [f32], velocity: &[f32], delta: f32) {
    for (o, v) in x.iter_mut().zip(velocity) {
        *o += delta * v;
    }
}

/// A picture block's latent grid, in cells (each side even: two cells a
/// row's side) (picture.zig:112).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grid {
    pub rows: usize,
    pub columns: usize,
}

/// The grid of a canvas (picture.zig:115).
///
/// # Errors
/// [`Error::H3BadPictureSize`] for a side not a multiple of 32 or zero.
pub fn grid_of(s: Size) -> Result<Grid, Error> {
    if s.width % ROW_PIXELS != 0 || s.height % ROW_PIXELS != 0 || s.width == 0 || s.height == 0 {
        return Err(Error::H3BadPictureSize);
    }
    Ok(Grid {
        rows: s.height / CELL_PIXELS,
        columns: s.width / CELL_PIXELS,
    })
}

/// Rows of a grid: one per 2 x 2 cells (picture.zig:120).
///
/// # Errors
/// [`Error::H3BadPictureGrid`] for an empty or odd grid, or an overflow.
pub fn grid_rows(g: Grid) -> Result<usize, Error> {
    if g.rows == 0 || g.columns == 0 || g.rows % 2 != 0 || g.columns % 2 != 0 {
        return Err(Error::H3BadPictureGrid);
    }
    Ok(geometry::product(&[g.rows / 2, g.columns / 2])?)
}

/// Entry k of a block's centred axis: cells over the block's area, cells / 2
/// entries, times 32, in f64 (picture.zig:126).
fn axis(cells: usize, area: f64, k: usize) -> f64 {
    let r = cells as f64 / area;
    let left = (1.0 - r) / 2.0;
    let right = left + r;
    let n = (cells / 2) as f64;
    (left + k as f64 * ((right - left) / n)) * 32.0
}

/// The packed rows of a picture: `text` rows, then each reference's rows,
/// then the target's (picture.zig:135).
#[derive(Clone, Debug)]
pub struct Layout<'a> {
    pub text: usize,
    pub references: &'a [Grid],
    pub target: Grid,
}

impl Layout<'_> {
    /// # Errors
    /// A grid's refusal or an overflow.
    pub fn reference_rows(&self) -> Result<usize, Error> {
        let mut n: usize = 0;
        for g in self.references {
            n = geometry::sum(&[n, grid_rows(*g)?])?;
        }
        Ok(n)
    }

    /// # Errors
    /// A grid's refusal or an overflow.
    pub fn rows(&self) -> Result<usize, Error> {
        Ok(geometry::sum(&[
            self.text,
            self.reference_rows()?,
            grid_rows(self.target)?,
        ])?)
    }
}

/// Each row's (t, h, w): text i at (i, 0, 0), reference k at t = text + k,
/// the target after the references (picture.zig:152).
///
/// # Errors
/// A grid's refusal or an overflow.
pub fn positions(l: &Layout<'_>) -> Result<Vec<[f32; 3]>, Error> {
    let mut out = vec![[0f32; 3]; l.rows()?];
    for (i, p) in out[..l.text].iter_mut().enumerate() {
        *p = [i as f32, 0.0, 0.0];
    }
    let mut at = l.text;
    for (k, g) in l.references.iter().enumerate() {
        at = block(&mut out, at, *g, l.text + k);
    }
    let _ = block(&mut out, at, l.target, l.text + l.references.len());
    Ok(out)
}

/// One block's positions written at `from`, its t `t`; the next index
/// (picture.zig:162).
fn block(out: &mut [[f32; 3]], from: usize, g: Grid, t: usize) -> usize {
    let area = ((g.rows * g.columns) as f64).sqrt();
    let mut at = from;
    for r in 0..g.rows / 2 {
        for c in 0..g.columns / 2 {
            out[at] = [
                t as f32,
                axis(g.rows, area, r) as f32,
                axis(g.columns, area, c) as f32,
            ];
            at += 1;
        }
    }
    at
}

/// A row's cosines and sines (picture.zig:173).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rotary {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

/// Per row, the cosines and sines of 48 angles (position times
/// `rope.inv_freq`), each laid twice over 96 dims (picture.zig:172).
///
/// # Errors
/// [`Error::H3BadRotary`] for a frequency count other than 16, or an
/// overflow.
pub fn rotary(p: &[[f32; 3]], inv_freq: &[f32]) -> Result<Rotary, Error> {
    if inv_freq.len() != AXIS_FREQS {
        return Err(Error::H3BadRotary);
    }
    let n = geometry::product(&[p.len(), ROTATED])?;
    let mut cos = vec![0f32; n];
    let mut sin = vec![0f32; n];
    for (i, row) in p.iter().enumerate() {
        for (ax, value) in row.iter().enumerate() {
            for (j, f) in inv_freq.iter().enumerate() {
                let angle = value * f;
                let at = i * ROTATED + ax * AXIS_FREQS + j;
                cos[at] = angle.cos();
                sin[at] = angle.sin();
                cos[at + ANGLES] = cos[at];
                sin[at + ANGLES] = sin[at];
            }
        }
    }
    Ok(Rotary { cos, sin })
}

/// A latent [24, rows, columns] (channel-major) as rows of 96: patches
/// row-major, each channel's 2 x 2 in order (picture.zig:189).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for mismatched lengths, or a grid refusal.
pub fn patchify(latent: &[f32], g: Grid, out: &mut [f32]) -> Result<(), Error> {
    let n = grid_rows(g)?;
    if latent.len() != n * ROW_WIDTH || out.len() != latent.len() {
        return Err(Error::H3BadLatentLength);
    }
    let plane = g.rows * g.columns;
    for pr in 0..g.rows / 2 {
        for pc in 0..g.columns / 2 {
            for c in 0..CHANNELS {
                for dy in 0..2 {
                    for dx in 0..2 {
                        out[(pr * (g.columns / 2) + pc) * ROW_WIDTH + c * 4 + dy * 2 + dx] =
                            latent[c * plane + (2 * pr + dy) * g.columns + 2 * pc + dx];
                    }
                }
            }
        }
    }
    Ok(())
}

/// [`patchify`]'s inverse (picture.zig:199).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for mismatched lengths, or a grid refusal.
pub fn unpatchify(rows: &[f32], g: Grid, out: &mut [f32]) -> Result<(), Error> {
    let n = grid_rows(g)?;
    if rows.len() != n * ROW_WIDTH || out.len() != rows.len() {
        return Err(Error::H3BadLatentLength);
    }
    let plane = g.rows * g.columns;
    for pr in 0..g.rows / 2 {
        for pc in 0..g.columns / 2 {
            for c in 0..CHANNELS {
                for dy in 0..2 {
                    for dx in 0..2 {
                        out[c * plane + (2 * pr + dy) * g.columns + 2 * pc + dx] =
                            rows[(pr * (g.columns / 2) + pc) * ROW_WIDTH + c * 4 + dy * 2 + dx];
                    }
                }
            }
        }
    }
    Ok(())
}

/// A dense forward's tile map: the prefix's rows (text and references) in
/// tiles of up to 64, then the target's (picture.zig:210).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tiles {
    pub slot: Vec<i32>,
    pub sizes: Vec<i32>,
    pub prefix: usize,
    pub target: usize,
}

/// The tile map of `prefix_rows` then `target_rows` (picture.zig:212).
///
/// # Errors
/// [`Error::H3EmptyMedia`] for no rows, [`Error::H3BadTiles`] past the tile
/// count, or an overflow.
pub fn tiles(prefix_rows: usize, target_rows: usize) -> Result<Tiles, Error> {
    if prefix_rows == 0 || target_rows == 0 {
        return Err(Error::H3EmptyMedia);
    }
    let rows = geometry::sum(&[prefix_rows, target_rows])?;
    let prefix = prefix_rows.div_ceil(geometry::TILE_ROWS);
    let target = target_rows.div_ceil(geometry::TILE_ROWS);
    if geometry::sum(&[prefix, target])? > geometry::TILE_MAX {
        return Err(Error::H3BadTiles);
    }
    let mut slot = vec![0i32; rows];
    let mut sizes = vec![0i32; prefix + target];
    for (r, s) in slot[..prefix_rows].iter_mut().enumerate() {
        *s = r as i32;
    }
    for (r, s) in slot[prefix_rows..].iter_mut().enumerate() {
        *s = (prefix * geometry::TILE_ROWS + r) as i32;
    }
    for (t, s) in sizes[..prefix].iter_mut().enumerate() {
        *s = geometry::TILE_ROWS.min(prefix_rows - t * geometry::TILE_ROWS) as i32;
    }
    for (t, s) in sizes[prefix..].iter_mut().enumerate() {
        *s = geometry::TILE_ROWS.min(target_rows - t * geometry::TILE_ROWS) as i32;
    }
    Ok(Tiles {
        slot,
        sizes,
        prefix,
        target,
    })
}

/// One required object field, else the picture-model refusal
/// (picture.zig:227).
fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value, Error> {
    o.get(key).ok_or(Error::H3NotPictureModel)
}

/// A MiniMax-H3-Image folder's `model_index.json`: class and partition
/// checked; the step heads' file returned (picture.zig:232).
///
/// # Errors
/// [`Error::H3NotPictureModel`] for another pipeline, partition or heads path.
pub fn check_index(json: &str) -> Result<String, Error> {
    let doc: Value = serde_json::from_str(json).map_err(|_| Error::H3NotPictureModel)?;
    let o = doc.as_object().ok_or(Error::H3NotPictureModel)?;
    if field(o, "_class_name")?.as_str() != Some("MiniMaxH3ImagePipeline") {
        return Err(Error::H3NotPictureModel);
    }
    let ext = field(o, "_minimax_h3")?
        .as_object()
        .ok_or(Error::H3NotPictureModel)?;
    if ext.get("partition").and_then(Value::as_str) != Some("image") {
        return Err(Error::H3NotPictureModel);
    }
    let heads = field(ext, "pdd_fused_heads")?
        .as_str()
        .ok_or(Error::H3NotPictureModel)?;
    if heads.is_empty() || heads.contains("..") || heads.starts_with('/') {
        return Err(Error::H3NotPictureModel);
    }
    Ok(heads.to_owned())
}

/// `transformer/config.json`: audio off, one-frame 2 x 2 patches of 24
/// channels, 16 rotary frequencies an axis (picture.zig:248).
///
/// # Errors
/// [`Error::H3NotPictureModel`] for a malformed document,
/// [`Error::H3PictureHasAudio`] with audio on, [`Error::H3UnsupportedPictureModel`]
/// for another geometry.
pub fn check_transformer(json: &str) -> Result<(), Error> {
    let doc: Value = serde_json::from_str(json).map_err(|_| Error::H3NotPictureModel)?;
    let o = doc.as_object().ok_or(Error::H3NotPictureModel)?;
    match field(o, "audio_enabled")?.as_bool() {
        Some(false) => {}
        Some(true) => return Err(Error::H3PictureHasAudio),
        None => return Err(Error::H3PictureHasAudio),
    }
    for (key, want) in [
        ("latents_dim", CHANNELS),
        ("rope_inv_freq_len", AXIS_FREQS),
        ("attention_head_dim", 128),
    ] {
        if field(o, key)?.as_i64() != Some(want as i64) {
            return Err(Error::H3UnsupportedPictureModel);
        }
    }
    let patch = field(o, "patch_size")?
        .as_array()
        .ok_or(Error::H3UnsupportedPictureModel)?;
    if patch.len() != 3 {
        return Err(Error::H3UnsupportedPictureModel);
    }
    for (v, want) in patch.iter().zip([1i64, 2, 2]) {
        if v.as_i64() != Some(want) {
            return Err(Error::H3UnsupportedPictureModel);
        }
    }
    Ok(())
}

/// The shard count of `transformer/model.safetensors.index.json`: every file
/// named model-NNNNN-of-COUNT (picture.zig:265).
///
/// # Errors
/// [`Error::H3BadShardIndex`] for a missing or mixed weight map.
pub fn shard_count(json: &str) -> Result<usize, Error> {
    let doc: Value = serde_json::from_str(json).map_err(|_| Error::H3BadShardIndex)?;
    let o = doc.as_object().ok_or(Error::H3BadShardIndex)?;
    let map = o
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or(Error::H3BadShardIndex)?;
    if map.is_empty() {
        return Err(Error::H3BadShardIndex);
    }
    let mut count: Option<usize> = None;
    for v in map.values() {
        let name = v.as_str().ok_or(Error::H3BadShardIndex)?;
        let of = name.find("-of-").ok_or(Error::H3BadShardIndex)?;
        if !name.starts_with("model-") || !name.ends_with(".safetensors") {
            return Err(Error::H3BadShardIndex);
        }
        let n: usize = name[of + 4..name.len() - ".safetensors".len()]
            .parse()
            .map_err(|_| Error::H3BadShardIndex)?;
        if n == 0 || (count.is_some() && count != Some(n)) {
            return Err(Error::H3BadShardIndex);
        }
        count = Some(n);
    }
    count.ok_or(Error::H3BadShardIndex)
}

/// Ours against a reference in f64: cosine, relative error, and the worst
/// row's relative error (picture.zig:284).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Distance {
    pub cosine: f64,
    pub relative: f64,
    pub worst_row: f64,
}

/// The distance of `ours` from `theirs`, `width` values a row
/// (picture.zig:286).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for mismatched lengths or a bad width.
pub fn distance(ours: &[f32], theirs: &[f32], width: usize) -> Result<Distance, Error> {
    if ours.len() != theirs.len() || width == 0 || ours.len() % width != 0 || ours.is_empty() {
        return Err(Error::H3BadLatentLength);
    }
    let mut dot: f64 = 0.0;
    let mut aa: f64 = 0.0;
    let mut bb: f64 = 0.0;
    let mut dd: f64 = 0.0;
    let mut worst: f64 = 0.0;
    let mut row: usize = 0;
    while row < ours.len() {
        let mut rd: f64 = 0.0;
        let mut rb: f64 = 0.0;
        for (x, y) in ours[row..][..width].iter().zip(&theirs[row..][..width]) {
            let (x, y) = (f64::from(*x), f64::from(*y));
            dot += x * y;
            aa += x * x;
            bb += y * y;
            rd += (x - y) * (x - y);
            rb += y * y;
        }
        dd += rd;
        worst = worst.max((rd / rb.max(1e-30)).sqrt());
        row += width;
    }
    Ok(Distance {
        cosine: dot / (aa * bb).max(1e-300).sqrt(),
        relative: (dd / bb.max(1e-300)).sqrt(),
        worst_row: worst,
    })
}

/// The gates of the reference comparison, fixed before any run
/// (picture.zig:311).
pub mod gates {
    /// Teacher-forced: each step's target velocity on the reference's own
    /// input rows.
    pub const STEP_COSINE: f64 = 0.999;
    pub const STEP_RELATIVE: f64 = 0.03;
    /// Free-running: our final latent rows after our own six steps.
    pub const LATENT_COSINE: f64 = 0.99;
    /// The rotary table's bf16 values may differ from the reference's by at
    /// most this many ULPs.
    pub const ROTARY_ULPS: u32 = 1;
}

/// Whether a teacher-forced step clears the gates (picture.zig:321).
#[must_use]
pub fn step_passes(d: Distance) -> bool {
    d.cosine >= gates::STEP_COSINE && d.relative <= gates::STEP_RELATIVE
}

/// How many bf16 ULPs apart two bf16 values are (sign-magnitude ordered), the
/// way the rotary gate counts them (picture.zig:326).
#[must_use]
pub fn ulps(a: u16, b: u16) -> u32 {
    fn key(v: u16) -> i32 {
        if v & 0x8000 != 0 {
            -i32::from(v & 0x7fff)
        } else {
            i32::from(v)
        }
    }
    key(a).abs_diff(key(b))
}

/// A float32 table's values rounded to bf16, as the heads kernel rounds them
/// (picture.zig:336).
#[must_use]
pub fn bf16(v: f32) -> u16 {
    tensorfold_core::bf16_round::bits(v)
}

/// A text-to-image run's starting target rows: the seed's first draw over the
/// latent [24, rows, columns], patchified (picture.zig:341).
///
/// # Errors
/// A grid refusal or an overflow.
pub fn start_rows(
    g: Grid,
    seed: u64,
    draw: &mut dyn FnMut(u64, &mut [f32]),
) -> Result<Vec<f32>, Error> {
    let n = geometry::product(&[grid_rows(g)?, ROW_WIDTH])?;
    let mut latent = vec![0f32; n];
    draw(seed, &mut latent);
    let mut rows = vec![0f32; n];
    patchify(&latent, g, &mut rows)?;
    Ok(rows)
}

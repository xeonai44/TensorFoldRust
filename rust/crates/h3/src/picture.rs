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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry as g;

    fn expect_canvas(w: usize, h: usize, area: u64, cw: usize, ch: usize) {
        let c = canvas(w, h, area).unwrap();
        assert_eq!(Size { width: cw, height: ch }, c);
    }

    /// Mirrors `picture_test.zig:16  test "picture canvas: small sizes grow to the area at their ratio, others snap to 32"`.
    #[test]
    fn picture_canvas_small_sizes_grow_to_the_area_at_their_ratio_others_snap_to_32() {
        let area = DEFAULT_MIN_AREA;
        expect_canvas(1024, 1024, area, 2048, 2048);
        expect_canvas(1280, 720, area, 2720, 1536);
        expect_canvas(720, 1280, area, 1536, 2720);
        expect_canvas(1024, 768, area, 2368, 1760);
        expect_canvas(1536, 1024, area, 2496, 1664);
        expect_canvas(2100, 900, area, 3136, 1344);
        expect_canvas(4736, 3552, area, 4736, 3552);
        expect_canvas(4096, 4096, area, 4096, 4096);
        expect_canvas(4000, 3000, area, 4000, 3008);
        expect_canvas(1024, 1024, MIN_AREA_FLOOR, 1024, 1024);
        expect_canvas(1000, 1000, MIN_AREA_FLOOR, 992, 992);
        expect_canvas(1, 1, MIN_AREA_FLOOR, 32, 32);
        assert_eq!(
            Err(Error::H3BadMinArea),
            canvas(1024, 1024, MIN_AREA_FLOOR - 1)
        );
        assert_eq!(
            Err(Error::H3BadMinArea),
            canvas(1024, 1024, MIN_AREA_CEILING + 1)
        );
        assert_eq!(Err(Error::H3BadPictureSize), canvas(0, 1024, area));
    }

    /// Mirrors `picture_test.zig:37  test "picture canvas: sides round half to even, as Python's round"`.
    #[test]
    fn picture_canvas_sides_round_half_to_even() {
        assert_eq!(2.0, round_even(2.5));
        assert_eq!(4.0, round_even(3.5));
        assert_eq!(3.0, round_even(2.5000001));
        assert_eq!(2.0, round_even(2.4999999));
        expect_canvas(1040, 1072, MIN_AREA_FLOOR, 1024, 1088);
    }

    const PDD_JSON: &str =
        r#"{"num_inference_steps": 4, "sigmas": [1.0, 0.9675236940383911, 0.3, 0.125, 0.0]}"#;

    /// Mirrors `picture_test.zig:50  test "picture pdd: sigmas through float32 timesteps, t + sigma exactly 1, float32 deltas"`.
    #[test]
    fn picture_pdd_sigmas_through_float32_timesteps_and_deltas() {
        let s = pdd(PDD_JSON).unwrap();
        assert_eq!(4, s.steps());
        assert_eq!(5, s.sigmas.len());
        assert_eq!(1.0, s.sigmas[0]);
        assert_eq!(0.0, s.timesteps[0]);
        assert_eq!(0.0, s.sigmas[4]);
        for (t, sg) in s.timesteps.iter().zip(&s.sigmas[..4]) {
            assert_eq!(1.0, t + sg);
        }
        assert_eq!(1.0f32 - (0.7f64 as f32), s.sigmas[2]);
        let u: f32 = (1.0 - 0.9675236940383911) as f32;
        assert_eq!(1.0 - u, s.sigmas[1]);
        assert_eq!(1.0 - s.sigmas[1], s.timesteps[1]);
        for (k, d) in s.deltas.iter().enumerate() {
            assert_eq!(s.sigmas[k] - s.sigmas[k + 1], *d);
        }
    }

    /// Mirrors `picture_test.zig:69  test "picture pdd: a config other than steps + 1 sigmas falling strictly from 1 to 0 is refused"`.
    #[test]
    fn picture_pdd_refuses_configs_other_than_steps_plus_one_sigmas_falling_from_1_to_0() {
        assert_eq!(
            Err(Error::H3PddSigmaCount),
            pdd(r#"{"num_inference_steps": 3, "sigmas": [1.0, 0.5, 0.0]}"#)
        );
        assert_eq!(
            Err(Error::H3PddEnds),
            pdd(r#"{"num_inference_steps": 2, "sigmas": [0.9, 0.5, 0.0]}"#)
        );
        assert_eq!(
            Err(Error::H3PddEnds),
            pdd(r#"{"num_inference_steps": 2, "sigmas": [1.0, 0.5, 0.1]}"#)
        );
        assert_eq!(
            Err(Error::H3PddNotFalling),
            pdd(r#"{"num_inference_steps": 3, "sigmas": [1.0, 0.5, 0.5, 0.0]}"#)
        );
        assert_eq!(
            Err(Error::H3PddNotFalling),
            pdd(r#"{"num_inference_steps": 3, "sigmas": [1.0, 0.4, 0.6, 0.0]}"#)
        );
        assert_eq!(
            Err(Error::H3BadPdd),
            pdd(r#"{"num_inference_steps": 0, "sigmas": [1.0]}"#)
        );
        assert_eq!(
            Err(Error::H3BadPdd),
            pdd(r#"{"num_inference_steps": 2.0, "sigmas": [1.0, 0.5, 0.0]}"#)
        );
        assert_eq!(
            Err(Error::H3BadPdd),
            pdd(r#"{"sigmas": [1.0, 0.5, 0.0]}"#)
        );
        assert_eq!(Err(Error::H3BadPdd), pdd("[1.0, 0.0]"));
        assert_eq!(
            Err(Error::H3BadPdd),
            pdd(r#"{"num_inference_steps": 1, "sigmas": [1.0, "0"]}"#)
        );
    }

    /// Mirrors `picture_test.zig:85  test "picture euler: the plain form, x + delta * v, not the clip tool's ratio form"`.
    #[test]
    fn picture_euler_is_the_plain_form() {
        let mut x = [1f32, -2.0, 0.5];
        euler(&mut x, &[2.0, 4.0, -1.0], 0.25);
        assert_eq!([1.5f32, -1.0, 0.25], x);
    }

    /// Mirrors `picture_test.zig:91  test "picture positions: text on t, each block centred on 16 by its own area"`.
    #[test]
    fn picture_positions_text_on_t_each_block_centred_on_16_by_its_own_area() {
        let refs = [Grid {
            rows: 64,
            columns: 64,
        }];
        let l = Layout {
            text: 3,
            references: &refs,
            target: Grid {
                rows: 128,
                columns: 128,
            },
        };
        assert_eq!(3 + 32 * 32 + 64 * 64, l.rows().unwrap());
        let pos = positions(&l).unwrap();
        for (i, p) in pos[..3].iter().enumerate() {
            assert_eq!([i as f32, 0.0, 0.0], *p);
        }
        assert_eq!([3f32, 0.0, 0.0], pos[3]);
        assert_eq!([3f32, 0.0, 1.0], pos[4]);
        assert_eq!([3f32, 31.0, 31.0], pos[3 + 32 * 32 - 1]);
        let t0 = 3 + 32 * 32;
        assert_eq!([4f32, 0.0, 0.0], pos[t0]);
        assert_eq!([4f32, 0.0, 0.5], pos[t0 + 1]);
        assert_eq!([4f32, 0.5, 0.0], pos[t0 + 64]);
        assert_eq!([4f32, 31.5, 31.5], pos[pos.len() - 1]);
    }

    /// Mirrors `picture_test.zig:112  test "picture positions: a wide block's long axis passes [0, 32), its short one stays inside"`.
    #[test]
    fn picture_positions_wide_block_long_axis_passes_0_32_short_axis_stays_inside() {
        let l = Layout {
            text: 0,
            references: &[],
            target: Grid {
                rows: 222,
                columns: 296,
            },
        };
        let pos = positions(&l).unwrap();
        assert_eq!(111 * 148, pos.len());
        let area = (222.0f64 * 296.0).sqrt();
        let h0 = ((1.0 - 222.0 / area) / 2.0 * 32.0) as f32;
        let w0 = ((1.0 - 296.0 / area) / 2.0 * 32.0) as f32;
        assert_eq!([0f32, h0, w0], pos[0]);
        assert!(h0 > 2.14 && h0 < 2.15);
        assert!(w0 < -2.47 && w0 > -2.48);
        let last = pos[pos.len() - 1];
        assert!(last[1] < 32.0 - h0 && last[1] > 29.0);
        assert!(last[2] > 32.0 && last[2] < 32.0 - w0);
    }

    /// Mirrors `picture_test.zig:130  test "picture layout: odd or empty grids are refused"`.
    #[test]
    fn picture_layout_refuses_odd_or_empty_grids() {
        assert_eq!(
            Err(Error::H3BadPictureGrid),
            grid_rows(Grid {
                rows: 63,
                columns: 64
            })
        );
        assert_eq!(
            Err(Error::H3BadPictureGrid),
            grid_rows(Grid {
                rows: 64,
                columns: 0
            })
        );
        assert_eq!(
            Grid {
                rows: 222,
                columns: 296
            },
            grid_of(Size {
                width: 4736,
                height: 3552
            })
            .unwrap()
        );
        assert_eq!(
            Err(Error::H3BadPictureSize),
            grid_of(Size {
                width: 4736,
                height: 3550
            })
        );
    }

    /// Mirrors `picture_test.zig:137  test "picture rotary: 48 angles a row from rope.inv_freq, each laid twice over the 96 rotated dims"`.
    #[test]
    fn picture_rotary_48_angles_a_row_each_laid_twice_over_96_dims() {
        let mut freq = [0f32; 16];
        for (j, f) in freq.iter_mut().enumerate() {
            *f = 1.0 / (j + 1) as f32;
        }
        let pos = [[7f32, 0.0, 0.0], [9.0, 2.5, -1.25]];
        let r = rotary(&pos, &freq).unwrap();
        assert_eq!(2 * 96, r.cos.len());
        for (i, row) in pos.iter().enumerate() {
            for (ax, value) in row.iter().enumerate() {
                for (j, f) in freq.iter().enumerate() {
                    let at = i * 96 + ax * 16 + j;
                    let angle = *value * *f;
                    assert_eq!(angle.cos(), r.cos[at]);
                    assert_eq!(angle.sin(), r.sin[at]);
                    assert_eq!(r.cos[at], r.cos[at + 48]);
                    assert_eq!(r.sin[at], r.sin[at + 48]);
                }
            }
        }
        for c in 16..48 {
            assert_eq!(1.0f32, r.cos[c]);
            assert_eq!(0.0f32, r.sin[c]);
        }
        assert_eq!(Err(Error::H3BadRotary), rotary(&pos, &freq[..15]));
    }

    /// Mirrors `picture_test.zig:161  test "picture rows: channel-major 2 x 2 patches in row-major order, and back"`.
    #[test]
    fn picture_rows_patchify_and_unpatchify_round_trip() {
        let grid = Grid {
            rows: 4,
            columns: 6,
        };
        let n = 24 * 4 * 6;
        let latent: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let mut rows = vec![0f32; n];
        patchify(&latent, grid, &mut rows).unwrap();
        let plane = 4 * 6;
        assert_eq!(latent[5 * plane + 3 * 6 + 2], rows[4 * 96 + 5 * 4 + 2]);
        assert_eq!(latent[0], rows[0]);
        assert_eq!(latent[1], rows[1]);
        assert_eq!(latent[6], rows[2]);
        assert_eq!(latent[plane], rows[4]);
        let mut back = vec![0f32; n];
        unpatchify(&rows, grid, &mut back).unwrap();
        assert_eq!(latent, back);
        assert_eq!(
            Err(Error::H3BadLatentLength),
            patchify(&latent[1..], grid, &mut rows[1..])
        );
    }

    /// Mirrors `picture_test.zig:183  test "picture tiles: prefix then target in tiles of up to 64, admitted by the case reader's counts"`.
    #[test]
    fn picture_tiles_prefix_then_target_in_tiles_of_up_to_64() {
        let t = tiles(65, 130).unwrap();
        assert_eq!(2, t.prefix);
        assert_eq!(3, t.target);
        assert_eq!(&[64, 1, 64, 64, 2], t.sizes.as_slice());
        assert_eq!(64, t.slot[64]);
        assert_eq!(128, t.slot[65]);
        assert_eq!(4 * 64 + 1, t.slot[194]);
        let r = g::counts_for(&[2, 3, 3, 60, 0, 130, 5], false).unwrap();
        assert_eq!(195, r.rows);
        assert_eq!(Err(Error::H3EmptyMedia), tiles(0, 1));
    }

    /// Mirrors `picture_test.zig:199  test "picture model folder: the image pipeline and partition, its heads file, an audio-free transformer"`.
    #[test]
    fn picture_model_folder_image_pipeline_partition_heads_and_audio_free_transformer() {
        let index = r#"{"_class_name": "MiniMaxH3ImagePipeline", "_minimax_h3": {"partition": "image", "pdd_fused_heads": "pdd_fused_heads.safetensors", "tasks": ["t2i", "edit"]}}"#;
        assert_eq!("pdd_fused_heads.safetensors", check_index(index).unwrap());
        assert_eq!(
            Err(Error::H3NotPictureModel),
            check_index(
                r#"{"_class_name": "MiniMaxH3Pipeline", "_minimax_h3": {"partition": "image", "pdd_fused_heads": "h.safetensors"}}"#
            )
        );
        assert_eq!(
            Err(Error::H3NotPictureModel),
            check_index(
                r#"{"_class_name": "MiniMaxH3ImagePipeline", "_minimax_h3": {"partition": "video", "pdd_fused_heads": "h.safetensors"}}"#
            )
        );
        assert_eq!(
            Err(Error::H3NotPictureModel),
            check_index(
                r#"{"_class_name": "MiniMaxH3ImagePipeline", "_minimax_h3": {"partition": "image", "pdd_fused_heads": "../h.safetensors"}}"#
            )
        );
        assert_eq!(
            Err(Error::H3NotPictureModel),
            check_index(
                r#"{"_class_name": "MiniMaxH3ImagePipeline", "_minimax_h3": {"partition": "image"}}"#
            )
        );
        let config = r#"{"latents_dim": 24, "patch_size": [1, 2, 2], "rope_inv_freq_len": 16, "attention_head_dim": 128, "audio_enabled": false}"#;
        check_transformer(config).unwrap();
        assert_eq!(
            Err(Error::H3PictureHasAudio),
            check_transformer(
                r#"{"latents_dim": 24, "patch_size": [1, 2, 2], "rope_inv_freq_len": 16, "attention_head_dim": 128, "audio_enabled": true}"#
            )
        );
        assert_eq!(
            Err(Error::H3UnsupportedPictureModel),
            check_transformer(
                r#"{"latents_dim": 24, "patch_size": [1, 1, 2], "rope_inv_freq_len": 16, "attention_head_dim": 128, "audio_enabled": false}"#
            )
        );
        assert_eq!(
            Err(Error::H3UnsupportedPictureModel),
            check_transformer(
                r#"{"latents_dim": 32, "patch_size": [1, 2, 2], "rope_inv_freq_len": 16, "attention_head_dim": 128, "audio_enabled": false}"#
            )
        );
    }

    /// Mirrors `picture_test.zig:220  test "picture shard count from the transformer's index"`.
    #[test]
    fn picture_shard_count_from_the_transformers_index() {
        assert_eq!(
            12,
            shard_count(
                r#"{"weight_map": {"a": "model-00001-of-00012.safetensors", "b": "model-00012-of-00012.safetensors"}}"#
            )
            .unwrap()
        );
        assert_eq!(
            Err(Error::H3BadShardIndex),
            shard_count(
                r#"{"weight_map": {"a": "model-00001-of-00012.safetensors", "b": "model-00001-of-00011.safetensors"}}"#
            )
        );
        assert_eq!(
            Err(Error::H3BadShardIndex),
            shard_count(r#"{"weight_map": {"a": "diffusion-00001-of-00002.safetensors"}}"#)
        );
        assert_eq!(
            Err(Error::H3BadShardIndex),
            shard_count(r#"{"weight_map": {}}"#)
        );
    }

    /// Mirrors `picture_test.zig:230  test "picture distance and gates: cosine, relative error, worst row; bf16 ULPs across zero"`.
    #[test]
    fn picture_distance_and_gates_cosine_relative_error_worst_row_bf16_ulps() {
        let d = distance(&[1.0, 0.0, 0.0, 2.0], &[1.0, 0.0, 0.0, 2.0], 2).unwrap();
        assert_eq!(1.0, d.cosine);
        assert_eq!(0.0, d.relative);
        let e = distance(&[1.0, 0.0, 0.0, 3.0], &[1.0, 0.0, 0.0, 2.0], 2).unwrap();
        assert_eq!(0.5, e.worst_row);
        assert!(!step_passes(e));
        assert!(step_passes(d));
        assert_eq!(
            Err(Error::H3BadLatentLength),
            distance(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], 2)
        );
        assert_eq!(0, ulps(0x3f80, 0x3f80));
        assert_eq!(1, ulps(0x3f80, 0x3f81));
        assert_eq!(2, ulps(0x0001, 0x8001));
        assert_eq!(0x3f80, bf16(1.0));
    }

    /// Mirrors `picture_test.zig:245  test "picture start rows: one draw of the whole channel-major latent, seeded, then patchified"`.
    #[test]
    fn picture_start_rows_one_seeded_draw_patchified() {
        use std::cell::Cell;
        let seen = Cell::new(0u64);
        let len = Cell::new(0usize);
        let mut draw = |seed: u64, out: &mut [f32]| {
            seen.set(seed);
            len.set(out.len());
            for (i, v) in out.iter_mut().enumerate() {
                *v = i as f32;
            }
        };
        let grid = Grid {
            rows: 4,
            columns: 6,
        };
        let rows = start_rows(grid, 42, &mut draw).unwrap();
        assert_eq!(42, seen.get());
        assert_eq!(24 * 4 * 6, len.get());
        assert_eq!(5.0 * 24.0 + 3.0 * 6.0 + 2.0, rows[4 * 96 + 5 * 4 + 2]);
        assert_eq!(
            Err(Error::H3BadPictureGrid),
            start_rows(
                Grid {
                    rows: 3,
                    columns: 6
                },
                0,
                &mut draw
            )
        );
    }
}

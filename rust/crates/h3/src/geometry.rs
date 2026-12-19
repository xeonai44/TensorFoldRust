//! H3's host admission, before shader compilation, buffer allocation or
//! indexing caller data.
//!
//! Port of `zig/src/families/h3/geometry.zig` (263 lines).

use tensorfold_safetensors::{DType, Entry, Header};

/// The largest shader scalar (geometry.zig:5).
pub const SCALAR_MAX: i32 = i32::MAX;
/// Rows one tile holds (geometry.zig:6).
pub const TILE_ROWS: usize = 64;
/// The most tiles a case may declare (geometry.zig:7).
pub const TILE_MAX: usize = 32768;

/// The admission's refusals, upstream's error set by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    H3BufferSizeOverflow,
    H3RowCountOverflow,
    H3BadDimension,
    H3BadCounts,
    H3NegativeCount,
    H3HeldAudioExceedsTotal,
    H3PictureHasAudio,
    H3EmptyMedia,
    H3BadTiles,
    H3BadKeep,
    H3TileCapacity,
    H3BadCheckpointShape,
    H3BadTensorShape,
    H3BadRotary,
    H3BadModulationIndex,
    H3BadTimeIndex,
    H3BadTileSize,
    H3TileSizeMismatch,
    H3BadTileSlot,
    H3DuplicateTileSlot,
    H3BadTilePartition,
    H3StepHeadCount,
    H3BadStep,
    H3BadLatentLength,
    MissingTensor,
    H3BadTensorRange,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::H3BufferSizeOverflow => "H3BufferSizeOverflow",
            Error::H3RowCountOverflow => "H3RowCountOverflow",
            Error::H3BadDimension => "H3BadDimension",
            Error::H3BadCounts => "H3BadCounts",
            Error::H3NegativeCount => "H3NegativeCount",
            Error::H3HeldAudioExceedsTotal => "H3HeldAudioExceedsTotal",
            Error::H3PictureHasAudio => "H3PictureHasAudio",
            Error::H3EmptyMedia => "H3EmptyMedia",
            Error::H3BadTiles => "H3BadTiles",
            Error::H3BadKeep => "H3BadKeep",
            Error::H3TileCapacity => "H3TileCapacity",
            Error::H3BadCheckpointShape => "H3BadCheckpointShape",
            Error::H3BadTensorShape => "H3BadTensorShape",
            Error::H3BadRotary => "H3BadRotary",
            Error::H3BadModulationIndex => "H3BadModulationIndex",
            Error::H3BadTimeIndex => "H3BadTimeIndex",
            Error::H3BadTileSize => "H3BadTileSize",
            Error::H3TileSizeMismatch => "H3TileSizeMismatch",
            Error::H3BadTileSlot => "H3BadTileSlot",
            Error::H3DuplicateTileSlot => "H3DuplicateTileSlot",
            Error::H3BadTilePartition => "H3BadTilePartition",
            Error::H3StepHeadCount => "H3StepHeadCount",
            Error::H3BadStep => "H3BadStep",
            Error::H3BadLatentLength => "H3BadLatentLength",
            Error::MissingTensor => "MissingTensor",
            Error::H3BadTensorRange => "H3BadTensorRange",
        })
    }
}

impl std::error::Error for Error {}

/// A shape's element count, refusing an overflow or a signed-offset overrun
/// (geometry.zig:9).
///
/// # Errors
/// [`Error::H3BufferSizeOverflow`].
pub fn product(values: &[usize]) -> Result<usize, Error> {
    let mut n: usize = 1;
    for v in values {
        n = n
            .checked_mul(*v)
            .ok_or(Error::H3BufferSizeOverflow)?;
    }
    if n > isize::MAX as usize {
        return Err(Error::H3BufferSizeOverflow);
    }
    Ok(n)
}

/// A row count's sum, at most [`SCALAR_MAX`] (geometry.zig:16).
///
/// # Errors
/// [`Error::H3RowCountOverflow`].
pub fn sum(values: &[usize]) -> Result<usize, Error> {
    let mut n: usize = 0;
    for v in values {
        n = n.checked_add(*v).ok_or(Error::H3RowCountOverflow)?;
    }
    if n > SCALAR_MAX as usize {
        return Err(Error::H3RowCountOverflow);
    }
    Ok(n)
}

/// A shader dimension: one to [`SCALAR_MAX`] (geometry.zig:23).
///
/// # Errors
/// [`Error::H3BadDimension`].
pub fn dimension(n: usize) -> Result<(), Error> {
    if n == 0 || n > SCALAR_MAX as usize {
        return Err(Error::H3BadDimension);
    }
    Ok(())
}

/// The row counts a case declares (geometry.zig:27 Rows).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    pub prefix_tiles: usize,
    pub tiles: usize,
    pub keep: usize,
    pub text: usize,
    pub condition: usize,
    pub audio: usize,
    pub held_audio: usize,
    pub video: usize,
    pub rows: usize,
}

/// [`counts_for`] with audio required (geometry.zig:39).
///
/// # Errors
/// As [`counts_for`].
pub fn counts(v: &[i32]) -> Result<Rows, Error> {
    counts_for(v, true)
}

/// The counts of a case with or without audio: a picture's has no audio rows,
/// held or generated (geometry.zig:44).
///
/// # Errors
/// A count list out of shape, a negative count, a held-audio overrun, a
/// picture with audio, empty media, bad tiles, a bad keep or a tile capacity
/// refusal.
pub fn counts_for(v: &[i32], has_audio: bool) -> Result<Rows, Error> {
    if v.len() < 6 || v.len() > 8 {
        return Err(Error::H3BadCounts);
    }
    if v.iter().any(|n| *n < 0) {
        return Err(Error::H3NegativeCount);
    }
    let prefix: usize = v[0] as usize;
    let video_tiles: usize = v[1] as usize;
    let keep: usize = v[2] as usize;
    let text: usize = v[3] as usize;
    let audio: usize = v[4] as usize;
    let video: usize = v[5] as usize;
    let condition: usize = if v.len() >= 7 { v[6] as usize } else { 0 };
    let held: usize = if v.len() == 8 { v[7] as usize } else { 0 };
    if held > audio {
        return Err(Error::H3HeldAudioExceedsTotal);
    }
    if !has_audio && audio != 0 {
        return Err(Error::H3PictureHasAudio);
    }
    if (has_audio && audio == 0) || video == 0 {
        return Err(Error::H3EmptyMedia);
    }
    let tiles = sum(&[prefix, video_tiles])?;
    if prefix == 0 || video_tiles == 0 || tiles > TILE_MAX {
        return Err(Error::H3BadTiles);
    }
    if keep > video_tiles {
        return Err(Error::H3BadKeep);
    }
    let before = sum(&[text, condition, audio])?;
    let rows = sum(&[before, video])?;
    if before < prefix || before > prefix * TILE_ROWS || video < video_tiles || video > video_tiles * TILE_ROWS
    {
        return Err(Error::H3TileCapacity);
    }
    Ok(Rows {
        prefix_tiles: prefix,
        tiles,
        keep,
        text,
        condition,
        audio,
        held_audio: held,
        video,
        rows,
    })
}

/// One admitted case's full geometry (geometry.zig:68 Geometry).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Geometry {
    pub layout: Rows,
    pub hidden: usize,
    pub inner: usize,
    pub heads: usize,
    pub mlp: usize,
    pub video_in: usize,
    pub audio_in: usize,
    pub lines: usize,
    pub rot: usize,
    pub times: usize,
    pub steps: usize,
    /// A picture's case may hold an output head per step (the distilled
    /// heads), else one serves all (geometry.zig:81).
    pub step_heads: bool,
}

impl Geometry {
    /// Every buffer's element count checked (geometry.zig:83).
    ///
    /// # Errors
    /// [`Error::H3BufferSizeOverflow`].
    pub fn buffers(&self, base: bool) -> Result<(), Error> {
        let r = self.layout;
        let slots = r.tiles * TILE_ROWS;
        let products: [&[usize]; 25] = [
            &[r.text, self.hidden, 2],
            &[self.times, 2, self.hidden, 2],
            &[self.hidden, self.video_in, 4],
            &[self.hidden, self.audio_in, 4],
            &[r.rows, self.rot, 4],
            &[self.steps, r.rows, 4],
            &[slots, 4],
            &[r.tiles, 4],
            &[r.rows, 4],
            &[r.rows, self.hidden, 2],
            &[r.rows, self.inner, 2],
            &[r.rows, if base { 3 } else { 1 }, self.inner, 2],
            &[r.rows, 2, self.mlp, 2],
            &[r.rows, self.mlp, 2],
            &[self.heads, slots, 128, 2],
            &[self.heads, r.tiles, 128, 4],
            &[self.heads, r.tiles, r.tiles, 4],
            &[self.heads, r.tiles - r.prefix_tiles, r.prefix_tiles + r.keep, 4],
            &[r.condition.max(1), self.video_in, 4],
            &[r.video, self.video_in, 4],
            &[r.audio, self.audio_in, 4],
            &[3, self.inner, self.hidden, 2],
            &[2, self.mlp, self.hidden, 2],
            &[self.hidden, self.mlp, 2],
            &[6, self.lines, self.hidden, 2],
        ];
        for p in products {
            let _ = product(p)?;
        }
        Ok(())
    }
}

/// A case's header and data region (geometry.zig:105 Case).
pub struct Case<'a> {
    pub names: Header,
    pub data: &'a [u8],
}

impl Case<'_> {
    /// One tensor's header entry (geometry.zig:109).
    ///
    /// # Errors
    /// [`Error::MissingTensor`].
    pub fn entry(&self, name: &str) -> Result<&Entry, Error> {
        self.names.get(name).ok_or(Error::MissingTensor)
    }

    /// One tensor's bytes (geometry.zig:113).
    ///
    /// # Errors
    /// [`Error::MissingTensor`] or [`Error::H3BadTensorRange`].
    pub fn bytes(&self, name: &str) -> Result<&[u8], Error> {
        let e = self.entry(name)?;
        if e.end < e.start || e.end > self.data.len() {
            return Err(Error::H3BadTensorRange);
        }
        Ok(&self.data[e.start..e.end])
    }

    /// One tensor's dtype, rank and shape, and its bytes' exact length
    /// (geometry.zig:119).
    ///
    /// # Errors
    /// [`Error::MissingTensor`], [`Error::H3BadTensorShape`] or
    /// [`Error::H3BadTensorRange`].
    pub fn expect(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<(), Error> {
        let e = self.entry(name)?;
        if e.dtype != dtype || e.shape != shape {
            return Err(Error::H3BadTensorShape);
        }
        let n = product(shape)?;
        if self.bytes(name)?.len() != product(&[n, dtype.size()])? {
            return Err(Error::H3BadTensorRange);
        }
        Ok(())
    }

    /// The `i`th little-endian i32 of a tensor (geometry.zig:127).
    ///
    /// # Errors
    /// [`Error::MissingTensor`] or [`Error::H3BadTensorRange`].
    pub fn int(&self, name: &str, i: usize) -> Result<i32, Error> {
        let b = self.bytes(name)?;
        let at = product(&[i, 4])?;
        if at > b.len() || b.len() - at < 4 {
            return Err(Error::H3BadTensorRange);
        }
        Ok(i32::from_le_bytes(b[at..][..4].try_into().expect("4 bytes")))
    }
}

/// A clip's audio tensors; a picture's case has none of them
/// (geometry.zig:136).
pub const AUDIO_TENSORS: [&str; 7] = [
    "audio_in.weight",
    "audio_in.bias",
    "audio_out.weight",
    "audio_out.bias",
    "audio",
    "audio_velocity",
    "audio_step",
];

/// A rank-2 bf16 matrix with shader-sized dimensions (geometry.zig:138).
fn matrix(e: &Entry) -> Result<(), Error> {
    if e.shape.len() != 2 || e.dtype != DType::BF16 {
        return Err(Error::H3BadCheckpointShape);
    }
    for n in &e.shape[..2] {
        dimension(*n).map_err(|_| Error::H3BadCheckpointShape)?;
    }
    Ok(())
}

/// The case read and admitted: `data` starts after the safetensors header,
/// and the same reader serves the Metal loader and portable fixtures
/// (geometry.zig:144).
///
/// # Errors
/// Every refusal of the module.
pub fn read(
    c: &Case<'_>,
    q: &Entry,
    fc2: &Entry,
    layers: usize,
    base: bool,
) -> Result<Geometry, Error> {
    let e = c.entry("geometry")?;
    if e.shape.len() != 1 || e.dtype != DType::I32 || e.shape[0] < 6 || e.shape[0] > 8 {
        return Err(Error::H3BadCounts);
    }
    c.expect("geometry", DType::I32, &[e.shape[0]])
        .map_err(|_| Error::H3BadCounts)?;
    let mut v = [0i32; 8];
    for (i, n) in v[..e.shape[0]].iter_mut().enumerate() {
        *n = c.int("geometry", i)?;
    }
    // a case without audio's input projection is a picture's: it may carry no
    // audio tensor at all
    let audio = c.names.contains_key("audio_in.weight");
    if !audio {
        for name in AUDIO_TENSORS {
            if c.names.contains_key(name) {
                return Err(Error::H3PictureHasAudio);
            }
        }
    }
    let r = counts_for(&v[..e.shape[0]], audio)?;
    matrix(q)?;
    matrix(fc2)?;
    let divisor: usize = if base { 3 } else { 1 };
    if q.shape[0] % divisor != 0 {
        return Err(Error::H3BadCheckpointShape);
    }
    let inner = q.shape[0] / divisor;
    let hidden = q.shape[1];
    let mlp = fc2.shape[1];
    if layers == 0
        || layers > SCALAR_MAX as usize
        || fc2.shape[0] != hidden
        || inner == 0
        || inner % 256 != 0
        || hidden % 256 != 0
        || mlp % 256 != 0
    {
        return Err(Error::H3BadCheckpointShape);
    }
    let _ = sum(&[inner, inner, inner])?;
    let _ = sum(&[mlp, mlp])?;
    let vi = c.entry("video_in.weight")?;
    let ai = if audio { c.entry("audio_in.weight")? } else { vi };
    let tab = c.entry("tables.0")?;
    let cos = c.entry("cos")?;
    let final_ = c.entry("final")?;
    let adaln = c.entry("adaln")?;
    if vi.shape.len() != 2
        || ai.shape.len() != 2
        || tab.shape.len() != 3
        || cos.shape.len() != 2
        || final_.shape.len() != 2
        || adaln.shape.len() != 2
    {
        return Err(Error::H3BadTensorShape);
    }
    let mut g = Geometry {
        layout: r,
        inner,
        hidden,
        heads: inner / 128,
        mlp,
        video_in: vi.shape[1],
        audio_in: if audio { ai.shape[1] } else { 0 },
        lines: tab.shape[1],
        rot: cos.shape[1],
        times: final_.shape[0],
        steps: adaln.shape[0],
        step_heads: false,
    };
    for n in [
        g.video_in,
        if audio { g.audio_in } else { 1 },
        g.lines,
        g.times,
        g.steps,
    ] {
        dimension(n)?;
    }
    if g.rot == 0 || g.rot > 128 || g.rot % 2 != 0 {
        return Err(Error::H3BadRotary);
    }
    g.buffers(base)?;
    c.expect("text", DType::BF16, &[r.text, hidden])?;
    c.expect("final", DType::BF16, &[g.times, 2 * hidden])?;
    c.expect("final_norm.weight", DType::BF16, &[hidden])?;
    for kind in ["video", "audio"] {
        let width = if kind == "video" {
            g.video_in
        } else {
            g.audio_in
        };
        let n = if kind == "video" { r.video } else { r.audio };
        if width == 0 {
            continue;
        }
        c.expect(&format!("{kind}_in.weight"), DType::F32, &[hidden, width])?;
        c.expect(&format!("{kind}_in.bias"), DType::F32, &[hidden])?;
        if kind == "video" {
            g.step_heads = step_heads(c, audio, g.steps, width, hidden)?;
        } else {
            c.expect(&format!("{kind}_out.weight"), DType::F32, &[width, hidden])?;
            c.expect(&format!("{kind}_out.bias"), DType::F32, &[width])?;
        }
        c.expect(kind, DType::F32, &[n, width])?;
        c.expect(&format!("{kind}_velocity"), DType::F32, &[n, width])?;
        c.expect(&format!("{kind}_step"), DType::F32, &[g.steps, 2])?;
    }
    if r.condition != 0 {
        c.expect("condition", DType::F32, &[r.condition, g.video_in])?;
    }
    c.expect("cos", DType::F32, &[r.rows, g.rot])?;
    c.expect("sin", DType::F32, &[r.rows, g.rot])?;
    c.expect("adaln", DType::I32, &[g.steps, r.rows])?;
    c.expect("times", DType::I32, &[g.steps, r.rows])?;
    c.expect("tile_slot", DType::I32, &[r.rows])?;
    c.expect("tile_sizes", DType::I32, &[r.tiles])?;
    for i in 0..layers {
        c.expect(&format!("tables.{i}"), DType::BF16, &[6, g.lines, hidden])?;
    }
    for i in 0..g.steps * r.rows {
        let line = c.int("adaln", i)?;
        let time = c.int("times", i)?;
        if line < 0 || line as usize >= g.lines {
            return Err(Error::H3BadModulationIndex);
        }
        if time < 0 || time as usize >= g.times {
            return Err(Error::H3BadTimeIndex);
        }
    }
    let mut real: usize = 0;
    for i in 0..r.tiles {
        let size = c.int("tile_sizes", i)?;
        if size < 1 || size > TILE_ROWS as i32 {
            return Err(Error::H3BadTileSize);
        }
        real += size as usize;
    }
    if real != r.rows {
        return Err(Error::H3TileSizeMismatch);
    }
    let mut seen = vec![false; r.tiles * TILE_ROWS];
    for row in 0..r.rows {
        let slot = c.int("tile_slot", row)?;
        if slot < 0 || slot as usize >= r.tiles * TILE_ROWS {
            return Err(Error::H3BadTileSlot);
        }
        let at = slot as usize;
        if seen[at] {
            return Err(Error::H3DuplicateTileSlot);
        }
        seen[at] = true;
        let tile = at / TILE_ROWS;
        if at % TILE_ROWS >= c.int("tile_sizes", tile)? as usize {
            return Err(Error::H3BadTileSlot);
        }
        if (row < r.text + r.condition + r.audio) != (tile < r.prefix_tiles) {
            return Err(Error::H3BadTilePartition);
        }
    }
    Ok(g)
}

/// True when the video output head is one per step, allowed in a picture's
/// case only (geometry.zig:233).
///
/// # Errors
/// A shape refusal or [`Error::H3StepHeadCount`].
pub fn step_heads(
    c: &Case<'_>,
    audio: bool,
    steps: usize,
    width: usize,
    hidden: usize,
) -> Result<bool, Error> {
    let w = c.entry("video_out.weight")?;
    // a clip's case is read exactly as before: one head
    if w.shape.len() == 3 && !audio {
        if w.shape[0] != steps {
            return Err(Error::H3StepHeadCount);
        }
        c.expect("video_out.weight", DType::F32, &[steps, width, hidden])?;
        c.expect("video_out.bias", DType::F32, &[steps, width])?;
        return Ok(true);
    }
    c.expect("video_out.weight", DType::F32, &[width, hidden])?;
    c.expect("video_out.bias", DType::F32, &[width])?;
    Ok(false)
}

/// Byte offsets of step `step`'s output head and bias; with a head per step,
/// a run of another length is refused (geometry.zig:248).
///
/// # Errors
/// [`Error::H3StepHeadCount`] or [`Error::H3BadStep`].
pub fn head_offsets(
    heads: usize,
    step: usize,
    steps: usize,
    width: usize,
    hidden: usize,
) -> Result<[usize; 2], Error> {
    if heads == 0 {
        return Ok([0, 0]);
    }
    if steps != heads {
        return Err(Error::H3StepHeadCount);
    }
    if step >= steps {
        return Err(Error::H3BadStep);
    }
    Ok([
        product(&[step, width, hidden, 4])?,
        product(&[step, width, 4])?,
    ])
}

/// The forward's step and latent lengths checked (geometry.zig:255).
///
/// # Errors
/// [`Error::H3BadStep`] or [`Error::H3BadLatentLength`].
#[allow(clippy::too_many_arguments)]
pub fn forward(
    rows: usize,
    video_n: usize,
    audio_n: usize,
    adaln_n: usize,
    times_n: usize,
    step: usize,
    video: usize,
    audio: usize,
    vv: usize,
    av: usize,
) -> Result<(), Error> {
    if rows == 0 || adaln_n % rows != 0 || times_n != adaln_n || step >= adaln_n / rows {
        return Err(Error::H3BadStep);
    }
    if video != video_n || vv != video_n || audio != audio_n || av != audio_n {
        return Err(Error::H3BadLatentLength);
    }
    Ok(())
}

/// A run's first step below the step count (geometry.zig:261).
///
/// # Errors
/// [`Error::H3BadStep`].
pub fn step_range(from: usize, steps: usize) -> Result<(), Error> {
    if from >= steps {
        return Err(Error::H3BadStep);
    }
    Ok(())
}

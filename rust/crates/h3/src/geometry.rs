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

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_safetensors::{DType, Entry, Header};

    struct Fixture {
        names: Header,
        data: Vec<u8>,
        q: Entry,
        fc2: Entry,
        layers: usize,
        base: bool,
    }

    fn weight(shape: &[usize]) -> Entry {
        Entry {
            dtype: DType::BF16,
            shape: shape.to_vec(),
            start: 0,
            end: 0,
        }
    }

    impl Fixture {
        fn add(&mut self, name: &str, dtype: DType, shape: &[usize]) {
            let mut e = weight(shape);
            e.dtype = dtype;
            e.start = self.data.len();
            let mut n = dtype.size();
            for v in shape {
                n *= *v;
            }
            self.data.resize(self.data.len() + n, 0);
            e.end = self.data.len();
            self.names.insert(name.to_owned(), e);
        }

        fn set(&mut self, name: &str, i: usize, v: i32) {
            let e = self.names.get(name).unwrap();
            let at = e.start + i * 4;
            self.data[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }

        fn read(&self) -> Result<Geometry, Error> {
            let case = Case {
                names: self.names.clone(),
                data: &self.data,
            };
            read(&case, &self.q, &self.fc2, self.layers, self.base)
        }
    }

    fn fixture() -> Fixture {
        let mut f = Fixture {
            names: Header::new(),
            data: Vec::new(),
            q: weight(&[256, 256]),
            fc2: weight(&[256, 256]),
            layers: 1,
            base: false,
        };
        f.add("geometry", DType::I32, &[8]);
        for (i, n) in [1, 1, 1, 1, 2, 1, 1, 1].iter().enumerate() {
            f.set("geometry", i, *n);
        }
        f.add("text", DType::BF16, &[1, 256]);
        f.add("final", DType::BF16, &[2, 512]);
        f.add("final_norm.weight", DType::BF16, &[256]);
        for kind in ["video", "audio"] {
            let n = if kind == "video" { 1 } else { 2 };
            f.add(&format!("{kind}_in.weight"), DType::F32, &[256, 4]);
            f.add(&format!("{kind}_in.bias"), DType::F32, &[256]);
            f.add(&format!("{kind}_out.weight"), DType::F32, &[4, 256]);
            f.add(&format!("{kind}_out.bias"), DType::F32, &[4]);
            f.add(kind, DType::F32, &[n, 4]);
            f.add(&format!("{kind}_velocity"), DType::F32, &[n, 4]);
            f.add(&format!("{kind}_step"), DType::F32, &[2, 2]);
        }
        f.add("condition", DType::F32, &[1, 4]);
        f.add("cos", DType::F32, &[5, 2]);
        f.add("sin", DType::F32, &[5, 2]);
        f.add("adaln", DType::I32, &[2, 5]);
        f.add("times", DType::I32, &[2, 5]);
        f.add("tables.0", DType::BF16, &[6, 6, 256]);
        f.add("tile_slot", DType::I32, &[5]);
        for (i, n) in [0, 1, 2, 3, 64].iter().enumerate() {
            f.set("tile_slot", i, *n);
        }
        f.add("tile_sizes", DType::I32, &[2]);
        f.set("tile_sizes", 0, 4);
        f.set("tile_sizes", 1, 1);
        f
    }

    /// Mirrors `geometry_test.zig:92  test "H3 counts length and optional first-frame fields"`.
    #[test]
    fn h3_counts_length_and_optional_first_frame_fields() {
        for len in 0..10 {
            let v = [1i32, 1, 1, 0, 1, 1, 0, 0, 0];
            if (6..=8).contains(&len) {
                let r = counts(&v[..len]).unwrap();
                assert_eq!(2, r.rows);
            } else {
                assert_eq!(Err(Error::H3BadCounts), counts(&v[..len]));
            }
        }
    }

    /// Mirrors `geometry_test.zig:102  test "H3 negative counts every position including held frames and audio"`.
    #[test]
    fn h3_negative_counts_every_position_including_held_frames_and_audio() {
        for i in 0..8 {
            let mut v = [1i32, 1, 1, 1, 2, 1, 1, 1];
            v[i] = -1;
            assert_eq!(Err(Error::H3NegativeCount), counts(&v));
            v[i] = i32::MIN;
            assert_eq!(Err(Error::H3NegativeCount), counts(&v));
        }
    }

    /// Mirrors `geometry_test.zig:112  test "H3 held audio zero equal and one beyond total"`.
    #[test]
    fn h3_held_audio_zero_equal_and_one_beyond_total() {
        let mut f = fixture();
        for held in [0i32, 2] {
            f.set("geometry", 7, held);
            f.read().unwrap();
        }
        f.set("geometry", 7, 3);
        assert_eq!(Err(Error::H3HeldAudioExceedsTotal), f.read());
    }

    /// Mirrors `geometry_test.zig:124  test "H3 empty media refusal"`.
    #[test]
    fn h3_empty_media_refusal() {
        for i in [4usize, 5] {
            let mut v = [1i32, 1, 1, 0, 1, 1];
            v[i] = 0;
            assert_eq!(Err(Error::H3EmptyMedia), counts(&v));
        }
    }

    /// Mirrors `geometry_test.zig:132  test "H3 tile limits and capacities"`.
    #[test]
    fn h3_tile_limits_and_capacities() {
        assert_eq!(Err(Error::H3BadTiles), counts(&[0, 1, 1, 0, 1, 1]));
        assert_eq!(Err(Error::H3BadTiles), counts(&[1, 0, 0, 0, 1, 1]));
        assert_eq!(
            Err(Error::H3BadTiles),
            counts(&[1, 32768, 1, 0, 1, 32768])
        );
        counts(&[1, 32767, 32767, 0, 64, 32767 * 64]).unwrap();
        assert_eq!(
            Err(Error::H3TileCapacity),
            counts(&[2, 1, 1, 0, 1, 1])
        );
        assert_eq!(
            Err(Error::H3TileCapacity),
            counts(&[1, 2, 1, 0, 1, 1])
        );
        assert_eq!(
            Err(Error::H3TileCapacity),
            counts(&[1, 1, 1, 0, 65, 1])
        );
        assert_eq!(
            Err(Error::H3TileCapacity),
            counts(&[1, 1, 1, 0, 1, 65])
        );
        counts(&[1, 1, 1, 0, 64, 64]).unwrap();
    }

    /// Mirrors `geometry_test.zig:144  test "H3 keep zero all and beyond video tiles"`.
    #[test]
    fn h3_keep_zero_all_and_beyond_video_tiles() {
        counts(&[1, 1, 0, 0, 1, 1]).unwrap();
        counts(&[1, 1, 1, 0, 1, 1]).unwrap();
        assert_eq!(Err(Error::H3BadKeep), counts(&[1, 1, 2, 0, 1, 1]));
    }

    /// Mirrors `geometry_test.zig:150  test "H3 row and tile count sums refuse before narrowing"`.
    #[test]
    fn h3_row_and_tile_count_sums_refuse_before_narrowing() {
        assert_eq!(
            Err(Error::H3RowCountOverflow),
            counts(&[2147483647, 1, 1, 0, 1, 1])
        );
        assert_eq!(
            Err(Error::H3RowCountOverflow),
            counts(&[1, 1, 1, 2147483647, 1, 1])
        );
        assert_eq!(
            Err(Error::H3RowCountOverflow),
            sum(&[usize::MAX, 1])
        );
        assert_eq!(
            Ok(SCALAR_MAX as usize),
            sum(&[SCALAR_MAX as usize - 1, 1])
        );
    }

    /// Mirrors `geometry_test.zig:157  test "H3 serialized geometry rank type and length"`.
    #[test]
    fn h3_serialized_geometry_rank_type_and_length() {
        for shape in [&[][..], &[1, 8][..], &[5][..], &[9][..]] {
            let mut f = fixture();
            f.add("geometry", DType::I32, shape);
            assert_eq!(Err(Error::H3BadCounts), f.read());
        }
        let mut f = fixture();
        f.add("geometry", DType::F32, &[8]);
        assert_eq!(Err(Error::H3BadCounts), f.read());
    }

    /// Mirrors `geometry_test.zig:170  test "H3 checkpoint rank alignment fused layout and layer count"`.
    #[test]
    fn h3_checkpoint_rank_alignment_fused_layout_and_layer_count() {
        for shape in [&[256][..], &[255, 256][..], &[256, 255][..], &[0, 256][..]] {
            let mut f = fixture();
            f.q = weight(shape);
            assert_eq!(Err(Error::H3BadCheckpointShape), f.read());
        }
        let mut f = fixture();
        f.fc2 = weight(&[255, 256]);
        assert_eq!(Err(Error::H3BadCheckpointShape), f.read());
        f.fc2 = weight(&[256, 255]);
        assert_eq!(Err(Error::H3BadCheckpointShape), f.read());
        f.fc2 = weight(&[256, 256]);
        f.layers = 0;
        assert_eq!(Err(Error::H3BadCheckpointShape), f.read());
        f.layers = 1;
        f.base = true;
        assert_eq!(Err(Error::H3BadCheckpointShape), f.read());
        f.q = weight(&[768, 256]);
        f.read().unwrap();
    }

    /// Mirrors `geometry_test.zig:193  test "H3 shader dimensions scalar endpoints"`.
    #[test]
    fn h3_shader_dimensions_scalar_endpoints() {
        assert_eq!(Err(Error::H3BadDimension), dimension(0));
        assert_eq!(
            Err(Error::H3BadDimension),
            dimension(SCALAR_MAX as usize + 1)
        );
        dimension(1).unwrap();
        dimension(SCALAR_MAX as usize).unwrap();
    }

    /// Mirrors `geometry_test.zig:200  test "H3 every dimension-bearing tensor has required rank"`.
    #[test]
    fn h3_every_dimension_bearing_tensor_has_required_rank() {
        for name in [
            "video_in.weight",
            "audio_in.weight",
            "tables.0",
            "cos",
            "final",
            "adaln",
        ] {
            let mut f = fixture();
            f.add(name, DType::F32, &[1]);
            assert_eq!(Err(Error::H3BadTensorShape), f.read(), "{name}");
        }
    }

    /// Mirrors `geometry_test.zig:210  test "H3 zero dimensions in widths tables times and steps"`.
    #[test]
    fn h3_zero_dimensions_in_widths_tables_times_and_steps() {
        let names = [
            "video_in.weight",
            "audio_in.weight",
            "tables.0",
            "final",
            "adaln",
        ];
        for (i, name) in names.iter().enumerate() {
            let mut f = fixture();
            let shape: &[usize] = if i < 2 {
                &[256, 0]
            } else if i == 2 {
                &[6, 0, 256]
            } else {
                &[0, 512]
            };
            let dtype = if i < 2 {
                DType::F32
            } else if i == 4 {
                DType::I32
            } else {
                DType::BF16
            };
            f.add(name, dtype, shape);
            assert_eq!(Err(Error::H3BadDimension), f.read(), "{name}");
        }
    }

    /// Mirrors `geometry_test.zig:222  test "H3 rotary even nonzero and within head"`.
    #[test]
    fn h3_rotary_even_nonzero_and_within_head() {
        for rot in [0usize, 1, 127, 130] {
            let mut f = fixture();
            f.add("cos", DType::F32, &[5, rot]);
            assert_eq!(Err(Error::H3BadRotary), f.read(), "{rot}");
        }
        for rot in [2usize, 128] {
            let mut f = fixture();
            f.add("cos", DType::F32, &[5, rot]);
            f.add("sin", DType::F32, &[5, rot]);
            f.read().unwrap();
        }
    }

    /// Mirrors `geometry_test.zig:238  test "H3 all consumed case tensors require exact shape"`.
    #[test]
    fn h3_all_consumed_case_tensors_require_exact_shape() {
        let original = fixture();
        let names: Vec<String> = original
            .names
            .keys()
            .filter(|n| n.as_str() != "geometry")
            .cloned()
            .collect();
        for name in names {
            let mut f = fixture();
            let old = f.names.get(&name).unwrap().clone();
            let mut shape = old.shape.clone();
            shape.push(1);
            f.add(&name, old.dtype, &shape);
            assert_eq!(Err(Error::H3BadTensorShape), f.read(), "{name}");
        }
    }

    /// Mirrors `geometry_test.zig:253  test "H3 table indices negative upper bound and last valid"`.
    #[test]
    fn h3_table_indices_negative_upper_bound_and_last_valid() {
        for name in ["adaln", "times"] {
            let limit: i32 = if name == "adaln" { 6 } else { 2 };
            let err = if limit == 6 {
                Error::H3BadModulationIndex
            } else {
                Error::H3BadTimeIndex
            };
            let mut f = fixture();
            f.set(name, 9, limit - 1);
            f.read().unwrap();
            for v in [-1, limit] {
                f.set(name, 9, v);
                assert_eq!(Err(err), f.read(), "{name} {v}");
            }
        }
    }

    /// Mirrors `geometry_test.zig:269  test "H3 tile sizes zero above64 and mismatched sum"`.
    #[test]
    fn h3_tile_sizes_zero_above64_and_mismatched_sum() {
        let mut f = fixture();
        for n in [-1, 0, 65] {
            f.set("tile_sizes", 0, n);
            assert_eq!(Err(Error::H3BadTileSize), f.read(), "{n}");
        }
        f.set("tile_sizes", 0, 3);
        assert_eq!(Err(Error::H3TileSizeMismatch), f.read());
    }

    /// Mirrors `geometry_test.zig:281  test "H3 tile slots negative capacity padding and duplicate"`.
    #[test]
    fn h3_tile_slots_negative_capacity_padding_and_duplicate() {
        let mut f = fixture();
        for n in [-1, 128, 4] {
            f.set("tile_slot", 0, n);
            assert_eq!(Err(Error::H3BadTileSlot), f.read(), "{n}");
        }
        f.set("tile_slot", 0, 1);
        assert_eq!(Err(Error::H3DuplicateTileSlot), f.read());
    }

    /// Mirrors `geometry_test.zig:293  test "H3 tile partition separates held frames audio and generated video"`.
    #[test]
    fn h3_tile_partition_separates_held_frames_audio_and_generated_video() {
        let mut f = fixture();
        f.set("tile_slot", 0, 64);
        f.set("tile_slot", 4, 0);
        assert_eq!(Err(Error::H3BadTilePartition), f.read());
    }

    /// Mirrors `geometry_test.zig:302  test "H3 buffer arithmetic refuses usize and signed shader offset overflow"`.
    #[test]
    fn h3_buffer_arithmetic_refuses_usize_and_signed_shader_offset_overflow() {
        let max = isize::MAX as usize;
        assert_eq!(Ok(max), product(&[max, 1]));
        assert_eq!(Err(Error::H3BufferSizeOverflow), product(&[max, 2]));
        assert_eq!(
            Err(Error::H3BufferSizeOverflow),
            product(&[usize::MAX, 2])
        );
        let f = fixture();
        let mut geometry = f.read().unwrap();
        geometry.lines = SCALAR_MAX as usize;
        geometry.hidden = SCALAR_MAX as usize;
        assert_eq!(Err(Error::H3BufferSizeOverflow), geometry.buffers(false));
    }

    /// Mirrors `geometry_test.zig:316  test "H3 reader checks tensor ranges even for direct callers"`.
    #[test]
    fn h3_reader_checks_tensor_ranges_even_for_direct_callers() {
        let mut f = fixture();
        let mut e = f.names.get("geometry").unwrap().clone();
        e.end = f.data.len() + 1;
        f.names.insert("geometry".to_owned(), e);
        let c = Case {
            names: f.names.clone(),
            data: &f.data,
        };
        assert_eq!(Err(Error::H3BadTensorRange), c.bytes("geometry"));
    }

    /// Mirrors `geometry_test.zig:327  test "H3 forward checks step and all four latent slices"`.
    #[test]
    fn h3_forward_checks_step_and_all_four_latent_slices() {
        forward(5, 4, 8, 10, 10, 1, 4, 8, 4, 8).unwrap();
        assert_eq!(
            Err(Error::H3BadStep),
            forward(5, 4, 8, 10, 10, 2, 4, 8, 4, 8)
        );
        assert_eq!(
            Err(Error::H3BadStep),
            forward(5, 4, 8, 10, 9, 0, 4, 8, 4, 8)
        );
        for i in 0..4 {
            let mut lens = [4usize, 8, 4, 8];
            lens[i] += 1;
            assert_eq!(
                Err(Error::H3BadLatentLength),
                forward(5, 4, 8, 10, 10, 0, lens[0], lens[1], lens[2], lens[3])
            );
        }
        step_range(0, 1).unwrap();
        assert_eq!(Err(Error::H3BadStep), step_range(1, 1));
    }

    /// Mirrors `geometry_test.zig:345  test "H3 serialized legacy six and seven count cases remain admitted"`.
    #[test]
    fn h3_serialized_legacy_six_and_seven_count_cases_remain_admitted() {
        for len in [6usize, 7] {
            let mut f = fixture();
            let v = [1i32, 1, 1, 1, 2, 1, 1];
            f.add("geometry", DType::I32, &[len]);
            for (i, n) in v[..len].iter().enumerate() {
                f.set("geometry", i, *n);
            }
            if len == 6 {
                f.add("cos", DType::F32, &[4, 2]);
                f.add("sin", DType::F32, &[4, 2]);
                f.add("adaln", DType::I32, &[2, 4]);
                f.add("times", DType::I32, &[2, 4]);
                f.add("tile_slot", DType::I32, &[4]);
                for (i, n) in [0, 1, 2, 64].iter().enumerate() {
                    f.set("tile_slot", i, *n);
                }
                f.set("tile_sizes", 0, 3);
            }
            let got = f.read().unwrap();
            assert_eq!(0, got.layout.held_audio);
            assert_eq!(if len == 6 { 0 } else { 1 }, got.layout.condition);
        }
    }

    /// Mirrors `geometry_test.zig:368  test "H3 serialized full64 tiles no text or held frame and last valid slots"`.
    #[test]
    fn h3_serialized_full64_tiles_no_text_or_held_frame_and_last_valid_slots() {
        let mut f = fixture();
        let v = [1i32, 1, 0, 0, 64, 64, 0, 64];
        for (i, n) in v.iter().enumerate() {
            f.set("geometry", i, *n);
        }
        f.add("text", DType::BF16, &[0, 256]);
        for kind in ["video", "audio"] {
            f.add(kind, DType::F32, &[64, 4]);
            f.add(&format!("{kind}_velocity"), DType::F32, &[64, 4]);
        }
        f.add("cos", DType::F32, &[128, 2]);
        f.add("sin", DType::F32, &[128, 2]);
        f.add("adaln", DType::I32, &[2, 128]);
        f.add("times", DType::I32, &[2, 128]);
        f.add("tile_slot", DType::I32, &[128]);
        for i in 0..128 {
            f.set("tile_slot", i, i as i32);
        }
        f.set("tile_sizes", 0, 64);
        f.set("tile_sizes", 1, 64);
        f.read().unwrap();
    }

    /// MiniMax-H3-Image's case: text and picture rows only, no audio tensor, two rows in two tiles.
    fn picture_fixture() -> Fixture {
        let mut f = Fixture {
            names: Header::new(),
            data: Vec::new(),
            q: weight(&[768, 256]),
            fc2: weight(&[256, 256]),
            layers: 1,
            base: true,
        };
        f.add("geometry", DType::I32, &[6]);
        for (i, n) in [1, 1, 1, 1, 0, 1].iter().enumerate() {
            f.set("geometry", i, *n);
        }
        f.add("text", DType::BF16, &[1, 256]);
        f.add("final", DType::BF16, &[2, 512]);
        f.add("final_norm.weight", DType::BF16, &[256]);
        f.add("video_in.weight", DType::F32, &[256, 96]);
        f.add("video_in.bias", DType::F32, &[256]);
        f.add("video_out.weight", DType::F32, &[96, 256]);
        f.add("video_out.bias", DType::F32, &[96]);
        f.add("video", DType::F32, &[1, 96]);
        f.add("video_velocity", DType::F32, &[1, 96]);
        f.add("video_step", DType::F32, &[2, 2]);
        f.add("cos", DType::F32, &[2, 2]);
        f.add("sin", DType::F32, &[2, 2]);
        f.add("adaln", DType::I32, &[2, 2]);
        f.add("times", DType::I32, &[2, 2]);
        f.add("tables.0", DType::BF16, &[6, 6, 256]);
        f.add("tile_slot", DType::I32, &[2]);
        f.set("tile_slot", 1, 64);
        f.add("tile_sizes", DType::I32, &[2]);
        f.set("tile_sizes", 0, 1);
        f.set("tile_sizes", 1, 1);
        f
    }

    /// Mirrors `geometry_test.zig:426  test "H3 picture case without audio rows or tensors is admitted"`.
    #[test]
    fn h3_picture_case_without_audio_rows_or_tensors_is_admitted() {
        let mut f = picture_fixture();
        let got = f.read().unwrap();
        assert_eq!(0, got.layout.audio);
        assert_eq!(0, got.audio_in);
        assert_eq!(96, got.video_in);
        assert_eq!(2, got.layout.rows);
        f.add("geometry", DType::I32, &[7]);
        for (i, n) in [1, 1, 1, 1, 0, 1, 1].iter().enumerate() {
            f.set("geometry", i, *n);
        }
        f.add("condition", DType::F32, &[1, 96]);
        for name in ["cos", "sin"] {
            f.add(name, DType::F32, &[3, 2]);
        }
        for name in ["adaln", "times"] {
            f.add(name, DType::I32, &[2, 3]);
        }
        f.add("tile_slot", DType::I32, &[3]);
        for (i, n) in [0, 1, 64].iter().enumerate() {
            f.set("tile_slot", i, *n);
        }
        f.set("tile_sizes", 0, 2);
        assert_eq!(1, f.read().unwrap().layout.condition);
    }

    /// Mirrors `geometry_test.zig:447  test "H3 picture case refuses audio rows and every audio tensor"`.
    #[test]
    fn h3_picture_case_refuses_audio_rows_and_every_audio_tensor() {
        let mut f = picture_fixture();
        f.set("geometry", 4, 1);
        assert_eq!(Err(Error::H3PictureHasAudio), f.read());
        for name in &AUDIO_TENSORS[1..] {
            let mut h = picture_fixture();
            h.add(name, DType::F32, &[1, 4]);
            assert_eq!(Err(Error::H3PictureHasAudio), h.read(), "{name}");
        }
        // with audio's input projection it is a clip's case, which needs
        // audio rows and all of audio's tensors as before
        let mut h = picture_fixture();
        h.add("audio_in.weight", DType::F32, &[256, 4]);
        assert_eq!(Err(Error::H3EmptyMedia), h.read());
        h.set("geometry", 4, 1);
        assert_eq!(Err(Error::MissingTensor), h.read());
    }

    /// Mirrors `geometry_test.zig:466  test "H3 picture counts: no audio, held or generated, and a picture still needs its rows"`.
    #[test]
    fn h3_picture_counts_no_audio_held_or_generated_and_a_picture_still_needs_its_rows() {
        counts_for(&[1, 1, 1, 1, 0, 1], false).unwrap();
        assert_eq!(
            Err(Error::H3PictureHasAudio),
            counts_for(&[1, 1, 1, 1, 1, 1], false)
        );
        assert_eq!(
            Err(Error::H3HeldAudioExceedsTotal),
            counts_for(&[1, 1, 1, 1, 0, 1, 0, 1], false)
        );
        assert_eq!(
            Err(Error::H3EmptyMedia),
            counts_for(&[1, 1, 1, 1, 0, 0], false)
        );
        assert_eq!(
            Err(Error::H3EmptyMedia),
            counts_for(&[1, 1, 1, 1, 0, 1], true)
        );
        assert_eq!(
            Err(Error::H3EmptyMedia),
            counts(&[1, 1, 1, 1, 0, 1])
        );
    }

    /// Mirrors `geometry_test.zig:476  test "H3 picture step heads: one per step, read at its step, never in a clip"`.
    #[test]
    fn h3_picture_step_heads_one_per_step_read_at_its_step_never_in_a_clip() {
        let mut f = picture_fixture();
        assert!(!f.read().unwrap().step_heads);
        f.add("video_out.weight", DType::F32, &[2, 96, 256]);
        assert_eq!(Err(Error::H3BadTensorShape), f.read());
        f.add("video_out.bias", DType::F32, &[2, 96]);
        assert!(f.read().unwrap().step_heads);
        f.add("video_out.weight", DType::F32, &[3, 96, 256]);
        f.add("video_out.bias", DType::F32, &[3, 96]);
        assert_eq!(Err(Error::H3StepHeadCount), f.read());
        // a clip's case keeps its single head
        let mut clip = fixture();
        clip.add("video_out.weight", DType::F32, &[2, 4, 256]);
        clip.add("video_out.bias", DType::F32, &[2, 4]);
        assert_eq!(Err(Error::H3BadTensorShape), clip.read());
        let plain = fixture();
        assert!(!plain.read().unwrap().step_heads);
    }

    /// Mirrors `geometry_test.zig:498  test "H3 step head offsets: step i reads head i, one head reads 0, a rescheduled run is refused"`.
    #[test]
    fn h3_step_head_offsets_step_i_reads_head_i_one_head_reads_0_rescheduled_refused() {
        assert_eq!(Ok([0, 0]), head_offsets(0, 5, 8, 96, 5376));
        assert_eq!(Ok([0, 0]), head_offsets(6, 0, 6, 96, 5376));
        assert_eq!(
            Ok([5 * 96 * 5376 * 4, 5 * 96 * 4]),
            head_offsets(6, 5, 6, 96, 5376)
        );
        assert_eq!(
            Err(Error::H3BadStep),
            head_offsets(6, 6, 6, 96, 5376)
        );
        assert_eq!(
            Err(Error::H3StepHeadCount),
            head_offsets(6, 0, 8, 96, 5376)
        );
        assert_eq!(
            Err(Error::H3StepHeadCount),
            head_offsets(6, 0, 4, 96, 5376)
        );
    }
}

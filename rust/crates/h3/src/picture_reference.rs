//! MiniMax-H3-Image's edit references on the host: sizes, the encoder's input
//! and layers, clean and anchor rows.
//!
//! Port of `zig/src/families/h3/picture_reference.zig` (219 lines).

use serde_json::Value;
use tensorfold_safetensors::{DType, Header};

use crate::geometry;
use crate::picture;
use crate::picture_vae as vae;

/// A picture's size and latent grid, as the reference rules use them
/// (picture_reference.zig:8).
pub type Size = picture::Size;
pub type Grid = picture::Grid;

const CELL: usize = vae::CELL_PIXELS;

/// A reference's sides must be at least this long
/// (picture_reference.zig:13).
pub const MIN_SIDE: usize = 32;

/// A copy's short-edge bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bound {
    pub least: usize,
    pub most: usize,
}

/// The short edge of each copy: the VAE's lies in 1024..2048, the Qwen
/// encoder's is exactly 1024 (picture_reference.zig:16).
pub const VAE_BOUND: Bound = Bound {
    least: 1024,
    most: 2048,
};
pub const QWEN_BOUND: Bound = Bound {
    least: 1024,
    most: 1024,
};
/// The largest VAE copy taken: 64 MP, above any 8:1 reference
/// (picture_reference.zig:19).
pub const MAX_AREA: u64 = 8192 * 8192;
/// An anchor row keeps this much of the clean row (f32 0.999); the rest is
/// noise (picture_reference.zig:21).
pub const ANCHOR_CLEAN: f32 = 0.999;
/// 1 - c in f32 (exact), not f32(0.001) (picture_reference.zig:23).
pub const ANCHOR_NOISE: f32 = 1.0 - ANCHOR_CLEAN;

/// The reference module's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    H3ReferenceTooSmall,
    H3ReferenceTooLarge,
    H3BadPictureSize,
    H3BadEncoderWidths,
    H3MissingEncoderTensor,
    H3BadEncoderTensor,
    H3UnexpectedEncoderTensor,
    H3BadVaeConfig,
    H3UnsupportedVae,
    H3BadLatentLength,
    H3BufferSizeOverflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::H3ReferenceTooSmall => "H3ReferenceTooSmall",
            Error::H3ReferenceTooLarge => "H3ReferenceTooLarge",
            Error::H3BadPictureSize => "H3BadPictureSize",
            Error::H3BadEncoderWidths => "H3BadEncoderWidths",
            Error::H3MissingEncoderTensor => "H3MissingEncoderTensor",
            Error::H3BadEncoderTensor => "H3BadEncoderTensor",
            Error::H3UnexpectedEncoderTensor => "H3UnexpectedEncoderTensor",
            Error::H3BadVaeConfig => "H3BadVaeConfig",
            Error::H3UnsupportedVae => "H3UnsupportedVae",
            Error::H3BadLatentLength => "H3BadLatentLength",
            Error::H3BufferSizeOverflow => "H3BufferSizeOverflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<geometry::Error> for Error {
    fn from(e: geometry::Error) -> Self {
        match e {
            geometry::Error::H3BufferSizeOverflow => Error::H3BufferSizeOverflow,
            _ => Error::H3BadPictureSize,
        }
    }
}

impl From<picture::Error> for Error {
    fn from(e: picture::Error) -> Self {
        match e {
            picture::Error::H3BadLatentLength => Error::H3BadLatentLength,
            picture::Error::H3BufferSizeOverflow => Error::H3BufferSizeOverflow,
            _ => Error::H3BadPictureSize,
        }
    }
}

impl From<vae::Error> for Error {
    fn from(e: vae::Error) -> Self {
        match e {
            vae::Error::H3BadLatentLength => Error::H3BadLatentLength,
            vae::Error::H3BadVaeConfig => Error::H3BadVaeConfig,
            vae::Error::H3UnsupportedVae => Error::H3UnsupportedVae,
            _ => Error::H3BadPictureSize,
        }
    }
}

/// A copy whose short edge lies in `b`: kept when it does, else scaled to
/// the nearer end and snapped to 32 (picture_reference.zig:26).
///
/// # Errors
/// [`Error::H3ReferenceTooSmall`] below 32 pixels,
/// [`Error::H3ReferenceTooLarge`] past the area.
pub fn bounded(width: usize, height: usize, b: Bound) -> Result<Size, Error> {
    if width < MIN_SIDE || height < MIN_SIDE {
        return Err(Error::H3ReferenceTooSmall);
    }
    let short = width.min(height);
    let mut s = Size { width, height };
    if short < b.least || short > b.most {
        let scale = (if short < b.least { b.least } else { b.most }) as f64 / short as f64;
        s = Size {
            width: snap(width, scale)?,
            height: snap(height, scale)?,
        };
    }
    if (s.width as u64).saturating_mul(s.height as u64) > MAX_AREA {
        return Err(Error::H3ReferenceTooLarge);
    }
    Ok(s)
}

/// `side x scale` to the nearest multiple of 32 (halves to even, as Python's
/// round), at least 32 (picture_reference.zig:39).
fn snap(side: usize, scale: f64) -> Result<usize, Error> {
    let n = 1.0f64.max(picture::round_even(
        side as f64 * scale / picture::ROW_PIXELS as f64,
    ));
    if n > (MAX_AREA / picture::ROW_PIXELS as u64) as f64 {
        return Err(Error::H3ReferenceTooLarge);
    }
    Ok(n as usize * picture::ROW_PIXELS)
}

/// The encoder's input size: the VAE copy cropped top-left to multiples of
/// 16 pixels (picture_reference.zig:46).
///
/// # Errors
/// [`Error::H3ReferenceTooSmall`] below one cell.
pub fn cropped(s: Size) -> Result<Size, Error> {
    if s.width < CELL || s.height < CELL {
        return Err(Error::H3ReferenceTooSmall);
    }
    Ok(Size {
        width: s.width / CELL * CELL,
        height: s.height / CELL * CELL,
    })
}

/// The encoder's latent grid of a cropped input: a cell every 16 pixels,
/// rows or columns of any parity (picture_reference.zig:52).
#[must_use]
pub fn full_grid(s: Size) -> Grid {
    Grid {
        rows: s.height / CELL,
        columns: s.width / CELL,
    }
}

/// The reference's grid: the full grid cropped top-left to even sides (a
/// 2 x 2 patch a row) (picture_reference.zig:57).
///
/// # Errors
/// [`Error::H3ReferenceTooSmall`] for an empty grid.
pub fn even_grid(full: Grid) -> Result<Grid, Error> {
    let g = Grid {
        rows: full.rows / 2 * 2,
        columns: full.columns / 2 * 2,
    };
    if g.rows == 0 || g.columns == 0 {
        return Err(Error::H3ReferenceTooSmall);
    }
    Ok(g)
}

/// The encoder's input from RGB bytes [height, width, 3]: cropped to 16s,
/// x / 255, ImageNet-normalised, f32 [h, w, 3] (picture_reference.zig:64).
///
/// # Errors
/// [`Error::H3BadPictureSize`] for mismatched lengths or an uncroppable size.
pub fn input(rgb: &[u8], width: usize, height: usize, out: &mut [f32]) -> Result<Size, Error> {
    let s = cropped(Size { width, height })?;
    if rgb.len() != geometry::product(&[width, height, 3])? || out.len() != s.width * s.height * 3 {
        return Err(Error::H3BadPictureSize);
    }
    for y in 0..s.height {
        for x in 0..s.width {
            for c in 0..3 {
                let v = f32::from(rgb[(y * width + x) * 3 + c]) / 255.0;
                out[(y * s.width + x) * 3 + c] = (v - vae::PIXEL_MEAN[c]) / vae::PIXEL_STD[c];
            }
        }
    }
    Ok(s)
}

/// Index `i` of an axis of `n` reflected at its edges (-1 reads 1, n reads
/// n - 2): reflect padding by one (picture_reference.zig:75).
#[must_use]
pub fn reflect(i: isize, n: usize) -> usize {
    let last = n as isize - 1;
    (if i < 0 {
        -i
    } else if i > last {
        2 * last - i
    } else {
        i
    }) as usize
}

/// The encoder's levels (picture_reference.zig:80).
pub const LEVELS: usize = 6;
/// Levels 0-3 end with a stride-2 downsample: 16 pixels a cell
/// (picture_reference.zig:82).
pub const DOWNSAMPLED: usize = 4;
pub const GROUPS: usize = 32;
/// The encoder's output: 24 means, then 24 log-variances
/// (picture_reference.zig:85).
pub const MOMENTS: usize = 2 * vae::LATENT_CHANNELS;

/// The encoder's width a level: the released one's, or smaller ones for a
/// self-test (picture_reference.zig:88).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arch {
    pub widths: [usize; LEVELS],
}

/// The released encoder's widths (picture_reference.zig:89).
pub const RELEASED: Arch = Arch {
    widths: [128, 256, 256, 512, 512, 1024],
};

/// A layer: a 3x3x3 convolution run on its last time slice, a 1x1x1 one, or
/// a GroupNorm (picture_reference.zig:92).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Conv3,
    Conv1,
    Norm,
}

/// One layer: its tensors' prefix, its kind, and its channels in and out
/// (equal for a norm) (picture_reference.zig:94).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub name: String,
    pub kind: Kind,
    pub cin: usize,
    pub cout: usize,
}

/// Every layer in run order: conv_in, each level's blocks and downsample,
/// norm_out, conv_out, quant_conv (picture_reference.zig:101).
///
/// # Errors
/// [`Error::H3BadEncoderWidths`] for a zero or ungrouped width.
pub fn items(arch: Arch) -> Result<Vec<Item>, Error> {
    let mut list = vec![Item {
        name: "encoder.conv_in".to_owned(),
        kind: Kind::Conv3,
        cin: 3,
        cout: arch.widths[0],
    }];
    let mut cin = arch.widths[0];
    for (l, w) in arch.widths.iter().enumerate() {
        if *w == 0 || w % GROUPS != 0 {
            return Err(Error::H3BadEncoderWidths);
        }
        for b in 0..2 {
            let p = format!("encoder.down.{l}.block.{b}.");
            list.extend([
                Item {
                    name: format!("{p}norm1"),
                    kind: Kind::Norm,
                    cin,
                    cout: cin,
                },
                Item {
                    name: format!("{p}conv1"),
                    kind: Kind::Conv3,
                    cin,
                    cout: *w,
                },
                Item {
                    name: format!("{p}norm2"),
                    kind: Kind::Norm,
                    cin: *w,
                    cout: *w,
                },
                Item {
                    name: format!("{p}conv2"),
                    kind: Kind::Conv3,
                    cin: *w,
                    cout: *w,
                },
            ]);
            if cin != *w {
                list.push(Item {
                    name: format!("{p}nin_shortcut"),
                    kind: Kind::Conv1,
                    cin,
                    cout: *w,
                });
            }
            cin = *w;
        }
        if l < DOWNSAMPLED {
            list.push(Item {
                name: format!("encoder.down.{l}.downsample.conv"),
                kind: Kind::Conv3,
                cin: *w,
                cout: *w,
            });
        }
    }
    list.extend([
        Item {
            name: "encoder.norm_out".to_owned(),
            kind: Kind::Norm,
            cin,
            cout: cin,
        },
        Item {
            name: "encoder.conv_out".to_owned(),
            kind: Kind::Conv3,
            cin,
            cout: MOMENTS,
        },
        Item {
            name: "quant_conv".to_owned(),
            kind: Kind::Conv1,
            cin: MOMENTS,
            cout: MOMENTS,
        },
    ]);
    Ok(list)
}

/// A checkpoint shape of up to five dimensions (picture_reference.zig:129).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub dims: [usize; 5],
    pub rank: usize,
}

impl Shape {
    #[must_use]
    pub fn slice(&self) -> &[usize] {
        &self.dims[..self.rank]
    }
}

/// The checkpoint's shape of an item's weight: [cout, cin, 3, 3, 3],
/// [cout, cin, 1, 1, 1] or a norm's [c] (picture_reference.zig:139).
#[must_use]
pub fn weight_shape(it: &Item) -> Shape {
    let k = if it.kind == Kind::Conv3 { 3 } else { 1 };
    Shape {
        dims: [it.cout, it.cin, k, k, k],
        rank: if it.kind == Kind::Norm { 1 } else { 5 },
    }
}

/// Each layer's F32 weight and bias at its shape, no other `encoder.` or
/// `quant_conv.` tensor; `culprit` names a miss (picture_reference.zig:145).
///
/// # Errors
/// [`Error::H3MissingEncoderTensor`], [`Error::H3BadEncoderTensor`] or
/// [`Error::H3UnexpectedEncoderTensor`].
pub fn check_header(header: &Header, culprit: &mut String) -> Result<(), Error> {
    let list = items(RELEASED)?;
    for it in &list {
        for part in [".weight", ".bias"] {
            let name = format!("{}{part}", it.name);
            *culprit = name.clone();
            let e = header.get(&name).ok_or(Error::H3MissingEncoderTensor)?;
            let want: Shape = if part.as_bytes()[1] == b'w' {
                weight_shape(it)
            } else {
                Shape {
                    dims: [it.cout, 0, 0, 0, 0],
                    rank: 1,
                }
            };
            if e.dtype != DType::F32 || e.shape != want.slice() {
                return Err(Error::H3BadEncoderTensor);
            }
        }
    }
    let mut count: usize = 0;
    for k in header.keys() {
        if k.starts_with("encoder.") || k.starts_with("quant_conv.") {
            *culprit = k.clone();
            count += 1;
        }
    }
    if count != 2 * list.len() {
        return Err(Error::H3UnexpectedEncoderTensor);
    }
    culprit.clear();
    Ok(())
}

/// A weight row's length on the GPU: cout padded to 64, the kernel's channel
/// tile (picture_reference.zig:164).
#[must_use]
pub fn row_length(cout: usize) -> usize {
    cout.next_multiple_of(64)
}

/// Taps a layer's kernel has (picture_reference.zig:169).
#[must_use]
pub fn taps(it: &Item) -> usize {
    if it.kind == Kind::Conv3 { 9 } else { 1 }
}

/// A convolution's weight as the GPU reads it, [taps, cin, rowLength]
/// zero-padded; a 3x3x3 gives [:, :, 2] (picture_reference.zig:174).
///
/// # Errors
/// [`Error::H3BadEncoderTensor`] for a norm or wrong lengths.
pub fn pack(it: &Item, weight: &[f32], out: &mut [f32]) -> Result<(), Error> {
    let t = taps(it);
    let ldw = row_length(it.cout);
    let each: usize = if t == 9 { 27 } else { 1 };
    if it.kind == Kind::Norm
        || weight.len() != it.cout * it.cin * each
        || out.len() != t * it.cin * ldw
    {
        return Err(Error::H3BadEncoderTensor);
    }
    out.fill(0.0);
    for co in 0..it.cout {
        for ci in 0..it.cin {
            for tap in 0..t {
                out[(tap * it.cin + ci) * ldw + co] = if t == 9 {
                    weight[((co * it.cin + ci) * 3 + 2) * 9 + tap]
                } else {
                    weight[co * it.cin + ci]
                };
            }
        }
    }
    Ok(())
}

/// `vae/config.json` must keep `vae_encoder_tiling` on: the tiles and their
/// blend are part of the encoder's numbers
/// (picture_reference.zig:187).
///
/// # Errors
/// [`Error::H3BadVaeConfig`] for a malformed document or a missing key,
/// [`Error::H3UnsupportedVae`] for tiling off.
pub fn check_tiling(json: &str) -> Result<(), Error> {
    let doc: Value = serde_json::from_str(json).map_err(|_| Error::H3BadVaeConfig)?;
    let o = doc.as_object().ok_or(Error::H3BadVaeConfig)?;
    let v = o.get("vae_encoder_tiling").ok_or(Error::H3BadVaeConfig)?;
    if v.as_i64() != Some(1) {
        return Err(Error::H3UnsupportedVae);
    }
    Ok(())
}

/// The clean rows of a reference and the grid they cover
/// (picture_reference.zig:194).
#[derive(Clone, Debug, PartialEq)]
pub struct Clean {
    pub rows: Vec<f32>,
    pub grid: Grid,
}

/// Clean rows from moments [48, full grid]: sampled as fp16 with `noise`,
/// normalised, cropped even, patchified (picture_reference.zig:197).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for mismatched lengths, or a grid refusal.
pub fn clean(c: &vae::Config, m: &[f32], full: Grid, noise: &[f32]) -> Result<Clean, Error> {
    let n = geometry::product(&[vae::LATENT_CHANNELS, full.rows, full.columns])?;
    if m.len() != 2 * n || noise.len() != n {
        return Err(Error::H3BadLatentLength);
    }
    let mut sample = vec![0f32; n];
    vae::posterior(&m[..n], &m[n..], noise, &mut sample)?;
    vae::normalize(c, &mut sample)?;
    let g = even_grid(full)?;
    let mut latent = vec![0f32; vae::LATENT_CHANNELS * g.rows * g.columns];
    for ch in 0..vae::LATENT_CHANNELS {
        for y in 0..g.rows {
            latent[(ch * g.rows + y) * g.columns..][..g.columns]
                .copy_from_slice(&sample[(ch * full.rows + y) * full.columns..][..g.columns]);
        }
    }
    let mut rows = vec![0f32; latent.len()];
    crate::picture::patchify(&latent, g, &mut rows)?;
    Ok(Clean { rows, grid: g })
}

/// The anchor rows: c x clean + (1 - c) x noise, c = f32(0.999) and 1 - c
/// taken in fp32, every product in fp32 (picture_reference.zig:216).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for mismatched lengths.
pub fn anchors(clean_rows: &[f32], noise_rows: &[f32], out: &mut [f32]) -> Result<(), Error> {
    if clean_rows.len() != noise_rows.len() || out.len() != clean_rows.len() {
        return Err(Error::H3BadLatentLength);
    }
    for ((o, x), z) in out.iter_mut().zip(clean_rows).zip(noise_rows) {
        *o = ANCHOR_CLEAN * x + ANCHOR_NOISE * z;
    }
    Ok(())
}

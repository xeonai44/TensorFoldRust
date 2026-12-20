//! MiniMax-H3-Image's image decoder on the host: the tensors it reads, a
//! tile's sequence and rotary table, unpatchify.
//!
//! Port of `zig/src/families/h3/image_decoder.zig` (334 lines).

use std::collections::HashSet;
use std::sync::LazyLock;

use tensorfold_core::bf16_round;
use tensorfold_core::contract::zig_random::Random;
use tensorfold_safetensors::{DType, Header, parse_header};

use crate::geometry;
use crate::picture_vae as vae;

pub const WIDTH: usize = vae::WIDTH;
pub const HEADS: usize = vae::HEADS;
pub const HEAD_DIM: usize = vae::HEAD_DIM;
pub const FFN: usize = vae::FFN;
pub const CHANNELS: usize = vae::LATENT_CHANNELS;
/// A token's output: 3 colours of a 16 x 16 pixel patch, channel-major
/// (image_decoder.zig:14).
pub const PATCH: usize = 3 * vae::CELL_PIXELS * vae::CELL_PIXELS;
/// Tokens after a tile's cells: the 4 registers, then one zero token
/// (image_decoder.zig:16).
pub const SUFFIX: usize = vae::REGISTERS + 1;
/// The largest tile the attention kernel holds a side, in cells (256
/// pixels), and so its most tokens (image_decoder.zig:18).
pub const MOST_CELLS: usize = 16;
pub const MOST_TOKENS: usize = MOST_CELLS * MOST_CELLS + SUFFIX;
/// The attention scale, 1 / sqrt(64), and the angle scale 2 pi as f32 holds
/// it (image_decoder.zig:21).
pub const SCALE: f32 = 0.125;
pub const TWO_PI: f32 = (2.0 * std::f64::consts::PI) as f32;

/// The decoder's refusals, upstream's error set by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    H3UnsupportedVae,
    H3BadVaeTensor,
    H3MissingVaeTensor,
    H3UnexpectedVaeTensor,
    H3BadRotary,
    H3BadTokenIndex,
    H3BadLatentLength,
    H3BadPictureGrid,
    H3BadPictureSize,
    H3BadTiles,
    H3BufferSizeOverflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::H3UnsupportedVae => "H3UnsupportedVae",
            Error::H3BadVaeTensor => "H3BadVaeTensor",
            Error::H3MissingVaeTensor => "H3MissingVaeTensor",
            Error::H3UnexpectedVaeTensor => "H3UnexpectedVaeTensor",
            Error::H3BadRotary => "H3BadRotary",
            Error::H3BadTokenIndex => "H3BadTokenIndex",
            Error::H3BadLatentLength => "H3BadLatentLength",
            Error::H3BadPictureGrid => "H3BadPictureGrid",
            Error::H3BadPictureSize => "H3BadPictureSize",
            Error::H3BadTiles => "H3BadTiles",
            Error::H3BufferSizeOverflow => "H3BufferSizeOverflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<geometry::Error> for Error {
    fn from(e: geometry::Error) -> Self {
        match e {
            geometry::Error::H3BufferSizeOverflow => Error::H3BufferSizeOverflow,
            _ => Error::H3BadPictureGrid,
        }
    }
}

impl From<vae::Error> for Error {
    fn from(e: vae::Error) -> Self {
        match e {
            vae::Error::H3BadTiles => Error::H3BadTiles,
            vae::Error::H3BufferSizeOverflow => Error::H3BufferSizeOverflow,
            _ => Error::H3UnsupportedVae,
        }
    }
}

/// How the self-test's synthetic weights fill a tensor: a matrix by its
/// fan-in, a bias, a gain near 1, others (image_decoder.zig:25).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    Matrix,
    Bias,
    Gain,
    LayerScale,
    Tokens,
}

/// A checkpoint tensor the decoder reads: its name (after the block prefix
/// for a block's), F32 shape, synthetic fill (image_decoder.zig:28).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub name: &'static str,
    pub shape: &'static [usize],
    pub fill: Fill,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    PostW,
    PostB,
    EmbedW,
    EmbedB,
    Registers,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Block {
    Norm1,
    QkvW,
    QkvB,
    OutW,
    OutB,
    Scale1,
    Norm2,
    W1W,
    W1B,
    W2W,
    W2B,
    Scale2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tail {
    NormW,
    NormB,
    ProjW,
    ProjB,
}

pub const HEAD_PARTS: [Part; 5] = [
    Part {
        name: "post_quant_conv.weight",
        shape: &[CHANNELS, CHANNELS, 1, 1],
        fill: Fill::Matrix,
    },
    Part {
        name: "post_quant_conv.bias",
        shape: &[CHANNELS],
        fill: Fill::Bias,
    },
    Part {
        name: "decoder.x_embedder.weight",
        shape: &[WIDTH, CHANNELS],
        fill: Fill::Matrix,
    },
    Part {
        name: "decoder.x_embedder.bias",
        shape: &[WIDTH],
        fill: Fill::Bias,
    },
    Part {
        name: "decoder.register_tokens",
        shape: &[1, vae::REGISTERS, WIDTH],
        fill: Fill::Tokens,
    },
];

/// A block's tensors under `decoder.transformer_blocks.N.`; to_qkv's rows are
/// each head's [q 64 | k 64 | v 64] (image_decoder.zig:43).
pub const BLOCK_PARTS: [Part; 12] = [
    Part {
        name: "norm1.weight",
        shape: &[WIDTH],
        fill: Fill::Gain,
    },
    Part {
        name: "attn.to_qkv.weight",
        shape: &[3 * WIDTH, WIDTH],
        fill: Fill::Matrix,
    },
    Part {
        name: "attn.to_qkv.bias",
        shape: &[3 * WIDTH],
        fill: Fill::Bias,
    },
    Part {
        name: "attn.to_out.weight",
        shape: &[WIDTH, WIDTH],
        fill: Fill::Matrix,
    },
    Part {
        name: "attn.to_out.bias",
        shape: &[WIDTH],
        fill: Fill::Bias,
    },
    Part {
        name: "scale1",
        shape: &[WIDTH],
        fill: Fill::LayerScale,
    },
    Part {
        name: "norm2.weight",
        shape: &[WIDTH],
        fill: Fill::Gain,
    },
    Part {
        name: "ff.w1.weight",
        shape: &[2 * FFN, WIDTH],
        fill: Fill::Matrix,
    },
    Part {
        name: "ff.w1.bias",
        shape: &[2 * FFN],
        fill: Fill::Bias,
    },
    Part {
        name: "ff.w2.weight",
        shape: &[WIDTH, FFN],
        fill: Fill::Matrix,
    },
    Part {
        name: "ff.w2.bias",
        shape: &[WIDTH],
        fill: Fill::Bias,
    },
    Part {
        name: "scale2",
        shape: &[WIDTH],
        fill: Fill::LayerScale,
    },
];

pub const TAIL_PARTS: [Part; 4] = [
    Part {
        name: "decoder.norm_out.weight",
        shape: &[WIDTH],
        fill: Fill::Gain,
    },
    Part {
        name: "decoder.norm_out.bias",
        shape: &[WIDTH],
        fill: Fill::Bias,
    },
    Part {
        name: "decoder.proj_out.weight",
        shape: &[PATCH, WIDTH],
        fill: Fill::Matrix,
    },
    Part {
        name: "decoder.proj_out.bias",
        shape: &[PATCH],
        fill: Fill::Bias,
    },
];

/// The one decoder tensor in the checkpoint the decoder does not read (a
/// training artefact) (image_decoder.zig:66).
pub const UNUSED: &str = "decoder.mask_token";
pub const BLOCK_PREFIX: &str = "decoder.transformer_blocks.";

/// A part's value count (image_decoder.zig:69).
#[must_use]
pub fn count(p: Part) -> usize {
    p.shape.iter().product()
}

/// Each tensor starts on 128 bf16 values (256 bytes), so every kernel read
/// of it is aligned (image_decoder.zig:76).
const ALIGNMENT: usize = 128;

fn starts(parts: &[Part]) -> Vec<usize> {
    let mut out = vec![0; parts.len() + 1];
    for (i, p) in parts.iter().enumerate() {
        out[i + 1] = out[i] + count(*p).next_multiple_of(ALIGNMENT);
    }
    out
}

static HEAD_AT: LazyLock<Vec<usize>> = LazyLock::new(|| starts(&HEAD_PARTS));
static BLOCK_AT: LazyLock<Vec<usize>> = LazyLock::new(|| starts(&BLOCK_PARTS));
static TAIL_AT: LazyLock<Vec<usize>> = LazyLock::new(|| starts(&TAIL_PARTS));

/// Where each tensor sits in the decoder's one bf16 buffer, in values: the
/// head, `layers` blocks, the tail (image_decoder.zig:90).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub layers: usize,
}

impl Plan {
    /// # Errors
    /// [`Error::H3UnsupportedVae`] for zero layers or more than 1024.
    pub fn init(layers: usize) -> Result<Plan, Error> {
        if layers == 0 || layers > 1024 {
            return Err(Error::H3UnsupportedVae);
        }
        Ok(Plan { layers })
    }

    #[must_use]
    pub fn head(&self, part: Head) -> usize {
        HEAD_AT[part as usize]
    }

    #[must_use]
    pub fn block(&self, layer: usize, part: Block) -> usize {
        HEAD_AT[HEAD_PARTS.len()] + layer * BLOCK_AT[BLOCK_PARTS.len()] + BLOCK_AT[part as usize]
    }

    #[must_use]
    pub fn tail(&self, part: Tail) -> usize {
        HEAD_AT[HEAD_PARTS.len()]
            + self.layers * BLOCK_AT[BLOCK_PARTS.len()]
            + TAIL_AT[part as usize]
    }

    #[must_use]
    pub fn total(&self) -> usize {
        self.tail(Tail::NormW) + TAIL_AT[TAIL_PARTS.len()]
    }

    /// Every tensor's checkpoint name, part and place, in buffer order
    /// (image_decoder.zig:115).
    #[must_use]
    pub fn items(&self) -> Vec<Item> {
        let mut out = Vec::with_capacity(
            HEAD_PARTS.len() + self.layers * BLOCK_PARTS.len() + TAIL_PARTS.len(),
        );
        for (i, part) in HEAD_PARTS.iter().enumerate() {
            out.push(Item {
                name: part.name.to_owned(),
                part: *part,
                offset: HEAD_AT[i],
            });
        }
        for layer in 0..self.layers {
            for (i, part) in BLOCK_PARTS.iter().enumerate() {
                out.push(Item {
                    name: format!("{}{layer}.{}", BLOCK_PREFIX, part.name),
                    part: *part,
                    offset: self.block(layer, block_of(i)),
                });
            }
        }
        for (i, part) in TAIL_PARTS.iter().enumerate() {
            out.push(Item {
                name: part.name.to_owned(),
                part: *part,
                offset: self.tail(tail_of(i)),
            });
        }
        out
    }
}

/// The `Block` a `BLOCK_PARTS` index names (the enum's declaration order).
fn block_of(i: usize) -> Block {
    [
        Block::Norm1,
        Block::QkvW,
        Block::QkvB,
        Block::OutW,
        Block::OutB,
        Block::Scale1,
        Block::Norm2,
        Block::W1W,
        Block::W1B,
        Block::W2W,
        Block::W2B,
        Block::Scale2,
    ][i]
}

/// The `Tail` a `TAIL_PARTS` index names.
fn tail_of(i: usize) -> Tail {
    [Tail::NormW, Tail::NormB, Tail::ProjW, Tail::ProjB][i]
}

/// One tensor of the plan: its checkpoint name, its part and its buffer
/// offset (image_decoder.zig:135).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub name: String,
    pub part: Part,
    pub offset: usize,
}

/// Each of `items` in `header`, F32 at its shape, and no other decoder tensor
/// but [`UNUSED`]; `culprit` names a miss (image_decoder.zig:138).
///
/// # Errors
/// [`Error::H3MissingVaeTensor`], [`Error::H3BadVaeTensor`] or
/// [`Error::H3UnexpectedVaeTensor`].
pub fn check(header: &Header, items: &[Item], culprit: &mut String) -> Result<(), Error> {
    let mut known: HashSet<&str> = HashSet::new();
    for it in items {
        known.insert(&it.name);
        *culprit = it.name.clone();
        let e = header.get(&it.name).ok_or(Error::H3MissingVaeTensor)?;
        if e.dtype != DType::F32 || e.shape != it.part.shape {
            return Err(Error::H3BadVaeTensor);
        }
    }
    for name in header.keys() {
        *culprit = name.clone();
        let ours = name.starts_with("decoder.") || name.starts_with("post_quant_conv.");
        if ours && !known.contains(name.as_str()) && name != UNUSED {
            return Err(Error::H3UnexpectedVaeTensor);
        }
    }
    culprit.clear();
    Ok(())
}

/// The decoder side of one safetensors file: its parsed header, the plan's
/// items, the tensor bytes (image_decoder.zig:157).
pub struct Weights<'a> {
    pub header: Header,
    pub items: Vec<Item>,
    /// Where tensor bytes start in the file; the header's data offsets are
    /// relative to it.
    pub start: usize,
    pub bytes: &'a [u8],
}

/// The decoder's tensors of the safetensors file `file`, checked against
/// `plan` (image_decoder.zig:166).
///
/// # Errors
/// [`Error::H3BadVaeTensor`] for an unreadable file, or as [`check`].
pub fn weights(file: &[u8], plan: Plan) -> Result<Weights<'_>, Error> {
    if file.len() < 8 {
        return Err(Error::H3BadVaeTensor);
    }
    let declared = u64::from_le_bytes(file[0..8].try_into().expect("8 bytes"));
    let len = tensorfold_safetensors::header_size(declared, file.len() as u64)
        .map_err(|_| Error::H3BadVaeTensor)?;
    let text = std::str::from_utf8(&file[8..][..len]).map_err(|_| Error::H3BadVaeTensor)?;
    let header = parse_header(text, file.len() - 8 - len).map_err(|_| Error::H3BadVaeTensor)?;
    let items = plan.items();
    let mut culprit = String::new();
    if let Err(err) = check(&header, &items, &mut culprit) {
        eprintln!(
            "h3 image decoder: {culprit}: {err:?} (the decoder reads F32 tensors at the released shapes)"
        );
        return Err(err);
    }
    Ok(Weights {
        header,
        items,
        start: 8 + len,
        bytes: &file[8 + len..],
    })
}

/// The checked tensors of `w`, each F32 value rounded to bf16 in `out`,
/// `plan.total()` values (image_decoder.zig:180).
pub fn read(w: &Weights<'_>, out: &mut [u16]) {
    for it in &w.items {
        let e = &w.header[&it.name];
        let src = &w.bytes[e.start..e.end];
        for (i, o) in out[it.offset..][..count(it.part)].iter_mut().enumerate() {
            *o = bf16_round::bits(f32::from_le_bytes(
                src[4 * i..][..4].try_into().expect("4 bytes"),
            ));
        }
    }
}

/// Synthetic weights from `seed` for the self-tests: matrices by their
/// fan-in, gains near 1, small biases (image_decoder.zig:191). The draw is the
/// port's f64 `Random::float` narrowed to f32; synthetic weights feed
/// self-tests only.
pub fn synthetic(plan: Plan, seed: u64, out: &mut [u16]) {
    for (i, it) in plan.items().iter().enumerate() {
        let mut r = Random::new(seed.wrapping_add((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        let fan: f32 = if it.part.shape.len() > 1 {
            it.part.shape[1] as f32
        } else {
            1.0
        };
        for o in out[it.offset..][..count(it.part)].iter_mut() {
            let u = r.float() as f32 * 2.0 - 1.0;
            *o = bf16_round::bits(match it.part.fill {
                Fill::Matrix => u * (3.0 / fan).sqrt(),
                Fill::Bias => u * 0.1,
                Fill::Gain => 1.0 + u * 0.25,
                Fill::LayerScale => 0.3 + u * 0.2,
                Fill::Tokens => u * 1.5,
            });
        }
    }
}

/// A tile of h x w cells: both sides from 1 to 16 cells; its token count,
/// h * w + the suffix (image_decoder.zig:210).
///
/// # Errors
/// [`Error::H3UnsupportedVae`] for an empty or too wide tile.
pub fn tokens(h: usize, w: usize) -> Result<usize, Error> {
    if h == 0 || w == 0 || h > MOST_CELLS || w > MOST_CELLS {
        return Err(Error::H3UnsupportedVae);
    }
    Ok(h * w + SUFFIX)
}

/// What token `t` of a tile of `cells` cells holds (image_decoder.zig:216).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Token {
    Cell(usize),
    Register(usize),
    Zero,
}

/// The token at `t` (image_decoder.zig:218).
///
/// # Errors
/// [`Error::H3BadTokenIndex`] past the suffix.
pub fn token(t: usize, cells: usize) -> Result<Token, Error> {
    if t < cells {
        return Ok(Token::Cell(t));
    }
    if t < cells + vae::REGISTERS {
        return Ok(Token::Register(t - cells));
    }
    if t == cells + vae::REGISTERS {
        return Ok(Token::Zero);
    }
    Err(Error::H3BadTokenIndex)
}

/// Cell i's coordinate on an axis of n cells, 2 ((i + 0.5) / n) - 1: each
/// step in f32, then rounded to bf16 (image_decoder.zig:226).
#[must_use]
pub fn axis_id(i: usize, n: usize) -> f32 {
    let half = bf16_round::round32(i as f32 + 0.5);
    let unit = bf16_round::round32(half / n as f32);
    bf16_round::round32(2.0 * unit - 1.0)
}

/// An axis's 8 inverse frequencies, 1 / theta^(j * 4 / 32): the power rounded
/// to f32, then its f32 reciprocal (image_decoder.zig:233).
#[must_use]
pub fn inverse_frequencies(theta: f32) -> [f32; vae::AXIS_FREQS] {
    std::array::from_fn(|j| {
        let e = (j * 4) as f32 / vae::ROTATED as f32;
        let p: f32 = f64::from(theta).powf(f64::from(e)) as f32;
        1.0 / p
    })
}

/// A token's 32 angles, [h-axis 8 | w-axis 8] twice: 2 pi times the id
/// rounded to bf16, times each frequency in f32 (image_decoder.zig:244).
#[must_use]
pub fn angles(row_id: f32, col_id: f32, inv: [f32; vae::AXIS_FREQS]) -> [f32; vae::ROTATED] {
    let mut out = [0f32; vae::ROTATED];
    let base = [
        bf16_round::round32(TWO_PI * row_id),
        bf16_round::round32(TWO_PI * col_id),
    ];
    for (ax, b) in base.iter().enumerate() {
        for (j, f) in inv.iter().enumerate() {
            out[ax * vae::AXIS_FREQS + j] = b * f;
            out[vae::ROTATED / 2 + ax * vae::AXIS_FREQS + j] = b * f;
        }
    }
    out
}

/// f32 cosine or sine of an f32 angle, rounded to bf16 bits
/// (image_decoder.zig:255).
fn trig(v: f32, cos: bool) -> u16 {
    let x = f64::from(v);
    let r: f32 = if cos { x.cos() as f32 } else { x.sin() as f32 };
    bf16_round::bits(r)
}

/// A tile's cos and sin tables [tokens, 32] in bf16: its cells row-major,
/// then the suffix at (0, 0) (image_decoder.zig:262).
///
/// # Errors
/// [`Error::H3BadRotary`] for a wrong table length, or a tile refusal.
pub fn rotary(
    h: usize,
    w: usize,
    theta: f32,
    cos: &mut [u16],
    sin: &mut [u16],
) -> Result<(), Error> {
    let n = tokens(h, w)?;
    if cos.len() != n * vae::ROTATED || sin.len() != cos.len() {
        return Err(Error::H3BadRotary);
    }
    let inv = inverse_frequencies(theta);
    for t in 0..n {
        let ids: [f32; 2] = match token(t, h * w)? {
            Token::Cell(c) => [axis_id(c / w, h), axis_id(c % w, w)],
            Token::Register(_) | Token::Zero => [0.0, 0.0],
        };
        for (i, v) in angles(ids[0], ids[1], inv).iter().enumerate() {
            cos[t * vae::ROTATED + i] = trig(*v, true);
            sin[t * vae::ROTATED + i] = trig(*v, false);
        }
    }
    Ok(())
}

/// proj_out's rows [h * w, 768] (bf16 bits) to a tile's pixels
/// [3, 16 h, 16 w]: a row is colour, then row, then column
/// (image_decoder.zig:279).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for mismatched lengths.
pub fn unpatchify(rows: &[u16], h: usize, w: usize, out: &mut [f32]) -> Result<(), Error> {
    let side = vae::CELL_PIXELS;
    if rows.len() != h * w * PATCH || out.len() != rows.len() {
        return Err(Error::H3BadLatentLength);
    }
    let pw = w * side;
    let plane = h * side * pw;
    for r in 0..h {
        for c in 0..w {
            for ch in 0..3 {
                for y in 0..side {
                    for x in 0..side {
                        let v = rows[(r * w + c) * PATCH + (ch * side + y) * side + x];
                        out[ch * plane + (r * side + y) * pw + c * side + x] = bf16_round::value(v);
                    }
                }
            }
        }
    }
    Ok(())
}

/// A latent's tiles under `c`: both axes' spans and the cells a tile side,
/// every tile the same size (image_decoder.zig:291).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tiles {
    pub rows: Vec<vae::Span>,
    pub cols: Vec<vae::Span>,
    pub h: usize,
    pub w: usize,
}

/// One tile's place (image_decoder.zig:302).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileAt {
    pub row: usize,
    pub col: usize,
    pub r: usize,
    pub c: usize,
}

impl Tiles {
    #[must_use]
    pub fn total(&self) -> usize {
        self.rows.len() * self.cols.len()
    }

    /// Tile k in row-major order: its first latent cell (row, column) and its
    /// place in the assembly (image_decoder.zig:302).
    #[must_use]
    pub fn at(&self, k: usize) -> TileAt {
        let r = k / self.cols.len();
        let c = k % self.cols.len();
        TileAt {
            row: self.rows[r].start / vae::CELL_PIXELS,
            col: self.cols[c].start / vae::CELL_PIXELS,
            r,
            c,
        }
    }
}

/// A latent of `rows` x `columns` cells (at most 2^24) in tiles of at most 16
/// cells a side (image_decoder.zig:310).
///
/// # Errors
/// [`Error::H3BadPictureGrid`] for an empty or too large grid,
/// [`Error::H3BadTiles`] from the split, or [`Error::H3UnsupportedVae`] for a
/// tile side past 16 cells.
pub fn tiles(c: &vae::Config, rows: usize, columns: usize) -> Result<Tiles, Error> {
    if rows == 0 || columns == 0 {
        return Err(Error::H3BadPictureGrid);
    }
    if geometry::product(&[rows, columns])? > 1 << 24 {
        return Err(Error::H3BadPictureGrid);
    }
    let r = vae::split(rows * vae::CELL_PIXELS, c.tile, c.overlap)?;
    let k = vae::split(columns * vae::CELL_PIXELS, c.tile, c.overlap)?;
    let out = Tiles {
        h: r[0].len / vae::CELL_PIXELS,
        w: k[0].len / vae::CELL_PIXELS,
        rows: r,
        cols: k,
    };
    let _ = tokens(out.h, out.w)?;
    Ok(out)
}

/// A latent file's float count: 24 x rows x columns (image_decoder.zig:321).
///
/// # Errors
/// An overflow.
pub fn latent_length(rows: usize, columns: usize) -> Result<usize, Error> {
    Ok(geometry::product(&[CHANNELS, rows, columns])?)
}

/// A requested picture size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub width: usize,
    pub height: usize,
}

/// `WIDTHxHEIGHT`, each side from 1 to 65,536 pixels (image_decoder.zig:328).
///
/// # Errors
/// [`Error::H3BadPictureSize`] for a missing `x`, a non-number or a side out
/// of range.
pub fn size(text: &str) -> Result<Size, Error> {
    let (w, h) = text.split_once('x').ok_or(Error::H3BadPictureSize)?;
    let w: usize = w.parse().map_err(|_| Error::H3BadPictureSize)?;
    let h: usize = h.parse().map_err(|_| Error::H3BadPictureSize)?;
    if w == 0 || h == 0 || w > 65536 || h > 65536 {
        return Err(Error::H3BadPictureSize);
    }
    Ok(Size {
        width: w,
        height: h,
    })
}

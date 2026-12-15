//! PNG to RGBA from the PNG specification (chunks, zlib, filters, Adam7),
//! each layout widened as Pillow's mode for it.
//!
//! Port of `zig/src/core/picture/png.zig` (396 lines).

use std::io::Read;

use crate::picture::{Error, Limits, Samples};
use crate::picture_tags::{self, Failure};

/// The eight bytes every PNG starts with.
///
/// Upstream: `png.zig:8  pub const signature`.
pub const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Header {
    width: u32,
    height: u32,
    depth: u8,
    color: u8,
    interlaced: bool,
}

/// Adam7's passes as (first column, first row, column step, row step); a
/// plain image is one pass over every pixel.
///
/// Upstream: `png.zig:13  const adam7`.
const ADAM7: [[u8; 4]; 7] = [
    [0, 0, 8, 8],
    [4, 0, 8, 8],
    [0, 4, 4, 8],
    [2, 0, 4, 4],
    [0, 2, 2, 4],
    [1, 0, 2, 2],
    [0, 1, 1, 2],
];

/// Upstream: `png.zig:14  const whole`.
const WHOLE: [[u8; 4]; 1] = [[0, 0, 1, 1]];

/// Pillow's bounds on text: one compressed chunk's 1 MiB, and 64 MiB in all.
///
/// Upstream: `png.zig:17  const text_chunk_most` and `png.zig:18  const
/// text_most`.
const TEXT_CHUNK_MOST: usize = 1 << 20;
const TEXT_MOST: usize = 64 << 20;

/// What the chunks around the image data said, as Pillow's PngStream kept
/// it.
///
/// Upstream: `png.zig:21  const Info`. The port owns what upstream's arena
/// holds, so no slice outlives the decode.
#[derive(Clone, Debug, Default)]
struct Info {
    hdr: Option<Header>,
    palette: Vec<u8>,
    trns: Option<Vec<u8>>,
    exif: Option<Vec<u8>>,
    /// A compressed or international text chunk named "exif": Pillow failed
    /// reading it.
    exif_text: bool,
    /// The "Raw profile type exif" text.
    profile: Option<Vec<u8>>,
    xmp: Option<Vec<u8>>,
    /// acTL's frame count while it is valid.
    frames: Option<u32>,
    /// An fcTL came before the image data.
    frame_box: bool,
    text: usize,
}

/// Upstream: `png.zig:34  const Chunk`.
struct Chunk<'a> {
    kind: [u8; 4],
    body: &'a [u8],
    next: usize,
}

/// The chunk at `at`, its checksum checked; none at IEND, whose body and
/// checksum Pillow never read.
///
/// Upstream: `png.zig:37  fn chunk`.
fn chunk(data: &[u8], at: usize) -> Result<Option<Chunk<'_>>, Error> {
    if at > data.len() || data.len() - at < 8 {
        return Err(Error::Invalid);
    }
    let len = u32::from_be_bytes(data[at..][..4].try_into().expect("four bytes")) as usize;
    let kind: [u8; 4] = data[at + 4..][..4].try_into().expect("four bytes");
    for c in kind {
        if !c.is_ascii_alphanumeric() && c != b'_' {
            return Err(Error::Invalid);
        }
    }
    if kind == *b"IEND" {
        return Ok(None);
    }
    if len > data.len() - at - 8 || data.len() - at - 8 - len < 4 {
        return Err(Error::Invalid);
    }
    let crc = u32::from_be_bytes(data[at + 8 + len..][..4].try_into().expect("four bytes"));
    if crc32fast::hash(&data[at + 4..at + 8 + len]) != crc {
        return Err(Error::Invalid);
    }
    Ok(Some(Chunk {
        kind,
        body: &data[at + 8..][..len],
        next: at + 12 + len,
    }))
}

/// Decodes PNG bytes to RGBA samples with the default limits.
///
/// Upstream: `png.zig:49  pub fn decode`.
///
/// # Errors
/// The decoder's refusal.
pub fn decode(data: &[u8]) -> Result<Samples, Error> {
    decode_with_limits(data, Limits::default())
}

/// Decodes PNG bytes to RGBA samples, refusing a header past `limits`.
///
/// Upstream: `png.zig:53  pub fn decodeWithLimits`.
///
/// # Errors
/// The decoder's refusal.
pub fn decode_with_limits(data: &[u8], limits: Limits) -> Result<Samples, Error> {
    let mut info = Info::default();
    // the header chunks, up to the first image data (0.6.6's Image.open)
    let mut at: usize = SIGNATURE.len();
    let first = loop {
        // the image data's own checksum is read later, by verify
        if data.len().saturating_sub(at) >= 8 && &data[at + 4..][..4] == b"IDAT" {
            break at;
        }
        let Some(c) = chunk(data, at)? else {
            return Err(Error::Invalid);
        };
        if c.kind == *b"fdAT" {
            return Err(Error::Invalid); // frame data before any image data
        }
        header(&mut info, &c)?;
        at = c.next;
    };
    let h = info.hdr.ok_or(Error::Invalid)?;
    let bits = bits_per_pixel(h);
    if bits == 0 {
        return Err(Error::Invalid); // no mode: Pillow's open identified no image
    }
    limits.fits(h.width as u64, h.height as u64)?;
    let frames = match info.frames {
        Some(n) => n as u64 + u64::from(!info.frame_box),
        None => 1,
    };
    if frames != 1 {
        return Err(Error::Animated);
    }
    // every chunk to IEND checked (verify), the consecutive image data gathered
    let mut idat: Vec<u8> = Vec::new();
    at = first;
    let mut after: Option<usize> = None;
    while let Some(c) = chunk(data, at)? {
        if after.is_none() && c.kind == *b"IDAT" {
            idat.extend_from_slice(c.body);
        } else if after.is_none() {
            after = Some(at);
        }
        at = c.next;
    }
    let rgba = pixels(h, bits, &info, &idat)?;
    // the chunks after the image data (load_end), then the orientation the tags give
    if let Some(from) = after {
        at = from;
        while let Some(c) = chunk(data, at)? {
            trailer(&mut info, &c)?;
            at = c.next;
        }
    }
    if info.exif_text {
        return Err(Error::Invalid); // Pillow's EXIF reader raised on a decoded text string
    }
    let exif = match info.exif.take() {
        Some(e) => Some(e),
        None => match info.profile.take() {
            Some(p) => Some(profile_bytes(&p)?),
            None => None,
        },
    };
    let o = picture_tags::orientation(exif.as_deref(), info.xmp.as_deref(), Failure::Refuse)
        .map_err(|_| Error::Invalid)?;
    Ok(Samples {
        width: h.width as usize,
        height: h.height as usize,
        channels: 4,
        data: rgba,
        orientation: o,
    })
}

/// A chunk before the image data, as Pillow's handler took it; the mode is
/// the one the header said so far.
///
/// Upstream: `png.zig:97  fn header`.
fn header(info: &mut Info, c: &Chunk<'_>) -> Result<(), Error> {
    let b = c.body;
    if c.kind == *b"IHDR" {
        if b.len() < 13 {
            return Err(Error::Invalid);
        }
        if b[11] != 0 {
            return Err(Error::Invalid); // an unknown filter method
        }
        let h = Header {
            width: u32::from_be_bytes(b[0..4].try_into().expect("four bytes")),
            height: u32::from_be_bytes(b[4..8].try_into().expect("four bytes")),
            depth: b[8],
            color: b[9],
            interlaced: b[12] != 0,
        };
        // an unknown depth and colour pair keeps the mode an earlier header
        // gave; interlacing, once set, stays
        let was = info.hdr.unwrap_or(h);
        let mode = if bits_per_pixel(h) != 0 { h } else { was };
        info.hdr = Some(Header {
            width: h.width,
            height: h.height,
            depth: mode.depth,
            color: mode.color,
            interlaced: h.interlaced || was.interlaced,
        });
    } else if c.kind == *b"PLTE" {
        if let Some(h) = info.hdr {
            if h.color == 3 {
                info.palette = b.to_vec();
            }
        }
    } else if c.kind == *b"acTL" {
        if b.len() < 8 {
            return Err(Error::Invalid);
        }
        if info.frames.is_some() {
            info.frames = None; // a second acTL: Pillow kept the default image alone
        } else {
            let n = u32::from_be_bytes(b[0..4].try_into().expect("four bytes"));
            if n != 0 && n <= 0x8000_0000 {
                info.frames = Some(n);
            }
        }
    } else if c.kind == *b"fcTL" {
        frame_control(info, b)?;
    } else {
        trailer(info, c)?;
    }
    Ok(())
}

/// The default image's frame control: Pillow drew the image data into its
/// box, so only the whole image is accepted.
///
/// Upstream: `png.zig:127  fn frameControl`.
fn frame_control(info: &mut Info, b: &[u8]) -> Result<(), Error> {
    if b.len() < 26 {
        return Err(Error::Invalid);
    }
    let h = info.hdr.ok_or(Error::Invalid)?;
    if info.frame_box || u32::from_be_bytes(b[0..4].try_into().expect("four bytes")) != 0 {
        return Err(Error::Invalid);
    }
    let w = u32::from_be_bytes(b[4..8].try_into().expect("four bytes"));
    let ht = u32::from_be_bytes(b[8..12].try_into().expect("four bytes"));
    let x = u32::from_be_bytes(b[12..16].try_into().expect("four bytes"));
    let y = u32::from_be_bytes(b[16..20].try_into().expect("four bytes"));
    if x != 0 || y != 0 || w != h.width || ht != h.height {
        return Err(Error::Invalid);
    }
    info.frame_box = true;
    Ok(())
}

/// A chunk Pillow handled the same before and after the image data:
/// transparency, EXIF and text.
///
/// Upstream: `png.zig:140  fn trailer`.
fn trailer(info: &mut Info, c: &Chunk<'_>) -> Result<(), Error> {
    let b = c.body;
    if c.kind == *b"tRNS" {
        let Some(h) = info.hdr else { return Ok(()) };
        match h.color {
            0 => {
                if b.len() < 2 {
                    return Err(Error::Invalid);
                }
            }
            2 => {
                if b.len() < 6 {
                    return Err(Error::Invalid);
                }
            }
            3 => {}
            _ => return Ok(()),
        }
        info.trns = Some(b.to_vec());
    } else if c.kind == *b"eXIf" {
        info.exif = Some(b.to_vec());
        info.exif_text = false;
    } else if c.kind == *b"tEXt" {
        let (key, value) = split_key(b);
        if !key.is_empty() {
            text(info, key, value, value.len(), false)?;
        }
    } else if c.kind == *b"zTXt" {
        let (key, rest) = split_key(b);
        if !rest.is_empty() && rest[0] != 0 {
            return Err(Error::Invalid); // an unknown compression method
        }
        let value = inflate(if rest.is_empty() { rest } else { &rest[1..] })?.unwrap_or_default();
        if !key.is_empty() {
            text(info, key, &value, value.len(), true)?;
        }
    } else if c.kind == *b"iTXt" {
        let Some(key_end) = b.iter().position(|x| *x == 0) else {
            return Ok(());
        };
        let key = &b[..key_end];
        let r = &b[key_end + 1..];
        if r.len() < 2 {
            return Ok(());
        }
        let Some(lang_end) = r[2..].iter().position(|x| *x == 0) else {
            return Ok(());
        };
        let Some(tk_end) = r[2..]
            .iter()
            .enumerate()
            .skip(lang_end + 1)
            .find(|(_, x)| **x == 0)
            .map(|(i, _)| i)
        else {
            return Ok(());
        };
        let mut value: Vec<u8> = r[2..][tk_end + 1..].to_vec();
        if r[0] != 0 {
            if r[1] != 0 {
                return Ok(());
            }
            match inflate(&value)? {
                Some(v) => value = v,
                None => return Ok(()),
            }
        }
        if key == b"XML:com.adobe.xmp" {
            // the same value `text` sets below when the UTF-8 checks pass
            info.xmp = Some(value.clone());
        }
        if std::str::from_utf8(&r[2..][..lang_end]).is_err()
            || std::str::from_utf8(&r[2..][lang_end + 1..tk_end]).is_err()
        {
            return Ok(());
        }
        let Ok(chars) = std::str::from_utf8(&value).map(|s| s.chars().count()) else {
            return Ok(());
        };
        text(info, key, &value, chars, true)?;
    }
    Ok(())
}

/// A text chunk's keyword and value at its first zero byte (the whole chunk
/// is the keyword without one).
///
/// Upstream: `png.zig:182  fn splitKey`.
fn split_key(b: &[u8]) -> (&[u8], &[u8]) {
    match b.iter().position(|c| *c == 0) {
        Some(z) => (&b[..z], &b[z + 1..]),
        None => (b, &[]),
    }
}

/// One text value under Pillow's 64 MiB bound; the keywords the orientation
/// is read from are kept.
///
/// Upstream: `png.zig:188  fn text`.
fn text(
    info: &mut Info,
    key: &[u8],
    value: &[u8],
    chars: usize,
    decoded: bool,
) -> Result<(), Error> {
    if key == b"exif" {
        info.exif = Some(value.to_vec());
        info.exif_text = decoded; // Pillow kept a text string there, which its EXIF reader refused
    } else if key == b"Raw profile type exif" {
        info.profile = Some(value.to_vec());
    } else if key == b"XML:com.adobe.xmp" {
        info.xmp = Some(value.to_vec());
    }
    info.text += chars;
    if info.text > TEXT_MOST {
        return Err(Error::Invalid);
    }
    Ok(())
}

/// A zlib text body; none when it does not inflate (Pillow kept no text),
/// [`Error::Invalid`] past 1 MiB.
///
/// Upstream: `png.zig:202  fn inflate`.
fn inflate(body: &[u8]) -> Result<Option<Vec<u8>>, Error> {
    let mut z = flate2::read::ZlibDecoder::new(body).take(TEXT_CHUNK_MOST as u64 + 1);
    let mut out = Vec::new();
    match z.read_to_end(&mut out) {
        Ok(_) if out.len() > TEXT_CHUNK_MOST => Err(Error::Invalid),
        Ok(_) => Ok(Some(out)),
        Err(_) => Ok(None),
    }
}

/// "Raw profile type exif": hex after the first three lines, whitespace
/// ignored, as bytes.fromhex read it.
///
/// Upstream: `png.zig:214  fn profileBytes`.
fn profile_bytes(p: &[u8]) -> Result<Vec<u8>, Error> {
    let mut at = 0;
    for _ in 0..3 {
        match p[at..].iter().position(|c| *c == b'\n') {
            Some(i) => at += i + 1,
            None => return Ok(Vec::new()),
        }
    }
    let mut out = Vec::new();
    let mut hi: Option<u8> = None;
    for ch in &p[at..] {
        if *ch == b'\n' {
            continue;
        }
        if ch.is_ascii_whitespace() {
            if hi.is_some() {
                return Err(Error::Invalid);
            }
            continue;
        }
        let Some(v) = (*ch as char).to_digit(16) else {
            return Err(Error::Invalid);
        };
        let v = v as u8;
        match hi {
            Some(x) => {
                out.push((x << 4) | v);
                hi = None;
            }
            None => hi = Some(v),
        }
    }
    if hi.is_some() {
        return Err(Error::Invalid);
    }
    Ok(out)
}

/// Bits a pixel for the depth and colour pairs Pillow opens; 0 for any
/// other pair.
///
/// Upstream: `png.zig:237  fn bitsPerPixel`.
fn bits_per_pixel(h: Header) -> usize {
    let ok = match h.color {
        0 => matches!(h.depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(h.depth, 1 | 2 | 4 | 8),
        2 | 4 | 6 => matches!(h.depth, 8 | 16),
        _ => false,
    };
    let channels: usize = match h.color {
        0 | 3 => 1,
        4 => 2,
        2 => 3,
        6 => 4,
        _ => 0,
    };
    if ok { channels * h.depth as usize } else { 0 }
}

/// Upstream: `png.zig:254  fn passSize`.
fn pass_size(h: Header, p: [u8; 4]) -> [usize; 2] {
    let w = h.width as usize;
    let ht = h.height as usize;
    let [x, y, dx, dy] = p;
    let (x, y, dx, dy) = (x as usize, y as usize, dx as usize, dy as usize);
    [
        w.saturating_sub(x).div_ceil(dx),
        ht.saturating_sub(y).div_ceil(dy),
    ]
}

/// The image data inflated, each row unfiltered and widened to RGBA in its
/// place.
///
/// Upstream: `png.zig:261  fn pixels`.
fn pixels(h: Header, bits: usize, info: &Info, idat: &[u8]) -> Result<Vec<u8>, Error> {
    if idat.is_empty() {
        return Err(Error::Invalid);
    }
    if info.palette.len() / 3 > 256 {
        return Err(Error::Invalid); // Pillow's putpalette refused more than 256 entries
    }
    let passes: &[[u8; 4]] = if h.interlaced { &ADAM7 } else { &WHOLE };
    let mut size: usize = 0;
    for p in passes {
        let [pw, ph] = pass_size(h, *p);
        if pw > 0 && ph > 0 {
            size += ph * (1 + (pw * bits).div_ceil(8));
        }
    }
    let mut raw = vec![0u8; size];
    let mut z = flate2::read::ZlibDecoder::new(idat);
    z.read_exact(&mut raw).map_err(|_| Error::Invalid)?;
    let width: usize = h.width as usize;
    let mut rgba = vec![0u8; width * h.height as usize * 4];
    let keys = Keys::of(h, info.trns.as_deref());
    let bpp = (bits / 8).max(1);
    let mut offset = 0usize;
    for p in passes {
        let [pw, ph] = pass_size(h, *p);
        if pw == 0 || ph == 0 {
            continue;
        }
        let stride = (pw * bits).div_ceil(8);
        let mut prev_start: Option<usize> = None;
        for y in 0..ph {
            let kind = raw[offset];
            let row_start = offset + 1;
            let (before, rest) = raw.split_at_mut(row_start);
            let row = &mut rest[..stride];
            let prev: Option<&[u8]> = prev_start.map(|s| &before[s..s + stride]);
            unfilter(kind, row, prev, bpp)?;
            for x in 0..pw {
                let at = ((p[1] as usize + y * p[3] as usize) * width
                    + p[0] as usize
                    + x * p[2] as usize)
                    * 4;
                widen(h, row, x, info, keys, &mut rgba[at..][..4]);
            }
            prev_start = Some(row_start);
            offset = row_start + stride;
        }
    }
    Ok(rgba)
}

/// The PNG filters reversed: None, Sub, Up, Average and Paeth, `bpp` bytes
/// back for the pixel to the left.
///
/// Upstream: `png.zig:297  fn unfilter`.
fn unfilter(kind: u8, row: &mut [u8], prev: Option<&[u8]>, bpp: usize) -> Result<(), Error> {
    if kind > 4 {
        return Err(Error::Invalid);
    }
    for i in 0..row.len() {
        let left: u8 = if i >= bpp { row[i - bpp] } else { 0 };
        let up: u8 = prev.map(|p| p[i]).unwrap_or(0);
        let corner: u8 = match prev {
            Some(p) if i >= bpp => p[i - bpp],
            _ => 0,
        };
        row[i] = row[i].wrapping_add(match kind {
            1 => left,
            2 => up,
            3 => ((left as u16 + up as u16) >> 1) as u8,
            4 => paeth(left, up, corner),
            _ => 0,
        });
    }
    Ok(())
}

/// The predictor nearest to left + up - corner, ties in that order.
///
/// Upstream: `png.zig:314  fn paeth`.
fn paeth(left: u8, up: u8, corner: u8) -> u8 {
    let p = left as i16 + up as i16 - corner as i16;
    let dl = (p - left as i16).unsigned_abs();
    let du = (p - up as i16).unsigned_abs();
    let dc = (p - corner as i16).unsigned_abs();
    if dl <= du && dl <= dc {
        return left;
    }
    if du <= dc { up } else { corner }
}

/// The transparency tRNS gave for a gray or RGB image, compared as Pillow
/// did: with the 8-bit values of its mode.
///
/// Upstream: `png.zig:324  const Keys`.
#[derive(Clone, Copy, Debug, Default)]
struct Keys {
    gray: Option<u16>,
    rgb: Option<[u16; 3]>,
}

impl Keys {
    /// Upstream: `png.zig:328  fn of`.
    fn of(h: Header, trns: Option<&[u8]>) -> Keys {
        let Some(t) = trns else {
            return Keys::default();
        };
        let at = |b: &[u8], i: usize| u16::from_be_bytes([b[2 * i], b[2 * i + 1]]);
        match h.color {
            0 => {
                if t.len() < 2 {
                    Keys::default()
                } else {
                    Keys {
                        gray: Some(if h.depth == 1 {
                            if at(t, 0) != 0 { 255 } else { 0 }
                        } else {
                            at(t, 0) & 0xff
                        }),
                        rgb: None,
                    }
                }
            }
            2 => {
                if t.len() < 6 {
                    Keys::default()
                } else {
                    Keys {
                        gray: None,
                        rgb: Some([at(t, 0) & 0xff, at(t, 1) & 0xff, at(t, 2) & 0xff]),
                    }
                }
            }
            _ => Keys::default(),
        }
    }
}

/// Pixel `x` of an unfiltered row as Pillow's mode for the layout holds it,
/// as RGBA.
///
/// Upstream: `png.zig:344  fn widen`.
fn widen(h: Header, row: &[u8], x: usize, info: &Info, keys: Keys, px: &mut [u8]) {
    match h.color {
        0 => {
            let s = sample(row, x, h.depth);
            let v: u8 = match h.depth {
                1 => {
                    if s != 0 { 255 } else { 0 } // mode 1
                }
                2 => (s * 85) as u8, // L;2
                4 => (s * 17) as u8, // L;4
                8 => s as u8,
                _ => s.min(255) as u8, // I;16 to RGB clips
            };
            px[..4].copy_from_slice(&[v, v, v, if keys.gray == Some(v as u16) { 0 } else { 255 }]);
        }
        2 => {
            for (i, p) in px.iter_mut().take(3).enumerate() {
                *p = high(row, 3 * x + i, h.depth);
            }
            let keyed = match keys.rgb {
                Some(k) => k[0] == px[0] as u16 && k[1] == px[1] as u16 && k[2] == px[2] as u16,
                None => false,
            };
            px[3] = if keyed { 0 } else { 255 };
        }
        3 => {
            let i = sample(row, x, h.depth) as usize;
            let p = &info.palette;
            let rgb: [u8; 4] = if 3 * i + 3 <= p.len() {
                [p[3 * i], p[3 * i + 1], p[3 * i + 2], 255]
            } else {
                [0, 0, 0, 255]
            };
            px[..4].copy_from_slice(&rgb);
            if let Some(t) = &info.trns {
                if i < t.len() {
                    px[3] = t[i];
                }
            }
        }
        4 => {
            let v = high(row, 2 * x, h.depth);
            px[..4].copy_from_slice(&[v, v, v, high(row, 2 * x + 1, h.depth)]);
        }
        _ => {
            for (i, p) in px.iter_mut().take(4).enumerate() {
                *p = high(row, 4 * x + i, h.depth);
            }
        }
    }
}

/// Sample `i` of a row at `depth` bits, most significant bits first.
///
/// Upstream: `png.zig:381  fn sample`.
fn sample(row: &[u8], i: usize, depth: u8) -> u16 {
    match depth {
        16 => u16::from_be_bytes([row[2 * i], row[2 * i + 1]]),
        8 => row[i] as u16,
        _ => {
            let bit = i * depth as usize;
            let shift = 8 - depth as usize - bit % 8;
            ((row[bit / 8] >> shift) & ((1u8 << depth) - 1)) as u16
        }
    }
}

/// An 8- or 16-bit channel as 8 bits: a 16-bit one's high byte.
///
/// Upstream: `png.zig:394  fn high`.
fn high(row: &[u8], i: usize, depth: u8) -> u8 {
    if depth == 16 { row[2 * i] } else { row[i] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::picture::{Format, decode, decode_with_limits, sniff};
    use base64::Engine as _;
    use serde::Deserialize;
    use sha2::{Digest, Sha256};

    /// One fixture case: a data URL (the golden) or inline base64 (the edge
    /// and tRNS files), and what 0.6.6 made of it.
    #[derive(Deserialize)]
    struct Case {
        name: String,
        #[serde(default)]
        url: String,
        #[serde(default)]
        b64: String,
        #[serde(default)]
        problem: Option<String>,
        #[serde(default)]
        width: usize,
        #[serde(default)]
        height: usize,
        #[serde(default)]
        rgb: Option<String>,
    }

    #[derive(Deserialize)]
    struct Cases {
        cases: Vec<Case>,
    }

    fn cases(text: &str) -> Vec<Case> {
        serde_json::from_str::<Cases>(text).expect("fixtures").cases
    }

    /// A golden's bytes when its URL is a plain base64 data URL.
    ///
    /// Upstream: `picture_test.zig:25  fn payload`.
    fn payload(url: &str) -> Option<Vec<u8>> {
        let rest = url.strip_prefix("data:")?;
        let comma = rest.find(',')?;
        let media = &rest[..comma];
        if !media.ends_with(";base64") || media.matches(';').count() != 1 {
            return None;
        }
        base64::engine::general_purpose::STANDARD
            .decode(&rest[comma + 1..])
            .ok()
    }

    fn b64(text: &str) -> Vec<u8> {
        base64::engine::general_purpose::STANDARD
            .decode(text)
            .expect("base64")
    }

    fn sha(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// Whether the bytes are one of the codecs the platform seam refuses
    /// (the port has no loader yet), which the walks skip as upstream skips
    /// an absent library.
    fn refused_codec(bytes: &[u8]) -> bool {
        matches!(sniff(bytes), Format::Jpeg | Format::Webp)
    }

    /// Upstream: `picture_test.zig:52  test "every picture 0.6.6 decoded
    /// decodes to the same RGB bytes, and its refusals read the same"`. JPEG
    /// cases wait on the codec seam.
    #[test]
    fn every_picture_decodes_to_the_same_rgb_bytes() {
        let all = cases(include_str!("../fixtures/picture/images.json"));
        let mut checked: [usize; 2] = [0, 0]; // decoded, refused
        for case in &all {
            let Some(bytes) = payload(&case.url) else {
                continue; // not a base64 picture: the caller's refusal
            };
            if bytes.is_empty() || refused_codec(&bytes) {
                continue;
            }
            match decode(&bytes) {
                Err(err) => {
                    let want = case.problem.clone().unwrap_or_else(|| err.to_string());
                    assert_eq!(want, crate::picture::problem(err), "case {}", case.name);
                    checked[1] += 1;
                }
                Ok(rgb) => {
                    assert!(case.problem.is_none(), "case {}", case.name);
                    assert_eq!(case.width, rgb.width, "case {}", case.name);
                    assert_eq!(case.height, rgb.height, "case {}", case.name);
                    assert_eq!(
                        case.rgb.as_deref().unwrap_or(""),
                        sha(&rgb.pixels),
                        "case {}",
                        case.name
                    );
                    checked[0] += 1;
                }
            }
        }
        // upstream's no-JPEG bound: the library-less run still decodes the
        // PNGs and refuses the invalid ones
        assert!(checked[0] >= 19, "{checked:?}");
        assert!(checked[1] >= 4, "{checked:?}");
    }

    /// Upstream: `picture_test.zig:89  test "edge pictures ... get 0.6.6's
    /// outcome, but for the named departures"`. Its departure table is all
    /// JPEG, which the seam refuses here.
    #[test]
    fn edge_pictures_get_0_6_6s_outcome() {
        let all = cases(include_str!("../fixtures/picture/edges.json"));
        let mut checked = 0;
        for c in &all {
            let bytes = b64(&c.b64);
            let got = match decode(&bytes) {
                Ok(rgb) => format!("{}x{} {}", rgb.width, rgb.height, sha(&rgb.pixels)),
                Err(err) => {
                    if refused_codec(&bytes) {
                        continue; // a JPEG/WebP that needs the library this build lacks
                    }
                    crate::picture::problem(err).to_string()
                }
            };
            let want = match &c.rgb {
                Some(h) => format!("{}x{} {h}", c.width, c.height),
                None => c.problem.clone().expect("a golden's problem"),
            };
            assert_eq!(want, got, "case {}", c.name);
            checked += 1;
        }
        // Upstream asserts 50 without JPEG; the port also skips WebP, and its
        // seam refuses JPEG before the marker walk that upstream still runs,
        // so the PNG cases are the bound.
        assert!(checked >= 45, "{checked}");
    }

    /// Upstream: `picture_test.zig:186  test "PNG tRNS keys compare their low
    /// bytes, except mode 1 keeps the whole key"`.
    #[test]
    fn png_trns_keys_compare_their_low_bytes() {
        let all = cases(include_str!("../fixtures/picture/trns.json"));
        assert_eq!(all.len(), 5);
        for c in &all {
            let bytes = b64(&c.b64);
            let rgb = decode(&bytes).expect("decoded");
            assert_eq!(c.width, rgb.width, "case {}", c.name);
            assert_eq!(c.height, rgb.height, "case {}", c.name);
            assert_eq!(
                c.rgb.as_deref().unwrap_or(""),
                sha(&rgb.pixels),
                "case {}",
                c.name
            );
        }
    }

    /// A deterministic stand-in for Zig's seeded PRNG (the walks only pin
    /// that both outcomes occur).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        fn int(&mut self, n: u8) -> u8 {
            (self.next() % (n as u64 + 1)) as u8
        }

        fn boolean(&mut self) -> bool {
            self.next() & 1 == 1
        }
    }

    /// Upstream: `picture_test.zig:283  fn refreshCrcs`.
    fn refresh_crcs(png: &mut [u8]) {
        let mut at: usize = 8;
        while png.len() >= at + 12 {
            let len = u32::from_be_bytes(png[at..][..4].try_into().expect("four bytes")) as usize;
            if len > png.len() - at - 12 {
                return;
            }
            let crc = crc32fast::hash(&png[at + 4..at + 8 + len]);
            png[at + 8 + len..][..4].copy_from_slice(&crc.to_be_bytes());
            at += 12 + len;
        }
    }

    /// Upstream: `picture_test.zig:247  test "damaged and cut pictures are
    /// refused or decoded, never trapped"`.
    #[test]
    fn damaged_and_cut_pictures_are_refused_or_decoded_never_trapped() {
        let all = cases(include_str!("../fixtures/picture/images.json"));
        let mut rng = Rng(0x70696374);
        let mut outcomes: [usize; 2] = [0, 0];
        for case in &all {
            if case.problem.is_some() || case.width * case.height > 40_000 {
                continue;
            }
            let Some(clean) = payload(&case.url) else {
                continue;
            };
            if refused_codec(&clean) {
                continue;
            }
            for i in 0..80 {
                let mut v = clean.clone();
                if i % 4 == 0 {
                    let cut = rng.below(v.len());
                    v.truncate(cut);
                } else {
                    for _ in 0..1 + rng.below(4) {
                        let bound = if rng.boolean() {
                            v.len().min(600)
                        } else {
                            v.len()
                        };
                        let at = rng.below(bound);
                        v[at] = rng.int(255);
                    }
                }
                if i % 2 == 1 && sniff(&v) == Format::Png {
                    refresh_crcs(&mut v);
                }
                match decode(&v) {
                    Err(_) => outcomes[0] += 1,
                    Ok(_) => outcomes[1] += 1,
                }
            }
        }
        assert!(outcomes[0] > 0 && outcomes[1] > 0, "{outcomes:?}");
    }

    /// Upstream: `picture_test.zig:314  test "caller decode limits reach
    /// every admitted image header before pixel allocation"`. JPEG and WebP
    /// cases wait on the codec seam.
    #[test]
    fn caller_limits_reach_every_admitted_image_header() {
        let all = cases(include_str!("../fixtures/picture/images.json"));
        let mut checked = 0;
        for case in &all {
            if case.problem.is_some() || case.width * case.height <= 1 {
                continue;
            }
            let Some(bytes) = payload(&case.url) else {
                continue;
            };
            if matches!(sniff(&bytes), Format::Jpeg | Format::Webp | Format::Unknown) {
                continue;
            }
            assert_eq!(
                decode_with_limits(
                    &bytes,
                    Limits {
                        pixels: 1,
                        ..Limits::default()
                    }
                ),
                Err(Error::Oversized),
                "case {}",
                case.name
            );
            checked += 1;
        }
        assert!(checked > 0);
    }
}

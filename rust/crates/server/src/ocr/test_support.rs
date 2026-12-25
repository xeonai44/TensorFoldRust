//! Test fixtures shared by the OCR module tests: PNG pages and the harness
//! reader's grammar (port of `zig/src/server/ocr/harness_test.zig`'s PNG and
//! parse helpers).

use tensorfold_engine::ocr::{Kind, OcrBlock, Quad};
use tensorfold_engine::vision::Size;

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &x in bytes {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// One PNG chunk: length, type, data and its CRC-32.
///
/// Upstream: `harness_test.zig:215  pub fn chunk`.
pub fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_in = Vec::with_capacity(4 + data.len());
    crc_in.extend_from_slice(kind);
    crc_in.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
}

/// An 8-bit RGB PNG of `w` x `h` (stored deflate blocks), each pixel's
/// colour from its position.
///
/// Upstream: `harness_test.zig:164  pub fn png`.
pub fn png(w: u32, h: u32) -> Vec<u8> {
    let mut raw = Vec::new();
    for y in 0..h {
        raw.push(0); // filter: none
        for x in 0..w {
            raw.push(x as u8);
            raw.push(y as u8);
            raw.push((x + y) as u8);
        }
    }
    let mut z = vec![0x78, 0x01];
    let mut rest = raw.as_slice();
    loop {
        let n = rest.len().min(65535);
        let len = n as u16;
        z.push(u8::from(n == rest.len()));
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(&rest[..n]);
        rest = &rest[n..];
        if rest.is_empty() {
            break;
        }
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut head = [0u8; 13];
    head[0..4].copy_from_slice(&w.to_be_bytes());
    head[4..8].copy_from_slice(&h.to_be_bytes());
    head[8..].copy_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &head);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", b"");
    out
}

/// A valid PNG with a tEXt chunk saying "%PDF-1.7" right after its header.
///
/// Upstream: `harness_test.zig:202  pub fn pngWithPdfText`.
pub fn png_with_pdf_text(w: u32, h: u32) -> Vec<u8> {
    let base = png(w, h);
    let after_ihdr = 8 + 12 + 13;
    let mut out = Vec::new();
    out.extend_from_slice(&base[..after_ihdr]);
    chunk(&mut out, b"tEXt", b"Comment\0%PDF-1.7");
    out.extend_from_slice(&base[after_ihdr..]);
    out
}

/// The harness reader's grammar: blocks split by "\n;;\n", each
/// "kind x0 y0 x1 y1" in frame pixels, a newline, its content.
///
/// Upstream: `harness_test.zig:100  fn parse`.
pub fn parse(src: &[u8], original: Size, frame: Size) -> Result<Vec<OcrBlock>, String> {
    if src.starts_with(b"!") {
        return Err("Unreadable".into());
    }
    let mut blocks: Vec<&[u8]> = Vec::new();
    let mut rest = src;
    loop {
        if let Some(i) = rest.windows(4).position(|w| w == b"\n;;\n") {
            blocks.push(&rest[..i]);
            rest = &rest[i + 4..];
        } else {
            blocks.push(rest);
            break;
        }
    }
    let mut out = Vec::new();
    for block in blocks {
        let nl = block
            .iter()
            .position(|&b| b == b'\n')
            .unwrap_or(block.len());
        let head = std::str::from_utf8(&block[..nl]).map_err(|_| "Unreadable".to_string())?;
        let mut words = head.split(' ');
        let kind_name = words.next().ok_or("Unreadable")?;
        let kind = Kind::parse(kind_name.as_bytes()).ok_or("Unreadable")?;
        let content = if nl < block.len() { &block[nl + 1..] } else { b"" };
        if kind == Kind::Page {
            out.push(OcrBlock {
                content: content.to_vec(),
                quad: None,
                kind,
            });
            continue;
        }
        let mut v = [0f32; 4];
        for x in &mut v {
            let w = words.next().ok_or("Unreadable")?;
            *x = w.parse::<f32>().map_err(|_| "Unreadable".to_string())?;
        }
        let sx = original.width as f32 / frame.width as f32;
        let sy = original.height as f32 / frame.height as f32;
        let x0 = v[0] * sx;
        let y0 = v[1] * sy;
        let x1 = v[2] * sx;
        let y1 = v[3] * sy;
        let quad: Quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
        out.push(OcrBlock {
            content: content.to_vec(),
            quad: Some(quad),
            kind,
        });
    }
    Ok(out)
}

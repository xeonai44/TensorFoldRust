//! PDF document input (--vision --vision-pdf): the pure selection, page
//! budget and size helpers the OCR routes share.
//!
//! Port of the pure parts of `zig/src/server/pdf.zig`: the constants, the
//! page budget, `Selection`, `maxPagesLimit`, `jpegSize` and `makeDataUrl`.
//! The PDFium worker and `renderPages`/`measurePages` are not ported here
//! (they need the platform PDFium library and the render worker; the OCR
//! page loop that calls them is gated on that seam).

/// `TENSORFOLD_LIBPDFIUM`: the library path override.
///
/// Upstream: `pdf.zig:14  pub const env`.
pub const ENV: &str = "TENSORFOLD_LIBPDFIUM";
/// Upstream: `pdf.zig:16  pub const max_pdf_bytes`.
pub const MAX_PDF_BYTES: usize = 32 << 20;
/// Upstream: `pdf.zig:17  pub const max_request_pixels`.
pub const MAX_REQUEST_PIXELS: u64 = 32 << 20;
/// Upstream: `pdf.zig:18  pub const default_max_pages`.
pub const DEFAULT_MAX_PAGES: u32 = 16;
/// Upstream: `pdf.zig:21  pub const off_message`.
pub const OFF_MESSAGE: &str =
    "PDF inputs are off on this server; start the server with --vision --vision-pdf";

/// The request-wide PDF/image render budget.
///
/// Upstream: `pdf.zig:23  pub const Budget`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    pub images_used: u32,
    pub pdf_pages_used: u32,
    pub encoded_bytes: usize,
    pub pixels_used: u64,
}

impl Budget {
    /// Counts one rendered page of `px` pixels and `len` JPEG bytes.
    ///
    /// Upstream: `pdf.zig:30  pub fn add`.
    pub fn add(&mut self, px: u64, len: usize) {
        self.pdf_pages_used += 1;
        self.images_used += 1;
        self.pixels_used += px;
        self.encoded_bytes += len;
    }
}

/// Configured page limit per request's PDFs (default 16, capped by the
/// engine's max_images).
///
/// Upstream: `pdf.zig:93  pub fn maxPagesLimit`.
pub fn max_pages_limit(max_images: u32) -> u32 {
    let cap = if max_images > 0 {
        max_images
    } else {
        DEFAULT_MAX_PAGES
    };
    let n = std::env::var("TENSORFOLD_MAX_PDF_PAGES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(DEFAULT_MAX_PAGES);
    n.min(cap)
}

/// Which pages `renderPages` renders, by 0-based index.
///
/// Upstream: `pdf.zig:181  pub const Selection`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selection {
    /// Every page; refused when the document has more (the page budget left).
    AllWithin(u32),
    /// The first n pages; the rest are dropped (PaddleX).
    First(u32),
    /// These indices, ascending and distinct; one past the last page is refused.
    List(Vec<u32>),
}

/// A baseline JPEG's frame header size, for a page image's dimensions.
///
/// Upstream: `pdf.zig:391  pub fn jpegSize`.
pub fn jpeg_size(bytes: &[u8]) -> Option<[u32; 2]> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut i: usize = 2;
    while i + 4 <= bytes.len() {
        if bytes[i] != 0xFF {
            return None;
        }
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        let marker = bytes[i];
        i += 1;
        if marker == 0xD8
            || marker == 0xD9
            || (0xD0..=0xD7).contains(&marker)
            || marker == 0x01
        {
            continue;
        }
        if i + 2 > bytes.len() {
            return None;
        }
        let seg_len = usize::from(u16::from_be_bytes([bytes[i], bytes[i + 1]]));
        if seg_len < 2 || i + seg_len > bytes.len() {
            return None;
        }
        if marker == 0xC0 || marker == 0xC1 || marker == 0xC2 {
            if seg_len < 7 {
                return None;
            }
            let h = u32::from(u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]));
            let w = u32::from(u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]));
            return if w > 0 && h > 0 { Some([w, h]) } else { None };
        }
        i += seg_len;
    }
    None
}

/// A `data:<mime>;base64,...` URL for `bytes`.
///
/// Upstream: `pdf.zig:415  pub fn makeDataUrl`.
pub fn make_data_url(mime: &str, bytes: &[u8]) -> String {
    let mut out = format!("data:{mime};base64,");
    out.push_str(&crate::image_progress::base64_encode(bytes));
    out
}

/// The two-page fixture PDF the OCR PDF tests use.
///
/// Upstream: `pdf.zig:434  pub const minimal_two_page_pdf`.
pub const MINIMAL_TWO_PAGE_PDF: &str = "%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >> endobj\n3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >> endobj\n4 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >> endobj\nxref\n0 5\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000121 00000 n \n0000000190 00000 n \ntrailer << /Size 5 /Root 1 0 R >>\nstartxref\n259\n%%EOF\n";

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: pins the baseline JPEG frame scan and the data URL prefix.
    #[test]
    fn jpeg_size_reads_a_baseline_frame_and_data_urls_are_base64() {
        let jpeg = b"\xff\xd8\xff\xc0\x00\x11\x08\x01\x02\x03\x04\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01";
        assert_eq!(jpeg_size(jpeg), Some([0x0304, 0x0102]));
        assert_eq!(jpeg_size(b"\xff\xd8"), None);
        assert_eq!(make_data_url("image/png", b"hi"), "data:image/png;base64,aGk=");
    }
}

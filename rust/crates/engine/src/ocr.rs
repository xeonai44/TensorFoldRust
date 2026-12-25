//! An engine's OCR reader (`Info.ocr`): its prompt and the parse from
//! generated text to Markdown blocks.
//!
//! Port of `zig/src/core/engine_ocr.zig` (54 lines). The Zig `parse` function
//! pointer becomes an object-safe [`Ocr`] trait, like [`crate::vision::Vision`];
//! the parser implementations that turn a model's text into blocks live with
//! the server/family code and use `tensorfold_core::ocr_html` for HTML tables.

use crate::vision::Size;

// The HTML table subset readers and the server share (`ocr_html.zig`) is
// ported in `tensorfold_core::ocr_html`; readers that parse table blocks use
// that module, keeping this crate dependency-free.

/// TL, TR, BR, BL of the text in its upright reading frame, in original-image
/// pixels (rotated text keeps its order).
///
/// Upstream: `engine_ocr.zig:9  pub const Quad`.
pub type Quad = [[f32; 2]; 4];

/// What a block holds; `Page` only for a `Geometry::None` reader (the whole
/// page's Markdown in one block).
///
/// Upstream: `engine_ocr.zig:12  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Text,
    Title,
    SectionHeader,
    List,
    Table,
    Formula,
    Code,
    Caption,
    Footnote,
    PageHeader,
    PageFooter,
    Picture,
    Page,
}

impl Kind {
    /// The tag name, as Zig's `@tagName` prints it.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Text => "text",
            Kind::Title => "title",
            Kind::SectionHeader => "section_header",
            Kind::List => "list",
            Kind::Table => "table",
            Kind::Formula => "formula",
            Kind::Code => "code",
            Kind::Caption => "caption",
            Kind::Footnote => "footnote",
            Kind::PageHeader => "page_header",
            Kind::PageFooter => "page_footer",
            Kind::Picture => "picture",
            Kind::Page => "page",
        }
    }

    /// `std.meta.stringToEnum(Kind, name)`: the tag's public name, else None.
    pub fn parse(name: &[u8]) -> Option<Kind> {
        Some(match name {
            b"text" => Kind::Text,
            b"title" => Kind::Title,
            b"section_header" => Kind::SectionHeader,
            b"list" => Kind::List,
            b"table" => Kind::Table,
            b"formula" => Kind::Formula,
            b"code" => Kind::Code,
            b"caption" => Kind::Caption,
            b"footnote" => Kind::Footnote,
            b"page_header" => Kind::PageHeader,
            b"page_footer" => Kind::PageFooter,
            b"picture" => Kind::Picture,
            b"page" => Kind::Page,
            _ => return None,
        })
    }
}

impl std::str::FromStr for Kind {
    type Err = ();
    fn from_str(s: &str) -> Result<Kind, ()> {
        Kind::parse(s.as_bytes()).ok_or(())
    }
}

/// The geometry a reader gives: none, or one quad a block.
///
/// Upstream: `engine_ocr.zig:29  pub const Geometry`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Geometry {
    #[default]
    None,
    Block,
}

/// One block of a page in reading order.
///
/// Upstream: `engine_ocr.zig:33  pub const OcrBlock`.
#[derive(Clone, Debug, PartialEq)]
pub struct OcrBlock {
    /// Normalized Markdown (docs/api.md OCR: Reader Markdown); empty only for
    /// a `Kind::Picture` block.
    pub content: Vec<u8>,
    /// None only for a reader whose geometry is `Geometry::None`.
    pub quad: Option<Quad>,
    pub kind: Kind,
}

/// The generated text does not follow the model's grammar.
///
/// Upstream: `engine_ocr.zig:40  pub const Error = error{Unreadable};`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Unreadable,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Unreadable")
    }
}

impl std::error::Error for Error {}

/// A reader/parser failure: the shared `Unreadable`, or a reader's own error
/// (the upstream parser returns `anyerror`).
pub type ParseError = Box<dyn std::error::Error + Send + Sync>;

/// OCR an engine serves: the prompt after the page image, and the reader of
/// the generated text.
///
/// Upstream: `engine_ocr.zig:43  pub const Ocr` (a data record with a `parse`
/// function pointer). The port uses a trait object so readers can own their
/// parser state; `parse` turns generated text into blocks in pixels of
/// `original`; `frame` is the tower input size the prepare step used.
pub trait Ocr: Send + Sync {
    /// Text parts that follow the image in the single user turn (may be empty).
    fn prompt(&self) -> &str;
    /// What geometry `parse` gives.
    fn geometry(&self) -> Geometry;
    /// Text to blocks in pixels of `original`; `frame` is the tower input size
    /// the prepare step used.
    ///
    /// # Errors
    /// [`Error::Unreadable`] when the model output does not follow its format,
    /// or the reader's own prepare/parse error.
    fn parse(&self, text: &[u8], original: Size, frame: Size) -> Result<Vec<OcrBlock>, ParseError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kind_names_round_trip_including_all_engine_kinds() {
        let all = [
            Kind::Text,
            Kind::Title,
            Kind::SectionHeader,
            Kind::List,
            Kind::Table,
            Kind::Formula,
            Kind::Code,
            Kind::Caption,
            Kind::Footnote,
            Kind::PageHeader,
            Kind::PageFooter,
            Kind::Picture,
            Kind::Page,
        ];
        for k in all {
            assert_eq!(Kind::parse(k.name().as_bytes()), Some(k));
        }
        assert_eq!(Kind::parse(b"Section-header"), None);
    }

    #[test]
    fn unreadable_is_a_std_error_and_picture_content_may_be_empty() {
        let err: ParseError = Box::new(Error::Unreadable);
        assert!(err.downcast_ref::<Error>() == Some(&Error::Unreadable));
        let block = OcrBlock {
            content: Vec::new(),
            quad: Some([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
            kind: Kind::Picture,
        };
        assert_eq!(block.kind, Kind::Picture);
        assert!(block.content.is_empty());
        assert_eq!(Geometry::default(), Geometry::None);
    }

    struct Dummy;
    impl Ocr for Dummy {
        fn prompt(&self) -> &str {
            "Read the page."
        }
        fn geometry(&self) -> Geometry {
            Geometry::Block
        }
        fn parse(&self, text: &[u8], _: Size, _: Size) -> Result<Vec<OcrBlock>, ParseError> {
            if text == b"!" {
                return Err(Box::new(Error::Unreadable));
            }
            Ok(vec![OcrBlock {
                content: text.to_vec(),
                quad: None,
                kind: Kind::Page,
            }])
        }
    }

    #[test]
    fn a_reader_trait_object_returns_blocks_or_unreadable() {
        let r = Dummy;
        assert_eq!(r.geometry(), Geometry::Block);
        assert_eq!(r.parse(b"hi", Size::default(), Size::default()).unwrap().len(), 1);
        assert!(r.parse(b"!", Size::default(), Size::default()).is_err());
    }
}

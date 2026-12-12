//! Exact architecture selection; never substitute a nearby GPU generation.
//!
//! Port of `zig/src/hip/code_object.zig` (36 lines).

/// One code object image: its exact architecture and bytes.
///
/// Upstream: `code_object.zig:4  pub const Image`. Upstream's `align(8)`
/// slice is a type-level alignment guarantee; a Rust slice's alignment is a
/// property of the data it borrows, so the bytes are taken as they come.
#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    pub arch: &'a str,
    pub bytes: &'a [u8],
}

/// Why a code object cannot be selected.
///
/// Upstream: `code_object.zig:5  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedArchitecture,
    InvalidImage,
    DuplicateArchitecture,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedArchitecture => "unsupported architecture",
            Error::InvalidImage => "invalid image",
            Error::DuplicateArchitecture => "duplicate architecture",
        })
    }
}

impl std::error::Error for Error {}

/// Selects `arch`'s image bytes exactly: an empty or unmatched architecture is
/// unsupported, a second match is a duplicate, and an empty image is invalid.
///
/// Upstream: `code_object.zig:7  pub fn select`.
///
/// # Errors
/// [`Error::UnsupportedArchitecture`] for an empty or unmatched `arch`;
/// [`Error::DuplicateArchitecture`] for a second matching image;
/// [`Error::InvalidImage`] for a matching image with no bytes.
pub fn select<'a>(images: &[Image<'a>], arch: &str) -> Result<&'a [u8], Error> {
    if arch.is_empty() {
        return Err(Error::UnsupportedArchitecture);
    }
    let mut selected: Option<&'a [u8]> = None;
    for image in images {
        if image.arch != arch {
            continue;
        }
        if selected.is_some() {
            return Err(Error::DuplicateArchitecture);
        }
        if image.bytes.is_empty() {
            return Err(Error::InvalidImage);
        }
        selected = Some(image.bytes);
    }
    selected.ok_or(Error::UnsupportedArchitecture)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors code_object.zig:19: code objects require an exact architecture
    /// match.
    #[test]
    fn code_objects_require_an_exact_architecture_match() {
        let a = [1u8];
        let b = [2u8];
        let images = [
            Image {
                arch: "gfx1150",
                bytes: &a,
            },
            Image {
                arch: "gfx1151",
                bytes: &b,
            },
        ];
        assert_eq!(select(&images, "gfx1151"), Ok(&b[..]));
        assert_eq!(
            select(&images, "gfx1201"),
            Err(Error::UnsupportedArchitecture)
        );
        assert_eq!(select(&images, ""), Err(Error::UnsupportedArchitecture));
        assert_eq!(
            select(&images, "gfx1151:xnack-"),
            Err(Error::UnsupportedArchitecture)
        );
    }

    /// Mirrors code_object.zig:29: ambiguous or empty code objects fail
    /// closed.
    #[test]
    fn ambiguous_or_empty_code_objects_fail_closed() {
        let a = [1u8];
        let duplicates = [
            Image {
                arch: "gfx1151",
                bytes: &a,
            },
            Image {
                arch: "gfx1151",
                bytes: &a,
            },
        ];
        assert_eq!(
            select(&duplicates, "gfx1151"),
            Err(Error::DuplicateArchitecture)
        );
        let empty: [u8; 0] = [];
        let images = [Image {
            arch: "gfx1151",
            bytes: &empty,
        }];
        assert_eq!(select(&images, "gfx1151"), Err(Error::InvalidImage));
    }
}

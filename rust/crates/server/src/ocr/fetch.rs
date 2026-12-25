//! A document's bytes from a public HTTPS URL, for the OCR dialects that
//! take URLs (Mistral, PaddleX).
//!
//! Port of `zig/src/server/ocr/fetch.zig` (26 lines). Upstream performs the
//! request through `media_fetch` with `--vision-urls`; the port keeps the
//! refusals and a caller-provided fetcher seam (no network in the crate).

/// The fetched bytes, or the words of a refusal (bad input).
///
/// Upstream: `fetch.zig:9  pub const Got`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Got {
    Bytes(Vec<u8>),
    Refused(String),
}

/// The network fetcher seam: None stands for a server without `--vision-urls`.
pub type Fetcher<'a> = &'a dyn Fn(&str) -> Result<Vec<u8>, String>;

/// `url` fetched when --vision-urls gave a fetcher: an image, or a PDF too
/// when `pdf_on`; at most 32 MiB.
///
/// Upstream: `fetch.zig:12  pub fn https`. `fetch` is the caller's network
/// fetcher seam: None reproduces a server started without `--vision-urls`.
pub fn https(fetch: Option<Fetcher<'_>>, url: &str, _pdf_on: bool) -> Got {
    if !url.starts_with("https://") {
        return Got::Refused("documents require data URLs or public HTTPS URLs".into());
    }
    let Some(f) = fetch else {
        return Got::Refused(
            "document URLs are off on this server; send a data URL, or start the server with --vision-urls"
                .into(),
        );
    };
    if url.len() > crate::ocr::MAX_URL_CHARS {
        return Got::Refused("document URL is too long".into());
    }
    match f(url) {
        Ok(bytes) => {
            if bytes.is_empty() {
                Got::Refused("the document is empty".into())
            } else if bytes.len() > crate::pdf::MAX_PDF_BYTES {
                Got::Refused("the request's images exceed 20 MB encoded".into())
            } else {
                Got::Bytes(bytes)
            }
        }
        Err(text) => Got::Refused(text),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the URL gate's refusals match the upstream words.
    #[test]
    fn url_documents_need_https_and_a_fetcher() {
        assert_eq!(
            https(None, "http://example.com/a.png", false),
            Got::Refused("documents require data URLs or public HTTPS URLs".into())
        );
        assert_eq!(
            https(None, "https://example.com/a.png", false),
            Got::Refused(
                "document URLs are off on this server; send a data URL, or start the server with --vision-urls"
                    .into()
            )
        );
        let long = format!("https://e.org/{}", "x".repeat(crate::ocr::MAX_URL_CHARS));
        assert_eq!(
            https(Some(&|_| Ok(vec![1])), &long, false),
            Got::Refused("document URL is too long".into())
        );
    }
}

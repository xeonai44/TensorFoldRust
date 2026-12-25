//! POST /v1/ocr and POST /ocr: the body read once, the /ocr dialect chosen
//! (docs/api.md OCR), then its handler.
//!
//! Port of `zig/src/server/ocr/route.zig` (122 lines): the pure dialect
//! selection (`select`, `mixed`, `mixed_parts`) is ported; the HTTP `post`
//! handler waits for the OCR routes to join the axum router.

use crate::multipart;
use crate::query;

/// The client contracts POST /ocr answers in.
///
/// Upstream: `route.zig:17  pub const Dialect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Paddlex,
    Doctr,
    Liteparse,
}

/// A chosen dialect, with the multipart parts when choosing it parsed them.
///
/// Upstream: `route.zig:20  pub const Selected`.
pub struct Selected<'a> {
    pub dialect: Dialect,
    pub parts: Option<Vec<multipart::Part<'a>>>,
}

/// A request no dialect takes: its status and message, sent in the OpenAI
/// error shape.
///
/// Upstream: `route.zig:23  pub const Refusal`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub status: u16,
    pub message: String,
}

/// Upstream: `route.zig:26  pub const Selection`.
pub enum Selection<'a> {
    Ok(Selected<'a>),
    Refused(Refusal),
}

fn refuse<'a>(status: u16, message: impl Into<String>) -> Selection<'a> {
    Selection::Refused(Refusal {
        status,
        message: message.into(),
    })
}

/// The /ocr dialect: `?format=` first, then the media type, then the
/// multipart part names (docs/api.md OCR).
///
/// Upstream: `route.zig:56  pub fn select`.
pub fn select<'a>(
    raw_path: &str,
    content_type: Option<&str>,
    body: &'a [u8],
) -> Selection<'a> {
    let format = match query::get(raw_path, "format") {
        Ok(v) => v,
        Err(query::Error::Malformed) => {
            return refuse(400, "the format query parameter is malformed");
        }
        Err(query::Error::Repeated) => {
            return refuse(400, "the format query parameter is repeated; send it once");
        }
    };
    if let Some(f) = format {
        let dialect = match f.as_ref() {
            b"paddlex" => Dialect::Paddlex,
            b"doctr" => Dialect::Doctr,
            b"liteparse" => Dialect::Liteparse,
            _ => return refuse(400, "format must be paddlex, doctr or liteparse"),
        };
        return Selection::Ok(Selected {
            dialect,
            parts: None,
        });
    }
    let ct = trim(content_type.unwrap_or("").as_bytes(), b" \t");
    if ct.is_empty() {
        let first = trim_start(body, b" \t\r\n");
        if first.first() == Some(&b'{') {
            return Selection::Ok(Selected {
                dialect: Dialect::Paddlex,
                parts: None,
            });
        }
        return refuse(
            415,
            "the request has no Content-Type; send JSON (PaddleX) or multipart/form-data (docTR, LiteParse)",
        );
    }
    let semi = ct.iter().position(|&b| b == b';').unwrap_or(ct.len());
    let media = trim(&ct[..semi], b" \t");
    let media_is = |name: &str| media.eq_ignore_ascii_case(name.as_bytes());
    if media_is("application/json")
        || (starts_ignore_case(media, b"application/") && ends_ignore_case(media, b"+json"))
    {
        return Selection::Ok(Selected {
            dialect: Dialect::Paddlex,
            parts: None,
        });
    }
    if !media_is("multipart/form-data") {
        return refuse(
            415,
            format!(
                "unsupported Content-Type {}; send JSON (PaddleX) or multipart/form-data (docTR, LiteParse)",
                String::from_utf8_lossy(media)
            ),
        );
    }
    let Some(bound) = multipart::boundary(ct) else {
        return refuse(400, "multipart/form-data needs a boundary parameter");
    };
    let parts = match multipart::parse(body, bound) {
        Ok(p) => p,
        Err(_) => return refuse(400, "the multipart body is malformed"),
    };
    if mixed(&parts) {
        return refuse(400, MIXED_PARTS);
    }
    let mut files = 0usize;
    let mut file = 0usize;
    for p in &parts {
        files += usize::from(p.name.as_ref() == b"files");
        file += usize::from(p.name.as_ref() == b"file");
    }
    if files > 0 {
        return Selection::Ok(Selected {
            dialect: Dialect::Doctr,
            parts: Some(parts),
        });
    }
    if file == 1 {
        return Selection::Ok(Selected {
            dialect: Dialect::Liteparse,
            parts: Some(parts),
        });
    }
    refuse(
        400,
        "a multipart OCR request needs one or more files parts (docTR) or exactly one file part (LiteParse)",
    )
}

/// The refusal for parts of both dialects: docTR would drop the `file` part
/// and LiteParse the `files` parts.
///
/// Upstream: `route.zig:108  pub const mixed_parts`.
pub const MIXED_PARTS: &str = "a multipart OCR request has both files parts (docTR) and a file part (LiteParse); send one kind";

/// Whether `parts` hold both `files` and `file` parts; refused on every
/// path, `?format=` included.
///
/// Upstream: `route.zig:112  pub fn mixed`.
pub fn mixed(parts: &[multipart::Part<'_>]) -> bool {
    let mut files = false;
    let mut file = false;
    for p in parts {
        files = files || p.name.as_ref() == b"files";
        file = file || p.name.as_ref() == b"file";
    }
    files && file
}

fn trim<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut a = 0;
    while a < s.len() && set.contains(&s[a]) {
        a += 1;
    }
    let mut b = s.len();
    while b > a && set.contains(&s[b - 1]) {
        b -= 1;
    }
    &s[a..b]
}

fn trim_start<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut a = 0;
    while a < s.len() && set.contains(&s[a]) {
        a += 1;
    }
    &s[a..]
}

fn starts_ignore_case(s: &[u8], prefix: &[u8]) -> bool {
    s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix)
}

fn ends_ignore_case(s: &[u8], suffix: &[u8]) -> bool {
    s.len() >= suffix.len() && s[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORM: &str = "multipart/form-data; boundary=XyZ";

    fn parts(names: &[&str]) -> Vec<u8> {
        let mut out = Vec::new();
        for n in names {
            out.extend_from_slice(
                format!(
                    "--XyZ\r\nContent-Disposition: form-data; name=\"{n}\"; filename=\"p.png\"\r\nContent-Type: image/png\r\n\r\nbytes\r\n"
                )
                .as_bytes(),
            );
        }
        out.extend_from_slice(b"--XyZ--\r\n");
        out
    }

    #[test]
    fn the_format_query_then_the_media_type_then_the_part_names_choose_the_dialect() {
        // upstream route_test.zig:17
        struct Case {
            path: &'static str,
            ct: Option<&'static str>,
            body: Vec<u8>,
            want: Option<Dialect>,
            status: u16,
        }
        let cases = vec![
            Case { path: "/ocr?format=liteparse", ct: Some("application/json"), body: vec![], want: Some(Dialect::Liteparse), status: 0 },
            Case { path: "/ocr?x=1&format=doctr", ct: None, body: vec![], want: Some(Dialect::Doctr), status: 0 },
            Case { path: "/ocr?format=tesseract", ct: Some("application/json"), body: vec![], want: None, status: 400 },
            Case { path: "/ocr?format=%zz", ct: Some("application/json"), body: vec![], want: None, status: 400 },
            Case { path: "/ocr?format=liteparse&format=liteparse", ct: Some(FORM), body: vec![], want: None, status: 400 },
            Case { path: "/ocr", ct: Some("application/json"), body: vec![], want: Some(Dialect::Paddlex), status: 0 },
            Case { path: "/ocr", ct: Some("Application/JSON; charset=utf-8"), body: vec![], want: Some(Dialect::Paddlex), status: 0 },
            Case { path: "/ocr", ct: Some("application/vnd.paddle+json"), body: vec![], want: Some(Dialect::Paddlex), status: 0 },
            Case { path: "/ocr", ct: None, body: b"  {\"file\": \"x\"}".to_vec(), want: Some(Dialect::Paddlex), status: 0 },
            Case { path: "/ocr", ct: None, body: b"file=x".to_vec(), want: None, status: 415 },
            Case { path: "/ocr", ct: Some("text/plain"), body: vec![], want: None, status: 415 },
            Case { path: "/ocr", ct: Some(FORM), body: parts(&["files", "files"]), want: Some(Dialect::Doctr), status: 0 },
            Case { path: "/ocr", ct: Some(FORM), body: parts(&["file", "files"]), want: None, status: 400 },
            Case { path: "/ocr", ct: Some(FORM), body: parts(&["file"]), want: Some(Dialect::Liteparse), status: 0 },
            Case { path: "/ocr", ct: Some(FORM), body: parts(&["file", "file"]), want: None, status: 400 },
            Case { path: "/ocr", ct: Some(FORM), body: parts(&["image"]), want: None, status: 400 },
            Case { path: "/ocr", ct: Some("multipart/form-data"), body: parts(&["file"]), want: None, status: 400 },
            Case { path: "/ocr", ct: Some(FORM), body: b"not multipart".to_vec(), want: None, status: 400 },
        ];
        for c in cases {
            match select(c.path, c.ct, &c.body) {
                Selection::Ok(s) => {
                    assert_eq!(Some(s.dialect), c.want);
                    if s.dialect != Dialect::Paddlex && c.status == 0 && !c.body.is_empty() {
                        assert!(s.parts.is_some());
                    }
                }
                Selection::Refused(r) => {
                    assert_eq!(None, c.want);
                    assert_eq!(r.status, c.status);
                }
            }
        }
    }

    #[test]
    fn files_and_file_parts_together_are_refused_on_every_path_the_format_query_included() {
        // upstream route_test.zig:57 (the dispatcher half is ported below as the
        // pure selection and envelope checks)
        let both = parts(&["files", "file"]);
        match select("/ocr", Some(FORM), &both) {
            Selection::Ok(_) => panic!("mixed parts accepted"),
            Selection::Refused(r) => {
                assert_eq!(r.status, 400);
                assert_eq!(r.message, MIXED_PARTS);
            }
        }
        // `?format=` chooses the dialect before parsing parts; the handler
        // parses them itself, so the mixed check belongs to the dialect
        // decoders below.
        for path in ["/ocr?format=doctr", "/ocr?format=liteparse"] {
            match select(path, Some(FORM), &both) {
                Selection::Ok(s) => {
                    assert!(s.parts.is_none(), "format query skips the parts parse");
                }
                Selection::Refused(_) => panic!("format query picks a dialect"),
            }
        }
        let mut fault = crate::ocr::types::Fault::default();
        let parts = multipart::parse(&both, b"XyZ").unwrap();
        assert!(matches!(crate::ocr::doctr::files(&parts, true, &mut fault), Err(crate::ocr::types::StepError::Faulted(_))));
        assert_eq!(fault.message, MIXED_PARTS);
        let mut fault = crate::ocr::types::Fault::default();
        assert!(matches!(crate::ocr::liteparse::decode(&parts, &mut fault), Err(crate::ocr::types::StepError::Faulted(_))));
        assert_eq!(fault.message, MIXED_PARTS);
    }

    #[test]
    fn ocr_answers_in_the_openai_shape_until_a_dialect_is_chosen() {
        // upstream route_test.zig:88 (pure refusals; the axum walk is skipped)
        let cases = [
            ("/ocr", Some("text/csv"), 415u16, "unsupported Content-Type text/csv"),
            ("/ocr/", Some(FORM), 400, "multipart body is malformed"),
        ];
        for (path, ct, status, says) in cases {
            match select(path, ct, b"{}") {
                Selection::Ok(_) => panic!("should refuse"),
                Selection::Refused(r) => {
                    assert_eq!(r.status, status);
                    assert!(r.message.contains(says), "{}", r.message);
                }
            }
        }
        match select("/ocr?format=liteparse&format=x", Some(FORM), b"{}") {
            Selection::Refused(r) => {
                assert_eq!(r.status, 400);
                assert_eq!(r.message, "the format query parameter is repeated; send it once");
            }
            Selection::Ok(_) => panic!("should refuse"),
        }
    }
}

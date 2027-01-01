//! Host mirrors of `zig/src/server/multipart_test.zig` (14 walks): boundaries,
//! part headers, line-break edges and limits. The three port-added tests in
//! `multipart.rs` stay beside the parser; these pin the upstream walks.

use super::multipart::{MAX_HEADER_BYTES, MAX_PARTS, Malformed, boundary, parse};
use std::borrow::Cow;

/// Upstream: `multipart_test.zig:8  fn parse`.
fn parse_bounded<'a>(body: &'a [u8]) -> Result<Vec<super::multipart::Part<'a>>, Malformed> {
    parse(body, b"XyZ")
}

/// Upstream: `multipart_test.zig:10` "boundary from quoted and token parameters".
#[test]
fn ocr_multipart_boundary_from_quoted_and_token_parameters() {
    assert_eq!(
        boundary(b"multipart/form-data; boundary=abc-123").unwrap(),
        b"abc-123"
    );
    assert_eq!(
        boundary(b"multipart/form-data;boundary=abc-123 ; charset=x").unwrap(),
        b"abc-123"
    );
    assert_eq!(
        boundary(b"multipart/form-data; BOUNDARY=\"a b:c\"").unwrap(),
        b"a b:c"
    );
    assert_eq!(
        boundary(b"multipart/form-data; x=\"y;boundary=z\"; boundary=q").unwrap(),
        b"q"
    );
    let seventy = vec![b'b'; 70];
    let header = [b"multipart/form-data; boundary=".as_slice(), &seventy].concat();
    assert_eq!(boundary(&header).unwrap(), &seventy[..]);
}

/// Upstream: `multipart_test.zig:19` "boundary refusals".
#[test]
fn ocr_multipart_boundary_refusals() {
    let too_long = vec![b'b'; 71];
    assert_eq!(boundary(b"multipart/form-data"), None);
    assert_eq!(boundary(b"multipart/form-data; charset=utf-8"), None);
    assert_eq!(
        boundary(&[b"multipart/form-data; boundary=".as_slice(), &too_long].concat()),
        None
    );
    assert_eq!(boundary(b"multipart/form-data; boundary="), None);
    assert_eq!(boundary(b"multipart/form-data; boundary=\"\""), None);
    assert_eq!(
        boundary(b"multipart/form-data; boundary=\"ends in space \""),
        None
    );
    assert_eq!(
        boundary(b"multipart/form-data; boundary=\"unterminated"),
        None
    );
    assert_eq!(boundary(b"multipart/form-data; boundary=a\"b"), None);
    assert_eq!(boundary(b"boundary=abc"), None);
}

/// Upstream: `multipart_test.zig:32` "CRLF parts with a preamble and an epilogue".
#[test]
fn ocr_multipart_crlf_parts_with_a_preamble_and_an_epilogue() {
    let body = b"preamble line\r\n--XyZ\r\n\
Content-Disposition: form-data; name=\"files\"; filename=\"a.jpg\"\r\n\
Content-Type: image/jpeg\r\n\r\n\
\xff\xd8\r\nbinary\r\n\
\r\n--XyZ\r\n\
Content-Disposition: form-data; name=language\r\n\r\n\
eng\r\n--XyZ--\r\nepilogue --XyZ\r\n";
    let parts = parse_bounded(body).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(&*parts[0].name, b"files");
    assert_eq!(parts[0].filename.as_deref(), Some(b"a.jpg".as_slice()));
    assert_eq!(parts[0].content_type, Some(b"image/jpeg".as_slice()));
    assert_eq!(parts[0].media.as_deref(), Some(b"image/jpeg".as_slice()));
    assert_eq!(parts[0].body, b"\xff\xd8\r\nbinary\r\n");
    assert_eq!(&*parts[1].name, b"language");
    assert_eq!(parts[1].filename, None);
    assert_eq!(parts[1].content_type, None);
    assert_eq!(parts[1].media, None);
    assert_eq!(parts[1].body, b"eng");
    let base = body.as_ptr() as usize;
    let at = parts[0].body.as_ptr() as usize;
    assert!(at > base && at < base + body.len());
}

/// Upstream: `multipart_test.zig:57` "bare LF delimiters and headers".
#[test]
fn ocr_multipart_bare_lf_delimiters_and_headers() {
    let body = b"--XyZ\ncontent-disposition: form-data; name=\"file\"; filename=\"p.png\"\n\
CONTENT-TYPE: image/png\n\nPNG\n--XyZ \t\ncontent-disposition: form-data; name=empty\n\n\n--XyZ--";
    let parts = parse_bounded(body).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].body, b"PNG");
    assert_eq!(parts[0].media.as_deref(), Some(b"image/png".as_slice()));
    assert_eq!(&*parts[1].name, b"empty");
    assert_eq!(parts[1].body, b"");
}

/// Upstream: `multipart_test.zig:70` "an empty body right after the header block".
#[test]
fn ocr_multipart_an_empty_body_right_after_the_header_block() {
    let parts =
        parse_bounded(b"--XyZ\r\nContent-Disposition: form-data; name=a\r\n\r\n--XyZ--").unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].body, b"");
    assert!(parse_bounded(b"--XyZ--\r\n").unwrap().is_empty());
}

/// Upstream: `multipart_test.zig:79` "boundary-like text inside a body stays in the body".
#[test]
fn ocr_multipart_boundary_like_text_inside_a_body_stays_in_the_body() {
    let inner = b"a --XyZ\r\n mid\r\n--XyZW not a line\r\n--XyZ- one dash\r\n-XyZ\r\ntail--XyZ";
    let mut body = b"--XyZ\r\nContent-Disposition: form-data; name=a\r\n\r\n".to_vec();
    body.extend_from_slice(inner);
    body.extend_from_slice(b"\r\n--XyZ--");
    let parts = parse_bounded(&body).unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].body, &inner[..]);
}

/// Upstream: `multipart_test.zig:89` "the close delimiter takes only blanks and a line break or the end after it".
#[test]
fn ocr_multipart_the_close_delimiter_takes_only_blanks_and_a_line_break_or_the_end_after_it() {
    let head = b"--XyZ\r\nContent-Disposition: form-data; name=a\r\n\r\n";
    let b = b"--XyZ\r\nContent-Disposition: form-data; name=b\r\n\r\nB\r\n";
    let mut body = [head.as_slice(), b"A\r\n--XyZ--junk\r\n", b, b"--XyZ--"].concat();
    let parts = parse_bounded(&body).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].body, b"A\r\n--XyZ--junk");
    assert_eq!(parts[1].body, b"B");
    assert_eq!(
        parse_bounded(&[head.as_slice(), b"A\r\n--XyZ--junk"].concat()).err(),
        Some(Malformed)
    );
    assert_eq!(
        parse_bounded(&[head.as_slice(), b"A\r\n--XyZ-- x\r\n"].concat()).err(),
        Some(Malformed)
    );
    for close in [
        b"--XyZ--".as_slice(),
        b"--XyZ-- \t",
        b"--XyZ--\r\n",
        b"--XyZ--\t\n",
        b"--XyZ--\r\nepilogue",
    ] {
        body = [head.as_slice(), b"A\r\n", close].concat();
        let got = parse_bounded(&body).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].body, b"A");
    }
}

/// Upstream: `multipart_test.zig:108` "missing delimiters are malformed".
#[test]
fn ocr_multipart_missing_delimiters_are_malformed() {
    let head = b"--XyZ\r\nContent-Disposition: form-data; name=a\r\n\r\n";
    for body in [
        b"".as_slice(),
        b"no delimiter at all",
        &[head.as_slice(), b"body without a close"].concat(),
        &[head.as_slice(), b"body\r\n--XyZ"].concat(),
        &[head.as_slice(), b"body\r\n--XyZ\r\n"].concat(),
        b"--XyZ\r\nContent-Disposition: form-data; name=a\r\n",
    ] {
        assert_eq!(parse_bounded(body).err(), Some(Malformed));
    }
    assert_eq!(
        parse(&[head.as_slice(), b"x\r\n--XyZ--"].concat(), b"").err(),
        Some(Malformed)
    );
}

/// Upstream: `multipart_test.zig:121` "Content-Disposition is required with form-data and a name".
#[test]
fn ocr_multipart_content_disposition_is_required_with_form_data_and_a_name() {
    let cases: &[&[u8]] = &[
        b"Content-Type: text/plain\r\n",
        b"Content-Disposition: attachment; name=a\r\n",
        b"Content-Disposition: form-data; filename=\"a.png\"\r\n",
        b"Content-Disposition: form-data; name=\"a\r\n",
        b"Content-Disposition: form-data; name\r\n",
        b"Content-Disposition: form-data; name=a; name=b\r\n",
        b"Content-Disposition: form-data; name=a\r\nContent-Disposition: form-data; name=b\r\n",
        b"Content-Disposition: form-data; name=a\r\nContent-Type: a/b\r\ncontent-type: c/d\r\n",
        b"Content-Disposition: form-data;\r\n name=a\r\n",
        b"Content-Disposition form-data; name=a\r\n",
    ];
    for hdr in cases {
        let body = [b"--XyZ\r\n".as_slice(), *hdr, b"\r\nx\r\n--XyZ--"].concat();
        assert_eq!(parse_bounded(&body).err(), Some(Malformed), "{hdr:?}");
    }
}

/// Upstream: `multipart_test.zig:142` "quoted parameters with escapes, tokens and filename star".
#[test]
fn ocr_multipart_quoted_parameters_with_escapes_tokens_and_filename_star() {
    let body = b"--XyZ\r\nContent-Disposition: Form-Data ; name = \"a \\\"q\\\" ; b\" ; \
filename*=UTF-8''x.png; filename=\"C:\\dir\\\\f.png\"; other=1\r\n\r\nx\r\n--XyZ--";
    let parts = parse_bounded(body).unwrap();
    assert_eq!(&*parts[0].name, b"a \"q\" ; b");
    assert_eq!(
        parts[0].filename.as_deref(),
        Some(b"C:\\dir\\f.png".as_slice())
    );
    let blank =
        b"--XyZ\r\nContent-Disposition: form-data; name=\"\"; filename=\"\"\r\n\r\nx\r\n--XyZ--";
    let empty = parse_bounded(blank).unwrap();
    assert_eq!(&*empty[0].name, b"");
    assert_eq!(empty[0].filename.as_deref(), Some(b"".as_slice()));
}

/// Upstream: `multipart_test.zig:156` "Content-Type keeps the raw value and a lower-cased media type".
#[test]
fn ocr_multipart_content_type_keeps_the_raw_value_and_a_lower_cased_media_type() {
    let body = b"--XyZ\r\nContent-Disposition: form-data; name=files\r\n\
Content-Type:  Image/PNG; charset=binary \r\n\r\nx\r\n\
--XyZ\r\nContent-Disposition: form-data; name=files\r\ncontent-type:\r\n\r\ny\r\n--XyZ--";
    let parts = parse_bounded(body).unwrap();
    assert_eq!(
        parts[0].content_type,
        Some(b"Image/PNG; charset=binary".as_slice())
    );
    assert_eq!(parts[0].media.as_deref(), Some(b"image/png".as_slice()));
    assert_eq!(parts[1].content_type, Some(b"".as_slice()));
    assert_eq!(parts[1].media, None);
}

/// Upstream: `multipart_test.zig:169` "part headers stop at 8 KiB".
#[test]
fn ocr_multipart_part_headers_stop_at_8kib() {
    let disposition = b"Content-Disposition: form-data; name=a\r\n";
    let filler_head = b"X-Pad: ";
    let fit = MAX_HEADER_BYTES - disposition.len() - filler_head.len() - 4;
    for (pad, ok) in [(fit, true), (fit + 1, false)] {
        let filler = vec![b'p'; pad];
        let body = [
            b"--XyZ\r\n".as_slice(),
            disposition,
            filler_head,
            filler.as_slice(),
            b"\r\n\r\nx\r\n--XyZ--",
        ]
        .concat();
        if ok {
            assert_eq!(parse_bounded(&body).unwrap()[0].body, b"x");
        } else {
            assert_eq!(parse_bounded(&body).err(), Some(Malformed));
        }
    }
}

/// Upstream: `multipart_test.zig:188` "at most 256 parts".
#[test]
fn ocr_multipart_at_most_256_parts() {
    let one = b"--XyZ\r\nContent-Disposition: form-data; name=files\r\n\r\nx\r\n";
    let mut body = Vec::new();
    for _ in 0..MAX_PARTS {
        body.extend_from_slice(one);
    }
    let fits = [body.as_slice(), b"--XyZ--"].concat();
    assert_eq!(parse_bounded(&fits).unwrap().len(), MAX_PARTS);
    body.extend_from_slice(one);
    body.extend_from_slice(b"--XyZ--");
    assert_eq!(parse_bounded(&body).err(), Some(Malformed));
}

/// Upstream: `multipart_test.zig:202` "other part headers and transfer encodings are not interpreted".
#[test]
fn ocr_multipart_other_part_headers_and_transfer_encodings_are_not_interpreted() {
    let body = b"--XyZ\r\nContent-Transfer-Encoding: base64\r\n\
Content-Disposition: form-data; name=a\r\n\
Content-Type: multipart/mixed; boundary=inner\r\n\r\naGk=\r\n--XyZ--";
    let parts = parse_bounded(body).unwrap();
    assert_eq!(&*parts[0].name, b"a");
    assert_eq!(parts[0].filename, None);
    assert_eq!(
        parts[0].content_type,
        Some(b"multipart/mixed; boundary=inner".as_slice())
    );
    assert_eq!(
        parts[0].media.as_deref(),
        Some(b"multipart/mixed".as_slice())
    );
    assert_eq!(parts[0].body, b"aGk=");
    assert!(matches!(parts[0].name, Cow::Borrowed(_)));
}

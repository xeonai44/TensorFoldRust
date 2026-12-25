//! Web search for Cortheon: DuckDuckGo's keyless HTML results, or Brave's
//! search API when a key is set.
//!
//! Port of `zig/src/server/cortheon/search.zig` (597 lines). The arena
//! slices become owned vectors; the network client lives in the live web
//! module's port seam.

use super::html;
use crate::json;

/// One search result.
///
/// Upstream: `search.zig:6  pub const Result`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Result {
    pub title: Vec<u8>,
    pub url: Vec<u8>,
    pub snippet: Vec<u8>,
}

fn unreserved(ch: u8) -> bool {
    ch.is_ascii_alphanumeric() || ch == b'-' || ch == b'_' || ch == b'.' || ch == b'~'
}

/// `text` percent-encoded for a query string value.
///
/// Upstream: `search.zig:12  pub fn encode`.
pub fn encode(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for &ch in text {
        if unreserved(ch) {
            out.push(ch);
        } else if ch == b' ' {
            out.push(b'+');
        } else {
            out.extend_from_slice(format!("%{ch:02X}").as_bytes());
        }
    }
    out
}

/// `text` with %XX escapes (and + as space) decoded.
///
/// Upstream: `search.zig:21  pub fn decode`.
pub fn decode(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        if text[i] == b'+' {
            out.push(b' ');
        } else if text[i] == b'%' && i + 2 < text.len() {
            let hex = std::str::from_utf8(&text[i + 1..i + 3]).ok();
            match hex.and_then(|s| u8::from_str_radix(s, 16).ok()) {
                Some(v) => {
                    out.push(v);
                    i += 2;
                }
                None => out.push(b'%'),
            }
        } else {
            out.push(text[i]);
        }
        i += 1;
    }
    out
}

/// Upstream: `search.zig:41  pub fn duckduckgoUrl`.
pub fn duckduckgo_url(query: &[u8]) -> Vec<u8> {
    let mut out = b"https://html.duckduckgo.com/html/?q=".to_vec();
    out.extend_from_slice(&encode(query));
    out
}

/// DuckDuckGo's lite page, asked when its HTML page refuses or comes back
/// empty.
///
/// Upstream: `search.zig:45  pub fn duckduckgoLiteUrl`.
pub fn duckduckgo_lite_url(query: &[u8]) -> Vec<u8> {
    let mut out = b"https://lite.duckduckgo.com/lite/?q=".to_vec();
    out.extend_from_slice(&encode(query));
    out
}

/// Upstream: `search.zig:49  pub fn braveUrl`.
pub fn brave_url(query: &[u8], count: usize) -> Vec<u8> {
    let mut out = b"https://api.search.brave.com/res/v1/web/search?q=".to_vec();
    out.extend_from_slice(&encode(query));
    out.extend_from_slice(format!("&count={}", count.min(20)).as_bytes());
    out
}

/// Text of an HTML fragment: tags dropped, entities decoded, spaces
/// collapsed.
///
/// Upstream: `search.zig:54  fn fragmentText`.
fn fragment_text(fragment: &[u8]) -> Vec<u8> {
    let t = html::to_text(fragment, 2000, None);
    trim(&t.text, b" \n").to_vec()
}

/// The last start of `needle` in `hay`, matching letters in either case;
/// None when none.
///
/// Upstream: `search.zig:60  fn lastIgnoreCase`.
fn last_ignore_case(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let mut last = None;
    let mut from = 0usize;
    while let Some(at) = find_ignore_case(hay, from, needle) {
        last = Some(at);
        from = at + 1;
    }
    last
}

/// `marker` with each `"` and `'` swapped, or None when it has neither.
///
/// Upstream: `search.zig:71  fn otherQuotes`.
fn other_quotes(marker: &[u8]) -> Option<Vec<u8>> {
    if marker.len() > 64 {
        return None;
    }
    let mut changed = false;
    let out: Vec<u8> = marker
        .iter()
        .map(|&c| {
            if c == b'"' {
                changed = true;
                b'\''
            } else if c == b'\'' {
                changed = true;
                b'"'
            } else {
                c
            }
        })
        .collect();
    if changed { Some(out) } else { None }
}

/// Next mark at or after `from`, either quote style.
///
/// Upstream: `search.zig:85  fn findMark`.
fn find_mark(page: &[u8], from: usize, marker: &[u8]) -> Option<usize> {
    let alt = other_quotes(marker);
    let mut i = from;
    while i < page.len() {
        if starts_ignore_case(&page[i..], marker) {
            return Some(i);
        }
        if let Some(alt) = &alt {
            if starts_ignore_case(&page[i..], alt) {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Whether two result URLs name the same page: scheme and host without case,
/// path and query as written.
///
/// Upstream: `search.zig:99  fn sameResultUrl`.
fn same_result_url(a: &[u8], b: &[u8]) -> bool {
    let Some(a_sep) = find_bytes(a, 0, b"://") else {
        return a == b;
    };
    let Some(b_sep) = find_bytes(b, 0, b"://") else {
        return a == b;
    };
    if !a[..a_sep].eq_ignore_ascii_case(&b[..b_sep]) {
        return false;
    }
    let a_rest = &a[a_sep + 3..];
    let b_rest = &b[b_sep + 3..];
    let a_host = a_rest
        .iter()
        .position(|&c| matches!(c, b'/' | b'?' | b'#'))
        .unwrap_or(a_rest.len());
    let b_host = b_rest
        .iter()
        .position(|&c| matches!(c, b'/' | b'?' | b'#'))
        .unwrap_or(b_rest.len());
    if !a_rest[..a_host].eq_ignore_ascii_case(&b_rest[..b_host]) {
        return false;
    }
    a_rest[a_host..] == b_rest[b_host..]
}

/// The href in a tag. Whitespace bounds the name, and a quote with no closer
/// drops it.
///
/// Upstream: `search.zig:113  fn hrefValue`.
fn href_value(tag: &[u8]) -> Option<&[u8]> {
    let mut from = 0usize;
    while let Some(href_name) = find_ignore_case(tag, from, b"href") {
        // data-href is not this attribute
        if href_name > 0 && !tag[href_name - 1].is_ascii_whitespace() {
            from = href_name + 1;
            continue;
        }
        let mut after = href_name + 4;
        while after < tag.len() && tag[after].is_ascii_whitespace() {
            after += 1; // href = is the same attribute
        }
        if after >= tag.len() || tag[after] != b'=' {
            from = href_name + 1;
            continue;
        }
        let mut v = &tag[after + 1..];
        while !v.is_empty() && v[0].is_ascii_whitespace() {
            v = &v[1..];
        }
        if !v.is_empty() && (v[0] == b'"' || v[0] == b'\'') {
            let q = v[0];
            v = &v[1..];
            // the rest of the tag is inside this value, so a later href there
            // is not an attribute
            let end = v.iter().position(|&c| c == q)?;
            return Some(&v[..end]);
        }
        let end = v
            .iter()
            .position(|&c| matches!(c, b' ' | b'\t' | b'\r' | b'\n' | b'>'))
            .unwrap_or(v.len());
        return Some(trim(&v[..end], b" \t\r\n"));
    }
    None
}

/// `text` with each `&amp;` entity turned into `&`, matching the entity's
/// letters in either case.
///
/// Upstream: `search.zig:144  fn decodeAmp`.
fn decode_amp(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        if starts_ignore_case(&text[i..], b"&amp;") {
            out.push(b'&');
            i += 5;
            continue;
        }
        out.push(text[i]);
        i += 1;
    }
    out
}

/// The target of a DuckDuckGo result link: its `uddg` parameter decoded, or
/// the link itself.
///
/// Upstream: `search.zig:160  fn resultTarget`.
fn result_target(href_raw: &[u8]) -> Option<Vec<u8>> {
    let href = decode_amp(href_raw);
    if find_ignore_case(&href, 0, b"duckduckgo.com/y.js").is_some() {
        return None; // still an ad
    }
    if let Some(at) = find_ignore_case(&href, 0, b"uddg=") {
        let start = at + 5;
        let end = href[start..]
            .iter()
            .position(|&b| b == b'&')
            .map_or(href.len(), |off| start + off);
        return Some(decode(&href[start..end]));
    }
    if starts_ignore_case(&href, b"http://") || starts_ignore_case(&href, b"https://") {
        return Some(href);
    }
    if href.starts_with(b"//") {
        let mut out = b"https:".to_vec();
        out.extend_from_slice(&href);
        return Some(out);
    }
    None
}

struct Marks {
    link: &'static [u8],
    snippet: &'static [u8],
    snippet_end: &'static [u8],
}

const HTML_MARKS: Marks = Marks {
    link: b"class=\"result__a\"",
    snippet: b"class=\"result__snippet\"",
    snippet_end: b"</a>",
};

const LITE_MARKS: Marks = Marks {
    link: b"class='result-link'",
    snippet: b"class='result-snippet'",
    snippet_end: b"</td>",
};

/// Results from DuckDuckGo's HTML page: each `result__a` link's target and
/// title, with its `result__snippet`.
///
/// Upstream: `search.zig:195  pub fn parseDuckDuckGo`.
pub fn parse_duckduckgo(page: &[u8], limit: usize) -> Vec<Result> {
    parse_marked(page, limit, &HTML_MARKS)
}

/// Results from DuckDuckGo's lite page: each `result-link` and its
/// `result-snippet` cell.
///
/// Upstream: `search.zig:200  pub fn parseDuckDuckGoLite`.
pub fn parse_duckduckgo_lite(page: &[u8], limit: usize) -> Vec<Result> {
    parse_marked(page, limit, &LITE_MARKS)
}

fn parse_marked(page: &[u8], limit: usize, m: &Marks) -> Vec<Result> {
    let mut out: Vec<Result> = Vec::new();
    let marker = m.link;
    let mut from = 0usize;
    // where the previous link ended: every search back stops there, so each
    // byte is read once
    let mut last = 0usize;
    while out.len() < limit {
        let Some(at) = find_mark(page, from, marker) else {
            break;
        };
        // a mark outside any tag: skip it
        let Some(lt) = page[last..at].iter().rposition(|&b| b == b'<') else {
            from = at + marker.len();
            last = at;
            continue;
        };
        let tag_start = last + lt;
        let Some(tag_end_rel) = page[at..].iter().position(|&b| b == b'>') else {
            break;
        };
        let tag_end = at + tag_end_rel;
        let next = find_mark(page, tag_end, marker).unwrap_or(page.len());
        from = tag_end;
        let lo = last;
        last = tag_end;
        let block_dq = last_ignore_case(&page[lo..tag_start], b"class=\"result ");
        let block_sq = last_ignore_case(&page[lo..tag_start], b"class='result ");
        let block = match (block_dq, block_sq) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        let block_start = block.map_or(tag_start, |b| lo + b);
        if find_ignore_case(&page[block_start..tag_start], 0, b"result--ad").is_some() {
            continue; // still an ad
        }
        let tag = &page[tag_start..tag_end];
        let Some(href_raw) = href_value(tag) else {
            continue;
        };
        let Some(url) = result_target(href_raw) else {
            continue;
        };
        let window = &page[..next];
        let Some(close) = find_ignore_case(window, tag_end, b"</a>") else {
            continue;
        };
        let title = fragment_text(&page[tag_end + 1..close]);
        let mut snippet: Vec<u8> = Vec::new();
        if let Some(s) = find_mark(window, close, m.snippet) {
            let s_open = window[s..]
                .iter()
                .position(|&b| b == b'>')
                .map_or(s, |off| s + off)
                + 1;
            // a snippet with no end (a page cut at its size cap) is left out
            // rather than sliced backwards
            if let Some(s_close) = find_ignore_case(window, s_open, m.snippet_end) {
                snippet = fragment_text(&window[s_open..s_close]);
            }
        }
        let seen = out.iter().any(|r| same_result_url(&r.url, &url));
        if !seen && !title.is_empty() {
            out.push(Result {
                title,
                url,
                snippet,
            });
        }
    }
    out
}

/// Results from Brave's JSON reply: `web.results[]` titles, urls and
/// descriptions.
///
/// Upstream: `search.zig:258  pub fn parseBrave`.
pub fn parse_brave(text: &[u8], limit: usize) -> Vec<Result> {
    let Ok(parsed) = crate::json_parse::parse_text(text) else {
        return Vec::new();
    };
    let Some(web) = json::get(&parsed, "web") else {
        return Vec::new();
    };
    let Some(items) = json::get(web, "results").and_then(json::items) else {
        return Vec::new();
    };
    let mut out: Vec<Result> = Vec::new();
    for item in items {
        if out.len() >= limit {
            break;
        }
        let Some(title) = json::str_field(item, "title") else {
            continue;
        };
        let Some(url) = json::str_field(item, "url") else {
            continue;
        };
        let desc = json::str_field(item, "description").unwrap_or("");
        out.push(Result {
            title: fragment_text(title.as_bytes()),
            url: url.as_bytes().to_vec(),
            snippet: fragment_text(desc.as_bytes()),
        });
    }
    out
}

fn find_bytes(hay: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if from > hay.len() || needle.is_empty() {
        return None;
    }
    hay[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| from + p)
}

fn find_ignore_case(hay: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if from > hay.len() || needle.len() > hay.len() - from {
        return None;
    }
    (from..=hay.len() - needle.len())
        .find(|&i| hay[i..i + needle.len()].eq_ignore_ascii_case(needle))
}

fn starts_ignore_case(s: &[u8], prefix: &[u8]) -> bool {
    s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn s(b: &[u8]) -> String {
        String::from_utf8_lossy(b).into_owned()
    }

    fn parse_ddg(page: &str, limit: usize) -> Vec<Result> {
        parse_duckduckgo(page.as_bytes(), limit)
    }

    fn parse_ddg_lite(page: &str, limit: usize) -> Vec<Result> {
        parse_duckduckgo_lite(page.as_bytes(), limit)
    }

    #[test]
    fn duckduckgo_results_targets_decoded_ads_skipped_snippets_read() {
        // upstream search.zig:289
        let page = concat!(
            "<div class=\"result results_links result--ad\"><h2><a rel=\"nofollow\" class=\"result__a\" href=\"https://duckduckgo.com/y.js?ad=1\">Buy now</a></h2></div>\n",
            "<div class=\"result results_links web-result\"><h2 class=\"result__title\">\n",
            "<a rel=\"nofollow\" class=\"result__a\" href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fziglang.org%2Fdownload%2F0.17.0%2Frelease%2Dnotes.html&amp;rut=abc\">0.17.0 Release Notes &amp; More</a></h2>\n",
            "<a class=\"result__snippet\" href=\"//duckduckgo.com/l/?uddg=x\">The <b>std.Io</b> interface &mdash; new.</a></div>\n",
            "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://example.org/page\">Example</a></h2></div>"
        );
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 2);
        assert_eq!(
            s(&results[0].url),
            "https://ziglang.org/download/0.17.0/release-notes.html"
        );
        assert_eq!(s(&results[0].title), "0.17.0 Release Notes & More");
        assert_eq!(s(&results[0].snippet), "The std.Io interface \u{2014} new.");
        assert_eq!(s(&results[1].url), "https://example.org/page");
        assert_eq!(s(&results[1].snippet), "");
    }

    #[test]
    fn a_search_result_keeps_a_link_whose_scheme_is_written_in_capitals() {
        // upstream search.zig:321
        let page = "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"HTTP://example.org/page\">Example</a></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "HTTP://example.org/page");
        assert_eq!(s(&results[0].title), "Example");
    }

    #[test]
    fn a_search_result_keeps_a_link_written_without_a_scheme() {
        // upstream search.zig:335
        let page = "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"//example.org/page\">Example</a></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_result_keeps_the_target_when_uddgs_letters_differ() {
        // upstream search.zig:346
        let page = "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"//duckduckgo.com/l/?UDDG=https%3A%2F%2Fexample.org%2Fpage&amp;rut=x\">Example</a></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_ad_is_skipped_when_the_hosts_letters_differ() {
        // upstream search.zig:357
        let page = concat!(
            "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://DuckDuckGo.com/y.js?ad=1\">Buy now</a></h2></div>\n",
            "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://example.org/page\">Example</a></h2></div>"
        );
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_ad_is_skipped_when_the_marks_letters_differ() {
        // upstream search.zig:371
        let page = concat!(
            "<div class=\"result results_links Result--ad\"><h2><a class=\"result__a\" href=\"https://ads.example/buy\">Buy now</a></h2></div>\n",
            "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://example.org/page\">Example</a></h2></div>"
        );
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_ad_is_skipped_when_the_wrappers_class_letters_differ() {
        // upstream search.zig:385
        let page = concat!(
            "<div CLASS=\"result results_links result--ad\"><h2><a class=\"result__a\" href=\"https://ads.example/buy\">Buy now</a></h2></div>\n",
            "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://example.org/page\">Example</a></h2></div>"
        );
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_ad_is_skipped_when_the_wrapper_uses_single_quotes() {
        // upstream search.zig:399
        let page = concat!(
            "<div class='result results_links result--ad'><h2><a class=\"result__a\" href=\"https://ads.example/buy\">Buy now</a></h2></div>\n",
            "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://example.org/page\">Example</a></h2></div>"
        );
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_result_is_found_when_its_class_uses_single_quotes() {
        // upstream search.zig:413
        let page = "<div class=\"result results_links web-result\"><h2><a class='result__a' href=\"https://example.org/page\">Example</a></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_snippet_is_found_when_its_class_uses_single_quotes() {
        // upstream search.zig:425
        let page = concat!(
            "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://example.org/page\">Example</a></h2>\n",
            "<a class='result__snippet' href=\"https://example.org/page\">A short blurb.</a></div>"
        );
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].snippet), "A short blurb.");
    }

    #[test]
    fn a_lite_search_result_is_found_when_its_class_uses_double_quotes() {
        // upstream search.zig:439
        let page = "<tr><td><a rel=\"nofollow\" href='https://example.org/page' class=\"result-link\">Example</a></td></tr>";
        let results = parse_ddg_lite(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_result_keeps_an_unquoted_href() {
        // upstream search.zig:451
        let page = "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=https://example.org/page>Example</a></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_result_keeps_a_link_when_spaces_surround_hrefs_equals() {
        // upstream search.zig:463
        let page = "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href = \"https://example.org/page\">Example</a></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_drops_a_duplicate_when_only_the_hosts_letters_differ() {
        // upstream search.zig:475
        let page = concat!(
            "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://Example.org/page\">One</a></h2></div>\n",
            "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://example.org/page\">Two</a></h2></div>"
        );
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].title), "One");
    }

    #[test]
    fn a_search_keeps_two_results_that_differ_only_in_path_case() {
        // upstream search.zig:489
        let page = concat!(
            "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://example.org/wiki/Apple\">One</a></h2></div>\n",
            "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://example.org/wiki/APPLE\">Two</a></h2></div>"
        );
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 2);
        assert_eq!(s(&results[0].url), "https://example.org/wiki/Apple");
        assert_eq!(s(&results[1].url), "https://example.org/wiki/APPLE");
    }

    #[test]
    fn a_search_result_keeps_a_link_when_an_earlier_attribute_contains_href() {
        // upstream search.zig:503
        let page = "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" data-href=\"https://other.example/x\" href=\"https://example.org/page\">Example</a></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_result_keeps_an_unquoted_href_that_ends_at_a_tab() {
        // upstream search.zig:515
        let page = "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=https://example.org/page\ttitle=x>Example</a></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_result_drops_a_quoted_href_that_never_closes() {
        // upstream search.zig:527
        let page = "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://bad.example/x href='https://example.org/page'>Example</a></h2></div>";
        assert_eq!(parse_ddg(page, 5).len(), 0);
    }

    #[test]
    fn a_search_result_keeps_a_link_when_a_newline_precedes_href() {
        // upstream search.zig:539
        let page = "<div class=\"result results_links web-result\"><h2><a class=\"result__a\"\nhref=\"https://example.org/page\">Example</a></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_result_is_found_when_its_class_letters_differ() {
        // upstream search.zig:551
        let page = "<div class=\"result results_links web-result\"><h2><a CLASS=\"result__a\" href=\"https://example.org/page\">Example</a></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_snippet_is_found_when_its_class_letters_differ() {
        // upstream search.zig:563
        let page = concat!(
            "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://example.org/page\">Example</a></h2>\n",
            "<a CLASS=\"result__snippet\" href=\"https://example.org/page\">A short blurb.</a></div>"
        );
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].snippet), "A short blurb.");
    }

    #[test]
    fn a_search_result_decodes_an_ampersand_entity_whose_letters_differ() {
        // upstream search.zig:577
        let page = "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"//example.org/page?q=1&AMP;x=2\">Example</a></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page?q=1&x=2");
    }

    #[test]
    fn a_search_result_keeps_a_title_when_its_closers_letters_differ() {
        // upstream search.zig:589
        let page = "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" href=\"https://example.org/page\">Example</A></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].title), "Example");
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_result_keeps_a_link_whose_attribute_name_differs_only_in_case() {
        // upstream search.zig:602
        let page = "<div class=\"result results_links web-result\"><h2><a class=\"result__a\" HREF=\"https://example.org/page\">Example</a></h2></div>";
        let results = parse_ddg(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_search_result_keeps_a_link_written_in_single_quotes() {
        // upstream search.zig:614
        let page = "<tr><td><a rel=\"nofollow\" href='https://example.org/page' class='result-link'>Example</a></td></tr>";
        let results = parse_ddg_lite(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
        assert_eq!(s(&results[0].title), "Example");
    }

    #[test]
    fn a_lite_search_result_is_found_when_its_class_letters_differ() {
        // upstream search.zig:628
        let page = "<tr><td><a rel=\"nofollow\" href='https://example.org/page' CLASS='result-link'>Example</a></td></tr>";
        let results = parse_ddg_lite(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].url), "https://example.org/page");
    }

    #[test]
    fn a_lite_search_snippet_is_found_when_its_class_letters_differ() {
        // upstream search.zig:640
        let page = concat!(
            "<tr><td><a href=\"https://example.org/page\" class='result-link'>Example</a></td></tr>\n",
            "<tr><td CLASS='result-snippet'>A short blurb.</td></tr>"
        );
        let results = parse_ddg_lite(page, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].snippet), "A short blurb.");
    }

    #[test]
    fn duckduckgos_lite_page_reads_the_same_way() {
        // upstream search.zig:653
        let page = concat!(
            "<tr><td>1.&nbsp;</td><td><a rel=\"nofollow\" href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fziglang.org%2Fnews%2F&amp;rut=x\" class='result-link'>Zig <b>News</b></a></td></tr>\n",
            "<tr><td>&nbsp;</td><td class='result-snippet'>\n",
            "  Release <b>notes</b> &amp; more\n",
            "</td></tr>\n",
            "<tr><td>2.&nbsp;</td><td><a rel=\"nofollow\" href=\"https://example.org/two\" class='result-link'>Two</a></td></tr>"
        );
        let results = parse_ddg_lite(page, 5);
        assert_eq!(results.len(), 2);
        assert_eq!(s(&results[0].url), "https://ziglang.org/news/");
        assert_eq!(s(&results[0].title), "Zig News");
        assert_eq!(s(&results[0].snippet), "Release notes & more");
        assert_eq!(s(&results[1].title), "Two");
    }

    #[test]
    fn a_page_cut_inside_a_snippet_keeps_its_result_without_the_snippet() {
        // upstream search.zig:678
        let full = "<a class=\"result__a\" href=\"https://example.org/a\">A</a><a class=\"result__snippet\" href=\"x\">";
        let short = "<a href=\"https://example.org/b\" class='result-link'>B</a></td></tr><tr><td class='result-snippet'>";
        for (page, is_lite) in [(full, false), (short, true)] {
            let results = if is_lite {
                parse_ddg_lite(page, 5)
            } else {
                parse_ddg(page, 5)
            };
            assert_eq!(results.len(), 1);
            assert_eq!(s(&results[0].snippet), "");
        }
    }

    #[test]
    fn brave_results_and_query_encoding() {
        // upstream search.zig:690
        let results = parse_brave(
            b"{\"web\": {\"results\": [{\"title\": \"Zig <strong>0.17</strong>\", \"url\": \"https://ziglang.org/\", \"description\": \"A language\"}, {\"url\": \"https://x.org\"}]}}",
            5,
        );
        assert_eq!(results.len(), 1);
        assert_eq!(s(&results[0].title), "Zig 0.17");
        let url = duckduckgo_url(b"zig 0.17 \"std.Io\"");
        let q = find_bytes(&url, 0, b"q=").unwrap();
        assert_eq!(&url[q..], b"q=zig+0.17+%22std.Io%22");
        assert_eq!(decode(b"a+b%2Fc"), b"a b/c");
    }
}

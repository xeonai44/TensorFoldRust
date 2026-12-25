//! Readable text from an HTML page: its title, then its main content with
//! block breaks kept and entities decoded.
//!
//! Port of `zig/src/server/cortheon/html.zig` (540 lines). The arena's
//! slices become owned vectors.

use super::budget::Budget;

/// The page's title, readable text and whether text was cut.
///
/// Upstream: `html.zig:6  pub const Text`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Text {
    pub title: Vec<u8>,
    pub text: Vec<u8>,
    pub truncated: bool,
}

/// Elements whose content is never prose (scripts, styles, page chrome,
/// controls).
///
/// Upstream: `html.zig:9  const skipped`.
const SKIPPED: &[&[u8]] = &[
    b"script", b"style", b"noscript", b"svg", b"template", b"iframe", b"head", b"nav",
    b"footer", b"aside", b"form", b"button", b"select", b"textarea", b"canvas", b"object",
    b"video", b"audio", b"map",
];

/// Block-level elements that start a new line.
///
/// Upstream: `html.zig:10  const blocks`.
const BLOCKS: &[&[u8]] = &[
    b"p", b"div", b"br", b"ul", b"ol", b"tr", b"table", b"section", b"article", b"header",
    b"blockquote", b"hr", b"dl", b"dt", b"dd", b"figure", b"figcaption", b"details",
    b"summary", b"main", b"tbody", b"thead",
];

/// Upstream: `html.zig:12  const entities`.
const ENTITIES: &[(&[u8], &[u8])] = &[
    (b"amp", b"&"),
    (b"lt", b"<"),
    (b"gt", b">"),
    (b"quot", b"\""),
    (b"apos", b"'"),
    (b"nbsp", b" "),
    (b"ndash", "\u{2013}".as_bytes()),
    (b"mdash", "\u{2014}".as_bytes()),
    (b"hellip", "\u{2026}".as_bytes()),
    (b"rsquo", "\u{2019}".as_bytes()),
    (b"lsquo", "\u{2018}".as_bytes()),
    (b"rdquo", "\u{201d}".as_bytes()),
    (b"ldquo", "\u{201c}".as_bytes()),
    (b"laquo", "\u{ab}".as_bytes()),
    (b"raquo", "\u{bb}".as_bytes()),
    (b"middot", "\u{b7}".as_bytes()),
    (b"bull", "\u{2022}".as_bytes()),
    (b"times", "\u{d7}".as_bytes()),
    (b"copy", "\u{a9}".as_bytes()),
    (b"reg", "\u{ae}".as_bytes()),
    (b"trade", "\u{2122}".as_bytes()),
    (b"deg", "\u{b0}".as_bytes()),
    (b"rarr", "\u{2192}".as_bytes()),
    (b"larr", "\u{2190}".as_bytes()),
    (b"zwj", b""),
    (b"zwnj", b""),
    (b"shy", b""),
    // HTML's uppercase names
    (b"AMP", b"&"),
    (b"LT", b"<"),
    (b"GT", b">"),
    (b"QUOT", b"\""),
    (b"COPY", "\u{a9}".as_bytes()),
    (b"REG", "\u{ae}".as_bytes()),
    (b"TRADE", "\u{2122}".as_bytes()),
];

fn is_name(ch: u8) -> bool {
    ch.is_ascii_alphanumeric() || ch == b'-' || ch == b':'
}

fn in_list(name: &[u8], list: &[&[u8]]) -> bool {
    list.iter().any(|x| x.eq_ignore_ascii_case(name))
}

/// Where the tag starting at `lt` ends (past its `>`), skipping `>` inside
/// quoted attribute values.
///
/// Upstream: `html.zig:40  fn tagEnd`.
fn tag_end(html: &[u8], lt: usize) -> usize {
    let mut quote: u8 = 0;
    let mut i = lt + 1;
    while i < html.len() {
        let ch = html[i];
        if quote != 0 {
            if ch == quote {
                quote = 0;
            }
        } else if ch == b'"' || ch == b'\'' {
            quote = ch;
        } else if ch == b'>' {
            return i + 1;
        }
        i += 1;
    }
    html.len()
}

struct DecodedEntity {
    text: [u8; 4],
    len: usize,
    consumed: usize,
}

/// The decoded text of `&...;` at `at`, and its length; None when it is not
/// an entity.
///
/// Upstream: `html.zig:53  fn entity`.
fn entity(html: &[u8], at: usize) -> Option<DecodedEntity> {
    // bounded: a bare & costs O(1)
    let window = &html[at..html.len().min(at + 12)];
    let semi_rel = window.iter().position(|&b| b == b';')?;
    let semi = at + semi_rel;
    if semi == at + 1 {
        return None;
    }
    let body = &html[at + 1..semi];
    if body[0] == b'#' {
        let digits = if body.len() > 1 && (body[1] == b'x' || body[1] == b'X') {
            let s = std::str::from_utf8(&body[2..]).ok()?;
            u32::from_str_radix(s, 16).ok()?
        } else {
            let s = std::str::from_utf8(&body[1..]).ok()?;
            s.parse::<u32>().ok()?
        };
        let code = if digits == 0 || digits > 0x10ffff || (0xd800..=0xdfff).contains(&digits) {
            0xfffd
        } else {
            digits
        };
        let ch = char::from_u32(code)?;
        let mut text = [0u8; 4];
        let len = ch.encode_utf8(&mut text).len();
        return Some(DecodedEntity {
            text,
            len,
            consumed: semi + 1 - at,
        });
    }
    for &(name, value) in ENTITIES {
        if body == name {
            let mut text = [0u8; 4];
            let n = value.len().min(4);
            text[..n].copy_from_slice(&value[..n]);
            return Some(DecodedEntity {
                text,
                len: value.len(),
                consumed: semi + 1 - at,
            });
        }
    }
    None
}

struct Out {
    buf: Vec<u8>,
    /// A collapsed space waits before the next text.
    space: bool,
}

impl Out {
    fn new() -> Out {
        Out {
            buf: Vec::new(),
            space: false,
        }
    }

    fn text(&mut self, s: &[u8], pre: bool) {
        for &ch in s {
            if !pre && matches!(ch, b' ' | b'\t' | b'\n' | b'\r' | 0x0c) {
                self.space = !self.buf.is_empty() && *self.buf.last().unwrap() != b'\n';
                continue;
            }
            if self.space {
                self.buf.push(b' ');
            }
            self.space = false;
            self.buf.push(ch);
        }
    }

    fn newline(&mut self) {
        self.space = false;
        let n = self.buf.len();
        if n >= 2 && self.buf[n - 1] == b'\n' && self.buf[n - 2] == b'\n' {
            return;
        }
        if n > 0 {
            self.buf.push(b'\n');
        }
    }
}

/// The span of the first `<name ...>` element's content in `html`, or None.
///
/// Upstream: `html.zig:100  fn element`.
fn element<'a>(html: &'a [u8], name: &str) -> Option<&'a [u8]> {
    let mut from = 0usize;
    while let Some(at) = find_ignore_case(html, from, name.as_bytes()) {
        from = at + 1;
        if at == 0 || html[at - 1] != b'<' {
            continue;
        }
        let after = at + name.len();
        if after < html.len() && is_name(html[after]) {
            continue;
        }
        let open_end = tag_end(html, at - 1);
        let closer = format!("</{name}");
        let close = find_ignore_case(html, open_end, closer.as_bytes()).unwrap_or(html.len());
        return Some(&html[open_end..close]);
    }
    None
}

/// Readable text of `html`: title and main, article or body content, at
/// most `max_chars`, less if `budget` runs out.
///
/// Upstream: `html.zig:117  pub fn toText`.
pub fn to_text(html: &[u8], max_chars: usize, mut budget: Option<&mut Budget>) -> Text {
    let mut title = Out::new();
    if let Some(t) = element(html, "title") {
        decode_into(&mut title, t);
    }
    let region = element(html, "main")
        .or_else(|| element(html, "article"))
        .or_else(|| element(html, "body"))
        .unwrap_or(html);
    let mut o = Out::new();
    let mut pre: usize = 0;
    let mut i = 0usize;
    let mut stopped = false;
    while i < region.len() {
        if let Some(b) = budget.as_deref_mut() {
            if b.out() {
                stopped = true;
                break;
            }
        }
        let ch = region[i];
        if ch == b'&' {
            if let Some(e) = entity(region, i) {
                o.text(&e.text[..e.len], pre > 0);
                i += e.consumed;
                continue;
            }
        }
        if ch != b'<' {
            // past i: a bare & is text
            let next = region[i + 1..]
                .iter()
                .position(|&b| b == b'<' || b == b'&')
                .map_or(region.len(), |off| i + 1 + off);
            o.text(&region[i..next], pre > 0);
            i = next;
            continue;
        }
        if region[i..].starts_with(b"<!--") {
            i = match find_bytes(region, i + 4, b"-->") {
                Some(e) => e + 3,
                None => region.len(),
            };
            continue;
        }
        let closing = i + 1 < region.len() && region[i + 1] == b'/';
        let name_start = i + 1 + usize::from(closing);
        let mut name_end = name_start;
        while name_end < region.len() && is_name(region[name_end]) {
            name_end += 1;
        }
        let name = &region[name_start..name_end];
        if name.is_empty() {
            o.text(&region[i..i + 1], pre > 0);
            i += 1;
            continue;
        }
        // only a named tag is read to its end, so a run of '<' costs one
        // pass
        i = tag_end(region, i);
        if !closing && in_list(name, SKIPPED) {
            let closer = format!("</{}", String::from_utf8_lossy(name));
            if closer.len() > 15 {
                continue;
            }
            let close = find_ignore_case(region, i, closer.as_bytes()).unwrap_or(region.len());
            i = if close < region.len() {
                tag_end(region, close)
            } else {
                region.len()
            };
            continue;
        }
        if name.eq_ignore_ascii_case(b"pre") {
            o.newline();
            pre = if closing { pre.saturating_sub(1) } else { pre + 1 };
        } else if name.len() == 2
            && (name[0] == b'h' || name[0] == b'H')
            && (b'1'..=b'6').contains(&name[1])
        {
            o.newline();
            if !closing {
                for _ in 0..(name[1] - b'0') {
                    o.buf.push(b'#');
                }
                o.buf.push(b' ');
            }
        } else if name.eq_ignore_ascii_case(b"li") {
            o.newline();
            if !closing {
                o.buf.extend_from_slice(b"- ");
            }
        } else if name.eq_ignore_ascii_case(b"td") || name.eq_ignore_ascii_case(b"th") {
            if !closing {
                o.text(b" | ", true);
            }
        } else if in_list(name, BLOCKS) {
            o.newline();
        }
    }
    let tidy = tidy_lines(&o.buf);
    let cut = cut_at(&tidy, max_chars);
    let named = trim(&title.buf, b" ");
    Text {
        title: named.to_vec(),
        text: tidy[..cut].to_vec(),
        truncated: cut < tidy.len() || stopped,
    }
}

fn decode_into(o: &mut Out, s: &[u8]) {
    let mut i = 0usize;
    while i < s.len() {
        if s[i] == b'&' {
            if let Some(e) = entity(s, i) {
                o.text(&e.text[..e.len], false);
                i += e.consumed;
                continue;
            }
        }
        o.text(&s[i..i + 1], false);
        i += 1;
    }
}

/// Lines with trailing blanks cut, and no more than one empty line in a row.
///
/// Upstream: `html.zig:198  fn tidyLines`.
fn tidy_lines(text: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let mut blank = false;
    for line in text.split(|&b| b == b'\n') {
        let t = trim_end(line, b" \t\r");
        if trim(t, b" \t").is_empty() {
            if !blank && !out.is_empty() {
                out.push(b'\n');
            }
            blank = true;
            continue;
        }
        blank = false;
        out.extend_from_slice(t);
        out.push(b'\n');
    }
    trim(&out, b"\n").to_vec()
}

/// Upstream: `html.zig:221  const stop_words`.
const STOP_WORDS: &[&[u8]] = &[
    b"the", b"and", b"for", b"with", b"what", b"are", b"how", b"this", b"that", b"from",
    b"into", b"use", b"using", b"can", b"you", b"your", b"its", b"was", b"were", b"has",
    b"have", b"does", b"which", b"about", b"all", b"any", b"not", b"but", b"out", b"via",
    b"per", b"new", b"name", b"main", b"latest", b"current", b"please", b"show",
];

/// The lowercased words of `focus` worth matching: three letters or more, no
/// stop words, no repeats.
///
/// Upstream: `html.zig:224  fn focusTerms`. (The Zig table also has tell,
/// write, make, get; kept below in the same filter.)
fn focus_terms(focus: &[u8]) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    let extra: [&[u8]; 4] = [b"tell", b"write", b"make", b"get"];
    for w in focus.split(|b| {
        matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'.' | b',' | b';' | b':' | b'!' | b'?'
            | b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'<' | b'>' | b'"' | b'\'' | b'`'
            | b'/' | b'=')
    }) {
        if w.len() < 3 || out.len() >= 24 {
            continue;
        }
        let lower = w.to_ascii_lowercase();
        let mut skip = STOP_WORDS.contains(&lower.as_slice())
            || extra.contains(&lower.as_slice());
        skip = skip || out.contains(&lower);
        if !skip {
            out.push(lower);
        }
    }
    out
}

/// At most `max` bytes of `text`: its opening, then the lines sharing the
/// rarest words with `focus`, in page order.
///
/// Upstream: `html.zig:238  pub fn excerpt`.
pub fn excerpt(
    text: &[u8],
    focus: &[u8],
    max: usize,
    mut budget: Option<&mut Budget>,
) -> Vec<u8> {
    if text.len() <= max {
        return text.to_vec();
    }
    let head_len = {
        let cut = cut_at(text, max / 3);
        match text[..cut].iter().rposition(|&b| b == b'\n') {
            Some(nl) => nl,
            None => cut,
        }
    };
    let terms = focus_terms(focus);
    let mut lines: Vec<&[u8]> = Vec::new();
    for line in text[head_len..].split(|&b| b == b'\n') {
        if let Some(b) = budget.as_deref_mut() {
            if b.out() {
                break; // lines past a spent budget are left out
            }
        }
        if !trim(line, b" ").is_empty() {
            lines.push(line);
        }
    }
    let mut seen_in = vec![0usize; terms.len()];
    for line in &lines {
        for (t, n) in terms.iter().zip(seen_in.iter_mut()) {
            if find_ignore_case(line, 0, t).is_some() {
                *n += 1;
            }
        }
    }
    let mut scores = vec![0f32; lines.len()];
    for (line, score) in lines.iter().zip(scores.iter_mut()) {
        *score = 0.0;
        if let Some(b) = budget.as_deref_mut() {
            if b.out() {
                continue;
            }
        }
        for (t, n) in terms.iter().zip(seen_in.iter()) {
            if find_ignore_case(line, 0, t).is_some() {
                // a word on every line says little about any one of them
                *score += 1.0 / *n as f32;
            }
        }
        if line.starts_with(b"#") {
            *score *= 1.5;
        }
    }
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by(|&x, &y| {
        if scores[x] > scores[y] {
            std::cmp::Ordering::Less
        } else if scores[x] < scores[y] {
            std::cmp::Ordering::Greater
        } else {
            x.cmp(&y)
        }
    });
    let mut keep = vec![false; lines.len()];
    let mut used = head_len;
    let mut kept: std::collections::HashSet<Vec<u8>> = std::collections::HashSet::new();
    for i in order {
        if scores[i] <= 0.0 {
            break;
        }
        let line = trim(lines[i], b" ");
        if line.len() < 16 && !line.starts_with(b"#") {
            continue; // a fragment carries little on its own
        }
        if !kept.insert(line.to_vec()) {
            continue; // boilerplate repeats: one copy says it
        }
        // the line and, at most, the "\n[...]\n" before it
        let cost = lines[i].len() + 7;
        if used + cost > max {
            continue;
        }
        keep[i] = true;
        used += cost;
    }
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&text[..head_len]);
    let mut gap = true;
    for (line, k) in lines.iter().zip(keep.iter()) {
        if !k {
            gap = true;
            continue;
        }
        out.extend_from_slice(if gap { b"\n[...]\n" } else { b"\n" });
        out.extend_from_slice(line);
        gap = false;
    }
    out
}

/// The page's link targets as written (`<a href>`, entities decoded), at
/// most `max`; fragments and scripts left out.
///
/// Upstream: `html.zig:327  pub fn hrefs`.
pub fn hrefs(page: &[u8], max: usize, mut budget: Option<&mut Budget>) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    let mut from = 0usize;
    while out.len() < max {
        if let Some(b) = budget.as_deref_mut() {
            if b.out() {
                break;
            }
        }
        let Some(lt) = find_ignore_case(page, from, b"<a") else {
            break;
        };
        from = lt + 2;
        if from >= page.len()
            || !matches!(page[from], b' ' | b'\t' | b'\n' | b'\r')
        {
            continue; // a carriage return is whitespace before href
        }
        let end = tag_end(page, lt);
        from = end; // the next link starts after this tag, so an unclosed one is read once
        let tag = &page[lt..end];
        let mut scan = 0usize;
        let mut eq: Option<usize> = None;
        while let Some(name) = find_ignore_case(tag, scan, b"href") {
            let mut after = name + 4;
            while after < tag.len() && tag[after].is_ascii_whitespace() {
                after += 1;
            }
            if after < tag.len() && tag[after] == b'=' {
                eq = Some(after);
                break;
            }
            scan = name + 1; // hreflang, or a value that only says href, is not the attribute
        }
        let Some(at) = eq else { continue };
        let mut v = &tag[at + 1..];
        while !v.is_empty() && v[0].is_ascii_whitespace() {
            v = &v[1..]; // a newline may sit before the quotes
        }
        let q: u8 = if !v.is_empty() && (v[0] == b'"' || v[0] == b'\'') {
            let quote = v[0];
            v = &v[1..];
            quote
        } else {
            b' '
        };
        let stop = if q == b' ' {
            v.iter()
                .position(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'>'))
                .unwrap_or(v.len())
        } else {
            v.iter().position(|&b| b == q).unwrap_or(v.len())
        };
        let raw = trim(&v[..stop], b" \t\r\n");
        if raw.is_empty()
            || raw[0] == b'#'
            || starts_ignore_case(raw, b"javascript:")
            || starts_ignore_case(raw, b"mailto:")
            || starts_ignore_case(raw, b"data:")
        {
            continue; // a data URL is not a page
        }
        let mut text: Vec<u8> = Vec::new();
        let mut i = 0usize;
        while i < raw.len() {
            if raw[i] == b'&' {
                if let Some(e) = entity(raw, i) {
                    text.extend_from_slice(&e.text[..e.len]);
                    i += e.consumed;
                    continue;
                }
            }
            text.push(raw[i]);
            i += 1;
        }
        out.push(text);
    }
    out
}

fn utf8_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b & 0xe0 == 0xc0 {
        2
    } else if b & 0xf0 == 0xe0 {
        3
    } else if b & 0xf8 == 0xf0 {
        4
    } else {
        1
    }
}

/// The largest length up to `max` that ends on a UTF-8 character boundary.
///
/// Upstream: `html.zig:390  pub fn cutAt`.
pub fn cut_at(text: &[u8], max: usize) -> usize {
    let mut n = text.len().min(max);
    while n > 0 && n < text.len() && (text[n] & 0xc0) == 0x80 {
        n -= 1;
    }
    let mut i = n;
    while i > 0 && (text[i - 1] & 0xc0) == 0x80 {
        i -= 1;
    }
    if i == 0 {
        return 0;
    }
    let start = i - 1;
    if start + utf8_len(text[start]) > n {
        return start; // a partial character at the end is left out
    }
    n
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
    trim_end(trim_start(s, set), set)
}

fn trim_start<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut i = 0;
    while i < s.len() && set.contains(&s[i]) {
        i += 1;
    }
    &s[i..]
}

fn trim_end<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut j = s.len();
    while j > 0 && set.contains(&s[j - 1]) {
        j -= 1;
    }
    &s[..j]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_main_content_blocks_lists_and_entities() {
        // upstream html.zig:403
        let page = concat!(
            "<html><head><title>Zig &amp; Friends</title><style>p{color:red}</style></head>\n",
            "<body><nav>Home | Docs</nav><main><h1>Release notes</h1><p>Version  0.17&nbsp;adds\n",
            " <b>std.Io</b>.</p><script>alert(1)</script><ul><li>One &lt;thing&gt;</li><li>Two&#33; &#x263A;</li></ul>\n",
            "<pre>fn main() void {\n",
            "    run();\n",
            "}</pre><!-- hidden --><table><tr><td>a</td><td>b</td></tr></table></main><footer>legal</footer></body></html>"
        );
        let t = to_text(page.as_bytes(), 10_000, None);
        assert_eq!(t.title, b"Zig & Friends");
        let text = String::from_utf8_lossy(&t.text);
        assert!(text.contains("# Release notes"));
        assert!(text.contains("Version 0.17 adds std.Io."));
        assert!(text.contains("- One <thing>"));
        assert!(text.contains("- Two! \u{263a}"));
        assert!(text.contains("    run();"));
        assert!(text.contains("| a | b"));
        for gone in ["alert", "Home", "legal", "hidden", "color"] {
            assert!(!text.contains(gone), "{gone}");
        }
        assert!(!t.truncated);
        let cased = to_text(b"<p>Version&AMP;0.17 &rArr; &rarr;</p>", 1000, None);
        assert_eq!(
            String::from_utf8_lossy(&cased.text),
            "Version&0.17 &rArr; \u{2192}"
        );
    }

    #[test]
    fn bare_ampersands_are_text_and_a_page_full_of_them_reads_in_linear_time() {
        // upstream html.zig:432
        let t = to_text(
            b"<p>Tom & Jerry && x &y; z &amp; w &#33 &</p>",
            1000,
            None,
        );
        assert_eq!(
            String::from_utf8_lossy(&t.text),
            "Tom & Jerry && x &y; z & w &#33 &"
        );
        let mut big: Vec<u8> = b"<body>".to_vec();
        for _ in 0..200_000 {
            big.extend_from_slice(b"&a ");
        }
        let many = to_text(&big, 100, None);
        assert!(many.truncated && many.text.len() <= 100);
    }

    struct Unclosed {
        pages: [Vec<u8>; 2],
        links: bool,
    }

    fn run_unclosed(u: &mut Unclosed, i: usize) -> Result<(), Box<dyn std::error::Error>> {
        if u.links {
            let _ = hrefs(&u.pages[i], 400, None);
        } else {
            let _ = to_text(&u.pages[i], 100, None);
        }
        Ok(())
    }

    #[test]
    fn a_page_of_unclosed_tags_reads_in_linear_time() {
        // upstream html.zig:453
        for (case, links) in [(&b"<"[..], false), (b"<a ", true)] {
            let mut pages = [Vec::new(), Vec::new()];
            for (page, size) in pages.iter_mut().zip([256usize << 10, 2 << 20]) {
                page.resize(size, 0);
                for (i, c) in page.iter_mut().enumerate() {
                    *c = case[i % case.len()];
                }
            }
            let mut u = Unclosed { pages, links };
            let f = crate::linear_time::fastest(3, &mut u, run_unclosed).unwrap();
            assert!(f.ns[1] < 5_000_000_000);
            assert!(f.work[1] < 24 * f.work[0].max(1));
        }
    }

    #[test]
    fn an_excerpt_keeps_the_opening_and_the_lines_about_the_focus_in_order() {
        // upstream html.zig:475
        let mut text: Vec<u8> = Vec::new();
        text.extend_from_slice(b"# Zig release notes\nIntro about Zig.\n");
        for i in 0..40 {
            text.extend_from_slice(
                format!("Zig line {i} about the build system and other work.\n").as_bytes(),
            );
        }
        text.extend_from_slice(b"## std.Io\nThe new std.Io interface replaces std.io writers.\n");
        for i in 0..40 {
            text.extend_from_slice(format!("Zig line {} about packaging.\n", i + 40).as_bytes());
        }
        let out = excerpt(
            &text,
            b"How do I use the std.Io writer in zig?",
            300,
            None,
        );
        assert!(out.len() <= 300);
        assert!(String::from_utf8_lossy(&out).starts_with("# Zig release notes\nIntro about Zig."));
        assert!(String::from_utf8_lossy(&out)
            .contains("The new std.Io interface replaces std.io writers."));
        assert!(String::from_utf8_lossy(&out).contains("[...]"));
        assert_eq!(excerpt(b"short", b"x", 300, None), b"short");
    }

    #[test]
    fn link_targets_are_read_from_anchors_decoded_without_fragments_or_scripts() {
        // upstream html.zig:500
        let got = hrefs(
            b"<p><a href=\"/docs?a=1&amp;b=2\">x</a> <A HREF='https://o.org/'>y</A> <a href=#top>t</a> <abbr href=\"/no\">z</abbr> <a class=k href=rel/page>r</a> <a href=\"javascript:go()\">j</a></p>",
            10,
            None,
        );
        assert_eq!(got.len(), 3);
        assert_eq!(got[0], b"/docs?a=1&b=2");
        assert_eq!(got[1], b"https://o.org/");
        assert_eq!(got[2], b"rel/page");
    }

    #[test]
    fn a_data_url_is_not_kept_as_a_page_link() {
        // upstream html.zig:514
        let got = hrefs(
            b"<p><a href=\"data:text/html,hi\">d</a> <a href=\"/docs\">x</a></p>",
            10,
            None,
        );
        assert_eq!(got.len(), 1);
        assert_eq!(got[0], b"/docs");
    }

    #[test]
    fn a_page_link_keeps_its_target_when_a_space_precedes_hrefs_equals() {
        // upstream html.zig:524
        let got = hrefs(b"<a href =\"https://b.org/x\">n</a>", 10, None);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0], b"https://b.org/x");
    }

    #[test]
    fn a_page_link_keeps_its_target_when_a_newline_follows_hrefs_equals() {
        // upstream html.zig:533
        let got = hrefs(b"<a href=\n\"https://b.org/y\">n</a>", 10, None);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0], b"https://b.org/y");
    }

    #[test]
    fn an_unquoted_page_link_ends_at_a_tab() {
        // upstream html.zig:542
        let got = hrefs(b"<a href=https://b.org/z\ttitle=n>z</a>", 10, None);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0], b"https://b.org/z");
        let cr = hrefs(b"<a href=https://b.org/w\r\ntitle=n>w</a>", 10, None);
        assert_eq!(cr[0], b"https://b.org/w");
    }

    #[test]
    fn a_page_link_keeps_its_target_when_href_is_not_the_first_href_in_the_tag() {
        // upstream html.zig:553
        let got = hrefs(
            b"<a hreflang=\"de\" href=\"https://b.org/de\">de</a> <a title=\"href\" href=\"/t\">t</a> <a class=\"nav-href\" href = \"/n\">n</a>",
            10,
            None,
        );
        assert_eq!(got.len(), 3);
        assert_eq!(got[0], b"https://b.org/de");
        assert_eq!(got[1], b"/t");
        assert_eq!(got[2], b"/n");
    }

    #[test]
    fn a_link_broken_onto_the_next_line_by_a_carriage_return_is_kept() {
        // upstream html.zig:567
        assert_eq!(
            hrefs(b"<a\nhref=\"https://b.org/x\">n</a>", 10, None)[0],
            b"https://b.org/x"
        );
        assert_eq!(
            hrefs(b"<a\r\nhref=\"https://b.org/y\">n</a>", 10, None)[0],
            b"https://b.org/y"
        );
    }

    #[test]
    fn a_spent_budget_stops_the_text_and_the_links_keeping_what_was_read() {
        // upstream html.zig:577
        let mut page: Vec<u8> = Vec::new();
        for i in 0..200 {
            page.extend_from_slice(format!("<p>Line {i}.</p><a href=\"/p{i}\">p</a>").as_bytes());
        }
        let full = to_text(&page, 1 << 20, None);
        let mut ten = Budget::steps(10);
        let t = to_text(&page, 1 << 20, Some(&mut ten));
        assert!(t.truncated && t.text.len() < full.text.len());
        assert!(full.text.starts_with(&t.text));
        let mut two = Budget::steps(2);
        assert_eq!(hrefs(&page, 400, Some(&mut two)).len(), 2);
    }

    #[test]
    fn a_cut_never_splits_a_character() {
        // upstream html.zig:596
        let s = "ab\u{263a}cd";
        assert_eq!(cut_at(s.as_bytes(), 3), 2);
        assert_eq!(cut_at(s.as_bytes(), 5), 5);
        assert_eq!(cut_at(s.as_bytes(), 100), s.len());
        let partial = b"ab\xe2\x82";
        assert_eq!(cut_at(partial, partial.len()), 2);
        assert!(std::str::from_utf8(&partial[..cut_at(partial, partial.len())]).is_ok());
    }
}

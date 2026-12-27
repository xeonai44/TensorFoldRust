//! DSML markup in DeepSeek-V4.1 replies: Python-exact whitespace, tag and
//! header matchers over a growing text.
//!
//! Port of `zig/src/families/deepseek_v41/serve/tool_scan.zig` (253 lines).

/// The end of a thinking block.
pub const THINK_END: &str = "</think>";

/// Every DSML tag starts here.
const MARK: &[u8] = "<｜DSML｜".as_bytes();
const MARK_CLOSE: &[u8] = "</｜DSML｜".as_bytes();
const BLOCK_NAMES: [&[u8]; 3] = [b"calls", b"tool_calls", b"function_calls"];

/// Text that may still become a calls block's opening tag (with its blank
/// line) is held back.
const OPEN_TAGS: [&[u8]; 8] = [
    "<｜DSML｜ calls>".as_bytes(),
    "<｜DSML｜calls>".as_bytes(),
    "<｜DSML｜tool_calls>".as_bytes(),
    "<｜DSML｜function_calls>".as_bytes(),
    "\n\n<｜DSML｜ calls>".as_bytes(),
    "\n\n<｜DSML｜calls>".as_bytes(),
    "\n\n<｜DSML｜tool_calls>".as_bytes(),
    "\n\n<｜DSML｜function_calls>".as_bytes(),
];

/// The longest a tag can be (an isspace character is up to 3 bytes):
/// searches resume this far back.
///
/// Upstream: `tool_scan.zig:19  pub const tag_window`.
pub const TAG_WINDOW: usize = 64;

fn index_of(hay: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return None;
    }
    hay.get(from..)?
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|off| from + off)
}

/// The byte length of the `str.isspace` whitespace character at `i`, else 0.
fn py_space(s: &[u8], i: usize) -> usize {
    let Some(&b) = s.get(i) else {
        return 0;
    };
    if b < 0x80 {
        return if (9..=13).contains(&b) || (0x1c..=0x20).contains(&b) {
            1
        } else {
            0
        };
    }
    let Some(ch) = std::str::from_utf8(&s[i..])
        .ok()
        .and_then(|t| t.chars().next())
    else {
        return 0;
    };
    match ch as u32 {
        0x85 | 0xA0 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000 => {
            ch.len_utf8()
        }
        _ => 0,
    }
}

/// `str.strip()`: strips isspace characters at both ends.
///
/// Upstream: `tool_scan.zig:38  pub fn pyStrip`.
pub fn py_strip(s: &[u8]) -> &[u8] {
    let mut a: usize = 0;
    while a < s.len() {
        let n = py_space(s, a);
        if n == 0 {
            break;
        }
        a += n;
    }
    let mut b = s.len();
    while b > a {
        let mut c = b - 1;
        while c > a && s[c] & 0xC0 == 0x80 {
            c -= 1;
        }
        if py_space(s, c) != b - c {
            break;
        }
        b = c;
    }
    &s[a..b]
}

/// The longest proper prefix of `tag` that `text` ends with.
///
/// Upstream: `tool_scan.zig:56  pub fn partial`.
pub fn partial(text: &[u8], tag: &[u8]) -> usize {
    let mut k = (tag.len() - 1).min(text.len());
    while k > 0 {
        if text.ends_with(&tag[..k]) {
            return k;
        }
        k -= 1;
    }
    0
}

/// Trailing text that may still become a calls block's opening tag.
///
/// Upstream: `tool_scan.zig:63  pub fn hold`.
pub fn hold(text: &[u8]) -> usize {
    let mut most: usize = 0;
    for t in OPEN_TAGS {
        most = most.max(partial(text, t));
    }
    most
}

/// A matched `[start, end)` in the text.
///
/// Upstream: `tool_scan.zig:69  pub const Match`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Match {
    pub start: usize,
    pub end: usize,
}

/// `<｜DSML｜` (or `</｜DSML｜`) at `i`, then `\s?`: where the tag's name
/// starts.
fn mark_at(s: &[u8], i: usize, close: bool) -> Option<usize> {
    let m = if close { MARK_CLOSE } else { MARK };
    let rest = s.get(i..)?;
    rest.starts_with(m).then_some(i + m.len())
}

fn word(s: &[u8], at: usize, w: &[u8]) -> Option<usize> {
    s.get(at..)?.starts_with(w).then_some(at + w.len())
}

/// `\s?` + one of `names`: the end of the name, else none (the optional space
/// given back when the name fails).
fn spaced_word(s: &[u8], at: usize, names: &[&[u8]]) -> Option<usize> {
    let sp = py_space(s, at);
    for from in [at + sp, at] {
        for n in names {
            if let Some(e) = word(s, from, n) {
                return Some(e);
            }
        }
        if sp == 0 {
            break;
        }
    }
    None
}

fn spaces(s: &[u8], at: usize) -> usize {
    let mut k = at;
    loop {
        let n = py_space(s, k);
        if n == 0 {
            return k;
        }
        k += n;
    }
}

/// The first `<｜DSML｜\s?(calls|tool_calls|function_calls)>` (or its `</`
/// form) in `s[from..to]`.
///
/// Upstream: `tool_scan.zig:102  pub fn blockTag`.
pub fn block_tag(s: &[u8], from: usize, to: usize, close: bool) -> Option<Match> {
    let t = &s[..to];
    let mut i = from;
    while let Some(p) = index_of(t, i, if close { MARK_CLOSE } else { MARK }) {
        let n = mark_at(t, p, close).expect("the mark just matched");
        if let Some(e) = spaced_word(t, n, &BLOCK_NAMES) {
            if e < t.len() && t[e] == b'>' {
                return Some(Match {
                    start: p,
                    end: e + 1,
                });
            }
        }
        i = p + 1;
    }
    None
}

/// A header read at a position: matched, refused, or cut off by the end of
/// the text (it may match later).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Got {
    Ok,
    No,
    More,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Step {
    got: Got,
    at: usize,
}

impl Step {
    fn new(got: Got) -> Step {
        Step { got, at: 0 }
    }
}

fn word_step(t: &[u8], at: usize, w: &[u8]) -> Step {
    let have = &t[at..];
    if have.starts_with(w) {
        return Step {
            got: Got::Ok,
            at: at + w.len(),
        };
    }
    Step::new(if have.len() < w.len() && w.starts_with(have) {
        Got::More
    } else {
        Got::No
    })
}

/// `\s?` + one of `names`, three-way.
fn spaced_step(t: &[u8], at: usize, names: &[&[u8]]) -> Step {
    if at >= t.len() {
        return Step::new(Got::More);
    }
    let sp = py_space(t, at);
    let mut more = false;
    for n in names {
        let st = word_step(t, at + sp, n);
        if st.got == Got::Ok {
            return st;
        }
        more = more || st.got == Got::More;
    }
    if sp > 0 {
        for n in names {
            if word_step(t, at, n).got == Got::Ok {
                return word_step(t, at, n);
            }
        }
    }
    Step::new(if more { Got::More } else { Got::No })
}

/// `\s+` (`plus`) or `\s*` then `c`.
fn spaced_char(t: &[u8], at: usize, plus: bool, c: u8) -> Step {
    let sp = spaces(t, at);
    if sp >= t.len() {
        return Step::new(Got::More);
    }
    if plus && sp == at {
        return Step::new(Got::No);
    }
    if t[sp] == c {
        Step {
            got: Got::Ok,
            at: sp + 1,
        }
    } else {
        Step::new(Got::No)
    }
}

/// `\s+` then `w`.
fn spaced_then(t: &[u8], at: usize, w: &[u8]) -> Step {
    let sp = spaces(t, at);
    if sp >= t.len() {
        return Step::new(Got::More);
    }
    if sp == at {
        return Step::new(Got::No);
    }
    word_step(t, sp, w)
}

/// A matched invoke header and its name.
///
/// Upstream: `tool_scan.zig:154  pub const Invoke`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Invoke<'a> {
    pub m: Match,
    pub name: &'a [u8],
}

/// A match, a refusal, or a possible later match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe<T> {
    Ok(T),
    No,
    More,
}

/// `<｜DSML｜\s?invoke\s+name="([^"]*)"\s*>`.
///
/// Upstream: `tool_scan.zig:160  pub fn invokeAt`.
pub fn invoke_at(t: &[u8], p: usize) -> Probe<Invoke<'_>> {
    let Some(n) = mark_at(t, p, false) else {
        return Probe::No;
    };
    let e = spaced_step(t, n, &[b"invoke"]);
    match e.got {
        Got::Ok => {}
        Got::More => return Probe::More,
        Got::No => return Probe::No,
    }
    let q = spaced_then(t, e.at, b"name=\"");
    match q.got {
        Got::Ok => {}
        Got::More => return Probe::More,
        Got::No => return Probe::No,
    }
    let Some(close) = index_of(t, q.at, b"\"") else {
        return Probe::More;
    };
    let gt = spaced_char(t, close + 1, false, b'>');
    match gt.got {
        Got::Ok => {}
        Got::More => return Probe::More,
        Got::No => return Probe::No,
    }
    Probe::Ok(Invoke {
        m: Match {
            start: p,
            end: gt.at,
        },
        name: &t[q.at..close],
    })
}

/// A search's first whole header and where to search again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Search<T> {
    pub hit: Option<T>,
    pub again: usize,
}

/// The first whole header at/after `from`, and where to search again (the
/// first cut-off header, or before a late tag).
pub(crate) fn search_heads<'a, T>(t: &'a [u8], from: usize, at: fn(&'a [u8], usize) -> Probe<T>) -> Search<T> {
    let mut i = from;
    let mut first_more: Option<usize> = None;
    while let Some(p) = index_of(t, i, MARK) {
        match at(t, p) {
            Probe::Ok(h) => {
                return Search {
                    hit: Some(h),
                    again: p,
                };
            }
            Probe::More => {
                if first_more.is_none() {
                    first_more = Some(p);
                }
            }
            Probe::No => {}
        }
        i = p + 1;
    }
    Search {
        hit: None,
        again: first_more.unwrap_or_else(|| from.max(t.len().saturating_sub(MARK.len() - 1))),
    }
}

/// The first whole invoke header in `s[from..to]`.
///
/// Upstream: `tool_scan.zig:190  pub fn invokeOpen`.
pub fn invoke_open(s: &[u8], from: usize, to: usize) -> Option<Invoke<'_>> {
    if from > to {
        return None;
    }
    search_heads(&s[..to], from, invoke_at).hit
}

/// The first `</｜DSML｜\s?invoke>` in `s[from..to]`.
///
/// Upstream: `tool_scan.zig:195  pub fn invokeEnd`.
pub fn invoke_end(s: &[u8], from: usize, to: usize) -> Option<Match> {
    if from > to {
        return None;
    }
    let t = &s[..to];
    let mut i = from;
    while let Some(p) = index_of(t, i, MARK_CLOSE) {
        if let Some(e) = spaced_word(t, mark_at(t, p, true).expect("the mark"), &[b"invoke>"]) {
            return Some(Match { start: p, end: e });
        }
        i = p + 1;
    }
    None
}

/// A parameter's opening tag.
///
/// Upstream: `tool_scan.zig:207  pub const ParamHead`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamHead<'a> {
    pub start: usize,
    pub end: usize,
    pub name: &'a [u8],
    pub string: bool,
}

/// `<｜DSML｜\s?parameter\s+name="([^"]*)"\s+string="(true|false)"\s*>`.
///
/// Upstream: `tool_scan.zig:209  pub fn paramHeadAt`.
pub fn param_head_at(t: &[u8], p: usize) -> Probe<ParamHead<'_>> {
    let Some(n) = mark_at(t, p, false) else {
        return Probe::No;
    };
    let e = spaced_step(t, n, &[b"parameter"]);
    match e.got {
        Got::Ok => {}
        Got::More => return Probe::More,
        Got::No => return Probe::No,
    }
    let q = spaced_then(t, e.at, b"name=\"");
    match q.got {
        Got::Ok => {}
        Got::More => return Probe::More,
        Got::No => return Probe::No,
    }
    let Some(close) = index_of(t, q.at, b"\"") else {
        return Probe::More;
    };
    let v = spaced_then(t, close + 1, b"string=\"");
    match v.got {
        Got::Ok => {}
        Got::More => return Probe::More,
        Got::No => return Probe::No,
    }
    let yes = word_step(t, v.at, b"true\"");
    let no = word_step(t, v.at, b"false\"");
    let flag = if yes.got == Got::Ok {
        yes
    } else if no.got == Got::Ok {
        no
    } else if yes.got == Got::More || no.got == Got::More {
        return Probe::More;
    } else {
        return Probe::No;
    };
    let gt = spaced_char(t, flag.at, false, b'>');
    match gt.got {
        Got::Ok => {}
        Got::More => return Probe::More,
        Got::No => return Probe::No,
    }
    Probe::Ok(ParamHead {
        start: p,
        end: gt.at,
        name: &t[q.at..close],
        string: yes.got == Got::Ok,
    })
}

/// The first `</｜DSML｜\s?parameter>` in `t[from..]`.
///
/// Upstream: `tool_scan.zig:227  pub fn paramClose`.
pub fn param_close(t: &[u8], from: usize) -> Option<Match> {
    if from > t.len() {
        return None;
    }
    let mut i = from;
    while let Some(p) = index_of(t, i, MARK_CLOSE) {
        if let Some(e) = spaced_word(t, mark_at(t, p, true).expect("the mark"), &[b"parameter>"]) {
            return Some(Match { start: p, end: e });
        }
        i = p + 1;
    }
    None
}

/// A whole parameter: its name, kind, raw value and end.
///
/// Upstream: `tool_scan.zig:237  const Param`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Param<'a> {
    pub name: &'a [u8],
    pub string: bool,
    pub raw: &'a [u8],
    pub end: usize,
}

/// The leftmost whole parameter in `s[from..to]` (the lazy value up to the
/// first closing tag).
///
/// Upstream: `tool_scan.zig:240  pub fn paramIn`.
pub fn param_in(s: &[u8], from: usize, to: usize) -> Option<Param<'_>> {
    if from > to {
        return None;
    }
    let t = &s[..to];
    let mut i = from;
    while let Some(p) = index_of(t, i, MARK) {
        let h = match param_head_at(t, p) {
            Probe::Ok(h) => h,
            _ => {
                i = p + 1;
                continue;
            }
        };
        let Some(c) = param_close(t, h.end) else {
            i = p + 1;
            continue;
        };
        return Some(Param {
            name: h.name,
            string: h.string,
            raw: &t[h.end..c.start],
            end: c.end,
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the Python whitespace strip and the
    /// held-back partial tags.
    #[test]
    fn strip_and_hold_follow_python() {
        assert_eq!(py_strip(" \t\n x \u{a0}".as_bytes()), b"x");
        assert_eq!(py_strip("\u{2000}".as_bytes()), b"");
        assert_eq!(partial("ab<｜".as_bytes(), "<｜DSML｜".as_bytes()), 4);
        assert_eq!(hold("text<｜DSML｜tool".as_bytes()), 15);
        assert_eq!(hold(b"plain"), 0);
    }

    /// Upstream has no walk; the port pins the block and invoke matchers.
    #[test]
    fn the_markup_matchers_find_whole_tags() {
        let text =
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">body</｜DSML｜invoke>".as_bytes();
        assert_eq!(
            block_tag(text, 0, text.len(), false),
            Some(Match { start: 0, end: 22 })
        );
        let inv = invoke_open(text, 0, text.len()).expect("invoke");
        assert_eq!(inv.name, b"f");
        assert_eq!(
            invoke_end(text, inv.m.end, text.len()).map(|m| m.end),
            Some(text.len())
        );

        // A header cut off by the text's end is not whole yet.
        let cut = "<｜DSML｜invoke name=\"f".as_bytes();
        assert_eq!(invoke_open(cut, 0, cut.len()), None);
        assert_eq!(block_tag(text, 0, text.len(), true), None);
    }

    /// Upstream has no walk; the port pins the parameter reader.
    #[test]
    fn parameters_read_name_kind_and_raw_value() {
        let text =
            "<｜DSML｜parameter name=\"a\" string=\"true\">hi</｜DSML｜parameter>".as_bytes();
        let p = param_in(text, 0, text.len()).expect("param");
        assert_eq!(p.name, b"a");
        assert!(p.string);
        assert_eq!(p.raw, b"hi");
        assert_eq!(p.end, text.len());

        let bad = "<｜DSML｜parameter name=\"a\" string=\"yes\">x</｜DSML｜parameter>".as_bytes();
        assert_eq!(param_in(bad, 0, bad.len()), None);
    }
}

//! A legacy envelope closer outside a JSON-led payload's strings,
//! retained between stream feeds.
//!
//! Port of `zig/src/server/tool_json_close.zig` (75 lines).

const TAG: &str = "</tool_call>";

/// The closer's retained state across feeds (upstream tool_json_close.zig:6
/// Closer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Closer {
    pub at: usize,
    /// decided by the payload's first non-blank byte, once one has arrived
    pub json: Option<bool>,
    pub in_string: bool,
    pub escaped: bool,
}

impl Closer {
    /// The closer's start in `text` (the reply so far), or None until it
    /// has arrived whole (upstream tool_json_close.zig:13 next).
    pub fn next(&mut self, text: &str) -> Option<usize> {
        if self.json.is_none() {
            while self.at < text.len() && matches!(text.as_bytes()[self.at], b' ' | b'\t' | b'\r' | b'\n') {
                self.at += 1;
            }
            if self.at >= text.len() {
                // nothing to decide on yet
                return None;
            }
            self.json = Some(matches!(text.as_bytes()[self.at], b'{' | b'['));
        }
        if !self.json.expect("decided") {
            // not JSON: the first closer anywhere; a feed resumes where a
            // partial closer may begin
            if let Some(at) = find_ignore_case_pos(text, self.at, TAG) {
                return Some(at);
            }
            self.at = self.at.max(text.len().saturating_sub(TAG.len() - 1));
            return None;
        }
        while self.at < text.len() {
            let ch = text.as_bytes()[self.at];
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if ch == b'\\' {
                    self.escaped = true;
                } else if ch == b'"' {
                    self.in_string = false;
                }
            } else if ch == b'"' {
                self.in_string = true;
            } else if ch == b'<' {
                let rest = &text.as_bytes()[self.at..];
                // a closer cut by the feed's end is looked at again with the
                // next feed, not stepped over
                if rest.len() < TAG.len() {
                    if starts_ignore_case(TAG, rest) {
                        return None;
                    }
                } else if starts_ignore_case(&text[self.at..], TAG.as_bytes()) {
                    return Some(self.at);
                }
            }
            self.at += 1;
        }
        None
    }
}

/// Whether `haystack` starts with `needle`, ASCII case-insensitively
/// (Zig's `startsWithIgnoreCase(haystack, needle)`; the needle may be the
/// shorter one).
fn starts_ignore_case(haystack: &str, needle: &[u8]) -> bool {
    needle.len() <= haystack.len() && haystack.as_bytes()[..needle.len()].eq_ignore_ascii_case(needle)
}

fn find_ignore_case_pos(text: &str, from: usize, needle: &str) -> Option<usize> {
    let low = text.as_bytes()[from..].to_ascii_lowercase();
    low.windows(needle.len())
        .position(|w| w == needle.as_bytes())
        .map(|p| p + from)
}

/// One search from `at` over the whole text (upstream tool_json_close.zig:49
/// find).
pub fn find(text: &str, at: usize) -> Option<usize> {
    let mut closer = Closer {
        at,
        ..Closer::default()
    };
    closer.next(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_closer_found_whole_or_fed_a_byte_at_a_time_json_led_or_not_never_inside_a_json_string() {
        // upstream tool_json_close.zig:54's test
        let cases: [(&str, Option<usize>); 7] = [
            ("{\"a\":\"</tool_call>\"}</tool_call>", Some(20)),
            ("  {\"q\":1}\n</TOOL_CALL>", Some(10)),
            ("<function=other>\n\"x\n</function>\n</tool_call>", Some(32)),
            ("lookup<arg_key>q</arg_key><arg_value>\"</arg_value></tool_call>", Some(50)),
            ("{\"q\":1} 1 < 2 </tool_call>", Some(14)),
            ("{\"q\":\"open", None),
            ("   ", None),
        ];
        for (text, want) in cases {
            assert_eq!(find(text, 0), want, "{text:?}");
            let mut c = Closer::default();
            let mut got = None;
            for n in 1..=text.len() {
                got = c.next(&text[..n]);

                if got.is_some() {
                    break;
                }
            }
            assert_eq!(got, want, "fed: {text:?}");
        }
    }
}

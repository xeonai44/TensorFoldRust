//! Restores the marks a tool string's splitting left: `\0{i}\0` back to the
//! quoted value i.

/// Each mark `\0{i}\0` in `text` as `quoted[i]`, as replacing i = 0, 1, ...
/// in turn does; no `quoted` has a NUL.
///
/// Where two marks share a NUL (the call's own text has NULs), the lower
/// index is taken first and then the leftmost.
pub fn put_back(text: &str, quoted: &[&str]) -> String {
    let nul: Vec<usize> = text
        .bytes()
        .enumerate()
        .filter(|(_, ch)| *ch == 0)
        .map(|(at, _)| at)
        .collect();
    let n = &nul;
    // index << 64 | the NUL that opens the mark
    let mut marks: Vec<u128> = Vec::new();
    for k in 0..n.len().saturating_sub(1) {
        let digits = &text[n[k] + 1..n[k + 1]];
        if digits.is_empty()
            || (digits.len() > 1 && digits.starts_with('0'))
            || !digits.bytes().all(|b| b.is_ascii_digit())
        {
            continue;
        }
        let Ok(index) = digits.parse::<usize>() else {
            continue;
        };
        if index < quoted.len() {
            marks.push(((index as u128) << 64) | k as u128);
        }
    }
    // one pass over the text, then M log M for M marks
    marks.sort_unstable();
    // the index of the mark each NUL opens
    let mut opens: Vec<Option<usize>> = vec![None; n.len()];
    for m in marks {
        let k = m as usize;
        // a NUL is taken when it opens a mark or closes the one before it
        if opens[k].is_none() && opens[k + 1].is_none() && (k == 0 || opens[k - 1].is_none()) {
            opens[k] = Some((m >> 64) as usize);
        }
    }
    let mut out = String::new();
    let mut cursor: usize = 0;
    for (k, open) in opens.iter().enumerate() {
        if let Some(index) = open {
            out.push_str(&text[cursor..n[k]]);
            out.push_str(quoted[*index]);
            cursor = n[k + 1] + 1;
        }
    }
    out.push_str(&text[cursor..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One mark stands for its quoted value, and text without marks stays.
    #[test]
    fn a_mark_becomes_its_quoted_value() {
        assert_eq!(put_back("plain", &["X"]), "plain");
        assert_eq!(put_back("a\u{0}1\u{0}b", &["unused", "X"]), "aXb");
        assert_eq!(put_back("\u{0}0\u{0}", &["A"]), "A");
    }

    /// A mark whose digits are empty, leading-zero, non-numeric or past the
    /// table is left as text.
    #[test]
    fn a_malformed_or_out_of_range_mark_stays() {
        assert_eq!(put_back("\u{0}\u{0}", &["A"]), "\u{0}\u{0}");
        assert_eq!(put_back("\u{0}012\u{0}", &["A"]), "\u{0}012\u{0}");
        assert_eq!(put_back("\u{0}x\u{0}", &["A"]), "\u{0}x\u{0}");
        assert_eq!(put_back("\u{0}9\u{0}", &["A"]), "\u{0}9\u{0}");
    }

    /// Two marks sharing a NUL resolve to the lower index first, then the
    /// leftmost: the second is left as text.
    #[test]
    fn shared_nuls_resolve_lowest_then_leftmost() {
        assert_eq!(put_back("\u{0}0\u{0}1\u{0}", &["A", "B"]), "A1\u{0}");
    }
}

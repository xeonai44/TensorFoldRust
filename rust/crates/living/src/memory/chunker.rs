//! Heading- and paragraph-aware chunker for Folded Memory Weights; keeps
//! title context, gates on section text.
//!
//! Port of `zig/src/living/memory/chunker.zig` (447 lines). Allocators
//! become owning `String`s and the token-counter vtable a `Fn` reference.

/// One piece of a document.
///
/// Upstream: `chunker.zig:5  pub const Chunk`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// Full text compiled into KV + recurrent weights (with doc title header
    /// if split).
    pub full_text: String,
    /// Unique section body used for primary gate prototypes.
    pub unique_body: String,
    /// Repeated doc title (empty if single chunk or no heading) -> 0.72x gate
    /// weight.
    pub title_line: String,
    /// Short factual statement -> neutral user-stated framing + concept cues.
    pub is_small_fact: bool,
}

/// A caller's token count.
///
/// Upstream: `chunker.zig:31  pub const TokenCounter`.
pub type TokenCounter<'c> = &'c dyn Fn(&str) -> usize;

fn trim_all(s: &str) -> &str {
    s.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'))
}

fn trim_line(s: &str) -> &str {
    s.trim_matches(|c| matches!(c, ' ' | '\t' | '\r'))
}

/// Approximate token count (used when the caller passes no tokenizer
/// callback); ~3.6 chars/token.
///
/// Upstream: `chunker.zig:25  fn approxTokens`.
fn approx_tokens(s: &str) -> usize {
    let trimmed = trim_all(s);
    if trimmed.is_empty() {
        return 0;
    }
    trimmed.len().div_ceil(4).max(1)
}

/// The callback's count or the approximation.
///
/// Upstream: `chunker.zig:36  fn countOf`.
fn count_of(counter: Option<TokenCounter<'_>>, text: &str) -> usize {
    match counter {
        Some(c) => c(text),
        None => approx_tokens(text),
    }
}

/// Whether a line opens a markdown heading of level 1 to 3.
///
/// Upstream: `chunker.zig:40  fn isHeadingLine`.
fn is_heading_line(line: &str) -> bool {
    let t = line.trim_start_matches([' ', '\t']);
    if t.len() < 2 || !t.starts_with('#') {
        return false;
    }
    let hashes = t.bytes().take_while(|&b| b == b'#').count();
    (1..=3).contains(&hashes) && hashes < t.len() && matches!(t.as_bytes()[hashes], b' ' | b'\t')
}

/// Splits `text` into one chunk or several heading/paragraph chunks bounded
/// by `max_chunk_tokens` (~750-900).
///
/// Upstream: `chunker.zig:49  pub fn chunkDocument`.
pub fn chunk_document(
    text: &str,
    max_chunk_tokens: usize,
    counter: Option<TokenCounter<'_>>,
) -> Vec<Chunk> {
    let clean = trim_all(text);
    if clean.is_empty() {
        return Vec::new();
    }

    let total_toks = count_of(counter, clean);
    if total_toks <= max_chunk_tokens {
        return vec![Chunk {
            full_text: clean.to_string(),
            unique_body: clean.to_string(),
            title_line: String::new(),
            is_small_fact: total_toks < 64,
        }];
    }

    // Extract the optional document title from the first line if it starts
    // with '#'.
    let first_nl = clean.find('\n').unwrap_or(clean.len());
    let first_line = trim_line(&clean[..first_nl]);
    let title: &str = if first_line.starts_with('#') {
        first_line
    } else {
        ""
    };

    // Split on markdown headings (`\n# `, `\n## `, `\n### `).
    let mut sections: Vec<&str> = Vec::new();
    {
        let bytes = clean.as_bytes();
        let mut start: usize = 0;
        let mut pos: usize = 0;
        while pos < bytes.len() {
            if bytes[pos] == b'\n' && pos + 1 < bytes.len() {
                let rest = &clean[pos + 1..];
                let line_end = rest.find('\n').unwrap_or(rest.len());
                if is_heading_line(&rest[..line_end]) {
                    let piece = trim_all(&clean[start..pos]);
                    if !piece.is_empty() {
                        sections.push(piece);
                    }
                    start = pos + 1;
                }
            }
            pos += 1;
        }
        let tail = trim_all(&clean[start..]);
        if !tail.is_empty() {
            sections.push(tail);
        }
    }

    // Fall back to blank-line paragraphs if there were no headings.
    if sections.len() <= 1 {
        sections.clear();
        for p in clean.split("\n\n") {
            let pt = trim_all(p);
            if !pt.is_empty() {
                sections.push(pt);
            }
        }
    }

    // Break any oversized section into paragraphs (keeping its heading).
    let mut atomic: Vec<String> = Vec::new();
    for sec in &sections {
        if count_of(counter, sec) <= max_chunk_tokens {
            atomic.push((*sec).to_string());
        } else {
            let nl = sec.find('\n').unwrap_or(sec.len());
            let hdr_cand = trim_line(&sec[..nl]);
            let hdr: &str = if hdr_cand.starts_with('#') {
                hdr_cand
            } else {
                ""
            };
            for p in sec.split("\n\n") {
                let ps = trim_all(p);
                if ps.is_empty() {
                    continue;
                }
                if !hdr.is_empty() && !ps.starts_with(hdr) {
                    atomic.push(format!("{hdr}\n{ps}"));
                } else {
                    atomic.push(ps.to_string());
                }
            }
        }
    }

    // Greedily pack atomic pieces into chunks of at most max_chunk_tokens.
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut buf: Vec<&str> = Vec::new();
    let mut buf_toks: usize = 0;
    for sec in &atomic {
        let tlen = count_of(counter, sec);
        if !buf.is_empty() && buf_toks + tlen > max_chunk_tokens {
            emit_chunk(&mut chunks, &buf, title);
            buf.clear();
            buf_toks = 0;
        }
        buf.push(sec);
        buf_toks += tlen;
    }
    if !buf.is_empty() {
        emit_chunk(&mut chunks, &buf, title);
    }
    chunks
}

/// Joins a chunk's parts under its title.
///
/// Upstream: `chunker.zig:161  fn emitChunk`.
fn emit_chunk(out: &mut Vec<Chunk>, parts: &[&str], title: &str) {
    let body = parts.join("\n\n");
    let has_prepended_title = !title.is_empty() && !body.starts_with(title);
    let full = if has_prepended_title {
        format!("{title}\n\n{body}")
    } else {
        body.clone()
    };
    let title_line = if has_prepended_title {
        title.to_string()
    } else {
        String::new()
    };
    out.push(Chunk {
        full_text: full,
        unique_body: body,
        title_line,
        is_small_fact: false,
    });
}

/// Formats a chunk into the neutral memory entry text compiled into KV +
/// recurrent weights.
///
/// Upstream: `chunker.zig:181  pub fn formatEntryText`.
pub fn format_entry_text(full_text: &str, is_small_fact: bool) -> String {
    let trimmed = trim_all(full_text);
    if is_small_fact {
        format!("\n- The user stated: {trimmed}\n")
    } else {
        format!("\n---\n{trimmed}\n---\n")
    }
}

/// Scores a line's factual density: numbers, codes, acronyms/proper nouns,
/// key-value bullets, section-lead bonus.
///
/// Upstream: `chunker.zig:190  fn factualSalienceScore`.
fn factual_salience_score(s: &str, is_section_lead: bool) -> f32 {
    let t = trim_all(s);
    if t.len() < 12 {
        return 0.0;
    }
    let mut score: f32 = if is_section_lead { 3.5 } else { 0.0 };
    // Key-value / structured bullet lines (e.g. "- Field: value") carry
    // dense reference facts.
    if t.starts_with('-') || t.starts_with('*') {
        score += 1.2;
    }
    if t[..t.len().min(48)].contains(':') {
        score += 1.8;
    }

    let mut digits: usize = 0;
    let mut codes: usize = 0;
    let mut proper_nouns: usize = 0;
    let mut word_idx: usize = 0;

    for tok in t.split(|c: char| {
        matches!(
            c,
            ' ' | '\t' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '"' | '\''
        )
    }) {
        if tok.is_empty() {
            continue;
        }
        let mut has_digit = false;
        let mut has_alpha = false;
        let mut has_upper = false;
        let mut has_dash_or_under = false;
        for ch in tok.chars() {
            if ch.is_ascii_digit() {
                has_digit = true;
            }
            if ch.is_ascii_alphabetic() {
                has_alpha = true;
            }
            if ch.is_ascii_uppercase() {
                has_upper = true;
            }
            if ch == '-' || ch == '_' {
                has_dash_or_under = true;
            }
        }
        if has_digit && has_alpha {
            codes += 1;
        } else if has_digit {
            digits += 1;
        } else if has_dash_or_under && has_upper && tok.len() >= 4 {
            codes += 1;
        } else if word_idx > 0
            && tok.len() >= 3
            && tok.starts_with(|c: char| c.is_ascii_uppercase())
        {
            proper_nouns += 1;
        }
        word_idx += 1;
    }
    score += (digits.min(6) as f32) * 2.5;
    score += (codes.min(6) as f32) * 3.8;
    score += (proper_nouns.min(8) as f32) * 1.8;

    // Slight length normalization so concise dense facts beat rambling
    // paragraphs.
    let denom: f32 = 1.0 + t.len() as f32 / 280.0;
    score / denom
}

/// Builds a verbatim cross-section index: round-robin sentence picks per
/// section, emitted under headings in order.
///
/// Upstream: `chunker.zig:236  pub fn buildExtractiveDigest`.
pub fn build_extractive_digest(
    chunks: &[Chunk],
    max_tokens: usize,
    counter: Option<TokenCounter<'_>>,
) -> String {
    if chunks.len() < 2 {
        return String::new();
    }

    struct Cand<'t> {
        sec_idx: usize,
        order_idx: usize,
        text: &'t str,
        score: f32,
        picked: bool,
    }

    let mut cands: Vec<Cand<'_>> = Vec::new();
    let mut sec_headings: Vec<&str> = Vec::new();
    let mut doc_title: &str = "";
    let mut order: usize = 0;
    let mut has_any_subheadings = false;

    // Pre-scan whether chunks contain markdown/numbered section headings.
    for ch in chunks {
        for raw_line in ch.unique_body.split('\n') {
            let line = trim_line(raw_line);
            if line.is_empty() {
                continue;
            }
            if is_heading_line(line) {
                if doc_title.is_empty() && ch.title_line.is_empty() {
                    doc_title = line;
                } else if line != ch.title_line && line != doc_title {
                    has_any_subheadings = true;
                }
            }
        }
    }
    if doc_title.is_empty() {
        for ch in chunks {
            if !ch.title_line.is_empty() {
                doc_title = &ch.title_line;
                break;
            }
        }
    }

    let mut cur_sec: usize = 0;
    let mut sent_in_sec: usize = 0;
    if has_any_subheadings {
        sec_headings.push("");
    } else {
        sec_headings.resize(chunks.len(), "");
    }

    for (ci, ch) in chunks.iter().enumerate() {
        if !has_any_subheadings {
            cur_sec = ci;
            sent_in_sec = 0;
        }
        for raw_line in ch.unique_body.split('\n') {
            let line = trim_line(raw_line);
            if line.is_empty() {
                continue;
            }
            if is_heading_line(line) {
                if line == doc_title || line == ch.title_line {
                    continue;
                }
                if has_any_subheadings {
                    sec_headings.push(line);
                    cur_sec = sec_headings.len() - 1;
                    sent_in_sec = 0;
                }
                continue;
            }
            // Split long prose paragraphs into individual sentences on ". ".
            let mut pos: usize = 0;
            while pos < line.len() {
                let mut end = line.len();
                let mut scan = pos;
                while scan + 2 < line.len() {
                    if line.as_bytes()[scan] == b'.'
                        && line.as_bytes()[scan + 1] == b' '
                        && line.as_bytes()[scan + 2].is_ascii_uppercase()
                    {
                        // Avoid splitting abbreviations like "Dr. Maren" or
                        // "Rev. 4".
                        let is_abbr = (scan >= 2
                            && matches!(&line[scan - 2..scan], "Dr" | "Mr" | "Ms"))
                            || (scan >= 3 && &line[scan - 3..scan] == "Rev");
                        if !is_abbr {
                            end = scan + 1;
                            break;
                        }
                    }
                    scan += 1;
                }
                let sent = line[pos..end].trim_matches(|c| matches!(c, ' ' | '\t' | '\r'));
                if sent.len() >= 16 {
                    let sc = factual_salience_score(sent, sent_in_sec == 0) + 0.1;
                    cands.push(Cand {
                        sec_idx: cur_sec,
                        order_idx: order,
                        text: sent,
                        score: sc,
                        picked: false,
                    });
                    order += 1;
                    sent_in_sec += 1;
                }
                pos = if end < line.len() {
                    end + 1
                } else {
                    line.len()
                };
            }
        }
    }

    if cands.is_empty() {
        return String::new();
    }

    let num_secs = sec_headings.len();
    let mut heading_counted = vec![false; num_secs];

    let mut used_toks: usize = if doc_title.is_empty() {
        0
    } else {
        count_of(counter, doc_title) + 4
    };
    let mut chosen_idx: Vec<usize> = Vec::new();

    // Serpentine round-robin over every section: odd rounds run back-to-front
    // so late sections are not starved.
    let mut round: usize = 0;
    while used_toks < max_tokens && round < 8 {
        let mut added_any = false;
        for k in 0..num_secs {
            let si = if round % 2 == 0 { k } else { num_secs - 1 - k };
            let mut best_i: Option<usize> = None;
            let mut best_sc: f32 = -1.0;
            for (idx, c) in cands.iter().enumerate() {
                if c.picked || c.sec_idx != si {
                    continue;
                }
                if c.score > best_sc {
                    best_sc = c.score;
                    best_i = Some(idx);
                }
            }
            if let Some(bi) = best_i {
                let hdr_cost: usize = if !heading_counted[si] && !sec_headings[si].is_empty() {
                    count_of(counter, sec_headings[si]) + 2
                } else {
                    0
                };
                let tlen = count_of(counter, cands[bi].text) + 2 + hdr_cost;
                if used_toks + tlen <= max_tokens || round == 0 {
                    cands[bi].picked = true;
                    heading_counted[si] = true;
                    chosen_idx.push(bi);
                    used_toks += tlen;
                    added_any = true;
                }
            }
        }
        if !added_any {
            break;
        }
        round += 1;
    }

    // Re-sort chosen verbatim sentences in original document order for clean
    // reading.
    chosen_idx.sort_by(|&a, &b| cands[a].order_idx.cmp(&cands[b].order_idx));

    let mut out = String::new();
    if !doc_title.is_empty() {
        out.push_str(doc_title);
        out.push('\n');
    }
    let mut last_sec: Option<usize> = None;
    for idx in chosen_idx {
        let c = &cands[idx];
        if last_sec != Some(c.sec_idx) {
            if !sec_headings[c.sec_idx].is_empty() {
                out.push_str(sec_headings[c.sec_idx]);
                out.push('\n');
            }
            last_sec = Some(c.sec_idx);
        }
        out.push_str("- ");
        out.push_str(c.text);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `chunker.zig:420  test "chunker: keeps small fact single and
    /// splits multi-section document preserving title"`.
    #[test]
    fn small_facts_stay_single_and_multisection_documents_split_with_the_title() {
        let small = chunk_document("My dog is named Barnaby.", 600, None);
        assert_eq!(small.len(), 1);
        assert!(small[0].is_small_fact);

        let doc = "# Halcyon-7 Manual\n\n## Section 1: Power\nAlpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi.\n\n## Section 2: Cooling\nOne two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen.";
        let parts = chunk_document(doc, 25, None);
        assert!(parts.len() >= 2);
        assert!(!parts[0].is_small_fact);
        let last = parts.last().expect("a chunk");
        assert!(last.full_text.starts_with("# Halcyon-7 Manual"));
        assert_eq!(last.title_line, "# Halcyon-7 Manual");

        let digest = build_extractive_digest(&parts, 120, None);
        assert!(!digest.is_empty());
    }

    /// Upstream has no walk for the entry text; this one pins both framings.
    #[test]
    fn entry_text_frames_facts_and_sections() {
        assert_eq!(
            format_entry_text("  a fact  ", true),
            "\n- The user stated: a fact\n"
        );
        assert_eq!(
            format_entry_text("a section", false),
            "\n---\na section\n---\n"
        );
    }

    /// Upstream has no walk for the counter; this one pins that it is used.
    #[test]
    fn a_counter_replaces_the_approximation() {
        let counter = |_text: &str| 500usize;
        let chunks = chunk_document("one two three", 600, Some(&counter));
        assert_eq!(chunks.len(), 1);
        assert!(!chunks[0].is_small_fact);
    }
}

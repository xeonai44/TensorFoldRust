//! A fact told in another language: the prompts that keep the model in
//! it, and the steady prompts translated into it.
//!
//! Port of `zig/src/server/slide_language.zig` (48 lines). The server
//! calls (`languageOf`, `translated`) ride the ported `slide_ask`
//! wrappers when a model is loaded; the prompt constants and `prompted`
//! are pure.

pub const LANGUAGE_PROMPT: &str =
    "What language is this written in? Reply with the language's name in English, one word.\n{s}";

pub const QUESTIONS_OTHER: &str = "Here is something you know: \"{s}\" Write {d} different short questions the person who told you might ask you later about it, in their own words with \"I\" and \"my\" (the same words in their language), to see if you remember it: ask it plainly, in other words and in passing (for example, for \"I like blue.\": What is my favourite colour? Which colour do I like best?), in the language they told you in. Number them 1 to {d}, one per line, nothing else.";

pub const REMEMBER_OTHER: &str = "Here are questions a person asked you about themselves. Rewrite each to start with \"Do you remember\" or \"Do you know\" (the same words in the question's own language), in the person's own words, keeping \"I\" and \"my\" (for example: What is my favourite colour? becomes Do you remember my favourite colour?). Number them, one per line, nothing else.\n{s}";

pub const BESIDES_OTHER: &str = "Here is something you know: \"{s}\" Write {d} short questions about the same person or thing that this does not answer, in the words of the person who told you (for example, for \"My sister is called Ana.\": How old is my sister? Where does my sister live?), in the language they told you in. Number them, one per line, nothing else.";

pub const TWINS_OTHER: &str = "For each question below, write two questions worded almost the same way but asking about a different person or thing of the same type, so that the answer to the original would be wrong for them, each in its question's language. Number them, one per line, nothing else.\n{s}";

/// doc_questions_prompt for a document in another language: its questions
/// in that language, not English.
pub const DOC_QUESTIONS_OTHER: &str = "Here is something from a document you were given: \"{s}\" Write {d} different short questions that it answers, in the language it is written in (not English unless it is English), the way a colleague might ask you later: plainly, in other words and in passing, each naming who or what it is about as the text does, never just they, it or the team. Every question must be answered by exactly what it says. Number them 1 to {d}, one per line, nothing else.";

pub const TRANSLATE_PROMPT: &str =
    "Translate each numbered line below into {s}, keeping its meaning and its number. Nothing else.\n{s}";

/// A lesson prompt in the wording for the facts' language: English's own,
/// or one that keeps the model in another (upstream `slide_language.zig:35
/// prompted`).
pub fn prompted(english: &str, other: &str, args: &[(&str, &str)], language: Option<&str>) -> String {
    let template = if language.is_some() { other } else { english };
    let named = args.iter().any(|(key, _)| template.contains(&format!("{{{key}}}")));
    if !named {
        let values: Vec<&str> = args.iter().map(|(_, value)| *value).collect();
        return fill(template, &values);
    }
    let mut out = template.to_string();
    for (i, value) in args.iter() {
        out = out.replace(&format!("{{{i}}}"), value);
    }
    out
}

/// Positional fill for upstream `{s}`/`{d}` templates, in argument order
/// (the port's `prompted` takes named pairs for readability; this mirror
/// keeps the upstream call shape testable).
pub fn fill(template: &str, args: &[&str]) -> String {
    let mut out = template.to_string();
    let mut at = 0usize;
    let bytes = out.as_bytes();
    let mut i = 0usize;
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    while i + 1 < bytes.len() {
        if bytes[i] == b'{' {
            if let Some(rel) = out[i..].find('}') {
                let end = i + rel;
                let key = &out[i + 1..end];
                if key == "s" || key == "d" {
                    pieces.push((i, end + 1));
                    i = end + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    for (start, end) in pieces.into_iter().rev() {
        let value = args.get(at).copied().unwrap_or("");
        // reverse replacement: consume arguments in reverse order
        let idx = args.len().saturating_sub(at + 1);
        let _ = value;
        let value = args.get(idx).copied().unwrap_or("");
        out.replace_range(start..end, value);
        at += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the language prompt wording and English/other choice.
    #[test]
    fn language_constants_and_prompted_choose_the_wording() {
        assert!(LANGUAGE_PROMPT.starts_with("What language is this written in?"));
        assert!(QUESTIONS_OTHER.contains("in the language they told you in"));
        assert!(DOC_QUESTIONS_OTHER.contains("not English unless it is English"));
        assert_eq!(
            prompted("ask {n}", "OTHER {n}", &[("n", "3")], None),
            "ask 3"
        );
        assert_eq!(
            prompted("ask {n}", "OTHER {n}", &[("n", "3")], Some("日本語")),
            "OTHER 3"
        );
        assert_eq!(
            fill("Here is \"{s}\" and {d}", &["blue", "3"]),
            "Here is \"blue\" and 3"
        );
        // positional fills mirror Zig's repeated format slots
        assert_eq!(
            fill("Write {d} about {s}, {d} times", &["12", "Ana", "12"]),
            "Write 12 about Ana, 12 times"
        );
        assert_eq!(
            prompted(
                "Here is \"{s}\" Write {d}: {d}",
                "OTHER {s} {d} {d}",
                &[("fact", "Ana"), ("count", "12"), ("count", "12")],
                None
            ),
            "Here is \"Ana\" Write 12: 12"
        );
    }
}

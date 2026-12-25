//! A lesson's concept cues and its contradiction check against what memory
//! already holds.
//!
//! Port of `zig/src/server/slide_memory_cues.zig` (133 lines). The pure
//! cue helpers and the model-backed cue/contradiction calls are ported
//! over `slide_ask::ask_in`; the folded-memory route remains with the
//! memory tranche.

use crate::slide_ask;
use crate::state::AppState;

/// ASCII-case-insensitive containment (upstream `slide_memory_cues.zig:18
/// containsCI`).
pub fn contains_ci(hay: &str, needle: &str) -> bool {
    if needle.is_empty() || needle.len() > hay.len() {
        return false;
    }
    let (h, n) = (hay.as_bytes(), needle.as_bytes());
    (0..=h.len() - n.len()).any(|i| h[i..i + n.len()].eq_ignore_ascii_case(n))
}

/// Deterministic concept-cluster synonym cues for short everyday facts
/// (upstream `slide_memory_cues.zig:35 deterministicSynonymCues`).
pub fn deterministic_synonym_cues(fact_text: &str) -> Option<String> {
    let clusters: [(&[&str], &str); 10] = [
        (
            &["colour", "color", "shade", "hue", "tint"],
            "colour color shade hue tint tone prefer",
        ),
        (
            &["dog", "puppy", "hound", "canine"],
            "dog pet puppy hound canine",
        ),
        (
            &["cat", "kitten", "feline"],
            "cat pet kitten feline",
        ),
        (
            &["sister", "brother", "sibling"],
            "sister brother sibling city town live lives moved",
        ),
        (&["robot", "droid"], "robot bot droid warehouse machine"),
        (
            &["deploy", "release", "rollout"],
            "deploy deployment deployments release rollout schedule",
        ),
        (
            &["password", "passcode"],
            "password passcode credential secret",
        ),
        (
            &["sailboat", "yacht", "marina", "berth", "moored"],
            "sailboat boat vessel yacht moored marina berth dock",
        ),
        (
            &["database", "postgres", "duckdb", "sqlite", "mysql"],
            "database db datastore sql storage backend",
        ),
        (
            &["capital", "france", "paris", "lyon"],
            "capital city country nation",
        ),
    ];
    let mut out = String::new();
    for (triggers, anchors) in clusters {
        if triggers.iter().any(|t| contains_ci(fact_text, t)) {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(anchors);
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Concept cues for short facts: deterministic synonym clusters first, else
/// a one-line LLM cue pass (upstream `slide_memory_cues.zig:69
/// generateConceptCues`).
pub fn generate_concept_cues(state: &AppState, fact_text: &str) -> Vec<u32> {
    if let Some(anchors) = deterministic_synonym_cues(fact_text) {
        return slide_ask::encode(state, &anchors).unwrap_or_default();
    }
    if std::env::var("TF_SLIDE_FAST_CUES").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        return Vec::new();
    }
    let prompt = format!(
        "List 8 single-word topic synonyms or related nouns on ONE line (comma-separated, no numbering, no questions, no pronouns) someone might use to ask about this fact.\nFact: {}\nKeywords:",
        fact_text.trim_matches([' ', '\t', '\r', '\n'])
    );
    let Ok(reply) = slide_ask::ask_in(state, &[], &prompt, 36, true) else {
        return Vec::new();
    };
    let mut trimmed = reply.content.trim_matches([' ', '\t', '\r', '\n']);
    if let Some(nl) = trimmed.find('\n') {
        trimmed = trimmed[..nl].trim_matches([' ', '\t', '\r', '\n']);
    }
    if traced() {
        crate::log::line(&format!(
            "slide(v6) trace: cues for '{}' -> '{trimmed}'",
            fact_text.trim_matches([' ', '\t', '\r', '\n'])
        ));
    }
    if trimmed.is_empty() {
        return Vec::new();
    }
    slide_ask::encode(state, trimmed).unwrap_or_default()
}

/// ASCII-case-insensitive prefix (upstream `slide_memory_cues.zig:93
/// startsWithCI`).
pub fn starts_with_ci(hay: &str, prefix: &str) -> bool {
    if prefix.len() > hay.len() {
        return false;
    }
    hay.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

/// Asks the model with stored memory active (`shipped = false`) whether
/// `new_text` replaces a recorded value (upstream
/// `slide_memory_cues.zig:102 verifyContradictionWithMemory`).
pub fn verify_contradiction_with_memory(state: &AppState, new_text: &str) -> bool {
    let prompt = format!(
        "Compare the new statement against your stored notes.\nNew statement: {}\nWrite ONE short sentence comparing what attribute each states, then on a new line write ONLY:\nVERDICT: COMPATIBLE (if both can be true at the same time, such as adding a hobby, activity, breed, or extra detail)\nor\nVERDICT: CONTRADICT (ONLY if the new statement replaces the exact same attribute with a different conflicting value, making the old value false).\nComparison:",
        new_text.trim_matches([' ', '\t', '\r', '\n'])
    );
    let Ok(reply) = slide_ask::ask_in(state, &[], &prompt, 40, false) else {
        return false;
    };
    let ans = reply.content.trim_matches([' ', '\t', '\r', '\n']);
    if traced() {
        crate::log::line(&format!(
            "slide(v6) revision probe: '{}' -> '{ans}'",
            new_text.trim_matches([' ', '\t', '\r', '\n'])
        ));
    }
    if contains_ci(ans, "verdict: contradict") {
        return true;
    }
    if contains_ci(ans, "verdict: compatible") {
        return false;
    }
    if let Some(nl) = ans.rfind('\n') {
        let last = ans[nl + 1..].trim_matches([' ', '\t', '\r', '\n', '.', '*', ':', '-']);
        return starts_with_ci(last, "contradict");
    }
    starts_with_ci(ans, "contradict")
}

/// TF_SLIDE_TRACE: lessons log their text, cues and verdicts (upstream
/// `slide_memory_cues.zig:131 traced`).
pub fn traced() -> bool {
    std::env::var("TF_SLIDE_TRACE").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the deterministic cue clusters fire on triggers and
    /// join in declaration order while case-insensitive helpers hold.
    #[test]
    fn deterministic_cues_and_case_helpers_follow_the_word_rules() {
        assert_eq!(
            deterministic_synonym_cues("My dog is called Ginger."),
            Some("dog pet puppy hound canine".to_string())
        );
        assert_eq!(
            deterministic_synonym_cues("My dog likes the colour blue."),
            Some("colour color shade hue tint tone prefer dog pet puppy hound canine".to_string())
        );
        assert_eq!(deterministic_synonym_cues("Nothing here matches."), None);
        assert!(contains_ci("VERDICT: CONTRADICT", "verdict: contradict"));
        assert!(!contains_ci("short", "longer"));
        assert!(starts_with_ci("Contradicts it", "contradict"));
        assert!(!starts_with_ci("Con", "contradict"));
    }
}

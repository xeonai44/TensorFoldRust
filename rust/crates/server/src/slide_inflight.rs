//! In-flight learning from chat: explicit facts, documents, policies and
//! corrections; ephemeral turns skipped.
//!
//! Port of `zig/src/server/slide_inflight.zig` (578 lines). The detector
//! (`Detected`, `detect`, `detectExchange`) and its test are ported here;
//! the background `Worker` queue rides the Folded Memory chat route and
//! remains for that tranche.

use crate::slide_memory_cues::{contains_ci, starts_with_ci};

/// Upstream `slide_inflight.zig:11 Detected`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Detected {
    pub text: String,
    pub source: &'static str,
    pub standing: bool,
    pub is_update: bool,
    pub needs_distill: bool,
}

impl Detected {
    fn new(text: &str, source: &'static str, standing: bool, is_update: bool) -> Detected {
        Detected {
            text: text.to_string(),
            source,
            standing,
            is_update,
            needs_distill: false,
        }
    }
}

/// Upstream `slide_inflight.zig:47 isEphemeral`.
fn is_ephemeral(t: &str) -> bool {
    if starts_with_ci(t, "in this alternate scenario") {
        return false;
    }
    const MARKERS: [&str; 12] = [
        "for this message",
        "just this once",
        "for this reply",
        "only for this",
        "just for now",
        "pretend ",
        "pretend that",
        "roleplay",
        "act as if",
        "for this joke",
        "in this example",
        "hypothetically",
    ];
    MARKERS.iter().any(|m| contains_ci(t, m))
}

/// Upstream `slide_inflight.zig:68 isUpdateSignal`.
fn is_update_signal(t: &str) -> bool {
    const CUES: [&str; 17] = [
        "actually,",
        "actually ",
        "correction:",
        "update:",
        "we switched",
        "we migrated",
        "we moved",
        "we changed",
        "changed to ",
        "moved to ",
        "switched to ",
        "migrated to ",
        "no longer ",
        "instead of ",
        "is now ",
        "are now ",
        "renamed to ",
    ];
    CUES.iter().any(|c| contains_ci(t, c))
}

/// Upstream `slide_inflight.zig:94 isQuestionOrCommand`.
fn is_question_or_command(t: &str) -> bool {
    if t.is_empty() {
        return true;
    }
    if t.ends_with('?') {
        return true;
    }
    const BLOCKED: [&str; 51] = [
        "what ", "who ", "when ", "where ", "why ", "how ", "which ", "do ", "does ", "did ",
        "is ", "are ", "was ", "were ", "can ", "could ", "would ", "should ", "will ",
        "explain ", "define ", "describe ", "list ", "write ", "translate ", "compute ",
        "calculate ", "summarize ", "tell me ", "give me ", "show me ", "compare ", "convert ",
        "name ", "solve ", "what's ", "who's ", "where's ", "when's ", "why's ", "how's ", "hi",
        "hello", "hey", "thanks", "thank you", "ok", "okay", "yes", "no", "",
    ];
    for b in BLOCKED {
        if b.is_empty() {
            continue;
        }
        if starts_with_ci(t, b) {
            let tb = t.as_bytes();
            if b.ends_with(' ')
                || t.len() == b.len()
                || matches!(tb.get(b.len()), Some(b'!' | b'.' | b','))
            {
                return true;
            }
        }
    }
    false
}

/// Upstream `slide_inflight.zig:124 isStandingDirective`.
fn is_standing_directive(t: &str) -> bool {
    if t.len() < 12 || t.len() > 260 || t.ends_with('?') {
        return false;
    }
    if is_ephemeral(t) {
        return false;
    }
    const PREFIXES: [&str; 15] = [
        "from now on, ",
        "from now on ",
        "always begin ",
        "always start ",
        "always reply ",
        "always respond ",
        "always answer ",
        "always end ",
        "always format ",
        "always use ",
        "never use ",
        "stop using ",
        "please stop using ",
        "please don't use ",
        "don't use ",
    ];
    PREFIXES.iter().any(|p| starts_with_ci(t, p))
}

/// Upstream `slide_inflight.zig:153 isImplicitMultiTurnCorrection`.
fn is_implicit_multi_turn_correction(t: &str) -> bool {
    if t.len() < 14 || t.len() > 360 || t.ends_with('?') {
        return false;
    }
    if is_ephemeral(t) {
        return false;
    }
    const OPENERS: [&str; 23] = [
        "no, ",
        "nope, ",
        "actually, ",
        "actually ",
        "wrong, ",
        "not quite, ",
        "that's outdated",
        "that is outdated",
        "that's wrong",
        "that is wrong",
        "correction:",
        "correction, ",
        "we switched ",
        "we migrated ",
        "we moved ",
        "we now use ",
        "we use ",
        "we no longer ",
        "stop ",
        "don't ",
        "please don't ",
        "",
        "",
    ];
    if OPENERS.iter().filter(|o| !o.is_empty()).any(|op| starts_with_ci(t, op)) {
        return true;
    }
    contains_ci(t, " instead of ")
        || contains_ci(t, " migrated from ")
        || contains_ci(t, " switched from ")
}

/// Backward-compatible single-turn detector wrapper (upstream
/// `slide_inflight.zig:172 detect`).
pub fn detect(raw_text: &str, force_learn: bool) -> Option<Detected> {
    detect_exchange(None, raw_text, force_learn)
}

/// Detects learnable user facts, documents, standing policies and
/// multi-turn corrections; skips questions (upstream
/// `slide_inflight.zig:177 detectExchange`).
pub fn detect_exchange(
    prev_assistant: Option<&str>,
    raw_text: &str,
    force_learn: bool,
) -> Option<Detected> {
    let t = raw_text.trim_matches([' ', '\t', '\r', '\n']);
    if t.len() < 8 || t.len() > 64_000 {
        return None;
    }
    if force_learn {
        let standing = is_standing_directive(t);
        let source: &'static str = if standing {
            "policy"
        } else if t.len() > 280 || t.contains('\n') {
            "document"
        } else {
            "chat"
        };
        return Some(Detected::new(t, source, standing, is_update_signal(t)));
    }
    if is_ephemeral(t) {
        return None;
    }
    const COLON_OPENERS: [&str; 13] = [
        "please remember",
        "remember",
        "memorize",
        "keep in mind",
        "keep this in mind",
        "for future reference",
        "note",
        "fyi",
        "learn this",
        "save this",
        "store this",
        "update",
        "correction",
    ];
    let first_nl = t.find('\n').unwrap_or(t.len());
    let header_end = first_nl.min(64);
    if let Some(colon) = t[..header_end].find(':') {
        let hdr = &t[..colon];
        for op in COLON_OPENERS {
            let hdr_ok = starts_with_ci(hdr, op)
                && (hdr.len() == op.len() || hdr.as_bytes().get(op.len()) == Some(&b' '));
            if hdr_ok {
                let payload = t[colon + 1..].trim_matches([' ', '\t', '\r', '\n']);
                if payload.len() >= 6
                    && !(payload.ends_with('?') && !payload.contains('\n'))
                {
                    let standing = is_standing_directive(payload);
                    let source: &'static str = if standing {
                        "policy"
                    } else if payload.len() > 280 || payload.contains("\n#") || payload.starts_with('#') {
                        "document"
                    } else {
                        "chat"
                    };
                    let is_upd = starts_with_ci(hdr, "update")
                        || starts_with_ci(hdr, "correction")
                        || is_update_signal(payload);
                    return Some(Detected::new(payload, source, standing, is_upd));
                }
            }
        }
    }
    const REMEMBER_PREFIXES: [&str; 9] = [
        "please remember that ",
        "remember that ",
        "don't forget that ",
        "do not forget that ",
        "keep in mind that ",
        "for future reference, ",
        "note that ",
        "fyi, ",
        "memorize that ",
    ];
    for p in REMEMBER_PREFIXES {
        if starts_with_ci(t, p) {
            let payload = t[p.len()..].trim_matches([' ', '\t', '\r', '\n']);
            if payload.len() < 6 {
                return None;
            }
            if payload.ends_with('?') && !payload.contains('\n') {
                return None;
            }
            let standing = is_standing_directive(payload);
            let source: &'static str = if standing {
                "policy"
            } else if payload.len() > 280 || payload.contains("\n#") || payload.starts_with('#') {
                "document"
            } else {
                "chat"
            };
            return Some(Detected::new(
                payload,
                source,
                standing,
                is_update_signal(payload),
            ));
        }
    }
    // 2. Implicit multi-turn conversational correction or feedback (ONLY
    // when replying to a prior assistant turn!)
    if prev_assistant.is_some() && is_implicit_multi_turn_correction(t) {
        let standing = is_standing_directive(t);
        let mut d = Detected::new(
            t,
            if standing { "policy" } else { "correction" },
            standing,
            true,
        );
        d.needs_distill = true;
        return Some(d);
    }
    if is_question_or_command(t) {
        return None;
    }
    // 3. Explicit standing behavioral policy directives
    if is_standing_directive(t) {
        let mut d = Detected::new(t, "policy", true, false);
        d.standing = true;
        return Some(d);
    }
    // 4. Self-disclosed declarative personal/project facts
    if t.len() <= 320 && !t.contains('?') {
        const SELF_STARTS: [&str; 12] = [
            "my ",
            "our ",
            "i live ",
            "i work ",
            "i prefer ",
            "i like ",
            "i use ",
            "actually, my ",
            "actually my ",
            "actually, our ",
            "actually our ",
            "in this alternate scenario, ",
        ];
        if SELF_STARTS.iter().any(|s| starts_with_ci(t, s)) {
            const VERBS: [&str; 25] = [
                " is ", " are ", " was ", " were ", " called ", " named ", " runs ", " uses ",
                " moved ", " lives ", " live ", " works ", " work ", " prefer ", " like ",
                " happen", " takes ", " has ", " have ", " keeps ", " switched", " migrated",
                " changed", " loves ", "",
            ];
            if VERBS
                .iter()
                .filter(|v| !v.is_empty())
                .any(|v| contains_ci(t, v))
            {
                return Some(Detected::new(t, "chat", false, is_update_signal(t)));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_inflight.zig` "slide_inflight(v6): catches facts,
    /// notes, policies, multi-turn corrections while rejecting questions &
    /// ephemeral prompts".
    #[test]
    fn catches_facts_notes_policies_multi_turn_corrections_while_rejecting_questions_and_ephemeral_prompts() {
        assert!(detect("What is the capital of France?", false).is_none());
        assert!(detect("Why does a pendulum slow down without a drive?", false).is_none());
        assert!(detect("Explain how a loom separates warp threads.", false).is_none());
        assert!(detect("What is my dog's name?", false).is_none());
        assert!(detect("Hello!", false).is_none());
        assert!(detect(
            "For this message only, pretend my name is Captain Zorg.",
            false
        )
        .is_none());
        assert!(detect_exchange(
            Some("Sure!"),
            "Just this once, always reply like a pirate.",
            false
        )
        .is_none());

        let d1 = detect("Remember that my dog is called Ginger.", false).unwrap();
        assert_eq!(d1.text, "my dog is called Ginger.");
        assert!(!d1.standing);

        let d1b = detect(
            "Remember this note: the backup inverter password is SOLAR-992.",
            false,
        )
        .unwrap();
        assert_eq!(d1b.text, "the backup inverter password is SOLAR-992.");
        assert!(!d1b.standing);

        let d2 = detect("My sister Ana moved to Edinburgh in March 2025.", false).unwrap();
        assert_eq!(d2.text, "My sister Ana moved to Edinburgh in March 2025.");
        assert!(d2.is_update);

        let d3 = detect("From now on, always begin every reply with [TF-LIVE].", false).unwrap();
        assert!(d3.standing);
        assert_eq!(d3.source, "policy");

        let d5 = detect_exchange(
            Some("You should query the Postgres database."),
            "No, actually we migrated from Postgres to DuckDB last month.",
            false,
        )
        .unwrap();
        assert!(d5.needs_distill);
        assert!(d5.is_update);
        assert!(!d5.standing);

        assert!(detect_exchange(
            None,
            "No, actually we migrated from Postgres to DuckDB last month.",
            false
        )
        .is_none());
    }
}

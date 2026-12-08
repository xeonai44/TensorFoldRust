//! Stable source metadata names keys; deterministic pack attestations
//! strengthen admission when locally verified.
//!
//! Port of `zig/src/families/flashnext/pack_source_binding.zig` (53 lines).

fn stable_line(line: &str) -> bool {
    !line.is_empty() && !line.starts_with("payload ")
}

/// Whether the current source metadata matches the recorded one: every
/// stable line in order, each payload line equal to the saved one it
/// follows (upstream pack_source_binding.zig:6 matches).
pub fn matches(recorded: &str, current: &str) -> bool {
    let mut left = recorded.split('\n').peekable();
    let mut right = current.split('\n');
    let mut saved: Option<&str> = None;
    for line in right.by_ref() {
        if line.is_empty() {
            continue;
        }
        if line.starts_with("payload ") {
            if saved != Some(line) {
                return false;
            }
            continue;
        }
        let mut found = false;
        for other in left.by_ref() {
            if !stable_line(other) {
                continue;
            }
            if other != line {
                return false;
            }
            saved = None;
            if let Some(next) = left.peek() {
                if next.starts_with("payload ") {
                    saved = left.next();
                }
            }
            found = true;
            break;
        }
        if !found {
            return false;
        }
    }
    for line in left.by_ref() {
        if stable_line(line) {
            return false;
        }
    }
    true
}

/// The payload evidence alone: every current shard's payload must match the
/// recorded one (upstream pack_source_binding.zig:40 matchesKnown).
pub fn matches_known(recorded: &str, current: &str) -> bool {
    let mut lines = current.split('\n');
    let mut shard: Option<&str> = None;
    for line in lines.by_ref() {
        if line.starts_with("shard ") {
            shard = Some(line);
        }
        if !line.starts_with("payload ") {
            continue;
        }
        let Some(name) = shard else {
            return false;
        };
        let mut saved = recorded.split('\n');
        let mut found = false;
        for candidate in saved.by_ref() {
            if candidate != name {
                continue;
            }
            let Some(digest) = saved.next() else {
                return false;
            };
            if digest != line {
                return false;
            }
            found = true;
            break;
        }
        if !found {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_metadata_walks_require_the_same_stable_lines_and_payloads() {
        // upstream carries no test in the file; the walk pins the rules
        let recorded = "a\nshard 0\npayload p0\nb\nshard 1\npayload p1\n";
        // the stable lines must match in order: b follows shard 0
        assert!(!matches(recorded, "a\nb\n"));
        assert!(matches(recorded, "a\nshard 0\npayload p0\nb\nshard 1\npayload p1\n"));
        // a changed stable line
        assert!(!matches(recorded, "a\nc\n"));
        // a payload with no saved one
        assert!(!matches(recorded, "payload p9\n"));
        // a payload after its stable line differs
        assert!(!matches(recorded, "a\nshard 0\npayload p9\n"));
        // a leftover stable line the current lacks
        assert!(!matches("a\nb\n", "a\n"));
        // the payload-only evidence
        assert!(matches_known(recorded, "shard 0\npayload p0\nshard 1\npayload p1\n"));
        assert!(!matches_known(recorded, "shard 0\npayload p9\n"));
        assert!(!matches_known(recorded, "payload p0\n")); // no shard named
        assert!(!matches_known("shard 0\n", "shard 0\npayload p0\n")); // the digest missing
    }
}

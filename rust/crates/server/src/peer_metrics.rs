//! A failed pair's bounded error label is exposed only after quarantine.
//!
//! Port of `zig/src/server/peer_metrics.zig` (16 lines). Upstream writes the
//! Prometheus family to a `std.Io.Writer`; here the text is returned as an
//! owned `String` for the scrape body to append.

/// The family's help and type lines (peer_metrics.zig:6).
pub const HEAD: &str = "# HELP tensorfold:pair_failed Quarantined pair failure by name.\n# TYPE tensorfold:pair_failed gauge\n";

/// One escaped label value: `\\` and `"` keep a backslash, a newline becomes
/// `\n`, every other byte is copied (peer_metrics.zig:7-14).
fn escape_label(why: &str) -> String {
    let mut out = String::with_capacity(why.len());
    for ch in why.chars() {
        match ch {
            '\\' | '"' => {
                out.push('\\');
                out.push(ch);
            }
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

/// `write` (peer_metrics.zig:4): nothing without a failure, else one
/// `tensorfold:pair_failed` gauge family carrying the failure name as `reason`.
pub fn write(failure: Option<&str>) -> String {
    let Some(why) = failure else {
        return String::new();
    };
    let mut out = String::with_capacity(HEAD.len() + why.len() + 48);
    out.push_str(HEAD);
    out.push_str("tensorfold:pair_failed{reason=\"");
    out.push_str(&escape_label(why));
    out.push_str("\"} 1\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A healthy status writes no family at all.
    /// Mirrors `pair_health_test.zig:140` and `:156` (before quarantine).
    #[test]
    fn a_healthy_pair_writes_nothing() {
        assert_eq!(write(None), "");
    }

    /// Mirrors `pair_health_test.zig:140`: a failed pair's exact family line.
    #[test]
    fn a_failed_pair_writes_the_exact_family() {
        assert_eq!(
            write(Some("TpPeerDown")),
            "# HELP tensorfold:pair_failed Quarantined pair failure by name.\n\
             # TYPE tensorfold:pair_failed gauge\n\
             tensorfold:pair_failed{reason=\"TpPeerDown\"} 1\n"
        );
        // Mirrors `pair_health_test.zig:156`.
        assert!(
            write(Some("TpPeerSilent"))
                .ends_with("tensorfold:pair_failed{reason=\"TpPeerSilent\"} 1\n")
        );
    }

    /// Port-added: every escape arm of `peer_metrics.zig:7-14`, and non-ASCII
    /// text kept as the same UTF-8 bytes.
    #[test]
    fn label_escapes_backslash_quote_and_newline() {
        let out = write(Some("a\\b\"c\nd é"));
        assert_eq!(
            out,
            "# HELP tensorfold:pair_failed Quarantined pair failure by name.\n\
             # TYPE tensorfold:pair_failed gauge\n\
             tensorfold:pair_failed{reason=\"a\\\\b\\\"c\\nd é\"} 1\n"
        );
    }
}

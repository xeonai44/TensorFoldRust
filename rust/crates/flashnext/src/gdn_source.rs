//! Runtime recurrent variants are checked edits of the maintained recorded
//! source.
//!
//! Port of `zig/src/families/flashnext/gdn_source.zig` (12 lines).

/// A source edit whose anchor did not appear exactly once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnPatch;

impl std::fmt::Display for GdnPatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GdnPatch")
    }
}

impl std::error::Error for GdnPatch {}

/// The last-row variant: the state store only from the final row
/// (upstream gdn_source.zig:3 last).
pub fn last(text: &str) -> Result<String, GdnPatch> {
    let from = "SO[((size_t(r) * NV + hv)";
    if text.matches(from).count() != 1 {
        return Err(GdnPatch);
    }
    Ok(text.replace(from, "if (r == R - 1) SO[((size_t(0) * NV + hv)"))
}

/// The peer variant: the second 24 head groups (upstream gdn_source.zig:8
/// peer).
pub fn peer(text: &str) -> Result<String, GdnPatch> {
    let from = "const int hv = int(threadgroup_position_in_grid.x);";
    if text.matches(from).count() != 1 {
        return Err(GdnPatch);
    }
    Ok(text.replace(
        from,
        "const int hv = int(threadgroup_position_in_grid.x) + 24;",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_edits_need_their_anchor_exactly_once() {
        let text = "a SO[((size_t(r) * NV + hv) b const int hv = int(threadgroup_position_in_grid.x); c";
        let got = last(text).unwrap();
        assert!(got.contains("if (r == R - 1) SO[((size_t(0) * NV + hv)"));
        let got = peer(text).unwrap();
        assert!(got.contains("threadgroup_position_in_grid.x) + 24;"));
        assert_eq!(last("none"), Err(GdnPatch));
        assert_eq!(peer("none"), Err(GdnPatch));
        assert_eq!(last(&format!("{text} {text}")), Err(GdnPatch));
    }
}

//! The 27B server's startup line: how many streams draft and the optional
//! suffixes.
//!
//! Port of `zig/src/native/qwen27_startup.zig` (44 lines). The formatting
//! writes into a caller buffer upstream; the port returns owned text.

/// The startup line's drafting clause: the smaller of `streams` and
/// `draft_slots`, or "" when none draft (upstream qwen27_startup.zig:6
/// draftWording).
pub fn draft_wording(streams: u32, draft_slots: u32) -> String {
    draft_wording_kind("DFlash2", streams, draft_slots)
}

/// `draft_wording` for a drafter named `kind` (DFlash for z-lab's v1
/// layout, DFlash2 for its successor) (upstream qwen27_startup.zig:11
/// draftWordingKind).
pub fn draft_wording_kind(kind: &str, streams: u32, draft_slots: u32) -> String {
    let drafts = streams.min(draft_slots);
    if drafts == 0 {
        return String::new();
    }
    if drafts == streams {
        if streams == 1 {
            return format!("{kind} drafts for the only stream");
        }
        if streams == 2 {
            return format!("{kind} drafts for both streams");
        }
        return format!("{kind} drafts for all {streams} streams");
    }
    format!("{kind} drafts for {drafts} of {streams} streams")
}

/// The startup line's fields (upstream qwen27_startup.zig:24 StartupLine).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StartupLine {
    pub streams: u32,
    pub context: u32,
    pub draft_slots: u32,
    pub images: bool,
    /// the drafter's name in the line
    pub drafter: &'static str,
}

impl StartupLine {
    /// The line with the stock drafter's name.
    pub fn new(streams: u32, context: u32, draft_slots: u32, images: bool) -> StartupLine {
        StartupLine {
            streams,
            context,
            draft_slots,
            images,
            drafter: "DFlash2",
        }
    }

    /// The formatted line (upstream qwen27_startup.zig:32 format).
    pub fn line(&self) -> String {
        let mut out = format!(
            "Qwen3.8-27B: {} stream{} of {} tokens",
            self.streams,
            if self.streams == 1 { "" } else { "s" },
            self.context
        );
        let drafting = draft_wording_kind(self.drafter, self.streams, self.draft_slots);
        if !drafting.is_empty() {
            out.push_str(&format!(", {drafting}"));
        }
        if self.images {
            out.push_str(", images read");
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_v1_drafters_line_names_dflash_a_dflash2_drafters_stays_dflash2() {
        // upstream qwen27_startup.zig:40's test
        let v1 = StartupLine {
            drafter: "DFlash",
            ..StartupLine::new(2, 4096, 8, false)
        };
        assert_eq!(
            v1.line(),
            "Qwen3.8-27B: 2 streams of 4096 tokens, DFlash drafts for both streams"
        );
        let stock = StartupLine::new(1, 4096, 8, false);
        assert_eq!(
            stock.line(),
            "Qwen3.8-27B: 1 stream of 4096 tokens, DFlash2 drafts for the only stream"
        );
    }

    #[test]
    fn the_drafting_clause_covers_every_count() {
        assert_eq!(draft_wording(3, 0), "");
        assert_eq!(draft_wording(2, 2), "DFlash2 drafts for both streams");
        assert_eq!(draft_wording(4, 2), "DFlash2 drafts for 2 of 4 streams");
        assert_eq!(draft_wording(5, 8), "DFlash2 drafts for all 5 streams");
        assert_eq!(draft_wording(1, 8), "DFlash2 drafts for the only stream");
        // the images suffix rides the line
        assert!(StartupLine::new(1, 8, 1, true).line().ends_with(", images read"));
    }
}

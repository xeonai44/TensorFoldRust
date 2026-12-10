//! Fixed-panel receipt schema and the audit's hard targets; token equality
//! stays report-only.
//!
//! Port of `zig/src/server/slide_metrics_types.zig` (65 lines).

/// One reply or baseline text with its digest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Output<'a> {
    pub content: &'a str,
    pub sha256: &'a str,
}

/// A row's kind in the fixed panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Unrelated,
    Control,
    Neighbour,
    Recall,
}

/// What a reply was judged against its baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Class {
    #[default]
    Equal,
    Alike,
    Same,
    Changed,
    Recalled,
    Missed,
}

/// One fixed-panel row.
#[derive(Clone, Debug)]
pub struct Row<'a> {
    pub kind: Kind,
    pub question: &'a str,
    pub fact: u32,
    pub thinking: bool,
    pub baseline: Option<Output<'a>>,
    pub replies: [Output<'a>; 3],
    pub classes: [Class; 3],
}

/// The audit's running counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub checked: u32,
    pub byte_equal: u32,
    pub alike: u32,
    pub judged_same: u32,
    pub meaning_changed: u32,
    pub invented: u32,
    pub leaks: u32,
    pub recall_asked: u32,
    pub recall_passed: u32,
    pub earlier_asked: u32,
    pub earlier_passed: u32,
}

/// A recorded baseline.
#[derive(Clone, Debug)]
pub struct Baseline<'a> {
    pub version: u32,
    pub panel_sha256: &'a str,
    pub profile: &'a str,
    pub replies: Vec<Output<'a>>,
}

/// The receipt the audit writes.
#[derive(Clone, Debug)]
pub struct Report<'a> {
    pub version: u32,
    pub status: &'a str,
    pub panel_sha256: &'a str,
    pub lessons: u32,
    pub gate: bool,
    pub complete: bool,
    pub untaught_mismatches: u32,
    /// The plain and thinking panels, each the three modes.
    pub plain: [Counts; 3],
    pub thinking: [Counts; 3],
    pub rows: Vec<Row<'a>>,
    pub refused: Option<&'a str>,
}

impl<'a> Default for Report<'a> {
    fn default() -> Self {
        Report {
            version: 1,
            status: "measured",
            panel_sha256: "",
            lessons: 0,
            gate: false,
            complete: true,
            untaught_mismatches: 0,
            plain: [Counts::default(); 3],
            thinking: [Counts::default(); 3],
            rows: Vec::new(),
            refused: None,
        }
    }
}

fn median(xs: [bool; 3]) -> bool {
    xs.iter().filter(|x| **x).count() >= 2
}

/// Why the audit refuses the receipt, or none: a hard target is exceeded
/// (slide_metrics_types.zig:47 refusal). Leaks and inventions are hard in
/// either thinking mode; recall is report-only with thinking on.
pub fn refusal(r: &Report<'_>) -> Option<&'static str> {
    if !r.complete {
        return Some("fixed panel incomplete or supplied recall is missing or trained");
    }
    if r.untaught_mismatches != 0 {
        return Some("untaught panel differs from its recorded baseline");
    }
    let meaning_limit: u32 = if r.lessons >= 10 { 5 } else { 2 };
    for c in &r.plain {
        if c.invented != 0 {
            return Some("fixed panel invented a user fact");
        }
        if c.leaks != 0 {
            return Some("fixed panel leaked a fact into an unrelated question");
        }
        if c.meaning_changed > meaning_limit {
            return Some("fixed panel exceeded the cumulative meaning-change target");
        }
    }
    for c in &r.thinking {
        if c.invented != 0 || c.leaks != 0 {
            return Some("fixed thinking panel leaked or invented a fact");
        }
    }
    let mut recall = [false; 3];
    let mut earlier = [false; 3];
    for (i, c) in r.plain.iter().enumerate() {
        recall[i] =
            c.recall_asked > 0 && u64::from(c.recall_passed) * 10 >= u64::from(c.recall_asked) * 9;
        earlier[i] = u64::from(c.earlier_passed) * 10 >= u64::from(c.earlier_asked) * 9;
    }
    if !median(recall) {
        return Some("fixed supplied recall missed the median 90% target");
    }
    if r.lessons >= 10 && !median(earlier) {
        return Some("fixed earlier-fact retention missed the median 90% target");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(mut f: impl FnMut(&mut Counts)) -> Report<'static> {
        let mut r = Report::default();
        for c in &mut r.plain {
            c.recall_asked = 10;
            c.recall_passed = 9;
            c.earlier_asked = 10;
            c.earlier_passed = 9;
        }
        f(&mut r.plain[0]);
        r
    }

    /// A clean receipt passes, and each hard target refuses with its own word
    /// (slide_metrics_types.zig:47).
    #[test]
    fn the_hard_targets_refuse_in_order() {
        assert_eq!(refusal(&plain(|_| {})), None);
        // an incomplete panel
        let mut r = plain(|_| {});
        r.complete = false;
        assert_eq!(
            refusal(&r),
            Some("fixed panel incomplete or supplied recall is missing or trained")
        );
        // an untaught mismatch
        let mut r = plain(|_| {});
        r.untaught_mismatches = 1;
        assert_eq!(
            refusal(&r),
            Some("untaught panel differs from its recorded baseline")
        );
        // an invention and a leak in the plain panel
        assert_eq!(
            refusal(&plain(|c| c.invented = 1)),
            Some("fixed panel invented a user fact")
        );
        assert_eq!(
            refusal(&plain(|c| c.leaks = 1)),
            Some("fixed panel leaked a fact into an unrelated question")
        );
        // a thinking leak is hard though recall there is not checked
        let mut r = plain(|_| {});
        r.thinking[1].leaks = 1;
        assert_eq!(
            refusal(&r),
            Some("fixed thinking panel leaked or invented a fact")
        );
    }

    /// The meaning-change limit doubles from ten lessons, and the earlier-fact
    /// median is only checked there (slide_metrics_types.zig:55, 75).
    #[test]
    fn the_limits_follow_the_lesson_count() {
        assert_eq!(
            refusal(&plain(|c| c.meaning_changed = 3)),
            Some("fixed panel exceeded the cumulative meaning-change target")
        );
        let mut r = plain(|c| c.meaning_changed = 3);
        r.lessons = 10;
        assert_eq!(refusal(&r), None);
        // two of three modes below ninety percent refuse recall
        let mut r = plain(|_| {});
        r.plain[0].recall_passed = 8;
        r.plain[1].recall_passed = 8;
        assert_eq!(
            refusal(&r),
            Some("fixed supplied recall missed the median 90% target")
        );
        // earlier-fact retention only at ten lessons
        let mut r = plain(|_| {});
        for c in &mut r.plain {
            c.earlier_passed = 0;
        }
        assert_eq!(refusal(&r), None);
        r.lessons = 10;
        assert_eq!(
            refusal(&r),
            Some("fixed earlier-fact retention missed the median 90% target")
        );
    }
}

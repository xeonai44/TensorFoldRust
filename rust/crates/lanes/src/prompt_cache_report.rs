//! One per-request cache report, with pressure changes and reminders rated
//! apart from its ordinary counters.
//!
//! Port of `zig/src/core/prompt_cache_report.zig` (43 lines) and its walk
//! (`prompt_cache_report_test.zig`). The Zig fixed 1024-byte output buffer is
//! kept as a byte-length bound with a named [`LineTooLong`] refusal; the
//! returned line owns its text rather than borrowing the buffer.

use crate::prompt_cache::{Snapshots, Store};

/// Upstream: `prompt_cache_report.zig:5  pub const Level`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Info,
    Warning,
}

/// One rendered report line. Upstream: `prompt_cache_report.zig:6  pub const Line`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    pub level: Level,
    pub text: String,
}

/// Pressure-report rate-limit memory. Upstream:
/// `prompt_cache_report.zig:7  pub const State`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub holding: bool,
    pub warned_at: Option<i128>,
}

/// Upstream: `prompt_cache_report.zig:11  pub const reminder_ns` (60 s).
pub const REMINDER_NS: i128 = 60 * 1_000_000_000;

/// The fixed report line buffer (upstream's `var buf: [1024]u8`) would have
/// overflowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineTooLong;

impl std::fmt::Display for LineTooLong {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("prompt cache report exceeds the fixed 1024-byte line buffer")
    }
}

impl std::error::Error for LineTooLong {}

/// Upstream: `prompt_cache_report.zig:43  const summary`.
const SUMMARY: &str = "prompt cache: {prompt} tokens, resumed at {from}, kept {kept}; {states} states, {held} MiB and {spare} MiB spare of {budget} MiB (hits {hits}, misses {misses}, evicted {evicted}, refused {refused}, failed {failed}, trimmed {trimmed})";

/// One log line after a prompt pass: where it resumed, how many states it
/// kept, and what the store holds. Tests stay quiet, as upstream's
/// `builtin.is_test` return.
///
/// Upstream: `prompt_cache_report.zig:14  pub fn report`.
pub fn report<F: Snapshots>(
    s: &mut Store<F>,
    prompt: usize,
    from: u32,
    kept: u64,
    now: i128,
) {
    if cfg!(test) {
        return;
    }
    let Ok(line) = render_at(s, prompt, from, kept, now) else {
        return;
    };
    // Upstream's std.log.info and std.log.warn both reach stderr; the line
    // text itself is unchanged.
    eprintln!("{}", line.text);
}

/// Format the current per-request line and update the pressure state.
///
/// Upstream: `prompt_cache_report.zig:25  pub fn renderAt`.
///
/// # Errors
/// [`LineTooLong`] when the rendered line exceeds the fixed 1024-byte buffer.
pub fn render_at<F: Snapshots>(
    s: &mut Store<F>,
    prompt: usize,
    from: u32,
    kept: u64,
    now: i128,
) -> Result<Line, LineTooLong> {
    if !s.hold && s.report_state.holding {
        s.report_state = State::default();
        return Ok(Line {
            level: Level::Info,
            text: "prompt cache: memory pressure cleared; new prompt states are kept again"
                .to_string(),
        });
    }
    let due = match s.report_state.warned_at {
        Some(at) => now - at >= REMINDER_NS,
        None => true,
    };
    if s.hold && due {
        let reminder = s.report_state.holding;
        s.report_state.holding = true;
        s.report_state.warned_at = Some(now);
        if reminder {
            return Ok(Line {
                level: Level::Warning,
                text: "prompt cache: memory pressure still prevents new prompt states"
                    .to_string(),
            });
        }
        let text = format!(
            "{}; memory pressure: new prompt states are not kept",
            summary(s, prompt, from, kept)
        );
        if text.len() > 1024 {
            return Err(LineTooLong);
        }
        return Ok(Line {
            level: Level::Warning,
            text,
        });
    }
    s.report_state.holding = s.hold;
    let text = summary(s, prompt, from, kept);
    if text.len() > 1024 {
        return Err(LineTooLong);
    }
    Ok(Line {
        level: Level::Info,
        text,
    })
}

fn summary<F: Snapshots>(
    s: &mut Store<F>,
    prompt: usize,
    from: u32,
    kept: u64,
) -> String {
    let spare = s.spare();
    SUMMARY
        .replace("{prompt}", &prompt.to_string())
        .replace("{from}", &from.to_string())
        .replace("{kept}", &kept.to_string())
        .replace("{states}", &s.entries.len().to_string())
        .replace("{held}", &(s.held >> 20).to_string())
        .replace("{spare}", &(spare >> 20).to_string())
        .replace("{budget}", &(s.budget >> 20).to_string())
        .replace("{hits}", &s.counts.hits.to_string())
        .replace("{misses}", &s.counts.misses.to_string())
        .replace("{evicted}", &s.counts.evicted.to_string())
        .replace("{refused}", &s.counts.refused.to_string())
        .replace("{failed}", &s.counts.failed.to_string())
        .replace("{trimmed}", &s.counts.trimmed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_cache::{Rules, Store as CacheStore};
    use crate::prompt_cache_fake::Fake;

    fn expect_contains(line: &Line, level: Level, text: &str) {
        assert_eq!(line.level, level, "{line:?}");
        assert!(line.text.contains(text), "{:?} lacks {text:?}", line.text);
    }

    /// Upstream: `prompt_cache_report_test.zig:12  test "memory pressure: a
    /// kept-zero report warns once, reminds at 60 seconds and clears at info"`.
    #[test]
    fn memory_pressure_warns_once_reminds_at_60_seconds_and_clears_at_info() {
        let fake = Fake::default();
        let mut store = CacheStore::new(fake.clone(), Rules::default(), 1 << 20);
        let s: i128 = 1_000_000_000;

        let normal = render_at(&mut store, 12, 0, 0, 0).unwrap();
        expect_contains(&normal, Level::Info, "kept 0;");
        assert!(!normal.text.contains("memory pressure"));

        store.hold = true;
        expect_contains(
            &render_at(&mut store, 12, 0, 0, s).unwrap(),
            Level::Warning,
            "kept 0;",
        );
        expect_contains(
            &render_at(&mut store, 12, 0, 0, 30 * s).unwrap(),
            Level::Info,
            "kept 0;",
        );
        let reminder = render_at(&mut store, 12, 0, 0, 61 * s).unwrap();
        assert_eq!(reminder.level, Level::Warning);
        assert_eq!(
            reminder.text,
            "prompt cache: memory pressure still prevents new prompt states"
        );
        expect_contains(
            &render_at(&mut store, 12, 0, 0, 62 * s).unwrap(),
            Level::Info,
            "kept 0;",
        );

        store.hold = false;
        let cleared = render_at(&mut store, 12, 0, 0, 63 * s).unwrap();
        assert_eq!(cleared.level, Level::Info);
        assert_eq!(
            cleared.text,
            "prompt cache: memory pressure cleared; new prompt states are kept again"
        );
        expect_contains(
            &render_at(&mut store, 12, 0, 0, 64 * s).unwrap(),
            Level::Info,
            "kept 0;",
        );

        store.hold = true;
        expect_contains(
            &render_at(&mut store, 12, 0, 0, 65 * s).unwrap(),
            Level::Warning,
            "memory pressure: new prompt states are not kept",
        );
    }
}

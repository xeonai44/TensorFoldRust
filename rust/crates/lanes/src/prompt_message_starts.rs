//! States at a chat request's message starts (`Request.message_starts`): an
//! edit of message N resumes from N's start.
//!
//! Port of `zig/src/core/prompt_message_starts.zig` (106 lines).

use crate::cache_modes::Span;
use crate::prompt_cache::{Rules, Snapshots, Store};
use crate::prompt_interior;

/// The latest `message_starts` starts under `history`, past `from`, each
/// `min_gap` from the others and the marks.
///
/// Upstream: `prompt_message_starts.zig:9  pub fn cuts`.
#[must_use]
pub fn cuts(
    r: Rules,
    prompt_len: usize,
    history: u32,
    from: u32,
    messages: &[u32],
    marks: &[u32],
) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut i = messages.len();
    while i > 0 && out.len() < r.message_starts as usize {
        i -= 1;
        let at = messages[i];
        if at >= history || history - at < r.min_gap {
            continue;
        }
        if at <= from || at.saturating_sub(from) < r.min_gap {
            break; // ascending starts: every earlier one is nearer still
        }
        if at as usize + r.lookahead as usize > prompt_len {
            continue;
        }
        let near = marks.iter().any(|&m| m.max(at) - m.min(at) < r.min_gap)
            || out.iter().any(|&m| m.saturating_sub(at) < r.min_gap);
        if !near {
            out.push(at);
        }
    }
    out.reverse();
    out
}

/// The rewind state sits at its message's start, role header included, so a
/// replaced last message resumes there too.
///
/// Upstream: `prompt_message_starts.zig:31  pub fn rewind`.
#[must_use]
pub fn rewind<F: Snapshots>(s: &Store<F>, rewind_len: u32) -> u32 {
    if s.rules.message_starts == 0 || rewind_len == 0 {
        return rewind_len;
    }
    for &at in s.message_starts.iter().rev() {
        if at > rewind_len {
            continue;
        }
        return if rewind_len - at < s.rules.min_gap {
            at
        } else {
            rewind_len
        };
    }
    rewind_len
}

/// Append the starts that fit in room only redundant states hold: they
/// never displace another conversation's state.
///
/// Upstream: `prompt_message_starts.zig:42  pub fn add`.
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn add<F: Snapshots>(
    s: &mut Store<F>,
    prompt: &[u32],
    born: u32,
    from: u32,
    history: u32,
    starts: &[u32],
    spans: &[Span],
    marks: Vec<u32>,
    endpoint: u32,
    endpoint_bytes: u64,
    restored: Option<u64>,
) -> Vec<u32> {
    if s.rules.message_starts == 0 || s.hold || s.message_starts.is_empty() {
        return marks;
    }
    if endpoint_bytes > 0 && endpoint_bytes > s.budget {
        return marks;
    }
    let candidates = cuts(
        s.rules,
        prompt.len(),
        history,
        from,
        &s.message_starts,
        &marks,
    );
    if candidates.is_empty() {
        return marks;
    }
    let mut required: Vec<u32> = marks.clone();
    for p in [
        if endpoint_bytes > 0 { endpoint } else { 0 },
        s.active_rewind_at,
    ] {
        if p > 0 && !required.contains(&p) {
            required.push(p);
        }
    }
    let mut used: u64 = 0;
    let mut slots: usize = required.len();
    for &p in &required {
        used = used.saturating_add(s.family.bytes(p));
    }
    for e in &s.entries {
        if e.expired {
            continue;
        }
        let required_ = required
            .iter()
            .any(|&p| prompt_interior::same(s, e, prompt, p, s.rules.lookahead, spans));
        if required_ {
            continue; // charged above at its new size
        }
        let protected = s
            .reservation_guard
            .as_ref()
            .is_some_and(|g| g.protects(s, e));
        if e.borrowers == 0
            && Some(e.id) != restored
            && !protected
            && crate::prompt_cache_policy::redundant(s, e, prompt, born)
        {
            continue;
        }
        used = used.saturating_add(e.bytes);
        slots += 1;
    }
    // A family without trim owns its spare storage until it reuses it;
    // conservative admission leaves it charged.
    if !s.family.has_trim() {
        used = used.saturating_add(s.spare());
    }
    let mut out = marks.clone();
    let mut i = candidates.len(); // the latest first: an edit near the end is the likelier one
    while i > 0 {
        i -= 1;
        let at = candidates[i];
        if slots >= s.most {
            break;
        }
        if !s.usable(at, starts) {
            continue;
        }
        let bytes = s.family.bytes(at);
        if used > s.budget || bytes > s.budget.saturating_sub(used) {
            continue;
        }
        out.push(at);
        used = used.saturating_add(bytes);
        slots += 1;
    }
    if out.len() == marks.len() {
        return marks;
    }
    out.sort_unstable();
    out
}


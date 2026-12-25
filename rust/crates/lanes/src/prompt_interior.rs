//! One optional state inside the last user message, without adding a prompt
//! chunk or displacing its other marks.
//!
//! Port of `zig/src/core/prompt_interior.zig` (78 lines).

use crate::cache_modes::{self, Span};
use crate::prompt_cache::{Entry, Snapshots, Store};
use crate::prompt_cuts;

/// Leave this many tokens outside the snapshot's key for a replacement
/// question and the template's closing text.
/// Upstream: `prompt_interior.zig:7  pub const QUESTION_TOKENS`.
pub const QUESTION_TOKENS: u32 = 2048;
/// Short messages keep the existing endpoint/rewind policy and pay no
/// additional copy.
/// Upstream: `prompt_interior.zig:9  pub const MIN_MESSAGE_TOKENS`.
pub const MIN_MESSAGE_TOKENS: u32 = 8192;

/// Latest existing cold cut; supplied turn cuts win only where the family
/// already cuts its cold pass there.
///
/// Upstream: `prompt_interior.zig:12  pub fn cut`.
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn cut(
    r: crate::prompt_cache::Rules,
    len: usize,
    from: u32,
    end: u32,
    user: u32,
    starts: &[u32],
    spans: &[Span],
    marks: &[u32],
) -> u32 {
    if user == 0
        || end as usize > len
        || end <= user
        || end - user < MIN_MESSAGE_TOKENS
    {
        return 0;
    }
    let limit = end
        .saturating_sub(QUESTION_TOKENS)
        .saturating_sub(r.lookahead);
    let at: u32 = if r.planned {
        if starts.is_empty() && r.grid > 0 {
            limit - limit % r.grid
        } else {
            prompt_cuts::floor_start(starts, limit)
        }
    } else if !r.chunk_marks {
        // A tap bank can keep marks without splitting. Request starts end
        // chunks in both bank and fallback paths.
        if r.chunk_starts {
            prompt_cuts::floor_start(starts, limit)
        } else {
            0
        }
    } else if r.chunk > 0 {
        let mut anchor = from;
        for &m in marks {
            if m > anchor && m <= limit {
                anchor = m;
            }
        }
        prompt_cuts::chunk_end(
            r.chunk,
            anchor,
            limit,
            len,
            if r.chunk_starts { starts } else { &[] },
            if r.chunk_starts { spans } else { &[] },
        )
    } else {
        0
    };
    if at > user && at > from && at < end && at <= limit {
        at
    } else {
        0
    }
}

/// Whether the live entry `e` is the state at `at` of `prompt`, with the
/// family's lookahead and `spans`, images under the scoped query.
///
/// Upstream: `prompt_interior.zig:33  pub fn same`.
pub fn same<F: Snapshots>(
    s: &Store<F>,
    e: &Entry,
    prompt: &[u32],
    at: u32,
    lookahead: u32,
    spans: &[Span],
) -> bool {
    !e.expired
        && e.at == at
        && e.tokens.len() == at as usize + lookahead as usize
        && e.tokens.len() <= prompt.len()
        && e.tokens[..] == prompt[..e.tokens.len()]
        && cache_modes::equal(&e.decode_spans, spans, at)
        && s.images_match(e)
}

/// Takes `marks` and returns the marks including the interior copy when it
/// fits. Endpoint, rewind, other marks and outstanding borrows have priority.
///
/// Upstream: `prompt_interior.zig:40  pub fn add`.
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn add<F: Snapshots>(
    s: &mut Store<F>,
    prompt: &[u32],
    from: u32,
    end: u32,
    user: u32,
    starts: &[u32],
    spans: &[Span],
    marks: Vec<u32>,
    endpoint: u32,
    endpoint_bytes: u64,
    restored: Option<u64>,
) -> Vec<u32> {
    let at = cut(s.rules, prompt.len(), from, end, user, starts, spans, &marks);
    if at == 0 || s.hold || marks.contains(&at) {
        return marks;
    }
    let mut required: Vec<u32> = marks.clone();
    for p in [
        if endpoint_bytes > 0 && endpoint_bytes <= s.budget {
            endpoint
        } else {
            0
        },
        s.active_rewind_at,
    ] {
        if p > 0 && !required.contains(&p) {
            required.push(p);
        }
    }
    let mut used: u64 = 0;
    let mut slots: usize = required.len();
    for &p in &required {
        let mut bytes = s.family.bytes(p);
        for e in &s.entries {
            if same(s, e, prompt, p, s.rules.lookahead, spans) {
                bytes = bytes.max(e.bytes);
                break;
            }
        }
        used = used.saturating_add(bytes);
    }
    // Other in-flight restores cannot be evicted. The current restore has
    // not been borrowed by lookup yet.
    for e in &s.entries {
        if e.borrowers > 0 || Some(e.id) == restored {
            let included = required.iter().any(|&p| {
                same(s, e, prompt, p, s.rules.lookahead, spans)
            });
            if !included {
                used = used.saturating_add(e.bytes);
                slots += 1;
            }
        }
    }
    // A family without trim owns its spare storage until it reuses it;
    // conservative admission leaves it charged.
    if !s.family.has_trim() {
        used = used.saturating_add(s.spare());
    }
    let bytes = s.family.bytes(at);
    if used > s.budget || bytes > s.budget.saturating_sub(used) || slots >= s.most {
        return marks;
    }
    let mut out = marks;
    out.push(at);
    out.sort_unstable();
    out
}

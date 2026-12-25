//! A bounded ladder of intermediate checkpoints under the history: a later,
//! compacted prompt resumes inside its prefix.
//!
//! Port of `zig/src/core/prompt_intermediate.zig` (104 lines).

use crate::cache_modes::Span;
use crate::prompt_cache::{Rules, Snapshots, Store};
use crate::prompt_interior;

/// Whether `at` belongs to the ladder: a power-of-two multiple of its
/// spacing, under the prompt's history.
///
/// Upstream: `prompt_intermediate.zig:9  pub fn is`.
#[must_use]
pub fn is(r: Rules, prompt_len: usize, at: u32) -> bool {
    if r.intermediate == 0
        || r.intermediate_most == 0
        || prompt_len < r.intermediate_min as usize
        || at < r.intermediate_min
    {
        return false;
    }
    if at >= prompt_len as u32 || at % r.intermediate != 0 {
        return false;
    }
    (at / r.intermediate).is_power_of_two()
}

/// The largest `intermediate_most` ladder positions below `history`,
/// ascending, away from `from` and `marks`.
///
/// Upstream: `prompt_intermediate.zig:16  pub fn cuts`.
#[must_use]
pub fn cuts(
    r: Rules,
    prompt_len: usize,
    history: u32,
    from: u32,
    marks: &[u32],
) -> Vec<u32> {
    if r.intermediate == 0
        || r.intermediate_most == 0
        || prompt_len < r.intermediate_min as usize
        || history == 0
    {
        return Vec::new();
    }
    let mut all: Vec<u32> = Vec::new();
    let mut at = r.intermediate;
    while at < history {
        let outside = at < r.intermediate_min
            || at <= from
            || at as usize + r.lookahead as usize > prompt_len
            || history - at < r.min_gap;
        let mut skip = outside;
        if !skip {
            skip = marks.contains(&at);
        }
        if !skip {
            skip = marks.iter().any(|&m| {
                m.max(at) - m.min(at) < r.min_gap
            });
        }
        if !skip {
            all.push(at);
        }
        if at > history / 2 {
            break;
        }
        at *= 2;
    }
    if all.len() <= r.intermediate_most as usize {
        return all;
    }
    let first = all.len() - r.intermediate_most as usize;
    all[first..].to_vec()
}

/// Append the ladder's marks that fit beside the endpoint, rewind and
/// existing marks; a new vector.
///
/// Upstream: `prompt_intermediate.zig:40  pub fn add`.
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn add<F: Snapshots>(
    s: &mut Store<F>,
    prompt: &[u32],
    from: u32,
    history: u32,
    starts: &[u32],
    spans: &[Span],
    marks: Vec<u32>,
    endpoint: u32,
    endpoint_bytes: u64,
    restored: Option<u64>,
) -> Vec<u32> {
    // The endpoint keeps its priority: no ladder beside a state that does
    // not fit.
    if endpoint_bytes > 0 && endpoint_bytes > s.budget {
        return marks;
    }
    let candidates = cuts(s.rules, prompt.len(), history, from, &marks);
    if candidates.is_empty() {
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
            if prompt_interior::same(s, e, prompt, p, s.rules.lookahead, spans) {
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
            let included = required
                .iter()
                .any(|&p| prompt_interior::same(s, e, prompt, p, s.rules.lookahead, spans));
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
    let mut added: usize = 0;
    let mut out = marks.clone();
    for &at in &candidates {
        if added == s.rules.intermediate_most as usize || slots >= s.most {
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
        added += 1;
    }
    if added == 0 {
        return marks;
    }
    out.sort_unstable();
    out
}


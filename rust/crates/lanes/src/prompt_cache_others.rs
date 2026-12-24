//! `TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS=1`: a new state that fits only by
//! evicting another conversation's is not kept.
//!
//! Port of `zig/src/core/prompt_cache_others.zig` (41 lines).

use crate::prompt_cache::{Snapshots, Store};
use crate::prompt_cache_policy;

/// Upstream: `prompt_cache_others.zig:6  pub const name`.
pub const NAME: &str = "TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS";

/// Exactly `1` turns the rule on; unset, empty and `0` leave it off (the
/// startup table refuses any other text).
///
/// Upstream: `prompt_cache_others.zig:9  pub fn wanted`.
pub fn wanted(raw: Option<&str>) -> bool {
    raw.unwrap_or("") == "1"
}

/// The switch as the profile registry resolves it.
///
/// Upstream: `prompt_cache_others.zig:14  pub fn fromEnv`.
pub fn from_env() -> bool {
    use tensorfold_core::profile::{self, Switch};
    wanted(profile::get(Switch::TensorfoldPromptCacheKeepOthers).as_deref())
}

/// Whether `bytes` more in `new` more states fit in what other
/// conversations' states leave (spare storage counts free).
///
/// Upstream: `prompt_cache_others.zig:19  pub fn fits`.
pub fn fits<F: Snapshots>(
    s: &Store<F>,
    skip: Option<u64>,
    prompt: &[u32],
    bytes: u64,
    new: usize,
) -> bool {
    let mut freed: u64 = 0;
    let mut n: usize = 0;
    for e in &s.entries {
        if prompt_cache_policy::own(e, skip, prompt) {
            freed += e.bytes;
            n += 1;
        }
    }
    (s.held.saturating_sub(freed)) + bytes <= s.budget
        && s.entries.len() - n + new <= s.most
}

/// The state to free for a new one: `victim_but`'s when off; when on, only
/// an own state, and none unless the new fits.
///
/// Upstream: `prompt_cache_others.zig:30  pub fn victim`.
pub fn victim<F: Snapshots>(
    s: &Store<F>,
    skip: Option<u64>,
    prompt: &[u32],
    born: u32,
    bytes: u64,
    new: usize,
) -> Option<usize> {
    if !s.keep_others {
        return prompt_cache_policy::victim_but(s, skip, prompt, born);
    }
    if !fits(s, skip, prompt, bytes, new) {
        return None;
    }
    prompt_cache_policy::victim_in(s, skip, prompt, born, true)
}

/// A state the rule keeps out, counted as refused, with one line naming its
/// size and what no kept state holds.
///
/// Upstream: `prompt_cache_others.zig:37  pub fn refuse`.
pub fn refuse<F: Snapshots>(s: &mut Store<F>, at: u32, bytes: u64) -> bool {
    s.counts.refused += 1;
    note_line(format_args!(
        "kept nothing at {at} tokens: {mib} MiB does not fit beside {n} kept states; {free} MiB of the {budget} MiB budget free ({NAME}=1)",
        mib = bytes >> 20,
        n = s.entries.len(),
        free = s.budget.saturating_sub(s.held) >> 20,
        budget = s.budget >> 20,
    ));
    false
}

/// A line on the engine's log; lanes tests hear it through the core sink
/// (as `rows_write::note`), release builds log it.
fn note_line(args: std::fmt::Arguments<'_>) {
    #[cfg(test)]
    {
        tensorfold_core::prompt_cache_note::hear(args);
    }
    #[cfg(not(test))]
    {
        tensorfold_core::prompt_cache_note::note(args);
    }
}

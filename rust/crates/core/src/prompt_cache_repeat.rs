//! A bounded served-prompt log plans a repeat mark; full token keys still
//! decide every actual resume.
//!
//! Port of `zig/src/core/prompt_cache_repeat.zig` (41 lines).

use crate::wyhash::Wyhash;

/// The bounded log of served prompts' keys (upstream
/// prompt_cache_repeat.zig:3 Log).
#[derive(Default)]
pub struct Log {
    pub keys: Vec<u64>,
}

impl Log {
    /// The log's bound.
    pub const LIMIT: usize = 256;

    /// The token sequence's key.
    fn key(tokens: &[u32]) -> u64 {
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_ne_bytes()).collect();
        Wyhash::hash(0, &bytes)
    }

    /// Remember a served prompt long enough, dropping the oldest past the
    /// bound (upstream prompt_cache_repeat.zig:15 note).
    pub fn note(&mut self, min: u32, tokens: &[u32]) {
        if min == 0 || tokens.len() < min as usize {
            return;
        }
        let k = Self::key(tokens);
        if self.keys.contains(&k) {
            return;
        }
        if self.keys.len() == Self::LIMIT {
            self.keys.remove(0);
        }
        self.keys.push(k);
    }

    /// The planned repeat mark for a token sequence: zero unless the prompt
    /// is long enough, unplanned, and already served (upstream
    /// prompt_cache_repeat.zig:24 mark).
    pub fn mark(&self, min: u32, tokens: &[u32], from: u32, lookahead: u32, planned: bool) -> u32 {
        if min == 0 || planned || tokens.len() < min.max(2) as usize || lookahead as usize >= tokens.len() {
            return 0;
        }
        let at = tokens.len() - lookahead.max(1) as usize;
        if at <= from as usize || !self.keys.contains(&Self::key(tokens)) {
            return 0;
        }
        at as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_history_is_only_a_mark_hint_and_planned_families_never_add_cuts() {
        // upstream prompt_cache_repeat.zig:31's test
        let mut log = Log::default();
        let prompt = [1u32, 2, 3, 4];
        assert_eq!(log.mark(4, &prompt, 0, 1, false), 0);
        log.note(4, &prompt);
        assert_eq!(log.mark(4, &prompt, 0, 1, false), 3);
        assert_eq!(log.mark(4, &prompt, 0, 2, false), 2);
        assert_eq!(log.mark(4, &prompt, 0, 1, true), 0);
        assert_eq!(log.mark(4, &prompt, 3, 1, false), 0);
        assert_eq!(log.mark(0, &prompt, 0, 1, false), 0);
        for n in 0..Log::LIMIT + 1 {
            log.note(4, &[n as u32 + 100, 2, 3, 4]);
        }
        assert_eq!(log.keys.len(), Log::LIMIT);
        // the oldest prompt fell out of the bounded history
        assert_eq!(log.mark(4, &prompt, 0, 1, false), 0);
    }
}

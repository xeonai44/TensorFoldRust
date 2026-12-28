//! A bounded served-prompt log plans a repeat mark; full token keys still
//! decide every actual resume.
//!
//! Port of `zig/src/core/prompt_cache_repeat.zig` (43 lines).

use tensorfold_core::wyhash::Wyhash;

/// The repeat mark hint: the hashes of up to [`Log::LIMIT`] recently served
/// prompts.
///
/// Upstream: `prompt_cache_repeat.zig:3  pub const Log`.
#[derive(Clone, Debug, Default)]
pub struct Log {
    pub keys: Vec<u64>,
}

impl Log {
    /// Upstream: `prompt_cache_repeat.zig:7  pub const limit`.
    pub const LIMIT: usize = 256;

    /// Upstream: `prompt_cache_repeat.zig:11  fn key`.
    fn key(tokens: &[u32]) -> u64 {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for t in tokens {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        Wyhash::hash(0, &bytes)
    }

    /// Upstream: `prompt_cache_repeat.zig:14  pub fn note`.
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

    /// Upstream: `prompt_cache_repeat.zig:23  pub fn mark`.
    pub fn mark(&self, min: u32, tokens: &[u32], from: u32, lookahead: u32, planned: bool) -> u32 {
        if min == 0
            || planned
            || tokens.len() < min.max(2) as usize
            || lookahead as usize >= tokens.len()
        {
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

    /// Mirrors `prompt_cache_repeat.zig:29`.
    #[test]
    fn repeat_cache_log_bounded_history_is_only_a_mark_hint_and_planned_families_never_add_cuts() {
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
        assert_eq!(log.mark(4, &prompt, 0, 1, false), 0);
    }
}

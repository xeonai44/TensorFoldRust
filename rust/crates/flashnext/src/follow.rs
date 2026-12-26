//! Speed-up mode's rank 1: rank 0's requests run here in step, and this Mac
//! keeps its own states under rank 0's names.
//!
//! Port of `zig/src/families/flashnext/follow.zig` (173 lines): the pure
//! budget admission and rank 1's reply hash. Request transport, snapshot
//! restore and the engine loop (`run`, `send`, `one`, `keep`) stay gaps of the
//! port's fabric/snapshot work.

use sha2::{Digest, Sha256};

/// How far rank 1's buffers may pass the budget: it holds rank 0's states,
/// but its pool hands some larger buffers.
///
/// Upstream: `follow.zig:147  const SLACK`.
pub const SLACK: u64 = 1 << 30;

/// Whether a state of `size` bytes fits beside `held` (rank 0 makes room first;
/// this stops only a runaway).
///
/// Upstream: `follow.zig:150  fn admits`.
#[must_use]
pub fn admits(budget: u64, held: u64, size: u64) -> bool {
    budget > 0 && held + size <= budget + SLACK
}

/// Rank 1's reply: its tokens hashed as the server hashes rank 0's
/// (`tokens.zig tokenSha`).
///
/// Upstream: `follow.zig:91  const Reply` (hash and token count fields).
#[derive(Default)]
pub struct ReplyHash {
    hash: Sha256,
    pub tokens: usize,
}

impl ReplyHash {
    #[must_use]
    pub fn new() -> ReplyHash {
        ReplyHash::default()
    }

    /// Append tokens as decimal, comma-separated (upstream `follow.zig:111  add`).
    pub fn add(&mut self, toks: &[u32]) {
        for &t in toks {
            if self.tokens > 0 {
                self.hash.update(b",");
            }
            self.hash.update(t.to_string().as_bytes());
            self.tokens += 1;
        }
    }

    /// The first 12 hex digits of the SHA-256 digest (upstream `follow.zig:119  sha`).
    #[must_use]
    pub fn sha(&self) -> String {
        let digest = self.hash.clone().finalize();
        let mut out = String::new();
        for b in &digest[..6] {
            out.push_str(&format!("{b:02x}"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors follow.zig:159.
    #[test]
    fn rank_1s_reply_hash_is_the_servers_token_sha() {
        let mut r = ReplyHash::new();
        r.add(&[1, 22]);
        r.add(&[333]);
        let want = Sha256::digest(b"1,22,333");
        let hex: String = want[..6].iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, r.sha());
    }

    /// Mirrors follow.zig:168.
    #[test]
    fn rank_1_keeps_rank_0s_states_up_to_the_budget_and_its_slack_and_nothing_without_a_budget() {
        assert!(admits(4 << 30, 3808 << 20, 352 << 20)); // the pair's 6,855-token state
        assert!(admits(1 << 30, 600 << 20, 1448 << 20));
        assert!(!admits(1 << 30, 600 << 20, 1449 << 20));
        assert!(!admits(0, 0, 1));
    }
}

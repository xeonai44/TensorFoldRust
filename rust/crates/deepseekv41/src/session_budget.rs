//! `--prompt-cache-gib` as the kept-state store's resident byte limit, rank 0's
//! sent to every rank at boot.
//!
//! Port of `zig/src/families/deepseek_v41/session_budget.zig` (203 lines). The
//! rank-to-rank planlink socket exchange needs the cluster transport, which is
//! not part of this workspace slice; its pure resolution, divergence check and
//! refusal text are ported here.

/// Rank 0's resident limit (null: unlimited; 0: no idle state resident) and
/// whether the variable beat the flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limit {
    pub bytes: Option<u64>,
    pub env_wins: bool,
}

/// `env`: TF_DSV41_SESSION_RESIDENT_GIB's bytes, which win; `gib`: the flag
/// (the server's checked 0 to 2^34).
///
/// Upstream: `session_budget.zig:14  pub fn resolve`.
#[must_use]
pub fn resolve(env: Option<u64>, gib: Option<f64>) -> Limit {
    let Some(g) = gib else {
        return Limit {
            bytes: env,
            env_wins: false,
        };
    };
    if env.is_some() {
        return Limit {
            bytes: env,
            env_wins: true,
        };
    }
    Limit {
        bytes: Some((g * (1u64 << 30) as f64) as u64),
        env_wins: false,
    }
}

/// A rank's own variable is set and is not rank 0's limit: its store would
/// evict where rank 0's does not.
///
/// Upstream: `session_budget.zig:23  pub fn differs`.
#[must_use]
pub fn differs(own: Option<u64>, leader: Option<u64>) -> bool {
    let Some(o) = own else {
        return false;
    };
    leader.is_none_or(|l| l != o)
}

/// The refusal: the variable by name, the rank and both limits.
///
/// Upstream: `session_budget.zig:29  pub fn refusal`.
#[must_use]
pub fn refusal(rank: usize, own: u64, leader: Option<u64>) -> String {
    let leader_text = match leader {
        Some(bytes) => format!("{bytes} bytes"),
        None => "unlimited".to_string(),
    };
    format!(
        "sessions: TF_DSV41_SESSION_RESIDENT_GIB on rank {rank} is {own} bytes, but rank 0's resident limit is {leader_text}; unset it on that rank or match rank 0"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `session_budget.zig:92 test "prompt cache:
    /// --prompt-cache-gib 4 sets a resident limit of 4 << 30 bytes"`.
    #[test]
    fn prompt_cache_flag_4_sets_a_four_gib_resident_limit() {
        assert_eq!(
            resolve(None, Some(4.0)),
            Limit {
                bytes: Some(4 << 30),
                env_wins: false
            }
        );
        assert_eq!(
            resolve(None, Some(1.5)),
            Limit {
                bytes: Some(3 << 29),
                env_wins: false
            }
        );
    }

    /// Mirrors `session_budget.zig:97 test "prompt cache: --prompt-cache-gib
    /// 0 keeps no idle state resident"`.
    #[test]
    fn prompt_cache_flag_zero_keeps_no_idle_state_resident() {
        assert_eq!(
            resolve(None, Some(0.0)),
            Limit {
                bytes: Some(0),
                env_wins: false
            }
        );
    }

    /// Mirrors `session_budget.zig:101 test "prompt cache: a set
    /// TF_DSV41_SESSION_RESIDENT_GIB wins over the flag and says so"`.
    #[test]
    fn prompt_cache_env_wins_over_the_flag() {
        assert_eq!(
            resolve(Some(1 << 30), Some(4.0)),
            Limit {
                bytes: Some(1 << 30),
                env_wins: true
            }
        );
        assert_eq!(
            resolve(Some(2 << 30), Some(0.0)),
            Limit {
                bytes: Some(2 << 30),
                env_wins: true
            }
        );
        assert_eq!(
            resolve(Some(1 << 30), None),
            Limit {
                bytes: Some(1 << 30),
                env_wins: false
            }
        );
    }

    /// Mirrors `session_budget.zig:107 test "prompt cache: neither the flag
    /// nor the variable keeps today's unlimited default"`.
    #[test]
    fn prompt_cache_neither_keeps_unlimited_default() {
        assert_eq!(
            resolve(None, None),
            Limit {
                bytes: None,
                env_wins: false
            }
        );
    }

    /// Mirrors `session_budget.zig:111 test "prompt cache: a follower's
    /// variable refuses only when set and not rank 0's limit, by name"`.
    #[test]
    fn prompt_cache_follower_variable_refuses_by_name() {
        assert!(!differs(None, Some(4 << 30)));
        assert!(!differs(None, None));
        assert!(!differs(Some(4 << 30), Some(4 << 30)));
        assert!(differs(Some(2 << 30), Some(4 << 30)));
        assert!(differs(Some(0), None));
        assert_eq!(
            refusal(1, 2 << 30, Some(4 << 30)),
            "sessions: TF_DSV41_SESSION_RESIDENT_GIB on rank 1 is 2147483648 bytes, but rank 0's resident limit is 4294967296 bytes; unset it on that rank or match rank 0"
        );
        assert!(refusal(3, 0, None).contains("rank 0's resident limit is unlimited"));
    }

    /// Port-added: the single-rank resolution path (the `agree` branch
    /// without a planlink socket) resolves from the flag or the variable.
    #[test]
    fn port_added_single_rank_resolution_matches_the_flag_and_variable() {
        assert_eq!(resolve(None, Some(4.0)).bytes, Some(4 << 30));
        assert_eq!(resolve(None, None).bytes, None);
        assert_eq!(resolve(Some(2 << 30), Some(4.0)).bytes, Some(2 << 30));
    }
}

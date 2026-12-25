//! Refuse unload where closing the current engine also ends processes needed
//! for reopening.
//!
//! Port of `zig/src/server/idle_unload_policy.zig` (37 lines).

/// The unload refusal for this backend/model/topology, or None when unload
/// may close and reopen the engine.
///
/// Upstream: `idle_unload_policy.zig:4  pub fn refusal`.
pub fn refusal(
    backends: &[&str],
    model_type: &str,
    seconds: i64,
    world: Option<&str>,
    tp: u32,
) -> Option<&'static str> {
    if seconds <= 0 || backends.is_empty() || backends[0] != "cuda" {
        return None;
    }
    if tp >= 2 {
        return Some(
            "--idle-unload is not supported with --tp on CUDA: closing rank 0 ends its followers; serve with --idle-unload 0",
        );
    }
    if model_type != "glm5_next" {
        return None;
    }
    let ranks = world?.parse::<usize>().ok()?;
    if ranks < 2 {
        return None;
    }
    Some(
        "--idle-unload is not supported for GLM CUDA with TF_GLM_WORLD >= 2: closing ends its followers; serve with --idle-unload 0",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `idle_unload_policy.zig:11  test "idle review: GLM CUDA env ranks refuse unload independently of the CLI topology"`.
    #[test]
    fn idle_review_glm_cuda_env_ranks_refuse_unload_independently_of_the_cli_topology() {
        let seconds = 1;
        for world in ["2", "3", "4", "8", "16"] {
            let why = refusal(&["cuda"], "glm5_next", seconds, Some(world), 1);
            assert!(why.is_some());
            assert!(why.unwrap().contains("TF_GLM_WORLD"));
        }
        for seconds in [0, -1] {
            assert_eq!(
                refusal(&["cuda"], "glm5_next", seconds, Some("4"), 1),
                None
            );
        }
        for world in [None, Some("1"), Some("invalid")] {
            assert_eq!(
                refusal(&["cuda"], "glm5_next", 1, world, 1),
                None
            );
        }
        assert_eq!(
            refusal(&["metal"], "glm5_next", 1, Some("4"), 1),
            None
        );
        assert_eq!(
            refusal(&["cuda"], "qwen3_5", 1, Some("4"), 1),
            None
        );
        assert_eq!(
            refusal(&[], "glm5_next", 1, Some("4"), 1),
            None
        );
    }

    /// Mirrors `idle_unload_policy.zig:25  test "idle review: CLI ranks on CUDA refuse unload for every family, and one rank or no unload opens"`.
    #[test]
    fn idle_review_cli_ranks_on_cuda_refuse_unload_for_every_family_and_one_rank_or_no_unload_opens() {
        for model in ["qwen4_exp", "glm5_next", "qwen3_5"] {
            assert!(refusal(&["cuda"], model, 1, None, 2)
                .unwrap()
                .contains("--tp"));
            assert_eq!(refusal(&["cuda"], model, 0, None, 2), None);
            assert_eq!(refusal(&["metal"], model, 1, None, 2), None);
        }
        assert_eq!(refusal(&["cuda"], "qwen4_exp", 1, None, 1), None);
    }
}

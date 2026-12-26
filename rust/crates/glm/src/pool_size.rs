//! GLM_POOL_TOKENS: the shared latent pool sized apart from the per-stream
//! window (unset: the pool is the window).
//!
//! Port of `zig/src/families/glm/pool_size.zig` (112 lines): the pure planning
//! functions, the setting's refusals and the startup fit policy. The dry-arena
//! counting (`leastArena`) and `stateBytes` are macOS/Metal-bound in the port,
//! so the two functions that call them carry the `#[cfg(target_os = "macos")]`
//! gate their callees already have.

use tensorfold_core::environment;
use tensorfold_core::environment_read::{self, ReadEnvironment};

use crate::config::Config;

/// Tokens of cache an engine is loaded with beyond the pool's last whole
/// block's reach.
///
/// Upstream: `pool_size.zig:10  pub const slack`.
pub const SLACK: u32 = 64;

/// The setting's registered name.
///
/// Upstream: `pool_size.zig:12  pub const name`.
pub const NAME: &str = "GLM_POOL_TOKENS";

/// One pool block's tokens (`pool.Pool.block`).
const POOL_BLOCK: u32 = 256;

/// The lane core's widest shared pass (`state.max_rows`), 16 rows.
const MAX_ROWS: u32 = 16;

/// Why the pool-token setting refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolSizeError {
    PoolTokensNeedPool,
}

impl std::fmt::Display for PoolSizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PoolTokensNeedPool")
    }
}

impl std::error::Error for PoolSizeError {}

/// The setting, whole and checked by the shared environment registry; null
/// when unset or blank.
///
/// Upstream: `pool_size.zig:16  pub fn fromEnv`.
///
/// # Errors
/// [`environment::Error`] for malformed or out-of-range text.
pub fn from_env() -> Result<Option<u32>, environment::Error> {
    environment_read::read::<Option<u32>>(NAME, None)
}

/// The injectable form of [`from_env`].
///
/// # Errors
/// [`environment::Error`] for malformed or out-of-range text.
pub fn from_env_with<E: ReadEnvironment>(
    env: &E,
) -> Result<Option<u32>, environment::Error> {
    let raw = env.get(NAME);
    environment_read::value::<Option<u32>>(NAME, raw.as_deref(), None)
}

/// The caches an engine is loaded with: the window's (unset) or the pool's
/// tokens, and the slack.
///
/// Upstream: `pool_size.zig:21  pub fn cacheTokens`.
#[must_use]
pub fn cache_tokens(window: u32, tokens: Option<u32>) -> u32 {
    tokens.unwrap_or(window) + SLACK
}

/// Whether the shared pool is wanted (`GLM_POOL` not `0`; upstream `pool.wanted`).
fn pool_wanted() -> bool {
    std::env::var_os("GLM_POOL").is_none_or(|v| v != "0")
}

/// The setting needs the shared pool: one Mac and GLM_POOL not 0; without it a
/// stream would own the whole pool.
///
/// Upstream: `pool_size.zig:26  pub fn needsPool`.
///
/// # Errors
/// [`PoolSizeError::PoolTokensNeedPool`] for a set value without the pool.
pub fn needs_pool(tokens: Option<u32>, pair: bool) -> Result<(), PoolSizeError> {
    needs_pool_with(tokens, pair, pool_wanted())
}

/// The injectable form of [`needs_pool`]: `wanted` is `pool.wanted()`.
///
/// # Errors
/// [`PoolSizeError::PoolTokensNeedPool`] for a set value without the pool.
pub fn needs_pool_with(
    tokens: Option<u32>,
    pair: bool,
    wanted: bool,
) -> Result<(), PoolSizeError> {
    if tokens.is_none() {
        return Ok(());
    }
    if !pair && wanted {
        return Ok(());
    }
    Err(PoolSizeError::PoolTokensNeedPool)
}

/// The tokens the pool holds for an engine loaded with `cap` tokens: whole
/// blocks, less the pooled entry.
///
/// Upstream: `pool_size.zig:35  pub fn poolTokens`.
#[must_use]
pub fn pool_tokens(cap: u32, kpool: u32) -> u32 {
    let blocks = cap / POOL_BLOCK;
    blocks * POOL_BLOCK - kpool
}

/// The most tokens one stream serves: its window, within the pool less the
/// rows a pass holds beside its last window.
///
/// Upstream: `pool_size.zig:42  pub fn streamWindow`.
#[must_use]
pub fn stream_window(window: u32, capacity: u32) -> u32 {
    window.min(capacity.saturating_sub(MAX_ROWS + 1))
}

fn gb(bytes: usize) -> f64 {
    bytes as f64 / 1e9
}

/// The refusal text when the caches counted for the pool pass the load limit;
/// null when they fit.
///
/// Upstream: `pool_size.zig:47  pub fn problem`.
#[must_use]
pub fn problem(
    t: u32,
    need: usize,
    used: usize,
    limit: usize,
    source: &str,
) -> Option<String> {
    if used + need <= limit {
        return None;
    }
    Some(format!(
        "{NAME}={t} needs {:.1} GB of caches beside {:.1} GB of weights and images, past this Mac's {:.1} GB load limit ({source}); lower {NAME} or raise the limit",
        gb(need),
        gb(used),
        gb(limit)
    ))
}

/// A load's early refusal text, before any cache is allocated: the pool's least
/// caches, counted, against `limit` (injectable `least_arena` count).
///
/// Upstream: `pool_size.zig:56  pub fn check`.
#[allow(clippy::too_many_arguments)] // upstream pool_size.zig:56 check shape
#[must_use]
pub fn check_with(
    c: &Config,
    t: u32,
    cap: u32,
    chunked: bool,
    least_arena: impl FnOnce(&Config, u32, bool) -> usize,
    used: usize,
    limit: usize,
    source: &str,
) -> Option<String> {
    problem(t, least_arena(c, cap, chunked), used, limit, source)
}

/// [`check_with`] over the dry Metal arena count.
///
/// Upstream: `pool_size.zig:56  pub fn check`.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)] // upstream pool_size.zig:56 check shape
#[must_use]
pub fn check(
    gpu: &tensorfold_metal::Gpu,
    c: &Config,
    t: u32,
    cap: u32,
    chunked: bool,
    used: usize,
    limit: usize,
    source: &str,
) -> Option<String> {
    check_with(
        c,
        t,
        cap,
        chunked,
        |c, cap, chunked| crate::load_plan::least_arena(gpu, c, cap, chunked),
        used,
        limit,
        source,
    )
}

/// The startup line's context words: the window alone, or a stream's window
/// and the pool it shares.
///
/// Upstream: `pool_size.zig:61  pub fn contextWords`.
#[must_use]
pub fn context_words(window: u32, tokens: Option<u32>, capacity: u32) -> String {
    match tokens {
        None => format!("context {window} tokens"),
        Some(t) => format!(
            "context {window} tokens a stream in a shared pool of {capacity} tokens ({NAME}={t})"
        ),
    }
}

/// Result of checking startup weight and pool fit against the load limit.
///
/// Upstream: `pool_size.zig:70  pub const StartupOutcome`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartupOutcome {
    Ok,
    DroppedMtp,
    Refused(String),
}

/// The lean plan's byte count (upstream's `lean_ctx.planBytes(&lean)`).
pub trait LeanPlan {
    fn plan_bytes(&self, c: &Config) -> usize;
}

/// Drops MTP only when `tokens == null` and leaning out MTP fits, then checks
/// explicit `GLM_POOL_TOKENS` (injectable arena count and lean byte count).
///
/// Upstream: `pool_size.zig:78  pub fn planFit`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn plan_fit_with(
    c: &mut Config,
    tokens: Option<u32>,
    cap: u32,
    chunked: bool,
    paired: bool,
    tower: usize,
    limit: usize,
    source: &str,
    plan_bytes: &mut usize,
    lean_ctx: &dyn LeanPlan,
    least_arena: impl Fn(&Config, u32, bool) -> usize,
) -> StartupOutcome {
    let mut outcome = StartupOutcome::Ok;
    if tokens.is_none()
        && c.mtp > 0
        && !paired
        && *plan_bytes + tower + least_arena(c, cap, chunked) > limit
    {
        let mut lean = c.clone();
        lean.mtp = 0;
        let lean_bytes = lean_ctx.plan_bytes(&lean);
        if lean_bytes + tower + least_arena(&lean, cap, chunked) <= limit {
            *c = lean;
            *plan_bytes = lean_bytes;
            outcome = StartupOutcome::DroppedMtp;
        }
    }
    if let Some(t) = tokens {
        if let Some(why) = check_with(
            c,
            t,
            cap,
            chunked,
            &least_arena,
            *plan_bytes + tower,
            limit,
            source,
        ) {
            return StartupOutcome::Refused(why);
        }
    }
    outcome
}

/// [`plan_fit_with`] over the dry Metal arena count.
///
/// Upstream: `pool_size.zig:78  pub fn planFit`.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn plan_fit(
    gpu: &tensorfold_metal::Gpu,
    c: &mut Config,
    tokens: Option<u32>,
    cap: u32,
    chunked: bool,
    paired: bool,
    tower: usize,
    limit: usize,
    source: &str,
    plan_bytes: &mut usize,
    lean_ctx: &dyn LeanPlan,
) -> StartupOutcome {
    plan_fit_with(
        c,
        tokens,
        cap,
        chunked,
        paired,
        tower,
        limit,
        source,
        plan_bytes,
        lean_ctx,
        |c, cap, chunked| crate::load_plan::least_arena(gpu, c, cap, chunked),
    )
}

/// Refusal text when `want` fixed streams do not fit; blames `GLM_POOL_TOKENS`
/// when set instead of `--context`.
///
/// Upstream: `pool_size.zig:104  pub fn fitProblem`.
#[must_use]
pub fn fit_problem(
    want: u32,
    cap: usize,
    limit: usize,
    source: &str,
    fit_count: u32,
    tokens: Option<u32>,
) -> String {
    let lim_gb = gb(limit);
    match tokens {
        Some(t) => format!(
            "{want} streams beside {NAME}={t} pass this Mac's {lim_gb:.1} GB load limit ({source}); {fit_count} fit (lower --parallel or {NAME})"
        ),
        None => format!(
            "{want} streams of {cap}-token caches pass this Mac's {lim_gb:.1} GB load limit ({source}); {fit_count} fit (lower --parallel or --context)"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: u32 = 1_048_576;

    #[test]
    fn glm_pool_tokens_unset_sizes_the_engine_as_the_window_did_a_set_value_sizes_it_by_the_pool() {
        // upstream pool_size_test.zig:12
        assert_eq!(WINDOW + 64, cache_tokens(WINDOW, None));
        assert_eq!(2_000_064, cache_tokens(WINDOW, Some(2_000_000)));
        assert_eq!(
            1_048_572,
            pool_tokens(cache_tokens(WINDOW, None), 4)
        );
        assert_eq!(
            1_999_868,
            pool_tokens(cache_tokens(WINDOW, Some(2_000_000)), 4)
        );
        assert_eq!(WINDOW, stream_window(WINDOW, 1_999_868));
        assert_eq!(1_048_555, stream_window(WINDOW, 1_048_572));
        assert_eq!(3_000, stream_window(WINDOW, 3_017));
        assert_eq!(0, stream_window(WINDOW, 8));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn glm_pool_tokens_the_memory_plan_counts_the_larger_pools_caches_and_the_scratch_that_grows_with_it() {
        // upstream pool_size_test.zig:24
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let c = Config::default();
        let small = cache_tokens(WINDOW, None);
        let big = cache_tokens(WINDOW, Some(2_000_000));
        let grew = crate::load_plan::least_arena(&gpu, &c, big, true)
            - crate::load_plan::least_arena(&gpu, &c, small, true);
        let caches = crate::state::state_bytes(&c, big, true)
            - crate::state::state_bytes(&c, small, true);
        let sscore = MAX_ROWS as usize * ((big - small) / c.kpool) as usize * 4;
        assert!(grew >= caches + sscore);
        assert!(caches > 17_000_000_000);
    }

    #[test]
    fn glm_pool_tokens_a_pool_past_the_load_limit_is_refused_by_name_one_inside_it_is_not() {
        // upstream pool_size_test.zig:35 (host policy half; the arena count
        // is injectable so the refusal text is checked without a GPU)
        let c = Config::default();
        let need = 25_000_000_000usize;
        let weights: usize = 180_000_000_000;
        assert_eq!(
            None,
            problem(2_000_000, need, weights, 300_000_000_000, "GLM_LOAD_LIMIT_GB")
        );
        let why = problem(2_000_000, need, weights, 200_000_000_000, "GLM_LOAD_LIMIT_GB")
            .unwrap();
        assert!(why.starts_with("GLM_POOL_TOKENS=2000000 needs "));
        assert!(why.contains("GLM_LOAD_LIMIT_GB"));
        assert!(why.ends_with("lower GLM_POOL_TOKENS or raise the limit"));
        let cap = cache_tokens(WINDOW, Some(2_000_000));
        let refused = check_with(
            &c,
            2_000_000,
            cap,
            true,
            |_, _, _| need,
            weights,
            200_000_000_000,
            "70% of RAM",
        )
        .unwrap();
        assert!(refused.starts_with("GLM_POOL_TOKENS="));
        assert_eq!(
            None,
            check_with(
                &c,
                2_000_000,
                cap,
                true,
                |_, _, _| need,
                weights,
                300_000_000_000,
                "70% of RAM",
            )
        );
    }

    #[test]
    fn glm_pool_tokens_malformed_or_out_of_range_text_is_refused_naming_the_setting_blank_is_unset() {
        // upstream pool_size_test.zig:54
        for raw in [
            "lots",
            "2k",
            "0",
            "1023",
            "-1",
            "+2000000",
            "1e6",
            "4294967232",
            "2 000",
        ] {
            assert_eq!(
                Err(tensorfold_core::environment::Error),
                environment_read::value::<Option<u32>>(NAME, Some(raw), None)
            );
            let why = environment_read::describe(NAME, raw);
            assert!(why.starts_with("GLM_POOL_TOKENS=\""), "{why}");
        }
        for raw in [None, Some(""), Some("  ")] {
            assert_eq!(
                Ok(None),
                environment_read::value::<Option<u32>>(NAME, raw, None)
            );
        }
        assert_eq!(
            Ok(Some(2_000_000)),
            environment_read::value::<Option<u32>>(NAME, Some(" 2000000\t"), None)
        );
    }

    #[test]
    fn glm_pool_tokens_the_startup_line_states_the_window_and_the_pool_and_is_todays_line_when_unset() {
        // upstream pool_size_test.zig:70
        assert_eq!(
            "context 1048576 tokens",
            context_words(WINDOW, None, 1_048_572)
        );
        assert_eq!(
            "context 1048576 tokens a stream in a shared pool of 1999868 tokens (GLM_POOL_TOKENS=2000000)",
            context_words(WINDOW, Some(2_000_000), 1_999_868)
        );
    }

    struct LeanPlanBytes {
        bytes: usize,
    }

    impl LeanPlan for LeanPlanBytes {
        fn plan_bytes(&self, _c: &Config) -> usize {
            self.bytes
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn glm_pool_tokens_explicit_pool_preserves_named_refusal_when_mtp_puts_load_over_limit_unset_drops_mtp() {
        // upstream pool_size_test.zig:81
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let cap = cache_tokens(WINDOW, Some(65_536));
        let mut lean_c = Config {
            mtp: 0,
            ..Config::default()
        };
        let mtp_c = Config {
            mtp: 1,
            ..Config::default()
        };
        let lean_arena = crate::load_plan::least_arena(&gpu, &lean_c, cap, true);
        let full_arena = crate::load_plan::least_arena(&gpu, &mtp_c, cap, true);
        let full_weights: usize = 180_000_000_000;
        let lean_weights: usize = 175_000_000_000;
        let limit = full_weights + full_arena - 1;
        assert!(lean_weights + lean_arena <= limit);
        let lean_ctx = LeanPlanBytes {
            bytes: lean_weights,
        };
        let mut explicit_bytes = full_weights;
        let mut explicit_c = mtp_c.clone();
        let out = plan_fit(
            &gpu,
            &mut explicit_c,
            Some(65_536),
            cap,
            true,
            false,
            0,
            limit,
            "70% of RAM",
            &mut explicit_bytes,
            &lean_ctx,
        );
        match out {
            StartupOutcome::Refused(why) => {
                assert!(why.starts_with("GLM_POOL_TOKENS=65536 needs "))
            }
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(1, explicit_c.mtp);
        assert_eq!(full_weights, explicit_bytes);
        let mut unset_bytes = full_weights;
        let mut unset_c = mtp_c;
        let out = plan_fit(
            &gpu,
            &mut unset_c,
            None,
            cap,
            true,
            false,
            0,
            limit,
            "70% of RAM",
            &mut unset_bytes,
            &lean_ctx,
        );
        assert_eq!(StartupOutcome::DroppedMtp, out);
        assert_eq!(0, unset_c.mtp);
        assert_eq!(lean_weights, unset_bytes);
        lean_c.mtp = 0;
        let _ = lean_c;
    }

    #[test]
    fn glm_pool_tokens_fixed_stream_refusal_blames_glm_pool_tokens_instead_of_context_when_pool_is_set() {
        // upstream pool_size_test.zig:127
        let set_msg = fit_problem(
            4,
            2_000_064,
            200_000_000_000,
            "70% of RAM",
            2,
            Some(2_000_000),
        );
        assert!(set_msg.contains("GLM_POOL_TOKENS"));
        assert!(set_msg.contains("--parallel"));
        assert!(!set_msg.contains("--context"));
        let unset_msg = fit_problem(
            4,
            1_048_640,
            200_000_000_000,
            "70% of RAM",
            2,
            None,
        );
        assert!(unset_msg.contains("--context"));
        assert!(unset_msg.contains("--parallel"));
    }
}

//! --decode-share's resolution: how the flag, the env and an engine's default combine into a host's share.
//!
//! Port of `zig/src/core/lane_host_decode_share.zig` (32 lines).

use crate::lane_host_fill::{process_env, Share};

/// --decode-share's share x: the prompt's p is its complement, floored at min_share; 0 keeps whole prompts.
pub fn from_decode(x: f64) -> Share {
    if !(x > 0.0 && x < 1.0) {
        return Share::default();
    }
    Share {
        p: (1.0 - x).max(Share::MIN_SHARE),
        ..Share::default()
    }
}

/// The env's share, with --decode-share's p in its place when given; the row budget always comes from the env.
pub fn with_decode(decode_share: Option<f64>) -> Share {
    with_decode_with(decode_share, &process_env)
}

/// `withDecode` over a supplied environment reader (the safe seam for tests).
pub fn with_decode_with(
    decode_share: Option<f64>,
    get: &dyn Fn(&str) -> Option<String>,
) -> Share {
    let mut s = Share::from_env_with(get);
    if let Some(x) = decode_share {
        s.p = from_decode(x).p;
    }
    s
}

/// The flag wins; the env beats a default and never arms the cap; a default arms past Share.default_arm_rows only.
pub fn resolved(decode_share: Option<f64>, default_decode_share: Option<f64>) -> Share {
    resolved_with(decode_share, default_decode_share, &process_env)
}

/// `resolved` over a supplied environment reader (the safe seam for tests).
pub fn resolved_with(
    decode_share: Option<f64>,
    default_decode_share: Option<f64>,
    get: &dyn Fn(&str) -> Option<String>,
) -> Share {
    let mut s = with_decode_with(decode_share, get);
    if decode_share.is_none()
        && let Some(d) = default_decode_share
        && s.p >= 1.0
        && !s.env_share
    {
        s.p = from_decode(d).p;
        s.defaulted = true;
    }
    s
}

/// Whether an explicit share (the flag or an engine default) offers the chunk cap; the env alone never does.
pub fn capped(decode_share: Option<f64>, default_decode_share: Option<f64>) -> bool {
    capped_with(decode_share, default_decode_share, &process_env)
}

/// `capped` over a supplied environment reader (the safe seam for tests).
pub fn capped_with(
    decode_share: Option<f64>,
    default_decode_share: Option<f64>,
    get: &dyn Fn(&str) -> Option<String>,
) -> bool {
    if decode_share.is_some() {
        return true;
    }
    let s = with_decode_with(None, get);
    default_decode_share.is_some() && s.p >= 1.0 && !s.env_share
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            vars.iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    /// Upstream: `lane_host_decode_share_test.zig:16  test "the flag's decode share is the prompt's complement, 0 keeps whole prompts"`.
    #[test]
    fn the_flag_s_decode_share_is_the_prompt_s_complement_zero_keeps_whole_prompts() {
        assert_eq!(from_decode(0.1).p, 0.9);
        assert_eq!(from_decode(0.0).p, 1.0);
        assert_eq!(from_decode(-0.5).p, 1.0);
        assert_eq!(from_decode(1.5).p, 1.0);
        assert_eq!(from_decode(f64::NAN).p, 1.0);
        assert_eq!(from_decode(0.995).p, Share::MIN_SHARE);
    }

    /// Upstream: `lane_host_decode_share_test.zig:25` — the flag sets the host's
    /// share; absence keeps the default until the env says otherwise.
    #[test]
    fn the_flag_sets_the_host_s_share_absence_keeps_the_default_until_the_env_says_otherwise() {
        let none = env(&[]);
        let flagged = with_decode_with(Some(0.25), &none);
        assert_eq!(flagged.p, 0.75);
        assert!(capped_with(Some(0.25), None, &none));
        let plain = with_decode_with(None, &none);
        assert_eq!(plain.p, 1.0);
        assert!(!capped_with(None, None, &none));
        let set = env(&[("TENSORFOLD_PREFILL_SHARE", "0.25")]);
        let prompted = with_decode_with(None, &set);
        assert_eq!(prompted.p, 0.25); // the env keeps its old meaning: the prompt's time share
        assert!(!capped_with(None, None, &set)); // and it never opts a family into the chunk cap
    }

    /// Upstream: `lane_host_decode_share_test.zig:78` — an engine's default
    /// decode-share arms without the flag; the flag and the env beat it.
    #[test]
    fn an_engine_s_default_decode_share_arms_without_the_flag_the_flag_and_the_env_beat_it() {
        let none = env(&[]);
        let defaulted = resolved_with(None, Some(0.25), &none);
        assert_eq!(defaulted.p, 0.75);
        assert!(defaulted.defaulted);
        assert!(capped_with(None, Some(0.25), &none));
        let plain = resolved_with(None, None, &none);
        assert_eq!(plain.p, 1.0);
        assert!(!capped_with(None, None, &none));
        let flagged = resolved_with(Some(0.1), Some(0.25), &none);
        assert_eq!(flagged.p, 0.9);
        assert!(capped_with(Some(0.1), Some(0.25), &none));
        let envd_set = env(&[("TENSORFOLD_PREFILL_SHARE", "0.1")]);
        let envd = resolved_with(None, Some(0.25), &envd_set);
        assert_eq!(envd.p, 0.1); // the env beats the engine's default
        assert!(!capped_with(None, Some(0.25), &envd_set)); // and never opts a family into the cap
        let env_one = env(&[("TENSORFOLD_PREFILL_SHARE", "1")]);
        let whole = resolved_with(None, Some(0.25), &env_one);
        assert!(!whole.defaulted); // an env share of 1 says no sharing: the default stays off
    }

    /// Upstream: `lane_host_decode_share_test.zig:264` — the flag keeps the
    /// env's row budget and replaces only the env's share.
    #[test]
    fn the_flag_keeps_the_env_s_row_budget_and_replaces_only_the_env_s_share() {
        let vars = env(&[
            ("TENSORFOLD_PREFILL_SHARE", "0.5"),
            ("TENSORFOLD_PREFILL_BUDGET", "256"),
        ]);
        let flagged = with_decode_with(Some(0.25), &vars);
        assert_eq!(flagged.p, 0.75);
        assert_eq!(flagged.rows, 256);
        let plain = with_decode_with(None, &vars);
        assert_eq!(plain.p, 0.5);
        assert_eq!(plain.rows, 256);
    }

    /// Upstream: `lane_host_decode_share_test.zig:108` — an engine's default
    /// keeps the env's row budget, as the flag does.
    #[test]
    fn an_engine_s_default_keeps_the_env_s_row_budget_as_the_flag_does() {
        let vars = env(&[("TENSORFOLD_PREFILL_BUDGET", "256")]);
        let defaulted = resolved_with(None, Some(0.25), &vars);
        assert_eq!(defaulted.p, 0.75);
        assert_eq!(defaulted.rows, 256);
        assert!(capped_with(None, Some(0.25), &vars));
    }

    /// Upstream: `lane_host_fill.zig:82`/`:98` — the env's malformed share
    /// falls back to 1 and still marks env_share; the budgets and policy parse
    /// through the same readers.
    #[test]
    fn the_env_readers_fall_back_to_their_defaults_and_mark_the_env_share() {
        let bad = env(&[("TENSORFOLD_PREFILL_SHARE", "0.005")]);
        let s = Share::from_env_with(&bad);
        assert_eq!(s.p, 1.0);
        assert!(s.env_share);
        let nan = env(&[("TENSORFOLD_PREFILL_SHARE", "nan")]);
        assert_eq!(Share::from_env_with(&nan).p, 1.0);
        let full = env(&[
            ("TENSORFOLD_PREFILL_BUDGET", " 256\t"),
            ("TENSORFOLD_PREFILL_POLICY", " fcfs\t"),
            ("TENSORFOLD_PREFILL_TOKENS", "99999"),
        ]);
        let s = Share::from_env_with(&full);
        assert_eq!(s.rows, 256);
        assert_eq!(s.policy, crate::lane_host_fill::Policy::Fcfs);
        assert_eq!(s.tokens, Share::MAX_TOKENS);
        let defaults = env(&[
            ("TENSORFOLD_PREFILL_BUDGET", "+5"),
            ("TENSORFOLD_PREFILL_POLICY", "srpt"),
            ("TENSORFOLD_PREFILL_TOKENS", "0"),
        ]);
        let s = Share::from_env_with(&defaults);
        assert_eq!(s.rows, 0);
        assert_eq!(s.policy, crate::lane_host_fill::Policy::Stock);
        assert_eq!(s.tokens, Share::DEFAULT_TOKENS);
    }

    /// Upstream: `lane_host_decode_share_test.zig:25`/`:78` — the host's
    /// resolved share and cap come from the flag or engine default.
    #[test]
    fn the_host_resolves_its_share_and_cap_from_the_flag_or_engine_default() {
        let flagged = crate::lane_host::LaneHost::test_host(2)
            .with_decode_shares(Some(0.25), None);
        assert_eq!(flagged.share().p, 0.75);
        assert!(flagged.decode_cap());
        let defaulted = crate::lane_host::LaneHost::test_host(2)
            .with_decode_shares(None, Some(0.25));
        assert_eq!(defaulted.share().p, 0.75);
        assert!(defaulted.share().defaulted);
        assert!(defaulted.decode_cap());
        let plain = crate::lane_host::LaneHost::test_host(2);
        assert_eq!(plain.share().p, 1.0);
        assert!(!plain.decode_cap());
    }

    /// Upstream: `lane_host_decode_share_test.zig:260` — the cap and the
    /// short-prompt burst are independent constants.
    #[test]
    fn the_cap_and_the_short_prompt_burst_are_independent_constants() {
        assert_eq!(crate::lane_host_fill::DECODE_CAP_ROWS, 512);
    }
}

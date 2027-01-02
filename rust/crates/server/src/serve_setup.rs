//! The serving front half's host-side checks and pure helpers.
//!
//! Port of `zig/src/server/serve.zig`'s pure helpers: the file-limit
//! targets/raise (`fillTargets`, `raiseOpenFileLimit`), `--name-priority`'s
//! resolved background ids (`namedBackgrounds`), the seconds environment
//! parser (`seconds`), the `--slide` take-out check (`takeOutCheck`), the
//! serving line's sampling/instruct summaries, the stop-signal name and the
//! close-idle gate. The process's socket/serve loop remains the CLI and
//! axum's.

use crate::cli_args::Args;
use crate::pyrepr::float_repr;
use serde_json::Value;

/// The hard limit macOS reads as unlimited.
///
/// Upstream: `serve.zig:55  const rlim_infinity`.
#[cfg(unix)]
pub const RLIM_INFINITY: u64 = libc::RLIM_INFINITY;
#[cfg(not(unix))]
pub const RLIM_INFINITY: u64 = u64::MAX;

/// Try the finite hard limit, else 65536 then 10240; never choose an
/// unlimited soft limit.
///
/// Upstream: `serve.zig:57  fn fillTargets`.
pub fn fill_targets(max: u64, out: &mut [u64; 2]) -> &[u64] {
    if max != RLIM_INFINITY {
        out[0] = max;
        return &out[..1];
    }
    out[0] = 65536;
    out[1] = 10240;
    out
}

/// Try raising the soft file limit above 1024; preserve limits on failure
/// and return None if unchanged.
///
/// Upstream: `serve.zig:68  fn raiseOpenFileLimit`.
#[cfg(unix)]
pub fn raise_open_file_limit() -> Option<[u64; 2]> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `getrlimit` writes one `rlimit` into the valid pointer; the
    // resource constant is a valid libc resource.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
        return None;
    }
    let cur = limit.rlim_cur;
    if cur == RLIM_INFINITY {
        return None; // already unlimited
    }
    let mut buf = [0u64; 2];
    for &target in fill_targets(limit.rlim_max, &mut buf) {
        if target <= cur {
            continue;
        }
        let next = libc::rlimit {
            rlim_cur: target as libc::rlim_t,
            rlim_max: limit.rlim_max,
        };
        // SAFETY: `setrlimit` reads the two rlimit fields from a live value;
        // the resource constant is a valid libc resource.
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &next) } != 0 {
            continue;
        }
        return Some([cur, target]);
    }
    None
}

/// Upstream: `serve.zig:68` on platforms without descriptor limits.
#[cfg(not(unix))]
pub fn raise_open_file_limit() -> Option<[u64; 2]> {
    None
}

/// Why `--name-priority` was refused.
///
/// Upstream: `serve.zig:563  namedBackgrounds`'s `error{ UnknownId, OutOfMemory }`
/// (out-of-memory is infallible in safe Rust). The named id is the `bad`
/// out-parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NamedBackgroundError {
    UnknownId(String),
}

/// `--name-priority`'s ids that name a served id, in order; the first unknown
/// one is named in the error.
///
/// Upstream: `serve.zig:563  pub fn namedBackgrounds`.
///
/// # Errors
/// [`NamedBackgroundError::UnknownId`] for an entry without `=` or for an id
/// no served id names.
pub fn named_backgrounds(
    entries: &[String],
    ids: &[String],
) -> Result<Vec<String>, NamedBackgroundError> {
    let mut out = Vec::new();
    for entry in entries {
        let Some(eq) = entry.find('=') else {
            return Err(NamedBackgroundError::UnknownId(entry.clone()));
        };
        let id = entry[..eq].trim_matches([' ', '\t']);
        let known = ids.iter().any(|seen| seen == id);
        if !known {
            return Err(NamedBackgroundError::UnknownId(id.to_string()));
        }
        out.push(id.to_string());
    }
    Ok(out)
}

/// The backend name the startup refusal and request refusals print: the
/// engine's own name, except a shared `lanes` host reports the server
/// identity's backend when one was set.
///
/// Upstream: `server.zig:298  pub fn backendName`.
#[must_use]
pub fn backend_name<'a>(info_name: &'a str, identity_backend: &'a str) -> &'a str {
    if info_name == "lanes" && !identity_backend.is_empty() {
        identity_backend
    } else {
        info_name
    }
}

/// The `--loop-guard`/`--loop-guard-stop` startup capability refusal: an
/// engine whose lane stream does not observe loop_guard refuses the flag with
/// exit status 2 before the listener opens.
///
/// Upstream: `serve.zig:297-300`.
#[must_use]
pub fn loop_guard_refusal(
    loop_guard: bool,
    loop_guard_supported: bool,
    loop_guard_stop: bool,
) -> Option<&'static str> {
    if loop_guard && !loop_guard_supported {
        Some(if loop_guard_stop {
            "tensorfold: --loop-guard-stop is not supported by this native engine"
        } else {
            "tensorfold: --loop-guard is not supported by this native engine"
        })
    } else {
        None
    }
}

/// The `--cache-salt-per-key` startup capability refusal: a backend whose
/// prompt cache does not key requests by salt refuses the flag with exit
/// status 2 before the listener opens.
///
/// Upstream: `serve.zig:301-303`.
#[must_use]
pub fn cache_salt_refusal(
    cache_salt_per_key: bool,
    cache_salt_supported: bool,
    backend_name: &str,
) -> Option<String> {
    if cache_salt_per_key && !cache_salt_supported {
        Some(format!(
            "tensorfold: --cache-salt-per-key is not supported by backend '{backend_name}': its prompt cache does not key requests by salt"
        ))
    } else {
        None
    }
}

/// The `--cache-salt-per-key` startup notice when no API key source is
/// enabled, so no request can be salted by a matched key.
///
/// Upstream: `serve.zig:306`.
#[must_use]
pub fn cache_salt_keyless_notice(
    cache_salt_per_key: bool,
    keys_enabled: bool,
) -> Option<&'static str> {
    if cache_salt_per_key && !keys_enabled {
        Some("--cache-salt-per-key: no API keys are set, so no request is salted by one")
    } else {
        None
    }
}

/// A seconds setting (`TF_DRAIN_S`, `TF_SSE_KEEPALIVE_S`): unset or blank
/// keeps the default; None: not a finite number >= 0 below the clock's range.
///
/// Upstream: `serve.zig:429  fn seconds`.
pub fn seconds(raw: Option<&str>, default: f64) -> Option<f64> {
    let text = raw.unwrap_or("").trim_matches([' ', '\t']);
    if text.is_empty() {
        return Some(default);
    }
    let x: f64 = text.parse().ok()?;
    let limit = i64::MAX as f64 / 1_000_000_000.0;
    if x.is_finite() && x >= 0.0 && x < limit {
        Some(x)
    } else {
        None
    }
}

/// The environment's boolean spelling refusal.
///
/// Upstream: `sys.environment.value(bool, ...)`'s `error.InvalidEnvironment`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidEnvironment {
    InvalidEnvironment,
}

/// The `TF_SLIDE_TAKE_OUT_CHECK` boolean: read once at start and only with
/// `--slide`; a malformed value is refused here, by name.
///
/// Upstream: `serve.zig:514  fn takeOutCheck`.
///
/// # Errors
/// [`InvalidEnvironment`] for a value other than unset, `""`, `"0"` or `"1"`.
pub fn take_out_check(slide: bool, raw: Option<&str>) -> Result<bool, InvalidEnvironment> {
    if !slide {
        return Ok(false);
    }
    match raw {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(_) => Err(InvalidEnvironment::InvalidEnvironment),
    }
}

/// The `--name-priority` check through `cli_late::check`'s word forms:
/// entries that name an unknown served id fail here with the serving error.
///
/// Upstream: `serve.zig:180  namedBackgrounds` call after `cli.parse`.
///
/// # Errors
/// [`NamedBackgroundError::UnknownId`] naming the first entry/ID.
pub fn resolve_backgrounds(
    args: &Args,
    ids: &[String],
) -> Result<Vec<String>, NamedBackgroundError> {
    let entries: Vec<String> = args
        .name_priority
        .iter()
        .map(|entry| entry.to_string())
        .collect();
    named_backgrounds(&entries, ids)
}

/// Close the served engine only once every handler and connection has left.
/// Upstream: `serve.zig:537  fn closeIdle`.
pub fn close_idle(open_connections: usize, generating: u64, close: impl FnOnce()) -> bool {
    if open_connections != 0 || generating != 0 {
        return false;
    }
    close();
    true
}

/// The stop signal's name for the shutdown line.
///
/// Upstream: `serve.zig:33  fn signalName`: SIGTERM and SIGINT by name, any
/// other signal `"a stop signal"`.
#[must_use]
pub fn signal_name(sig: i32) -> &'static str {
    #[cfg(unix)]
    {
        if sig == libc::SIGTERM {
            return "SIGTERM";
        }
        if sig == libc::SIGINT {
            return "SIGINT";
        }
    }
    let _ = sig;
    "a stop signal"
}

/// The serving line's sampling: `greedy`, or each default as `name value`.
///
/// Upstream: `serve.zig:460  fn shownSampling`. Floats use Python's
/// `repr(float)` (`crate::pyrepr::float_repr`, upstream `json.floatRepr`);
/// non-scalar values print `?`, and allocation failure upstream falls back
/// to `greedy` (infallible here).
#[must_use]
pub fn shown_sampling(sampling: Option<&Value>) -> String {
    let Some(Value::Object(map)) = sampling else {
        return "greedy".to_string();
    };
    let Some(temp) = map.get("temperature") else {
        return "greedy".to_string();
    };
    let temp: f64 = match temp {
        Value::Number(n) => n.as_f64().unwrap_or(0.0),
        _ => 0.0,
    };
    if temp <= 0.0 {
        return "greedy".to_string();
    }
    let parts: Vec<String> = map
        .iter()
        .map(|(k, x)| {
            let text = match x {
                Value::Number(n) => {
                    if let Some(i) = n.as_i64() {
                        i.to_string()
                    } else if let Some(u) = n.as_u64() {
                        u.to_string()
                    } else {
                        n.as_f64().map_or_else(|| "?".to_string(), float_repr)
                    }
                }
                Value::Bool(_)
                | Value::Null
                | Value::String(_)
                | Value::Array(_)
                | Value::Object(_) => "?".to_string(),
            };
            format!("{k} {text}")
        })
        .collect();
    parts.join(", ")
}

/// The serving line's thinking-off defaults when they differ from the
/// sampling defaults: `; thinking off: ...`.
///
/// Upstream: `serve.zig:454  fn shownInstruct`.
#[must_use]
pub fn shown_instruct(instruct: Option<&Value>) -> String {
    let Some(v) = instruct else {
        return String::new();
    };
    format!("; thinking off: {}", shown_sampling(Some(v)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `serve.zig:490  test "the targets are the hard limit, or the fallbacks under an unlimited one"`.
    #[test]
    fn the_targets_are_the_hard_limit_or_the_fallbacks_under_an_unlimited_one() {
        let mut buf = [0u64; 2];
        assert_eq!(fill_targets(524288, &mut buf), &[524288]);
        assert_eq!(fill_targets(RLIM_INFINITY, &mut buf), &[65536, 10240]);
    }

    /// Upstream: `serve.zig:496  test "the raise lifts a low soft limit, and a second raise does nothing"`.
    #[cfg(unix)]
    #[test]
    fn the_raise_lifts_a_low_soft_limit_and_a_second_raise_does_nothing() {
        let mut before = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `getrlimit` writes one `rlimit` into a valid pointer.
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut before) } != 0 {
            return;
        }
        if before.rlim_max <= 256 {
            return;
        }
        let low = libc::rlimit {
            rlim_cur: 256,
            rlim_max: before.rlim_max,
        };
        // SAFETY: `setrlimit` reads a live `rlimit`; restored below.
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &low) } != 0 {
            return;
        }
        let raised = raise_open_file_limit();
        let second = raise_open_file_limit();
        let mut now = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `getrlimit` writes one `rlimit` into a valid pointer.
        let _ = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut now) };
        // SAFETY: restores the limit read at the start of the test.
        let _ = unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &before) };
        let raised = raised.expect("TestExpectedRaise");
        assert_eq!(raised[0], 256);
        assert_eq!(raised[1], now.rlim_cur);
        assert_eq!(second, None);
    }

    /// Upstream: `serve.zig:519  test "Failure boundaries: TF_SLIDE_TAKE_OUT_CHECK is read once at start, only with --slide"`.
    #[test]
    fn failure_boundaries_tf_slide_take_out_check_is_read_once_at_start_only_with_slide() {
        assert_eq!(take_out_check(true, Some("1")), Ok(true));
        for raw in [None, Some(""), Some("0")] {
            assert_eq!(take_out_check(true, raw), Ok(false));
        }
        assert_eq!(take_out_check(false, Some("1")), Ok(false));
        for raw in ["yes", "2", "on"] {
            assert_eq!(
                take_out_check(true, Some(raw)),
                Err(InvalidEnvironment::InvalidEnvironment)
            );
        }
    }

    /// Upstream: `serve.zig:527  test "Failure boundaries: drain and SSE duration settings refuse non-finite or unrepresentable values"`.
    #[test]
    fn failure_boundaries_drain_and_sse_duration_settings_refuse_non_finite_or_unrepresentable_values()
     {
        assert_eq!(seconds(Some("inf"), 20.0), None);
        assert_eq!(seconds(Some("1e300"), 20.0), None);
        assert_eq!(seconds(Some("nan"), 20.0), None);
        assert_eq!(seconds(None, 20.0), Some(20.0));
        assert_eq!(seconds(Some("  "), 20.0), Some(20.0));
        assert_eq!(seconds(Some(" 2.5 "), 20.0), Some(2.5));
        assert_eq!(seconds(Some("-1"), 20.0), None);
    }

    /// Port-added: `namedBackgrounds` keeps served ids in order and names the
    /// first unknown entry or id, as `serve.zig:563` does.
    #[test]
    fn named_backgrounds_keeps_served_ids_and_names_the_unknown_one() {
        let ids = vec!["m".to_string(), "alias".to_string()];
        let entries = vec![" alias = background".to_string(), "m=bg".to_string()];
        assert_eq!(
            named_backgrounds(&entries, &ids),
            Ok(vec!["alias".to_string(), "m".to_string()])
        );
        assert_eq!(
            named_backgrounds(&["missing=bg".to_string()], &ids),
            Err(NamedBackgroundError::UnknownId("missing".into()))
        );
        assert_eq!(
            named_backgrounds(&["broken".to_string()], &ids),
            Err(NamedBackgroundError::UnknownId("broken".into()))
        );
        let args = Args {
            name_priority: vec!["m=background".into()],
            ..Args::default()
        };
        assert_eq!(resolve_backgrounds(&args, &ids), Ok(vec!["m".to_string()]));
    }

    /// Upstream: `serve.zig:545  test "Failure boundaries: engine close waits for handlers and connections to leave"`.
    #[test]
    fn failure_boundaries_engine_close_waits_for_handlers_and_connections_to_leave() {
        let mut count = 0usize;
        assert!(!close_idle(1, 0, || count += 1));
        assert!(!close_idle(0, 1, || count += 1));
        assert_eq!(count, 0);
        assert!(close_idle(0, 0, || count += 1));
        assert_eq!(count, 1);
    }

    /// Port-added: the stop signal's name, as `serve.zig:33  signalName`.
    #[test]
    fn signal_name_names_sigterm_and_sigint_and_falls_back() {
        assert_eq!(signal_name(15), "SIGTERM");
        assert_eq!(signal_name(2), "SIGINT");
        assert_eq!(signal_name(1), "a stop signal");
        assert_eq!(signal_name(0), "a stop signal");
    }

    /// Port-added: the startup `--loop-guard`/`--loop-guard-stop` capability
    /// check (`serve.zig:297`).
    #[test]
    fn loop_guard_startup_refuses_an_unsupported_engine_and_names_the_flag() {
        assert_eq!(loop_guard_refusal(false, false, false), None);
        assert_eq!(loop_guard_refusal(false, false, true), None);
        assert_eq!(loop_guard_refusal(true, true, false), None);
        assert_eq!(loop_guard_refusal(true, true, true), None);
        assert_eq!(
            loop_guard_refusal(true, false, false),
            Some("tensorfold: --loop-guard is not supported by this native engine")
        );
        assert_eq!(
            loop_guard_refusal(true, false, true),
            Some("tensorfold: --loop-guard-stop is not supported by this native engine")
        );
    }

    /// Port-added: the startup `--cache-salt-per-key` checks
    /// (`serve.zig:301` capability refusal, `serve.zig:306` keyless notice)
    /// and the shared `backendName` rule (`server.zig:298`).
    #[test]
    fn cache_salt_startup_refuses_unsupported_backends_and_notices_keyless_servers() {
        assert_eq!(cache_salt_refusal(false, false, "qwen27"), None);
        assert_eq!(cache_salt_keyless_notice(false, false), None);
        assert_eq!(cache_salt_refusal(true, true, "lanes"), None);
        assert_eq!(cache_salt_keyless_notice(true, true), None);
        assert_eq!(
            cache_salt_refusal(true, false, "qwen27"),
            Some(
                "tensorfold: --cache-salt-per-key is not supported by backend 'qwen27': its prompt cache does not key requests by salt".to_string()
            )
        );
        assert_eq!(
            cache_salt_keyless_notice(true, false),
            Some("--cache-salt-per-key: no API keys are set, so no request is salted by one")
        );
        assert_eq!(
            cache_salt_refusal(true, false, backend_name("lanes", "metal")),
            Some(
                "tensorfold: --cache-salt-per-key is not supported by backend 'metal': its prompt cache does not key requests by salt".to_string()
            )
        );
        assert_eq!(backend_name("lanes", ""), "lanes");
        assert_eq!(backend_name("qwen27", "metal"), "qwen27");
    }

    /// Port-added: `serve.zig:460  shownSampling` — greedy when absent, not
    /// an object, without a temperature, or with a non-positive one; else
    /// `name value` pairs with Python float reprs and `?` for non-scalars.
    #[test]
    fn shown_sampling_prints_greedy_or_each_default_with_float_repr() {
        assert_eq!(shown_sampling(None), "greedy");
        assert_eq!(shown_sampling(Some(&json!([1, 2]))), "greedy");
        assert_eq!(shown_sampling(Some(&json!({"top_p": 0.9}))), "greedy");
        assert_eq!(
            shown_sampling(Some(&json!({"temperature": 0.0, "top_p": 0.9}))),
            "greedy"
        );
        assert_eq!(
            shown_sampling(Some(&json!({"temperature": -1, "top_p": 0.9}))),
            "greedy"
        );
        assert_eq!(
            shown_sampling(Some(&json!({
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 40,
                "repetition_penalty": 1.0,
                "seed": null
            }))),
            "temperature 0.6, top_p 0.95, top_k 40, repetition_penalty 1.0, seed ?"
        );
    }

    /// Port-added: `serve.zig:454  shownInstruct` — empty without an
    /// instruct set, else `; thinking off: ` plus its sampling summary.
    #[test]
    fn shown_instruct_prefixes_the_sampling_summary_only_when_set() {
        assert_eq!(shown_instruct(None), "");
        assert_eq!(
            shown_instruct(Some(&json!({"temperature": 0.2, "top_p": 0.8}))),
            "; thinking off: temperature 0.2, top_p 0.8"
        );
        assert_eq!(
            shown_instruct(Some(&json!({"temperature": 0}))),
            "; thinking off: greedy"
        );
    }
}

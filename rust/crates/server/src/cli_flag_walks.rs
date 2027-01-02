//! Remaining pure-host serve CLI flag walks: `--profile` refusals, the
//! `--slide-drift-gate` pairing, `--backend` build gate, `--variant`,
//! `--vision-video-tokens` and `--spill-max-age`.
//!
//! Mirrors `zig/src/server/cli_profile_test.zig`,
//! `cli_slide_drift_test.zig`, `cli_backend_test.zig`, `cli_variant_test.zig`,
//! `cli_video_test.zig` and `cli_spill_age_test.zig` against the ported
//! `crate::cli` surface. The Rust `Usage` error carries its message in
//! `Usage.message` rather than Zig's allocator-backed `u.message`; the
//! backend built-in list comes from `cli::flags()`'s `--backend` native values.

use crate::cli::{self, Engines, capabilities, flags, parse, request, video_tokens};
use crate::cli_args::{Args, Usage};

fn parse_ok(argv: &[&str]) -> Args {
    let argv: Vec<String> = argv.iter().map(|s| (*s).to_string()).collect();
    let mut u = Usage::default();
    parse(&argv, &mut u).unwrap_or_else(|_| panic!("refused: {}", u.message))
}

fn parse_err(argv: &[&str]) -> String {
    let argv: Vec<String> = argv.iter().map(|s| (*s).to_string()).collect();
    let mut u = Usage::default();
    assert!(parse(&argv, &mut u).is_err(), "{argv:?} parsed");
    u.message
}

/// Upstream: `cli_backend_test.zig:8  test "flag deps: --backend vulkan parses where served and gets the gated refusal elsewhere"`.
#[test]
fn flag_deps_backend_vulkan_parses_where_served_and_gets_the_gated_refusal_elsewhere() {
    let backend = flags()
        .into_iter()
        .find(|flag| flag.name == "--backend")
        .expect("--backend is in the flag table");
    let backend_values = backend.native_values.unwrap_or(&[]);
    if backend_values.contains(&"vulkan") {
        let parsed = parse_ok(&["m", "--backend", "vulkan"]);
        assert_eq!(parsed.backend, "vulkan");
    } else {
        let message = parse_err(&["m", "--backend", "vulkan"]);
        assert!(
            message.contains("not served by the native engine"),
            "{message}"
        );
    }
    // the same build-gate decision as upstream's servedBy helper
    let _ = cli::served_by(backend_values, "vulkan");
}

/// Upstream: `cli_profile_test.zig:5  test "stable profile: fast is not planned, fast-exact is not yet qualified, and an unknown spelling names the served profile"`.
#[test]
fn stable_profile_fast_is_not_planned_fast_exact_is_not_yet_qualified_and_an_unknown_spelling_names_the_served_profile()
 {
    let refused = [
        (
            "fast",
            "argument --profile: fast is not planned: a speed mode that changes output tokens is not shipped, so the arithmetic class has no profile to join",
        ),
        (
            "fast-exact",
            "argument --profile: fast-exact is not yet qualified: it needs solo, concurrent 1/2/4/8 and resumed runs equal to stable, and a measurement where no served cell for its family gets slower",
        ),
        (
            "banana",
            "argument --profile: unknown profile 'banana': stable is the only served profile",
        ),
    ];
    for (name, sentence) in refused {
        let equals = format!("--profile={name}");
        for argv in [vec!["m", "--profile", name], vec!["m", equals.as_str()]] {
            assert_eq!(parse_err(&argv), sentence);
        }
    }
}

/// Upstream: `cli_slide_drift_test.zig:6  test "Slide metrics: CLI keeps the gate off unless explicitly paired with slide"`.
#[test]
fn slide_metrics_cli_keeps_the_gate_off_unless_explicitly_paired_with_slide() {
    assert!(!parse_ok(&["m"]).slide_drift_gate);
    assert!(!parse_ok(&["m", "--slide"]).slide_drift_gate);
    assert!(parse_ok(&["m", "--slide", "--slide-drift-gate"]).slide_drift_gate);
    let message = parse_err(&["m", "--slide-drift-gate"]);
    assert!(message.contains("needs --slide"), "{message}");
    let mut output = String::new();
    capabilities(
        &mut output,
        &Engines {
            version: "test",
            ..Engines::default()
        },
    )
    .unwrap();
    assert!(output.contains("\"--slide-drift-gate\""));
}

/// Upstream: `cli_variant_test.zig:7  test "serve --variant reaches the native EXLR8 request and null preserves the default"`.
#[test]
fn serve_variant_reaches_the_native_exlr8_request_and_null_preserves_the_default() {
    let args = parse_ok(&["m", "--variant", "bit250"]);
    let opened = request("d", "qwen4_exp", &args).unwrap();
    assert_eq!(opened.variant, Some("bit250"));
    let default_args = parse_ok(&["m"]);
    assert_eq!(
        request("d", "qwen4_exp", &default_args).unwrap().variant,
        None
    );
}

/// Upstream: `cli_video_test.zig:5  test "video tokens: the default falls to the floor only when the flag is not given and no video library loads"`.
#[test]
fn video_tokens_the_default_falls_to_the_floor_only_when_the_flag_is_not_given_and_no_video_library_loads()
 {
    let plain = parse_ok(&["m", "--vision"]);
    assert!(!plain.vision_video_tokens_set);
    assert_eq!(video_tokens(&plain, false), 64);
    assert_eq!(video_tokens(&plain, true), 16_384);
    for value in ["64", "16384", "262144"] {
        let n: u32 = value.parse().unwrap();
        let given = parse_ok(&["m", "--vision", "--vision-video-tokens", value]);
        assert!(given.vision_video_tokens_set);
        // a given budget stays, library or not
        assert_eq!(video_tokens(&given, false), n);
        assert_eq!(video_tokens(&given, true), n);
    }
    let floor = video_tokens(&plain, false);
    let mut lowered = plain;
    lowered.vision_video_tokens = floor;
    let opened = request("d", "t", &lowered).unwrap();
    assert_eq!(opened.vision.expect("vision").video_tokens, 64);
}

/// Upstream: `cli_spill_age_test.zig:8  test "--spill-max-age bounds how long conversation states stay on disk: 7 days by default, 0 for none, days only"`.
#[test]
fn spill_max_age_bounds_how_long_conversation_states_stay_on_disk() {
    let plain = parse_ok(&["m"]);
    assert_eq!(plain.spill_max_age_days, 7.0);
    assert_eq!(
        request("d", "t", &plain).unwrap().learn_max_age_s,
        7 * 86_400
    );
    let short = parse_ok(&["m", "--spill-max-age", "0.5"]);
    assert_eq!(request("d", "t", &short).unwrap().learn_max_age_s, 43_200);
    let none = parse_ok(&["m", "--spill-max-age=0"]);
    assert_eq!(request("d", "t", &none).unwrap().learn_max_age_s, 0);
    assert!(
        parse(
            &["m".into(), "--spill-max-age".into(), "-1".into()],
            &mut Usage::default()
        )
        .is_err()
    );
}

/// Upstream: `cli_spill_age_test.zig:23  test "--spill-max-age bounds: positive subsecond retention stays enabled"`.
#[test]
fn spill_max_age_bounds_positive_subsecond_retention_stays_enabled() {
    for days in ["0.000001", "0.000005", "0.000006"] {
        let args = parse_ok(&["m", "--spill-max-age", days]);
        assert_eq!(request("d", "t", &args).unwrap().learn_max_age_s, 1);
    }
    let disabled = parse_ok(&["m", "--spill-max-age=0"]);
    assert_eq!(request("d", "t", &disabled).unwrap().learn_max_age_s, 0);
}

/// Port-added: `--cache-salt-per-key` is off by default, parses as a switch
/// (`cli.zig:71/425`), and is advertised by `capabilities --json`.
#[test]
fn cache_salt_per_key_cli_flag_defaults_off_parses_and_is_advertised() {
    assert!(!parse_ok(&["m"]).cache_salt_per_key);
    assert!(parse_ok(&["m", "--cache-salt-per-key"]).cache_salt_per_key);
    let mut output = String::new();
    capabilities(
        &mut output,
        &Engines {
            version: "test",
            ..Engines::default()
        },
    )
    .unwrap();
    assert!(output.contains("\"--cache-salt-per-key\": {}"), "{output}");
}

/// Port-added: `--loop-guard-stop` parses as a native serve switch
/// (`loop_stop_test.zig:300`, `cli.zig:82`), `--check-request FILE` takes its
/// path (`cli.zig:36`), and both are advertised by `capabilities --json`.
#[test]
fn loop_guard_stop_and_check_request_cli_flags_parse_and_are_advertised() {
    assert!(!parse_ok(&["m"]).loop_guard_stop);
    let stop = parse_ok(&["m", "--loop-guard-stop"]);
    assert!(stop.loop_guard_stop && !stop.loop_guard);
    let guarded = parse_ok(&["m", "--loop-guard"]);
    assert!(guarded.loop_guard && !guarded.loop_guard_stop);
    assert_eq!(parse_ok(&["m"]).check_request, None);
    let checked = parse_ok(&["m", "--check-request", "body.json"]);
    assert_eq!(checked.check_request.as_deref(), Some("body.json"));
    let mut output = String::new();
    capabilities(
        &mut output,
        &Engines {
            version: "test",
            ..Engines::default()
        },
    )
    .unwrap();
    assert!(output.contains("\"--loop-guard-stop\""), "{output}");
    assert!(output.contains("\"--check-request\""), "{output}");
}

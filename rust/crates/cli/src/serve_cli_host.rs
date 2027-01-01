//! Host-only serve CLI walks that were not mirrored in `tensorfold-server`'s
//! `cli.rs` tests: the `--profile` refusal sentences, the `--slide-drift-gate`
//! pairing, `--vision-video-tokens`' floor, `--variant` forwarding,
//! `--spill-max-age` rounding and `--backend vulkan`'s gated choice.
//!
//! Upstream walks live in `zig/src/server/cli_profile_test.zig`,
//! `cli_slide_drift_test.zig`, `cli_video_test.zig`, `cli_variant_test.zig`,
//! `cli_spill_age_test.zig` and `cli_backend_test.zig`; each calls the public
//! `tensorfold_server::cli` host surface (`parse`, `video_tokens`, `request`,
//! `capabilities`) without a model, driver or network.

use tensorfold_server::cli::{self, Engines, capabilities};
use tensorfold_server::cli_args::{Args, Usage};

fn parse_argv(argv: &[String]) -> Result<Args, String> {
    let mut usage = Usage::default();
    cli::parse(argv, &mut usage).map_err(|_| usage.message)
}

fn parse_ok(argv: &[&str]) -> Args {
    let owned: Vec<String> = argv.iter().map(|s| (*s).to_string()).collect();
    parse_argv(&owned).unwrap_or_else(|message| panic!("refused: {message}"))
}

fn parse_err(argv: &[&str]) -> String {
    let owned: Vec<String> = argv.iter().map(|s| (*s).to_string()).collect();
    parse_argv(&owned).expect_err("argv parsed")
}

/// Upstream: `cli_backend_test.zig:8  test "flag deps: --backend vulkan parses
/// where served and gets the gated refusal elsewhere"`.
///
/// The allowed values are recomputed with the server's own public gate
/// (`NATIVE_SERVES` + `served_by`) because `cli.zig:11`'s private
/// `backend_values` is not exported in Rust.
#[test]
fn flag_deps_backend_vulkan_parses_where_served_and_gets_the_gated_refusal_elsewhere() {
    let vulkan_served = cli::served_by(cli::NATIVE_SERVES, "--backend=vulkan");
    let backend_values: &[&str] = if cfg!(target_os = "macos") {
        &["auto", "mlx"]
    } else if vulkan_served {
        &["auto", "vulkan"]
    } else if cli::served_by(cli::NATIVE_SERVES, "--backend=rocm") {
        &["auto", "rocm"]
    } else {
        &["auto", "cuda"]
    };
    if cli::served_by(backend_values, "vulkan") {
        let parsed = parse_ok(&["m", "--backend", "vulkan"]);
        assert_eq!(parsed.backend, "vulkan");
    } else {
        let message = parse_err(&["m", "--backend", "vulkan"]);
        assert!(
            message.contains("not served by the native engine"),
            "{message}"
        );
    }
}

/// Upstream: `cli_profile_test.zig:5  test "stable profile: fast is not planned,
/// fast-exact is not yet qualified, and an unknown spelling names the served profile"`.
#[test]
fn stable_profile_fast_is_not_planned_fast_exact_is_not_qualified_and_unknown_names_stable() {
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
        let spaced = ["m", "--profile", name];
        let equals = format!("--profile={name}");
        let equals = ["m", equals.as_str()];
        for argv in [&spaced[..], &equals[..]] {
            assert_eq!(parse_err(argv), sentence, "{argv:?}");
        }
    }
}

/// Upstream: `cli_slide_drift_test.zig:6  test "Slide metrics: CLI keeps the gate
/// off unless explicitly paired with slide"`.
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
    assert!(output.contains("\"--slide-drift-gate\""), "{output}");
}

/// Upstream: `cli_video_test.zig:5  test "video tokens: the default falls to the
/// floor only when the flag is not given and no video library loads"`.
#[test]
fn video_tokens_default_falls_to_the_floor_only_when_not_given_and_no_library_loads() {
    let plain = parse_ok(&["m", "--vision"]);
    assert!(!plain.vision_video_tokens_set);
    assert_eq!(cli::video_tokens(&plain, false), 64);
    assert_eq!(cli::video_tokens(&plain, true), 16384);
    for value in ["64", "16384", "262144"] {
        let n: u32 = value.parse().unwrap();
        let given = parse_ok(&["m", "--vision", "--vision-video-tokens", value]);
        assert!(given.vision_video_tokens_set);
        assert_eq!(cli::video_tokens(&given, false), n);
        assert_eq!(cli::video_tokens(&given, true), n);
    }
    let mut lowered = plain.clone();
    lowered.vision_video_tokens = cli::video_tokens(&plain, false);
    let opened = cli::request("d", "t", &lowered).unwrap();
    assert_eq!(opened.vision.unwrap().video_tokens, 64);
}

/// Upstream: `cli_variant_test.zig:7  test "serve --variant reaches the native
/// EXLR8 request and null preserves the default"`.
#[test]
fn serve_variant_reaches_the_native_exlr8_request_and_none_preserves_the_default() {
    let args = parse_ok(&["m", "--variant", "bit250"]);
    let opened = cli::request("d", "qwen4_exp", &args).unwrap();
    assert_eq!(opened.variant, Some("bit250"));
    let plain = parse_ok(&["m"]);
    let defaulted = cli::request("d", "qwen4_exp", &plain).unwrap();
    assert_eq!(defaulted.variant, None);
}

/// Upstream: `cli_spill_age_test.zig:8  test "--spill-max-age bounds how long
/// conversation states stay on disk: 7 days by default, 0 for none, days only"`.
#[test]
fn spill_max_age_bounds_how_long_conversation_states_stay_on_disk() {
    let plain = parse_ok(&["m"]);
    assert_eq!(plain.spill_max_age_days, 7.0);
    assert_eq!(
        cli::request("d", "t", &plain).unwrap().learn_max_age_s,
        7 * 86400
    );
    let short = parse_ok(&["m", "--spill-max-age", "0.5"]);
    assert_eq!(
        cli::request("d", "t", &short).unwrap().learn_max_age_s,
        43200
    );
    let none = parse_ok(&["m", "--spill-max-age=0"]);
    assert_eq!(cli::request("d", "t", &none).unwrap().learn_max_age_s, 0);
    let message = parse_err(&["m", "--spill-max-age", "-1"]);
    assert!(message.contains("--spill-max-age"), "{message}");
}

/// Upstream: `cli_spill_age_test.zig:23  test "--spill-max-age bounds: positive
/// subsecond retention stays enabled"`.
#[test]
fn spill_max_age_bounds_positive_subsecond_retention_stays_enabled() {
    for days in ["0.000001", "0.000005", "0.000006"] {
        let args = parse_ok(&["m", "--spill-max-age", days]);
        assert_eq!(
            cli::request("d", "t", &args).unwrap().learn_max_age_s,
            1,
            "{days}"
        );
    }
    let disabled = parse_ok(&["m", "--spill-max-age=0"]);
    assert_eq!(
        cli::request("d", "t", &disabled).unwrap().learn_max_age_s,
        0
    );
}

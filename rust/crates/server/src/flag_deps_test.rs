//! Pins for the server's flag dependencies: a flag that needs another, a refusal, or a build gate.
//!
//! Mirrors `zig/src/server/flag_deps_test.zig` (2 walks).

use crate::cli;
use crate::cli_args::Usage;

fn parse_ok(argv: &[&str]) -> crate::cli_args::Args {
    let args: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
    let mut u = Usage::default();
    cli::parse(&args, &mut u).unwrap_or_else(|_| panic!("refused: {}", u.message))
}

fn parse_err(argv: &[&str]) -> String {
    let args: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
    let mut u = Usage::default();
    assert!(cli::parse(&args, &mut u).is_err(), "{argv:?} parsed");
    u.message
}

/// Upstream: `flag_deps_test.zig:8  test "flag deps: --cfg-batched and --cfg-force-guided need a gamma switch"`.
#[test]
fn flag_deps_cfg_batched_and_cfg_force_guided_need_a_gamma_switch() {
    for flag in ["--cfg-batched", "--cfg-force-guided"] {
        assert_eq!(
            parse_err(&["m", flag]),
            "--cfg-batched and --cfg-force-guided need --cfg-gamma or --cfg-allow-request-gamma"
        );
        assert_eq!(
            parse_err(&["m", flag, "--cfg-gamma", "0"]),
            "--cfg-batched and --cfg-force-guided need --cfg-gamma or --cfg-allow-request-gamma"
        );
    }
    let gamma = parse_ok(&[
        "m",
        "--cfg-batched",
        "--cfg-force-guided",
        "--cfg-gamma",
        "1.5",
    ]);
    assert!(gamma.cfg.batched && gamma.cfg.force_guided);
    assert_eq!(gamma.cfg.gamma, 1.5);
    let requested = parse_ok(&["m", "--cfg-force-guided", "--cfg-allow-request-gamma"]);
    assert!(requested.cfg.force_guided && requested.cfg.request_gamma);
    let alone = parse_ok(&["m", "--cfg-allow-request-gamma"]);
    assert!(alone.cfg.request_gamma);
}

/// Upstream: `flag_deps_test.zig:28  test "flag deps: flags the build does not serve are refused with the Python engine's pointer"`.
#[test]
fn flag_deps_flags_the_build_does_not_serve_are_refused_with_the_python_engines_pointer() {
    let pointer = "is not served by the native engine yet; the Python engine 0.6.6 serves it: python -m pip install git+https://github.com/ashhart/TensorFold.git@v0.6.6";
    let gated = "is not served by the native engine; the Python engine 0.6.6 serves it: python -m pip install git+https://github.com/ashhart/TensorFold.git@v0.6.6";
    assert_eq!(
        parse_err(&["m", "--vision-offload"]),
        format!("--vision-offload {pointer}")
    );
    assert_eq!(
        parse_err(&["m", "--kv-dtype", "int8"]),
        format!("--kv-dtype {pointer}")
    );
    assert_eq!(
        parse_err(&["m", "--no-prefill-fp8"]),
        format!("--no-prefill-fp8 {pointer}")
    );
    let macos = cfg!(target_os = "macos");
    let native = if macos { "mlx" } else { "cuda" };
    let other = if macos { "cuda" } else { "mlx" };
    assert_eq!(
        parse_err(&["m", "--backend", other]),
        format!("--backend {other} {gated}")
    );
    assert_eq!(parse_ok(&["m", "--backend", "auto"]).backend, "auto");
    assert_eq!(parse_ok(&["m", "--backend", native]).backend, native);
}

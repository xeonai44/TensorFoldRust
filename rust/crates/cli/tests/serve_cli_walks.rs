//! Remaining host-only serve CLI walks not mirrored in `tensorfold-server`'s
//! `cli.rs` tests: `--compact-at` replacement, request-effort discovery,
//! `--handover`'s disk-cache pairing and daily budget, and `--unix-socket`'s
//! TCP-flag and Windows refusals.
//!
//! Upstream walks live in `zig/src/server/compact_at_cli_test.zig`,
//! `effort_cli_audit_test.zig`, `handover_cli_test.zig` and
//! `unix_socket_cli_test.zig`; each calls the public
//! `tensorfold_server::cli` host surface (`parse`, `capabilities`) and
//! `tensorfold_server::handover::platform` without a model, driver or network.

use tensorfold_server::cli::{self, Engines, capabilities};
use tensorfold_server::cli_args::{Args, Usage};
use tensorfold_server::fields::EFFORTS;
use tensorfold_server::handover;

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

fn capabilities_text() -> String {
    let mut output = String::new();
    capabilities(
        &mut output,
        &Engines {
            version: "test",
            ..Engines::default()
        },
    )
    .unwrap();
    output
}

/// Upstream: `compact_at_cli_test.zig:5  test "--compact-at: a later occurrence
/// replaces an earlier one in full"`.
#[test]
fn compact_at_a_later_occurrence_replaces_an_earlier_one_in_full() {
    let fraction_last = parse_ok(&["m", "--compact-at", "auto", "--compact-at=0.5"]);
    assert!(!fraction_last.compact_auto);
    assert_eq!(fraction_last.compact_fraction, Some(0.5));
    let auto_last = parse_ok(&["m", "--compact-at=0.5", "--compact-at", "auto"]);
    assert!(auto_last.compact_auto);
    assert_eq!(auto_last.compact_fraction, None);
    let auto = parse_ok(&["m", "--compact-at", "auto"]);
    assert!(auto.compact_auto && auto.compact_fraction.is_none());
    let fraction = parse_ok(&["m", "--compact-at", "0.25"]);
    assert!(!fraction.compact_auto);
    assert_eq!(fraction.compact_fraction, Some(0.25));
    assert_eq!(
        parse_err(&["m", "--compact-at", "1.5"]),
        "argument --compact-at: expected auto or a fraction in (0, 1]: '1.5'"
    );
}

/// Upstream: `effort_cli_audit_test.zig:6  test "capability audit: effort
/// defaults and CLI discovery use every active request effort"`.
#[test]
fn capability_audit_effort_defaults_and_cli_discovery_use_every_active_request_effort() {
    let output = capabilities_text();
    let document: serde_json::Value = serde_json::from_str(&output).expect("capabilities JSON");
    let names = document["serve"]["flags"]["--reasoning-effort"]["values"]
        .as_array()
        .expect("--reasoning-effort values");
    assert_eq!(names.len(), EFFORTS.len() - 1);
    for (effort, name) in EFFORTS[1..].iter().zip(names) {
        assert_eq!(name.as_str(), Some(*effort));
        let args = parse_ok(&["m", "--reasoning-effort", effort]);
        assert_eq!(args.reasoning_effort.as_deref(), Some(*effort));
    }
    parse_err(&["m", "--reasoning-effort", "none"]);
    assert!(!parse_ok(&["m", "--no-thinking"]).thinking);
}

/// Upstream: `handover_cli_test.zig:5  test "--handover: needs the disk cache,
/// default off, advertised"`.
#[test]
fn handover_needs_the_disk_cache_default_off_advertised() {
    let off = parse_ok(&["m", "--prompt-cache-disk=cache"]);
    assert!(!off.handover && off.learn_conversations);
    let on = parse_ok(&["m", "--handover", "--prompt-cache-disk=cache"]);
    assert!(on.handover && on.learn_conversations);
    let legacy = parse_ok(&["m", "--learn-conversations", "--handover"]);
    assert!(legacy.handover && legacy.learn_conversations);
    let message = parse_err(&["m", "--handover"]);
    assert!(message.contains("--handover"), "{message}");
    assert!(message.contains("--prompt-cache-disk"), "{message}");
    let output = capabilities_text();
    assert!(output.contains("\"--handover\": {}"), "{output}");
}

/// Upstream: `handover_cli_test.zig:24  test "--handover: Windows refuses it at
/// startup by name, as the page disk tier is refused there"` (skipped off
/// Windows upstream, so gated to Windows here).
#[cfg(windows)]
#[test]
fn handover_windows_refuses_it_at_startup_by_name_as_the_page_disk_tier_is_refused_there() {
    assert!(handover::platform().is_err());
}

/// Upstream: `handover_cli_test.zig:29  test "--handover: POSIX hosts keep
/// it"` (skipped on Windows upstream, so gated to non-Windows here).
#[cfg(not(windows))]
#[test]
fn handover_posix_hosts_keep_it() {
    assert!(handover::platform().is_ok());
}

/// Upstream: `handover_cli_test.zig:34  test "--handover: learn daily budget
/// parses independently in either flag order"`.
#[test]
fn handover_learn_daily_budget_parses_independently_in_either_flag_order() {
    for argv in [
        &[
            "m",
            "--prompt-cache-disk=cache",
            "--handover",
            "--learn-daily-gib",
            "2.5",
        ][..],
        &[
            "m",
            "--prompt-cache-disk=cache",
            "--learn-daily-gib",
            "2.5",
            "--handover",
        ][..],
    ] {
        let got = parse_ok(argv);
        assert!(got.handover);
        assert_eq!(got.learn_daily_gib, 2.5);
    }
}

/// Upstream: `unix_socket_cli_test.zig:6  test "--unix-socket is refused with
/// --host or --port, and on Windows"`.
#[test]
fn unix_socket_is_refused_with_host_or_port_and_on_windows() {
    if cfg!(windows) {
        assert_eq!(
            parse_err(&["m", "--unix-socket", "s.sock"]),
            "argument --unix-socket: not served on Windows"
        );
        return;
    }
    assert_eq!(
        parse_ok(&["m", "--unix-socket", "/tmp/s.sock"])
            .unix_socket
            .as_deref(),
        Some("/tmp/s.sock")
    );
    assert_eq!(parse_ok(&["m"]).unix_socket, None);
    assert_eq!(
        parse_err(&["m", "--unix-socket", "s.sock", "--host", "localhost"]),
        "argument --unix-socket: not allowed with --host"
    );
    assert_eq!(
        parse_err(&["m", "--port=8080", "--unix-socket=s.sock"]),
        "argument --unix-socket: not allowed with --port"
    );
}

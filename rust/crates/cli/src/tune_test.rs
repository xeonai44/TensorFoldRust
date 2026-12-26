//! Host tests for `tensorfold tune` CLI argument parsing and subcommand
//! execution.
//!
//! Upstream: `zig/src/cli/tune_test.zig` (136 lines).

use super::*;
use std::collections::HashMap;
use tensorfold_core::tune_profile::{Override, Profile};

fn sample_profile(exact_verified: bool, overrides: Vec<Override>) -> Profile {
    Profile {
        schema_version: tune_profile::CURRENT_SCHEMA_VERSION,
        device_fingerprint: "sm120-gpu0".into(),
        checkpoint_id: "qwen-27b".into(),
        binary_version: "1.4.0".into(),
        baseline_logit_sha256:
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
        exact_verified,
        overrides,
        median_gain_pct: 6.5,
        measured_at_utc: "2026-12-06T12:00:00Z".into(),
    }
}

/// Upstream: `tune_test.zig:29  test "tune parseArgs handles valid commands and rejects invalid combinations"`.
#[test]
fn tune_parse_args_handles_valid_commands_and_rejects_invalid_combinations() {
    assert!(parse_args(&[]).is_none());
    assert_eq!(parse_args(&["--help"]).unwrap().action, Action::Help);
    assert_eq!(parse_args(&["-h"]).unwrap().action, Action::Help);
    assert!(parse_args(&["--help", "--json"]).is_none());

    let cat = parse_args(&["--catalog", "--backend", "cuda", "--json"]).unwrap();
    assert_eq!(cat.action, Action::Catalog);
    assert_eq!(cat.backend, BackendScope::Cuda);
    assert!(cat.json);
    assert!(!cat.include_order_affecting);

    let show = parse_args(&[
        "--show",
        "--device",
        "fp1",
        "--checkpoint",
        "ckpt1",
        "--json",
    ])
    .unwrap();
    assert_eq!(show.action, Action::Show);
    assert_eq!(show.device.as_deref(), Some("fp1"));
    assert_eq!(show.checkpoint.as_deref(), Some("ckpt1"));
    assert!(show.json);

    let reset = parse_args(&["--reset", "--device", "fp1"]).unwrap();
    assert_eq!(reset.action, Action::Reset);
    assert_eq!(reset.device.as_deref(), Some("fp1"));
    assert!(reset.checkpoint.is_none());

    let verify = parse_args(&["--verify-profile", "/tmp/p.json"]).unwrap();
    assert_eq!(verify.action, Action::VerifyProfile);
    assert_eq!(verify.verify_path.as_deref(), Some("/tmp/p.json"));

    assert!(parse_args(&["--catalog", "--show"]).is_none());
    assert!(parse_args(&["--catalog", "--backend", "vulkan"]).is_none());
    assert!(parse_args(&["--reset", "--checkpoint", "only-ckpt"]).is_none());
    assert!(parse_args(&["--verify-profile"]).is_none());
    assert!(parse_args(&["--unknown"]).is_none());
}

/// Upstream: `tune_test.zig:57  test "tune --catalog lists order-preserving knobs in text and json modes"`.
#[test]
fn tune_catalog_lists_order_preserving_knobs_in_text_and_json_modes() {
    let env: HashMap<String, String> = HashMap::new();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let rc = run(&mut out, &mut err, Some(&env), &["--catalog", "--json"]).unwrap();
    assert_eq!(rc, 0);
    assert!(err.is_empty());
    let parsed: serde_json::Value = serde_json::from_slice(&out).unwrap();
    let arr = parsed["knobs"].as_array().unwrap();
    assert!(!arr.is_empty());
    for item in arr {
        assert_eq!(item["exactness"], "order_preserving");
    }
    out.clear();
    err.clear();
    let rc = run(&mut out, &mut err, Some(&env), &["--catalog"]).unwrap();
    assert_eq!(rc, 0);
    let text = String::from_utf8(out).unwrap();
    assert!(text.lines().all(|l| l.contains("\torder_preserving\t")));
}

/// Upstream: `tune_test.zig:77  test "tune --show, --verify-profile, and --reset round-trip against temporary HOME"`.
#[test]
fn tune_show_verify_profile_and_reset_round_trip_against_temporary_home() {
    let dir = std::env::temp_dir().join(format!(
        "tf-tune-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let home = dir.to_string_lossy().into_owned();
    let overrides = vec![Override::new("TF_CUDA_SCHED", "spin")];
    tune_profile::save(&home, &sample_profile(true, overrides.clone())).unwrap();
    let mut env: HashMap<String, String> = HashMap::new();
    env.insert("HOME".into(), home.clone());

    let mut out = Vec::new();
    let mut err = Vec::new();
    let show_rc = run(
        &mut out,
        &mut err,
        Some(&env),
        &[
            "--show",
            "--device",
            "sm120-gpu0",
            "--checkpoint",
            "qwen-27b",
            "--json",
        ],
    )
    .unwrap();
    assert_eq!(show_rc, 0);
    assert!(String::from_utf8_lossy(&out).contains("TF_CUDA_SCHED"));

    let ppath = tune_profile::profile_path(
        &home,
        "sm120-gpu0",
        "qwen-27b",
    )
    .unwrap();
    out.clear();
    err.clear();
    let ver_ok = run(
        &mut out,
        &mut err,
        Some(&env),
        &["--verify-profile", ppath.to_str().unwrap()],
    )
    .unwrap();
    assert_eq!(ver_ok, 0);

    let bad_path = dir.join("non_exact.json");
    tune_profile::save_at_path(&bad_path, &sample_profile(false, overrides.clone())).unwrap();
    out.clear();
    err.clear();
    let ver_bad = run(
        &mut out,
        &mut err,
        Some(&env),
        &["--verify-profile", bad_path.to_str().unwrap()],
    )
    .unwrap();
    assert_eq!(ver_bad, 1);
    assert!(String::from_utf8_lossy(&err).contains("NotExactVerified"));

    out.clear();
    err.clear();
    let bad_seg = run(
        &mut out,
        &mut err,
        Some(&env),
        &[
            "--show",
            "--device",
            "../escape",
            "--checkpoint",
            "qwen-27b",
        ],
    )
    .unwrap();
    assert_eq!(bad_seg, 2);

    out.clear();
    err.clear();
    let reset_rc = run(
        &mut out,
        &mut err,
        Some(&env),
        &[
            "--reset",
            "--device",
            "sm120-gpu0",
            "--checkpoint",
            "qwen-27b",
        ],
    )
    .unwrap();
    assert_eq!(reset_rc, 0);
    assert!(String::from_utf8_lossy(&out).contains("removed"));

    out.clear();
    err.clear();
    let after_rc = run(
        &mut out,
        &mut err,
        Some(&env),
        &[
            "--show",
            "--device",
            "sm120-gpu0",
            "--checkpoint",
            "qwen-27b",
        ],
    )
    .unwrap();
    assert_eq!(after_rc, 1);
    let _ = std::fs::remove_dir_all(&dir);
}

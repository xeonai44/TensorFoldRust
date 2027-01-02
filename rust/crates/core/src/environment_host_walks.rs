//! Host walks of the environment registry's refusals, precedence and kept
//! forms, mirroring the unported `platform/environment*_test.zig` suites.
//!
//! Labelled adaptations:
//! - Upstream's `anytype` environment becomes a `ReadEnvironment` fixture
//!   with the same `get` rules.
//! - `refusal`/`describe` return owned `String`s instead of an arena slice,
//!   and no allocator argument is passed.
//! - Zig's `u1` draft-head value becomes `u64` (the port's `Plain` has no
//!   one-bit integer); all values are still pinned to 0 or 1.
//! - All fixtures are injected; no process environment is read or mutated.

use crate::environment::{self, Error, Kind, Rule, Scope, is_real, rule, rules};
use crate::environment_flags::Flags;
use crate::environment_read::{
    ReadEnvironment, check_scope, describe, device, parallel, parse, path, range, refusal, value,
};
use crate::environment_valid_cases::VALID;

fn all_flags() -> Flags {
    Flags {
        cuda: true,
        metal: true,
        xpu: true,
        slide: true,
        hooks: true,
        dsv41: true,
        gemma4: true,
        drama3: true,
        glm: true,
        flashnext: true,
        nemotron: true,
        minimax_m3: true,
        chat: true,
        hub: true,
        ..Flags::default()
    }
}

/// `environment_test.zig:8 Env`: one setting's text, with the carveout on
/// while a carveout sub-row is asked, and the daemon as source for those.
struct Env {
    name: &'static str,
    raw: Option<&'static str>,
}

impl ReadEnvironment for Env {
    fn get(&self, name: &str) -> Option<String> {
        if name == self.name {
            return self.raw.map(str::to_string);
        }
        if name == "TF_CUDA_CARVEOUT" {
            return Some("1".into());
        }
        if name == "TF_CUDA_CARVEOUT_SOURCE" && self.name.starts_with("TF_CUDA_CARVEOUT_") {
            return Some("daemon".into());
        }
        None
    }
}

/// Mirrors `environment_test.zig:18` "environment: every strict reader refuses
/// bad text before opening a model, naming value and accepted forms".
#[test]
fn every_strict_reader_refuses_bad_text_naming_value_and_accepted_forms() {
    let all = all_flags();
    for r in rules() {
        assert_eq!(parse(r.name, None), Ok(None), "{}", r.name);
        if r.word_fallback.is_some() {
            continue;
        }
        let bad: &[&str] = if r.kind == Kind::Path {
            &["key\nfile", "key\x1b[2Kfile", "\u{7f}"]
        } else if r.kind == Kind::Names {
            &["a,b,c", ",", "1\nwrong"]
        } else if is_real(r.kind) {
            &["typo", "nan", "-inf", "1\nwrong"]
        } else {
            &["typo", "-1", "18446744073709551616", "1\nwrong"]
        };
        for &raw in bad {
            assert_eq!(parse(r.name, Some(raw)), Err(Error), "{}={raw:?}", r.name);
            let why = refusal(
                &Env {
                    name: r.name,
                    raw: Some(raw),
                },
                all,
            )
            .unwrap_or_else(|| panic!("{}={raw:?} not refused", r.name));
            assert!(why.contains(r.name), "{why}");
            assert!(why.contains(r.forms), "{why}");
            if raw.chars().all(|ch| ch as u32 >= 0x20 && ch != '\u{7f}') {
                assert!(why.contains(raw), "{why}");
            }
            assert!(why.bytes().all(|b| (0x20..=0x7e).contains(&b)), "{why:?}");
        }
        assert_eq!(
            refusal(
                &Env {
                    name: r.name,
                    raw: None
                },
                all
            ),
            None
        );
    }
}

/// `environment_test.zig:38 CarveEnv`.
struct CarveEnv {
    name: &'static str,
    raw: Option<&'static str>,
    carveout: &'static str,
    source: Option<&'static str>,
}

impl ReadEnvironment for CarveEnv {
    fn get(&self, name: &str) -> Option<String> {
        if name == self.name {
            return self.raw.map(str::to_string);
        }
        if name == "TF_CUDA_CARVEOUT" {
            return Some(self.carveout.into());
        }
        if name == "TF_CUDA_CARVEOUT_SOURCE" {
            return self.source.map(str::to_string);
        }
        None
    }
}

/// Mirrors `environment_test.zig:54` "environment: the daemon's settings are
/// skipped while the carveout is off or the card is the source, and refused
/// by name otherwise".
#[test]
fn daemon_settings_are_skipped_while_carveout_is_off_or_card_is_source() {
    let all = all_flags();
    let names = [
        "TF_CUDA_CARVEOUT_SOURCE",
        "TF_CUDA_CARVEOUT_SOCKET",
        "TF_CUDA_CARVEOUT_KEY",
        "TF_CUDA_CARVEOUT_KEY_FILE",
    ];
    for name in names {
        let off = refusal(
            &CarveEnv {
                name,
                raw: Some("typo\x1b"),
                carveout: "0",
                source: Some("daemon"),
            },
            all,
        );
        assert_eq!(off, None, "{name}");
        let why = refusal(
            &CarveEnv {
                name,
                raw: Some("typo\x1b"),
                carveout: "1",
                source: Some("daemon"),
            },
            all,
        )
        .unwrap_or_else(|| panic!("{name} not refused"));
        assert!(why.contains(name), "{why}");
        let card = refusal(
            &CarveEnv {
                name,
                raw: Some("typo\x1b"),
                carveout: "1",
                source: None,
            },
            all,
        );
        if name == "TF_CUDA_CARVEOUT_SOURCE" {
            assert!(card.is_some(), "{name}");
        } else {
            assert_eq!(card, None, "{name}");
        }
    }
}

/// Mirrors `environment_test.zig:75` "environment: the DRM card's setting is
/// read only when the carveout is on and the card is its source".
#[test]
fn drm_card_setting_is_read_only_under_carveout_from_card() {
    let all = all_flags();
    let bad = CarveEnv {
        name: "TF_DRM_CARD",
        raw: Some("card\x1b"),
        carveout: "0",
        source: None,
    };
    assert_eq!(refusal(&bad, all), None);
    let lent = CarveEnv {
        name: "TF_DRM_CARD",
        raw: Some("card\x1b"),
        carveout: "1",
        source: Some("daemon"),
    };
    assert_eq!(refusal(&lent, all), None);
    for source in [None, Some("drm")] {
        let card = CarveEnv {
            name: "TF_DRM_CARD",
            raw: Some("card\x1b"),
            carveout: "1",
            source,
        };
        let why = refusal(&card, all).unwrap_or_else(|| panic!("{source:?} not refused"));
        assert!(why.contains("TF_DRM_CARD"), "{why}");
    }
}

/// Mirrors `environment_test.zig:91` "environment: valid forms remain raw
/// numbers before existing consumer clamps and defaults".
#[test]
fn valid_forms_remain_raw_numbers_before_consumer_clamps_and_defaults() {
    let all = all_flags();
    for c in &VALID {
        assert_eq!(parse(c.name, Some(c.raw)), Ok(Some(c.n)), "{c:?}");
        assert_eq!(
            refusal(
                &Env {
                    name: c.name,
                    raw: Some(c.raw)
                },
                all
            ),
            None,
            "{c:?}"
        );
    }
    for r in rules() {
        for raw in ["", " ", "\t \n"] {
            if r.blank_default && (!r.empty_default_only || raw.is_empty()) {
                assert_eq!(parse(r.name, Some(raw)), Ok(None), "{}={raw:?}", r.name);
            } else {
                assert_eq!(parse(r.name, Some(raw)), Err(Error), "{}={raw:?}", r.name);
            }
        }
        // own scope tests: deepseek_v41/env_validate_test.zig,
        // glm/cuda_env_test.zig, environment_flashnext_test.zig
        if matches!(r.scope, Scope::Dsv41 | Scope::Glm | Scope::Flashnext) {
            continue;
        }
        assert!(
            VALID.iter().any(|c| c.name == r.name),
            "{} has no valid case",
            r.name
        );
    }
}

/// Mirrors `environment_test.zig:111` "environment: range, enum, whitespace
/// and native prompt geometry refusals are explicit".
#[test]
fn range_enum_whitespace_and_prompt_geometry_refusals_are_explicit() {
    let cases: &[(&str, &str)] = &[
        ("TENSORFOLD_MAX_PDF_PAGES", "0"),
        ("TENSORFOLD_PRESSURE_CACHE_PERCENT", "101"),
        ("TENSORFOLD_PREFIX_WAIT_MS", "+1"),
        ("TENSORFOLD_RESTORE_PREFETCH", "+1"),
        ("TF_CUDA_SEGMENTS", "0"),
        ("TF_CUDA_SEGMENTS", "5"),
        ("TF_CUDA_CARVEOUT", "true"),
        ("TF_CUDA_CARVEOUT", "01"),
        ("TF_CUDA_CARVEOUT_SOURCE", "1"),
        ("TF_CUDA_CARVEOUT_SOURCE", "drm "),
        ("TF_CUDA_CARVEOUT_MIB", "0"),
        ("TF_CUDA_CARVEOUT_MIB", "18446744073709551615"),
        ("TF_ROCE_GID_INDEX", "2147483648"),
        ("TF_PROMPT_ROWS", "16"),
        ("TF_PROMPT_ROWS", "129"),
        ("TF_PROMPT_ROWS", "2064"),
        ("TF_PROMPT_ROWS", " 512"),
        ("XPU_A8_BITS", "04"),
        ("XPU_A8_BITS", "16"),
        ("XPU_TP", "0"),
        ("XPU_TP", "3"),
        ("XPU_TP", " 4"),
        ("XPU_CTX", "0"),
        ("XPU_CTX", "262145"),
        ("XPU_CHUNK", "0"),
        ("XPU_CHUNK", "2049"),
        ("XPU_CHUNK_SOLO", "0"),
        ("XPU_CHUNK_SOLO", "2049"),
        ("XPU_MTP_DEPTH", "0"),
        ("XPU_MTP_DEPTH", "16"),
        ("XPU_DEVICE_ID", "0"),
        ("XPU_DEVICE_ID", "0xzz"),
        ("TF_SLIDE_POCKET_KEY", "AUTO"),
        ("TF_DRAMA_PREFILL_ROWS", "4096x"),
        ("TF_DRAMA_REFERENCE_CACHE", "4294967296"),
        ("TF_DSPINE_WINDOW", "0"),
        ("TF_DSPINE_WINDOW", "15"),
        ("TF_DSPINE_WINDOW", "8193"),
        ("TF_QWEN_KV_PAGE_TEST", "2147483648"),
        ("TF_QWEN_KV_PAGE_TEST", "0"),
        ("TF_Q27_GEMM", "wide"),
        ("TF_Q27_GEMM", "NARROW"),
        ("TF_Q27_TAIL", "on"),
        ("TF_Q27_TAIL", "OFF"),
        ("TF_Q27_POCKET_OFF", "no\ncontrol"),
        ("TF_QWEN_KEEP_LATE", "2"),
        ("TF_TIMING", "2"),
        ("TF_NO_TREES", "true"),
        ("TF_GEMMA4_ARGMAX_GRAPH", "2"),
        ("TF_GEMMA4_ARGMAX_GRAPH", "on"),
        ("TF_Q35_GROUP_PROJ", "2"),
        ("TF_Q35_GROUP_PROJ", "on"),
        ("TF_QMMF_HALF_BN", "2"),
        ("TF_QMMF_HALF_BN", "on"),
        ("TF_MINIMAX_GRAPHS", "2"),
        ("TF_MINIMAX_GRAPHS", "on"),
        ("TF_MTP_TREES", "yes"),
        ("TF_MTP_BATCH", "off"),
        ("TF_QWEN_POOL_LOG", "true"),
        ("TF_COST_KEY_TRACE", "on"),
        ("TF_QWEN_GRAPH_STATS", "on"),
        ("TF_QWEN_DRAFT_FULL_HEAD", "on"),
        ("TF_ROCE_HCA", "rocep1s0f0,roceP2p1s0f0,rocep1s0f1"),
        ("GLM_POOL_TOKENS", "0"),
        ("GLM_POOL_TOKENS", "1023"),
        ("GLM_POOL_TOKENS", "4294967232"),
        ("GLM_POOL_TOKENS", "2k"),
        ("GLM_POOL_TOKENS", "+2000000"),
        ("GLM_POOL_TOKENS", "-1"),
        ("GLM_POOL_TOKENS", "1e6"),
        ("GLM_POOL_TOKENS", "lots"),
        ("TF_MTP_BITS", "8"),
    ];
    for &(name, raw) in cases {
        assert_eq!(parse(name, Some(raw)), Err(Error), "{name}={raw:?}");
    }
    assert_eq!(parse("TF_CUDA_DEVICE", Some("   ")), Ok(None));
    assert_eq!(parse("TF_Q27_COPY_ROWS", Some("+0")), Ok(Some(0)));
}

/// Mirrors `environment_test.zig:153` "environment: a path setting keeps its
/// text exactly, reads blank as unset and refuses control characters".
#[test]
fn path_setting_keeps_text_reads_blank_as_unset_and_hides_secrets() {
    let all = all_flags();
    let name = "TENSORFOLD_TOOL_ID_KEY_FILE";
    assert_eq!(path(name, Some("relative/k ey")), Ok(Some("relative/k ey")));
    assert_eq!(path(name, Some(" /lead space")), Ok(Some(" /lead space")));
    for raw in [None, Some(""), Some(" \t")] {
        assert_eq!(path(name, raw), Ok(None));
    }
    for raw in ["/k\n", "/k\0", "\t/k"] {
        assert_eq!(path(name, Some(raw)), Err(Error), "{raw:?}");
    }
    // a key pasted into the setting by mistake: the refusal names the setting
    // and never shows its text
    let pasted = "0123456789abcdefPASTEDKEY0123456789abcdef\x1b";
    let said = describe(name, pasted);
    assert!(!said.contains("PASTEDKEY"), "{said}");
    assert!(said.starts_with(&format!("{name}: expected ")), "{said}");
    let refused = refusal(
        &Env {
            name,
            raw: Some(pasted),
        },
        all,
    )
    .expect("refused");
    assert!(!refused.contains("PASTEDKEY"), "{refused}");
    // the daemon's key row holds the secret itself: the same refusal, with
    // the carveout on and the daemon as the source
    let secret = refusal(
        &CarveEnv {
            name: "TF_CUDA_CARVEOUT_KEY",
            raw: Some(pasted),
            carveout: "1",
            source: Some("daemon"),
        },
        all,
    )
    .expect("refused");
    assert!(!secret.contains("PASTEDKEY"), "{secret}");
    assert!(secret.contains("TF_CUDA_CARVEOUT_KEY"), "{secret}");
}

/// Mirrors `environment_test.zig:172` "environment: explicit flags and
/// disabled features retain their old precedence".
#[test]
fn explicit_flags_and_disabled_features_retain_old_precedence() {
    assert_eq!(device(Some(7), Some("bad")), Ok(7));
    assert_eq!(device(None, Some(" 3 ")), Ok(3));
    assert_eq!(device(None, None), Ok(0));
    assert_eq!(device(None, Some("")), Ok(0));
    let mut f = all_flags();
    f.device = Some(3);
    assert_eq!(
        refusal(
            &Env {
                name: "TF_CUDA_DEVICE",
                raw: Some("bad")
            },
            f
        ),
        None
    );
    f.segments = Some(2);
    assert_eq!(
        refusal(
            &Env {
                name: "TF_CUDA_SEGMENTS",
                raw: Some("bad")
            },
            f
        ),
        None
    );
    assert_eq!(
        refusal(
            &Env {
                name: "TF_CUDA_DEVICE",
                raw: Some("bad")
            },
            Flags::default()
        ),
        None
    );
    assert_eq!(
        refusal(
            &Env {
                name: "TF_SLIDE_FORGET_FAIL",
                raw: Some("bad")
            },
            Flags::default()
        ),
        None
    );
}

/// `environment_test.zig:183 Inactive`.
struct Inactive;

impl ReadEnvironment for Inactive {
    fn get(&self, name: &str) -> Option<String> {
        match name {
            "TF_CUDA_CARVEOUT" => Some("0".into()),
            "TF_CUDA_CARVEOUT_MIB" => Some("bad-size".into()),
            "TF_NO_TREES" => Some(String::new()),
            "TF_DRAFT_NODES" => Some("bad-nodes".into()),
            _ => None,
        }
    }
}

/// Mirrors `environment_test.zig:196` "environment: inactive carveout size and
/// disabled trees are still ignored".
#[test]
fn inactive_carveout_size_and_disabled_trees_are_ignored() {
    assert_eq!(refusal(&Inactive, all_flags()), None);
    let mut enabled = all_flags();
    enabled.carveout = true;
    let why = refusal(&Inactive, enabled).expect("refused");
    assert!(why.contains("TF_CUDA_CARVEOUT_MIB=\"bad-size\""), "{why}");
}

/// Mirrors `environment_test.zig:205` "environment: video refusal describes
/// the token budget without advertising a storage maximum".
#[test]
fn video_refusal_describes_token_budget_without_storage_maximum() {
    let why = describe("TENSORFOLD_VIDEO_TOKENS", "bad-value");
    assert_eq!(
        why,
        "TENSORFOLD_VIDEO_TOKENS=\"bad-value\": expected a nonnegative whole video-token budget (default 16384; unsigned 64-bit count)"
    );
    assert!(!why.contains("18446744073709551615"), "{why}");
}

/// Mirrors `environment_test.zig:215` "environment: word switches take 0 and 1
/// and the word forms in any case; exact switches refuse words".
#[test]
fn word_switches_take_forms_and_exact_switches_refuse_words() {
    for raw in ["0", "false", "OFF", "No"] {
        assert_eq!(
            value::<bool>("TF_DSV41_LOOKUP_PLAN", Some(raw), true),
            Ok(false),
            "{raw}"
        );
    }
    // MHC_DEFER and COEF_LATE read "no" as on before, so it is refused there
    // rather than read as off
    for raw in ["no", "NO", "No"] {
        assert_eq!(parse("TF_DSV41_MHC_DEFER", Some(raw)), Err(Error));
        assert_eq!(parse("TF_DSV41_COEF_LATE", Some(raw)), Err(Error));
    }
    for raw in ["1", "TRUE", "on", "Yes"] {
        assert_eq!(
            value::<bool>("TF_DSV41_COEF_LATE", Some(raw), false),
            Ok(true),
            "{raw}"
        );
    }
    assert_eq!(value::<bool>("TF_DSV41_GRAPHS", None, true), Ok(true));
    assert_eq!(value::<bool>("TF_DSV41_GRAPHS", Some(" "), true), Ok(true));
    for raw in ["2", "00", "truee", "0 trailing"] {
        assert_eq!(parse("TF_DSV41_COEF_LATE", Some(raw)), Err(Error), "{raw}");
    }
    assert_eq!(
        value::<bool>("TF_DSV41_MHC_DEFER", Some("\ton "), false),
        Ok(true)
    );
    // main read these as on for any text but "0", so a word form must be
    // refused, never read the other way
    for raw in ["true", "on", "yes", "false", "off", "no", " 1", "2"] {
        for name in [
            "TF_DSV41_GM_V3",
            "TF_DSV41_DRAFTS",
            "TF_DSV41_SAMPLING",
            "TF_DSV41_COPY_DRAFTER",
        ] {
            assert_eq!(parse(name, Some(raw)), Err(Error), "{name}={raw}");
        }
    }
    assert_eq!(parse("TF_DSV41_KV_SPLIT", Some("true")), Err(Error));
}

/// Mirrors `environment_test.zig:237` "environment: the keep-others switch is
/// exact 0 or 1, checked when the CUDA backend starts".
#[test]
fn keep_others_switch_is_exact_and_checked_on_cuda_start() {
    let name = "TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS";
    for raw in ["true", "on", "yes", "01", " 1", "1 ", "2"] {
        assert_eq!(parse(name, Some(raw)), Err(Error), "{raw}");
        let why = refusal(
            &Env {
                name,
                raw: Some(raw),
            },
            Flags {
                cuda: true,
                ..Flags::default()
            },
        );
        assert!(why.is_some(), "{raw}");
        assert_eq!(
            refusal(
                &Env {
                    name,
                    raw: Some(raw)
                },
                Flags {
                    metal: true,
                    ..Flags::default()
                }
            ),
            None,
            "{raw}"
        );
    }
    assert_eq!(value::<bool>(name, None, false), Ok(false));
    assert_eq!(value::<bool>(name, Some("1"), false), Ok(true));
}

/// Mirrors `environment_test.zig:249` "environment: LFM2's and LFM3's page
/// switches are exact 0 or 1, refused by name, and unset keeps pages on".
#[test]
fn lfm_page_switches_are_exact_and_unset_keeps_pages_on() {
    for name in ["TENSORFOLD_LFM2_KV_PAGES", "TENSORFOLD_LFM3_KV_PAGES"] {
        for raw in ["off", "false", "no", "on", "2", " 0"] {
            assert_eq!(
                value::<bool>(name, Some(raw), true),
                Err(Error),
                "{name}={raw}"
            );
            let why = refusal(
                &Env {
                    name,
                    raw: Some(raw),
                },
                Flags {
                    cuda: true,
                    ..Flags::default()
                },
            )
            .unwrap_or_else(|| panic!("{name}={raw} not refused"));
            assert!(why.contains(name), "{why}");
        }
        assert_eq!(value::<bool>(name, None, true), Ok(true));
        assert_eq!(value::<bool>(name, Some("1"), true), Ok(true));
        assert_eq!(value::<bool>(name, Some("0"), true), Ok(false));
    }
}

/// Mirrors `environment_test.zig:263` "environment: real settings are finite,
/// keep their lower bound and optional cap, and read as floats".
#[test]
fn real_settings_are_finite_bounded_and_read_as_floats() {
    assert_eq!(
        value::<f64>("TF_DSV41_GRAPH_FLOOR_GIB", Some("3.25"), 0.0),
        Ok(3.25)
    );
    assert_eq!(
        value::<f64>("TF_DSV41_GRAPH_FLOOR_GIB", Some("0"), 1.0),
        Ok(0.0)
    );
    assert_eq!(value::<f64>("TF_DSV41_FLOOR_HARD_GIB", None, 4.0), Ok(4.0));
    assert_eq!(
        value::<f64>("TF_DSV41_FLOOR_HARD_GIB", Some(" 4"), 1.0),
        Ok(4.0)
    );
    assert_eq!(
        value::<f64>("TF_DSV41_FLOOR_GIB", Some(" 6.5 "), 5.0),
        Ok(6.5)
    );
    assert_eq!(
        value::<f64>("TF_DSV41_PREFILL_SHARE", Some("1"), 0.5),
        Ok(1.0)
    );
    assert_eq!(
        value::<f64>("TF_DSV41_EXPERT_TOPP", Some("-2.5"), 0.0),
        Ok(-2.5)
    );
    let bad: &[(&str, &str)] = &[
        ("TF_DSV41_GRAPH_FLOOR_GIB", "-1"),
        ("TF_DSV41_GRAPH_FLOOR_GIB", "1e999"),
        ("TF_DSV41_FLOOR_HARD_GIB", "0"),
        ("TF_DSV41_FLOOR_HARD_GIB", "-1"),
        ("TF_DSV41_PREFILL_SHARE", "1.1"),
        ("TF_DSV41_EXPERT_TOPP", "nan"),
        ("TF_DSV41_EXPERT_TOPP", "-inf"),
        ("TF_DSV41_FLOOR_GIB", "4 GiB"),
    ];
    for &(name, raw) in bad {
        assert_eq!(parse(name, Some(raw)), Err(Error), "{name}={raw}");
    }
}

/// Mirrors `environment_test.zig:279` "environment: ranges, word lists and
/// whole-number bounds refuse ignored tails and values outside them".
#[test]
fn ranges_word_lists_and_bounds_refuse_tails_and_out_of_range() {
    assert_eq!(range("TF_DSV41_LAYERS", Some("2-4")), Ok(Some([2, 4])));
    assert_eq!(range("TF_DSV41_LAYERS", Some("0-0")), Ok(Some([0, 0])));
    assert_eq!(range("TF_DSV41_LAYERS", Some("")), Ok(None));
    for raw in ["2", "4-2", "1-2-3", "a-b", "-1", "0--1", "0-4294967296"] {
        assert_eq!(parse("TF_DSV41_LAYERS", Some(raw)), Err(Error), "{raw}");
    }
    assert_eq!(parse("TF_DSV41_IMAGES", Some(" native ")), Ok(Some(1)));
    assert_eq!(parse("TF_DSV41_IMAGES", Some("0")), Ok(Some(0)));
    for raw in ["Native", "1", "nativee"] {
        assert_eq!(parse("TF_DSV41_IMAGES", Some(raw)), Err(Error), "{raw}");
    }
    for &(name, raw) in &[
        ("TF_DSV41_ENGRAM_READERS", "32"),
        ("TF_DSV41_SLOTS", "16"),
        ("TF_DSV41_ROWS_CAP", "12"),
        ("TF_DSV41_CONTEXT", "9223372036854775807"),
    ] {
        assert!(parse(name, Some(raw)).unwrap().is_some(), "{name}={raw}");
    }
    for &(name, raw) in &[
        ("TF_DSV41_ENGRAM_READERS", "33"),
        ("TF_DSV41_SLOTS", "0"),
        ("TF_DSV41_SLOTS", "17"),
        ("TF_DSV41_ROWS_CAP", "9"),
        ("TF_DSV41_CONTEXT", "9223372036854775808"),
        ("TF_DSV41_PREFILL_ADAPT_MIN", "15"),
    ] {
        assert_eq!(parse(name, Some(raw)), Err(Error), "{name}={raw}");
    }
}

/// `environment_test.zig:289 Alias`.
struct Alias {
    canonical: Option<&'static str>,
    video: Option<&'static str>,
}

impl ReadEnvironment for Alias {
    fn get(&self, name: &str) -> Option<String> {
        if name == "TENSORFOLD_TOOL_GRAMMAR" {
            return self.canonical.map(str::to_string);
        }
        if name == "TF_DSV41_TOOL_GRAMMAR" {
            return Some("bad".into());
        }
        if name == "TENSORFOLD_VIDEO_TOKENS" {
            return self.video.map(str::to_string);
        }
        None
    }
}

/// Mirrors `environment_test.zig:303` "environment: a legacy alias is checked
/// only while its canonical name is unset, and a scope check stays in its
/// scope".
#[test]
fn legacy_alias_checked_only_while_canonical_unset_and_scope_stays_in_scope() {
    let a = Alias {
        canonical: None,
        video: None,
    };
    assert_eq!(check_scope(Scope::Dsv41, &a), Err(Error));
    let ok = Alias {
        canonical: Some("0"),
        video: Some("bad"),
    };
    assert_eq!(check_scope(Scope::Dsv41, &ok), Ok(()));
    let why = refusal(
        &Alias {
            canonical: None,
            video: None,
        },
        Flags {
            dsv41: true,
            ..Flags::default()
        },
    )
    .expect("refused");
    assert_eq!(
        why,
        "TF_DSV41_TOOL_GRAMMAR=\"bad\": expected 0 or 1 (ignored while TENSORFOLD_TOOL_GRAMMAR is set)"
    );
    for canonical in [Some(""), Some("0"), Some("1")] {
        assert_eq!(
            refusal(
                &Alias {
                    canonical,
                    video: None
                },
                Flags {
                    dsv41: true,
                    ..Flags::default()
                }
            ),
            None,
            "{canonical:?}"
        );
    }
    assert_eq!(
        refusal(
            &Alias {
                canonical: None,
                video: None
            },
            Flags::default()
        ),
        None
    );
}

/// Mirrors `environment_test.zig:313` "environment: the Metal Qwen and
/// slide-learning switches take their forms, read blank as unset and name a
/// refusal".
#[test]
fn metal_qwen_and_slide_switches_take_forms_and_name_refusals() {
    let all = all_flags();
    let flags = [
        "GLM_ROUND_PROF",
        "TF_Q27_MTP_GPU_PICK",
        "TF_QWEN27_MESSAGE_STARTS",
        "TF_QWEN27_SLOT_RESUME",
        "TF_QWEN27_SHARED_PREFIX",
        "TF_QWEN27_METAL_KV_PAGES",
        "TF_QWEN27_JOIN",
        "TF_QWEN27_TIED_HEAD",
        "TF_QWEN35_METAL_KV_PAGES",
        "TF_INK2_PROF",
        "TF_INKLING2_DRAFT_HEAD_Q4",
        "TF_INKLING2_BATCH_RESET",
        "GLM_DRAFT_HEAD_Q4",
        "TF_SLIDE_TAKE_OUT_CHECK",
        "TF_SLIDE_TAP_CHECK",
        "TF_INKLING2_PREFILL_CHUNKS",
        "TF_INKLING2_FEWER_LAUNCHES",
    ];
    for name in flags {
        assert_eq!(parse(name, Some("0")), Ok(Some(0)), "{name}");
        assert_eq!(parse(name, Some("1")), Ok(Some(1)), "{name}");
        for raw in ["", " ", "\t"] {
            assert_eq!(parse(name, Some(raw)), Ok(None), "{name}={raw:?}");
        }
        for raw in ["00", "false", "2", "yes"] {
            assert_eq!(parse(name, Some(raw)), Err(Error), "{name}={raw}");
            let why = refusal(
                &Env {
                    name,
                    raw: Some(raw),
                },
                all,
            )
            .unwrap_or_else(|| panic!("{name}={raw} not refused"));
            assert!(why.contains(name), "{why}");
        }
    }
    // unset and every valid value keep today's meaning: resume on unless 0,
    // pages off unless 1
    assert_eq!(value::<bool>("TF_QWEN27_SLOT_RESUME", None, true), Ok(true));
    assert_eq!(
        value::<bool>("TF_QWEN27_SLOT_RESUME", Some(""), true),
        Ok(true)
    );
    assert_eq!(
        value::<bool>("TF_QWEN27_SLOT_RESUME", Some("0"), true),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_QWEN27_METAL_KV_PAGES", None, false),
        Ok(false)
    );
    assert_eq!(value::<bool>("TF_QWEN27_JOIN", None, true), Ok(true));
    assert_eq!(value::<bool>("TF_QWEN27_JOIN", Some("0"), true), Ok(false));
    assert_eq!(value::<bool>("TF_QWEN27_TIED_HEAD", None, false), Ok(false));
    assert_eq!(
        value::<bool>("TF_QWEN27_TIED_HEAD", Some("1"), false),
        Ok(true)
    );
    assert_eq!(
        value::<bool>("TF_QWEN35_METAL_KV_PAGES", Some("1"), false),
        Ok(true)
    );
    assert_eq!(value::<bool>("TF_Q27_MTP_GPU_PICK", None, false), Ok(false));
    assert_eq!(
        value::<bool>("TF_Q27_MTP_GPU_PICK", Some("1"), false),
        Ok(true)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_PREFILL_CHUNKS", None, false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_PREFILL_CHUNKS", Some("0"), false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_PREFILL_CHUNKS", Some("1"), false),
        Ok(true)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_DRAFT_HEAD_Q4", None, false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_DRAFT_HEAD_Q4", Some(" "), false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_DRAFT_HEAD_Q4", Some("0"), false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_DRAFT_HEAD_Q4", Some("1"), false),
        Ok(true)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_BATCH_RESET", None, false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_BATCH_RESET", Some(" "), false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_BATCH_RESET", Some("0"), false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_BATCH_RESET", Some("1"), false),
        Ok(true)
    );
    assert_eq!(value::<bool>("TF_INK2_PROF", None, false), Ok(false));
    assert_eq!(value::<bool>("TF_INK2_PROF", Some(" "), false), Ok(false));
    assert_eq!(value::<bool>("TF_INK2_PROF", Some("0"), false), Ok(false));
    assert_eq!(value::<bool>("TF_INK2_PROF", Some("1"), false), Ok(true));
    assert_eq!(
        value::<bool>("TF_INKLING2_FEWER_LAUNCHES", None, false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_FEWER_LAUNCHES", Some(" "), false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_FEWER_LAUNCHES", Some("0"), false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_INKLING2_FEWER_LAUNCHES", Some("1"), false),
        Ok(true)
    );
}

/// Mirrors `environment_test.zig:342` "rank aliases name their flag and refuse
/// from their retirement release".
#[test]
fn rank_aliases_name_their_flag_and_refuse_from_retirement_release() {
    let rows = [
        ("TF_GLM_RANK", Scope::Glm, "--rank"),
        ("TF_GLM_WORLD", Scope::Glm, "--tp"),
        ("TF_MINIMAX_RANK", Scope::MinimaxM3, "--rank"),
        ("TF_MINIMAX_WORLD", Scope::MinimaxM3, "--tp"),
        ("TF_NEMOTRON_RANK", Scope::Nemotron, "--rank"),
        ("TF_NEMOTRON_WORLD", Scope::Nemotron, "--tp"),
    ];
    for (name, scope, flag) in rows {
        let r = rule(name);
        assert_eq!(r.scope, scope, "{name}");
        assert_eq!(r.flag, Some(flag), "{name}");
        assert_eq!(r.retire, Some(environment::ALIAS_RETIRE), "{name}");
        assert!(environment::retired(name, "0.0.1").is_none(), "{name}");
        assert!(
            environment::retired(name, &format!("{}-rc.1", environment::ALIAS_RETIRE)).is_none(),
            "{name}"
        );
        assert!(
            environment::retired(name, environment::ALIAS_RETIRE).is_some(),
            "{name}"
        );
        assert!(environment::retired(name, "999.0.0").is_some(), "{name}");
        assert_eq!(parse(name, Some("+2")), Ok(Some(2)), "{name}");
        assert_eq!(parse(name, Some(" 2")), Err(Error), "{name}");
        assert_eq!(parse(name, Some("4294967296")), Err(Error), "{name}");
    }
    assert!(environment::retired("TF_GLM_PROF", "9.9.9").is_none());
    assert!(environment::retired("TF_NOT_A_ROW", "9.9.9").is_none());
}

/// Mirrors `environment_test.zig:367` "environment: TENSORFOLD_PARALLEL takes
/// the flag over the setting, blank keeps the default, garbage is refused".
#[test]
fn parallel_takes_flag_over_setting_and_refuses_garbage() {
    let all = all_flags();
    assert_eq!(parallel(Some("4"), Some("8")), Ok(Some("4")));
    assert_eq!(parallel(Some("auto"), Some("8")), Ok(Some("auto")));
    assert_eq!(parallel(None, Some(" 8 ")), Ok(Some("8")));
    assert_eq!(parallel(None, Some("Auto")), Ok(Some("Auto")));
    assert_eq!(parallel(None, None), Ok(None));
    assert_eq!(parallel(None, Some(" \t")), Ok(None));
    for raw in ["0", "4097", "typo", "-1", "8\nwrong"] {
        assert_eq!(parallel(None, Some(raw)), Err(Error), "{raw}");
        let why = refusal(
            &Env {
                name: "TENSORFOLD_PARALLEL",
                raw: Some(raw),
            },
            all,
        )
        .expect("refused");
        assert!(why.contains("TENSORFOLD_PARALLEL"), "{why}");
        assert!(why.contains("or auto"), "{why}");
    }
}

/// Mirrors `environment_test.zig:383` "environment: a malformed calibration
/// setting stops a Metal start naming the setting, its text and the accepted
/// forms".
#[test]
fn malformed_calibration_setting_stops_metal_start_naming_it() {
    let metal = Flags {
        metal: true,
        dsv41: true,
        ..Flags::default()
    };
    let bad = [
        ("TF_DSV41_CALIB_BUDGET_MS", "abc"),
        ("TF_DSV41_CALIB_BUDGET_MS", "600001"),
        ("TF_DSV41_CALIB_REPS", "0"),
        ("TF_DSV41_CALIB_REPS", "51"),
        ("TF_DSV41_CALIB", "stored"),
        ("TF_DSV41_CALIB_STAT", "mean"),
    ];
    for (name, raw) in bad {
        let why = refusal(
            &Env {
                name,
                raw: Some(raw),
            },
            metal,
        )
        .unwrap_or_else(|| panic!("{name}={raw} not refused"));
        assert!(why.contains(name), "{why}");
        assert!(why.contains(raw), "{why}");
        assert!(why.contains(rule(name).forms), "{why}");
        // a CUDA start does not check these rows: the engine's own reader
        // refuses them when it measures
        assert_eq!(
            refusal(
                &Env {
                    name,
                    raw: Some(raw),
                },
                Flags {
                    cuda: true,
                    ..Flags::default()
                },
            ),
            None,
            "{name}={raw}"
        );
    }
}

/// `environment_flashnext_test.zig:8 Fixture`.
struct Fixture {
    name: &'static str,
    raw: Option<&'static str>,
}

impl Fixture {
    fn new(name: &'static str, raw: Option<&'static str>) -> Fixture {
        Fixture { name, raw }
    }
}

impl ReadEnvironment for Fixture {
    fn get(&self, key: &str) -> Option<String> {
        if key == self.name {
            return self.raw.map(str::to_string);
        }
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Group {
    Switches,
    Integers,
    Reals,
    Structured,
}

/// `environment_flashnext_test.zig:14 group`.
fn group(r: &Rule) -> Group {
    if r.kind == Kind::Flag || r.kind == Kind::Toggle {
        return Group::Switches;
    }
    if is_real(r.kind) {
        return Group::Reals;
    }
    if r.kind == Kind::Word || r.kind == Kind::Path || r.kind == Kind::Range || !r.only.is_empty() {
        Group::Structured
    } else {
        Group::Integers
    }
}

/// `environment_flashnext_test.zig:23 check`.
fn fn_check(name: &'static str, raw: &'static str, valid: bool) {
    let fx = Fixture::new(name, Some(raw));
    let why = refusal(
        &fx,
        Flags {
            flashnext: true,
            ..Flags::default()
        },
    );
    if valid {
        assert_eq!(check_scope(Scope::Flashnext, &fx), Ok(()), "{name}={raw}");
        assert_eq!(why, None, "{name}={raw}");
    } else {
        assert_eq!(parse(name, Some(raw)), Err(Error), "{name}={raw}");
        let why = why.unwrap_or_else(|| panic!("{name}={raw} not refused"));
        assert!(why.starts_with(name), "{why}");
        assert!(why.contains(raw), "{why}");
        assert!(why.ends_with(rule(name).forms), "{why}");
    }
}

/// `environment_flashnext_test.zig:159 checkPath` (a path's text is hidden).
fn fn_check_path(name: &'static str, raw: &'static str, valid: bool) {
    let fx = Fixture::new(name, Some(raw));
    let why = refusal(
        &fx,
        Flags {
            flashnext: true,
            ..Flags::default()
        },
    );
    if valid {
        assert_eq!(check_scope(Scope::Flashnext, &fx), Ok(()), "{name}={raw}");
        assert_eq!(why, None, "{name}={raw}");
    } else {
        assert_eq!(parse(name, Some(raw)), Err(Error), "{name}={raw}");
        let why = why.unwrap_or_else(|| panic!("{name}={raw} not refused"));
        assert!(why.starts_with(name), "{why}");
        assert!(why.ends_with(rule(name).forms), "{why}");
    }
}

/// Mirrors `environment_flashnext_test.zig:36` "Flash Next strict env: the
/// table holds all 56 settings: 35 switches, 13 integers, 3 reals, 5
/// structured".
#[test]
fn flashnext_table_holds_all_56_settings() {
    let mut counts = [0usize; 4];
    for r in rules() {
        if r.scope != Scope::Flashnext {
            continue;
        }
        assert!(
            r.name.starts_with("TF_FLASHNEXT_")
                || r.name.starts_with("FZ_")
                || r.name == "TENSORFOLD_CHECKPOINT_SHA256",
            "{}",
            r.name
        );
        let i = match group(r) {
            Group::Switches => 0,
            Group::Integers => 1,
            Group::Reals => 2,
            Group::Structured => 3,
        };
        counts[i] += 1;
    }
    assert_eq!(counts, [35, 13, 3, 5]);
}

/// Mirrors `environment_flashnext_test.zig:45` "Flash Next strict env: unset
/// reads the caller default and every row keeps its blank contract".
#[test]
fn flashnext_unset_reads_default_and_every_row_keeps_blank_contract() {
    for r in rules() {
        if r.scope != Scope::Flashnext {
            continue;
        }
        for raw in [None, Some(""), Some(" "), Some("\t"), Some(" \t\r\n")] {
            let blank_ok = raw.is_none() || r.blank_default;
            if let Some(v) = raw {
                if blank_ok {
                    fn_check(r.name, v, true);
                } else {
                    let fx = Fixture::new(r.name, Some(v));
                    assert_eq!(
                        check_scope(Scope::Flashnext, &fx),
                        Err(Error),
                        "{}={v:?}",
                        r.name
                    );
                }
            }
            if !blank_ok {
                assert_eq!(parse(r.name, raw), Err(Error), "{}={raw:?}", r.name);
                continue;
            }
            match group(r) {
                Group::Switches => {
                    for d in [false, true] {
                        assert_eq!(value::<bool>(r.name, raw, d), Ok(d), "{}={raw:?}", r.name);
                    }
                }
                Group::Reals => {
                    assert_eq!(
                        value::<f64>(r.name, raw, 2.0),
                        Ok(2.0),
                        "{}={raw:?}",
                        r.name
                    );
                }
                Group::Structured => {
                    if r.kind == Kind::Path {
                        assert_eq!(path(r.name, raw), Ok(None), "{}={raw:?}", r.name);
                    } else {
                        assert_eq!(
                            value::<Option<u64>>(r.name, raw, None),
                            Ok(None),
                            "{}={raw:?}",
                            r.name
                        );
                    }
                }
                Group::Integers => {
                    assert_eq!(value::<u64>(r.name, raw, 2), Ok(2), "{}={raw:?}", r.name);
                }
            }
        }
    }
}

/// Mirrors `environment_flashnext_test.zig:69` "Flash Next strict env: every
/// switch keeps exactly 0 and 1 and refuses the word forms".
#[test]
fn flashnext_switches_keep_zero_and_one_and_refuse_words() {
    for r in rules() {
        if r.scope == Scope::Flashnext && group(r) == Group::Switches {
            assert_eq!(
                value::<bool>(r.name, Some("0"), true),
                Ok(false),
                "{}",
                r.name
            );
            assert_eq!(
                value::<bool>(r.name, Some("1"), false),
                Ok(true),
                "{}",
                r.name
            );
            for raw in ["2", "yes", "on", "true", "x", "00", "-1", "1 "] {
                fn_check(r.name, raw, false);
            }
        }
    }
}

/// Mirrors `environment_flashnext_test.zig:77` "Flash Next strict env: the
/// dense split, head shard and fused read-out switches keep their own
/// defaults, blank as unset".
#[test]
fn flashnext_dense_split_head_shard_and_fused_readout_defaults() {
    let switches = [
        ("TF_FLASHNEXT_SPLIT_DENSE", true),
        ("TF_FLASHNEXT_SHARD_HEAD", false),
        ("TF_FLASHNEXT_READOUT_FUSED", true),
    ];
    for (name, default) in switches {
        // unset, empty and whitespace-only all read as unset, so each keeps the
        // default its reader passes
        for raw in [None, Some(""), Some(" "), Some("\t"), Some(" \t\r\n")] {
            if let Some(v) = raw {
                fn_check(name, v, true);
            }
            assert_eq!(
                value::<bool>(name, raw, default),
                Ok(default),
                "{name}={raw:?}"
            );
        }
        assert_eq!(value::<bool>(name, Some("0"), true), Ok(false));
        assert_eq!(value::<bool>(name, Some("1"), false), Ok(true));
        for raw in ["2", "00", "1 ", "-1", "1.0", "yes", "on", "true", "x"] {
            fn_check(name, raw, false);
        }
    }
    assert_eq!(
        rule("TF_FLASHNEXT_READOUT_FUSED").forms,
        "0 or 1 (default 1)"
    );
}

/// Mirrors `environment_flashnext_test.zig:96` "Flash Next strict env: every
/// count keeps its whole numbers and refuses junk, negatives, overflow".
#[test]
fn flashnext_integer_rows_keep_whole_numbers_and_refuse_junk() {
    for r in rules() {
        if r.scope != Scope::Flashnext || group(r) != Group::Integers {
            continue;
        }
        fn_check(r.name, "0", r.min == 0);
        for raw in ["7", "007"] {
            fn_check(r.name, raw, true);
        }
        assert_eq!(value::<u64>(r.name, Some("007"), 0), Ok(7), "{}", r.name);
        for raw in ["-1", "1.5", "abc", "18446744073709551616"] {
            fn_check(r.name, raw, false);
        }
    }
}

/// Mirrors `environment_flashnext_test.zig:105` "Flash Next strict env: chunk
/// rows take 1 to 16384 and refuse the rest by name".
#[test]
fn flashnext_chunk_rows_take_one_to_16384() {
    let chunk = "TF_FLASHNEXT_CHUNK";
    let solo = "TF_FLASHNEXT_CHUNK_SOLO";
    for raw in ["1", "1536", "16384"] {
        fn_check(chunk, raw, true);
    }
    for raw in ["1", "8192", "16384"] {
        fn_check(solo, raw, true);
    }
    for raw in ["0", "16385", "4k", "-1"] {
        fn_check(chunk, raw, false);
    }
    for raw in ["16385", "4k", "-1"] {
        fn_check(solo, raw, false);
    }
}

/// Mirrors `environment_flashnext_test.zig:114` "Flash Next strict env: the
/// page test keeps 0 in the table while its reader refuses it, blank reads
/// unset".
#[test]
fn flashnext_kv_page_test_keeps_zero_and_blank_unset() {
    let name = "TF_FLASHNEXT_KV_PAGE_TEST";
    fn_check(name, "0", true);
    fn_check(name, "48", true);
    assert_eq!(value::<Option<usize>>(name, Some("0"), None), Ok(Some(0)));
    assert_eq!(value::<Option<usize>>(name, None, None), Ok(None));
}

/// Mirrors `environment_flashnext_test.zig:122` "Flash Next strict env: the
/// chain's confidence is any finite number, as its reader takes it".
#[test]
fn flashnext_confidence_takes_any_finite_number() {
    let name = "TF_FLASHNEXT_CONFIDENCE";
    let kept = [
        ("-0.4", -0.4),
        ("-1", -1.0),
        ("0", 0.0),
        ("0.6", 0.6),
        ("1e-3", 0.001),
    ];
    for (raw, want) in kept {
        fn_check(name, raw, true);
        assert_eq!(value::<f64>(name, Some(raw), 2.0), Ok(want), "{raw}");
    }
    for raw in ["nan", "inf", "-inf", "x", "0.4.1"] {
        fn_check(name, raw, false);
    }
}

/// Mirrors `environment_flashnext_test.zig:138` "Flash Next strict env: the
/// prompt word keeps rows as a present index and refuses every other text".
#[test]
fn flashnext_prompt_word_keeps_rows_as_present_index() {
    let name = "TF_FLASHNEXT_PROMPT";
    fn_check(name, "rows", true);
    for raw in ["ROWS", "row", "1"] {
        fn_check(name, raw, false);
    }
    // rows is the only word, so it decodes to index 0: present, which the
    // reader reads as the rows path
    assert_ne!(value::<Option<u64>>(name, Some("rows"), None), Ok(None));
    assert_eq!(value::<Option<u64>>(name, None, None), Ok(None));
}

/// Mirrors `environment_flashnext_test.zig:147` "Flash Next strict env: the
/// draft head keeps bf16 and affine4 in the reader's order and refuses other
/// text".
#[test]
fn flashnext_draft_head_keeps_words_in_reader_order() {
    let name = "TF_FLASHNEXT_DRAFT_HEAD";
    fn_check(name, "bf16", true);
    fn_check(name, "affine4", true);
    // the words' order is the reader's: bf16 is 0 and affine4 is 1, its default
    assert_eq!(value::<u64>(name, Some("bf16"), 1), Ok(0));
    assert_eq!(value::<u64>(name, Some("affine4"), 0), Ok(1));
    for raw in ["BF16", "affine", "fp8", "1", "affine4 "] {
        fn_check(name, raw, false);
    }
}

/// Mirrors `environment_flashnext_test.zig:157` "Flash Next strict env: the
/// late keep reads unset and blank as null, and 0 and 1 as false and true".
#[test]
fn flashnext_keep_late_reads_blank_null_and_bool_values() {
    let name = "TF_FLASHNEXT_KEEP_LATE";
    for raw in [None, Some(""), Some(" "), Some("\t"), Some(" \t\r\n")] {
        assert_eq!(value::<Option<bool>>(name, raw, None), Ok(None), "{raw:?}");
    }
    assert_eq!(
        value::<Option<bool>>(name, Some("0"), None),
        Ok(Some(false))
    );
    assert_eq!(value::<Option<bool>>(name, Some("1"), None), Ok(Some(true)));
    fn_check(name, "0", true);
    fn_check(name, "1", true);
}

/// Mirrors `environment_flashnext_test.zig:167` "Flash Next strict env: a
/// refusal names the setting, quotes its text, and ends with the accepted
/// forms".
#[test]
fn flashnext_refusal_names_setting_quotes_text_and_ends_with_forms() {
    let name = "TF_FLASHNEXT_DRAFTS";
    let fx = Fixture::new(name, Some("abc"));
    assert_eq!(check_scope(Scope::Flashnext, &fx), Err(Error));
    let why = refusal(
        &fx,
        Flags {
            flashnext: true,
            ..Flags::default()
        },
    )
    .expect("refused");
    assert!(why.starts_with(name), "{why}");
    assert!(why.contains("abc"), "{why}");
    assert!(why.ends_with(rule(name).forms), "{why}");
}

/// Mirrors `environment_flashnext_test.zig:178` "Flash Next strict env: the
/// scope refuses only its own settings".
#[test]
fn flashnext_scope_refuses_only_its_own_settings() {
    for name in [
        "TF_FLASHNEXT_GPU_TOPK",
        "TF_FLASHNEXT_SPLIT_DENSE",
        "TF_FLASHNEXT_SHARD_HEAD",
    ] {
        let fx = Fixture::new(name, Some("yes"));
        assert_eq!(
            refusal(
                &fx,
                Flags {
                    flashnext: false,
                    ..Flags::default()
                }
            ),
            None,
            "{name}"
        );
        assert_eq!(check_scope(Scope::Flashnext, &fx), Err(Error), "{name}");
    }
}

/// Mirrors `environment_flashnext_test.zig:221` "Flash Next migrated settings:
/// unset, one valid value and one malformed value per row".
#[test]
fn flashnext_migrated_settings_unset_good_and_malformed_rows() {
    let moved = [
        ("FZ_BATCH_MTP_CHAIN", "1", "2"),
        ("FZ_BATCH_MTP_SERIAL", "1", "2"),
        ("FZ_VERIFY_OVERLAP", "0", "2"),
        ("FZ_SETTLE_SYNC", "1", "2"),
        ("TF_FLASHNEXT_PROMPT_EXPERT_TILE", "2", "3"),
        ("TF_FLASHNEXT_SPLIT_DENSE", "0", "2"),
        ("TF_FLASHNEXT_SHARD_HEAD", "1", "2"),
        ("TF_FLASHNEXT_LOAD_THREADS", "32", "33"),
        ("TF_FLASHNEXT_TEMPERATURE", "0.8", "nan"),
        ("TF_FLASHNEXT_TOP_P", "0.9", "inf"),
        ("TF_FLASHNEXT_TOP_K", "20", "-1"),
        ("TF_FLASHNEXT_REPEAT", "2", "abc"),
        ("TF_FLASHNEXT_SEED", "7", "x"),
        ("TF_FLASHNEXT_DRAFT_HEAD", "affine4", "fp8"),
        ("TF_FLASHNEXT_PLE_IO", "pread", "direct"),
        (
            "TENSORFOLD_CHECKPOINT_SHA256",
            "abababababababababababababababababababababababababababababababab",
            "ab\nab",
        ),
        ("TENSORFOLD_PREFILL_SHARE", "0.5", "1.5"),
    ];
    for (name, good, bad) in moved {
        let unset = Fixture::new(name, None);
        assert_eq!(check_scope(Scope::Flashnext, &unset), Ok(()), "{name}");
        assert_eq!(
            refusal(
                &unset,
                Flags {
                    flashnext: true,
                    ..Flags::default()
                }
            ),
            None,
            "{name}"
        );
        if rule(name).kind == Kind::Path {
            fn_check_path(name, good, true);
            fn_check_path(name, bad, false);
        } else {
            fn_check(name, good, true);
            fn_check(name, bad, false);
        }
    }
}

/// Mirrors `environment_flashnext_test.zig:239` "Flash Next migrated shared
/// names keep checkpoint scope and common prefill validation".
#[test]
fn flashnext_migrated_shared_names_keep_checkpoint_scope_and_prefill_validation() {
    let other = Flags {
        cuda: true,
        metal: true,
        xpu: true,
        dsv41: true,
        glm: true,
        ..Flags::default()
    };
    let checkpoint = Fixture::new("TENSORFOLD_CHECKPOINT_SHA256", Some("bad\npath"));
    assert_eq!(refusal(&checkpoint, other), None);
    let inside = refusal(
        &checkpoint,
        Flags {
            flashnext: true,
            ..Flags::default()
        },
    )
    .expect("refused");
    assert!(inside.starts_with(checkpoint.name), "{inside}");

    let share = Fixture::new("TENSORFOLD_PREFILL_SHARE", Some("0"));
    let common = refusal(&share, other).expect("refused");
    assert!(common.starts_with(share.name), "{common}");
    let flash = refusal(
        &share,
        Flags {
            flashnext: true,
            ..Flags::default()
        },
    )
    .expect("refused");
    assert!(flash.starts_with(share.name), "{flash}");
}

/// `environment_kolibri_test.zig:6 One`.
struct One {
    name: &'static str,
    raw: Option<&'static str>,
}

impl ReadEnvironment for One {
    fn get(&self, key: &str) -> Option<String> {
        if key == self.name {
            return self.raw.map(str::to_string);
        }
        None
    }
}

/// Mirrors `environment_kolibri_test.zig:14` "environment:
/// TENSORFOLD_KOLIBRI_GRAPHS is 0 or 1 on CUDA, blank and unset keep graphs on,
/// other text refused".
#[test]
fn kolibri_graphs_is_exact_zero_or_one_on_cuda() {
    let name = "TENSORFOLD_KOLIBRI_GRAPHS";
    // unset and blank keep the default (graphs on), as before the row
    for raw in [None, Some(""), Some(" \t")] {
        assert_eq!(value::<bool>(name, raw, true), Ok(true), "{raw:?}");
    }
    assert_eq!(value::<bool>(name, Some("0"), true), Ok(false));
    assert_eq!(value::<bool>(name, Some("1"), true), Ok(true));
    // other text read as on before the row; now it is refused at a CUDA start,
    // by name
    for raw in ["false", "off", "no", "2", " 0", "0 ", "yes", "true"] {
        assert_eq!(parse(name, Some(raw)), Err(Error), "{raw}");
    }
    let one = One {
        name,
        raw: Some("off"),
    };
    let why = refusal(
        &one,
        Flags {
            cuda: true,
            ..Flags::default()
        },
    )
    .expect("refused");
    assert!(why.contains("TENSORFOLD_KOLIBRI_GRAPHS=\"off\""), "{why}");
    assert_eq!(check_scope(Scope::Cuda, &one), Err(Error));
    // a Kolibri setting: a Metal start does not check it
    assert_eq!(
        refusal(
            &one,
            Flags {
                metal: true,
                ..Flags::default()
            }
        ),
        None
    );
}

/// Mirrors `environment_kv_test.zig:14` "environment: TF_Q27_KV_GROW takes 0
/// or a multiple of 16 that fits u32, and refuses blank, others and padding".
#[test]
fn kv_grow_takes_zero_or_multiple_of_16_fitting_u32() {
    for raw in ["0", "16", "4096", "4294967280", "+32", "1_6"] {
        assert!(parse("TF_Q27_KV_GROW", Some(raw)).is_ok(), "{raw}");
    }
    assert_eq!(parse("TF_Q27_KV_GROW", Some("4096")), Ok(Some(4096)));
    assert_eq!(parse("TF_Q27_KV_GROW", None), Ok(None));
    for raw in [
        "",
        " ",
        "8",
        "24",
        "15",
        " 16",
        "16 ",
        "4294967296",
        "0x10",
        "-16",
        "off",
    ] {
        assert_eq!(parse("TF_Q27_KV_GROW", Some(raw)), Err(Error), "{raw:?}");
    }
    let one = One {
        name: "TF_Q27_KV_GROW",
        raw: Some("24"),
    };
    let why = refusal(
        &one,
        Flags {
            metal: true,
            ..Flags::default()
        },
    )
    .expect("refused");
    assert!(why.contains("TF_Q27_KV_GROW=\"24\""), "{why}");
    assert_eq!(
        refusal(
            &one,
            Flags {
                cuda: true,
                ..Flags::default()
            }
        ),
        None
    );
}

/// Mirrors `environment_kv_test.zig:26` "environment: TF_QWEN_KV_SNAPSHOT_GPU
/// is exact 0 or 1 on CUDA, blank as unset".
#[test]
fn qwen_kv_snapshot_gpu_is_exact_zero_or_one_on_cuda() {
    assert_eq!(parse("TF_QWEN_KV_SNAPSHOT_GPU", Some("1")), Ok(Some(1)));
    assert_eq!(parse("TF_QWEN_KV_SNAPSHOT_GPU", Some("0")), Ok(Some(0)));
    for raw in [None, Some(""), Some(" \t")] {
        assert_eq!(parse("TF_QWEN_KV_SNAPSHOT_GPU", raw), Ok(None), "{raw:?}");
    }
    // texts the reader took as off (only exact 1 is on) are refused at a CUDA
    // start now
    for raw in ["true", "on", "2", " 1", "1 ", "yes"] {
        assert_eq!(
            parse("TF_QWEN_KV_SNAPSHOT_GPU", Some(raw)),
            Err(Error),
            "{raw}"
        );
    }
    let one = One {
        name: "TF_QWEN_KV_SNAPSHOT_GPU",
        raw: Some("true"),
    };
    let why = refusal(
        &one,
        Flags {
            cuda: true,
            ..Flags::default()
        },
    )
    .expect("refused");
    assert!(why.contains(rule("TF_QWEN_KV_SNAPSHOT_GPU").forms), "{why}");
    assert_eq!(
        refusal(
            &one,
            Flags {
                metal: true,
                ..Flags::default()
            }
        ),
        None
    );
}

/// Mirrors `environment_kv_test.zig:39` "environment: TF_MTP_DRAFTS is checked
/// on CUDA and Metal and ignored on XPU".
#[test]
fn mtp_drafts_checked_on_cuda_and_metal_ignored_on_xpu() {
    let env = One {
        name: "TF_MTP_DRAFTS",
        raw: Some("bad"),
    };
    for flags in [
        Flags {
            cuda: true,
            ..Flags::default()
        },
        Flags {
            metal: true,
            ..Flags::default()
        },
    ] {
        let why = refusal(&env, flags).expect("refused");
        assert!(why.contains("TF_MTP_DRAFTS"), "{why}");
    }
    assert_eq!(
        refusal(
            &env,
            Flags {
                xpu: true,
                ..Flags::default()
            }
        ),
        None
    );
    assert_eq!(refusal(&env, Flags::default()), None);
    assert_eq!(check_scope(Scope::Cuda, &env), Err(Error));
    assert_eq!(check_scope(Scope::Metal, &env), Err(Error));
    assert_eq!(check_scope(Scope::Xpu, &env), Ok(()));
}

/// Mirrors `environment_kv_test.zig:53` "environment: Qwen host GiB cap is
/// strict, bounded and blank as unset".
#[test]
fn qwen_host_gib_cap_is_strict_bounded_and_blank_unset() {
    let name = "TF_QWEN_KV_HOST_GIB";
    for raw in [None, Some(""), Some(" \t\r\n")] {
        assert_eq!(value::<u64>(name, raw, 0), Ok(0), "{raw:?}");
    }
    assert_eq!(value::<u64>(name, Some("8"), 0), Ok(8));
    assert_eq!(
        value::<u64>(name, Some("17179869183"), 0),
        Ok(u64::MAX >> 30)
    );
    for raw in ["0", "-1", "bad", "1.5", "17179869184"] {
        assert_eq!(value::<u64>(name, Some(raw), 0), Err(Error), "{raw}");
    }
}

/// Mirrors `environment_prefill_test.zig:4` "CUDA prefill ledger: inventory
/// adds exactly one default-off flag".
#[test]
fn cuda_prefill_ledger_inventory_adds_one_default_off_flag() {
    let count = rules()
        .filter(|r| r.name == "TF_CUDA_PREFILL_TRACE")
        .count();
    assert_eq!(count, 1);
    assert_eq!(
        value::<bool>("TF_CUDA_PREFILL_TRACE", None, false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_CUDA_PREFILL_TRACE", Some("0"), false),
        Ok(false)
    );
    assert_eq!(
        value::<bool>("TF_CUDA_PREFILL_TRACE", Some("1"), false),
        Ok(true)
    );
    assert_eq!(
        value::<bool>("TF_CUDA_PREFILL_TRACE", Some("2"), false),
        Err(Error)
    );
}

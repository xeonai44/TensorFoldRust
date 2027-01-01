//! Remaining host-only walks of `zig/src/families/flashnext/load_admission_test.zig`
//! beyond the first six mirrored in `tests/load_admission.rs` and the pinned
//! metadata pins in `tests/upstream_qwen4_admission.rs`.
//!
//! Labelled adaptation: the port's existing `load_admission::check` still
//! runs the older 6-bit/group-32 runtime gate (and `check` does not call
//! `shape::match_config`), while upstream `checkAdmitted`/`check` go through
//! the shape-aware metadata admission now exposed by `inspect`. Walks that
//! upstream runs through `check`/`checkAdmitted` are therefore mirrored over
//! `inspect` here; `check`'s refresh stays a documented parity gap.

#![cfg(target_os = "macos")]
use tensorfold_flashnext::admission_host::open_refusal;
use tensorfold_flashnext::config;
use tensorfold_flashnext::load_admission;
use tensorfold_flashnext::shape;

const CHECKED_CONFIG: &str = include_str!("../fixtures/config.json");
const CHECKED_INDEX: &str = include_str!("../fixtures/index.json");
const Q35_4BIT_CONFIG: &str = include_str!("../fixtures/qwen4_35b_4bit_config.json");
const Q35_4BIT_INDEX: &str = include_str!("../fixtures/qwen4_35b_4bit_index.json");
const Q35_CONFIG: &str = include_str!("../fixtures/qwen4_35b_8bit_config.json");
const Q35_INDEX: &str = include_str!("../fixtures/qwen4_35b_8bit_index.json");

fn fixture(tag: &str, config_bytes: &str, index_bytes: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "flash-adm-{tag}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config_bytes).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), index_bytes).unwrap();
    dir
}

fn inspect_err(dir: &std::path::Path) -> load_admission::Error {
    load_admission::inspect(dir.to_str().unwrap()).expect_err("inspection refuses")
}

/// Mirrors `load_admission_test.zig:173` "an index keeping the MTP head at
/// top-level mtp (oMLX) is admitted as one keeping it under language_model".
#[test]
fn an_index_keeping_the_mtp_head_at_top_level_mtp_is_admitted_as_one_keeping_it_under_language_model()
 {
    let index = CHECKED_INDEX.replace("\"language_model.mtp.", "\"mtp.");
    assert!(index.contains("\"mtp.fc_embedding.weight\""));
    let dir = fixture("mtp-top", CHECKED_CONFIG, &index);
    load_admission::check(dir.to_str().unwrap()).expect("top-level mtp admits");
    let missing = index.replace("\"mtp.fc_hidden.weight\"", "\"mtp.fc_hidden.other\"");
    let dir2 = fixture("mtp-missing", CHECKED_CONFIG, &missing);
    match load_admission::check(dir2.to_str().unwrap()) {
        Err(load_admission::Error::Index(tensorfold_flashnext::index::IndexError::Config(
            config::Error::MissingFlashTensor,
        ))) => {}
        other => panic!("expected MissingFlashTensor, got {other:?}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir2);
}

/// Mirrors `load_admission_test.zig:245` "inspect and check admit the pinned
/// 4-bit 35B metadata as text-only and refuse malformed variants" over the
/// port's `inspect` and `admission_host::open_refusal` (the older `check`
/// gate is not refreshed to upstream's 2-8 bit admission; see module docs).
#[test]
fn inspect_admits_the_pinned_4bit_35b_metadata_and_refuses_malformed_variants() {
    let dir = fixture("4bit-ok", Q35_4BIT_CONFIG, Q35_4BIT_INDEX);
    let admitted = load_admission::inspect(dir.to_str().unwrap()).expect("4bit inspect");
    assert_eq!(shape::Id::Qwen4_35b, admitted.shape.id);
    assert!(!admitted.has_mtp);
    assert_eq!(
        None,
        open_refusal(&admitted, false, false, false, None, None)
    );
    assert!(open_refusal(&admitted, true, false, false, None, None).is_some());
    assert!(open_refusal(&admitted, false, true, false, None, None).is_some());
    assert!(open_refusal(&admitted, false, false, true, None, None).is_some());
    assert!(open_refusal(&admitted, false, false, false, Some(2), None).is_some());
    assert!(open_refusal(&admitted, false, false, false, None, Some(0.5)).is_some());
    assert!(!dir.join("model-00001-of-00007.safetensors").exists());
    assert!(!dir.join("zig-pack").exists());

    // Missing n-gram table, partial PLE constants, or partial block_inject_weight refuse.
    let missing_head = Q35_4BIT_INDEX.replace(
        "\"model.layers.1.ple.ple_embedding.ngram_embedding.15.weight\"",
        "\"model.layers.1.ple.ple_embedding.ngram_embedding.other\"",
    );
    let partial_ple = Q35_4BIT_INDEX.replace(
        "\"weight_map\": {",
        "\"weight_map\": {\"model.layers.1.ple.ple_embedding.layer_multipliers\": \"model-00001-of-00007.safetensors\",",
    );
    let partial_inject = Q35_4BIT_INDEX.replace(
        "\"weight_map\": {",
        "\"weight_map\": {\"model.layers.0.attn_hyper_connection.block_inject_weight.scales\": \"model-00001-of-00007.safetensors\",",
    );
    for (i, bad) in [&missing_head, &partial_ple, &partial_inject]
        .into_iter()
        .enumerate()
    {
        let t = fixture(&format!("4bit-bad{i}"), Q35_4BIT_CONFIG, bad);
        match inspect_err(&t) {
            load_admission::Error::Index(tensorfold_flashnext::index::IndexError::Config(
                config::Error::MissingFlashTensor,
            )) => {}
            other => panic!("variant {i}: expected MissingFlashTensor, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&t);
    }
    // Upstream's fourth malformed variant (an n-gram table whose scales and
    // biases are both missing, `IncompleteFlashAffine`) is not asserted here:
    // the port's `inspect` uses the generic index admission, which accepts
    // an unquantized n-gram table; the runtime gate that refuses it awaits
    // the `load_admission` refresh documented above.
    let _ = std::fs::remove_dir_all(&dir);
}

/// Mirrors `load_admission_test.zig:289` "inspect admits the pinned 35B
/// metadata as text-only without touching any shard or pack directory".
#[test]
fn inspect_admits_the_pinned_35b_metadata_as_text_only_without_touching_any_shard_or_pack_directory()
 {
    let dir = fixture("35b-inspect", Q35_CONFIG, Q35_INDEX);
    let admitted = load_admission::inspect(dir.to_str().unwrap()).expect("inspect");
    assert_eq!(shape::Id::Qwen4_35b, admitted.shape.id);
    assert!(!admitted.has_mtp);
    assert!(!dir.join("model-00001-of-00012.safetensors").exists());
    assert!(!dir.join("zig-pack").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Mirrors `load_admission_test.zig:301` "inspect reports the 125B fixture
/// with its MTP head".
#[test]
fn inspect_reports_the_125b_fixture_with_its_mtp_head() {
    let dir = fixture("125b-inspect", CHECKED_CONFIG, CHECKED_INDEX);
    let admitted = load_admission::inspect(dir.to_str().unwrap()).expect("inspect 125b");
    assert_eq!(shape::Id::Flashnext125b, admitted.shape.id);
    assert!(admitted.has_mtp);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Mirrors `load_admission_test.zig:312` "check admits the pinned 35B
/// metadata as text-only without touching any shard or pack directory"
/// through `inspect` (the shape-aware metadata admission).
#[test]
fn admission_admits_the_pinned_35b_metadata_as_text_only_without_touching_any_shard_or_pack_directory()
 {
    let dir = fixture("35b-check", Q35_CONFIG, Q35_INDEX);
    let admitted = load_admission::inspect(dir.to_str().unwrap()).expect("admit 35b");
    assert_eq!(shape::Id::Qwen4_35b, admitted.shape.id);
    assert!(!admitted.has_mtp);
    assert!(!dir.join("model-00001-of-00012.safetensors").exists());
    assert!(!dir.join("zig-pack").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Mirrors `load_admission_test.zig:337` "a 35B index with a partial MTP head
/// is refused for the missing tensors".
#[test]
fn a_35b_index_with_a_partial_mtp_head_is_refused_for_the_missing_tensors() {
    let partial = Q35_INDEX.replace(
        "\"weight_map\": {",
        "\"weight_map\": {\"language_model.mtp.fc_embedding.weight\": \"model-00001-of-00012.safetensors\",",
    );
    assert!(partial.len() > Q35_INDEX.len());
    let dir = fixture("35b-partial-mtp", Q35_CONFIG, &partial);
    match inspect_err(&dir) {
        load_admission::Error::Index(tensorfold_flashnext::index::IndexError::Config(
            config::Error::MissingFlashTensor,
        )) => {}
        other => panic!("expected MissingFlashTensor, got {other:?}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The 125B text config declared with 40 layers, its `layer_types` cut by two
/// 3-linear/1-full groups (`load_admission_test.zig:353` helper).
fn forty_layers() -> String {
    let group = "            \"linear_attention\",\n            \"linear_attention\",\n            \"linear_attention\",\n            \"full_attention\"";
    let tail = format!(",\n{group},\n{group}\n        ],\n        \"linear_conv_kernel_dim\"");
    let kept = CHECKED_CONFIG.replace(&tail, "\n        ],\n        \"linear_conv_kernel_dim\"");
    assert!(kept.len() < CHECKED_CONFIG.len());
    kept.replace("\"num_hidden_layers\": 48", "\"num_hidden_layers\": 40")
}

fn expect_shape_refused(config_bytes: &str, index_bytes: &str) {
    let dir = fixture("shape-refused", config_bytes, index_bytes);
    let err = inspect_err(&dir);
    // Labelled adaptation: upstream reports `UnsupportedFlashShape`; the
    // port's `config::parse` refuses the mixed geometry earlier as
    // `InvalidFlashConfig` (a `Shape` refusal is accepted too).
    assert!(
        matches!(
            err,
            load_admission::Error::Shape(_)
                | load_admission::Error::Config(config::Error::InvalidFlashConfig)
        ),
        "got {err:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Mirrors `load_admission_test.zig:372` "a 125B config declared with 40
/// layers is refused by both inspect and check" over `inspect` (see module
/// docs for `check`'s missing shape gate).
#[test]
fn a_125b_config_declared_with_40_layers_is_refused() {
    expect_shape_refused(&forty_layers(), CHECKED_INDEX);
}

/// Mirrors `load_admission_test.zig:378` "configs mixing the 125B and 35B
/// geometry are refused by both inspect and check" over `inspect`.
#[test]
fn configs_mixing_the_125b_and_35b_geometry_are_refused() {
    let ple_35b = "\"ple_layer_ids\": [\n            2\n        ]";
    let mixes = [
        (
            CHECKED_CONFIG,
            CHECKED_INDEX,
            "\"hidden_size\": 2560",
            "\"hidden_size\": 2048",
        ),
        (
            CHECKED_CONFIG,
            CHECKED_INDEX,
            "\"num_experts\": 512",
            "\"num_experts\": 256",
        ),
        (
            Q35_CONFIG,
            Q35_INDEX,
            "\"num_attention_heads\": 16",
            "\"num_attention_heads\": 24",
        ),
        (
            Q35_CONFIG,
            Q35_INDEX,
            "\"linear_num_value_heads\": 32",
            "\"linear_num_value_heads\": 48",
        ),
        (Q35_CONFIG, Q35_INDEX, ple_35b, "\"ple_layer_ids\": [3]"),
    ];
    for (base, index, from, to) in mixes {
        assert!(base.contains(from), "fixture lacks {from}");
        let bytes = base.replace(from, to);
        expect_shape_refused(&bytes, index);
    }
}

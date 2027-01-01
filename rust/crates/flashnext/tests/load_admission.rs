//! Flash Next's load admission over the fixtures: the refusals before any
//! weight or cache work, upstream's `load_admission_test.zig` ported whole.
//!
//! The fixtures live under `crates/flashnext/fixtures/`, byte-identical to
//! upstream's `families/flashnext/fixtures/`.

#![cfg(target_os = "macos")]
use tensorfold_flashnext::config::{self};
use tensorfold_flashnext::index;
use tensorfold_flashnext::load_admission;

const CHECKED_CONFIG: &str = include_str!("../fixtures/config.json");
const CHECKED_INDEX: &str = include_str!("../fixtures/index.json");

fn write_fixture(dir: &std::path::Path, config: &str, index: &str) {
    std::fs::write(dir.join("config.json"), config).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
}

fn overridden(path: &str, value: &str) -> String {
    let declaration = format!("\"mode\": \"affine\", \"{path}\": {value}");
    CHECKED_CONFIG.replace("\"mode\": \"affine\"", &declaration)
}

/// Upstream: "Flash Next load admits a four-bit group-32 checkpoint
/// without touching any weights or cache".
#[test]
fn flash_next_load_admits_a_four_bit_group_32_checkpoint_without_touching_any_weights_or_cache() {
    let bytes = CHECKED_CONFIG.replace("\"bits\": 6", "\"bits\": 4");
    let metadata = config::parse(bytes.as_bytes()).unwrap();
    assert_eq!(4, metadata.global_affine.bits);
    assert_eq!(32, metadata.global_affine.group);
    let dir = std::env::temp_dir().join(format!("flash-adm-4bit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write_fixture(&dir, &bytes, CHECKED_INDEX);
    load_admission::check(dir.to_str().unwrap()).unwrap();
    assert!(!dir.join("model-00001-of-00030.safetensors").exists());
    assert!(!dir.join("zig-pack").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Upstream: "load admission accepts the supported text and MTP matrices
/// without reading any weight shard".
#[test]
fn load_admission_accepts_the_supported_text_and_mtp_matrices_without_reading_any_weight_shard() {
    let dir = std::env::temp_dir().join(format!("flash-adm-ok-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write_fixture(&dir, CHECKED_CONFIG, CHECKED_INDEX);
    load_admission::check(dir.to_str().unwrap()).unwrap();
    assert!(!dir.join("model-00001-of-00030.safetensors").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Upstream: "a global group of 64 or 128 is admitted for every matrix, and
/// the n-gram tables' 160-wide rows refuse it".
#[test]
fn a_global_group_of_64_or_128_is_admitted_for_every_matrix_and_the_ngram_tables_refuse_it() {
    for group in ["64", "128"] {
        let bytes = CHECKED_CONFIG.replace("\"group_size\": 32", &format!("\"group_size\": {group}"));
        let dir = std::env::temp_dir().join(format!("flash-adm-g{group}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_fixture(&dir, &bytes, CHECKED_INDEX);
        let mut refusal = index::Refusal::default();
        match load_admission::check_with(dir.to_str().unwrap(), &mut refusal) {
            Err(load_admission::Error::Config(config::Error::Affine(
                tensorfold_flashnext::affine::Error::UnsupportedFlashAffineKernel,
            )))
            | Err(load_admission::Error::Index(index::IndexError::Config(
                config::Error::Affine(tensorfold_flashnext::affine::Error::UnsupportedFlashAffineKernel),
            ))) => {}
            other => panic!("group {group}: expected the affine kernel refusal, got {other:?}"),
        }
        assert!(
            refusal.name().contains(".ple.ple_embedding.ngram_embedding.shard_0"),
            "group {group}: refusal names {}",
            refusal.name()
        );
        assert_eq!(6, refusal.width.unwrap().bits);
        assert_eq!(group.parse::<u16>().unwrap(), refusal.width.unwrap().group);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Upstream: "text and MTP overrides at other widths are admitted, and a
/// stored matrix declared plain is refused".
#[test]
fn text_and_mtp_overrides_at_other_widths_are_admitted_and_stored_plain_refused() {
    for (path, value) in [
        ("language_model.model.layers.0.linear_attn.in_proj_qkv", "{\"bits\":4,\"group_size\":32}"),
        ("model.layers.0.linear_attn.in_proj_qkv.weight", "{\"bits\":6,\"group_size\":64}"),
        ("language_model.mtp.layers.0.self_attn.q_proj", "{\"bits\":3,\"group_size\":128}"),
    ] {
        let bytes = overridden(path, value);
        let dir = std::env::temp_dir().join(format!("flash-adm-ovr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_fixture(&dir, &bytes, CHECKED_INDEX);
        load_admission::check(dir.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
    for (path, value) in [
        ("language_model.lm_head", "{}"),
        ("language_model.model.embed_tokens", "false"),
    ] {
        let bytes = overridden(path, value);
        let dir = std::env::temp_dir().join(format!("flash-adm-ovr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_fixture(&dir, &bytes, CHECKED_INDEX);
        let c = config::parse(bytes.as_bytes()).unwrap();
        index::admit(CHECKED_INDEX.as_bytes(), &c).unwrap();
        match load_admission::check(dir.to_str().unwrap()) {
            Err(load_admission::Error::Config(config::Error::Affine(
                tensorfold_flashnext::affine::Error::UnsupportedFlashAffineKernel,
            )))
            | Err(load_admission::Error::Index(index::IndexError::Config(
                config::Error::Affine(tensorfold_flashnext::affine::Error::UnsupportedFlashAffineKernel),
            ))) => {}
            other => panic!("{path}: expected the affine kernel refusal, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Upstream: "unquantized norms and irrelevant vision overrides do not
/// reject supported text kernels".
#[test]
fn unquantized_norms_and_irrelevant_vision_overrides_do_not_reject_supported_text_kernels() {
    let vision_index = CHECKED_INDEX.replace(
        "\"weight_map\":{",
        "\"weight_map\":{\"vision_tower.extra.weight\":\"model-00001-of-00030.safetensors\",\"vision_tower.extra.scales\":\"model-00001-of-00030.safetensors\",\"vision_tower.extra.biases\":\"model-00001-of-00030.safetensors\",",
    );
    let overrides = [
        ("language_model.model.layers.0.attn_hyper_connection.hc_norm", "false"),
        ("language_model.model.layers.0.attn_hyper_connection.hc_norm.weight", "{\"bits\":4,\"group_size\":64}"),
        ("vision_tower.extra", "{\"bits\":4,\"group_size\":64}"),
        ("language_model.model.layers.0.linear_attn.in_proj_qkv", "{\"bits\":6,\"group_size\":32}"),
        ("language_model.model.layers.0.linear_attn.in_proj_qkv", "true"),
    ];
    for (path, value) in overrides {
        let bytes = overridden(path, value);
        let dir = std::env::temp_dir().join(format!("flash-adm-norm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_fixture(&dir, &bytes, &vision_index);
        load_admission::check(dir.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Upstream: "generic four-bit config and index metadata remain supported
/// outside runtime admission".
#[test]
fn generic_four_bit_config_and_index_metadata_remain_supported_outside_runtime_admission() {
    let bytes = CHECKED_CONFIG.replace("\"bits\": 6", "\"bits\": 4");
    let c = config::parse(bytes.as_bytes()).unwrap();
    let inventory = index::admit(CHECKED_INDEX.as_bytes(), &c).unwrap();
    assert!(inventory.required_names > 3300);
}

/// The port's own pin of the human refusal's words (upstream renders it
/// through the native open's mapping; the port checks the string).
#[test]
fn the_human_refusal_names_the_supported_format() {
    let problem = load_admission::problem_for(&config::Error::Affine(
        tensorfold_flashnext::affine::Error::UnsupportedFlashAffineKernel,
    ))
    .unwrap();
    assert!(problem.contains("2- to 8-bit weights in groups of 32, 64 or 128"));
    assert_eq!(None, load_admission::problem_for(&config::Error::InvalidFlashConfig));
}

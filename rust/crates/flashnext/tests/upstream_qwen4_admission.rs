//! Regression tests for upstream's Qwen4-35B-A3B FlashNext admission.

#![cfg(target_os = "macos")]
use tensorfold_flashnext::{config, index, load_admission};

const CHECKED_CONFIG: &str = include_str!("../fixtures/config.json");
const CHECKED_INDEX: &str = include_str!("../fixtures/index.json");
const QWEN4_35B_CONFIG: &str = include_str!("../fixtures/qwen4_35b_4bit_config.json");
const QWEN4_35B_INDEX: &str = include_str!("../fixtures/qwen4_35b_4bit_index.json");
const QWEN4_35B_8BIT_CONFIG: &str = include_str!("../fixtures/qwen4_35b_8bit_config.json");
const QWEN4_35B_8BIT_INDEX: &str = include_str!("../fixtures/qwen4_35b_8bit_index.json");
const QWEN4_35B_8BIT_CONFIG_SHA: &str = "a84b6e964281f06a112de6b7be4ac6d78a411fe13a7d31de7e114b0003f01f2a";
const QWEN4_35B_8BIT_INDEX_SHA: &str = "692c0f8ec32a1f116c870bea15c98b15946b97ca008e8a7cb96efa250c039c15";
const QWEN4_35B_CONFIG_SHA: &str = "437067504388d4462cf21df0ca2f9efea7109512146956791e0e3feeab4f50db";
const QWEN4_35B_INDEX_SHA: &str = "4bad7e8963ea62c61c6ac3d0d09c8368fbdb61a73e12d995fb76a29ae6b5712d";

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Upstream config.zig:377 — transformers' qwen4_moe is qwen4_exp renamed.
#[test]
fn qwen4_moe_parses_as_flashnext_and_other_names_stay_refused() {
    let renamed = CHECKED_CONFIG.replace("qwen4_exp", "qwen4_moe");
    let want = config::parse(CHECKED_CONFIG.as_bytes()).unwrap();
    let got = config::parse(renamed.as_bytes()).unwrap();
    assert_eq!(want.hidden, got.hidden);
    assert_eq!(want.layers, got.layers);
    assert_eq!(want.kinds[..want.layers], got.kinds[..got.layers]);
    assert_eq!(want.global_affine, got.global_affine);
    let other = CHECKED_CONFIG.replace("\"qwen4_exp\"", "\"qwen4_moe_draft\"");
    assert!(matches!(config::parse(other.as_bytes()), Err(config::Error::NotFlashNext)));
}

/// Upstream index.zig:345 — top-level model.*/lm_head.* and plain n-gram
/// tables admit without weakening the prefixed layout's strict checks.
#[test]
fn bare_text_checkpoint_admits_with_plain_ngram_names() {
    let cfg = config::parse(CHECKED_CONFIG.as_bytes()).unwrap();
    let prefixed = index::admit(CHECKED_INDEX.as_bytes(), &cfg).unwrap();
    let bare = CHECKED_INDEX
        .replace("\"language_model.", "\"")
        .replace("ngram_embedding.shard_", "ngram_embedding.");
    let got = index::admit(bare.as_bytes(), &cfg).unwrap();
    assert_eq!(prefixed.required_names, got.required_names);
    assert_eq!(prefixed.shards, got.shards);
    assert_eq!(prefixed.tensor_names, got.tensor_names);
}

/// The pinned public metadata must parse before any shard payload is read.
#[test]
fn qwen4_35b_pinned_metadata_admits() {
    let cfg = config::parse(QWEN4_35B_CONFIG.as_bytes()).unwrap();
    let inventory = index::admit(QWEN4_35B_INDEX.as_bytes(), &cfg).unwrap();
    assert_eq!(7, inventory.shards);
    assert!(inventory.required_names > 1_000);
    assert!(inventory.bare_text);
    assert!(!inventory.has_mtp);
    assert_eq!(index::NgramLayout::PerHead, inventory.ngram_layout);
    let shape = tensorfold_flashnext::shape::match_config(&cfg).unwrap();
    assert_eq!(tensorfold_flashnext::shape::Id::Qwen4_35b, shape.id);
    assert_eq!(8_192, shape.wide());
    assert_eq!(30, shape.linear_layers());
}

/// Upstream load_admission_test.zig:209 — the pinned Qwen4-35B-A3B-8bit
/// metadata is byte-identical to its public revision (the two fixtures were
/// copied byte-identically from upstream and `cmp`-verified), and its
/// metadata still admits as text-only.
#[test]
fn the_pinned_qwen4_35b_8bit_metadata_is_byte_identical_and_admits() {
    assert_eq!(QWEN4_35B_8BIT_CONFIG_SHA, sha256_hex(QWEN4_35B_8BIT_CONFIG.as_bytes()));
    assert_eq!(QWEN4_35B_8BIT_INDEX_SHA, sha256_hex(QWEN4_35B_8BIT_INDEX.as_bytes()));
    let cfg = config::parse(QWEN4_35B_8BIT_CONFIG.as_bytes()).unwrap();
    assert_eq!((8, 64), (cfg.global_affine.bits, cfg.global_affine.group));
    let inventory = index::admit(QWEN4_35B_8BIT_INDEX.as_bytes(), &cfg).unwrap();
    assert_eq!(12, inventory.shards);
    assert!(!inventory.bare_text); // the 8-bit index keeps its tensors under language_model.*
    assert!(!inventory.has_mtp);
    let shape = tensorfold_flashnext::shape::match_config(&cfg).unwrap();
    assert_eq!(tensorfold_flashnext::shape::Id::Qwen4_35b, shape.id);
    assert_eq!(8_192, shape.wide());
    assert_eq!(30, shape.linear_layers());
}

/// Upstream load_admission_test.zig:214 — the pinned Qwen4-35B-A3B-4bit
/// metadata is byte-identical to its public revision.
#[test]
fn the_pinned_qwen4_35b_4bit_metadata_is_byte_identical_to_its_public_revision() {
    assert_eq!(QWEN4_35B_CONFIG_SHA, sha256_hex(QWEN4_35B_CONFIG.as_bytes()));
    assert_eq!(QWEN4_35B_INDEX_SHA, sha256_hex(QWEN4_35B_INDEX.as_bytes()));
}

/// Upstream load_admission_test.zig:219 — FSR options refuse by name for
/// bare text while resident and prefixed metadata remain admitted.
#[test]
fn bare_text_fsr_options_refuse_before_any_payload_read() {
    let options = [
        (load_admission::FsrOptions { ple_on_ssd: true, ..Default::default() }, "--ple-on-ssd"),
        (load_admission::FsrOptions { ssd_experts: Some(8 << 30), ..Default::default() }, "--ssd-experts"),
        (load_admission::FsrOptions { fsr_trace: Some("route.jsonl"), ..Default::default() }, "--fsr-route-trace"),
    ];
    for (i, (cfg, idx)) in [(QWEN4_35B_CONFIG, QWEN4_35B_INDEX), (CHECKED_CONFIG, CHECKED_INDEX)].into_iter().enumerate() {
        let dir = std::env::temp_dir().join(format!("flash-fsr-admission-{}-{i}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), idx).unwrap();
        let admitted = load_admission::inspect(dir.to_str().unwrap()).unwrap();
        assert_eq!(i == 0, admitted.bare_text);
        if i == 0 {
            assert_eq!([4, 64], admitted.widths.embed.unwrap());
            assert_eq!([4, 64], admitted.widths.ple.unwrap());
            assert_eq!([4, 64, 4, 64], admitted.widths.layers[0].unwrap().gu);
        } else {
            assert!(admitted.widths.uniform);
        }
        load_admission::check_fsr(&admitted, &load_admission::FsrOptions::default()).unwrap();
        for (option, name) in &options {
            if i == 0 {
                let error = load_admission::check_fsr(&admitted, option).unwrap_err();
                let message = error.to_string();
                assert!(message.contains(name), "{message}");
                assert!(message.contains("bare text tensor layout"), "{message}");
            } else {
                load_admission::check_fsr(&admitted, option).unwrap();
            }
        }
        assert!(!dir.join("model-00001-of-00007.safetensors").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Upstream checkpoint_names.zig/index.zig: nested portable shard paths are
/// admitted, while traversal, hidden, reserved, and non-safetensors parts refuse.
#[test]
fn nested_shard_paths_admit_and_open_but_unsafe_paths_refuse() {
    for name in [
        "model.safetensors",
        "tensors/model-00001-of-00001.safetensors",
        "tensors/sub/model.safetensors",
    ] {
        assert!(tensorfold_core::checkpoint::shard_name(name), "{name}");
    }
    for name in [
        "../escape.safetensors",
        "tensors/../escape.safetensors",
        "tensors//model.safetensors",
        "tensors/.hidden/model.safetensors",
        "tensors\\model.safetensors",
        "CON.safetensors",
        "tensors/model.txt",
    ] {
        assert!(!tensorfold_core::checkpoint::shard_name(name), "{name}");
    }

    let config = config::parse(CHECKED_CONFIG.as_bytes()).unwrap();
    let nested = CHECKED_INDEX.replace("\"model-", "\"tensors/model-");
    index::admit(nested.as_bytes(), &config).unwrap();

    let dir = std::env::temp_dir().join(format!("flash-nested-shards-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("tensors")).unwrap();
    let name = "model.embed_tokens.weight";
    let header = format!("{{\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}}}");
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&0x3F80u16.to_le_bytes());
    std::fs::write(dir.join("tensors/model-00001-of-00001.safetensors"), bytes).unwrap();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!("{{\"weight_map\":{{\"{name}\":\"tensors/model-00001-of-00001.safetensors\"}}}}"),
    ).unwrap();
    let files = tensorfold_core::checkpoint::shard_files(&dir).unwrap();
    assert_eq!(1, files.len());
    assert!(files[0].ends_with("tensors/model-00001-of-00001.safetensors"));
    let checkpoint = tensorfold_core::checkpoint::Checkpoint::open(&dir).unwrap();
    assert_eq!(2, checkpoint.get(name).unwrap().data.len());

    std::fs::write(
        dir.join("model.safetensors.index.json"),
        "{\"weight_map\":{\"x\":\"../escape.safetensors\"}}",
    ).unwrap();
    assert!(matches!(
        tensorfold_core::checkpoint::shard_files(&dir),
        Err(tensorfold_core::checkpoint::OpenError::BadIndex)
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

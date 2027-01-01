//! Release defaults and immutable PLE bytes are checked before any device work.
//!
//! Test-only mirror of the host selection walks of
//! `zig/src/families/qwen4/exlr8_selection_test.zig` (114 lines): the
//! multi-width release default/unknown-name walk (`:15`), the packed-only
//! default refusal (`:103`) and the packed manifest undefined full-matrix
//! refusal (`:71`). The selected-PLE-byte walk (`:34`) needs the unported
//! release `Reader.open` wiring; its sidecar/digest refusals are already
//! covered by `exlr8_release`'s `the_g6ple_v1_sidecar_must_describe_its_table_exactly`.
//!
//! Labelled adaptations:
//! - Zig `tmpDir` paths become per-test PID directories under the OS temp
//!   directory.
//! - The packed manifest image uses the port's test-only
//!   `reader_fixture::image` writer and the byte-identical
//!   `tests/fixtures/exlr8/q4-config.json` fixture.
//! - No device, GPU or checkpoint mapping is touched.

use std::path::PathBuf;

use crate::config;
use crate::exlr8_experts as source;
use crate::fields::{Problem, UnsupportedQwen4};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "tf-qwen4-exlr8-selection-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("manifests")).expect("temp manifests");
    dir
}

/// Mirrors `exlr8_selection_test.zig:15` "Qwen4 EXLR8 experts: multi-width
/// release defaults to supported JSON and unknown names fail".
#[test]
fn multi_width_release_defaults_to_supported_json_and_unknown_names_fail() {
    let root = temp_dir("multi");
    std::fs::write(root.join("manifests/exlr8-manifest-k2.json"), b"{}").unwrap();
    std::fs::write(root.join("manifests/exlr8-manifest-k4.safetensors"), b"{}").unwrap();
    let mut p = Problem::new();
    let selected = source::profile(&root, None, &mut p).expect("k2 default");
    assert_eq!("k2", selected);
    std::fs::write(root.join("manifests/exlr8-manifest-k3.json"), b"{}").unwrap();
    let mut p = Problem::new();
    let preferred = source::profile(&root, None, &mut p).expect("k3 preferred");
    assert_eq!("k3", preferred);
    for bad in ["absent", "../k4", "", "k4/ignored"] {
        let mut p = Problem::new();
        assert!(source::profile(&root, Some(bad), &mut p).is_err(), "{bad}");
        assert!(p.name().contains("FORMAT.md"), "{bad}: {}", p.name());
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Mirrors `exlr8_selection_test.zig:103` "Qwen4 EXLR8 experts: packed-only
/// default refuses before opening weights".
#[test]
fn packed_only_default_refuses_before_opening_weights() {
    let root = temp_dir("packed-only");
    std::fs::write(root.join("manifests/exlr8-manifest-k4.safetensors"), b"{}").unwrap();
    let mut p = Problem::new();
    assert!(source::profile(&root, None, &mut p).is_err());
    assert!(p.name().contains("unsupported"), "{}", p.name());
    let mut p = Problem::new();
    let explicit = source::profile(&root, Some("k4"), &mut p).expect("explicit k4");
    assert_eq!("k4", explicit);
    let _ = std::fs::remove_dir_all(&root);
}

/// Mirrors `exlr8_selection_test.zig:71` "Qwen4 EXLR8 experts: selected
/// packed manifest refuses undefined full matrix by file and tensor name".
#[test]
fn selected_packed_manifest_refuses_undefined_full_matrix_by_file_and_tensor_name() {
    let mut p = Problem::new();
    let c = config::parse(
        include_bytes!("../tests/fixtures/exlr8/q4-config.json"),
        &mut p,
    )
    .expect("q4 config admits");
    let root = temp_dir("undefined-overlay");
    let item = [crate::reader_fixture::Item {
        name: "dense.L000.mlp.shared_expert.down_proj.weight".to_string(),
        shape: vec![1, 2],
        bytes: vec![0, 0, 0, 0],
        dtype: "BF16",
    }];
    for name in ["k4", "k4.5"] {
        let rel = format!("manifests/exlr8-manifest-{name}.safetensors");
        let image = crate::reader_fixture::image(&item, Some("{\"format\":\"exlr8-v4-manifest\"}"));
        std::fs::write(root.join(&rel), image).unwrap();
        let mut p = Problem::new();
        match source::open(&root, Some(name), &c, &mut p) {
            Ok(_) => panic!("UndefinedOverlayAccepted"),
            Err(e) => assert!(matches!(e, UnsupportedQwen4)),
        }
        assert!(p.name().contains(&rel), "{}", p.name());
        assert!(p.name().contains(&item[0].name), "{}", p.name());
        assert!(
            p.name().contains("FORMAT.md Manifest safetensors"),
            "{}",
            p.name()
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

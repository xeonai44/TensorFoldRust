//! Profiles cover dynamic dimensions, native stores, v4 requirements and
//! Qwen4's scalar v2 form.
//!
//! Port of `zig/src/core/exlr8_profiles_test.zig` (103 lines).

use serde_json::Value;

use tensorfold_core::exlr8_codebooks::{Codebook, Trellis};
use tensorfold_core::exlr8_experts::Proj as ExpertProj;
use tensorfold_core::exlr8_layer::{Error as LayerError, Layer};
use tensorfold_core::exlr8_layer_fixture as fixture;
use tensorfold_core::exlr8_metadata::{Store, View};
use tensorfold_core::exlr8_profiles::{Document, Error, Proj};

/// The v4 manifest the cases walk (`exlr8_profiles_test.zig:6`).
const FULL: &str = r#"{"format":"exlr8-v4-manifest","name":"mixed","set_id":"one",
 "requires":{"trellis":["k1p5 pmul1x-f16","k2 mcg","k4p5 pmcgx","k5 mcg"],"stores":["mxfp4"],"mixing":"width"},
 "layers":{"7":{"gate":[[1.5,2],[4.5,5]],"up":[[2,2],[2,2]],"down":["mxfp4",2],
 "shared":{"gate":[2,2],"up":[2,2],"down":2}}},"dense":{"7":{"q_proj":4.5}}}"#;

/// Upstream: `exlr8_profiles_test.zig:12  test "EXLR8 profiles: per-unit v4
/// widths, stores and dense choices are independent of GLM"`.
#[test]
fn per_unit_v4_widths_stores_and_dense_choices_are_independent_of_glm() {
    let d = Document::parse(FULL).unwrap();
    assert_eq!(
        d.selected(7, Some(0), Proj::Gate, 0).unwrap(),
        Store::Trellis(3)
    );
    assert_eq!(
        d.selected(7, Some(1), Proj::Gate, 0).unwrap(),
        Store::Trellis(9)
    );
    assert_eq!(d.selected(7, Some(0), Proj::Down, 0).unwrap(), Store::Mxfp4);
    assert_eq!(d.selected(7, None, Proj::Up, 1).unwrap(), Store::Trellis(4));
    assert_eq!(d.dense_width(7, "q_proj").unwrap(), 9);
    assert_eq!(
        d.selected(7, Some(2), Proj::Gate, 0).unwrap_err(),
        Error::BadExlr8Expert
    );
    assert_eq!(
        d.dense_width(7, "absent").unwrap_err(),
        Error::MissingExlr8DenseWidth
    );
}

/// Upstream: `exlr8_profiles_test.zig:27  test "EXLR8 profiles: Qwen4 v2
/// scalar widths apply to every expert and unit"`.
#[test]
fn qwen4_v2_scalar_widths_apply_to_every_expert_and_unit() {
    let text = "{\"format\":\"exlr8-v2-manifest\",\"name\":\"k4\",\"layers\":{\"0\":{\"gate\":4,\"up\":4,\"down\":4}}}";
    let d = Document::parse(text).unwrap();
    for expert in 0..256 {
        for unit in 0..4 {
            for proj in [Proj::Gate, Proj::Up, Proj::Down] {
                assert_eq!(
                    d.selected(0, Some(expert), proj, unit).unwrap(),
                    Store::Trellis(8)
                );
            }
        }
    }
}

/// Upstream: `exlr8_profiles_test.zig:41  test "EXLR8 profiles: requires
/// refuses undefined codebooks, widths, stores and mixing"`.
#[test]
fn requires_refuses_undefined_codebooks_widths_stores_and_mixing() {
    // The port folds the codec's and the metadata's names into `Codec`,
    // `Store` and `Metadata`; upstream expects UnsupportedExlr8Codebook,
    // UnsupportedExlr8Width, UnsupportedExlr8Store and UnsupportedExlr8Mixing.
    for (from, to, want) in [
        ("pmul1x-f16", "undefined", Error::Codec),
        ("k1p5 pmul1x-f16", "k1p5 mcg", Error::Codec),
        ("mxfp4", "int2", Error::Store),
        ("\"width\"", "\"runtime\"", Error::UnsupportedExlr8Mixing),
    ] {
        assert_eq!(
            Document::parse(&FULL.replace(from, to)).unwrap_err(),
            want,
            "case {from} -> {to}"
        );
    }
    assert_eq!(
        Document::parse("{\"format\":\"exlr8-v4-manifest\",\"name\":\"x\",\"layers\":{}}")
            .unwrap_err(),
        Error::MissingExlr8Requirements
    );
}

/// Upstream: `exlr8_profiles_test.zig:58  test "EXLR8 profiles: safetensors
/// manifest binds name and set id and retains overlay payload"`.
#[test]
fn safetensors_manifest_binds_name_and_set_id_and_retains_overlay_payload() {
    let manifest = serde_json::to_string(FULL).unwrap();
    let header = format!(
        "{{\"__metadata__\":{{\"format\":\"exlr8-v4-manifest\",\"name\":\"mixed\",\"set_id\":\"one\",\"manifest\":{manifest}}}}}"
    );
    let mut memory = (header.len() as u64).to_le_bytes().to_vec();
    memory.extend_from_slice(header.as_bytes());
    let mut view = View::parse(&memory).unwrap();
    let d = Document::from_view(view.clone()).unwrap();
    assert!(d.payload.is_some());
    view.meta
        .insert("name".to_owned(), Value::String("wrong".to_owned()));
    assert_eq!(
        Document::from_view(view.clone()).unwrap_err(),
        Error::Exlr8ManifestIdentity
    );
    view.meta
        .insert("name".to_owned(), Value::String("mixed".to_owned()));
    view.meta
        .insert("set_id".to_owned(), Value::String("wrong".to_owned()));
    assert_eq!(
        Document::from_view(view).unwrap_err(),
        Error::Exlr8ManifestIdentity
    );
}

/// Upstream: `exlr8_profiles_test.zig:83  test "EXLR8 profiles: Ergo ungated
/// projections and independent shared unit count"`.
#[test]
fn ergo_ungated_projections_and_independent_shared_unit_count() {
    let d = Document::parse(
        "{\"format\":\"exlr8-v4-manifest\",\"name\":\"k4\",\"requires\":{\"trellis\":[\"k4 mul1\"],\"stores\":[],\"mixing\":\"none\"},\"layers\":{\"1\":{\"up\":[[4],[4]],\"down\":[4,4],\"shared\":{\"up\":[4,4],\"down\":4}}}}",
    )
    .unwrap();
    assert_eq!(
        d.selected(1, Some(1), Proj::Up, 0).unwrap(),
        Store::Trellis(8)
    );
    assert_eq!(d.selected(1, None, Proj::Up, 1).unwrap(), Store::Trellis(8));
    assert_eq!(
        d.selected(1, Some(0), Proj::Gate, 0).unwrap_err(),
        Error::MissingExlr8Projection
    );

    let dir = std::env::temp_dir().join(format!("tf-exlr8-profiles-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    fixture::layer_format(
        &dir,
        256,
        128,
        2,
        Trellis::init(8, Codebook::Mul1).unwrap(),
        false,
        2,
    )
    .unwrap();
    let layer = Layer::open(dir.to_str().unwrap(), 0).unwrap();
    assert_eq!(layer.projections, 2);
    assert!(layer.half(0, ExpertProj::Up, 0, 4).unwrap().verify());
    assert!(layer.half(1, ExpertProj::Down, 0, 4).unwrap().verify());
    let Err(err) = layer.half(0, ExpertProj::Gate, 0, 4) else {
        panic!("the gate is not stored");
    };
    assert_eq!(err, LayerError::UnsupportedExlr8Gate);
    drop(layer);
    std::fs::remove_dir_all(&dir).unwrap();
}

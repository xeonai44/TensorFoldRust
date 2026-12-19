//! Synthetic metadata exercises file-selected codebooks, mixed ids, geometry,
//! widths and native stores.
//!
//! Port of `zig/src/core/exlr8_metadata_test.zig` (96 lines). The Zig umbrella
//! `exlr8.zig` is the individual modules here: `exlr8_metadata` and
//! `exlr8_codebooks`.

use serde_json::Value;

use tensorfold_core::exlr8_codebooks::Codebook;
use tensorfold_core::exlr8_metadata::{self as meta, Error, Store, View};

/// An EXLR8 safetensors image over `metadata`, optional `entries` and `data`
/// (exlr8_metadata_test.zig:8).
fn file(metadata: &str, entries: &str, data: &[u8]) -> Vec<u8> {
    let header = format!(
        "{{\"__metadata__\":{metadata}{}{}}}",
        if entries.is_empty() { "" } else { "," },
        entries
    );
    let mut memory = (header.len() as u64).to_le_bytes().to_vec();
    memory.extend_from_slice(header.as_bytes());
    memory.extend_from_slice(data);
    memory
}

/// Upstream: `exlr8_metadata_test.zig:14  test "EXLR8 v4 metadata: every
/// width and native store has its specified byte count"`.
#[test]
fn every_width_and_native_store_has_its_specified_byte_count() {
    for h in 1..=12u8 {
        let store = Store::Trellis(h);
        let parsed = Store::named(&store.name()).unwrap();
        assert_eq!(parsed, Store::Trellis(h));
        assert_eq!(parsed.unit_bytes(128).unwrap(), usize::from(h) * 1024);
    }
    assert_eq!(
        Store::named("mxfp4").unwrap().unit_bytes(128).unwrap(),
        8704
    );
    assert_eq!(
        Store::named("fp8b32").unwrap().unit_bytes(128).unwrap(),
        16400
    );
    assert_eq!(
        Store::named("native-unknown"),
        Err(Error::UnsupportedExlr8Store)
    );
    assert_eq!(
        meta::width(&Value::from(1.25)),
        Err(Error::UnsupportedExlr8Width)
    );
}

/// Upstream: `exlr8_metadata_test.zig:31  test "EXLR8 v4 metadata: tensor
/// suffix selects each width codebook and rejects missing definitions"`.
#[test]
fn tensor_suffix_selects_each_width_codebook_and_rejects_missing_definitions() {
    let entries = "\"trellis.gate.mul1\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}";
    let memory = file(
        "{\"format\":\"exlr8-v4\",\"codebook\":\"mul1 0x83DCD12D, E4M3 rounding\"}",
        entries,
        &[0],
    );
    let v = View::parse(&memory).unwrap();
    assert_eq!(
        v.resolve("trellis.gate", 4, 1).unwrap().single.book,
        Codebook::Mul1
    );
    let memory = file(
        "{\"format\":\"exlr8-v4\",\"codebook\":\"pmcgx 0xCBAC1FED 0xBCA14C51\"}",
        entries,
        &[0],
    );
    let other = View::parse(&memory).unwrap();
    assert_eq!(
        other.resolve("trellis.gate", 4, 1).err(),
        Some(Error::MissingExlr8Codebook)
    );
    let bare = "\"trellis.gate\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}";
    let memory = file("{\"format\":\"exlr8-v2\"}", bare, &[0]);
    let old = View::parse(&memory).unwrap();
    assert_eq!(
        old.resolve("trellis.gate", 4, 1).unwrap().single.book,
        Codebook::Mcg
    );
}

/// Upstream: `exlr8_metadata_test.zig:48  test "EXLR8 v4 metadata: mixed
/// codebooks bind every expert id and reject invalid widths and ids"`.
#[test]
fn mixed_codebooks_bind_every_expert_id_and_reject_invalid_widths_and_ids() {
    let entries = "\"trellis.gate.mix\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\"trellis.codebook\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[1,3]}";
    let metadata = "{\"format\":\"exlr8-v4\",\"codebook\":\"mix\",\"codebooks\":\"mcg 0xCBAC1FED, E4M3 rounding; pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding\"}";
    let memory = file(metadata, entries, &[0, 0, 1]);
    let v = View::parse(&memory).unwrap();
    let selected = v.resolve("trellis.gate", 4, 2).unwrap();
    assert_eq!(selected.trellis(0).unwrap().book, Codebook::Mcg);
    assert_eq!(selected.trellis(1).unwrap().book, Codebook::Pmcgx);
    assert_eq!(
        v.resolve("trellis.gate", 3, 2).err(),
        Some(Error::UnsupportedExlr8Width)
    );
    let memory = file(metadata, entries, &[0, 0, 2]);
    let bad = View::parse(&memory).unwrap();
    assert_eq!(
        bad.resolve("trellis.gate", 4, 2).err(),
        Some(Error::BadExlr8CodebookId)
    );
}

/// Upstream: `exlr8_metadata_test.zig:66  test "EXLR8 v4 metadata: model
/// geometry and cyclic expert/shared ownership are independent of GLM"`.
#[test]
fn model_geometry_and_cyclic_expert_shared_ownership_are_independent_of_glm() {
    let memory = file(
        "{\"format\":\"exlr8-v4\",\"hidden_size\":\"2048\",\"moe_intermediate_size\":\"512\",\"n_routed_experts\":\"256\",\"num_hidden_layers\":\"40\",\"first_moe_layer\":\"0\"}",
        "",
        &[],
    );
    let v = View::parse(&memory).unwrap();
    assert_eq!(v.geometry.units(), 4);
    for expert in 0..257 {
        for unit in 0..4 {
            assert_eq!(
                v.geometry.owner(7, expert, unit, 3).unwrap(),
                (4 * expert + unit + 7) % 3
            );
        }
    }
    let mut independent = v.geometry;
    independent.shared_intermediate = Some(1024);
    assert_eq!(
        independent.owner(7, 256, 7, 3).unwrap(),
        (4 * 256 + 7 + 7) % 3
    );
    assert_eq!(
        independent.owner(7, 0, 7, 3).err(),
        Some(Error::BadExlr8Shard)
    );
    assert_eq!(
        independent.owner(7, 256, 8, 3).err(),
        Some(Error::BadExlr8Shard)
    );
    assert_eq!(
        v.geometry.owner(0, 0, 0, 0).err(),
        Some(Error::BadExlr8Shard)
    );
    let memory = file("{\"format\":\"exlr8-v4\",\"hidden_size\":\"129\"}", "", &[]);
    assert_eq!(View::parse(&memory).err(), Some(Error::BadExlr8Geometry));
    let memory = file("{\"format\":\"exlr8-v5\"}", "", &[]);
    assert_eq!(
        View::parse(&memory).err(),
        Some(Error::UnsupportedExlr8Version)
    );
}

/// Upstream: `exlr8_metadata_test.zig:89  test "EXLR8 metadata: dense-only
/// geometry may declare zero expert dimensions"`.
#[test]
fn dense_only_geometry_may_declare_zero_expert_dimensions() {
    let memory = file(
        "{\"format\":\"exlr8-v4\",\"hidden_size\":\"2048\",\"moe_intermediate_size\":\"0\",\"n_routed_experts\":\"0\",\"num_hidden_layers\":\"40\",\"first_moe_layer\":\"40\"}",
        "",
        &[],
    );
    let v = View::parse(&memory).unwrap();
    assert_eq!(v.geometry.units(), 0);
    assert_eq!(
        v.geometry.owner(0, 0, 0, 2).err(),
        Some(Error::BadExlr8Shard)
    );
}

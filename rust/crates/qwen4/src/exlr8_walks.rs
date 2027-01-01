//! Host walks for the supplied EXLR8 release manifests and the core unit
//! packing: the five pinned profile tables, mixed-width/unit packing (both
//! `mul1` and `pmcgx` books), manifest geometry refusals and the snapshot
//! selection identity / model key binding.
//!
//! Mirrors `zig/src/families/qwen4/exlr8_test.zig:14`, `:84`, `:208` and
//! `:227`. The GPU job-builder walk (`:115`) is already mirrored by
//! `exlr8_pack.rs` tests; the profile-selection walk (`:184`) lives in
//! `exlr8_experts.rs` tests and the device/runtime test imports
//! (`exlr8_runtime_test.zig`, `exlr8_contract_test.zig`,
//! `exlr8_inventory_test.zig`, `exlr8_selection_test.zig`) stay with their
//! device/runtime scopes.
//!
//! Labelled adaptations: the Zig fixtures are copied byte-identically under
//! `tests/fixtures/exlr8-walks/`; the synthetic unit borrows `'static` slices
//! through `Box::leak` (the port's arena stand-in, as in `exlr8_pack.rs`); the
//! `Document` mutation in `:208` edits the parsed `serde_json` map instead of
//! Zig's arena `Value` tree.
//!
//! Upstream walks: `zig/src/families/qwen4/exlr8_test.zig:14,84,208,227`.

#![cfg(test)]

use sha2::{Digest, Sha256};
use tensorfold_core::exlr8_codebooks::Codebook;
use tensorfold_core::exlr8_experts::{Half, Proj as ExpertProj};
use tensorfold_core::exlr8_fixture::view;
use tensorfold_core::exlr8_layer::Unit as LayerUnit;
use tensorfold_core::exlr8_metadata::{Geometry, Store};
use tensorfold_core::exlr8_profiles::{Document, Error as ProfileError, Proj};
use tensorfold_core::exlr8_unit_decode;
use tensorfold_core::xxhash64;

use crate::config::{self, Config};
use crate::exlr8_experts::{
    Owner, Source, Unit, selected_stores, selection_identity, validate_profile,
};
use crate::exlr8_pack::Layer;
use crate::fields::Problem;
use crate::lanes_host::model_key;

const CONFIG: &str = include_str!("../tests/fixtures/exlr8-walks/q4-config.json");
const PROFILES: [&str; 5] = [
    include_str!("../tests/fixtures/exlr8-walks/q4k4-manifest-k4.json"),
    include_str!("../tests/fixtures/exlr8-walks/q4k234-manifest-k2.json"),
    include_str!("../tests/fixtures/exlr8-walks/q4k234-manifest-k3.json"),
    include_str!("../tests/fixtures/exlr8-walks/q4k234-manifest-k4.json"),
    include_str!("../tests/fixtures/exlr8-walks/q4k234-manifest-bit250.json"),
];

fn routed_config() -> Config {
    let mut problem = Problem::new();
    config::parse(CONFIG.as_bytes(), &mut problem).expect("the q4 release config")
}

/// Mirrors `exlr8_test.zig:14  test "Qwen4 EXLR8 experts: supplied five manifests cover every layer, expert, projection and unit"`.
#[test]
fn supplied_five_manifests_cover_every_layer_expert_projection_and_unit() {
    let c = routed_config();
    for (profile, text) in PROFILES.iter().enumerate() {
        let doc = Document::parse(text).expect("the supplied manifest parses");
        validate_profile(&doc, &c).expect("the manifest describes the release");
        assert_eq!(doc.layers.len(), 40);
        let mut counts = [[0usize; 13]; 3];
        for l in 0..40 {
            let mask = selected_stores(&doc, l, 256, 4).expect("every unit is a trellis");
            for e in 0..256 {
                for (p, proj) in [Proj::Gate, Proj::Up, Proj::Down].into_iter().enumerate() {
                    for u in 0..4 {
                        let got = doc.selected(l, Some(e), proj, u).expect("a selected store");
                        let Store::Trellis(t) = got else {
                            panic!("manifest unit is not a trellis: {got:?}");
                        };
                        assert!(mask[usize::from(t)]);
                        counts[p][usize::from(t)] += 1;
                        if profile < 4 {
                            let want: u8 = if profile == 0 {
                                8
                            } else {
                                ((profile + 1) * 2) as u8
                            };
                            assert_eq!(got, Store::Trellis(want));
                        }
                        if proj == Proj::Down {
                            assert_eq!(doc.selected(l, Some(e), Proj::Down, 0).unwrap(), got);
                        }
                    }
                }
            }
        }
        if profile == 4 {
            for row in counts.iter().take(2) {
                assert_eq!(row[4], 30720);
                assert_eq!(row[6], 10240);
            }
            assert_eq!(counts[2][6], 40960);
        }
    }
}

/// Mirrors `exlr8_test.zig:84  test "Qwen4 EXLR8 experts: core pack retains mul1 and pmcgx units, mixed widths and side vectors exactly"`.
///
/// Labelled adaptation: the source's layer is a minimal synthetic owner (one
/// layer, signs of 2048 entries) holding the leaked slices the port's arena
/// stand-in needs; `decodeUnit` becomes `exlr8_unit_decode::decode` and the
/// decoded `f32` values are compared by bit pattern.
#[test]
fn core_pack_retains_mul1_and_pmcgx_units_mixed_widths_and_side_vectors_exactly() {
    let dims = 2048usize;
    let input: Vec<i8> = (0..dims).map(|i| if i % 3 == 0 { -1 } else { 1 }).collect();
    let output: Vec<i8> = (0..dims).map(|i| if i % 5 == 0 { -1 } else { 1 }).collect();
    for book in [Codebook::Mul1, Codebook::Pmcgx] {
        let mut halves: Vec<Half<'static>> = Vec::with_capacity(12);
        for p in 0..3usize {
            for u in 0..4usize {
                let width: u8 = if p == 2 {
                    6
                } else {
                    (4 + 2 * ((p + u) % 3)) as u8
                };
                let bytes = vec![0u8; Store::Trellis(width).unit_bytes(dims).unwrap()];
                let trellis: Vec<u8> = bytes
                    .iter()
                    .enumerate()
                    .map(|(i, _)| (i * 37 + 11 + u * 19 + p * 7) as u8)
                    .collect();
                let chan: Vec<u16> = (0..128)
                    .map(|i| if i % 2 == 0 { 0x3800 } else { 0x3C00 })
                    .collect();
                let block: Vec<u16> = (0..16)
                    .map(|i| if i % 2 == 0 { 0x3C00 } else { 0x4000 })
                    .collect();
                let mut hash = xxhash64::Hasher::init(0);
                hash.update(&trellis);
                hash.update(
                    &chan
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                );
                hash.update(
                    &block
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                );
                let checksum = hash.final_();
                let proj = match p {
                    0 => ExpertProj::Gate,
                    1 => ExpertProj::Up,
                    _ => ExpertProj::Down,
                };
                let signs: &'static [i8] = Box::leak(
                    if p == 2 {
                        output.clone()
                    } else {
                        input.clone()
                    }
                    .into_boxed_slice(),
                );
                halves.push(Half {
                    k: width / 2,
                    half_width: width,
                    book,
                    dims,
                    codebook_id: None,
                    proj,
                    trellis: Box::leak(trellis.into_boxed_slice()),
                    chan: Box::leak(chan.into_boxed_slice()),
                    block: Box::leak(block.into_boxed_slice()),
                    signs,
                    checksum,
                    base_verified: false,
                });
            }
        }
        let table: Vec<Unit> = (0..12)
            .map(|_| Unit {
                twice_k: 4,
                codebook: book.name(),
            })
            .collect();
        let metadata = serde_json::json!({"format": "exlr8-v2", "model": "GlmMoeDsaForCausalLM"});
        let v = view(&metadata, &[]).unwrap();
        let layer = Box::leak(Box::new(tensorfold_core::exlr8_layer::Layer {
            number: 0,
            index: v.clone(),
            view: v,
            shape: Geometry::default(),
            shared_units: 16,
            projections: 3,
            files: std::array::from_fn(|_| None),
            views: std::array::from_fn(|_| None),
            selections: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| None))
            }),
            widths: [false; 15],
            shared_widths: [false; 15],
            signs_in: input.clone(),
            signs_out: output.clone(),
        }));
        let owner = Owner {
            profile: None,
            layers: vec![layer],
            halves,
            table: table.clone(),
        };
        let source = Source {
            manifest: "m".to_owned(),
            bytes: 0,
            experts: 1,
            units: 4,
            table,
            owner: Some(Box::new(owner)),
            identity: [0; 32],
        };
        let packed = Layer::init(&source, 0).expect("the synthetic source packs");
        for projection in 0..3usize {
            for u in 0..4usize {
                let proj = match projection {
                    0 => ExpertProj::Gate,
                    1 => ExpertProj::Up,
                    _ => ExpertProj::Down,
                };
                let h = source.half(0, 0, proj, u);
                let job = if projection == 2 {
                    packed.descriptors[0].down[0]
                } else {
                    packed.descriptors[0].gu[projection * 4 + u]
                };
                let spec = h.spec().unwrap();
                assert_eq!(spec.gpu_tag(), job.k);
                let at = packed.pack.bases[job.base as usize + if projection == 2 { u } else { 0 }]
                    as usize;
                assert_eq!(h.trellis, &packed.pack.bytes[at..][..h.trellis.len()]);
                if projection != 2 {
                    let chan_bytes: Vec<u8> = h.chan.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let block_bytes: Vec<u8> =
                        h.block.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let packed_chan: Vec<u8> = packed.pack.halves[job.out_scale as usize..][..128]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    let packed_block: Vec<u8> = packed.pack.halves[job.in_scale as usize..][..16]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    assert_eq!(chan_bytes, packed_chan);
                    assert_eq!(block_bytes, packed_block);
                }
                let mut decoded = vec![0f32; dims * 128];
                exlr8_unit_decode::decode(&LayerUnit::Trellis(h.clone()), &mut decoded)
                    .expect("the synthetic unit decodes");
                let mut from_pack = h.clone();
                from_pack.trellis = &packed.pack.bytes[at..][..h.trellis.len()];
                let mut reference = vec![0f32; decoded.len()];
                exlr8_unit_decode::decode(&LayerUnit::Trellis(from_pack), &mut reference)
                    .expect("the packed unit decodes");
                assert_eq!(
                    decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    reference.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }
        assert_eq!(&packed.pack.signs[..dims], &input[..]);
        assert_eq!(&packed.pack.signs[dims..2 * dims], &output[..]);
    }
}

/// Mirrors `exlr8_test.zig:208  test "Qwen4 EXLR8 experts: manifest geometry rejects excess experts, units and conflicting declared shape"`.
///
/// Labelled adaptation: the conflicting `hidden_size` text is replaced in the
/// raw manifest string, and the excess expert/unit are appended to the parsed
/// `layers["0"]` `serde_json` arrays (Zig's arena `Value` tree).
#[test]
fn manifest_geometry_rejects_excess_experts_units_and_conflicting_declared_shape() {
    let c = routed_config();
    let bad = PROFILES[1].replace("\"hidden_size\":2048", "\"hidden_size\":4096");
    assert_ne!(bad, PROFILES[1]);
    let doc = Document::parse(&bad).unwrap();
    assert_eq!(
        validate_profile(&doc, &c).err(),
        Some(ProfileError::BadExlr8Geometry)
    );
    let mut doc = Document::parse(PROFILES[1]).unwrap();
    doc.layers
        .get_mut("0")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .get_mut("down")
        .unwrap()
        .as_array_mut()
        .unwrap()
        .push(serde_json::Value::from(2));
    assert_eq!(
        validate_profile(&doc, &c).err(),
        Some(ProfileError::BadExlr8Expert)
    );
    let mut doc = Document::parse(PROFILES[1]).unwrap();
    doc.layers
        .get_mut("0")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .get_mut("gate")
        .unwrap()
        .as_array_mut()
        .unwrap()[0]
        .as_array_mut()
        .unwrap()
        .push(serde_json::Value::from(2));
    assert_eq!(
        validate_profile(&doc, &c).err(),
        Some(ProfileError::BadExlr8Unit)
    );
}

/// Mirrors `exlr8_test.zig:227  test "Qwen4 EXLR8 experts: snapshot keys bind resolved widths, preserving legacy null keys"`.
#[test]
fn snapshot_keys_bind_resolved_widths_preserving_legacy_null_keys() {
    let mut table = [Unit {
        twice_k: 4,
        codebook: "mul1",
    }; 12];
    table[1].twice_k = 6;
    let first = selection_identity(&table);
    table[0].twice_k = 6;
    table[1].twice_k = 4;
    let second = selection_identity(&table);
    assert_ne!(first, second);
    assert_ne!(
        model_key(b"same-config", Some(&first)),
        model_key(b"same-config", Some(&second))
    );
    let mut old = Sha256::new();
    old.update(b"qwen4-bf16-hf-v1\x00");
    old.update(b"same-config");
    let legacy: [u8; 32] = old.finalize().into();
    assert_eq!(legacy, model_key(b"same-config", None));
}

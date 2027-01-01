//! Kindling AI's pinned release headers exercise every shipped profile, tensor
//! and projection placement.
//!
//! Test-only mirror of `zig/src/families/qwen4/exlr8_inventory_test.zig`
//! (182 lines, one inline walk over the byte-identical
//! `tests/fixtures/exlr8/pinned-release.json`).
//!
//! Labelled adaptations:
//! - `std.json` values and arena storage become owned `serde_json::Value`
//!   and `Vec`/`HashMap` copies; the fixture is read through `include_str!`
//!   and the temporary release root uses `std::env::temp_dir()`.
//! - `ex.manifest.Document` is `tensorfold_core::exlr8_profiles::Document`;
//!   its parse error for the v4 scalar manifest is the port's
//!   `Error::Metadata` (upstream `BadExlr8Metadata`, which the port's
//!   metadata wrapper folds into `Metadata`).
//! - A `weights::Sink` stands in for upstream's `schema.Placement`, keeping
//!   the same name/dtype/shape assertions and count.
//! - Device/GPU readers and checkpoint mappings are not involved: the walk
//!   parses the published metadata and synthetic headers only.

use std::collections::HashMap;

use serde_json::Value;

use crate::config;
use crate::exlr8_experts as source;
use crate::fields::{Problem, UnsupportedQwen4};
use crate::weights::{self, Header, Namespace, PackedPle, Role, Sink, Want, WeightsError};
use tensorfold_core::exlr8_codebooks::{Codebook, Trellis};
use tensorfold_core::exlr8_metadata::{self as meta, Store};
use tensorfold_core::exlr8_profiles::{Document, Error as ProfileError, Proj};
use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::safetensors::{self, Entry, Header as StHeader};

fn json(text: &str) -> Value {
    serde_json::from_str(text).expect("json fixture")
}

/// Upstream `header`: encode the object and parse its safetensors entries up
/// to the largest declared data end.
fn header(value: &Value) -> StHeader {
    let object = value.as_object().expect("header object");
    let mut end = 0usize;
    for (key, item) in object {
        if key == "__metadata__" {
            continue;
        }
        let offsets = item["data_offsets"].as_array().expect("data_offsets");
        let last = offsets[1].as_u64().expect("offset") as usize;
        end = end.max(last);
    }
    let encoded = serde_json::to_string(value).expect("encode header");
    safetensors::parse_header(&encoded, end).expect("published header parses")
}

struct Placement<'a> {
    names: &'a Header,
    count: usize,
}

impl Sink for Placement<'_> {
    fn take(&mut self, name: &str, want: Want, p: &mut Problem) -> Result<(), WeightsError> {
        let key = if want.role == Role::Matrix || want.role == Role::Embedding {
            format!("{name}.weight")
        } else {
            name.to_string()
        };
        let Some(got) = self.names.get(&key) else {
            return Err(p.reject(&key).into());
        };
        let rank = usize::from(want.shape.rank);
        assert_eq!(rank, got.shape.len());
        assert_eq!(&want.shape.dims[..rank], &got.shape[..rank]);
        let dtype = if want.role == Role::IntegerVector {
            DType::I64
        } else {
            DType::BF16
        };
        assert_eq!(dtype, got.dtype);
        self.count += 1;
        Ok(())
    }
}

fn temp_root(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "tf-qwen4-exlr8-inventory-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("manifests")).expect("temp manifests");
    dir
}

/// Mirrors `exlr8_inventory_test.zig:45` "Qwen4 EXLR8 experts: pinned full
/// inventory binds text and audits every shipped width".
#[test]
fn pinned_full_inventory_binds_text_and_audits_every_shipped_width() {
    let packet = json(include_str!("../tests/fixtures/exlr8/pinned-release.json"));
    assert_eq!(
        packet["rev"].as_str(),
        Some("96d0fd418bbcb9b3a84a22d8645e3d5c99da18f6")
    );
    let headers = packet["headers"].as_object().expect("headers");
    let small = packet["small"].as_object().expect("small");
    let files = packet["files"].as_object().expect("files");
    assert_eq!(438, files.len());
    assert_eq!(206, headers.len());

    let mut problem = Problem::new();
    let mut c = config::parse(
        small["config.json"].as_str().expect("config").as_bytes(),
        &mut problem,
    )
    .expect("published config admits");
    let mut text: Vec<(String, Entry)> = Vec::new();
    let mut indexed: HashMap<String, StHeader> = HashMap::new();
    let mut tensors: usize = 0;
    for (file, value) in headers {
        let h = header(value);
        for (name, entry) in &h {
            if name.starts_with("__pad.") {
                assert_eq!(entry.dtype, DType::U8);
                assert_eq!(entry.shape.len(), 1);
            } else {
                tensors += 1;
                if !file.starts_with("dense/") || file == "dense/exlr8-extra-vision.safetensors" {
                    continue;
                }
                assert!(!text.iter().any(|(key, _)| key == name), "{name}");
                text.push((name.clone(), entry.clone()));
            }
        }
        indexed.insert(file.clone(), h);
    }
    let ple = json(small["ple/exlr8-ple-L001.json"].as_str().expect("ple"));
    let ple = ple.as_object().expect("ple object");
    let dim = ple["dim"].as_u64().expect("dim") as usize;
    for (i, row) in ple["shard_rows"]
        .as_array()
        .expect("shard_rows")
        .iter()
        .enumerate()
    {
        let rows = row.as_u64().expect("rows") as usize;
        let name = format!(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
        );
        let entry = Entry {
            dtype: DType::BF16,
            shape: vec![rows, dim],
            start: 0,
            end: rows * dim * 2,
        };
        if let Some(slot) = text.iter_mut().find(|(key, _)| key == &name) {
            slot.1 = entry;
        } else {
            text.push((name, entry));
        }
    }

    let root = temp_root("pinned");
    for file in files.keys().filter(|key| key.starts_with("manifests/")) {
        std::fs::write(root.join(file), b"").expect("empty manifest placeholder");
    }
    let mut problem = Problem::new();
    let selected = source::profile(&root, None, &mut problem).expect("profile selects");
    assert_eq!("k3", selected);
    let selected_text = small["manifests/exlr8-manifest-k3.json"]
        .as_str()
        .expect("k3 manifest");
    source::validate_profile(&Document::parse(selected_text).unwrap(), &c)
        .expect("k3 profile validates");

    let map = Header::new(text);
    let stats = weights::admit(&c, Namespace::Conditional, &map, &mut problem)
        .expect("published text inventory admits");
    assert_eq!(1022, stats.tensors);
    let mut placed = Placement {
        names: &map,
        count: 0,
    };
    weights::walk_packed(
        &c,
        Namespace::Conditional,
        PackedPle::Bf16,
        &mut placed,
        &mut problem,
    )
    .expect("packed PLE walk binds");
    assert_eq!(stats.tensors, placed.count);

    for (profile, name) in ["k2", "bit250", "k3", "k4", "k4.5"].into_iter().enumerate() {
        let rel = format!(
            "manifests/exlr8-manifest-{name}.{}",
            if profile < 3 { "json" } else { "safetensors" }
        );
        let serialized = if profile < 3 {
            small[&rel].as_str().expect("json manifest").to_string()
        } else {
            headers[&rel]["__metadata__"]["manifest"]
                .as_str()
                .expect("packed manifest")
                .to_string()
        };
        let mut normalized = json(&serialized);
        if profile >= 3 {
            // upstream expects error.BadExlr8Metadata; the port's profiles
            // wrapper maps the metadata error to Error::Metadata
            assert_eq!(
                Document::parse(&serialized).err(),
                Some(ProfileError::Metadata)
            );
            let mut matrices = 0usize;
            let mut vectors = 0usize;
            let mut channels = 0usize;
            let payload = indexed.get(&rel).expect("payload header");
            for (target, entry) in payload {
                let dense = target.starts_with("dense.");
                let prefix = if dense { 5 } else { 7 };
                assert!(
                    dense || target.starts_with("experts."),
                    "unexpected overlay target {target}"
                );
                let layer: usize = target[prefix + 2..prefix + 5]
                    .parse()
                    .expect("layer digits");
                let base_file = if dense {
                    "dense/exlr8-dense.safetensors".to_string()
                } else {
                    format!("experts/exlr8-layer-{layer:03}.index.safetensors")
                };
                let base_name = if dense {
                    format!(
                        "model.language_model.layers.{layer}.{}",
                        &target[prefix + 6..]
                    )
                } else {
                    target[prefix + 6..].to_string()
                };
                let base = indexed
                    .get(&base_file)
                    .expect("indexed base header")
                    .get(&base_name)
                    .expect("MissingPublishedOverlayTarget");
                assert_eq!(base.dtype, entry.dtype);
                assert_eq!(base.shape, entry.shape);
                if dense && entry.shape.len() > 1 {
                    matrices += 1;
                } else if dense {
                    vectors += 1;
                } else {
                    channels += 1;
                }
            }
            assert_eq!((120, 80, 240), (matrices, vectors, channels));
            normalized.as_object_mut().expect("manifest object").insert(
                "format".to_string(),
                Value::String("exlr8-v2-manifest".to_string()),
            );
        }
        let doc = Document::parse(&serde_json::to_string(&normalized).unwrap())
            .expect("normalized manifest parses");
        source::validate_profile(&doc, &c).expect("profile describes release");
        let mut counts = [[0usize; 15]; 3];
        let mut raw: usize = 0;
        for l in 0..40 {
            let mask = source::selected_stores(&doc, l, 256, 4).expect("selected stores");
            let index = header(&headers[&format!("experts/exlr8-layer-{l:03}.index.safetensors")]);
            for e in 0..256 {
                for (p, proj) in [Proj::Gate, Proj::Up, Proj::Down].into_iter().enumerate() {
                    for u in 0..4 {
                        let store = doc.selected(l, Some(e), proj, u).expect("store selected");
                        let Store::Trellis(slot) = store else {
                            panic!("non-trellis store in published profile");
                        };
                        assert!(mask[usize::from(slot)]);
                        counts[p][usize::from(slot)] += 1;
                        raw = raw
                            .checked_add(store.unit_bytes(2048).expect("unit bytes"))
                            .expect("routed bytes fit");
                    }
                }
            }
            for (slot, stored) in mask.iter().enumerate().skip(1) {
                if !*stored {
                    continue;
                }
                let key = Store::Trellis(slot as u8).name();
                let sum = index
                    .get(&format!("{key}.checksum"))
                    .expect("checksum entry");
                assert_eq!(sum.dtype, DType::U64);
                assert_eq!(sum.shape, vec![256, 3, 4]);
                let pairs = index.get(&format!("{key}.index")).expect("pair entry");
                assert_eq!(pairs.dtype, DType::I64);
                assert_eq!(pairs.shape, vec![256, 3, 4, 2]);
                for (p, projection) in ["gate", "up", "down"].into_iter().enumerate() {
                    let chan = index
                        .get(&format!(
                            "{key}.{projection}.{}",
                            if p == 2 { "suh" } else { "svh" }
                        ))
                        .expect("channel entry");
                    let block = index
                        .get(&format!(
                            "{key}.{projection}.{}",
                            if p == 2 { "sv_block" } else { "su_block" }
                        ))
                        .expect("block entry");
                    assert_eq!(chan.dtype, DType::F16);
                    assert_eq!(chan.shape, vec![256, 512]);
                    assert_eq!(block.dtype, DType::F16);
                    assert_eq!(block.shape, vec![256, 16]);
                }
                let rel_width = format!("experts/exlr8-layer-{l:03}.{key}.safetensors");
                let file = &headers[&rel_width];
                let metadata = file["__metadata__"].as_object().expect("width metadata");
                let book = meta::definition_book(metadata["codebook"].as_str().expect("codebook"))
                    .expect("definition book");
                let spec = Trellis::init(slot as u8, book).expect("trellis spec");
                let want_book = if profile < 3 {
                    Codebook::Mul1
                } else {
                    Codebook::Pmul1xF16
                };
                assert_eq!(spec.book, want_book);
                let h = header(file);
                let unit_bytes = Store::Trellis(slot as u8)
                    .unit_bytes(2048)
                    .expect("unit bytes");
                for projection in ["gate", "up", "down"] {
                    let tensor = h
                        .get(&format!("trellis.{projection}.{}", book.name()))
                        .expect("trellis tensor");
                    assert_eq!(tensor.dtype, DType::U8);
                    assert_eq!(tensor.shape.len(), 1);
                    assert_eq!(256 * 4 * unit_bytes, tensor.shape[0]);
                }
            }
        }
        if profile == 1 {
            for projection in &counts[..2] {
                assert_eq!(30720, projection[4]);
                assert_eq!(10240, projection[6]);
            }
            assert_eq!(40960, counts[2][6]);
        } else {
            let width = [4usize, 0, 6, 8, 9][profile];
            for projection in &counts {
                assert_eq!(40960, projection[width]);
            }
        }
        // upstream prints routed_bytes; keep the audit bounded and warn-free
        assert!(raw > 0);
    }
    let _ = tensors;
    let _ = (&mut c, &mut problem);
    let _ = std::fs::remove_dir_all(&root);
    // keep UnsupportedQwen4 and WeightsError imports tied to the Sink signature
    let _: Option<UnsupportedQwen4> = None;
    let _: Option<WeightsError> = None;
}

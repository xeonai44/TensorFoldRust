//! Host walks for the DeepSeek V4.1 published-metadata admission:
//! `zig/src/families/deepseek_v41/metal/published_admission_test.zig` (15
//! walks), plus the inline host walks of `metal/exl3_lane.zig`, `metal/weights.zig`
//! (`fp8ProjectionShapes`), `metal/weights_exl3_test.zig`'s backing-buffer
//! walk. Fixtures are copied byte-identically into
//! `tests/fixtures/published-admission/` from `zig/tests/fixtures/dsv41-published/`.
//!
//! Labelled adaptations: `Pack` is rebuilt from the published tensors JSON
//! (`serde_json::Value`) instead of Zig's leaky arena tree, so edits to a
//! tensor's dtype/shape reconstruct the metadata pack; `Loader` places into
//! an owned arena byte slice instead of a Metal buffer; the final synthetic
//! F32 file walk writes a real `model.safetensors` under a per-test temp
//! directory and opens it through `Pack::open`.

use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};
use tensorfold_core::DType;
use tensorfold_core::exl3_format::Codebook;
use tensorfold_core::exl3_layout;
use tensorfold_core::exl3_projection;

use crate::config::{Config, Format};
use crate::metal_admission_host::*;
use crate::names::{self, ExpertProj, NativeSpec, Slice, Store};
use crate::pack::Pack;
use crate::projection::{self, Projection};

const EXL3_CONFIG: &str = include_str!("../tests/fixtures/published-admission/exl3-config.json");
const FP8_CONFIG: &str = include_str!("../tests/fixtures/published-admission/fp8-config.json");
const EXL3_TENSORS: &str = include_str!("../tests/fixtures/published-admission/exl3-tensors.json");
const FP8_TENSORS: &str = include_str!("../tests/fixtures/published-admission/fp8-tensors.json");

const QUERY: &str = "layers.0.attn.wq_a";
const PARAM: &str = "layers.1.engram.q_weight";

fn config(exl3: bool) -> Config {
    Config::parse(if exl3 { EXL3_CONFIG } else { FP8_CONFIG }).expect("published config parses")
}

fn tensors(exl3: bool) -> Value {
    serde_json::from_str(if exl3 { EXL3_TENSORS } else { FP8_TENSORS })
        .expect("published tensors JSON")
}

/// Rebuild a metadata-only `Pack` from a tensors JSON tree, grouping entries
/// by shard and recomputing each entry's byte extent from dtype and shape
/// (upstream's `recount`).
fn build_pack(v: &Value) -> Pack {
    type ShardEntry = (String, String, Vec<u64>, u64, u64);
    let mut shards: std::collections::BTreeMap<String, Vec<ShardEntry>> =
        std::collections::BTreeMap::new();
    let map = v
        .get("tensors")
        .and_then(Value::as_object)
        .expect("tensors object");
    for (name, t) in map {
        let dtype = t.get("dtype").and_then(Value::as_str).expect("dtype");
        let dt = DType::parse(dtype).expect("known dtype");
        let shape: Vec<u64> = t
            .get("shape")
            .and_then(Value::as_array)
            .expect("shape")
            .iter()
            .map(|x| x.as_u64().expect("dim"))
            .collect();
        let mut nbytes = dt.size() as u64;
        for d in &shape {
            nbytes *= *d;
        }
        let shard = t.get("shard").and_then(Value::as_str).expect("shard");
        let entry = shards.entry(shard.to_owned()).or_default();
        let base: u64 = entry.last().map_or(0, |e| e.4);
        entry.push((name.clone(), dtype.to_owned(), shape, base, base + nbytes));
    }
    let mut p = Pack::new();
    for (shard, entries) in shards {
        let mut obj = serde_json::Map::new();
        let mut total = 0u64;
        for (name, dtype, shape, start, end) in entries {
            total = total.max(end);
            obj.insert(
                name,
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header = Value::Object(obj).to_string();
        p.add_header(&shard, &header, total)
            .expect("metadata header admits");
    }
    p
}

fn pack(exl3: bool) -> Pack {
    build_pack(&tensors(exl3))
}

fn tensor_mut<'a>(v: &'a mut Value, name: &str) -> &'a mut Value {
    v.get_mut("tensors")
        .and_then(Value::as_object_mut)
        .and_then(|m| m.get_mut(name))
        .expect("fixture tensor")
}

fn param_spec(c: &Config) -> NativeSpec {
    NativeSpec {
        suffix: "engram.q_weight",
        store: Store::Param,
        shape: [c.hc_mult, c.hidden],
        rank: 2,
        slice: Slice::Whole,
    }
}

/// Mirrors `metal/published_admission_test.zig:89` "published admission:
/// actual config formats and default drafts predicate, without a device".
#[test]
fn published_admission_actual_config_formats_and_default_drafts_predicate() {
    let exl3 = config(true);
    let fp8 = config(false);
    assert_eq!(Format::Exl3, exl3.format);
    assert_eq!(Format::ReleaseFp8, fp8.format);
    assert_eq!(3, exl3.mtp_layers);
    pipelines_check(&exl3).expect("exl3 config passes fixed kernel shapes");
    pipelines_check(&fp8).expect("fp8 config passes fixed kernel shapes");
    assert_eq!(Err(Error::DsparkOnExl3), check_drafts(&exl3, true));
    check_drafts(&exl3, false).unwrap();
    check_drafts(&fp8, true).unwrap();
    let mut no_mtp = exl3.clone();
    no_mtp.mtp_layers = 0;
    check_drafts(&no_mtp, true).unwrap();
    assert_eq!(Err(Error::NoDspark), dspark_load_admission(&no_mtp));
    assert_eq!(Err(Error::DsparkOnExl3), dspark_load_admission(&exl3));
}

/// Mirrors `metal/published_admission_test.zig:107` "published admission:
/// EXL3 groups keep real mixed widths instead of a four-bit fallback".
#[test]
fn published_admission_exl3_groups_keep_real_mixed_widths() {
    let p = pack(true);
    let c = config(true);
    let mut l = Loader::new(&p);
    let cases = [
        (QUERY, c.hidden, c.q_lora, 8u16),
        ("layers.0.ffn.experts.0.w1", c.hidden, c.expert_width, 5),
        ("head", c.hidden, c.vocab, 12),
    ];
    for (name, k, n, halves) in cases {
        let stored = projection::trellis_group(&p, name).expect("trellis group");
        assert!(matches!(stored, Projection::Exl3 { .. }));
        let placed = weights_exl3_group(&mut l, name, k, n).expect("group places");
        assert_eq!(halves, placed.halves);
        assert_eq!(Codebook::Mul1, placed.book);
        assert!(!placed.signs);
    }
}

/// Mirrors `metal/published_admission_test.zig:127` "published admission:
/// release keeps FP8 projections and its stored MXFP4 expert".
#[test]
fn published_admission_release_keeps_fp8_projections_and_mxfp4_expert() {
    let p = pack(false);
    let c = config(false);
    let mut l = Loader::new(&p);
    let dense = projection::read(&p, QUERY).unwrap();
    assert!(matches!(dense, Projection::Fp8Block { .. }));
    let placed = l.fp8("layers.0", "attn.wq_a", c.hidden, c.q_lora).unwrap();
    assert_eq!(c.hidden, placed.k);
    assert_eq!(c.q_lora, placed.n);
    let expert = projection::read(&p, "layers.0.ffn.experts.0.w1").unwrap();
    let Projection::Mxfp4 { k, n, .. } = expert else {
        panic!("stored MXFP4 expert");
    };
    assert_eq!(c.hidden as usize, k);
    assert_eq!(c.expert_width as usize, n);
    l.mxfp4("layers.0", 0, ExpertProj::W1, &c).unwrap();
    assert_eq!(
        Err(Error::UnsupportedProjection),
        weights_exl3_group(&mut l, QUERY, c.hidden, c.q_lora)
    );
    let other = pack(true);
    let mut exl3_loader = Loader::new(&other);
    assert_eq!(
        Err(Error::UnsupportedProjection),
        exl3_loader.fp8("layers.0", "attn.wq_a", c.hidden, c.q_lora)
    );
}

/// Mirrors `metal/published_admission_test.zig:149` "published admission:
/// config-derived group capacity and Hadamard shape refusals".
#[test]
fn published_admission_config_capacity_and_hadamard_refusals() {
    let mut c = config(true);
    c.o_groups = MAX_GROUPS + 1;
    assert_eq!(Err(Error::UnsupportedShape), exl3_lane_check(&c));
    let dummy = Pack::new();
    let mut l = Loader::new(&dummy);
    assert_eq!(
        Err(Error::UnsupportedShape),
        weights_exl3_place(&mut l, "layers.0", &c, 0)
    );
    let mut c = config(true);
    c.q_lora += 1;
    assert_eq!(Err(Error::UnsupportedExl3Shape), exl3_lane_check(&c));
}

/// Mirrors `metal/published_admission_test.zig:160` "published admission:
/// real group with varied storage, shape and unsupported width".
#[test]
fn published_admission_real_group_varied_storage_shape_and_width() {
    let base = tensors(true);
    let c = config(true);
    {
        let p = build_pack(&base);
        let mut l = Loader::new(&p);
        assert_eq!(
            Err(Error::BadProjectionShape),
            weights_exl3_group(&mut l, QUERY, c.hidden + 128, c.q_lora)
        );
    }
    {
        let mut v = base.clone();
        tensor_mut(&mut v, &format!("{QUERY}.trellis"))["dtype"] = json!("BF16");
        let p = build_pack(&v);
        let mut l = Loader::new(&p);
        assert_eq!(
            Err(Error::BadTrellis),
            weights_exl3_group(&mut l, QUERY, c.hidden, c.q_lora)
        );
    }
    for (words, want) in [
        (20u64, Error::BadTrellis),
        (72, Error::UnsupportedExl3Width),
    ] {
        let mut v = base.clone();
        tensor_mut(&mut v, &format!("{QUERY}.trellis"))["shape"][2] = json!(words);
        let p = build_pack(&v);
        let mut l = Loader::new(&p);
        assert_eq!(
            Err(want),
            weights_exl3_group(&mut l, QUERY, c.hidden, c.q_lora)
        );
    }
}

/// Mirrors `metal/published_admission_test.zig:180` "published admission: a
/// removed required trellis never becomes an implicit fallback".
#[test]
fn published_admission_removed_trellis_never_falls_back() {
    let mut v = tensors(true);
    let removed = v
        .get_mut("tensors")
        .and_then(Value::as_object_mut)
        .and_then(|m| m.remove(&format!("{QUERY}.trellis")));
    assert!(removed.is_some());
    let p = build_pack(&v);
    let c = config(true);
    let mut l = Loader::new(&p);
    assert_eq!(
        Err(Error::MissingTensor),
        weights_exl3_group(&mut l, QUERY, c.hidden, c.q_lora)
    );
}

/// Mirrors `metal/published_admission_test.zig:189` "published admission:
/// real scales with one malformed dimension or an ambiguous sibling".
#[test]
fn published_admission_scales_malformed_or_ambiguous() {
    let base = tensors(true);
    let c = config(true);
    {
        let mut v = base.clone();
        let dim = tensor_mut(&mut v, &format!("{QUERY}.suh"))["shape"][0]
            .as_u64()
            .unwrap();
        tensor_mut(&mut v, &format!("{QUERY}.suh"))["shape"][0] = json!(dim - 1);
        let p = build_pack(&v);
        let mut l = Loader::new(&p);
        assert_eq!(
            Err(Error::BadScales),
            weights_exl3_group(&mut l, QUERY, c.hidden, c.q_lora)
        );
    }
    let mut v = base.clone();
    v.get_mut("tensors")
        .and_then(Value::as_object_mut)
        .unwrap()
        .insert(
            format!("{QUERY}.su"),
            json!({
                "dtype": "I16",
                "shape": [c.hidden / 16],
                "shard": "model-00001-of-00041.safetensors",
            }),
        );
    let p = build_pack(&v);
    let mut l = Loader::new(&p);
    assert_eq!(
        Err(Error::AmbiguousScales),
        weights_exl3_group(&mut l, QUERY, c.hidden, c.q_lora)
    );
}

/// Mirrors `metal/published_admission_test.zig:208` "published admission:
/// biased trellis and malformed or incompatible marker metadata".
#[test]
fn published_admission_biased_trellis_and_marker_metadata() {
    let base = tensors(true);
    let c = config(true);
    {
        let mut v = base.clone();
        let bias = tensor_mut(&mut v, &format!("{QUERY}.svh")).clone();
        let mut bias = bias;
        bias.as_object_mut().unwrap().remove("shard");
        bias.as_object_mut().unwrap().insert(
            "shard".to_owned(),
            json!("model-00001-of-00041.safetensors"),
        );
        v.get_mut("tensors")
            .and_then(Value::as_object_mut)
            .unwrap()
            .insert(format!("{QUERY}.bias"), bias);
        let p = build_pack(&v);
        let mut l = Loader::new(&p);
        assert_eq!(
            Err(Error::UnsupportedBias),
            weights_exl3_group(&mut l, QUERY, c.hidden, c.q_lora)
        );
    }
    {
        let mut v = base.clone();
        tensor_mut(&mut v, &format!("{QUERY}.mul1"))["shape"] = json!([1]);
        let p = build_pack(&v);
        let mut l = Loader::new(&p);
        assert_eq!(
            Err(Error::BadMarker),
            weights_exl3_group(&mut l, QUERY, c.hidden, c.q_lora)
        );
    }
    {
        let name = "layers.0.ffn.experts.0.w1";
        let mut v = base.clone();
        let obj = v.get_mut("tensors").and_then(Value::as_object_mut).unwrap();
        let marker = obj.remove(&format!("{name}.mul1")).expect("mul1 marker");
        obj.insert(format!("{name}.mcg"), marker);
        let p = build_pack(&v);
        let mut l = Loader::new(&p);
        assert_eq!(
            Err(Error::BadMarker),
            weights_exl3_group(&mut l, name, c.hidden, c.expert_width)
        );
    }
}

/// Mirrors `metal/published_admission_test.zig:239` "published admission:
/// native parameters remain BF16, F16 param variant is refused".
#[test]
fn published_admission_native_parameters_remain_bf16() {
    for exl3 in [true, false] {
        let base = tensors(exl3);
        let c = config(exl3);
        let p = build_pack(&base);
        let info = p.get(PARAM).unwrap();
        assert!(info.is(DType::BF16, &[c.hc_mult as usize, c.hidden as usize]));
        let mut l = Loader::new(&p);
        l.native("layers.1", param_spec(&c)).unwrap();
        assert_eq!(IntoMode::Raw, l.items[0].into);

        let mut v = base.clone();
        let dim = tensor_mut(&mut v, PARAM)["shape"][0].as_u64().unwrap();
        tensor_mut(&mut v, PARAM)["shape"][0] = json!(dim + 1);
        let p = build_pack(&v);
        let mut l = Loader::new(&p);
        assert_eq!(
            Err(Error::BadNativeTensor),
            l.native("layers.1", param_spec(&c))
        );

        // A synthetic dtype variant selects exact narrowing; this is not a
        // published F32 payload claim.
        let mut v = base.clone();
        tensor_mut(&mut v, PARAM)["dtype"] = json!("F32");
        let p = build_pack(&v);
        let mut l = Loader::new(&p);
        l.native("layers.1", param_spec(&c)).unwrap();
        assert_eq!(
            IntoMode::Bf16Exact,
            l.items.last().expect("queued native").into
        );

        let mut v = base.clone();
        tensor_mut(&mut v, PARAM)["dtype"] = json!("F16");
        let p = build_pack(&v);
        let mut l = Loader::new(&p);
        assert_eq!(
            Err(Error::UnsupportedNative),
            l.native("layers.1", param_spec(&c))
        );
    }
}

/// Mirrors `metal/published_admission_test.zig:265` "published admission:
/// real router gate and bias keep each pack's accepted native dtype".
#[test]
fn published_admission_router_gate_and_bias_dtypes() {
    for exl3 in [true, false] {
        let p = pack(exl3);
        let c = config(exl3);
        let specs = names::block_natives(&c, 0).unwrap();
        let mut l = Loader::new(&p);
        let mut checked = 0usize;
        for spec in specs.items() {
            let gate = spec.suffix == "ffn.gate.weight";
            let bias = spec.suffix == "ffn.gate.bias";
            if !gate && !bias {
                continue;
            }
            let info = p.need(&format!("layers.0.{}", spec.suffix)).unwrap();
            let dtype = if exl3 {
                DType::F16
            } else if gate {
                DType::BF16
            } else {
                DType::F32
            };
            assert_eq!(dtype, info.dtype);
            l.native("layers.0", *spec).unwrap();
            checked += 1;
        }
        assert_eq!(2, checked);
    }
}

/// Mirrors `metal/published_admission_test.zig:287` "published admission: top
/// native facts and malformed variants refuse before device access".
#[test]
fn published_admission_top_native_facts_refuse_malformed() {
    for exl3 in [true, false] {
        let c = config(exl3);
        for name in ["embed.weight", "norm.weight", "head.weight"] {
            if exl3 && name == "head.weight" {
                continue;
            }
            let base = tensors(exl3);
            let p = build_pack(&base);
            let info = p.get(name).unwrap();
            let shape: Vec<usize> = if name == "norm.weight" {
                vec![c.hidden as usize]
            } else {
                vec![c.vocab as usize, c.hidden as usize]
            };
            assert!(info.is(DType::BF16, &shape));
            let mut v = base;
            let dim = tensor_mut(&mut v, name)["shape"][0].as_u64().unwrap();
            tensor_mut(&mut v, name)["shape"][0] = json!(dim + 1);
            let p = build_pack(&v);
            assert_eq!(Err(Error::BadNativeTensor), load_top_validate(&p, &c));
        }
    }
}

/// Mirrors `metal/published_admission_test.zig:307` "published admission:
/// descriptor stride and scratch arithmetic reject before device access".
#[test]
fn published_admission_descriptor_stride_and_scratch_arithmetic() {
    let p = pack(true);
    let c = config(true);
    let mut l = Loader::new(&p);
    let placed = weights_exl3_group(&mut l, QUERY, c.hidden, c.q_lora).unwrap();
    let mut m = HostMatrix {
        k: placed.k as usize,
        n: placed.n as usize,
        halves: placed.halves,
        book: placed.book,
        tile_k_stride: 0,
        tile_n_stride: 1,
    };
    assert_eq!(Err(Error::InvalidExl3Stride), m.descriptor());
    m.tile_n_stride = usize::MAX - 1;
    assert_eq!(Err(Error::Overflow), m.descriptor());
    assert_eq!(
        Err(Error::InvalidExl3Rows),
        exl3_projection::scratch_bytes(c.hidden as usize, c.q_lora as usize, 0)
            .map_err(Error::from)
    );
    assert_eq!(
        Err(Error::Overflow),
        exl3_projection::scratch_bytes(0xffffff80, 0xffffff80, 0xffffff80).map_err(Error::from)
    );
}

/// Mirrors `metal/published_admission_test.zig:330` "published admission:
/// mapped shard capacity includes the arena, with one excess shard negative".
#[test]
fn published_admission_mapped_shard_capacity() {
    let p = pack(true);
    let mut l = Loader::new(&p);
    for i in 0..u32::from(MAX_SHARD_BACKING) {
        l.note(0x1000 + i * 16).unwrap();
    }
    l.note(0x1000).unwrap();
    assert_eq!(MAX_SHARD_BACKING, l.nback);
    assert_eq!(Err(Error::TooManyBackingBuffers), l.note(0x2000));
}

/// Mirrors `metal/published_admission_test.zig:340` "published admission:
/// synthetic marker value control, published marker payload is unavailable".
#[test]
fn published_admission_marker_value_control() {
    let p = pack(true);
    let c = config(true);
    let mut l = Loader::new(&p);
    let mut placed = weights_exl3_group(&mut l, QUERY, c.hidden, c.q_lora).unwrap();
    placed.marker = Some(Place { buf: None, off: 0 });
    let mut bytes = exl3_layout::MARKER_MUL1.to_le_bytes();
    check_marker(placed, &bytes).unwrap();
    bytes[0] ^= 1;
    assert_eq!(Err(Error::BadMarker), check_marker(placed, &bytes));
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tf-dsv41-published-{tag}-{}-{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Mirrors `metal/published_admission_test.zig:354` "published admission:
/// synthetic F32 exactness control, published parameters do not select it".
#[test]
fn published_admission_synthetic_f32_exactness_control() {
    let dir = temp_dir("f32");
    let head = "{\"p\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    let mut bytes = vec![0u8; 8 + head.len() + 4];
    bytes[..8].copy_from_slice(&(head.len() as u64).to_le_bytes());
    bytes[8..8 + head.len()].copy_from_slice(head.as_bytes());
    bytes[8 + head.len()..].copy_from_slice(&0x3f800001u32.to_le_bytes());
    let path = dir.join("model.safetensors");
    std::fs::write(&path, &bytes).unwrap();

    let p = Pack::open(&dir).unwrap();
    let mut l = Loader::new(&p);
    let placed = l
        .add(p.need("p").unwrap(), IntoMode::Bf16Exact, ALIGN_RAW)
        .unwrap();
    let mut out = vec![0u8; l.size];
    assert_eq!(Err(Error::InexactNative), l.fill(&mut out));

    bytes[8 + head.len()..].copy_from_slice(&0x3f800000u32.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    let p = Pack::open(&dir).unwrap();
    let mut l = Loader::new(&p);
    l.add(p.need("p").unwrap(), IntoMode::Bf16Exact, ALIGN_RAW)
        .unwrap();
    l.fill(&mut out).unwrap();
    let got = u16::from_le_bytes(out[placed.off..placed.off + 2].try_into().unwrap());
    assert_eq!(0x3f80, got);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Mirrors `metal/exl3_lane.zig:109` "an EXL3 config's scratch holds its
/// widest launch and the release's takes none".
#[test]
fn exl3_lane_scratch_holds_widest_launch() {
    let mut c = Config::default();
    let release = Config {
        format: Format::ReleaseFp8,
        ..Config::default()
    };
    assert_eq!(0, exl3_lane_scratch_bytes(&release).unwrap());
    exl3_lane_check(&c).unwrap();
    let widest = 16 * 5120 * 2 + 16 * c.vocab as usize * 4;
    assert!(exl3_lane_scratch_bytes(&c).unwrap() >= widest);
    c.q_lora = 1200;
    assert_eq!(Err(Error::UnsupportedExl3Shape), exl3_lane_check(&c));
    assert_eq!(
        Err(Error::UnsupportedExl3Shape),
        exl3_lane_scratch_bytes(&c)
    );
}

/// Mirrors `metal/weights.zig:423` "fp8 projection shapes omit indexer on
/// non-index layers and include it when present".
#[test]
fn weights_fp8_projection_shapes_omit_or_include_indexer() {
    let fp8 = |k, n| Fp8 { k, n };
    let mut l = LayerShapes {
        wq_a: fp8(16, 32),
        wkv: fp8(16, 64),
        wq_b: fp8(32, 96),
        wo_b: fp8(64, 16),
        shared: [fp8(16, 128); 3],
        ix_wq_b: None,
    };
    let (out, len) = l.fp8_projection_shapes();
    let non_index = &out[..len];
    assert_eq!(6, non_index.len());
    for sh in non_index {
        assert_ne!("ix_wq_b", sh.name);
    }
    assert_eq!("shared w2", non_index[5].name);

    l.ix_wq_b = Some(fp8(32, 256));
    let (out, len) = l.fp8_projection_shapes();
    let indexed = &out[..len];
    assert_eq!(7, indexed.len());
    assert_eq!("ix_wq_b", indexed[6].name);
    assert_eq!(256, indexed[6].w.n);
}

/// Mirrors `metal/weights_exl3_test.zig:242` "backing buffer limit reserves
/// arena slot: seven shards fit, eighth is refused".
#[test]
fn weights_exl3_backing_buffer_limit_reserves_arena_slot() {
    let p = Pack::new();
    let mut l = Loader::new(&p);
    let shards: Vec<u32> = (0..MAX_BACKING)
        .map(|i| 0x1010 + u32::from(i) * 0x10)
        .collect();
    for s in &shards[..MAX_SHARD_BACKING as usize] {
        l.note(*s).unwrap();
    }
    l.note(shards[2]).unwrap();
    assert_eq!(MAX_SHARD_BACKING, l.nback);
    assert_eq!(
        Err(Error::TooManyBackingBuffers),
        l.note(shards[MAX_SHARD_BACKING as usize])
    );
    // setBacking's host bookkeeping: arena slot 0, then the noted shards.
    let mut backing: Vec<u32> = vec![0x1000];
    backing.extend_from_slice(&l.back_ids);
    assert_eq!(MAX_BACKING as usize, backing.len());
    assert_eq!(0x1000, backing[0]);
    for (s, b) in shards[..MAX_SHARD_BACKING as usize]
        .iter()
        .zip(&backing[1..])
    {
        assert_eq!(s, b);
    }
}

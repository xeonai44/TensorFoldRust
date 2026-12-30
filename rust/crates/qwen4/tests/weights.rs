//! Header-only walks over the Qwen4 weight census: the exact tensor map
//! before a backend opens or allocates.
//!
//! Port of `zig/src/families/qwen4/weights_test.zig` (152 lines).

use tensorfold_qwen4::config::{self, Config};
use tensorfold_qwen4::fields::Problem;
use tensorfold_qwen4::weights::{self, Header, PackedPle, Sink, Stats, Want};
use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::safetensors::Entry;

const TINY: &[u8] = include_bytes!("fixtures/tiny-dense.json");
const RELEASED: &[u8] = include_bytes!("fixtures/released-dense.json");

fn entry(dtype: DType, dims: &[usize]) -> Entry {
    let mut end = dtype.size();
    for d in dims {
        end *= d;
    }
    Entry {
        dtype,
        shape: dims.to_vec(),
        start: 0,
        end,
    }
}

/// The ordered header map the walks build and mutate (upstream's
/// `st.Header`).
#[derive(Default, Clone)]
struct Map(Vec<(String, Entry)>);

impl Map {
    fn put(&mut self, name: &str, e: Entry) {
        if let Some(slot) = self.0.iter_mut().find(|(k, _)| k == name) {
            slot.1 = e;
        } else {
            self.0.push((name.to_string(), e));
        }
    }

    fn get(&self, name: &str) -> Option<&Entry> {
        self.0.iter().find(|(k, _)| k == name).map(|(_, e)| e)
    }

    fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    fn remove(&mut self, name: &str) -> bool {
        let before = self.0.len();
        self.0.retain(|(k, _)| k != name);
        self.0.len() != before
    }

    fn header(&self) -> Header {
        Header::new(self.0.clone())
    }
}

/// The walk's sink: one header entry per want, keyed by stem (the matrix
/// roles with their `.weight` suffix), the role's dtype.
struct MapSink<'a> {
    map: &'a mut Map,
}

impl Sink for MapSink<'_> {
    fn take(
        &mut self,
        name: &str,
        w: Want,
        _p: &mut Problem,
    ) -> Result<(), weights::WeightsError> {
        let matrix = matches!(
            w.role,
            tensorfold_qwen4::weights::Role::Matrix | tensorfold_qwen4::weights::Role::Embedding
        );
        let key = format!("{name}{}", if matrix { ".weight" } else { "" });
        let dtype = match w.role {
            tensorfold_qwen4::weights::Role::IntegerVector => DType::I64,
            tensorfold_qwen4::weights::Role::Fp8Table => DType::F8E4M3,
            _ => DType::BF16,
        };
        self.map.put(&key, entry(dtype, &w.shape.dims[..w.shape.rank as usize]));
        Ok(())
    }
}

fn tiny() -> Config {
    config::parse(TINY, &mut Problem::new()).expect("the tiny fixture admits")
}

fn released() -> Config {
    config::parse(RELEASED, &mut Problem::new()).expect("the released fixture admits")
}

#[test]
fn exact_dense_hc_gdn_qsa_ple_names_and_dimensions_leftovers_refused() {
    // upstream weights_test.zig:29's test
    let c = tiny();
    let mut p = Problem::new();
    let mut map = Map::default();
    weights::walk(
        &c,
        weights::Namespace::Causal,
        &mut MapSink { map: &mut map },
        &mut p,
    )
    .unwrap();
    let stats: Stats = weights::admit(&c, weights::Namespace::Causal, &map.header(), &mut p).unwrap();
    assert_eq!(map.0.len(), stats.tensors);
    assert_eq!(map.get("model.layers.0.mlp.gate_proj.weight").unwrap().shape[..2], [32, 16]);
    assert_eq!(map.get("model.layers.1.self_attn.q_proj.weight").unwrap().shape[..2], [32, 16]);
    assert_eq!(
        map.get("model.layers.0.ple.ple_embedding.ngram_embedding.weight")
            .unwrap()
            .shape[..2],
        [88, 4]
    );
    map.put("model.layers.0.mlp.experts.weight", entry(DType::BF16, &[2, 32, 16]));
    assert!(weights::admit(&c, weights::Namespace::Causal, &map.header(), &mut p).is_err());
    assert_eq!(p.name(), "model.layers.0.mlp.experts.weight");
}

#[test]
fn stored_mlx_and_modelopt_layouts_cannot_be_reinterpreted() {
    // upstream weights_test.zig:46's test
    let mut map = Map::default();
    let mut p = Problem::new();
    let mut w = Want {
        role: tensorfold_qwen4::weights::Role::Matrix,
        shape: tensorfold_qwen4::weights::Shape {
            rank: 2,
            dims: [8, 64, 1],
        },
        recipe: tensorfold_qwen4::quant::Recipe {
            format: tensorfold_qwen4::quant::Format::Mlx4,
            group: 32,
        },
    };
    map.put("p.weight", entry(DType::U32, &[8, 8]));
    map.put("p.scales", entry(DType::BF16, &[8, 2]));
    map.put("p.biases", entry(DType::BF16, &[8, 2]));
    weights::headers("p", w, &map.header(), &mut p).unwrap();
    w.recipe.format = tensorfold_qwen4::quant::Format::Mlx8;
    assert!(weights::headers("p", w, &map.header(), &mut p).is_err());
    map.put("p.weight", entry(DType::U32, &[8, 16]));
    weights::headers("p", w, &map.header(), &mut p).unwrap();
    w.recipe = tensorfold_qwen4::quant::Recipe {
        format: tensorfold_qwen4::quant::Format::Fp8,
        group: 0,
    };
    map.put("p.weight", entry(DType::F8E4M3, &[8, 64]));
    map.put("p.weight_scale", entry(DType::F32, &[]));
    weights::headers("p", w, &map.header(), &mut p).unwrap();
    w.recipe = tensorfold_qwen4::quant::Recipe {
        format: tensorfold_qwen4::quant::Format::Nvfp4,
        group: 16,
    };
    map.put("p.weight", entry(DType::U8, &[8, 32]));
    map.put("p.weight_scale", entry(DType::F8E4M3, &[8, 4]));
    map.put("p.weight_scale_2", entry(DType::F32, &[1]));
    weights::headers("p", w, &map.header(), &mut p).unwrap();
    map.put("p.weight_scale", entry(DType::F8E8M0, &[8, 4]));
    assert!(weights::headers("p", w, &map.header(), &mut p).is_err());
    assert_eq!(p.name(), "p.weight_scale");
}

#[test]
fn the_released_checkpoints_vision_tower_and_mtp_layers_stay_unread_nothing_else() {
    // upstream weights_test.zig:74's test
    let mut c = released();
    let mut p = Problem::new();
    let mut map = Map::default();
    weights::walk(
        &c,
        weights::Namespace::Conditional,
        &mut MapSink { map: &mut map },
        &mut p,
    )
    .unwrap();
    let lexical = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight";
    assert!(map.get(lexical).is_none());
    map.put("model.visual.blocks.0.attn.qkv.weight", entry(DType::BF16, &[24, 8]));
    map.put("mtp.layers.0.mlp.gate_proj.weight", entry(DType::BF16, &[32, 16]));
    weights::admit(&c, weights::Namespace::Conditional, &map.header(), &mut p).unwrap();
    c.mtp_layers = 0;
    assert!(weights::admit(&c, weights::Namespace::Conditional, &map.header(), &mut p).is_err());
    assert_eq!(p.name(), "mtp.layers.0.mlp.gate_proj.weight");
    c.mtp_layers = 1;
    c.vision = false;
    assert!(weights::admit(&c, weights::Namespace::Conditional, &map.header(), &mut p).is_err());
    assert_eq!(p.name(), "model.visual.blocks.0.attn.qkv.weight");
}

#[test]
fn packed_ple_admission_checks_each_numbered_shard_against_the_declared_uniform_rows() {
    // upstream weights_test.zig:97's test
    let mut map = Map::default();
    let name = "model.layers.0.ple.ple_embedding.ngram_embedding.shard_3.weight";
    let w = Want {
        role: tensorfold_qwen4::weights::Role::Fp8Table,
        shape: tensorfold_qwen4::weights::Shape {
            rank: 2,
            dims: [32, 4, 1],
        },
        recipe: tensorfold_qwen4::quant::Recipe::default(),
    };
    let mut problem = Problem::new();
    map.put(name, entry(DType::F8E4M3, &[32, 4]));
    weights::headers(name, w, &map.header(), &mut problem).unwrap();
    map.put(name, entry(DType::F8E4M3, &[31, 4]));
    let err = weights::headers(name, w, &map.header(), &mut problem).unwrap_err();
    assert!(matches!(err, weights::WeightsError::Moe(_)));
    assert!(problem.name().starts_with(name));
}

#[test]
fn packed_bf16_ple_requires_every_shard_in_bf16_and_no_invented_scale() {
    // upstream weights_test.zig:112's test
    let mut c = tiny();
    c.experts = 256;
    c.ngram_parts = 2;
    let mut p = Problem::new();
    let mut map = Map::default();
    weights::walk_packed(
        &c,
        weights::Namespace::Causal,
        PackedPle::Bf16,
        &mut MapSink { map: &mut map },
        &mut p,
    )
    .unwrap();
    let table = "model.layers.0.ple.ple_embedding.ngram_embedding";
    let name = format!("{table}.shard_1.weight");
    assert_eq!(
        weights::admit(&c, weights::Namespace::Causal, &map.header(), &mut p)
            .unwrap()
            .packed_ple,
        PackedPle::Bf16
    );
    assert!(!map.contains(&format!("{table}.weight_scale")));
    let actual = map.get(&name).unwrap().clone();
    let dims = actual.shape.clone();
    map.put(&name, entry(DType::F8E4M3, &dims));
    assert!(weights::admit(&c, weights::Namespace::Causal, &map.header(), &mut p).is_err());
    assert!(p.name().starts_with(&name));
}

#[test]
fn split_shared_projections_admit_and_the_separate_router_gate_is_retained() {
    // upstream weights_test.zig:133's test
    let mut c = tiny();
    c.experts = 256;
    c.ngram_parts = 2;
    let mut p = Problem::new();
    let mut map = Map::default();
    weights::walk_layout(
        &c,
        weights::Namespace::Causal,
        PackedPle::Bf16,
        tensorfold_qwen4::weights::SharedExpert::Tfp6,
        &mut MapSink { map: &mut map },
        &mut p,
    )
    .unwrap();
    let gate = "model.layers.0.mlp.shared_expert_gate.weight";
    let shared = "model.layers.0.mlp.shared_expert.gate_proj.weight";
    let stats = weights::admit_layout(
        &c,
        weights::Namespace::Causal,
        &map.header(),
        tensorfold_qwen4::weights::SharedExpert::Tfp6,
        &mut p,
    )
    .unwrap();
    assert_eq!(
        stats.shared_expert,
        tensorfold_qwen4::weights::SharedExpert::Tfp6
    );
    assert!(weights::admit(&c, weights::Namespace::Causal, &map.header(), &mut p).is_err());
    assert_eq!(p.name(), shared);
    assert!(map.remove(gate));
    assert!(weights::admit_layout(
        &c,
        weights::Namespace::Causal,
        &map.header(),
        tensorfold_qwen4::weights::SharedExpert::Tfp6,
        &mut p
    )
    .is_err());
    assert_eq!(p.name(), gate);
}

#[test]
fn mtp_heads_31_tensors_are_admitted_and_missing_or_reencoded_ones_are_named() {
    // upstream mtp_weights_test.zig:34's test
    let text =
        tensorfold_qwen4::mtp_fixture::config(r#""mtp_num_hidden_layers": 1"#).unwrap();
    let mut p = Problem::new();
    let c = config::parse(text.as_bytes(), &mut p).expect("the routed fixture admits");
    let mut map = Map::default();
    weights::walk_mtp(&c, &mut MapSink { map: &mut map }, &mut p).unwrap();
    assert_eq!(31, map.0.len());
    weights::admit_mtp(&c, &map.header(), &mut p).unwrap();
    let mut missing = map.clone();
    assert!(missing.remove("mtp.fc_hidden.weight"));
    assert!(weights::admit_mtp(&c, &missing.header(), &mut p).is_err());
    assert_eq!(p.name(), "mtp.fc_hidden.weight");
    let stack = "mtp.layers.0.mlp.experts.gate_up_proj";
    let mut wide = map.clone();
    wide.put(
        stack,
        entry(
            DType::F32,
            &[c.experts, 2 * c.intermediate, c.hidden],
        ),
    );
    assert!(weights::admit_mtp(&c, &wide.header(), &mut p).is_err());
    assert_eq!(p.name(), stack);
    let mut flipped = map.clone();
    flipped.put(
        stack,
        entry(
            DType::BF16,
            &[c.experts, c.hidden, 2 * c.intermediate],
        ),
    );
    assert!(weights::admit_mtp(&c, &flipped.header(), &mut p).is_err());
    assert_eq!(p.name(), stack);
}

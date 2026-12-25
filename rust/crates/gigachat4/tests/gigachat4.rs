//! GigaChat 4 host tests mirroring `zig/src/families/gigachat4/*_test.zig`.

use std::collections::BTreeMap;

use serde_json::Value;
use sha2::{Digest, Sha256};
use tensorfold_gigachat4::config::{self, Config, Error as ConfigError, Mla, Moe, Norm, Problem, Rope, Storage};
use tensorfold_gigachat4::memory::{self, Weights};
use tensorfold_gigachat4::names::{self, Entry};
use tensorfold_gigachat4::norms::{self, Kind, Site};
use tensorfold_gigachat4::plan::{self, Ffn, Mixer};
use tensorfold_safetensors::dtype::DType;

const JSON_708B: &str = include_str!("../fixtures/config_708b.json");
const HEADER_708B: &str = include_str!("../fixtures/header_708b_fp8.txt");

fn parsed(json: &str) -> Config {
    let mut p = Problem::default();
    config::parse(json, &mut p).unwrap_or_else(|e| panic!("{e}: {}", p.text()))
}

fn edit(base: &str, key: &str, value: Option<&str>) -> String {
    let mut doc: Value = serde_json::from_str(base).unwrap();
    let obj = doc.as_object_mut().unwrap();
    match value {
        Some(v) => {
            obj.insert(key.to_string(), serde_json::from_str(v).unwrap());
        }
        None => {
            obj.remove(key);
        }
    }
    serde_json::to_string(&doc).unwrap()
}

fn env_text(name: &str) -> Option<String> {
    let v = std::env::var(name).ok()?;
    if v.trim().is_empty() {
        None
    } else {
        Some(v)
    }
}

fn json_37b() -> Option<String> {
    let path = env_text("TF_GIGACHAT4_CONFIG_37B")?;
    Some(std::fs::read_to_string(path).expect("TF_GIGACHAT4_CONFIG_37B readable"))
}

fn json_37b_bf16() -> Option<String> {
    Some(edit(&json_37b()?, "quantization_config", None))
}

fn header_37b(bf16: bool) -> Option<String> {
    let dir = env_text("TF_GIGACHAT4_HEADERS")?;
    let name = if bf16 {
        "header_37b_bf16.txt"
    } else {
        "header_37b_fp8.txt"
    };
    Some(std::fs::read_to_string(std::path::Path::new(&dir).join(name)).expect("header readable"))
}

fn layers_of(c: &Config) -> Vec<u32> {
    (0..c.layers)
        .filter(|&i| c.is_mla(i as usize))
        .collect()
}

fn dtype_tag(d: DType) -> &'static str {
    match d {
        DType::BF16 => "BF16",
        DType::F32 => "F32",
        DType::F8E4M3 => "F8_E4M3",
        _ => panic!("BadFixture"),
    }
}

fn expand(
    out: &mut BTreeMap<String, Entry>,
    pattern: &str,
    layers: &str,
    experts: usize,
    e: &Entry,
) {
    for span in layers.split(',') {
        let (lo, hi) = match span.split_once('-') {
            Some((a, b)) => (
                a.parse::<u32>().unwrap(),
                b.parse::<u32>().unwrap(),
            ),
            None => {
                let n = span.parse::<u32>().unwrap();
                (n, n)
            }
        };
        for l in lo..=hi {
            for x in 0..experts {
                let name = pattern
                    .replace("{L}", &l.to_string())
                    .replace("{E}", &x.to_string());
                assert!(out.insert(name, e.clone()).is_none(), "BadFixture");
            }
        }
    }
}

/// Upstream: `names_test.zig  pub fn unfold`.
fn unfold(text: &str) -> Result<BTreeMap<String, Entry>, ()> {
    let mut out = BTreeMap::new();
    let mut lines = text.lines();
    let mut head = lines.next().ok_or(())?.split(' ');
    if !head.next().unwrap_or("").starts_with("gigachat4-") {
        return Err(());
    }
    let count: usize = head.next().ok_or(())?.parse().map_err(|_| ())?;
    let digest = head.next().ok_or(())?;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let mut f = line.split(' ');
        let pattern = f.next().ok_or(())?;
        let dtype = DType::parse(f.next().ok_or(())?).ok_or(())?;
        let shape: Vec<u64> = f
            .next()
            .ok_or(())?
            .split('x')
            .map(|d| d.parse().map_err(|_| ()))
            .collect::<Result<_, _>>()?;
        let e = Entry { dtype, shape };
        let Some(layers) = f.next() else {
            if out.insert(pattern.to_string(), e).is_some() {
                return Err(());
            }
            continue;
        };
        let experts = match f.next() {
            Some(x) => x.parse().map_err(|_| ())?,
            None => 1,
        };
        expand(&mut out, pattern, layers, experts, &e);
    }
    if out.len() != count {
        return Err(());
    }
    let mut h = Sha256::new();
    for (i, (n, v)) in out.iter().enumerate() {
        if i > 0 {
            h.update(b"\n");
        }
        h.update(n.as_bytes());
        h.update(b" ");
        h.update(dtype_tag(v.dtype).as_bytes());
        h.update(b" ");
        for (k, d) in v.shape.iter().enumerate() {
            if k > 0 {
                h.update(b"x");
            }
            h.update(d.to_string().as_bytes());
        }
    }
    let d = h.finalize();
    let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
    if hex != digest {
        return Err(());
    }
    Ok(out)
}

fn header_bytes(h: &BTreeMap<String, Entry>) -> u64 {
    h.values()
        .map(|e| {
            e.shape
                .iter()
                .fold(e.dtype.size() as u64, |a, &d| a * d)
        })
        .sum()
}

fn attention_layer(c: &Config, last: bool) -> u32 {
    let mut found = None;
    for i in 0..c.layers {
        if c.is_dsa(i as usize) {
            found = Some(i);
            if !last {
                break;
            }
        }
    }
    found.unwrap()
}

fn delta_layer(c: &Config) -> u32 {
    (0..c.layers).find(|&i| !c.is_mla(i as usize)).unwrap()
}

// ===== config_test.zig =====

#[test]
fn the_708b_release_parses_to_its_published_shape() {
    let c = parsed(JSON_708B);
    assert_eq!(c.hidden, 7168);
    assert_eq!(c.layers, 64);
    assert_eq!(c.vocab, 128256);
    assert_eq!(c.max_context, 1_048_576);
    assert_eq!(c.storage, Storage::Fp8);
    assert_eq!(
        layers_of(&c),
        vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]
    );
    assert_eq!(
        c.mla,
        Mla { heads: 64, q_lora: 1536, kv_lora: 512, nope: 128, rope: 64, value: 128 }
    );
    assert_eq!(
        c.index,
        config::Indexer { heads: 64, dim: 128, topk: 2048, eps: 1e-6 }
    );
    assert_eq!(
        c.delta,
        config::DeltaNet {
            key_heads: 32,
            value_heads: 64,
            key_dim: 128,
            value_dim: 128,
            conv: 4,
            gate_scale: 2.0,
            eps: 1e-6,
        }
    );
    assert_eq!(
        c.moe,
        Moe { experts: 256, topk: 8, inter: 2048, shared: 1, dense_layers: 3, dense_inter: 18432, scale: 2.5 }
    );
    assert_eq!(c.norm, Norm { eps: 1e-6, gating_weight: 2.0 });
    assert_eq!(
        c.rope,
        Rope { theta: 100000.0, factor: 32.0, original: 32768, beta_fast: 32.0, beta_slow: 1.0, mscale: 1.0, mscale_all_dim: 1.0 }
    );
    assert_eq!(c.swiglu_limit, 10.0);
    assert_eq!(c.softcap, 30.0);
    assert_eq!(c.mtp_layers, 1);
}

#[test]
fn local_37b_config_and_bf16_variant_retain_shape() {
    let Some(raw) = json_37b() else { return };
    let c = parsed(&raw);
    let bf16 = edit(&raw, "quantization_config", None);
    let mut want = c.clone();
    want.storage = Storage::Bf16;
    assert_eq!(want, parsed(&bf16));
}

#[test]
fn pinned_key_with_another_value_is_refused_by_name_and_so_is_missing() {
    let cases: &[(&str, Option<&str>, ConfigError, &str)] = &[
        ("norm_type", Some("\"LlamaRMSNorm\""), ConfigError::Unsupported, "norm_type must be \"GatedNorm\": the weight map follows it"),
        ("layernorm_type", Some("\"pre\""), ConfigError::Unsupported, "layernorm_type must be \"pre_post\""),
        ("linear_gating_type", Some("\"sigmoid_gate\""), ConfigError::Unsupported, "the reference code runs no other value here"),
        ("use_shared_expert_sigmoid", Some("true"), ConfigError::Unsupported, "use_shared_expert_sigmoid must be false"),
        ("num_nextn_predict_layers", Some("2"), ConfigError::Unsupported, "num_nextn_predict_layers must be 1"),
        ("nextn_is_sparse", Some("true"), ConfigError::Unsupported, "its meaning is not read yet"),
        ("indexer_rotate_activation_enabled", Some("true"), ConfigError::Unsupported, "indexer_rotate_activation_enabled must be null"),
        ("indexer_norm_type", Some("\"GatedNorm\""), ConfigError::Unsupported, "indexer_norm_type must be \"LlamaRMSNorm\" or absent"),
        ("gated_attention", None, ConfigError::BadConfig, "config.json: gated_attention is missing"),
        ("model_type", Some("\"deepseek_v3\""), ConfigError::NotGigaChat4, "not a GigaChat 4 checkpoint"),
        ("rope_scaling", Some("{\"type\": \"linear\", \"factor\": 4}"), ConfigError::Unsupported, "type must be \"yarn\""),
    ];
    for (key, val, err, msg) in cases {
        let mut p = Problem::default();
        let got = config::parse(&edit(JSON_708B, key, *val), &mut p);
        assert_eq!(got.unwrap_err(), *err, "{key}: {}", p.text());
        assert!(p.text().contains(msg), "{key}: got \"{}\"", p.text());
    }
}

#[test]
fn layouts_the_map_cannot_follow_are_refused_by_name() {
    let cases: &[(&str, &str, ConfigError, &str)] = &[
        ("full_attention_layers", "[3, 64]", ConfigError::Layout, "names a layer past the 64 layers"),
        ("full_attention_layers", "[3, 3]", ConfigError::Layout, "names layer 3 twice"),
        ("full_attention_layers", "[]", ConfigError::Layout, "full_attention_layers must list layers"),
        ("dense_attention_layers", "[4]", ConfigError::Layout, "dense_attention_layers must be a subset"),
        ("num_key_value_heads", "8", ConfigError::Layout, "as many key/value heads as query heads"),
        ("qk_head_dim", "128", ConfigError::Layout, "qk_head_dim must be qk_nope + qk_rope"),
        ("linear_num_key_heads", "48", ConfigError::Layout, "value heads must split over key heads"),
        ("n_routed_experts", "4096", ConfigError::Layout, "n_routed_experts must not exceed 1024"),
        ("num_experts_per_tok", "300", ConfigError::Layout, "num_experts_per_tok exceeds n_routed_experts"),
        ("index_head_dim", "32", ConfigError::Layout, "index_head_dim must hold the qk_rope dims"),
        ("first_k_dense_replace", "65", ConfigError::BadConfig, "first_k_dense_replace is 65, outside 0..64"),
        ("num_hidden_layers", "129", ConfigError::Layout, "129 layers, the plan tables hold 128"),
    ];
    for (key, val, err, msg) in cases {
        let mut p = Problem::default();
        let got = config::parse(&edit(JSON_708B, key, Some(val)), &mut p);
        assert_eq!(got.unwrap_err(), *err, "{key}: {}", p.text());
        assert!(p.text().contains(msg), "{key}: got \"{}\"", p.text());
    }
}

#[test]
fn only_the_releases_fp8_layout_or_no_quantization_is_admitted() {
    let q = "{\"activation_scheme\": \"dynamic\", \"fmt\": \"e4m3\", \"quant_method\": \"fp8\", \"weight_block_size\": [";
    let bads = [
        format!("{q}128, 64]}}"),
        "{\"quant_method\": \"fp8\", \"fmt\": \"e5m2\", \"activation_scheme\": \"dynamic\", \"weight_block_size\": [128, 128]}".to_string(),
        "{\"quant_method\": \"fp8\", \"fmt\": \"e4m3\", \"activation_scheme\": \"static\", \"weight_block_size\": [128, 128]}".to_string(),
        format!("{q}128, 128], \"ignored_layers\": [\"lm_head\"]}}"),
        format!("{q}128, 128]}}"),
        "\"fp8\"".to_string(),
    ];
    for bad in bads {
        let mut p = Problem::default();
        let got = config::parse(&edit(JSON_708B, "quantization_config", Some(&bad)), &mut p);
        assert_eq!(got.unwrap_err(), ConfigError::Quant, "{bad}");
        assert!(p.text().contains("quantization_config"), "{}", p.text());
    }
}

// ===== plan_test.zig =====

#[test]
fn local_37b_config_determines_every_layer_and_the_mtp_index() {
    let Some(raw) = json_37b() else { return };
    let c = parsed(&raw);
    let p = plan::build(&c);
    let (mut delta, mut sparse, mut dense_attention) = (0, 0, 0);
    for (i, layer) in p.layers.iter().enumerate().take(c.layers as usize) {
        let want = if !c.is_mla(i) {
            Mixer::GatedDeltanet
        } else if c.is_dsa(i) {
            Mixer::MlaDsa
        } else {
            Mixer::MlaDense
        };
        assert_eq!(want, layer.mixer);
        assert_eq!(if c.is_dense(i) { Ffn::Dense } else { Ffn::Moe }, layer.ffn);
        match want {
            Mixer::GatedDeltanet => delta += 1,
            Mixer::MlaDsa => sparse += 1,
            Mixer::MlaDense => dense_attention += 1,
        }
    }
    assert_eq!(delta, p.count(Mixer::GatedDeltanet));
    assert_eq!(sparse, p.count(Mixer::MlaDsa));
    assert_eq!(dense_attention, p.count(Mixer::MlaDense));
    assert_eq!(c.moe.dense_layers, p.dense());
    assert_eq!(p.mtp, plan::Mtp { index: c.layers, sparse: false });
}

#[test]
fn _708b_has_48_gated_deltanet_and_16_dsa_layers_three_dense_first_and_mtp_at_64() {
    let c = parsed(JSON_708B);
    let p = plan::build(&c);
    assert_eq!(48, p.count(Mixer::GatedDeltanet));
    assert_eq!(16, p.count(Mixer::MlaDsa));
    assert_eq!(3, p.dense());
    assert_eq!(plan::Layer { mixer: Mixer::GatedDeltanet, ffn: Ffn::Dense }, p.layers[2]);
    assert_eq!(plan::Layer { mixer: Mixer::MlaDsa, ffn: Ffn::Moe }, p.layers[3]);
    assert_eq!(plan::Layer { mixer: Mixer::MlaDsa, ffn: Ffn::Moe }, p.layers[63]);
    assert_eq!(64, p.mtp.index);
}

#[test]
fn dense_attention_layers_turns_a_dsa_layer_into_mla_without_an_indexer() {
    let c = parsed(&edit(JSON_708B, "dense_attention_layers", Some("[7]")));
    let p = plan::build(&c);
    assert_eq!(Mixer::MlaDsa, p.layers[3].mixer);
    assert_eq!(Mixer::MlaDense, p.layers[7].mixer);
    assert_eq!(15, p.count(Mixer::MlaDsa));
}

#[test]
fn every_norm_site_has_its_kind_width_epsilon_and_gate_constant() {
    let Some(raw) = json_37b() else { return };
    let c = parsed(&raw);
    assert_eq!(Kind::Gated, norms::kind(Site::Input));
    assert_eq!(Kind::Gated, norms::kind(Site::KvA));
    assert_eq!(Kind::Gated, norms::kind(Site::MtpHead));
    assert_eq!(Kind::Rms, norms::kind(Site::IndexKey));
    assert_eq!(Kind::GatedRmsSigmoid, norms::kind(Site::DeltaOutput));
    assert_eq!(c.hidden, norms::width(&c, Site::PostFeedforward));
    assert_eq!(c.mla.q_lora, norms::width(&c, Site::Qa));
    assert_eq!(c.mla.kv_lora, norms::width(&c, Site::KvA));
    assert_eq!(c.index.dim, norms::width(&c, Site::IndexKey));
    assert_eq!(c.delta.value_dim, norms::width(&c, Site::DeltaOutput));
    assert_eq!(c.norm.eps, norms::eps(&c, Site::Final));
    assert_eq!(c.norm.gating_weight, norms::gate_constant(&c, Site::Input));
    assert_eq!(c.delta.gate_scale, norms::gate_constant(&c, Site::DeltaOutput));
    assert_eq!(1.0, norms::gate_constant(&c, Site::IndexKey));
}

// ===== names_test.zig =====

#[test]
fn the_map_matches_each_releases_tensors_by_name_dtype_and_shape() {
    let cfg = parsed(JSON_708B);
    let r = names::check(&cfg, &unfold(HEADER_708B).unwrap()).unwrap();
    assert!(r.clean(), "missing {} wrong {} unknown {}", r.missing.len(), r.wrong.len(), r.unknown.len());
    assert_eq!(r.expected, 95_616);
}

#[test]
fn a_missing_retyped_reshaped_or_unknown_tensor_is_reported_by_name() {
    let Some(raw) = json_37b() else { return };
    let Some(header) = header_37b(false) else { return };
    let c = parsed(&raw);
    let mut h = unfold(&header).unwrap();
    let first = attention_layer(&c, false);
    let last = attention_layer(&c, true);
    let plain = delta_layer(&c);
    let missing = format!("model.layers.{first}.self_attn.indexer.wk.weight");
    let expert = format!(
        "model.layers.{}.mlp.experts.{}.down_proj.weight_scale_inv",
        c.moe.dense_layers + 1,
        c.moe.experts - 1
    );
    let kv = format!("model.layers.{last}.self_attn.kv_a_proj_with_mqa.weight_scale_inv");
    let gate = format!("model.layers.{}.mlp.gate.weight", c.moe.dense_layers);
    let unknown = format!("model.layers.{plain}.self_attn.indexer.wk.weight");
    let original = unfold(&header).unwrap();
    let moved = h.remove(&missing).unwrap();
    h.get_mut(&expert).unwrap().dtype = DType::BF16;
    h.get_mut(&kv).unwrap().shape[0] = 4;
    h.get_mut(&gate).unwrap().dtype = DType::F8E4M3;
    h.insert(unknown.clone(), moved);
    let result = names::check(&c, &h).unwrap();
    assert_eq!(result.missing, vec![missing]);
    assert_eq!(result.wrong, vec![gate, expert, kv]);
    assert_eq!(result.unknown, vec![unknown]);
    assert_eq!(original.len(), h.len());
}

#[test]
fn a_stray_scale_beside_a_bf16_weight_or_bf16_headers_under_fp8_are_refused() {
    let Some(raw) = json_37b() else { return };
    let Some(raw_bf16) = json_37b_bf16() else { return };
    let Some(header_fp8) = header_37b(false) else { return };
    let Some(header_bf16) = header_37b(true) else { return };
    let bf16 = parsed(&raw_bf16);
    let mut h = unfold(&header_bf16).unwrap();
    let layer = attention_layer(&bf16, false);
    let norm_name = format!("model.layers.{layer}.self_attn.indexer.k_norm.weight");
    let scale_name = format!("model.layers.{layer}.self_attn.o_proj.weight_scale_inv");
    let scale = h.get(&norm_name).unwrap().clone();
    h.insert(scale_name.clone(), scale);
    let r = names::check(&bf16, &h).unwrap();
    assert_eq!(r.missing.len() + r.wrong.len(), 0);
    assert_eq!(r.unknown[0], scale_name);
    let fp8 = parsed(&raw);
    let crossed = names::check(&fp8, &unfold(&header_bf16).unwrap()).unwrap();
    assert!(!crossed.clean());
    let original = unfold(&header_fp8).unwrap();
    let quantized = original.values().filter(|e| e.dtype == DType::F8E4M3).count();
    assert_eq!(quantized, crossed.missing.len());
    assert_eq!(quantized, crossed.wrong.len());
}

#[test]
fn a_config_that_moves_an_attention_layer_is_caught_by_the_releases_headers() {
    let Some(raw) = json_37b() else { return };
    let Some(header) = header_37b(false) else { return };
    let c = parsed(&raw);
    let from = attention_layer(&c, false);
    let to = delta_layer(&c);
    let layers: Vec<u32> = (0..c.layers)
        .filter(|&i| (c.is_mla(i as usize) && i != from) || i == to)
        .collect();
    let moved = edit(&raw, "full_attention_layers", Some(&serde_json::to_string(&layers).unwrap()));
    let moved_cfg = parsed(&moved);
    let header_map = unfold(&header).unwrap();
    let r = names::check(&moved_cfg, &header_map).unwrap();
    assert!(!r.missing.is_empty() && !r.unknown.is_empty());
    let dense = edit(&raw, "dense_attention_layers", Some(&serde_json::to_string(&[from]).unwrap()));
    let dense_cfg = parsed(&dense);
    let d = names::check(&dense_cfg, &header_map).unwrap();
    let prefix = format!("model.layers.{from}.self_attn.indexer.");
    let index_tensors = header_map.keys().filter(|n| n.starts_with(&prefix)).count();
    assert_eq!(index_tensors, d.unknown.len());
    assert!(d.unknown.iter().all(|n| n.starts_with(&prefix)));
}

#[test]
fn a_folded_table_whose_count_or_digest_is_off_is_refused() {
    let body = &HEADER_708B[..HEADER_708B.len() - 1];
    let cut = &HEADER_708B[..body.rfind('\n').unwrap() + 1];
    assert!(unfold(cut).is_err());
    let retagged = HEADER_708B.replace("lm_head.weight BF16", "lm_head.weight F32");
    assert!(unfold(&retagged).is_err());
}

#[test]
fn local_37b_headers_match_their_supplied_config() {
    let Some(raw) = json_37b() else { return };
    let Some(raw_bf16) = json_37b_bf16() else { return };
    for bf16 in [false, true] {
        let Some(header) = header_37b(bf16) else { return };
        let text = if bf16 { &raw_bf16 } else { &raw };
        let c = parsed(text);
        let table = unfold(&header).unwrap();
        let result = names::check(&c, &table).unwrap();
        assert!(result.clean(), "missing {} wrong {} unknown {}", result.missing.len(), result.wrong.len(), result.unknown.len());
        assert_eq!(table.len(), result.expected);
    }
}

// ===== memory_test.zig =====

#[test]
fn the_maps_stored_bytes_equal_each_releases_headers() {
    let cfg = parsed(JSON_708B);
    assert_eq!(memory::weight_bytes(&cfg, Weights::Backbone).unwrap(), 714_789_875_712);
    assert_eq!(memory::weight_bytes(&cfg, Weights::WithMtp).unwrap(), 719_702_848_992);
    assert_eq!(
        header_bytes(&unfold(HEADER_708B).unwrap()),
        memory::weight_bytes(&cfg, Weights::WithMtp).unwrap()
    );
}

#[test]
fn per_position_caches_and_per_stream_state_of_both_releases() {
    let big = parsed(JSON_708B);
    assert_eq!(memory::token_bytes(&big), 16 * (576 * 2 + 128 * 2));
    assert_eq!(memory::stream_bytes(&big).unwrap(), 48 * (3 * 16384 * 2 + 64 * 128 * 128 * 4));
}

#[test]
fn local_37b_header_bytes_match_the_weight_map_without_copied_totals() {
    let Some(raw) = json_37b() else { return };
    let Some(raw_bf16) = json_37b_bf16() else { return };
    for bf16 in [false, true] {
        let Some(header) = header_37b(bf16) else { return };
        let c = parsed(if bf16 { &raw_bf16 } else { &raw });
        let map = unfold(&header).unwrap();
        assert_eq!(header_bytes(&map), memory::weight_bytes(&c, Weights::WithMtp).unwrap());
        let mtp = format!("model.layers.{}.", c.layers);
        let backbone: BTreeMap<String, Entry> = map
            .into_iter()
            .filter(|(n, _)| !n.starts_with(&mtp))
            .collect();
        assert_eq!(header_bytes(&backbone), memory::weight_bytes(&c, Weights::Backbone).unwrap());
    }
}

#[test]
fn local_37b_memory_floors_and_admission_follow_the_local_config() {
    let Some(raw) = json_37b() else { return };
    let c = parsed(&raw);
    let window = u64::from(c.max_context);
    for w in [Weights::Backbone, Weights::WithMtp] {
        let weights = memory::weight_bytes(&c, w).unwrap();
        let one = memory::per_stream(&c, w, window).unwrap();
        assert_eq!(weights + one, memory::floor(&c, w, window, 1).unwrap());
        let n = memory::streams_in(&c, w, window, memory::GB10_BYTES).unwrap();
        if weights > memory::GB10_BYTES {
            assert_eq!(0, n);
        } else {
            assert!(memory::floor(&c, w, window, n).unwrap() <= memory::GB10_BYTES);
            assert!(memory::floor(&c, w, window, n + 1).unwrap() > memory::GB10_BYTES);
        }
    }
    assert_eq!(
        memory::floor(&c, Weights::Backbone, u64::MAX, 1).unwrap_err(),
        memory::Error::Overflow
    );
}

#[test]
fn the_708bs_weights_alone_do_not_fit_one_gb10() {
    let big = parsed(JSON_708B);
    assert!(memory::weight_bytes(&big, Weights::Backbone).unwrap() > memory::GB10_BYTES);
    assert_eq!(memory::streams_in(&big, Weights::Backbone, 4096, memory::GB10_BYTES).unwrap(), 0);
}

#[test]
fn the_state_sums_are_checked() {
    let top = "16777216";
    let widest = parsed(&[
        ("linear_num_key_heads", top),
        ("linear_num_value_heads", top),
        ("linear_key_head_dim", top),
        ("linear_value_head_dim", top),
    ]
    .iter()
    .fold(JSON_708B.to_string(), |acc, (k, v)| edit(&acc, k, Some(v))));
    assert_eq!(memory::stream_bytes(&widest).unwrap_err(), memory::Error::Overflow);
    assert_eq!(
        memory::per_stream(&widest, Weights::Backbone, 1).unwrap_err(),
        memory::Error::Overflow
    );
    let deep = parsed(&[
        ("linear_num_value_heads", top),
        ("linear_value_head_dim", top),
        ("linear_key_head_dim", "1024"),
    ]
    .iter()
    .fold(JSON_708B.to_string(), |acc, (k, v)| edit(&acc, k, Some(v))));
    let d = deep.delta;
    let layer = (u64::from(d.conv) - 1)
        * (2 * u64::from(d.key_heads) * u64::from(d.key_dim)
            + u64::from(d.value_heads) * u64::from(d.value_dim))
        * 2
        + u64::from(d.value_heads) * u64::from(d.value_dim) * u64::from(d.key_dim) * 4;
    assert_eq!(48, plan::build(&deep).count(Mixer::GatedDeltanet));
    assert!(layer.checked_mul(48).is_none());
    assert_eq!(memory::stream_bytes(&deep).unwrap_err(), memory::Error::Overflow);
}

#[test]
fn zero_streams_cost_the_weights_and_a_stream_past_u64_fits_no_room() {
    let Some(raw) = json_37b() else { return };
    let c = parsed(&raw);
    let huge = u64::MAX;
    for w in [Weights::Backbone, Weights::WithMtp] {
        let weights = memory::weight_bytes(&c, w).unwrap();
        assert_eq!(weights, memory::floor(&c, w, huge, 0).unwrap());
        assert_eq!(memory::floor(&c, w, huge, 1).unwrap_err(), memory::Error::Overflow);
        assert_eq!(0, memory::streams_in(&c, w, huge, weights).unwrap());
        assert_eq!(0, memory::streams_in(&c, w, huge, weights - 1).unwrap());
        assert_eq!(0, memory::streams_in(&c, w, huge, memory::GB10_BYTES).unwrap());
        assert_eq!(0, memory::streams_in(&c, w, u64::from(c.max_context), weights).unwrap());
    }
}

#[test]
fn streams_in_is_the_most_streams_whose_floor_fits_the_room() {
    let Some(raw) = json_37b() else { return };
    let c = parsed(&raw);
    for w in [Weights::Backbone, Weights::WithMtp] {
        let weights = memory::weight_bytes(&c, w).unwrap();
        for context in [0u64, 1, 4096, u64::from(c.max_context)] {
            let one = memory::per_stream(&c, w, context).unwrap();
            for room in [weights, weights + one - 1, weights + one, weights + 3 * one + 1, memory::GB10_BYTES] {
                let n = memory::streams_in(&c, w, context, room).unwrap();
                if room < weights {
                    assert_eq!(0, n);
                    continue;
                }
                assert!(memory::floor(&c, w, context, n).unwrap() <= room);
                assert!(memory::floor(&c, w, context, n + 1).unwrap() > room);
            }
        }
    }
}

#[test]
fn a_stream_that_costs_nothing_is_not_limited_by_memory() {
    let Some(raw) = json_37b() else { return };
    let local = parsed(&raw);
    let layers: Vec<u32> = (0..local.layers).collect();
    let c = parsed(&edit(
        &raw,
        "full_attention_layers",
        Some(&serde_json::to_string(&layers).unwrap()),
    ));
    assert_eq!(0, plan::build(&c).count(Mixer::GatedDeltanet));
    assert_eq!(0, memory::stream_bytes(&c).unwrap());
    for w in [Weights::Backbone, Weights::WithMtp] {
        let weights = memory::weight_bytes(&c, w).unwrap();
        assert_eq!(0, memory::per_stream(&c, w, 0).unwrap());
        assert_eq!(weights, memory::floor(&c, w, 0, u64::MAX).unwrap());
        assert_eq!(u64::MAX, memory::streams_in(&c, w, 0, weights).unwrap());
        assert_eq!(u64::MAX, memory::streams_in(&c, w, 0, weights + 1).unwrap());
        assert_eq!(0, memory::streams_in(&c, w, 0, weights - 1).unwrap());
        assert_eq!(
            2,
            memory::streams_in(&c, w, 1, weights + 2 * memory::per_stream(&c, w, 1).unwrap()).unwrap()
        );
    }
}


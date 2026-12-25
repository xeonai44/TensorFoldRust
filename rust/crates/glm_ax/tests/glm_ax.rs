//! GLM-5.3 MLX q4g64 host tests mirroring `zig/src/families/glm_ax/*_test.zig`.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Map, Value};
use tensorfold_glm_ax::config::{self, Error as ConfigError, FORMAT, EXLR8_MANIFEST};
use tensorfold_glm_ax::map::{self, Entry, Options, Refusal};
use tensorfold_glm_ax::pack::{self, Failure};
use tensorfold_safetensors::dtype::DType;

const HEADER: &str = include_str!("../fixtures/header_q4g64.txt");
const TENSORS: usize = 3540;
const BYTES: u64 = 423_921_722_880;
const HEAD_TENSORS: usize = 59;
const HEAD_BYTES: u64 = 5_600_827_392;

fn kinds() -> String {
    (0..78)
        .map(|i| {
            let full = i < 3 || (i >= 6 && (i - 6) % 4 == 0);
            if full { "\"full\"" } else { "\"shared\"" }
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn fixture_config() -> String {
    let keys = r#"{
  "model_type": "glm_moe_dsa",
  "hidden_size": 6144,
  "num_hidden_layers": 78,
  "vocab_size": 154880,
  "rms_norm_eps": 1e-05,
  "first_k_dense_replace": 3,
  "intermediate_size": 12288,
  "n_routed_experts": 256,
  "n_shared_experts": 1,
  "num_experts_per_tok": 8,
  "n_group": 1,
  "topk_group": 1,
  "scoring_func": "sigmoid",
  "moe_intermediate_size": 2048,
  "routed_scaling_factor": 2.5,
  "num_attention_heads": 64,
  "qk_nope_head_dim": 192,
  "qk_rope_head_dim": 64,
  "v_head_dim": 256,
  "q_lora_rank": 2048,
  "kv_lora_rank": 512,
  "index_n_heads": 32,
  "index_head_dim": 128,
  "index_topk": 2048,
  "num_nextn_predict_layers": 0,
  "max_position_embeddings": 1048576,
  "eos_token_id": [154820, 154827, 154829],
  "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
  "indexer_types": ["#;
    format!("{keys}{}]}}", kinds())
}

fn edit(s: &str, from: &str, to: &str) -> String {
    let at = s.find(from).expect("fixture text");
    format!("{}{}{}", &s[..at], to, &s[at + from.len()..])
}

fn entry(dtype: DType, dims: &str) -> Entry {
    let shape: Vec<usize> = dims.split('x').map(|d| d.parse().unwrap()).collect();
    let bytes = shape.iter().fold(dtype.size(), |a, &d| a * d);
    Entry { dtype, shape, bytes }
}

fn unfold() -> BTreeMap<String, Entry> {
    let mut out = BTreeMap::new();
    let mut total = 0u64;
    let mut lines = HEADER.lines();
    let mut first = lines.next().unwrap().split(' ');
    let _ = first.next();
    let count: usize = first.next().unwrap().parse().unwrap();
    let sum: u64 = first.next().unwrap().parse().unwrap();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let mut f = line.split(' ');
        let pattern = f.next().unwrap();
        let e = entry(DType::parse(f.next().unwrap()).unwrap(), f.next().unwrap());
        let Some(spans) = f.next() else {
            if out.insert(pattern.to_string(), e.clone()).is_some() {
                panic!("BadFixture");
            }
            total += e.bytes as u64;
            continue;
        };
        for span in spans.split(',') {
            let (lo, hi) = match span.split_once('-') {
                Some((a, b)) => (a.parse::<u32>().unwrap(), b.parse::<u32>().unwrap()),
                None => {
                    let n = span.parse::<u32>().unwrap();
                    (n, n)
                }
            };
            for l in lo..=hi {
                let n = pattern.replace("{L}", &l.to_string());
                if out.insert(n, e.clone()).is_some() {
                    panic!("BadFixture");
                }
                total += e.bytes as u64;
            }
        }
    }
    assert_eq!(out.len(), count);
    assert_eq!(total, sum);
    out
}

fn without(entries: &BTreeMap<String, Entry>, prefix: &str) -> BTreeMap<String, Entry> {
    entries
        .iter()
        .filter(|(n, _)| !n.starts_with(prefix))
        .map(|(n, e)| (n.clone(), e.clone()))
        .collect()
}

fn shaped(e: &mut Entry, dims: &[usize]) {
    e.shape = dims.to_vec();
    e.bytes = dims.iter().fold(e.dtype.size(), |a, &d| a * d);
}

// ===== config_test.zig =====

#[test]
fn glm_ax_config_parses_to_its_shape_at_4_bits_in_groups_of_64() {
    let c = config::parse(&fixture_config()).unwrap();
    assert_eq!(c.layers, 78);
    assert_eq!(c.hidden, 6144);
    assert_eq!(c.experts, 256);
    assert_eq!(c.dense_layers, 3);
    assert_eq!(c.full_count(), 21);
    assert_eq!(c.mtp, 0);
    assert_eq!(c.index_from(5), 2);
    assert_eq!(c.index_from(77), 74);
    assert_eq!(c.eos, [154820, 154827, 154829]);
    assert_eq!(c.rope_theta, 8e6);
    assert_eq!(config::MAX_CONTEXT, 1_048_576);
    assert_eq!(FORMAT, "mlx-q4g64");
}

#[test]
fn glm_ax_another_width_mode_or_no_block_is_refused_by_name() {
    let fx = fixture_config();
    let block = "\"quantization\": {";
    let cases: [(&str, &str, ConfigError); 7] = [
        ("\"bits\": 4", "\"bits\": 8", ConfigError::UnsupportedGlmQuantization),
        ("\"group_size\": 64", "\"group_size\": 32", ConfigError::UnsupportedGlmQuantization),
        ("\"bits\": 4, ", "", ConfigError::UnsupportedGlmQuantization),
        ("\"mode\": \"affine\"", "\"mode\": \"mxfp4\"", ConfigError::NotMlxAffine),
        (block, "\"quantization_off\": {", ConfigError::NotMlxAffine),
        (block, "\"quantization\": 4, \"was\": {", ConfigError::NotMlxAffine),
        (
            block,
            &format!("{block}\"lm_head\": {{\"group_size\": 64, \"bits\": 8}},"),
            ConfigError::UnsupportedGlmQuantization,
        ),
    ];
    for (from, to, want) in cases {
        assert_eq!(
            config::parse(&edit(&fx, from, to)).unwrap_err(),
            want,
            "{from} -> {to}"
        );
    }
    assert!(config::parse(&edit(
        &fx,
        block,
        &format!("{block}\"lm_head\": {{\"group_size\": 64, \"bits\": 4}},")
    ))
    .is_ok());
}

#[test]
fn glm_ax_another_type_shape_rope_grouping_or_malformed_field_is_refused_by_name() {
    let fx = fixture_config();
    let cases: [(&str, &str, ConfigError); 12] = [
        ("\"glm_moe_dsa\"", "\"glm5_next\"", ConfigError::NotGlmMoeDsa),
        ("\"hidden_size\": 6144", "\"hidden_size\": 4096", ConfigError::UnsupportedGlmShape),
        ("\"n_group\": 1", "\"n_group\": 8", ConfigError::UnsupportedGlmShape),
        ("\"n_shared_experts\": 1", "\"n_shared_experts\": 2", ConfigError::UnsupportedGlmShape),
        ("\"scoring_func\": \"sigmoid\"", "\"scoring_func\": \"softmax\"", ConfigError::UnsupportedGlmShape),
        ("\"intermediate_size\": 12288", "\"intermediate_size\": 12300", ConfigError::UnsupportedGlmShape),
        ("\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"", ConfigError::UnsupportedRope),
        ("\"num_hidden_layers\": 78", "\"num_hidden_layers\": 77", ConfigError::BadConfig),
        ("\"vocab_size\": 154880", "\"vocab_size\": -1", ConfigError::BadConfig),
        ("\"vocab_size\": 154880", "\"vocab_size\": \"154880\"", ConfigError::BadConfig),
        ("\"shared\"", "\"none\"", ConfigError::BadConfig),
        ("\"num_experts_per_tok\": 8", "\"num_experts_per_tok\": 512", ConfigError::BadConfig),
    ];
    for (from, to, want) in cases {
        assert_eq!(
            config::parse(&edit(&fx, from, to)).unwrap_err(),
            want,
            "{from} -> {to}"
        );
    }
    assert_eq!(config::parse("[]").unwrap_err(), ConfigError::BadConfig);
}

#[test]
fn glm_ax_mtp_head_beside_pack_is_one_more_layer_and_none_without_it() {
    let c = config::parse(&fixture_config()).unwrap();
    let with = config::headed(c.clone(), true).unwrap();
    assert_eq!(with.mtp, 1);
    assert!(with.full[c.layers as usize]);
    assert_eq!(with.index_from(c.layers), c.layers);
    let back = config::headed(with, false).unwrap();
    assert_eq!(back.mtp, 0);
    assert!(!back.full[c.layers as usize]);
    let mut deep = c;
    deep.layers = config::MAX_LAYERS as u32;
    assert_eq!(
        config::headed(deep, true).unwrap_err(),
        ConfigError::BadConfig
    );
}

#[test]
fn glm_ax_an_mlx_folder_opens_here_an_exlr8_manifest_or_no_block_stays_glm_dsa() {
    let dir = std::env::temp_dir().join(format!("tf_glm_ax_opens_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let fx = fixture_config();
    let block = "\"quantization\": {";
    assert!(!config::opens(&dir));
    std::fs::write(
        dir.join("config.json"),
        edit(&fx, block, "\"quantization_off\": {"),
    )
    .unwrap();
    assert!(!config::opens(&dir));
    std::fs::write(dir.join("config.json"), edit(&fx, "\"bits\": 4", "\"bits\": 8")).unwrap();
    assert!(config::opens(&dir));
    std::fs::write(dir.join("config.json"), &fx).unwrap();
    assert!(config::opens(&dir));
    std::fs::create_dir_all(dir.join("manifests")).unwrap();
    std::fs::write(dir.join(EXLR8_MANIFEST), "{}").unwrap();
    assert!(!config::opens(&dir));
    let _ = std::fs::remove_dir_all(&dir);
}

// ===== map_test.zig =====

const UP: &str = "model.layers.5.mlp.switch_mlp.up_proj";

#[test]
fn glm_ax_map_takes_every_tensor_of_pinned_pack_and_mtp_head_nothing_left() {
    let c = config::parse(&fixture_config()).unwrap();
    let table = unfold();
    let r = map::check(&c, &table, Options::default()).unwrap();
    assert_eq!(r.refusal(Options::default()), None);
    assert!(r.head);
    assert_eq!(r.expected, TENSORS);
    assert_eq!(table.len(), r.expected);
    assert_eq!(r.bytes, BYTES);
    assert_eq!(
        r.width.len() + r.missing.len() + r.wrong.len() + r.unknown.len(),
        0
    );
}

#[test]
fn glm_ax_without_head_drafts_on_refused_drafts_off_leaves_head_out() {
    let c = config::parse(&fixture_config()).unwrap();
    let whole = unfold();
    let bare = without(&whole, map::HEAD);
    assert_eq!(bare.len(), TENSORS - HEAD_TENSORS);
    let on = map::check(&c, &bare, Options::default()).unwrap();
    assert!(!on.head);
    assert_eq!(
        on.refusal(Options::default()),
        Some(Refusal::GlmMtpHeadMissing)
    );
    assert_eq!(on.names(Refusal::GlmMtpHeadMissing).len(), 0);
    for table in [&bare, &whole] {
        let off = map::check(&c, table, Options { drafts: false }).unwrap();
        assert!(!off.head);
        assert_eq!(off.refusal(Options { drafts: false }), None);
        assert_eq!(off.expected, TENSORS - HEAD_TENSORS);
        assert_eq!(off.bytes, BYTES - HEAD_BYTES);
    }
}

#[test]
fn glm_ax_missing_retyped_reshaped_or_unknown_tensor_is_refused_by_name() {
    let c = config::parse(&fixture_config()).unwrap();
    let mut table = unfold();
    assert!(table.remove("model.layers.3.self_attn.o_proj.scales").is_some());
    table.get_mut("model.norm.weight").unwrap().dtype = DType::F32;
    shaped(
        table
            .get_mut("model.layers.7.self_attn.kv_a_layernorm.weight")
            .unwrap(),
        &[576],
    );
    shaped(
        table
            .get_mut("model.layers.9.self_attn.q_b_proj.biases")
            .unwrap(),
        &[16384, 16],
    );
    let lm = table.get("lm_head.weight").unwrap().clone();
    table.insert("model.layers.3.self_attn.kv_b_proj.weight".into(), lm);
    let r = map::check(&c, &table, Options::default()).unwrap();
    assert_eq!(
        r.refusal(Options::default()),
        Some(Refusal::MissingGlmTensor)
    );
    assert_eq!(r.missing.len(), 1);
    assert_eq!(
        r.names(Refusal::MissingGlmTensor)[0],
        "model.layers.3.self_attn.o_proj.scales"
    );
    assert_eq!(
        r.wrong,
        vec![
            "model.layers.7.self_attn.kv_a_layernorm.weight",
            "model.layers.9.self_attn.q_b_proj",
            "model.norm.weight"
        ]
    );
    assert_eq!(
        r.names(Refusal::UnknownGlmTensor),
        ["model.layers.3.self_attn.kv_b_proj.weight"]
    );
    assert_eq!(r.expected, TENSORS);
}

#[test]
fn glm_ax_an_8bit_or_group_32_projection_is_refused_as_another_width_by_module() {
    let c = config::parse(&fixture_config()).unwrap();
    let mut table = unfold();
    shaped(
        table.get_mut(&format!("{UP}.weight")).unwrap(),
        &[256, 2048, 1536],
    );
    shaped(table.get_mut("lm_head.scales").unwrap(), &[154880, 192]);
    shaped(table.get_mut("lm_head.biases").unwrap(), &[154880, 192]);
    let r = map::check(&c, &table, Options::default()).unwrap();
    assert_eq!(
        r.refusal(Options::default()),
        Some(Refusal::UnsupportedGlmQuantization)
    );
    assert_eq!(r.width.len(), 2);
    assert_eq!(r.width[0], format!("{UP} (8-bit, groups of 64)"));
    assert_eq!(r.width[1], "lm_head (4-bit, groups of 32)");
    assert_eq!(r.wrong.len(), 0);
}

#[test]
fn glm_ax_selection_bias_is_fp32_or_bf16_and_head_missing_tensor_refused() {
    let c = config::parse(&fixture_config()).unwrap();
    let mut table = unfold();
    let bias = "mlp.gate.e_score_correction_bias";
    assert_eq!(table.get(&format!("model.layers.3.{bias}")).unwrap().dtype, DType::F32);
    assert_eq!(table.get(&format!("mtp.{bias}")).unwrap().dtype, DType::BF16);
    let mtp_bias = table.get(&format!("mtp.{bias}")).unwrap().clone();
    table.insert(format!("model.layers.3.{bias}"), mtp_bias.clone());
    assert_eq!(
        map::check(&c, &table, Options::default()).unwrap().refusal(Options::default()),
        None
    );
    let half = table.get_mut(&format!("model.layers.4.{bias}")).unwrap();
    half.dtype = DType::F16;
    half.bytes = 512;
    let r = map::check(&c, &table, Options::default()).unwrap();
    assert_eq!(r.refusal(Options::default()), Some(Refusal::UnexpectedGlmTensor));
    assert_eq!(
        r.names(Refusal::UnexpectedGlmTensor)[0],
        format!("model.layers.4.{bias}")
    );
    let fourth = format!("model.layers.4.{bias}");
    let e = table.get_mut(&fourth).unwrap();
    e.dtype = mtp_bias.dtype;
    e.bytes = mtp_bias.bytes;
    shaped(e, &[256]);
    assert!(table.remove("mtp.shared_head_norm.weight").is_some());
    let cut = map::check(&c, &table, Options::default()).unwrap();
    assert_eq!(cut.refusal(Options::default()), Some(Refusal::MissingGlmTensor));
    assert_eq!(cut.missing[0], "mtp.shared_head_norm.weight");
    assert!(table.remove(map::HEAD_MARK).is_some());
    let stray = map::check(&c, &table, Options::default()).unwrap();
    assert_eq!(stray.refusal(Options::default()), Some(Refusal::UnknownGlmTensor));
    assert_eq!(stray.unknown.len(), HEAD_TENSORS - 2);
}

// ===== pack_test.zig =====

type FixtureEntry = (String, DType, Vec<usize>, usize);

/// Collects the map's tensors as zero-filled fixture entries at the family's width.
struct Writer {
    entries: Vec<FixtureEntry>,
}

impl Writer {
    fn add(&mut self, name: String, suffix: &str, dtype: DType, dims: &[usize]) {
        let bytes = dims.iter().fold(dtype.size(), |a, &d| a * d);
        self.entries.push((format!("{name}{suffix}"), dtype, dims.to_vec(), bytes));
    }
}

impl map::Sink for Writer {
    fn affine(&mut self, module: &str, want: map::affine::Want) -> Result<(), map::Error> {
        let d = map::affine::dims(want, 4, 64).unwrap();
        self.add(module.to_string(), ".weight", DType::U32, &d.words[..d.rank]);
        self.add(module.to_string(), ".scales", DType::BF16, &d.tables[..d.rank]);
        self.add(module.to_string(), ".biases", DType::BF16, &d.tables[..d.rank]);
        Ok(())
    }

    fn plain(&mut self, name: &str, dtypes: &[DType], dims: &[usize]) -> Result<(), map::Error> {
        self.add(name.to_string(), "", dtypes[0], dims);
        Ok(())
    }
}

fn small_config() -> String {
    let doc: Value = serde_json::from_str(&fixture_config()).unwrap();
    let mut o: Map<String, Value> = doc.as_object().unwrap().clone();
    o.insert("num_hidden_layers".into(), 1.into());
    o.insert("first_k_dense_replace".into(), 1.into());
    o.insert("num_attention_heads".into(), 1.into());
    o.insert("intermediate_size".into(), 64.into());
    o.insert("vocab_size".into(), 64.into());
    o.insert("indexer_types".into(), Value::Array(vec![Value::String("full".into())]));
    serde_json::to_string(&Value::Object(o)).unwrap()
}

fn write_image(path: &Path, entries: &[FixtureEntry]) {
    let mut data = Vec::new();
    let mut hdr = Map::new();
    for (name, dtype, shape, bytes) in entries {
        let start = data.len();
        // sparse zero bytes only: the header's extents are all pack.open reads
        data.resize(start + bytes, 0u8);
        hdr.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype.as_str(),
                "shape": shape,
                "data_offsets": [start, start + bytes],
            }),
        );
    }
    let h = serde_json::to_string(&Value::Object(hdr)).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(h.as_bytes());
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

fn folder(cut: usize) -> (std::path::PathBuf, Vec<FixtureEntry>) {
    let json = small_config();
    let c = config::parse(&json).unwrap();
    let mut w = Writer { entries: Vec::new() };
    map::all(&c, &mut w, false).unwrap();
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tf_glm_ax_pack_{}_{}_{}",
        std::process::id(),
        cut,
        seq
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), &json).unwrap();
    write_image(&dir.join("model-00001-of-00002.safetensors"), &w.entries[..cut]);
    write_image(&dir.join("model-00002-of-00002.safetensors"), &w.entries[cut..]);
    (dir, w.entries)
}

#[test]
fn glm_ax_folder_shards_read_by_header_and_admitted_drafts_on_without_head_refused() {
    let (dir, entries) = folder(20);
    let p = pack::open(&dir, Options { drafts: false }).unwrap();
    assert!(p.admit(Options { drafts: false }).is_ok());
    assert_eq!(p.files, 2);
    assert_eq!(p.report.expected, entries.len());
    assert_eq!(p.entries.len(), entries.len());
    let bytes: u64 = entries.iter().map(|e| e.3 as u64).sum();
    assert_eq!(p.report.bytes, bytes);
    assert_eq!(p.config.mtp, 0);
    let drafted = pack::open(&dir, Options::default()).unwrap();
    assert_eq!(
        drafted.admit(Options::default()),
        Err(Refusal::GlmMtpHeadMissing)
    );
    let said = pack::sentence(
        "pack",
        Failure::Refusal(Refusal::GlmMtpHeadMissing),
        Some(&drafted.report),
    );
    assert_eq!(
        said,
        "drafts are on but pack has no GLM-5.3 MTP head under mtp.* names: serve it with --no-drafts, or the folder that holds the head"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn glm_ax_tensor_in_two_shards_short_shard_and_other_width_refused() {
    let (dir, entries) = folder(20);
    let one: Vec<_> = entries[0..1].to_vec();
    write_image(&dir.join("model-00003-of-00002.safetensors"), &one);
    assert_eq!(pack::open(&dir, Options::default()).unwrap_err(), pack::Error::DuplicateGlmTensor);
    let extra = vec![(
        "model.layers.0.self_attn.kv_b_proj.weight".to_string(),
        DType::U32,
        vec![4],
        16usize,
    )];
    write_image(&dir.join("model-00003-of-00002.safetensors"), &extra);
    let p = pack::open(&dir, Options { drafts: false }).unwrap();
    assert_eq!(p.admit(Options { drafts: false }), Err(Refusal::UnknownGlmTensor));
    let said = pack::sentence(
        "pack",
        Failure::Refusal(Refusal::UnknownGlmTensor),
        Some(&p.report),
    );
    assert_eq!(
        said,
        "pack holds a tensor GLM-5.3's weight map does not name: model.layers.0.self_attn.kv_b_proj.weight"
    );
    let mut whole = std::fs::read(dir.join("model-00001-of-00002.safetensors")).unwrap();
    whole.pop();
    std::fs::write(dir.join("model-00003-of-00002.safetensors"), &whole).unwrap();
    assert!(pack::open(&dir, Options::default()).is_err());
    std::fs::write(
        dir.join("config.json"),
        edit(&fixture_config(), "\"bits\": 4", "\"bits\": 8"),
    )
    .unwrap();
    assert_eq!(
        pack::open(&dir, Options::default()).unwrap_err(),
        pack::Error::Config(ConfigError::UnsupportedGlmQuantization)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn glm_ax_each_refusals_sentence_names_folder_width_and_tensors() {
    let only = "GLM-5.3 on MLX weights is read at 4 bits in groups of 64 (mlx-q4g64) and nothing else";
    let mut r = map::Report::default();
    r.width.push("lm_head (8-bit, groups of 64)".into());
    r.width.push("model.embed_tokens (8-bit, groups of 64)".into());
    r.missing.push("model.norm.weight".into());
    r.wrong.push("model.layers.0.self_attn.q_b_proj".into());
    assert_eq!(
        pack::sentence("pack", Failure::Refusal(Refusal::UnsupportedGlmQuantization), Some(&r)),
        format!("pack stores lm_head (8-bit, groups of 64) and 1 more: {only}")
    );
    assert_eq!(
        pack::sentence("pack", Failure::Config(ConfigError::UnsupportedGlmQuantization), None),
        format!("pack's config.json names another width: {only}")
    );
    assert_eq!(
        pack::sentence("pack", Failure::Config(ConfigError::NotMlxAffine), None),
        format!("pack's config.json has no MLX affine quantization block: {only}")
    );
    assert_eq!(
        pack::sentence("pack", Failure::Refusal(Refusal::MissingGlmTensor), Some(&r)),
        "pack has no tensor model.norm.weight"
    );
    assert_eq!(
        pack::sentence("pack", Failure::Refusal(Refusal::UnexpectedGlmTensor), Some(&r)),
        "pack holds model.layers.0.self_attn.q_b_proj in a dtype or shape GLM-5.3's config does not give"
    );
    assert_eq!(
        pack::sentence("pack", Failure::Config(ConfigError::NotGlmMoeDsa), None),
        "pack is not a glm_moe_dsa checkpoint"
    );
    assert_eq!(
        pack::sentence("pack", Failure::Config(ConfigError::UnsupportedGlmShape), None),
        "pack's config.json is not GLM-5.3's shape (UnsupportedGlmShape)"
    );
    assert_eq!(
        pack::sentence("pack", Failure::NoSafetensors, None),
        "the native GLM-5.3 (MLX affine) engine cannot load pack (NoSafetensors)"
    );
}

#[test]
fn glm_ax_local_pack_headers_pass_map_with_mtp_head() {
    let Ok(dir) = std::env::var("TF_GLM_AX_PACK") else {
        return;
    };
    if dir.trim().is_empty() {
        return;
    }
    let p = pack::open(Path::new(&dir), Options::default()).unwrap();
    p.admit(Options::default()).unwrap();
    assert!(p.report.head);
    assert_eq!(p.config.mtp, 1);
    assert_eq!(p.report.expected, TENSORS);
    assert_eq!(p.report.bytes, BYTES);
}

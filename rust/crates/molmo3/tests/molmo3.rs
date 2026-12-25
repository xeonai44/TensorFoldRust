//! Molmo3 host tests mirroring `zig/src/families/molmo3/host_test.zig`.

use std::collections::BTreeMap;

use tensorfold_molmo3::config::{self, Error as ConfigError, MOLMO3_4B};
use tensorfold_molmo3::layout::{self, Diag, Error as LayoutError, Found, Group};
use tensorfold_safetensors::dtype::DType;

const OFFICIAL_CONFIG: &str = include_str!("../fixtures/config.json");
const CATALOGUES: [&str; 2] = [
    include_str!("../fixtures/tensors-00001-00003.tsv"),
    include_str!("../fixtures/tensors-00004.tsv"),
];

fn edited(from: &str, to: &str) -> String {
    let at = OFFICIAL_CONFIG.find(from).expect("TestEditNotFound");
    assert!(!OFFICIAL_CONFIG[at + 1..].contains(from));
    OFFICIAL_CONFIG.replacen(from, to, 1)
}

fn official() -> BTreeMap<String, Found> {
    let mut table = BTreeMap::new();
    for catalogue in CATALOGUES {
        for line in catalogue.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut fields = line.split('\t');
            let name = fields.next().unwrap().to_string();
            let dtype = DType::parse(fields.next().unwrap()).unwrap();
            let shape: Vec<usize> = fields
                .next()
                .unwrap()
                .split(',')
                .map(|d| d.parse().unwrap())
                .collect();
            assert!(fields.next().is_none());
            assert!(table.insert(name, Found { dtype, shape }).is_none());
        }
    }
    assert_eq!(table.len(), 733);
    table
}

#[test]
fn molmo3_config_the_pinned_4b_config_parses_to_its_own_numbers() {
    let cfg = config::parse(OFFICIAL_CONFIG).unwrap();
    assert_eq!(cfg, MOLMO3_4B);
    assert_eq!(cfg.text.layers, 36);
    assert_eq!(cfg.text.theta, 5e6);
    assert_eq!(cfg.vision.layers, 25);
    assert_eq!(cfg.adapter.feature_layers, [24, 18]);
    assert_eq!(cfg.tokens.image_col, 151939);
}

#[test]
fn molmo3_config_each_changed_field_is_refused_by_kind() {
    let cases = [
        ("\"model_type\": \"molmo3\"", "\"model_type\": \"molmo2\"", ConfigError::UnsupportedMolmo3Config),
        ("\"dtype\": \"float32\"", "\"dtype\": \"bfloat16\"", ConfigError::UnsupportedMolmo3Config),
        ("\"Molmo3ForConditionalGeneration\"", "\"Molmo3ForCausalLM\"", ConfigError::UnsupportedMolmo3Config),
        ("\"qk_norm_type\": \"qwen3\"", "\"qk_norm_type\": \"olmo\"", ConfigError::UnsupportedMolmo3Config),
        ("\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"", ConfigError::UnsupportedMolmo3Config),
        ("\"rope_type\": \"default\"", "\"rope_type\": \"default\", \"factor\": 2.0", ConfigError::UnsupportedMolmo3Config),
        ("\"hidden_act\": \"gelu_pytorch_tanh\"", "\"hidden_act\": \"gelu\"", ConfigError::UnsupportedMolmo3Config),
        ("\"mlp_bias\": false", "\"mlp_bias\": true", ConfigError::UnsupportedMolmo3Config),
        ("\"use_cache\": true", "\"use_cache\": true, \"sliding_window\": 4096", ConfigError::UnsupportedMolmo3Config),
        ("\"rope_theta\": 5000000.0", "\"rope_theta\": 1000000.0", ConfigError::UnsupportedMolmo3Geometry),
        ("\"num_hidden_layers\": 36", "\"num_hidden_layers\": 28", ConfigError::UnsupportedMolmo3Geometry),
        ("\"vocab_size\": 152064", "\"vocab_size\": 153600", ConfigError::UnsupportedMolmo3Geometry),
        ("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 3", ConfigError::BadMolmo3Text),
        ("\"num_hidden_layers\": 25", "\"num_hidden_layers\": 24", ConfigError::BadMolmo3Adapter),
        ("    24,\n      18\n", "    24,\n      24\n", ConfigError::BadMolmo3Adapter),
        ("    24,\n      18\n", "    24\n", ConfigError::UnsupportedMolmo3Geometry),
        ("    378,\n      378\n", "    378,\n      392\n", ConfigError::UnsupportedMolmo3Geometry),
        ("\"num_position_embeddings\": 729", "\"num_position_embeddings\": 576", ConfigError::BadMolmo3Vision),
        ("\"text_hidden_size\": 2560", "\"text_hidden_size\": 2048", ConfigError::BadMolmo3Adapter),
        ("\"image_col_id\": 151939", "\"image_col_id\": 152064", ConfigError::BadMolmo3Tokens),
        ("\"subpatch_hidden_size\": 512", "\"subpatch_hidden_size\": 256", ConfigError::UnsupportedMolmo3Geometry),
        ("\"hidden_size\": 2560", "\"hidden_size\": \"2560\"", ConfigError::BadMolmo3Config),
    ];
    for (from, to, want) in cases {
        let text = edited(from, to);
        assert_eq!(config::parse(&text), Err(want), "edit {from} -> {to}");
    }
    assert_eq!(config::parse("[]").unwrap_err(), ConfigError::BadMolmo3Config);
    assert_eq!(config::parse("{}").unwrap_err(), ConfigError::BadMolmo3Config);
    assert_eq!(config::parse("{").unwrap_err(), ConfigError::BadMolmo3Config);
}

#[test]
fn molmo3_layout_pinned_shard_headers_admitted_every_tensor_f32_none_left_over() {
    let table = official();
    let mut diag = Diag::default();
    layout::check(&MOLMO3_4B, &table, Some(&mut diag)).unwrap();
    for found in table.values() {
        assert_eq!(found.dtype, DType::F32);
    }
    let want = layout::expected(&config::parse(OFFICIAL_CONFIG).unwrap()).unwrap();
    assert_eq!(table.len(), want.len());
    let mut groups = [0usize; 4];
    for t in &want {
        let i = match t.group {
            Group::Text => 0,
            Group::Vision => 1,
            Group::Adapter => 2,
            Group::Heads => 3,
        };
        groups[i] += 1;
    }
    assert_eq!(groups, [292, 403, 10, 28]);
}

#[test]
fn molmo3_layout_missing_extra_reshaped_or_retyped_tensor_refused_and_named() {
    let mut table = official();
    let mut diag = Diag::default();
    let gone = "model.transformer.blocks.35.k_norm.weight";
    let kept = table.remove(gone).unwrap();
    assert_eq!(
        layout::check(&MOLMO3_4B, &table, Some(&mut diag)),
        Err(LayoutError::MissingMolmo3Tensor)
    );
    assert_eq!(diag.name(), gone);
    table.insert(gone.into(), kept);
    layout::check(&MOLMO3_4B, &table, Some(&mut diag)).unwrap();

    let extra = "model.vit.transformer.resblocks.25.attention.wq.weight";
    let sample = table
        .get("model.vit.transformer.resblocks.24.attention.wq.weight")
        .unwrap()
        .clone();
    table.insert(extra.into(), sample);
    assert_eq!(
        layout::check(&MOLMO3_4B, &table, Some(&mut diag)),
        Err(LayoutError::UnexpectedMolmo3Tensor)
    );
    assert_eq!(diag.name(), extra);
    table.remove(extra);
    layout::check(&MOLMO3_4B, &table, Some(&mut diag)).unwrap();

    let edits: [(&str, usize, usize, LayoutError); 4] = [
        ("model.transformer.blocks.0.att_proj.weight", 0, 4096, LayoutError::Molmo3TensorShape),
        ("model.vit.patch_embedding.weight", 1, 1176, LayoutError::Molmo3TensorShape),
        ("model.connector.positional_embeddings.bias", 1, 1152, LayoutError::Molmo3TensorShape),
        ("model.mask_affinity.conv.weight", 3, 1, LayoutError::Molmo3TensorShape),
    ];
    for (name, dim, value, err) in edits {
        let before = {
            let slot = table.get_mut(name).unwrap();
            let before = slot.clone();
            slot.shape[dim] = value;
            before
        };
        assert_eq!(layout::check(&MOLMO3_4B, &table, Some(&mut diag)), Err(err));
        assert_eq!(diag.name(), name);
        *table.get_mut(name).unwrap() = before;
    }

    table
        .get_mut("model.vit.positional_embedding")
        .unwrap()
        .shape
        .push(1);
    assert_eq!(
        layout::check(&MOLMO3_4B, &table, Some(&mut diag)),
        Err(LayoutError::Molmo3TensorShape)
    );
    table
        .get_mut("model.vit.positional_embedding")
        .unwrap()
        .shape
        .pop();

    for dtype in [DType::BF16, DType::F16, DType::F64] {
        table.get_mut("lm_head.weight").unwrap().dtype = dtype;
        assert_eq!(
            layout::check(&MOLMO3_4B, &table, Some(&mut diag)),
            Err(LayoutError::Molmo3TensorDtype)
        );
        assert_eq!(diag.name(), "lm_head.weight");
        table.get_mut("lm_head.weight").unwrap().dtype = DType::F32;
    }
    layout::check(&MOLMO3_4B, &table, Some(&mut diag)).unwrap();
}

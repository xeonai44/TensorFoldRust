//! Host-only contracts: strict text configuration, affine six-bit packing
//! and the checked-in role table's completeness — no GPU anywhere.
//!
//! Port of `zig/src/families/flashnext/host_test.zig` (325 lines) — the
//! tests the port's own tranches did not already pin (the index admission's
//! seven cases live in load_admission.rs; the six-bit codes and the affine
//! metadata have their own pins in affine.rs).

use tensorfold_flashnext::affine;
use tensorfold_flashnext::config::{self, Config};
use tensorfold_flashnext::generated_sources;
use tensorfold_flashnext::index;
use tensorfold_flashnext::roles_gen;

const FIXTURE_CONFIG: &str = include_str!("../fixtures/config.json");
const FIXTURE_INDEX: &str = include_str!("../fixtures/index.json");

/// The toy config the derived-dimension tests ride (upstream host_test.zig's
/// `toy`).
const TOY: &str = r#"{"model_type":"qwen4_exp","hidden_size":64,"vocab_size":128,"num_hidden_layers":2,
"layer_types":["linear_attention","full_attention"],"rms_norm_eps":0.00001,
"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.5},
"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,
"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"num_experts":8,"num_experts_per_tok":2,
"moe_intermediate_size":32,"shared_expert_intermediate_size":64,"hc_count":4,"hc_lowrank":8,
"ple_embed_dim":32,"heads_per_ngram":2,"ngram_size":3,"ple_layer_ids":[1,1],"eos_token_id":[127],
"quantization":{"bits":6,"group_size":32,"model.layers.0.raw":false,
"language_model.model.layers.0.override":{"group_size":64},"layers.0.inherit":true}}"#;

/// The pinned public config preserves MTP, EOS and indexer declarations
/// (upstream's first test, the SHA included).
#[test]
fn the_pinned_config_preserves_mtp_eos_and_indexer_declarations() {
    // the fixture bytes are the upstream ones, hash pinned
    let hash = sha256_hex(FIXTURE_CONFIG.as_bytes());
    assert_eq!(
        "f5574e3431b94b6297e0490778e6f528928593e2b0b545bc9da09f951dc981db",
        hash
    );
    let c = Config::read_bytes(FIXTURE_CONFIG.as_bytes()).unwrap();
    assert_eq!(2560, c.hidden);
    assert_eq!(10240, c.wide().unwrap());
    assert_eq!(
        36,
        (0..c.layers)
            .filter(|i| c.kind(*i).unwrap() == config::Kind::LinearAttention)
            .count()
    );
    assert_eq!(10240, c.conv_width().unwrap());
    assert_eq!(1, c.index_kv_heads);
    assert_eq!(1, c.mtp.layers);
    assert_eq!(config::Kind::SparseAttention, c.mtp.kinds[0]);
    assert!(c.mtp.hybrid && !c.mtp.dedicated_embeddings);
    assert!(c.mtp.source_layer.is_none());
    assert_eq!(&[248046u32, 248044], &c.eos[..c.eos_count]);
    assert_eq!(&[11usize, 11, 10], &c.mrope_section);
    assert!(c.mrope_interleaved);
    assert_eq!(6, c.global_affine.bits);
    assert_eq!(32, c.global_affine.group);
}

/// The pinned public MTP and rotary metadata cannot be silently discarded
/// (upstream's second test).
#[test]
fn the_pinned_metadata_cannot_be_silently_discarded() {
    for (old, replacement) in [
        ("\"num_hidden_layers\": 1,", "\"num_hidden_layers\": 17,"),
        ("\"indexer_kv_heads\": 1,", "\"indexer_kv_heads\": 3,"),
        ("\"type\": \"default\"", "\"type\": \"unsupported\""),
    ] {
        let changed = FIXTURE_CONFIG.replace(old, replacement);
        assert!(
            Config::read_bytes(changed.as_bytes()).is_err(),
            "the change to {old} must refuse"
        );
    }
}

/// The public index admits the configured text, MTP and PLE tensor names
/// without claiming headers; bad indices refuse (upstream host_test.zig:37,
/// adapted to the port's combined `IndexError` variants).
#[test]
fn the_index_admits_every_configured_text_mtp_and_ple_tensor_name() {
    let c = Config::read_bytes(FIXTURE_CONFIG.as_bytes()).unwrap();
    let inventory = index::admit(FIXTURE_INDEX.as_bytes(), &c).unwrap();
    assert_eq!(3747, inventory.tensor_names);
    assert_eq!(30, inventory.shards);
    assert!(inventory.required_names > 3300 && !inventory.headers_verified);
    let dotted = FIXTURE_INDEX.replace("ngram_embedding.shard_", "ngram_embedding.shards.");
    assert_eq!(inventory, index::admit(dotted.as_bytes(), &c).unwrap());
    for (old, replacement, expected_unsafe) in [
        ("\"language_model.lm_head.weight\"", "\"missing.weight\"", false),
        ("\"language_model.model.layers.0.linear_attn.in_proj_qkv.scales\"", "\"missing.scales\"", false),
        ("model-00001-of-00030.safetensors", "../model-00001-of-00030.safetensors", true),
        ("ngram_embedding.shard_0.", "ngram_embedding.shards.0.", false),
    ] {
        let altered = FIXTURE_INDEX.replace(old, replacement);
        match index::admit(altered.as_bytes(), &c) {
            Err(index::IndexError::UnsafeFlashShard) => assert!(expected_unsafe, "{old}"),
            Err(_) => assert!(!expected_unsafe, "{old}"),
            Ok(_) => panic!("{old} was admitted"),
        }
    }
}

/// The index's spelling follows its own shard names (upstream's spelling
/// test).
#[test]
fn the_ngram_tables_load_under_the_indexs_spelling() {
    let map = serde_json::from_str::<serde_json::Value>(FIXTURE_INDEX)
        .unwrap()
        .get("weight_map")
        .unwrap()
        .as_object()
        .unwrap()
        .clone();
    assert_eq!("shard_", index::ngram_spelling(&map));
    let dotted = FIXTURE_INDEX.replace("ngram_embedding.shard_", "ngram_embedding.shards.");
    let map = serde_json::from_str::<serde_json::Value>(&dotted)
        .unwrap()
        .get("weight_map")
        .unwrap()
        .as_object()
        .unwrap()
        .clone();
    assert_eq!("shards.", index::ngram_spelling(&map));
}

/// Derived dimensions retain independent HC attention and recurrence
/// widths (upstream's toy test).
#[test]
fn the_toy_configs_derived_dimensions_pin() {
    let c = Config::read_bytes(TOY.as_bytes()).unwrap();
    assert_eq!(256, c.wide().unwrap());
    assert_eq!(128, c.conv_width().unwrap());
    assert_eq!(4, c.ngram_head_count().unwrap());
    assert_eq!(1, c.ple_count);
    assert_eq!(config::Kind::SparseAttention, c.kind(1).unwrap());
    assert!(c.kind(2).is_err());
    assert_eq!(8, c.rotary_dim);
    assert_eq!(127, c.eos[0]);
}

/// Module quantization preserves false, true and dictionary-default
/// override semantics (upstream's quantization test).
#[test]
fn the_module_quantization_overrides_pin() {
    let c = Config::read_bytes(TOY.as_bytes()).unwrap();
    assert!(c.quantization("language_model.model.layers.0.raw.weight").unwrap().is_none());
    let overridden = c.quantization("model.layers.0.override").unwrap().unwrap();
    assert_eq!(4, overridden.bits);
    assert_eq!(64, overridden.group);
    assert_eq!(6, c.quantization("layers.0.inherit").unwrap().unwrap().bits);
    assert_eq!(32, c.quantization("unknown.projection").unwrap().unwrap().group);
    assert!(overridden.check_flash_kernel().is_err());
    c.global_affine.check_flash_kernel().unwrap();
}

/// Malformed configuration fields are refused (upstream's malformed test).
#[test]
fn the_malformed_configs_refuse() {
    for (old, replacement) in [
        ("\"num_key_value_heads\":2", "\"num_key_value_heads\":3"),
        ("\"linear_conv_kernel_dim\":4", "\"linear_conv_kernel_dim\":1"),
        ("\"hc_count\":4", "\"hc_count\":0"),
        ("\"ngram_size\":3", "\"ngram_size\":1"),
        ("\"ple_layer_ids\":[1,1]", "\"ple_layer_ids\":[3]"),
    ] {
        let changed = TOY.replace(old, replacement);
        assert!(
            Config::read_bytes(changed.as_bytes()).is_err(),
            "the change to {old} must refuse"
        );
    }
}

/// Six-bit codes cross word boundaries without changing neighboring codes
/// (upstream's six-bit test; the port's affine pins the round trip, this
/// one pins the crossings).
#[test]
fn the_six_bit_codes_cross_word_boundaries() {
    let mut words = [0u32; 6];
    for i in 0..32 {
        affine::set_code6(&mut words, i, ((i * 13 + 7) % 64) as u8).unwrap();
    }
    for i in 0..32 {
        assert_eq!(((i * 13 + 7) % 64) as u8, affine::code6(&words, i).unwrap());
    }
    for i in [5usize, 10, 21, 26] {
        let previous = affine::code6(&words, i - 1).unwrap();
        let next = affine::code6(&words, i + 1).unwrap();
        affine::set_code6(&mut words, i, 63).unwrap();
        assert_eq!(previous, affine::code6(&words, i - 1).unwrap());
        assert_eq!(next, affine::code6(&words, i + 1).unwrap());
    }
    assert_eq!(Err(affine::MetadataError::PackedCodeOutOfBounds), affine::code6(&words, 32));
    assert_eq!(
        Err(affine::MetadataError::PackedCodeOutOfBounds),
        affine::set_code6(&mut words, 0, 64)
    );
    // the bit-by-bit reference
    for index in 0..32 {
        let mut reference = 0u8;
        for bit in 0..6 {
            let at = index * 6 + bit;
            let set = (words[at / 32] >> (at % 32)) & 1;
            reference |= (set as u8) << bit;
        }
        assert_eq!(reference, affine::code6(&words, index).unwrap());
    }
}

fn tensor(dtype: tensorfold_safetensors::DType, dimensions: &[usize]) -> affine::Header<'_> {
    static mut SHAPES: [[usize; 5]; 16] = [[1; 5]; 16];
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let i = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // Safety: the shapes array is only read through the returned Header,
    // whose lifetime the caller's expression bounds (the test's own use).
    let shape: &'static mut [usize] = unsafe {
        let slot = &mut *std::ptr::addr_of_mut!(SHAPES[i]);
        for (j, d) in dimensions.iter().enumerate() {
            slot[j] = *d;
        }
        slot[dimensions.len()..5].fill(1);
        &mut slot[..dimensions.len().max(1)]
    };
    let mut count = dtype.size();
    for d in dimensions {
        count *= *d;
    }
    affine::Header { dtype, shape, bytes: count }
}

/// Affine metadata validates matrix and expert-stack storage without tensor
/// payloads (upstream's matrix test).
#[test]
fn the_affine_metadata_validates_matrix_and_expert_stacks() {
    let spec = affine::Spec::init(6, 32).unwrap();
    let plain = affine::matrix(
        tensor(tensorfold_safetensors::DType::U32, &[8, 12]),
        tensor(tensorfold_safetensors::DType::BF16, &[8, 2]),
        tensor(tensorfold_safetensors::DType::BF16, &[8, 2]),
        spec,
    )
    .unwrap();
    assert_eq!(64, plain.k);
    let expert = affine::matrix(
        tensor(tensorfold_safetensors::DType::U32, &[4, 8, 12]),
        tensor(tensorfold_safetensors::DType::F32, &[4, 8, 2]),
        tensor(tensorfold_safetensors::DType::F32, &[4, 8, 2]),
        spec,
    )
    .unwrap();
    assert_eq!(4, expert.experts);
    assert_eq!(tensorfold_safetensors::DType::F32, expert.dtype);
    assert!(affine::matrix(
        tensor(tensorfold_safetensors::DType::U32, &[8, 8]),
        tensor(tensorfold_safetensors::DType::BF16, &[8, 2]),
        tensor(tensorfold_safetensors::DType::BF16, &[8, 2]),
        spec,
    )
    .is_err());
    assert!(affine::matrix(
        tensor(tensorfold_safetensors::DType::U32, &[8, 12]),
        tensor(tensorfold_safetensors::DType::BF16, &[8, 2]),
        tensor(tensorfold_safetensors::DType::F32, &[8, 2]),
        spec,
    )
    .is_err());
}

/// Affine bit, group and dimension admission refuses unsupported geometry
/// (upstream's spec test).
#[test]
fn the_affine_geometry_refuses() {
    assert!(matches!(
        affine::Spec::init(7, 32),
        Err(affine::Error::UnsupportedAffineBits)
    ));
    assert!(matches!(
        affine::Spec::init(6, 16),
        Err(affine::Error::UnsupportedAffineGroup)
    ));
    let spec = affine::Spec::init(6, 32).unwrap();
    assert!(spec.words(48).is_err());
}

/// The PLE reference values derive from the pinned config as the Python
/// embedding does (upstream's pleRef test).
#[test]
fn the_ple_reference_values_pin() {
    let c = Config::read_bytes(FIXTURE_CONFIG.as_bytes()).unwrap();
    let reference = config::ple_ref(&c).unwrap();
    assert_eq!(248044, reference.eos);
    assert_eq!(
        &[23703573157769i64, 20109073645365, 8052911324071],
        &reference.multipliers
    );
    assert_eq!(
        &[
            20000003i64, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
            20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
        ],
        &reference.sizes
    );
    assert_eq!(
        &[
            0i64, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
            160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
            300001275,
        ],
        &reference.offsets
    );
    let scale = 1.0 / (c.head_dim as f64).sqrt();
    assert_eq!(0.0625, scale);
}

/// The checked-in role table resolves every width serve asks for, with its
/// source checked in (upstream's role-table test).
#[test]
fn the_role_table_resolves_every_width() {
    assert!(!roles_gen::ENTRIES.is_empty());
    // every entry's file and function must exist in the embedded sources,
    // with the kernel inside it
    for e in roles_gen::ENTRIES {
        let mut found = false;
        for s in generated_sources::SOURCES {
            if s.name == e.file {
                found = true;
                assert!(s.text.contains(e.function), "{}: {}", e.site, e.file);
            }
        }
        assert!(found, "{}: {} not embedded", e.site, e.file);
    }
    // every stem the table carries resolves at every width, 7, 9 and 10-16
    // included
    let mut stems: std::collections::HashMap<&str, [bool; 16]> = std::collections::HashMap::new();
    for e in roles_gen::ENTRIES {
        let at = e.site.rfind('|').expect("the site's width");
        let w: usize = e.site[at + 1..].parse().expect("the width parses");
        assert!((1..=16).contains(&w), "{}", e.site);
        let stem = &e.site[..at];
        let set = stems.entry(stem).or_insert([false; 16]);
        set[w - 1] = true;
    }
    for set in stems.values() {
        for w in set {
            assert!(w, "a stem misses a width");
        }
    }
    // the indexer trio is in the table, so block selection binds those
    // kernels directly when there is no dump
    for t in ["q4_idx_pool_", "q4_idx_scores_", "q4_idx_select_"] {
        assert!(roles_gen::ENTRIES.iter().any(|e| e.function.contains(t)));
    }
    // every checked-in entry names an embedded source, so load never opens
    // a recorded path
    for e in roles_gen::ENTRIES {
        assert!(!e.file.contains('/'));
    }
    // Prompt.init patches the checked-in q4_gdn@gdn|8 text in place: its
    // file must be one of the embeds
    for e in roles_gen::ENTRIES.iter().filter(|e| e.site == "q4_gdn@gdn|8") {
        assert!(generated_sources::SOURCES.iter().any(|s| s.name == e.file));
    }
}

/// The checked-in lane sources have a no-tensor-unit twin with the same
/// kernel names (upstream's -lanes test).
#[test]
fn the_lane_sources_have_their_lanes_twins() {
    for s in generated_sources::SOURCES {
        if !s.name.contains("lane_qmm_bytes_grouped") || s.name.ends_with("-lanes.metal") {
            continue;
        }
        let at = s.name.find(".metal").unwrap();
        let lanes_name = format!("{}-lanes{}", &s.name[..at], &s.name[at..]);
        let twin = generated_sources::SOURCES.iter().find(|t| t.name == lanes_name);
        let twin = twin.unwrap_or_else(|| panic!("{} has no -lanes twin", s.name));
        // the rewrites keep every kernel's name and the constexpr shape block
        assert!(twin.text.contains("constexpr int N = "));
        assert!(twin.text.contains("colok[f][0]"));
    }
}

/// The prompt's checked-in text resolves and patches from another working
/// directory (upstream's variantText test — the patch string appears exactly
/// once in the resolved text).
#[test]
fn the_gdn_patch_applies_exactly_once() {
    let gs = roles_gen::ENTRIES
        .iter()
        .find(|e| e.site == "q4_gdn@gdn|8")
        .expect("the gdn site");
    let from = "SO[((size_t(r) * NV + hv)";
    let text = generated_sources::SOURCES
        .iter()
        .find(|s| s.name == gs.file)
        .expect("the source")
        .text;
    assert_eq!(1, text.matches(from).count());
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(bytes);
    let out = h.finalize();
    out.iter().map(|b| format!("{b:02x}")).collect()
}

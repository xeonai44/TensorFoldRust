//! Kimi K3/K3.1 release configs: port of `zig/src/families/kimi_k3/config_test.zig`
//! (73 lines, 6 walks) over the copied `fixtures/k3-config.json` and
//! `fixtures/k31-config.json`.

use crate::config::{self, Config, Error};
use crate::dsa_config::{self, Indexer};

const K3_FIXTURE: &[u8] = include_bytes!("../tests/fixtures/k3-config.json");
const K31_FIXTURE: &[u8] = include_bytes!("../tests/fixtures/k31-config.json");

/// Unwrap the DSA refusal carried by a config refusal (upstream's flat error set).
fn dsa_error(result: Result<Config, Error>) -> Option<dsa_config::Error> {
    match result {
        Err(Error::Dsa(e)) => Some(e),
        Err(_) => None,
        Ok(_) => None,
    }
}

/// Upstream: `config_test.zig:6  test "K3.1 release config cannot silently select K3 dense MLA"`.
#[test]
fn k31_release_config_cannot_silently_select_k3_dense_mla() {
    let k3 = config::parse(K3_FIXTURE).expect("k3 config");
    let k31 = config::parse(K31_FIXTURE).expect("k31 config");
    assert_ne!(k3, k31);
    assert_eq!(k3.dsa, None);
    assert_eq!(k31.dsa, Some(Indexer::geometry()));
}

/// Upstream: `config_test.zig:12  test "K3 release config retains every previous default"`.
#[test]
fn k3_release_config_retains_every_previous_default() {
    let k3 = config::parse(K3_FIXTURE).expect("k3 config");
    assert_eq!(k3, Config::default());
    let k31 = config::parse(K31_FIXTURE).expect("k31 config");
    let dsa = k31.dsa.expect("K3.1 declares DSA");
    assert_eq!(dsa.heads, 32);
    assert_eq!(dsa.dim, 128);
    assert_eq!(dsa.topk, 2048);
}

/// Upstream: `config_test.zig:21  test "K3.1 refuses unsupported index geometry and cadence instead of ignoring them"`.
#[test]
fn k31_refuses_unsupported_index_geometry_and_cadence_instead_of_ignoring_them() {
    let fixture = std::str::from_utf8(K31_FIXTURE).expect("UTF-8 fixture");
    for (from, to) in [
        ("\"index_topk\": 2048", "\"index_topk\": 2047"),
        ("\"index_head_dim\": 128", "\"index_head_dim\": 64"),
        ("\"index_num_heads\": 32", "\"index_num_heads\": 16"),
        ("\"index_rope_dim\": 0", "\"index_rope_dim\": 64"),
        (
            "\"index_k_norm_type\": \"layernorm\"",
            "\"index_k_norm_type\": \"rmsnorm\"",
        ),
        ("\"index_topk_freq\": 1", "\"index_topk_freq\": 2"),
        (
            "\"index_skip_topk_offset\": 1",
            "\"index_skip_topk_offset\": 0",
        ),
        ("\"hidden_size\": 7168", "\"hidden_size\": -1"),
        ("\"q_lora_rank\": 1536", "\"q_lora_rank\": 1536.5"),
        ("\"gate_lower_bound\": -5.0", "\"gate_lower_bound\": -4.0"),
        (
            "\"mla_use_output_gate\": true",
            "\"mla_use_output_gate\": false",
        ),
    ] {
        let changed = fixture.replace(from, to);
        assert_ne!(changed, fixture);
        assert_eq!(
            dsa_error(config::parse(changed.as_bytes())),
            Some(dsa_config::Error::UnsupportedK31Shape),
            "change {from} -> {to}"
        );
    }
}

/// Upstream: `config_test.zig:43  test "K3.1 dsa layers must equal full attention layers without duplicates or invalid indices"`.
#[test]
fn k31_dsa_layers_must_equal_full_attention_layers_without_duplicates_or_invalid_indices() {
    let fixture = std::str::from_utf8(K31_FIXTURE).expect("UTF-8 fixture");
    for bad in ["0", "94", "8", "5"] {
        let changed = fixture.replace(
            "\"dsa_layers\": [\n        4,",
            &format!("\"dsa_layers\": [\n        {bad},"),
        );
        assert_ne!(changed, fixture);
        assert_eq!(
            dsa_error(config::parse(changed.as_bytes())),
            Some(dsa_config::Error::BadK31Layers),
            "bad layer {bad}"
        );
    }
}

/// Upstream: `config_test.zig:52  test "K3.1 requires DSA and cannot be hidden behind K3 identity or a null config"`.
#[test]
fn k31_requires_dsa_and_cannot_be_hidden_behind_k3_identity_or_a_null_config() {
    let fixture = std::str::from_utf8(K31_FIXTURE).expect("UTF-8 fixture");
    let no_dsa = fixture.replace("\"dsa_config\"", "\"unsupported_dsa\"");
    assert_eq!(
        dsa_error(config::parse(no_dsa.as_bytes())),
        Some(dsa_config::Error::MissingK31Dsa)
    );
    let disguised = fixture.replace("\"kimi_k31\"", "\"kimi_k3\"");
    assert_eq!(
        dsa_error(config::parse(disguised.as_bytes())),
        Some(dsa_config::Error::UnsupportedK31Identity)
    );
    assert_eq!(config::parse(b"null"), Err(Error::BadConfig));
    assert_eq!(
        config::parse(b"{\"text_config\":null}"),
        Err(Error::BadConfig)
    );
}

/// Upstream: `config_test.zig:63  test "K3.1 cap includes prefix and every speculative or prompt row without overflow"`.
#[test]
fn k31_cap_includes_prefix_and_every_speculative_or_prompt_row_without_overflow() {
    let c = config::parse(K31_FIXTURE).expect("k31 config");
    assert_eq!(c.check_end(0, 2047), Ok(()));
    assert_eq!(c.check_end(2046, 1), Ok(()));
    assert_eq!(
        c.check_end(0, 2048),
        Err(dsa_config::Error::K31ContextLimit)
    );
    assert_eq!(
        c.check_end(2047, 1),
        Err(dsa_config::Error::K31ContextLimit)
    );
    assert_eq!(
        c.check_end(2000, 48),
        Err(dsa_config::Error::K31ContextLimit)
    );
    assert_eq!(
        c.check_end(u32::MAX, 1),
        Err(dsa_config::Error::K31ContextLimit)
    );
    let legacy = Config::default();
    assert_eq!(legacy.check_end(65536, 32), Ok(()));
}

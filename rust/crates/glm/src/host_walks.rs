//! Remaining pure-host GLM walks: config parsing gates and the pair cap.
//!
//! Mirrors the four newer inline tests of `zig/src/families/glm/config.zig`
//! (lines 346, 369, 383, 402) that the earlier five-walk config port did not
//! include, plus the fourth `learned_pair.zig` test (`:138`) and its
//! `reclaim_others`/default-cap production fields.

use crate::config::{self, Config, ConfigError, Kind};
use crate::config_dsa::text_config_json;
use crate::learned_pair;

const REAL_MLA: [u32; 11] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43];

fn real() -> String {
    text_config_json(45, 3, &REAL_MLA, 288, 154880, 4096)
}

fn with_dtype(base: &str, value: &str) -> String {
    // upstream config.zig:330 withDtype: set tensorfold_activation_dtype in text_config
    base.replace(
        "\"text_config\": {",
        &format!("\"text_config\": {{\"tensorfold_activation_dtype\": \"{value}\", "),
    )
}

/// Mirrors `config.zig:346` test "the real counts parse to the defaults;
/// smaller counts parse, other widths do not".
#[test]
fn config_real_counts_parse_to_the_defaults_and_smaller_counts_parse() {
    let real = real();
    let c = config::parse(&real).unwrap();
    assert_eq!(c.mla, Config::default().mla);
    assert_eq!(45, c.layers);
    let small = text_config_json(2, 1, &[1], 16, 8192, 4096);
    let s = config::parse(&small).unwrap();
    // upstream `whole(c) and !whole(s)` (the Metal engine's exact pinned
    // shape): the condition is inlined here because `whole` is not ported.
    let want = Config::default();
    let whole = |x: &Config| {
        x.layers == want.layers
            && x.vocab == want.vocab
            && x.dense_layers == want.dense_layers
            && x.experts == want.experts
            && x.mla == want.mla
    };
    assert!(whole(&c) && !whole(&s));
    assert_eq!(Kind::Kda, s.kind(0));
    assert_eq!(Kind::Mla, s.kind(1));
    assert_eq!(Kind::Mla, s.kind(2)); // the MTP layer
    assert_eq!(16, s.experts);
    let wide = text_config_json(2, 1, &[1], 16, 8192, 2048);
    assert_eq!(
        config::parse(&wide).unwrap_err(),
        ConfigError::NotGlm53Flash
    );
    let few = text_config_json(2, 1, &[1], 4, 8192, 4096);
    assert_eq!(config::parse(&few).unwrap_err(), ConfigError::NotGlm53Flash);
}

/// Mirrors `config.zig:369` test "qk_rope_head_dim: absent or 0 parses to a
/// 512-wide latent row; GLM-5.3-Flash refuses roped latent dims".
#[test]
fn config_qk_rope_head_dim_zero_or_absent_is_512_and_roped_refuses() {
    let real = real();
    assert_eq!(512, config::parse(&real).unwrap().latent_row());
    let zero = real.replace(
        "\"kv_lora_rank\": 512",
        "\"kv_lora_rank\": 512, \"qk_rope_head_dim\": 0",
    );
    assert_eq!(512, config::parse(&zero).unwrap().latent_row());
    let roped = real.replace(
        "\"kv_lora_rank\": 512",
        "\"kv_lora_rank\": 512, \"qk_rope_head_dim\": 64",
    );
    assert_eq!(
        config::parse(&roped).unwrap_err(),
        ConfigError::NotGlm53Flash
    );
    assert_eq!(
        576,
        Config {
            rope: 64,
            ..Config::default()
        }
        .latent_row()
    );
}

/// Mirrors `config.zig:383` test "quantization_config: EXL3 at the top level
/// or inside text_config parses as EXL3, the top level first".
#[test]
fn config_quantization_config_exl3_top_level_or_nested_top_level_first() {
    let real = real();
    assert!(!config::parse(&real).unwrap().exl3);
    let exl3 = "\"quantization_config\": {\"quant_method\": \"exl3\", \"bits\": 4}, ";
    let top = real.replace("{\"model_type\"", &format!("{{{exl3}\"model_type\""));
    let nested = real.replace("\"text_config\": {", &format!("\"text_config\": {{{exl3}"));
    for json in [&top, &nested] {
        let c = config::parse(json).unwrap();
        assert!(c.exl3 && c.head_unit == 128);
    }
    let fp8 = nested.replace(
        "{\"model_type\"",
        "{\"quantization_config\": {\"quant_method\": \"fp8\"}, \"model_type\"",
    );
    // another method at the top level: text_config's is not read
    assert!(!config::parse(&fp8).unwrap().exl3);
}

/// Mirrors `config.zig:402` test "tensorfold_activation_dtype: absent and
/// bfloat16 parse; float32 and float16 refuse by name".
#[test]
fn config_tensorfold_activation_dtype_absent_and_bfloat16_parse_others_refuse() {
    let real = real();
    config::parse(&real).unwrap();
    let bf16 = with_dtype(&real, "bfloat16");
    assert_eq!(45, config::parse(&bf16).unwrap().layers);
    let act32 = with_dtype(&real, "float32");
    assert_eq!(
        config::parse(&act32).unwrap_err(),
        ConfigError::UnsupportedActivationDtype
    );
    let act16 = with_dtype(&real, "float16");
    assert_eq!(
        config::parse(&act16).unwrap_err(),
        ConfigError::UnsupportedActivationDtype
    );
}

/// Mirrors `learned_pair.zig:138` test "by default a rank's cap prices its
/// own directory only, siblings aside", over the landed default fields
/// (`cap = maxInt`, `reclaim_others = false`; learned_pair.zig:4-9).
#[test]
fn learned_pair_default_cap_prices_own_directory_only_siblings_aside() {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    fn free(_: &str) -> Option<u64> {
        Some(100)
    }
    fn clock() -> Option<u64> {
        Some(10)
    }
    let default = learned_pair::State::default();
    assert_eq!(u64::MAX, default.cap);
    assert!(!default.reclaim_others);
    assert!(default.pending.is_none());

    let root = std::env::temp_dir().join(format!(
        "tf-glm-pair-default-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let current = root.join(format!("{:016x}", 1));
    let other = root.join(format!("{:016x}", 2));
    std::fs::create_dir(&current).unwrap();
    std::fs::create_dir(&other).unwrap();
    std::fs::write(other.join("state.bin"), vec![0u8; 96]).unwrap();
    let current = current.to_string_lossy().into_owned();
    let other = other.to_string_lossy().into_owned();

    let mut rank1 = learned_pair::State {
        admission: tensorfold_lanes::learned_disk::Admission::with_readers(free, clock),
        cap: 100,
        reclaim_others: false,
        pending: None,
    };
    rank1.admission.floor = 0;
    // the sibling's 96 bytes are not charged, and nothing is removed for room
    assert_eq!(0, rank1.need(&current, 8, 2));
    rank1.reserve(&current, 3, 8, 2).unwrap();
    rank1.finish(&current, 3, true).unwrap();
    assert!(std::path::Path::new(&other).is_dir());
    let _ = std::fs::remove_dir_all(&root);
}

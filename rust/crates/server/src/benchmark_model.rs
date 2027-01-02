//! Checkpoint facts for a receipt: repo, revision, family, file hashes and the
//! quantization label.
//!
//! Port of `zig/src/server/benchmark_model.zig` (166 lines).

use crate::benchmark_check;
use crate::benchmark_receipt::{self, Model};
use crate::json_parse;
use serde_json::Value;
use sha2::{Digest as _, Sha256};
use std::io::Read as _;
use std::path::Path;

const TOKENIZER_LIMIT: u64 = 256 << 20;
const TOKENIZER_FILES: [&str; 7] = [
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
];

/// ``config.json``'s bytes and its parsed value.
///
/// Upstream: `benchmark_model.zig:17  pub const Config`.
#[derive(Clone, Debug)]
pub struct Config {
    pub bytes: Vec<u8>,
    pub value: Value,
}

/// Why a config was refused.
///
/// Upstream: `benchmark_model.zig` error.InvalidConfig.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    InvalidConfig,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidConfig")
    }
}

impl std::error::Error for ConfigError {}

/// Why reading a config failed.
#[derive(Debug)]
pub enum ConfigReadError {
    Shared(tensorfold_core::checkpoint_config::ReadConfigError),
    InvalidConfig,
}

/// Missing is null; failed reads keep the shared reader's diagnostic and error.
///
/// Upstream: `benchmark_model.zig:20  pub fn readConfig`.
pub fn read_config(
    dir: &Path,
    problem: &mut String,
) -> Result<Option<Config>, ConfigReadError> {
    let Some(bytes) = tensorfold_core::checkpoint_config::read(dir, problem)
        .map_err(ConfigReadError::Shared)?
    else {
        return Ok(None);
    };
    match json_parse::parse(&bytes) {
        Ok(value) if value.is_object() => Ok(Some(Config { bytes, value })),
        _ => {
            *problem = format!(
                "Cannot parse config.json as a JSON object (size {} bytes; limit {} bytes)",
                bytes.len(),
                tensorfold_core::checkpoint_config::LIMIT
            );
            Err(ConfigReadError::InvalidConfig)
        }
    }
}

/// Checkpoint facts; a local directory gives hashes and labels but no name; ``drafter`` is a repo id or null.
///
/// Upstream: `benchmark_model.zig:31  pub fn describe`.
pub fn describe(
    target: &str,
    dir: &Path,
    local_dir: bool,
    families: &[tensorfold_engine::open::Family],
    drafter: Option<&str>,
) -> Result<Model, ConfigError> {
    let mut problem = String::new();
    let config = match read_config(dir, &mut problem) {
        Ok(c) => c,
        Err(ConfigReadError::InvalidConfig) => return Err(ConfigError::InvalidConfig),
        Err(ConfigReadError::Shared(_)) => return Err(ConfigError::InvalidConfig),
    };
    Ok(describe_config(
        target, dir, local_dir, families, drafter, config,
    ))
}

/// A managed benchmark reuses the admitted bytes so its labels and hash describe the same config.
///
/// Upstream: `benchmark_model.zig:37  pub fn describeConfig`.
pub fn describe_config(
    target: &str,
    dir: &Path,
    local_dir: bool,
    families: &[tensorfold_engine::open::Family],
    drafter: Option<&str>,
    config: Option<Config>,
) -> Model {
    let repo: Option<&str> = if !local_dir && benchmark_check::repo_id(target) {
        Some(target)
    } else {
        None
    };
    let mut out = Model {
        repo_id: repo.map(str::to_string),
        local: repo.is_none(),
        ..Model::default()
    };
    if repo.is_some() {
        out.revision = snapshot_revision(&dir.to_string_lossy());
    }
    if let Some(c) = &config {
        out.config_sha256 = Some(benchmark_receipt::sha256_hex(&c.bytes));
    }
    let null = Value::Null;
    let value = config.as_ref().map(|c| &c.value).unwrap_or(&null);
    if let Some(kind) = model_type(value) {
        for f in families {
            if f.model_type == kind {
                out.family = Some(kind.to_string());
            }
        }
    }
    out.quantization = quantization(value);
    out.tokenizer_sha256 = tokenizer_hash(dir);
    if let Some(d) = drafter {
        if benchmark_check::repo_id(d) {
            out.drafter_repo_id = Some(d.to_string());
        }
    }
    out
}

/// Only a matched native family can declare a managed checkpoint has no raw-text mode.
///
/// Upstream: `benchmark_model.zig:55  pub fn chatOnly`.
pub fn chat_only(config: &Config, families: &[tensorfold_engine::open::Family]) -> bool {
    let Some(kind) = model_type(&config.value) else {
        return false;
    };
    for family in families {
        if family.model_type == kind {
            return !family.raw_text;
        }
    }
    false
}

/// The bytes of the ``*.safetensors`` files in ``dir``, through a cache snapshot's links; 0 when unreadable.
///
/// Upstream: `benchmark_model.zig:62  pub fn weightBytes`.
pub fn weight_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total: u64 = 0;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.ends_with(".safetensors") {
            continue;
        }
        let Ok(meta) = std::fs::metadata(entry.path()) else {
            continue;
        };
        if meta.is_file() {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

/// The commit a HF cache snapshot directory is named for (40 or 64 lowercase hex), for receipts and manifests.
///
/// Upstream: `benchmark_model.zig:76  pub fn snapshotRevision`.
pub fn snapshot_revision(dir: &str) -> Option<String> {
    let path = Path::new(dir);
    let name = path.file_name()?.to_string_lossy().into_owned();
    let parent = path.parent()?.file_name()?.to_string_lossy().into_owned();
    if parent == "snapshots"
        && (name.len() == 40 || name.len() == 64)
        && lower_hex(&name)
    {
        Some(name)
    } else {
        None
    }
}

/// An attached server's facts: only the public ID it was asked for.
///
/// Upstream: `benchmark_model.zig:84  pub fn attached`.
pub fn attached(target: &str, target_is_path: bool) -> Model {
    let public = !target_is_path && benchmark_check::repo_id(target);
    Model {
        repo_id: if public { Some(target.to_string()) } else { None },
        local: !public,
        ..Model::default()
    }
}

fn lower_hex(s: &str) -> bool {
    s.bytes()
        .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
}

/// The canonical ``model_type`` (``qwen4_moe`` reads ``qwen4_exp``), else ``text_config.model_type``, non-empty.
///
/// Upstream: `drafter.zig:10  pub fn modelType`.
pub fn model_type(config: &Value) -> Option<&str> {
    if let Some(t) = config.get("model_type") {
        if crate::json::truthy(t) {
            let s = t.as_str()?;
            return Some(tensorfold_core::checkpoint_config::canonical_model_type(s));
        }
    }
    let text = config.get("text_config")?;
    let t = text.get("model_type")?;
    Some(tensorfold_core::checkpoint_config::canonical_model_type(t.as_str()?))
}

/// A drafter made for one family and shape.
struct Known {
    model_type: &'static str,
    hidden: i64,
    layers: i64,
    repo: &'static str,
}

const KNOWN_DRAFTERS: [Known; 1] = [Known {
    model_type: "qwen3_5",
    hidden: 5120,
    layers: 64,
    repo: "z-lab/Qwen3.8-27B-DFlash2",
}];

/// The repo ID of the drafter made for this checkpoint's family and shape (Qwen3.8-27B's DFlash2), else null.
///
/// Upstream: `drafter.zig:26  pub fn knownDrafter`.
pub fn known_drafter(config: &Value) -> Option<&'static str> {
    let kind = model_type(config)?;
    for d in &KNOWN_DRAFTERS {
        if kind != d.model_type {
            continue;
        }
        for source in [Some(config), config.get("text_config")] {
            let Some(src) = source else {
                continue;
            };
            let hidden = src
                .get("hidden_size")
                .and_then(crate::json::int64)
                .unwrap_or(-1);
            let layers = src
                .get("num_hidden_layers")
                .and_then(crate::json::int64)
                .unwrap_or(-1);
            if hidden == d.hidden && layers == d.layers {
                return Some(d.repo);
            }
        }
    }
    None
}

const METHODS: [&str; 7] = [
    "mlx",
    "exl3",
    "modelopt",
    "compressed-tensors",
    "awq",
    "gptq",
    "bitsandbytes",
];
const DETAILS: [&str; 11] = [
    "nvfp4",
    "mxfp4",
    "mxfp8",
    "fp8",
    "fp4",
    "mixed_precision",
    "affine",
    "float-quantized",
    "pack-quantized",
    "int-quantized",
    "w4a16_nvfp4",
];

/// The quantization label (``mlx-4bit-g64``): an allowlisted method, details, bits and group; else null.
///
/// Upstream: `benchmark_model.zig:108  pub fn quantization`.
pub fn quantization(config: &Value) -> Option<String> {
    if !config.is_object() {
        return None;
    }
    let text = config.get("text_config");
    let text_obj = text.filter(|t| t.is_object());
    for source in [Some(config), text_obj] {
        let Some(src) = source else {
            continue;
        };
        for key in ["quantization", "quantization_config"] {
            let Some(q) = src.get(key) else {
                continue;
            };
            let Some(qo) = q.as_object() else {
                continue;
            };
            if qo.is_empty() {
                continue;
            }
            let method = match q.get("quant_method") {
                Some(m) => m.as_str().map(str::to_lowercase).unwrap_or_default(),
                None => {
                    if qo.contains_key("bits") {
                        "mlx".to_string()
                    } else {
                        String::new()
                    }
                }
            };
            if !METHODS.contains(&method.as_str()) {
                return None;
            }
            let mut parts: Vec<String> = vec![method];
            for k in ["quant_algo", "format", "mode"] {
                if let Some(v) = q.get(k).and_then(Value::as_str) {
                    let lower = v.to_lowercase();
                    if DETAILS.contains(&lower.as_str()) {
                        parts.push(lower);
                    }
                }
            }
            if let Some(n) = q.get("bits").and_then(crate::json::int64) {
                if (1..=32).contains(&n) {
                    parts.push(format!("{n}bit"));
                }
            }
            if let Some(n) = q.get("group_size").and_then(crate::json::int64) {
                if (1..=4096).contains(&n) {
                    parts.push(format!("g{n}"));
                }
            }
            return Some(parts.join("-"));
        }
    }
    if config.as_object().is_some_and(|o| !o.is_empty()) {
        Some("unquantized".into())
    } else {
        None
    }
}

/// sha256 over the tokenizer files present, each framed ``name NUL size NUL``; null when none or past 256 MiB.
///
/// Upstream: `benchmark_model.zig:138  pub fn tokenizerHash`.
pub fn tokenizer_hash(dir: &Path) -> Option<String> {
    let mut h = Sha256::new();
    let mut total: u64 = 0;
    let mut found = 0usize;
    let mut chunk = vec![0u8; 1 << 20];
    for name in TOKENIZER_FILES {
        let path = dir.join(name);
        let Ok(mut file) = std::fs::File::open(&path) else {
            continue;
        };
        let Ok(meta) = file.metadata() else {
            return None;
        };
        if !meta.is_file() {
            continue;
        }
        total = total.saturating_add(meta.len());
        if total > TOKENIZER_LIMIT {
            return None;
        }
        h.update(format!("{name}\0{}\0", meta.len()).as_bytes());
        let mut seen: u64 = 0;
        loop {
            let n = match file.read(&mut chunk) {
                Ok(n) => n,
                Err(_) => return None,
            };
            if n == 0 {
                break;
            }
            seen += n as u64;
            if seen > meta.len() {
                return None;
            }
            h.update(&chunk[..n]);
        }
        if seen != meta.len() {
            return None;
        }
        found += 1;
    }
    if found == 0 {
        return None;
    }
    Some(benchmark_receipt::hex(&h.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::open::Family;

    const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
    const CONFIG: &str = "{\"model_type\": \"qwen3_5\", \"quantization\": {\"bits\": 4, \"group_size\": 64}, \"_name_or_path\": \"/home/example/private-checkpoint\"}";

    fn tmp(tag: &str) -> std::path::PathBuf {
        crate::benchmark_receipt::test_support::tmp_dir(tag)
    }

    fn checkpoint(root: &Path, parts: &[&str], config_text: &str) -> std::path::PathBuf {
        let mut dir = root.to_path_buf();
        for p in parts {
            dir = dir.join(p);
        }
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config_text).unwrap();
        std::fs::write(dir.join("tokenizer.json"), "{\"version\":\"1.0\"}").unwrap();
        dir
    }

    /// Upstream: `benchmark_facts_test.zig:32  test "a local checkpoint
    /// yields hashes and labels but never its name or path"`.
    #[test]
    fn a_local_checkpoint_yields_hashes_and_labels_but_never_its_name_or_path() {
        let root = tmp("model-local");
        let dir = checkpoint(&root, &["private-checkpoint"], CONFIG);
        let families = [Family::new("qwen3_5", &[])];
        let m = describe(
            &dir.to_string_lossy(),
            &dir,
            true,
            &families,
            None,
        )
        .unwrap();
        assert!(m.repo_id.is_none() && m.revision.is_none() && m.local);
        assert_eq!(m.family.as_deref(), Some("qwen3_5"));
        assert_eq!(m.quantization.as_deref(), Some("mlx-4bit-g64"));
        assert_eq!(
            m.config_sha256.as_deref(),
            Some(benchmark_receipt::sha256_hex(CONFIG.as_bytes()).as_str())
        );
        assert!(m.tokenizer_sha256.is_some());
        let v = benchmark_receipt::value(
            "x",
            "x",
            &m,
            &benchmark_receipt::Runtime {
                tensorfold_version: "x".into(),
                backend: "mlx".into(),
                python_version: "none".into(),
                platform: "macos".into(),
                driver: None,
            },
            &benchmark_receipt::Hardware::default(),
            &benchmark_receipt::Settings {
                thinking_mode: None,
                tokens: 2,
                repetitions: 1,
                temperatures: vec![0.0],
                serial: false,
                context_tokens: None,
                managed: true,
                rank_count: None,
                group: None,
                kv_cache: Some("bf16".into()),
            },
            &[],
        );
        let text = crate::json::stringify(
            v.get("model").unwrap(),
            &crate::json_write::Options::default(),
        );
        for leak in [
            root.to_string_lossy().as_ref(),
            "private-checkpoint",
            "_name_or_path",
        ] {
            assert!(!text.contains(leak), "{text}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `benchmark_facts_test.zig:52  test "a cached repo takes
    /// its revision from the snapshot directory; a drafter repo is named, a
    /// drafter path is not"`.
    #[test]
    fn a_cached_repo_takes_its_revision_from_the_snapshot_directory_and_a_drafter_repo_is_named_a_drafter_path_is_not() {
        let root = tmp("model-cached");
        let dir = checkpoint(&root, &["snapshots", REVISION], CONFIG);
        let families = [Family::new("qwen3_5", &[])];
        let m = describe("example/model", &dir, false, &families, Some("example/draft")).unwrap();
        assert!(!m.local);
        assert_eq!(m.repo_id.as_deref(), Some("example/model"));
        assert_eq!(m.revision.as_deref(), Some(REVISION));
        assert_eq!(m.drafter_repo_id.as_deref(), Some("example/draft"));
        assert!(describe("example/model", &dir, false, &[], Some(&dir.to_string_lossy()))
            .unwrap()
            .drafter_repo_id
            .is_none());
        assert!(describe("example/model", &dir, false, &[], None)
            .unwrap()
            .family
            .is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `benchmark_facts_test.zig:144  test "a known drafter is
    /// named only for a target of its family and shape"`.
    #[test]
    fn a_known_drafter_is_named_only_for_a_target_of_its_family_and_shape() {
        for (config, want) in [
            ("{\"model_type\": \"qwen3_5\", \"hidden_size\": 5120, \"num_hidden_layers\": 64}", Some("z-lab/Qwen3.8-27B-DFlash2")),
            ("{\"text_config\": {\"model_type\": \"qwen3_5\", \"hidden_size\": 5120, \"num_hidden_layers\": 64}}", Some("z-lab/Qwen3.8-27B-DFlash2")),
            ("{\"model_type\": \"qwen3_5\", \"hidden_size\": 2048, \"num_hidden_layers\": 40}", None),
            ("{\"model_type\": \"qwen3_5\", \"hidden_size\": 5120}", None),
            ("{\"model_type\": \"nemotron_h\", \"hidden_size\": 5120, \"num_hidden_layers\": 64}", None),
            ("[]", None),
        ] {
            let v = json_parse::parse(config.as_bytes()).unwrap();
            assert_eq!(known_drafter(&v), want, "{config}");
        }
    }

    /// Upstream: `benchmark_facts_test.zig:162  test "the tokenizer hash
    /// covers the chat template and not the weights; malformed config is refused"`.
    #[test]
    fn the_tokenizer_hash_covers_the_chat_template_and_not_the_weights_and_malformed_config_is_refused() {
        let root = tmp("model-tok");
        let dir = checkpoint(&root, &["target"], CONFIG);
        let before = tokenizer_hash(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), "weights would not be read").unwrap();
        assert_eq!(tokenizer_hash(&dir).unwrap(), before);
        std::fs::write(dir.join("chat_template.jinja"), "{{ messages }}").unwrap();
        assert_ne!(tokenizer_hash(&dir).unwrap(), before);
        std::fs::write(dir.join("config.json"), " ".repeat((4 << 20) + 1)).unwrap();
        let families = [Family::new("qwen3_5", &[])];
        assert_eq!(
            describe(&dir.to_string_lossy(), &dir, true, &families, None),
            Err(ConfigError::InvalidConfig)
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `benchmark_facts_test.zig:181  test "quantization labels
    /// come only from the allowlist"`.
    #[test]
    fn quantization_labels_come_only_from_the_allowlist() {
        for (config, want) in [
            (CONFIG, Some("mlx-4bit-g64")),
            ("{\"text_config\": {\"quantization_config\": {\"quant_method\": \"ModelOpt\", \"quant_algo\": \"NVFP4\", \"group_size\": 16}}}", Some("modelopt-nvfp4-g16")),
            ("{\"model_type\": \"x\"}", Some("unquantized")),
            ("{}", None),
            ("{\"model_type\": \"private-family\", \"quantization_config\": {\"quant_method\": \"private-format\", \"quant_algo\": \"/home/example/private\", \"bits\": \"secret\"}}", None),
            ("{\"quantization\": {\"quant_method\": \"awq\", \"mode\": \"/home/x\", \"bits\": true, \"group_size\": 99999}}", Some("awq")),
        ] {
            let v = json_parse::parse(config.as_bytes()).unwrap();
            assert_eq!(quantization(&v), want.map(str::to_string), "{config}");
        }
    }

    /// Upstream: `benchmark_facts_test.zig:446  test "renamed model_types
    /// read canonical: qwen4_moe checkpoint passes the family check as qwen4_exp"`.
    #[test]
    fn renamed_model_types_read_canonical() {
        for c in [
            "{\"model_type\": \"qwen4_moe\"}",
            "{\"text_config\": {\"model_type\": \"qwen4_moe\"}}",
        ] {
            let v = json_parse::parse(c.as_bytes()).unwrap();
            assert_eq!(model_type(&v), Some("qwen4_exp"));
        }
        let v = json_parse::parse(b"{\"model_type\": \"qwen3_5\"}").unwrap();
        assert_eq!(model_type(&v), Some("qwen3_5"));
    }

    /// Upstream: `benchmark_facts_test.zig:458  test "renamed qwen4_moe
    /// aliases canonicalize in describeConfig and chatOnly"`.
    #[test]
    fn renamed_qwen4_moe_aliases_canonicalize_in_describe_config_and_chat_only() {
        let mut q4 = vec![
            Family::new("qwen4_exp", &[]),
            Family::new("qwen4_exp_text", &[]),
            Family::new("qwen4_exp_vision", &[]),
        ];
        q4[1].raw_text = false;
        q4[2].raw_text = false;
        for (from, to) in [
            ("qwen4_moe", "qwen4_exp"),
            ("qwen4_moe_text", "qwen4_exp_text"),
            ("qwen4_moe_vision", "qwen4_exp_vision"),
        ] {
            let bytes = format!("{{\"model_type\": \"{from}\"}}");
            let v = json_parse::parse(bytes.as_bytes()).unwrap();
            assert_eq!(model_type(&v), Some(to));
            let cfg = Config {
                bytes: bytes.into_bytes(),
                value: v,
            };
            let desc = describe_config(".", Path::new("."), true, &q4, None, Some(cfg.clone()));
            assert_eq!(desc.family.as_deref(), Some(to));
            assert_eq!(to != "qwen4_exp", chat_only(&cfg, &q4));
        }
    }

    /// Upstream: `benchmark_config_test.zig:45  test "issue 934: describe
    /// preserves the large config hash family quantization and cached revision"`.
    #[test]
    fn issue_934_describe_preserves_the_large_config_hash_family_quantization_and_cached_revision() {
        let root = tmp("model-large");
        let rev = "82d93699acd3be9e4617c53360fe5b3f5dbeb1b3";
        let dir = root.join("snapshots").join(rev);
        std::fs::create_dir_all(&dir).unwrap();
        let head = "{\"model_type\":\"nemotron_h_omni\",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\"}}";
        let mut bytes = vec![b' '; 8_668_620];
        bytes[..head.len()].copy_from_slice(head.as_bytes());
        std::fs::write(dir.join("config.json"), &bytes).unwrap();
        let families = [Family::new("nemotron_h_omni", &[])];
        let facts = describe("nvidia/super", &dir, false, &families, None).unwrap();
        let hash = benchmark_receipt::sha256_hex(&bytes);
        assert_eq!(facts.config_sha256.as_deref(), Some(hash.as_str()));
        assert_eq!(facts.family.as_deref(), Some("nemotron_h_omni"));
        assert_eq!(facts.quantization.as_deref(), Some("modelopt-nvfp4"));
        assert_eq!(facts.revision.as_deref(), Some(rev));
        let _ = std::fs::remove_dir_all(&root);
    }
    /// Port-added: malformed config.json keeps upstream's exact diagnostic
    /// (including both `bytes` spellings; `benchmark_model.zig:24`).
    #[test]
    fn port_added_malformed_config_problem_names_size_and_bytes_limit() {
        let root = tmp("model-malformed");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("config.json"), "{").unwrap();
        let mut problem = String::new();
        assert!(matches!(
            read_config(&root, &mut problem),
            Err(ConfigReadError::InvalidConfig)
        ));
        assert_eq!(
            problem,
            format!(
                "Cannot parse config.json as a JSON object (size 1 bytes; limit {} bytes)",
                tensorfold_core::checkpoint_config::LIMIT
            )
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}

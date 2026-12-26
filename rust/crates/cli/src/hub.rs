//! The Hugging Face cache on disk: where checkpoints live, their sizes, and
//! which family serves them.
//!
//! Port of `zig/src/cli/hub.zig` (203 lines). The layout is the same one
//! 0.6.6 uses (upstream's contract): `HF_HUB_CACHE/models--org--name/`
//! with `blobs/`, `snapshots/{sha}/` (symlinks into blobs) and `refs/main`.

use serde_json::Value;
use std::path::{Path, PathBuf};

/// Upstream: hub.zig:6  pub const GiB.
pub const GIB: u64 = 1 << 30;

/// One family the engine registry serves, with a display title.
/// Upstream: hub.zig:9  pub const Family.
#[derive(Clone, Copy, Debug)]
pub struct Family {
    pub model_type: &'static str,
    pub title: &'static str,
    /// The weight formats the gate entries name (the registry's own field).
    #[allow(dead_code)]
    pub formats: &'static [&'static str],
}

/// The port's registry: the families this host build can describe. The
/// upstream Zig build links every native family and derives titles from
/// `hub.zig`'s display table; the Rust host slice lists the families its CLI
/// and docs know (port-added: titles the Zig build resolves from its linked
/// registry).
const FAMILIES: &[Family] = &[
    Family {
        model_type: "qwen3_5",
        title: "Qwen3.5-2B",
        formats: &["mlx-affine-4bit-group64"],
    },
    Family {
        model_type: "nemotron_h",
        title: "Nemotron 3.5 Lightning",
        formats: &["mlx-affine-4bit-group64"],
    },
    Family {
        model_type: "nemotron_h_omni",
        title: "Nemotron 3.5 Super VL",
        formats: &["modelopt-nvfp4", "modelopt-mixed", "mlx-affine-4bit-group64"],
    },
    Family {
        model_type: "qwen4_exp",
        title: "Qwen3.8 Flash Next",
        formats: &["mlx-affine-4bit-group64", "tfq3"],
    },
    Family {
        model_type: "qwen4",
        title: "Qwen4",
        formats: &["tfq5"],
    },
    Family {
        model_type: "qwen4_text",
        title: "Qwen4",
        formats: &["tfq5"],
    },
];

/// The family that serves `model_type` from the engine registry, or None when
/// this build cannot serve it. Upstream: `family` (hub.zig:19).
pub fn family(model_type: &str) -> Option<Family> {
    FAMILIES.iter().copied().find(|f| f.model_type == model_type)
}

/// HF_HUB_CACHE, or HF_HOME/hub, or the default cache under the home
/// directory. Upstream: `cacheDir` (hub.zig:33).
pub fn cache_dir() -> PathBuf {
    cache_dir_with(None, None)
}

/// [`cache_dir`] reading the passed environment map and cache override; an
/// explicit environment map replaces the process environment (port-added,
/// mirroring upstream `hub.cacheDir(env, override)`).
pub fn cache_dir_with(
    env: Option<&std::collections::HashMap<String, String>>,
    override_dir: Option<&str>,
) -> PathBuf {
    if let Some(o) = override_dir {
        return PathBuf::from(o);
    }
    let get = |name: &str| -> Option<String> {
        match env {
            Some(m) => m.get(name).cloned(),
            None => std::env::var(name).ok(),
        }
    };
    if let Some(over) = get("HF_HUB_CACHE") {
        return PathBuf::from(over);
    }
    if let Some(home) = get("HF_HOME") {
        return PathBuf::from(home).join("hub");
    }
    let home = get("HOME").or_else(|| get("USERPROFILE")).unwrap_or_default();
    PathBuf::from(home).join(".cache/huggingface/hub")
}

/// The repo's cache folder name: models--org--name.
/// Upstream: `repoDirName` (hub.zig:47).
pub fn repo_dir_name(repo: &str) -> Option<String> {
    let slash = repo.find('/')?;
    if slash == 0 || slash + 1 >= repo.len() {
        return None;
    }
    Some(format!(
        "models--{}--{}",
        &repo[..slash],
        &repo[slash + 1..]
    ))
}

/// A git sha: 40 hex characters, the only strings ever joined into a cache
/// path. Upstream: `hexSha` (hub.zig:53).
pub fn hex_sha(text: &str) -> bool {
    text.len() == 40
        && text
            .chars()
            .all(|ch| ch.is_ascii_hexdigit())
}

/// The shared branch, tag and SHA component validation used by info and serve.
/// Upstream: `hub.zig:68  pub const revisionOk`.
#[must_use]
pub fn revision_ok(text: &str) -> bool {
    tensorfold_core::checkpoint_names::revision_ok(text)
}

/// The cached snapshot serving `repo`: refs/main's revision, else the newest
/// snapshot with a config.json. Upstream: `cachedSnapshot` (hub.zig:63).
pub fn cached_snapshot(hub: &Path, repo: &str) -> Option<PathBuf> {
    cached_snapshot_rev(hub, repo, None)
}

/// The cached snapshot at one explicit revision, or the ordinary main/newest
/// lookup when revision is None. Upstream: `cachedSnapshotRev`
/// (hub.zig:73).
pub fn cached_snapshot_rev(hub: &Path, repo: &str, revision: Option<&str>) -> Option<PathBuf> {
    let dir_name = repo_dir_name(repo)?;
    let base = hub.join(dir_name);
    let snapshots = base.join("snapshots");
    if let Some(requested) = revision {
        if !revision_ok(requested) {
            return None;
        }
        if hex_sha(requested) {
            let snapshot = snapshots.join(requested);
            return snapshot.is_dir().then_some(snapshot);
        }
        if let Ok(text) = std::fs::read_to_string(base.join("refs").join(requested)) {
            let rev = text.trim();
            if hex_sha(rev) {
                let snapshot = snapshots.join(rev);
                if snapshot.is_dir() {
                    return Some(snapshot);
                }
            }
        }
        let snapshot = snapshots.join(requested);
        return snapshot.is_dir().then_some(snapshot);
    }
    let ref_path = base.join("refs/main");
    if let Ok(text) = std::fs::read_to_string(&ref_path) {
        let rev = text.trim();
        // Only a 40-hex git sha is ever joined into a cache path.
        if hex_sha(rev) {
            let snapshot = snapshots.join(rev);
            if snapshot.is_dir() {
                return Some(snapshot);
            }
        }
    }
    // Else the newest snapshot with a config.json or a Diffusers model_index.json.
    let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in std::fs::read_dir(&snapshots).ok()?.flatten() {
        let snapshot = entry.path();
        if !snapshot.is_dir() || !snapshot_has_index(&snapshot) {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if let Ok(mtime) = meta.modified() {
            if newest.as_ref().is_none_or(|(t, _)| mtime > *t) {
                newest = Some((mtime, snapshot));
            }
        }
    }
    newest.map(|(_, p)| p)
}

/// A cached snapshot that carries either a token model's config.json or a
/// Diffusers model_index.json. Upstream: `snapshotHasIndex` (hub.zig:159).
fn snapshot_has_index(snapshot: &Path) -> bool {
    ["config.json", "model_index.json"].iter().any(|name| {
        let path = snapshot.join(name);
        if path.is_file() {
            return true;
        }
        std::fs::symlink_metadata(&path)
            .map(|meta| meta.file_type().is_symlink())
            .unwrap_or(false)
    })
}

/// `owner/name` shape, without consulting the filesystem.
/// Upstream: `isRepoIdLike` (hub.zig:94).
pub fn is_repo_id_like(text: &str) -> bool {
    let Some(slash) = text.find('/') else { return false };
    if text.rfind('/') != Some(slash) || slash == 0 || slash + 1 == text.len() {
        return false;
    }
    for part in [&text[..slash], &text[slash + 1..]] {
        if part.len() > 96 || !part.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.') {
            return false;
        }
    }
    true
}

/// One integer field from the checkpoint's config.json.
/// Upstream: `configInt` (hub.zig:106).
pub fn config_int(dir: &Path, key: &str) -> Option<u64> {
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let value: Value = serde_json::from_str(&text).ok()?;
    value.get(key).and_then(Value::as_u64)
}

/// config.json's model_type, "unknown" when unreadable.
/// Upstream: `modelType` (hub.zig:116).
pub fn model_type(dir: &Path) -> String {
    model_type_of(dir).unwrap_or_else(|| "unknown".into())
}

fn model_type_of(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let value: Value = serde_json::from_str(&text).ok()?;
    value.get("model_type").and_then(Value::as_str).map(|t| {
        tensorfold_core::checkpoint_config::canonical_model_type(t).to_string()
    })
}

/// config.json's quantization: bits and group size, when the checkpoint is
/// MLX-affine quantized. Upstream: `quantization` (hub.zig:126). Negative,
/// zero or non-integer metadata is refused without a cast trap (upstream
/// `security: negative quantization metadata is refused without a cast trap`).
pub fn quantization(dir: &Path) -> Option<(u64, u64)> {
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let value: Value = serde_json::from_str(&text).ok()?;
    let q = value.get("quantization")?;
    if !q.is_object() {
        return None;
    }
    let bits = q.get("bits").and_then(Value::as_u64).filter(|b| *b > 0)?;
    let group = match q.get("group_size") {
        None => 32,
        Some(v) => v.as_u64().filter(|g| *g > 0)?,
    };
    Some((bits, group))
}

/// Bolt identity and sorted modelopt algorithms from one config.json read.
/// Upstream: `ConfigDetails` / `configDetails` (hub.zig:167).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConfigDetails {
    pub is_bolt: bool,
    pub modelopt_formats: Option<Vec<String>>,
}

/// Upstream: `configDetails` (hub.zig:167).
#[must_use]
pub fn config_details(dir: &Path) -> ConfigDetails {
    let Some(bytes) = tensorfold_core::checkpoint_config::optional(dir) else {
        return ConfigDetails::default();
    };
    let Ok(parsed) = serde_json::from_slice::<Value>(&bytes) else {
        return ConfigDetails::default();
    };
    let Some(root) = parsed.as_object() else {
        return ConfigDetails::default();
    };
    let is_bolt = root.get("model_type").and_then(Value::as_str) == Some("nemotron_h_omni")
        && root
            .get("llm_config")
            .and_then(Value::as_object)
            .and_then(|llm| llm.get("model_type"))
            .and_then(Value::as_str)
            == Some("nemotron_h_puzzle");
    let mut result = ConfigDetails {
        is_bolt,
        modelopt_formats: None,
    };
    let Some(qc) = root.get("quantization_config").and_then(Value::as_object) else {
        return result;
    };
    let mut formats: Vec<String> = Vec::new();
    if let Some(layers) = qc.get("quantized_layers") {
        let Some(layers) = layers.as_object() else {
            return result;
        };
        for value in layers.values() {
            let Some(layer) = value.as_object() else {
                return result;
            };
            let Some(algorithm) = layer.get("quant_algo").and_then(Value::as_str) else {
                return result;
            };
            if algorithm.is_empty() {
                return result;
            }
            if !formats.iter().any(|f| f == algorithm) {
                formats.push(algorithm.to_string());
            }
        }
    } else {
        let Some(algorithm) = qc.get("quant_algo").and_then(Value::as_str) else {
            return result;
        };
        if algorithm.is_empty() || algorithm == "MIXED_PRECISION" {
            return result;
        }
        formats.push(algorithm.to_string());
    }
    if formats.is_empty() {
        return result;
    }
    formats.sort();
    result.modelopt_formats = Some(formats);
    result
}

/// Bytes of the files under `dir`, symlinks followed, hidden entries left
/// out (a download's `.cache`, `--slide`'s snapshot). Upstream: `sizeOf`
/// (hub.zig:139).
pub fn size_of(dir: &Path) -> u64 {
    fn walk(dir: &Path, total: &mut u64) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name.starts_with('.') {
                continue;
            }
            let path = entry.path();
            match entry.file_type() {
                Ok(t) if t.is_dir() => walk(&path, total),
                Ok(t) if t.is_file() || t.is_symlink() => {
                    if let Ok(meta) = std::fs::metadata(&path) {
                        if meta.is_dir() {
                            walk(&path, total);
                        } else {
                            *total += meta.len();
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut total: u64 = 0;
    walk(dir, &mut total);
    total
}

/// The checkpoint directory for `model`, or None with `problem` set (no
/// downloads: the cache must hold it). Upstream: `resolve` (hub.zig:23).
///
/// `model` resolves to a local directory (with `~/` expansion), else a
/// Hugging Face cache entry by repo id — the same resolution both builds'
/// serve paths run.
pub fn resolve(model: &str) -> Result<PathBuf, String> {
    // `~/` expansion (upstream's first step).
    let expanded = if let Some(rest) = model.strip_prefix("~/") {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(home).join(rest)
    } else {
        PathBuf::from(model)
    };
    if expanded.is_dir() {
        return Ok(expanded);
    }
    if !is_repo_id_like(model) {
        return Err(format!(
            "{} is neither a directory nor a Hugging Face repo id (owner/name)",
            model
        ));
    }
    let hub_root = cache_dir();
    match cached_snapshot(&hub_root, model) {
        Some(snapshot) => Ok(snapshot),
        None => Err(format!(
            "{} is not in the Hugging Face cache; the native engine does not download: run tensorfold pull {} first",
            model, model
        )),
    }
}

/// models--org--name back to org/name. Upstream: models.zig's
/// `repoFromDirName`. Also used by the binary's private hub copy.
#[allow(dead_code)]
pub fn repo_from_dir_name(name: &str) -> Option<String> {
    let rest = name.strip_prefix("models--")?;
    let sep = rest.find("--")?;
    if sep == 0 || sep + 2 >= rest.len() {
        return None;
    }
    Some(format!("{}/{}", &rest[..sep], &rest[sep + 2..]))
}

/// The name a server answers to: --name, else the repo's or directory's last
/// part. Port of the old hub.zig:61 `servedName` (kept beside its callers).
pub fn served_name(name: &str, model: &str, dir: &str) -> String {
    if !name.is_empty() {
        return name.to_string();
    }
    let source = if is_repo_id_like(model) {
        model.trim_end_matches('/')
    } else {
        dir.trim_end_matches('/')
    };
    Path::new(source)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| source.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors hub.zig:168: family detection matches the registry and refuses
    /// unknown types.
    #[test]
    fn family_detection() {
        assert_eq!(family("qwen3_5").unwrap().title, "Qwen3.5-2B");
        assert!(family("gemma4").is_none());
        assert!(family("unknown").is_none());
    }

    /// Mirrors hub.zig:175: the cache layout helpers on a synthetic cache.
    #[test]
    fn cache_layout_reads_a_synthetic_cache() {
        let hub = std::env::temp_dir().join(format!("tf-hub-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&hub);
        let sha = "0123456789abcdef0123456789abcdef01234567";
        let snapshot = hub.join("models--Org--Name/snapshots").join(sha);
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(hub.join("models--Org--Name/refs")).unwrap();
        std::fs::write(
            snapshot.join("config.json"),
            r#"{"model_type": "qwen3_5", "quantization": {"bits": 4, "group_size": 64}, "max_position_embeddings": 262144}"#,
        )
        .unwrap();
        std::fs::write(hub.join("models--Org--Name/refs/main"), format!("{}\n", sha)).unwrap();
        let weights = snapshot.join("weights.safetensors");
        std::fs::write(&weights, vec![b'x'; 4096]).unwrap();
        let found = cached_snapshot(&hub, "Org/Name").unwrap();
        assert!(found.ends_with(sha));
        assert_eq!(model_type(&found), "qwen3_5");
        let (bits, group) = quantization(&found).unwrap();
        assert_eq!((bits, group), (4, 64));
        assert_eq!(config_int(&found, "max_position_embeddings"), Some(262144));
        assert!(size_of(&found) >= 4096);
        // A ref that is not a sha is never joined.
        std::fs::create_dir_all(hub.join("models--Org--Bad/refs")).unwrap();
        std::fs::write(hub.join("models--Org--Bad/refs/main"), "not-a-sha").unwrap();
        assert!(cached_snapshot(&hub, "Org/Bad").is_none());
        assert!(cached_snapshot(&hub, "Org/Other").is_none());
        assert!(repo_dir_name("Org/Name").is_some());
        assert!(hex_sha(sha));
        assert!(!hex_sha("short"));
        assert!(is_repo_id_like("Org/Name"));
        assert!(!is_repo_id_like("just-a-word"));
        assert_eq!(
            repo_from_dir_name("models--Org--Name").unwrap(),
            "Org/Name"
        );
        assert!(repo_from_dir_name("models--no-sep").is_none());
        let _ = std::fs::remove_dir_all(&hub);
    }

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-hub-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Upstream: `hub.zig:test "security: negative quantization metadata is
    /// refused without a cast trap"`.
    #[test]
    fn security_negative_quantization_metadata_is_refused_without_a_cast_trap() {
        let dir = scratch("quant");
        for data in [
            r#"{"quantization":{"bits":-1,"group_size":32}}"#,
            r#"{"quantization":{"bits":4,"group_size":-1}}"#,
            r#"{"quantization":{"bits":0,"group_size":32}}"#,
            r#"{"quantization":{"bits":4,"group_size":0}}"#,
        ] {
            std::fs::write(dir.join("config.json"), data).unwrap();
            assert_eq!(quantization(&dir), None, "{data}");
        }
        std::fs::write(dir.join("config.json"), r#"{"quantization":{"bits":4}}"#).unwrap();
        assert_eq!(quantization(&dir), Some((4, 32)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: `hub.zig:test "qwen4_moe: the official model_type reads as
    /// qwen4_exp and resolves to Flash Next"`.
    #[test]
    fn qwen4_moe_the_official_model_type_reads_as_qwen4_exp_and_resolves_to_flash_next() {
        let dir = scratch("qwen4-moe");
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type": "qwen4_moe"}"#,
        )
        .unwrap();
        assert_eq!(model_type(&dir), "qwen4_exp");
        assert_eq!(family(&model_type(&dir)).unwrap().title, "Qwen3.8 Flash Next");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: `hub.zig:test "a checkpoint's size counts shards in a folder
    /// inside it"`. Port-added: hidden entries (`.cache`, `--slide`'s
    /// snapshot) are left out.
    #[test]
    fn a_checkpoints_size_counts_shards_in_a_folder_inside_it_and_skips_hidden_entries() {
        let dir = scratch("size");
        std::fs::create_dir_all(dir.join("tensors")).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("tensors/model-00001-of-00001.safetensors"), "xxxxxxx").unwrap();
        assert_eq!(size_of(&dir), 9);
        std::fs::create_dir_all(dir.join(".tensorfold-original/tensors")).unwrap();
        std::fs::write(
            dir.join(".tensorfold-original/tensors/model-00001-of-00001.safetensors"),
            "yyyyyyy",
        )
        .unwrap();
        assert_eq!(size_of(&dir), 9);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: `hub.zig:test "info names Bolt and its sorted modelopt
    /// formats"` (the configDetails read behind it).
    #[test]
    fn config_details_name_bolt_and_sorted_modelopt_formats() {
        let dir = scratch("details");
        std::fs::write(
            dir.join("config.json"),
            r#"{
              "model_type": "nemotron_h_omni",
              "llm_config": {"model_type": "nemotron_h_puzzle"},
              "quantization_config": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                  "language_model.layers.0": {"quant_algo": "Q8_0"},
                  "language_model.layers.1": {"quant_algo": "IQ2_XXS"},
                  "language_model.layers.2": {"quant_algo": "W4A16_NVFP4"},
                  "language_model.lm_head": {"quant_algo": "Q8_0"}
                }
              }
            }"#,
        )
        .unwrap();
        let d = config_details(&dir);
        assert!(d.is_bolt);
        assert_eq!(
            d.modelopt_formats,
            Some(vec![
                "IQ2_XXS".to_string(),
                "Q8_0".to_string(),
                "W4A16_NVFP4".to_string()
            ])
        );
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"nemotron_h_omni","quantization_config":{"quant_algo":"NVFP4"}}"#,
        )
        .unwrap();
        let d = config_details(&dir);
        assert!(!d.is_bolt);
        assert_eq!(d.modelopt_formats, Some(vec!["NVFP4".to_string()]));
        for bad in [
            r#"{"model_type":"nemotron_h_omni","quantization_config":{"quantized_layers":[]}}"#,
            r#"{"model_type":"nemotron_h_omni","quantization_config":{"quantized_layers":{"layer":{}}}}"#,
            r#"{"model_type":"nemotron_h_omni","quantization_config":{"quant_algo":4}}"#,
            r#"{"model_type":"nemotron_h_omni","quantization_config":{"quant_algo":""}}"#,
            r#"{"model_type":"nemotron_h_omni","quantization_config":{"quantized_layers":{"layer":{"quant_algo":""}}}}"#,
        ] {
            std::fs::write(dir.join("config.json"), bad).unwrap();
            assert_eq!(config_details(&dir).modelopt_formats, None, "{bad}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: `hub.zig:test "hub revisions: cache lookup rejects invalid
    /// revisions and accepts named refs"`.
    #[test]
    fn hub_revisions_cache_lookup_rejects_invalid_revisions_and_accepts_named_refs() {
        let root = scratch("revs");
        let sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        std::fs::create_dir_all(root.join(format!("models--Org--Repo/snapshots/{sha}"))).unwrap();
        std::fs::create_dir_all(root.join("models--Org--Repo/refs")).unwrap();
        std::fs::write(
            root.join("models--Org--Repo/refs/release-1.2_3"),
            format!("{sha}\n"),
        )
        .unwrap();
        for revision in ["", ".", "..", "../x", "a/b", "a\\b", ".hidden", "a..b", "a@b"] {
            assert_eq!(
                cached_snapshot_rev(&root, "Org/Repo", Some(revision)),
                None,
                "{revision:?}"
            );
        }
        let named = cached_snapshot_rev(&root, "Org/Repo", Some("release-1.2_3")).unwrap();
        assert_eq!(named, root.join(format!("models--Org--Repo/snapshots/{sha}")));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `hub.zig:tests "hub revisions: a full SHA ignores a
    /// conflicting cached ref"` and "a missing full SHA never falls back".
    #[test]
    fn hub_revisions_a_full_sha_ignores_a_conflicting_ref_and_never_falls_back() {
        for present in [true, false] {
            let root = scratch("sha");
            let sha_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
            let sha_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
            if present {
                std::fs::create_dir_all(root.join(format!("models--Org--Repo/snapshots/{sha_a}")))
                    .unwrap();
            }
            std::fs::create_dir_all(root.join(format!("models--Org--Repo/snapshots/{sha_b}")))
                .unwrap();
            std::fs::write(
                root.join(format!("models--Org--Repo/snapshots/{sha_b}/config.json")),
                "{}",
            )
            .unwrap();
            std::fs::create_dir_all(root.join("models--Org--Repo/refs")).unwrap();
            std::fs::write(
                root.join(format!("models--Org--Repo/refs/{sha_a}")),
                format!("{sha_b}\n"),
            )
            .unwrap();
            let pinned = cached_snapshot_rev(&root, "Org/Repo", Some(sha_a));
            if present {
                assert_eq!(
                    pinned,
                    Some(root.join(format!("models--Org--Repo/snapshots/{sha_a}")))
                );
            } else {
                assert_eq!(pinned, None);
            }
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}

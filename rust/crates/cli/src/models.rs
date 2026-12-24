//! The `models` command: the checkpoints on disk that a registered family or
//! Diffusers pipeline can serve.
//!
//! Port of `zig/src/cli/models.zig` (66 lines, plus the cached pipeline
//! admission path).

use crate::hub;
use std::io::Write;
use std::path::PathBuf;
use tensorfold_core::pipeline_registry as registry;

/// Options `models` honours. Upstream: `Options` (models.zig:18).
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    pub json: bool,
}

/// One listed cached checkpoint, matching upstream's `Listed` fields that the
/// pipeline admission path fills. Upstream: `Listed` (models.zig:21).
struct Listed {
    repo: String,
    family: String,
    model_type: String,
    kind: Option<registry::Kind>,
    backend: Option<&'static str>,
}

/// Lists each cache checkpoint whose model_type a family or registered
/// Diffusers pipeline serves. Returns the process exit code. Upstream: `run`
/// (models.zig:7).
pub fn run_with(
    out: &mut dyn Write,
    override_cache: Option<&std::path::Path>,
    options: Options,
) -> i32 {
    let root = override_cache.map(PathBuf::from).unwrap_or_else(hub::cache_dir);
    let entries = match std::fs::read_dir(&root) {
        Ok(entries) => entries,
        Err(_) => {
            if options.json {
                let _ = writeln!(out, "{{\"schema\":1,\"models\":[]}}");
            } else {
                let _ = writeln!(
                    out,
                    "no checkpoints on disk: the Hugging Face cache at {} does not exist yet; run: tensorfold pull OWNER/NAME",
                    root.display()
                );
            }
            return 0;
        }
    };
    let mut repos: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            hub::repo_from_dir_name(&name)
        })
        .collect();
    repos.sort();
    let mut listed: Vec<Listed> = Vec::new();
    for repo in repos {
        let Some(snapshot) = hub::cached_snapshot(&root, &repo) else { continue };
        let snapshot_text = snapshot.to_string_lossy();
        let mut problem = String::new();
        match registry::admit_dir(&snapshot_text, &mut problem) {
            Ok(Some(admitted)) => {
                listed.push(Listed {
                    repo,
                    family: admitted.class_name.clone(),
                    model_type: admitted.class_name,
                    kind: Some(admitted.spec.kind),
                    backend: Some(admitted.spec.backend_note),
                });
                continue;
            }
            Ok(None) => {}
            // A broken or refused model_index.json is skipped, not listed as
            // a text family (models.zig's find catches admitDir and continues).
            Err(_) => continue,
        }
        let model_type = hub::model_type(&snapshot);
        let Some(family) = hub::family(&model_type) else { continue };
        listed.push(Listed {
            repo,
            family: family.title.to_string(),
            model_type: family.model_type.to_string(),
            kind: None,
            backend: None,
        });
    }
    if options.json {
        let models: Vec<serde_json::Value> = listed
            .iter()
            .map(|m| {
                let mut object = serde_json::Map::new();
                object.insert("repo".into(), m.repo.clone().into());
                object.insert("family".into(), m.family.clone().into());
                object.insert("model_type".into(), m.model_type.clone().into());
                if let Some(kind) = m.kind {
                    object.insert("kind".into(), kind.tag_name().into());
                    object.insert(
                        "backend".into(),
                        m.backend.unwrap_or_default().to_string().into(),
                    );
                }
                serde_json::Value::Object(object)
            })
            .collect();
        let document = serde_json::json!({ "schema": 1, "models": models });
        let _ = writeln!(out, "{}", document);
        return 0;
    }
    for m in &listed {
        if let (Some(kind), Some(backend)) = (m.kind, m.backend) {
            let _ = writeln!(
                out,
                "{}: {} ({} pipeline, {})",
                m.repo,
                m.family,
                kind.tag_name(),
                backend
            );
        } else {
            let _ = writeln!(out, "{}: {} ({})", m.repo, m.family, m.model_type);
        }
    }
    if listed.is_empty() {
        let _ = writeln!(
            out,
            "no checkpoints on disk that a registered Zig family can serve; run: tensorfold pull OWNER/NAME"
        );
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors models.zig's test: serveable checkpoints listed, others skipped.
    #[test]
    fn lists_serveable_checkpoints_only() {
        let root = std::env::temp_dir().join(format!("tf-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let sha = "0123456789abcdef0123456789abcdef01234567";
        let flash = root.join("models--Org--Flash/snapshots").join(sha);
        std::fs::create_dir_all(root.join("models--Org--Flash/refs")).unwrap();
        std::fs::create_dir_all(&flash).unwrap();
        std::fs::write(root.join("models--Org--Flash/refs/main"), sha).unwrap();
        std::fs::write(
            flash.join("config.json"),
            r#"{"model_type": "qwen3_5"}"#,
        )
        .unwrap();
        let draft = root.join("models--Org--Draft/snapshots/rev2");
        std::fs::create_dir_all(&draft).unwrap();
        std::fs::write(draft.join("config.json"), r#"{"model_type": "gemma4"}"#).unwrap();
        // Point the cache at the test root.
        let mut out = Vec::new();
        let code = run_with(&mut out, Some(&root), Options::default());
        assert_eq!(code, 0);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Org/Flash: Qwen3.5-2B (qwen3_5)"), "{}", text);
        assert!(!text.contains("Org/Draft"), "{}", text);
        let _ = std::fs::remove_dir_all(&root);
    }
}

//! Diffusers model_index.json admission through the three CLI commands, on
//! synthetic trees and hub file lists.
//!
//! Port of `zig/src/cli/pipeline_admission_test.zig` (183 lines, 6 walks).

use crate::info;
use crate::models;
use crate::pull;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tensorfold_core::pipeline_registry::{self as registry, Pipeline};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

/// A unique test cache/checkpoint root, cleaned on drop (upstream's tmpDir).
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tf-pipeline-admission-{}-{tag}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("temp dir");
        TempDir { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Upstream: `pipeline_admission_test.zig:10  fn indexFor`.
fn index_for(spec: &Pipeline) -> String {
    let mut out = format!(
        "{{\"_class_name\":\"{}\",\"_diffusers_version\":\"0.38.0\"",
        spec.class_name
    );
    for c in spec.components {
        out.push_str(&format!(
            ",\"{}\":[\"pipeline_test\",\"{}Component\"]",
            c.name, c.name
        ));
    }
    out.push('}');
    out
}

/// Writes `spec`'s complete checkpoint under `dir`, whose parent must exist.
/// Upstream: `pipeline_admission_test.zig:19  fn writeCheckpoint`.
fn write_checkpoint(dir: &Path, spec: &Pipeline) {
    for c in spec.components {
        let component = dir.join(c.name);
        fs::create_dir_all(&component).expect("component dir");
        fs::write(component.join(c.markers[0]), "{}").expect("marker file");
    }
    fs::write(dir.join("model_index.json"), index_for(spec)).expect("model_index.json");
}

/// Upstream: `pipeline_admission_test.zig:27  fn hubPaths`.
fn hub_paths(spec: &Pipeline) -> Vec<String> {
    let mut paths = vec!["model_index.json".to_string()];
    for c in spec.components {
        paths.push(format!("{}/{}", c.name, c.markers[0]));
    }
    paths
}

fn text(buf: &[u8]) -> String {
    String::from_utf8_lossy(buf).into_owned()
}

#[test]
fn pull_a_wan_pipeline_tree_is_admitted_from_the_hub_file_list_without_a_config_json() {
    let wan = registry::find("WanPipeline").expect("WanPipeline");
    let bytes = index_for(wan);
    let paths = hub_paths(wan);
    let mut out = Vec::new();
    let mut err = Vec::new();
    assert!(pull::admit_pipeline_index(
        &mut out,
        &mut err,
        "Org/Wan",
        bytes.as_bytes(),
        &paths
    ));
    assert!(
        text(&out).contains(
            "Org/Wan: WanPipeline (video Diffusers pipeline, not served by this build yet)"
        ),
        "{}",
        text(&out)
    );
    assert!(err.is_empty(), "{}", text(&err));

    let missing: Vec<String> = paths
        .iter()
        .filter(|p| !p.starts_with("vae/"))
        .cloned()
        .collect();
    out.clear();
    err.clear();
    assert!(!pull::admit_pipeline_index(
        &mut out,
        &mut err,
        "Org/Wan",
        bytes.as_bytes(),
        &missing
    ));
    assert!(
        text(&err).contains("WanPipeline needs a vae/ folder"),
        "{}",
        text(&err)
    );

    out.clear();
    err.clear();
    assert!(!pull::admit_pipeline_index::<&str>(
        &mut out,
        &mut err,
        "Org/Unknown",
        br#"{"_class_name":"MadeUpPipeline"}"#,
        &[]
    ));
    assert!(text(&err).contains("MadeUpPipeline"), "{}", text(&err));
    assert!(
        text(&err).contains("not a registered Diffusers pipeline"),
        "{}",
        text(&err)
    );
}

#[test]
fn info_a_moss_image_tree_reports_its_class_kind_subcomponents_and_backend_without_a_config_json() {
    let tmp = TempDir::new("info-moss");
    let moss = registry::find("MOSSImagePipeline").expect("MOSSImagePipeline");
    write_checkpoint(tmp.path(), moss);
    let dir = fs::canonicalize(tmp.path()).expect("real path");
    let mut out = Vec::new();
    assert_eq!(
        info::run(&mut out, None, &dir.to_string_lossy()),
        0
    );
    let body = text(&out);
    assert!(
        body.contains("pipeline: MOSSImagePipeline (image, Diffusers model_index.json)"),
        "{}",
        body
    );
    assert!(
        body.contains("subcomponents: transformer, text_encoder, tokenizer, vae, scheduler"),
        "{}",
        body
    );
    assert!(body.contains("backend: served natively on CUDA"), "{}", body);
    assert!(!body.contains("memory floor"), "{}", body);
}

#[test]
fn info_a_video_pipeline_is_reported_as_unserved_and_a_missing_subcomponent_is_refused_by_name() {
    let tmp = TempDir::new("info-ltx");
    let ltx = registry::find("LTXPipeline").expect("LTXPipeline");
    write_checkpoint(tmp.path(), ltx);
    let dir = fs::canonicalize(tmp.path()).expect("real path");
    let mut out = Vec::new();
    assert_eq!(
        info::run(&mut out, None, &dir.to_string_lossy()),
        0
    );
    let body = text(&out);
    assert!(
        body.contains("pipeline: LTXPipeline (video, Diffusers model_index.json)"),
        "{}",
        body
    );
    assert!(
        body.contains("backend: not served by this build yet"),
        "{}",
        body
    );

    fs::remove_dir_all(dir.join("transformer")).expect("delete transformer");
    out.clear();
    assert_eq!(
        info::run(&mut out, None, &dir.to_string_lossy()),
        1
    );
    assert!(
        text(&out).contains("LTXPipeline needs the checkpoint's transformer/ folder"),
        "{}",
        text(&out)
    );
}

#[test]
fn models_a_cached_pipeline_is_listed_with_its_kind_and_backend_a_broken_index_is_skipped() {
    let tmp = TempDir::new("models-pipeline");
    let root = tmp.path();
    let wan = registry::find("WanPipeline").expect("WanPipeline");
    let sha = "0123456789abcdef0123456789abcdef01234567";
    let bad_sha = "89abcdef0123456789abcdef0123456789abcdef";
    let snap = root
        .join("models--Org--Wan")
        .join("snapshots")
        .join(sha);
    fs::create_dir_all(&snap).expect("wan snapshot");
    write_checkpoint(&snap, wan);
    fs::create_dir_all(root.join("models--Org--Wan/refs")).expect("wan refs");
    fs::write(root.join("models--Org--Wan/refs/main"), sha).expect("wan ref");
    let bad = root
        .join("models--Org--Unknown")
        .join("snapshots")
        .join(bad_sha);
    fs::create_dir_all(&bad).expect("bad snapshot");
    fs::write(
        bad.join("model_index.json"),
        r#"{"_class_name":"MadeUpPipeline"}"#,
    )
    .expect("bad index");
    fs::create_dir_all(root.join("models--Org--Unknown/refs")).expect("bad refs");
    fs::write(root.join("models--Org--Unknown/refs/main"), bad_sha).expect("bad ref");

    let mut out = Vec::new();
    assert_eq!(
        models::run_with(&mut out, Some(root), models::Options::default()),
        0
    );
    let listed = text(&out);
    assert!(
        listed.contains("Org/Wan: WanPipeline (video pipeline, not served by this build yet)"),
        "{}",
        listed
    );
    assert!(!listed.contains("Org/Unknown"), "{}", listed);

    out.clear();
    assert_eq!(
        models::run_with(
            &mut out,
            Some(root),
            models::Options { json: true, ..models::Options::default() }
        ),
        0
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&out).expect("models --json is valid JSON");
    let entries = parsed
        .get("models")
        .and_then(serde_json::Value::as_array)
        .expect("models array");
    assert_eq!(entries.len(), 1, "{}", text(&out));
    assert_eq!(
        entries[0].get("family").and_then(serde_json::Value::as_str),
        Some("WanPipeline")
    );
    assert_eq!(
        entries[0].get("kind").and_then(serde_json::Value::as_str),
        Some("video")
    );
    assert_eq!(
        entries[0].get("backend").and_then(serde_json::Value::as_str),
        Some("not served by this build yet")
    );
}

#[test]
fn models_and_info_a_cached_pipeline_without_refs_main_is_still_found_by_the_fallback_scan() {
    let tmp = TempDir::new("fallback-scan");
    let root = tmp.path();
    let sha = "fedcba9876543210fedcba9876543210fedcba98";
    let snap = root
        .join("models--Org--Fallback")
        .join("snapshots")
        .join(sha);
    fs::create_dir_all(&snap).expect("fallback snapshot");
    let wan = registry::find("WanPipeline").expect("WanPipeline");
    write_checkpoint(&snap, wan);

    let mut out = Vec::new();
    assert_eq!(
        models::run_with(&mut out, Some(root), models::Options::default()),
        0
    );
    assert!(
        text(&out).contains(
            "Org/Fallback: WanPipeline (video pipeline, not served by this build yet)"
        ),
        "{}",
        text(&out)
    );

    out.clear();
    assert_eq!(info::run(&mut out, Some(root), "Org/Fallback"), 0);
    assert!(
        text(&out).contains("pipeline: WanPipeline (video, Diffusers model_index.json)"),
        "{}",
        text(&out)
    );
}

#[test]
fn info_pipeline_info_releases_its_admission_state() {
    // Upstream's walk uses std.testing.allocator to prove pipelineInfo frees its
    // admission allocations. Rust has no allocator seam here: Admission owns
    // its class_name String and the per-call problem String, both dropped at
    // the end of each pipeline_info call. The walk therefore asserts repeated
    // calls (admitted, then refused after removing vae/) stay observably
    // independent and produce the expected codes.
    let tmp = TempDir::new("info-release");
    let moss = registry::find("MOSSImagePipeline").expect("MOSSImagePipeline");
    write_checkpoint(tmp.path(), moss);
    let dir = fs::canonicalize(tmp.path()).expect("real path");
    let dir_text = dir.to_string_lossy().into_owned();
    let mut out = Vec::new();
    assert_eq!(
        info::pipeline_info(&mut out, "Org/Moss", &dir_text),
        Some(0)
    );
    assert!(text(&out).contains("pipeline: MOSSImagePipeline"), "{}", text(&out));

    fs::remove_dir_all(dir.join("vae")).expect("delete vae");
    assert_eq!(
        info::pipeline_info(&mut out, "Org/Moss", &dir_text),
        Some(1)
    );
}

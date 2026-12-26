//! The `info` command: one checkpoint's family, format, context, weights size
//! and memory floor or startup budget.
//!
//! Port of `zig/src/cli/info.zig` (577 lines). `--context`/`--parallel` parse
//! as `serve` reads them; Qwen4's mapped PLE tables leave the resident
//! budget; Bolt and modelopt formats come from `hub.config_details`. The
//! Qwen3.8-27B Metal working-set price (`engines.qwen27Budget`) is not ported
//! in this host build, so such checkpoints keep the memory floor.

use crate::hub;
use crate::info_qwen4;
use crate::resident;
use std::io::Write;
use std::path::{Path, PathBuf};
use tensorfold_core::pipeline_registry as registry;

/// Kept back for kernels, activations and buffers that grow with long prompts.
/// Upstream: `info.zig:10  pub const runtime_margin = 2 * GiB` (and
/// `memory_policy.margin`).
pub const RUNTIME_MARGIN: u64 = tensorfold_core::memory_policy::MARGIN;
/// One GiB.
///
/// Upstream: `info.zig:8  pub const GiB`.
pub const GIB: u64 = 1 << 30;

/// A start `info` prices: `--context` and `--parallel` as `serve` reads them.
///
/// Upstream: `info.zig:15  pub const Start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Start {
    pub context: Option<i64>,
    pub streams: u32,
    pub fixed: bool,
}

impl Default for Start {
    fn default() -> Start {
        Start {
            context: None,
            streams: 8,
            fixed: false,
        }
    }
}

/// `[--context N] [--parallel N|auto]`; None on anything else.
///
/// Upstream: `info.zig:19  pub fn parseStart`.
#[must_use]
pub fn parse_start(args: &[&str]) -> Option<Start> {
    let mut s = Start::default();
    let mut i = 0usize;
    while i < args.len() {
        if i + 1 == args.len() {
            return None;
        }
        let flag = args[i];
        let value = args[i + 1].trim_matches(' ');
        if flag == "--context" {
            s.context = Some(value.parse::<i64>().ok()?);
        } else if flag != "--parallel" {
            return None;
        } else if value.eq_ignore_ascii_case("auto") {
            s.streams = 8;
            s.fixed = false;
        } else {
            let n = value.parse::<i64>().ok()?;
            s.streams = n.clamp(1, 4096) as u32;
            s.fixed = true;
        }
        i += 2;
    }
    Some(s)
}

/// Prints what a family would serve from `model` (a directory or a cached repo
/// id); returns the process exit code.
///
/// Upstream: `info.zig:41  pub fn run`.
#[allow(dead_code)] // library callers/tests use the default-start wrapper
pub fn run(out: &mut dyn Write, override_cache: Option<&Path>, model: &str) -> i32 {
    run_start(out, override_cache, model, Start::default())
}

/// `run`, with `serve`'s startup charge priced at `start` where the engine has
/// one.
///
/// Upstream: `info.zig:47  pub fn runStart`.
pub fn run_start(
    out: &mut dyn Write,
    override_cache: Option<&Path>,
    model: &str,
    start: Start,
) -> i32 {
    let dir: PathBuf = if Path::new(model).is_dir() {
        PathBuf::from(model)
    } else {
        let (id, revision) = match model.split_once('@') {
            Some((id, rev)) => (id, Some(rev)),
            None => (model, None),
        };
        if hub::is_repo_id_like(id) && revision.is_none_or(hub::revision_ok) {
            let root = override_cache
                .map(Path::to_path_buf)
                .unwrap_or_else(hub::cache_dir);
            match hub::cached_snapshot_rev(&root, id, revision) {
                Some(snapshot) => snapshot,
                None => {
                    let _ = writeln!(
                        out,
                        "{model} is not in the Hugging Face cache; run: tensorfold pull {model}"
                    );
                    return 1;
                }
            }
        } else {
            let _ = writeln!(
                out,
                "{model} is neither a directory nor a Hugging Face repo id (owner/name[@revision])"
            );
            return 1;
        }
    };
    if let Some(code) = pipeline_info(out, model, &dir.to_string_lossy()) {
        return code;
    }
    let mut problem = String::new();
    let bytes = match tensorfold_core::checkpoint_config::read(&dir, &mut problem) {
        Ok(bytes) => bytes,
        Err(_) => {
            let _ = writeln!(out, "{model}: {problem}");
            return 1;
        }
    };
    let model_type = hub::model_type(&dir);
    if model_type == "qwen4_exp" || model_type == "qwen4_moe" {
        if let Some(b) = &bytes {
            match info_qwen4::report(out, &dir, b) {
                Ok(Some(code)) => return i32::from(code),
                Ok(None) => {}
                Err(_) => return 1,
            }
        }
    }
    let Some(family) = hub::family(&model_type) else {
        let _ = writeln!(
            out,
            "{model}: no registered Zig family serves model_type {model_type}; the 0.6 line may: tensorfold@0.6"
        );
        return 1;
    };
    #[cfg(target_os = "macos")]
    let flash_metal = model_type == "qwen4_exp";
    #[cfg(not(target_os = "macos"))]
    let flash_metal = false;
    #[cfg(target_os = "macos")]
    let on_disk = if flash_metal {
        match tensorfold_flashnext::load_memory::weight_bytes(&dir) {
            Ok(n) => n,
            Err(e) => {
                let _ = writeln!(out, "{model}: cannot count weight files ({e})");
                return 1;
            }
        }
    } else {
        hub::size_of(&dir)
    };
    #[cfg(not(target_os = "macos"))]
    let on_disk = hub::size_of(&dir);
    // Qwen4 reads its PLE lookup tables from the mapped files: price only what
    // it holds in GPU memory.
    let weights = if flash_metal {
        on_disk
    } else {
        match resident::resident_bytes(&dir, &model_type, on_disk) {
            Ok(n) => n,
            Err(_) => {
                let _ = writeln!(out, "{model}: cannot count mapped tables");
                return 1;
            }
        }
    };
    let details = hub::config_details(&dir);
    let title = if details.is_bolt {
        "Nemotron 3.5 Bolt"
    } else {
        family.title
    };
    let _ = writeln!(out, "family: {title} ({})", family.model_type);
    if let Some((bits, group)) = hub::quantization(&dir) {
        let _ = writeln!(out, "format: {bits}-bit, group {group}");
    } else if let Some(formats) = &details.modelopt_formats {
        if formats.len() == 1 {
            let _ = writeln!(out, "format: modelopt {}", formats[0]);
        } else {
            let _ = writeln!(
                out,
                "format: modelopt mixed precision ({})",
                formats.join(", ")
            );
        }
    } else {
        let _ = writeln!(out, "format: full precision");
    }
    if let Some(context) = hub::config_int(&dir, "max_position_embeddings") {
        let _ = writeln!(out, "context: {context}");
    }
    if weights < on_disk {
        let _ = writeln!(
            out,
            "weights: {:.2} GiB ({weights} bytes) in GPU memory",
            gib(weights)
        );
        let _ = writeln!(
            out,
            "on disk: {:.2} GiB ({on_disk} bytes); its PLE lookup tables ({} bytes) stay on disk, read in place",
            gib(on_disk),
            on_disk - weights
        );
    } else {
        let _ = writeln!(
            out,
            "weights: {:.2} GiB ({weights} bytes)",
            gib(weights)
        );
    }
    if flash_metal {
        let inventory = flash_inventory(&dir);
        let shape = inventory.shape;
        let budget = match tensorfold_flashnext::load_memory::budget_for_shape(
            shape,
            inventory.has_mtp,
            weights,
            shape.default_capacity(),
            inventory,
            0,
        ) {
            Ok(b) => b,
            Err(e) => {
                let _ = writeln!(out, "startup budget: not priced ({e})");
                return 1;
            }
        };
        let _ = writeln!(
            out,
            "startup budget: {:.2} GiB (conservative raw/packed text weights, both prompt planes/selectors, KV/state, keepalive and {} GiB runtime reserve; trained window)",
            gib(budget.steady),
            RUNTIME_MARGIN >> 30
        );
        let _ = writeln!(
            out,
            "cold pack budget: {:.2} GiB (source pages, one output phase and conversion scratch; skipped with a validated pack; vision and requested storage are additional at load)",
            gib(budget.building)
        );
    } else {
        // `qwen27Budget` is not available in this host build, so every
        // non-Flash checkpoint keeps the floor (upstream's `null` branch).
        let _ = writeln!(
            out,
            "memory floor: {:.2} GiB (weights plus a {:.2} GiB runtime margin)",
            gib(weights + RUNTIME_MARGIN),
            gib(RUNTIME_MARGIN)
        );
    }
    let _ = start;
    0
}

/// Flash Next's weights inventory for the Metal startup budget. Upstream
/// `weights_plan.read` only needs the config's quantization and text shape;
/// the Rust reader additionally parses the whole Flash Next config, so a
/// sparse config falls back to its shape declaration (port-added fallback).
#[cfg(target_os = "macos")]
fn flash_inventory(dir: &Path) -> tensorfold_flashnext::load_weights::Inventory {
    use serde_json::Value;
    use tensorfold_flashnext::load_weights::Inventory;
    use tensorfold_flashnext::shape::{from_text_json, FLASHNEXT_125B};
    if let Ok(inv) = tensorfold_flashnext::load_weights::read(dir) {
        return inv;
    }
    let mut inv = Inventory::default();
    let Ok(bytes) = std::fs::read(dir.join("config.json")) else {
        return inv;
    };
    let Ok(parsed) = serde_json::from_slice::<Value>(&bytes) else {
        return inv;
    };
    let Some(root) = parsed.as_object() else {
        return inv;
    };
    let text = match root.get("text_config").and_then(Value::as_object) {
        Some(t) if !t.is_empty() => t,
        _ => root,
    };
    inv.shape = from_text_json(text).unwrap_or(FLASHNEXT_125B);
    inv.has_mtp = inv.shape.id == tensorfold_flashnext::shape::Id::Flashnext125b;
    inv.experts = text
        .get("num_experts")
        .and_then(Value::as_u64)
        .filter(|n| *n > 0)
        .unwrap_or(512);
    inv
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

/// Prints a registered Diffusers pipeline's class, modality, subcomponents and
/// backend; None without model_index.json. Upstream: `pipelineInfo`
/// (info.zig:126).
pub fn pipeline_info(out: &mut dyn Write, model: &str, dir: &str) -> Option<i32> {
    let mut problem = String::new();
    let admitted = match registry::admit_dir(dir, &mut problem) {
        Ok(admitted) => admitted,
        Err(_) => {
            let _ = writeln!(out, "{model}: {problem}");
            return Some(1);
        }
    }?;
    let _ = writeln!(
        out,
        "pipeline: {} ({}, Diffusers model_index.json)",
        admitted.class_name,
        admitted.spec.kind.tag_name()
    );
    let names: Vec<&str> = admitted.spec.components.iter().map(|c| c.name).collect();
    let _ = writeln!(out, "subcomponents: {}", names.join(", "));
    let _ = writeln!(out, "backend: {}", admitted.spec.backend_note);
    Some(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-info-{tag}-{}-{}",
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

    fn has(text: &str, needle: &str) -> bool {
        if text.contains(needle) {
            return true;
        }
        eprintln!("missing {needle:?} in:\n{text}");
        false
    }

    fn safetensors_fixture() -> Vec<u8> {
        let header = "{\"language_model.fixture\":{\"dtype\":\"U8\",\"shape\":[8192],\"data_offsets\":[0,8192]}}";
        let mut bytes = Vec::with_capacity(8 + header.len() + 8192);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend(std::iter::repeat_n(b'x', 8192));
        bytes
    }

    fn write_cached(root: &Path, repo: &str, rev: &str, config: &str, weights: &[u8]) {
        let snap = root
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots")
            .join(rev);
        let refs = root
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("refs");
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(&refs).unwrap();
        std::fs::write(refs.join("main"), rev).unwrap();
        std::fs::write(snap.join("config.json"), config).unwrap();
        if !weights.is_empty() {
            std::fs::write(snap.join("model.safetensors"), weights).unwrap();
        }
    }

    /// Upstream: `info.zig:184  test "info prints family, format, context,
    /// weights and floor for a cached checkpoint"`.
    #[test]
    fn info_prints_family_format_context_weights_and_floor_for_a_cached_checkpoint() {
        let root = scratch("cached");
        let model_bytes = safetensors_fixture();
        write_cached(
            &root,
            "Org/Flash",
            "rev1",
            r#"{"model_type": "qwen4_exp", "quantization": {"bits": 6, "group_size": 32}, "max_position_embeddings": 65536}"#,
            &model_bytes,
        );
        let mut out = Vec::new();
        assert_eq!(
            run(&mut out, Some(&root), "Org/Flash"),
            0
        );
        let text = String::from_utf8(out).unwrap();
        assert!(has(&text, "family: Qwen3.8 Flash Next (qwen4_exp)"), "{text}");
        assert!(has(&text, "format: 6-bit, group 32"), "{text}");
        assert!(has(&text, "context: 65536"), "{text}");
        assert!(
            has(
                &text,
                &format!(
                    "weights: 0.00 GiB ({} bytes)",
                    model_bytes.len() + if cfg!(target_os = "macos") { 0 } else { 108 }
                )
            ),
            "{text}"
        );
        if cfg!(target_os = "macos") {
            assert!(has(&text, "startup budget:"), "{text}");
            assert!(has(&text, "conservative raw/packed text weights"), "{text}");
            assert!(has(&text, "cold pack budget:"), "{text}");
            assert!(has(&text, "skipped with a validated pack"), "{text}");
            assert!(has(&text, "both prompt planes/selectors, KV/state"), "{text}");
        } else {
            assert!(has(&text, "memory floor: 2.00 GiB"), "{text}");
        }

        write_cached(&root, "Org/Draft", "rev2", r#"{"model_type": "gemma3n"}"#, &[]);
        let mut refused = Vec::new();
        assert_eq!(run(&mut refused, Some(&root), "Org/Draft"), 1);
        let text = String::from_utf8(refused).unwrap();
        assert!(
            has(&text, "no registered Zig family serves model_type gemma3n"),
            "{text}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `info.zig:226  test "info names a Qwen4 pack's GPU-resident
    /// bytes and leaves other families' lines whole"`.
    #[test]
    fn info_names_a_qwen4_packs_gpu_resident_bytes_and_leaves_other_families_lines_whole() {
        let dir = scratch("resident");
        let pre = "model.language_model.layers.1.ple.ple_embedding.";
        resident::shard(
            &dir,
            "model-00001-of-00002.safetensors",
            &[
                (&format!("{pre}ngram_embedding.shard_0.weight"), 4096),
                (&format!("{pre}ngram_embedding.shard_1.weight"), 2048),
            ],
        )
        .unwrap();
        resident::shard(
            &dir,
            "model-00002-of-00002.safetensors",
            &[
                ("model.language_model.embed_tokens.weight", 512),
                (&format!("{pre}ngram_heads_offsets"), 16),
            ],
        )
        .unwrap();
        for model_type in ["qwen4", "qwen4_text"] {
            std::fs::write(
                dir.join("config.json"),
                format!(r#"{{"model_type":"{model_type}"}}"#),
            )
            .unwrap();
            let total = hub::size_of(&dir);
            let held = total - 6144;
            let mut out = Vec::new();
            assert_eq!(run(&mut out, None, dir.to_str().unwrap()), 0);
            let text = String::from_utf8(out).unwrap();
            assert!(
                has(&text, &format!("weights: 0.00 GiB ({held} bytes) in GPU memory")),
                "{text}"
            );
            assert!(
                has(
                    &text,
                    &format!(
                        "on disk: 0.00 GiB ({total} bytes); its PLE lookup tables (6144 bytes) stay on disk, read in place"
                    )
                ),
                "{text}"
            );
            assert!(
                has(
                    &text,
                    &format!("memory floor: {:.2} GiB", gib(held + RUNTIME_MARGIN))
                ),
                "{text}"
            );
        }
        std::fs::write(dir.join("config.json"), r#"{"model_type":"nemotron_h"}"#).unwrap();
        let total = hub::size_of(&dir);
        let mut out = Vec::new();
        assert_eq!(run(&mut out, None, dir.to_str().unwrap()), 0);
        let text = String::from_utf8(out).unwrap();
        assert!(
            has(
                &text,
                &format!(
                    "weights: 0.00 GiB ({total} bytes)\nmemory floor: {:.2} GiB",
                    gib(total + RUNTIME_MARGIN)
                )
            ),
            "{text}"
        );
        assert!(!text.contains("on disk:"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn price_flash(model_type: &str, text: &str) -> String {
        let dir = scratch("flash");
        let config = format!(
            r#"{{"model_type": "{model_type}", "quantization": {{"bits": 8, "group_size": 64}}, "text_config": {{{text}}}}}"#
        );
        std::fs::write(dir.join("config.json"), config).unwrap();
        std::fs::write(dir.join("model.safetensors"), safetensors_fixture()).unwrap();
        let mut out = Vec::new();
        assert_eq!(run(&mut out, None, dir.to_str().unwrap()), 0);
        let _ = std::fs::remove_dir_all(&dir);
        String::from_utf8(out).unwrap()
    }

    fn gib_of(text: &str) -> f64 {
        let marker = "startup budget: ";
        let Some(at) = text.find(marker) else {
            return 0.0;
        };
        let rest = &text[at + marker.len()..];
        let end = rest.find(' ').unwrap_or(rest.len());
        rest[..end].parse().unwrap_or(0.0)
    }

    /// Upstream: `info.zig:279  test "info prints family and a smaller startup
    /// budget for the 35B shape than the 125B at equal weights"`.
    #[cfg(target_os = "macos")]
    #[test]
    fn info_prints_family_and_a_smaller_startup_budget_for_the_35b_shape_than_the_125b_at_equal_weights() {
        let small = price_flash(
            "qwen4_moe",
            r#""hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
               "linear_num_value_heads": 32, "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
               "shared_expert_intermediate_size": 512, "hc_lowrank": 256"#,
        );
        let large = price_flash(
            "qwen4_exp",
            r#""hidden_size": 2560, "num_hidden_layers": 48, "num_attention_heads": 24, "num_key_value_heads": 2,
               "linear_num_value_heads": 48, "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
               "shared_expert_intermediate_size": 640, "hc_lowrank": 320"#,
        );
        assert!(has(&small, "family: Qwen3.8 Flash Next (qwen4_exp)"), "{small}");
        assert!(has(&small, "startup budget:"), "{small}");
        assert!(has(&large, "startup budget:"), "{large}");
        assert!(gib_of(&small) > 0.0);
        assert!(gib_of(&small) < gib_of(&large));
    }

    /// Upstream: `info.zig:325  test "hub revisions: info rejects invalid
    /// revisions and accepts named refs"`.
    #[test]
    fn hub_revisions_info_rejects_invalid_revisions_and_accepts_named_refs() {
        let root = scratch("revs");
        let sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let config = r#"{"model_type":"nemotron_h","max_position_embeddings":1111}"#;
        std::fs::create_dir_all(root.join(format!("models--Org--Repo/snapshots/{sha}"))).unwrap();
        std::fs::write(
            root.join(format!("models--Org--Repo/snapshots/{sha}/config.json")),
            config,
        )
        .unwrap();
        std::fs::write(root.join("models--Org--Repo/snapshots/config.json"), config).unwrap();
        std::fs::create_dir_all(root.join("models--Org--Repo/refs")).unwrap();
        std::fs::write(
            root.join("models--Org--Repo/refs/release-1.2_3"),
            format!("{sha}\n"),
        )
        .unwrap();
        let mut out = Vec::new();
        for revision in ["", ".", "..", "../x", "a/b", "a\\b", ".hidden", "a..b", "a@b"] {
            out.clear();
            let model = format!("Org/Repo@{revision}");
            assert_eq!(run(&mut out, Some(&root), &model), 1, "{revision:?}");
            assert!(
                has(
                    &String::from_utf8_lossy(&out),
                    "neither a directory nor a Hugging Face repo id"
                ),
                "{revision:?}"
            );
        }
        out.clear();
        assert_eq!(run(&mut out, Some(&root), "Org/Repo@release-1.2_3"), 0);
        let expected = String::from_utf8(out.clone()).unwrap();
        assert!(has(&expected, "context: 1111\n"), "{expected}");
        let snapshot = root.join(format!("models--Org--Repo/snapshots/{sha}"));
        out.clear();
        assert_eq!(run(&mut out, Some(&root), snapshot.to_str().unwrap()), 0);
        assert_eq!(String::from_utf8(out.clone()).unwrap(), expected);
        let local = root.join("models/x@7b");
        std::fs::create_dir_all(&local).unwrap();
        std::fs::write(local.join("config.json"), config).unwrap();
        out.clear();
        assert_eq!(run(&mut out, Some(&root), local.to_str().unwrap()), 0);
        assert_eq!(String::from_utf8(out).unwrap(), expected);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn check_pinned_info(present: bool) {
        let root = scratch("pin");
        let sha_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let sha_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        if present {
            std::fs::create_dir_all(root.join(format!("models--Org--Repo/snapshots/{sha_a}")))
                .unwrap();
            std::fs::write(
                root.join(format!("models--Org--Repo/snapshots/{sha_a}/config.json")),
                r#"{"model_type":"nemotron_h","max_position_embeddings":1111}"#,
            )
            .unwrap();
        }
        std::fs::create_dir_all(root.join(format!("models--Org--Repo/snapshots/{sha_b}")))
            .unwrap();
        std::fs::write(
            root.join(format!("models--Org--Repo/snapshots/{sha_b}/config.json")),
            r#"{"model_type":"nemotron_h","max_position_embeddings":2222}"#,
        )
        .unwrap();
        std::fs::create_dir_all(root.join("models--Org--Repo/refs")).unwrap();
        std::fs::write(
            root.join(format!("models--Org--Repo/refs/{sha_a}")),
            format!("{sha_b}\n"),
        )
        .unwrap();
        let mut out = Vec::new();
        let code = run(&mut out, Some(&root), &format!("Org/Repo@{sha_a}"));
        assert_eq!(code, if present { 0 } else { 1 });
        let text = String::from_utf8(out).unwrap();
        assert!(has(
            &text,
            if present {
                "context: 1111\n"
            } else {
                "is not in the Hugging Face cache"
            }
        ));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: `info.zig:373  test "hub revisions: info uses the full SHA
    /// snapshot despite a conflicting ref"`.
    #[test]
    fn hub_revisions_info_uses_the_full_sha_snapshot_despite_a_conflicting_ref() {
        check_pinned_info(true);
    }

    /// Upstream: `info.zig:378  test "hub revisions: info refuses a missing
    /// full SHA despite a conflicting ref"`.
    #[test]
    fn hub_revisions_info_refuses_a_missing_full_sha_despite_a_conflicting_ref() {
        check_pinned_info(false);
    }

    fn run_config(config: &str) -> String {
        let dir = scratch("config");
        std::fs::write(dir.join("config.json"), config).unwrap();
        let mut out = Vec::new();
        let code = run(&mut out, None, dir.to_str().unwrap());
        assert_eq!(code, 0, "{}", String::from_utf8_lossy(&out));
        let _ = std::fs::remove_dir_all(&dir);
        String::from_utf8(out).unwrap()
    }

    /// Upstream: `info.zig:403  test "info names Bolt and its sorted modelopt formats"`.
    #[test]
    fn info_names_bolt_and_its_sorted_modelopt_formats() {
        let output = run_config(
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
                },
                "config_groups": {
                  "group_0": {"quant_algo": "Q8_0", "targets": ["*lm_head*"]},
                  "group_1": {"weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16}, "targets": ["*mlp*"]},
                  "group_2": {"quant_algo": "IQ2_XXS", "targets": ["*experts*"]}
                }
              }
            }"#,
        );
        assert!(has(&output, "family: Nemotron 3.5 Bolt (nemotron_h_omni)"), "{output}");
        assert!(
            has(
                &output,
                "format: modelopt mixed precision (IQ2_XXS, Q8_0, W4A16_NVFP4)"
            ),
            "{output}"
        );
    }

    /// Upstream: `info.zig:430  test "info reads one modelopt algorithm without quantized layers"`.
    #[test]
    fn info_reads_one_modelopt_algorithm_without_quantized_layers() {
        let output = run_config(
            r#"{"model_type":"nemotron_h_omni","quantization_config":{"quant_algo":"NVFP4"}}"#,
        );
        assert!(has(&output, "format: modelopt NVFP4"), "{output}");
    }

    /// Upstream: `info.zig:439  test "info treats an empty modelopt layer algorithm as full precision"`.
    #[test]
    fn info_treats_an_empty_modelopt_layer_algorithm_as_full_precision() {
        let output = run_config(
            r#"{"model_type":"nemotron_h_omni","quantization_config":{"quantized_layers":{"layer":{"quant_algo":""}}}}"#,
        );
        assert!(has(&output, "format: full precision"), "{output}");
    }

    /// Upstream: `info.zig:446  test "info treats an empty modelopt config algorithm as full precision"`.
    #[test]
    fn info_treats_an_empty_modelopt_config_algorithm_as_full_precision() {
        let output = run_config(
            r#"{"model_type":"nemotron_h_omni","quantization_config":{"quant_algo":""}}"#,
        );
        assert!(has(&output, "format: full precision"), "{output}");
    }

    /// Upstream: `info.zig:453  test "info treats malformed modelopt metadata as full precision"`.
    #[test]
    fn info_treats_malformed_modelopt_metadata_as_full_precision() {
        for config in [
            r#"{"model_type":"nemotron_h_omni","quantization_config":{"quantized_layers":[]}}"#,
            r#"{"model_type":"nemotron_h_omni","quantization_config":{"quantized_layers":{"layer":{}}}}"#,
            r#"{"model_type":"nemotron_h_omni","quantization_config":{"quant_algo":4}}"#,
        ] {
            let output = run_config(config);
            assert!(has(&output, "format: full precision"), "{config} => {output}");
        }
    }

    /// Upstream: `info.zig:470  test "info keeps the Super VL title"`.
    #[test]
    fn info_keeps_the_super_vl_title() {
        let output = run_config(
            r#"{"model_type":"nemotron_h_omni","llm_config":{"model_type":"nemotron_h"}}"#,
        );
        assert!(
            has(&output, "family: Nemotron 3.5 Super VL (nemotron_h_omni)"),
            "{output}"
        );
        assert!(has(&output, "format: full precision"), "{output}");
    }

    /// Upstream: `info.zig:478  test "info keeps MLX format precedence over modelopt"`.
    #[test]
    fn info_keeps_mlx_format_precedence_over_modelopt() {
        let output = run_config(
            r#"{"model_type":"nemotron_h_omni","quantization":{"bits":4,"group_size":64},"quantization_config":{"quant_algo":"NVFP4"}}"#,
        );
        assert!(has(&output, "format: 4-bit, group 64"), "{output}");
    }

    /// Upstream: `info.zig:485  test "issue 934: info reads the same large config
    /// and reports an oversized config with its limit"`.
    #[test]
    fn issue_934_info_reads_the_same_large_config_and_reports_an_oversized_config_with_its_limit() {
        let dir = scratch("large");
        let mut bytes = vec![b' '; 8_668_620];
        let prefix = br#"{"model_type":"nemotron_h_omni","max_position_embeddings":65536}"#;
        bytes[..prefix.len()].copy_from_slice(prefix);
        std::fs::write(dir.join("config.json"), &bytes).unwrap();
        let mut out = Vec::new();
        assert_eq!(run(&mut out, None, dir.to_str().unwrap()), 0);
        let text = String::from_utf8(out).unwrap();
        assert!(
            has(&text, "family: Nemotron 3.5 Super VL (nemotron_h_omni)"),
            "{text}"
        );
        assert!(has(&text, "context: 65536"), "{text}");
        let file = std::fs::File::create(dir.join("config.json")).unwrap();
        file.set_len(67_108_865).unwrap();
        let mut out = Vec::new();
        assert_eq!(run(&mut out, None, dir.to_str().unwrap()), 1);
        let text = String::from_utf8(out).unwrap();
        assert!(
            has(
                &text,
                "config.json is 67108865 bytes, over the 67108864-byte limit"
            ),
            "{text}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: `info.zig:510  test "info --context and --parallel parse as serve reads them"`.
    #[test]
    fn info_context_and_parallel_parse_as_serve_reads_them() {
        assert_eq!(parse_start(&[]), Some(Start::default()));
        assert_eq!(
            parse_start(&["--context", "65536"]),
            Some(Start {
                context: Some(65536),
                ..Start::default()
            })
        );
        assert_eq!(
            parse_start(&["--parallel", "2", "--context", "8192"]),
            Some(Start {
                context: Some(8192),
                streams: 2,
                fixed: true,
            })
        );
        assert_eq!(
            parse_start(&["--parallel", "0"]),
            Some(Start {
                streams: 1,
                fixed: true,
                ..Start::default()
            })
        );
        assert_eq!(parse_start(&["--parallel", "AUTO"]), Some(Start::default()));
        for bad in [
            &["--context"][..],
            &["--context", "lots"],
            &["--parallel", "two"],
            &["--drafter", "x"],
        ] {
            assert_eq!(parse_start(bad), None, "{bad:?}");
        }
    }
}

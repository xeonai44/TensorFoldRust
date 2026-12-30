//! A plain BF16 checkpoint's preflight bytes: its text tensors only, not the
//! tower, MTP or joint head beside them.
//!
//! Port of `zig/src/families/qwen3_5/cuda_bf16_bytes.zig` (150 lines) and its
//! three inline walks (`:79`, `:112`, `:126`). The fixture
//! `fixtures/lighton-ocr-0.8b.json` was already byte-identical in the crate
//! (`cmp` verified against `zig/src/families/qwen3_5/fixtures/`); no new copy.
//!
//! Labelled adaptations:
//! - `geometry.Geometry.read` becomes [`read_geometry`]: it reads
//!   `config.json` (the upstream 4 MiB limit) and calls the ported
//!   `cuda_geometry::parse`, then probes `manifests/exlr8-manifest-*.json|safetensors`
//!   for the EXLR8 flag. Rust `cuda_geometry` does not yet carry the
//!   ModelOpt `ctKinds`/TFQ3/TFQ5 post-parse sweeps (device loader gaps), so a
//!   folder relying on those sweeps is not reclassified here.
//! - The vision tower settings `Settings.read` is composed from the ported
//!   `qwen27::qwen_vl::Config::parse` and `qwen27::qwen_cuda_vision::Config::of`
//!   with the upstream 16 MiB file limit; `OutOfMemory` has no analogue.
//! - `releaseTextBytes` walks `dense/` with `std::fs::read_dir`, summing
//!   `.safetensors` file sizes except the MTP and vision extras.
//! - `textWeightBytes` uses `Checkpoint::open_prefixes` with the same two
//!   prefixes and `loop_weights::loaded` on SenseNova-loop checkpoints.

use std::path::Path;

use tensorfold_core::Checkpoint;
use tensorfold_qwen27::qwen_cuda_vision;
use tensorfold_qwen27::qwen_vl::Config as VlConfig;

use crate::cuda_geometry;
use crate::cuda_sm110::{Arith, Geometry};
use crate::loop_weights;

/// The names the CUDA engine loads from a plain BF16 checkpoint (the
/// ModelOpt loader's HF spelling).
///
/// Upstream: `cuda_bf16_bytes.zig:7  const text`.
pub const TEXT: [&str; 2] = ["model.language_model.", "lm_head."];

/// The joint schema head config beside the weights.
///
/// Upstream: `cuda_decide.zig:7  pub const head_file`.
pub const HEAD_FILE: &str = "joint_head_config.json";

const CONFIG_LIMIT: u64 = 1 << 22;
const FILE_LIMIT: u64 = 16 << 20;

fn read_config_bytes(dir: &Path) -> Result<Vec<u8>, std::io::Error> {
    let meta = std::fs::metadata(dir.join("config.json"))?;
    if meta.len() > CONFIG_LIMIT {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "config too long"));
    }
    std::fs::read(dir.join("config.json"))
}

/// The manifest selection probe (`qwen_shared/exlr8_reader.zig:31 probe`).
fn exlr8_probe(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir.join("manifests")) else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.starts_with("exlr8-manifest-") {
            continue;
        }
        if name.ends_with(".json") {
            let Ok(bytes) = std::fs::read(entry.path()) else {
                continue;
            };
            let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
                continue;
            };
            if let Some(format) = value
                .as_object()
                .and_then(|o| o.get("format"))
                .and_then(serde_json::Value::as_str)
            {
                if format == "exlr8-v2-manifest" || format == "exlr8-v4-manifest" {
                    return true;
                }
            }
        } else if name.ends_with(".safetensors") {
            return true;
        }
    }
    false
}

/// `config.json` in `dir` parsed to the engine geometry, with the EXLR8 flag.
///
/// Upstream: `cuda_geometry.zig:107  pub fn read` (the parse + EXLR8 probe
/// host portion).
///
/// # Errors
/// A missing/unreadable config, or the geometry parser's refusal.
pub fn read_geometry(dir: &Path) -> Result<Geometry, crate::Error> {
    let bytes = read_config_bytes(dir).map_err(|_| crate::Error::BadQwenConfig)?;
    let mut g = cuda_geometry::parse(&bytes)?;
    g.exlr8 = exlr8_probe(dir);
    Ok(g)
}

/// The text tensors' stored bytes of a plain BF16 checkpoint or an EXLR8
/// release; null for every other format.
///
/// Upstream: `cuda_bf16_bytes.zig:10  pub fn textWeightBytes`.
///
/// # Errors
/// The checkpoint open, index or directory read failure.
pub fn text_weight_bytes(dir: &Path) -> Result<Option<u64>, std::io::Error> {
    let Ok(g) = read_geometry(dir) else {
        return Ok(None); // the open reports a config it cannot read
    };
    if g.exlr8 {
        return release_text_bytes(dir).map(Some);
    }
    if !g.bf16 {
        return Ok(None);
    }
    let ck = Checkpoint::open_prefixes(dir, &TEXT)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    let mut total: u64 = 0;
    for (name, entry) in ck.entries() {
        if g.arith != Arith::SenseNova || loop_weights::loaded(&g, name) {
            total += (entry.end - entry.start) as u64;
        }
    }
    // a tied head packs the embedding's rows a second time (cuda_weights.zig)
    if g.tied {
        total += g.vocab as u64 * g.hidden as u64 * 2;
    }
    Ok(Some(total))
}

/// An EXLR8 release's text files under `dense/`: every one but the MTP head
/// and the tower.
///
/// Upstream: `cuda_bf16_bytes.zig:27  fn releaseTextBytes`.
fn release_text_bytes(dir: &Path) -> Result<u64, std::io::Error> {
    let mut total: u64 = 0;
    for entry in std::fs::read_dir(dir.join("dense"))? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.ends_with(".safetensors") {
            continue;
        }
        if name == "exlr8-extra-mtp.safetensors" || name == "exlr8-extra-vision.safetensors" {
            continue;
        }
        total = total
            .checked_add(entry.metadata()?.len())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "overflow"))?;
    }
    Ok(total)
}

/// Whether `dir` ships the joint schema head's config.
///
/// Upstream: `cuda_decide.zig:61  pub fn present`.
#[must_use]
pub fn head_present(dir: &Path) -> bool {
    std::fs::metadata(dir.join(HEAD_FILE)).is_ok()
}

fn read_optional(dir: &Path, name: &str) -> Result<Option<String>, std::io::Error> {
    let path = dir.join(name);
    match std::fs::metadata(&path) {
        Ok(meta) => {
            if meta.len() > FILE_LIMIT {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "file too long"));
            }
            Ok(Some(std::fs::read_to_string(path)?))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// The CUDA tower's settings read host part: null without `config.json` or a
/// `vision_config`, an error for a tower the CUDA tower refuses.
///
/// Upstream: `zig/src/vision/qwen_cuda.zig:99  Settings.read`.
pub(crate) fn vision_tower(dir: &Path) -> Result<Option<qwen_cuda_vision::Config>, ()> {
    let Ok(Some(config)) = read_optional(dir, "config.json") else {
        return Ok(None);
    };
    let pre = read_optional(dir, "preprocessor_config.json").map_err(|_| ())?;
    let proc = read_optional(dir, "processor_config.json").map_err(|_| ())?;
    let parsed = match VlConfig::parse(&config, pre.as_deref(), proc.as_deref()) {
        Ok(p) => p,
        Err(_) => return Err(()),
    };
    let Some(processor) = parsed else {
        return Ok(None);
    };
    match qwen_cuda_vision::Config::of(&processor, &config) {
        Ok(tower) => Ok(Some(tower)),
        Err(_) => Err(()),
    }
}

/// A BF16 chat tower's weights and one call's scratch on rank 0, which holds
/// it; 0 for other formats and for Clef.
///
/// Upstream: `cuda_bf16_bytes.zig:40  pub fn visionBytes`.
///
/// # Errors
/// The vision settings' file I/O (an unreadable tower counts zero, matching
/// upstream's refusal-to-open fallback).
pub fn vision_bytes(dir: &Path, rank: u32, _lanes: u32) -> Result<u64, std::io::Error> {
    if rank != 0 {
        return Ok(0);
    }
    let Ok(g) = read_geometry(dir) else {
        return Ok(0);
    };
    if !g.bf16 || g.arith == Arith::SenseNova || head_present(dir) {
        return Ok(0);
    }
    // a tower the CUDA tower cannot read counts nothing here: cuda_decide
    // refuses it by name in the family's open
    let c = match vision_tower(dir) {
        Ok(Some(c)) => c,
        Ok(None) | Err(()) => return Ok(0),
    };
    Ok((qwen_cuda_vision::weight_bytes(&c) + qwen_cuda_vision::scratch_bytes(&c, qwen_cuda_vision::MAX_PATCHES)) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const CONFIG_TEXT: &str = concat!(
        "{\"model_type\":\"qwen3_5\",\"tie_word_embeddings\":false,\"text_config\":{\"model_type\":\"qwen3_5_text\",",
        "\"attention_bias\":false,\"attn_output_gate\":true,\"hidden_act\":\"silu\",\"head_dim\":256,\"linear_key_head_dim\":128,",
        "\"linear_value_head_dim\":128,\"linear_conv_kernel_dim\":4,\"hidden_size\":4096,\"intermediate_size\":12288,",
        "\"num_hidden_layers\":4,\"vocab_size\":248320,\"linear_num_key_heads\":16,\"linear_num_value_heads\":32,",
        "\"num_attention_heads\":16,\"num_key_value_heads\":4,\"rms_norm_eps\":1e-06,\"max_position_embeddings\":262144,",
        "\"layer_types\":[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"],",
        "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}}}"
    );

    const LIGHTON: &str = include_str!("../fixtures/lighton-ocr-0.8b.json");

    fn temp_dir(label: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tf-qwen35-bf16-bytes-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// One safetensors file of BF16 tensors, `sizes[i]` elements each, under
    /// `names[i]`.
    fn write_shard(dir: &Path, path: &str, names: &[&str], sizes: &[usize]) {
        let mut header = String::from("{");
        let mut at = 0usize;
        for (i, (name, size)) in names.iter().zip(sizes).enumerate() {
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{size}],\"data_offsets\":[{at},{}]}}",
                at + 2 * size
            ));
            at += 2 * size;
        }
        header.push('}');
        let mut bytes = Vec::with_capacity(8 + header.len() + at);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(8 + header.len() + at, 0);
        std::fs::write(dir.join(path), bytes).unwrap();
    }

    /// Mirrors `cuda_bf16_bytes.zig:79  test "plain BF16 preflight: text
    /// tensors counted, the tower, MTP and joint head left out; other formats
    /// null"`.
    #[test]
    fn plain_bf16_preflight_counts_text_only_and_refuses_other_formats() {
        let dir = temp_dir("plain");
        std::fs::write(dir.join("config.json"), CONFIG_TEXT).unwrap();
        write_shard(
            &dir,
            "model-1.safetensors",
            &[
                "model.language_model.embed_tokens.weight",
                "lm_head.weight",
            ],
            &[64, 32],
        );
        write_shard(
            &dir,
            "model-2.safetensors",
            &[
                "model.language_model.norm.weight",
                "model.visual.blocks.0.w",
                "mtp.fc.weight",
            ],
            &[16, 1000, 500],
        );
        write_shard(&dir, "joint_head.safetensors", &["head.w"], &[4000]);
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            concat!(
                "{\"weight_map\":{\"model.language_model.embed_tokens.weight\":\"model-1.safetensors\",",
                "\"lm_head.weight\":\"model-1.safetensors\",",
                "\"model.language_model.norm.weight\":\"model-2.safetensors\",",
                "\"model.visual.blocks.0.w\":\"model-2.safetensors\",",
                "\"mtp.fc.weight\":\"model-2.safetensors\"}}"
            ),
        )
        .unwrap();
        assert_eq!(text_weight_bytes(&dir).unwrap(), Some(2 * (64 + 32 + 16)));
        // an MLX config (it parses, as bf16 = false) counts its files as before
        let mlx = CONFIG_TEXT.replace(
            "\"tie_word_embeddings\":false,",
            "\"tie_word_embeddings\":false,\"quantization\":{\"group_size\":64,\"bits\":4},",
        );
        assert!(!cuda_geometry::parse(mlx.as_bytes()).unwrap().bf16);
        std::fs::write(dir.join("config.json"), mlx).unwrap();
        assert_eq!(text_weight_bytes(&dir).unwrap(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `cuda_bf16_bytes.zig:112  test "tied BF16 preflight: the head's
    /// packed copy of the embedding counts beside the text tensors"`.
    #[test]
    fn tied_bf16_preflight_counts_the_packed_embedding_copy() {
        let dir = temp_dir("tied");
        std::fs::write(dir.join("config.json"), LIGHTON).unwrap();
        write_shard(
            &dir,
            "model.safetensors",
            &[
                "model.language_model.embed_tokens.weight",
                "model.visual.blocks.0.w",
            ],
            &[64, 1000],
        );
        let g = read_geometry(&dir).unwrap();
        assert!(g.bf16 && g.tied);
        assert_eq!(
            text_weight_bytes(&dir).unwrap(),
            Some(2 * 64 + g.vocab as u64 * g.hidden as u64 * 2)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mirrors `cuda_bf16_bytes.zig:126  test "BF16 chat preflight: the
    /// tower's weights and scratch, none for a decision backbone or another
    /// format"`.
    #[test]
    fn bf16_chat_preflight_counts_tower_or_zero_when_refused_or_mlx() {
        let dir = temp_dir("vision");
        std::fs::write(dir.join("config.json"), LIGHTON).unwrap();
        let c = vision_tower(&dir).unwrap().unwrap();
        assert_eq!(
            vision_bytes(&dir, 0, 1).unwrap(),
            (qwen_cuda_vision::weight_bytes(&c)
                + qwen_cuda_vision::scratch_bytes(&c, qwen_cuda_vision::MAX_PATCHES))
                as u64
        );
        // with a joint head beside it, --vision is the decision backbone's
        // refusal (cuda_decide), not a tower budget
        std::fs::write(dir.join(HEAD_FILE), "{}").unwrap();
        assert_eq!(vision_bytes(&dir, 0, 1).unwrap(), 0);
        std::fs::remove_file(dir.join(HEAD_FILE)).unwrap();
        // an unreadable tower (14-pixel patches) counts nothing, so preflight
        // leaves its refusal to the family's open
        let patch14 = LIGHTON.replace("\"patch_size\": 16", "\"patch_size\": 14");
        std::fs::write(dir.join("config.json"), patch14).unwrap();
        assert_eq!(vision_bytes(&dir, 0, 1).unwrap(), 0);
        // an MLX checkpoint's files count its tower already
        let mlx = CONFIG_TEXT.replace(
            "\"tie_word_embeddings\":false,",
            "\"tie_word_embeddings\":false,\"quantization\":{\"group_size\":64,\"bits\":4},",
        );
        std::fs::write(dir.join("config.json"), mlx).unwrap();
        assert_eq!(vision_bytes(&dir, 0, 1).unwrap(), 0);
        // rank other than 0 holds no tower
        std::fs::write(dir.join("config.json"), LIGHTON).unwrap();
        assert_eq!(vision_bytes(&dir, 1, 1).unwrap(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: an EXLR8 release's `dense/` text files sum all safetensors
    /// except the MTP and vision extras, and an EXLR8 manifest sets the flag.
    #[test]
    fn exlr8_release_text_bytes_skip_the_mtp_and_vision_extras() {
        let dir = temp_dir("exlr8");
        std::fs::write(dir.join("config.json"), CONFIG_TEXT).unwrap();
        std::fs::create_dir_all(dir.join("manifests")).unwrap();
        std::fs::write(
            dir.join("manifests/exlr8-manifest-k4.json"),
            "{\"format\":\"exlr8-v2-manifest\"}",
        )
        .unwrap();
        std::fs::create_dir_all(dir.join("dense")).unwrap();
        std::fs::write(dir.join("dense/exlr8-dense.safetensors"), vec![0u8; 11]).unwrap();
        std::fs::write(dir.join("dense/exlr8-vocab.safetensors"), vec![0u8; 7]).unwrap();
        std::fs::write(dir.join("dense/other.bin"), vec![0u8; 99]).unwrap();
        std::fs::write(dir.join("dense/exlr8-extra-mtp.safetensors"), vec![0u8; 5]).unwrap();
        std::fs::write(dir.join("dense/exlr8-extra-vision.safetensors"), vec![0u8; 6]).unwrap();
        assert!(read_geometry(&dir).unwrap().exlr8);
        assert_eq!(text_weight_bytes(&dir).unwrap(), Some(18));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

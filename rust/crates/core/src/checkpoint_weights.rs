//! Header-based admission bytes for the text side and an optional vision
//! tower, including mixed shards.
//!
//! Port of `zig/src/core/checkpoint_weights.zig`. The allocation-failure and
//! read-probe halves of upstream's test file have no Rust counterpart (allocation
//! failure aborts; the Io vtable is upstream's own), and the mmap-fallback walk
//! is the Zig reader's internals.

use crate::checkpoint::{self, OpenError};
use crate::save_guard;
use std::path::Path;
use tensorfold_safetensors::safetensors::Metadata;

/// Tower and projector prefixes: RADIO's, then Qwen-VL's, Gemma 4's, LFM2-VL's,
/// LightOn's, DeepSeek's and GLM's.
///
/// Upstream: `checkpoint_weights.zig:8  const vision_prefixes`.
const VISION_PREFIXES: &[&str] = &[
    "vision_model.",
    "vision_projector.",
    "mlp1.",
    "model.visual.",
    "visual.",
    "vision_tower.",
    "model.vision_tower.",
    "vision_embedder.",
    "embed_vision.",
    "model.vision_model.",
    "model.vision_encoder.",
    "model.vision_projection.",
    "vision.",
];

/// Whether `name` belongs to a vision tower or its projector.
///
/// Upstream: `checkpoint_weights.zig:15  pub fn visionTensor`.
#[must_use]
pub fn vision_tensor(name: &str) -> bool {
    VISION_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Why a header count refused.
#[derive(Debug)]
pub enum Error {
    /// The checkpoint is being saved: its shard set is uncertain.
    SaveUncertain,
    /// The shard set could not be listed.
    Open(OpenError),
    /// A shard's header refused.
    Header(tensorfold_safetensors::Error),
    /// The total overflowed u64.
    TooManyBytes,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::SaveUncertain => f.write_str("CheckpointSaveUncertain"),
            Error::Open(e) => write!(f, "{e}"),
            Error::Header(e) => write!(f, "{e}"),
            Error::TooManyBytes => f.write_str("the checkpoint's tensor bytes overflow"),
        }
    }
}

impl std::error::Error for Error {}

impl From<OpenError> for Error {
    fn from(e: OpenError) -> Self {
        Error::Open(e)
    }
}

impl From<tensorfold_safetensors::Error> for Error {
    fn from(e: tensorfold_safetensors::Error) -> Self {
        Error::Header(e)
    }
}

/// Every shard's tensor bytes from its header alone, one header held at a
/// time; a repeated name counts each time.
///
/// Upstream: `checkpoint_weights.zig:23  pub fn count`.
///
/// # Errors
/// [`Error::SaveUncertain`] while a save is pending, the shard listing's
/// refusals, a header's, or an overflowing total.
pub fn count(dir: &Path, vision: bool) -> Result<u64, Error> {
    save_guard::check(dir).map_err(|_| Error::SaveUncertain)?;
    let paths = checkpoint::shard_files(dir)?;
    let mut total: u64 = 0;
    for path in paths {
        let header = Metadata::read(&path)?;
        for (name, entry) in &header.names {
            if !vision && vision_tensor(name) {
                continue;
            }
            total = total
                .checked_add((entry.end - entry.start) as u64)
                .ok_or(Error::TooManyBytes)?;
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Checkpoint;
    use std::fs;
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tf-weights-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A shard file: the header length, the header, and `payload` zero bytes.
    fn image(dir: &Path, name: &str, header: &str, payload: usize) {
        let mut bytes = Vec::with_capacity(8 + header.len() + payload);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&vec![0u8; payload]);
        fs::write(dir.join(name), bytes).unwrap();
    }

    /// The count as it was: every shard mapped through the checkpoint, every
    /// entry summed.
    fn mapped_count(dir: &Path, vision: bool) -> u64 {
        let model = Checkpoint::open(dir).unwrap();
        let mut total: u64 = 0;
        for (name, entry) in model.entries() {
            if !vision && vision_tensor(name) {
                continue;
            }
            total += (entry.end - entry.start) as u64;
        }
        total
    }

    /// Mirrors `checkpoint_weights_test.zig:113` (the mapped agreement and the
    /// refusals) and `:44` (the header-only agreement): mixed shards count what
    /// the mapped checkpoint counted, a repeated name each time.
    #[test]
    fn mixed_shards_count_what_the_mapped_checkpoint_counted() {
        let dir = scratch("mixed");
        let mixed = r#"{"language_model.w":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},"vision_model.w":{"dtype":"F32","shape":[3],"data_offsets":[8,20]}}"#;
        let tower = r#"{"mlp1.w":{"dtype":"U8","shape":[5],"data_offsets":[0,5]},"language_model.v":{"dtype":"U8","shape":[7],"data_offsets":[5,12]}}"#;
        image(&dir, "model-1.safetensors", mixed, 20);
        image(&dir, "model-2.safetensors", tower, 12);
        assert_eq!(count(&dir, false).unwrap(), 15);
        assert_eq!(count(&dir, true).unwrap(), 32);
        image(&dir, "model-3.safetensors", mixed, 20);
        for vision in [false, true] {
            assert_eq!(count(&dir, vision).unwrap(), mapped_count(&dir, vision));
        }
        assert_eq!(count(&dir, false).unwrap(), 23);
        fs::write(dir.join(".tensorfold-save-pending"), "pending").unwrap();
        assert!(matches!(count(&dir, false), Err(Error::SaveUncertain)));
        fs::remove_file(dir.join(".tensorfold-save-pending")).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-9.safetensors"}}"#,
        )
        .unwrap();
        assert!(matches!(
            count(&dir, false),
            Err(Error::Open(OpenError::MissingShard(name))) if name == "model-9.safetensors"
        ));
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Mirrors `checkpoint_weights.zig:49`: text admission excludes RADIO
    /// tensors even in a shared shard.
    #[test]
    fn text_admission_excludes_radio_tensors_even_in_a_shared_shard() {
        let dir = scratch("radio");
        let header = r#"{"language_model.lm_head.weight":{"dtype":"U8","shape":[8],"data_offsets":[0,8]},"vision_model.patch.weight":{"dtype":"U8","shape":[8],"data_offsets":[8,16]},"mlp1.fc1.weight":{"dtype":"U8","shape":[8],"data_offsets":[16,24]}}"#;
        image(&dir, "model.safetensors", header, 24);
        assert_eq!(count(&dir, false).unwrap(), 8);
        assert_eq!(count(&dir, true).unwrap(), 24);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Mirrors `checkpoint_weights.zig:78`: every family's tower prefix is a
    /// vision tensor, and no text tensor of theirs is.
    #[test]
    fn every_tower_prefix_is_vision_and_no_text_tensor_is() {
        for n in [
            "model.visual.blocks.0.attn.qkv.weight",
            "vision_tower.blocks.0.norm1.weight",
            "vision.blocks.3.mlp.w1.weight",
            "model.vision_model.embeddings.patch_embedding.weight",
            "model.vision_tower.vision_model.post_layernorm.weight",
            "vision_embedder.patch_dense.weight",
            "model.vision_encoder.patch_conv.weight",
        ] {
            assert!(vision_tensor(n), "{n}");
        }
        for n in [
            "model.language_model.embed_tokens.weight",
            "language_model.model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "backbone.layers.0.mixer.in_proj.weight",
            "lm_head.weight",
            "model.embed_tokens.weight",
            "mtp.layers.0.eh_proj.weight",
            "model.multi_modal_projector.linear_1.weight",
        ] {
            assert!(!vision_tensor(n), "{n}");
        }
    }

    /// Mirrors `checkpoint_weights_test.zig:130`: a short file, an oversized
    /// header, a short payload and overlapping ranges refuse.
    #[test]
    fn a_short_file_an_oversized_header_a_short_payload_and_overlap_refuse() {
        let dir = scratch("refusals");
        fs::write(dir.join("model.safetensors"), "short").unwrap();
        assert!(matches!(
            count(&dir, false),
            Err(Error::Header(tensorfold_safetensors::Error::BadSafetensors))
        ));
        fs::write(
            dir.join("model.safetensors"),
            (tensorfold_safetensors::safetensors::MAX_HEADER_BYTES + 1).to_le_bytes(),
        )
        .unwrap();
        assert!(matches!(
            count(&dir, false),
            Err(Error::Header(tensorfold_safetensors::Error::BadSafetensors))
        ));
        image(
            &dir,
            "model.safetensors",
            r#"{"x":{"dtype":"U8","shape":[9],"data_offsets":[0,9]}}"#,
            8,
        );
        assert!(matches!(
            count(&dir, false),
            Err(Error::Header(tensorfold_safetensors::Error::BadSafetensors))
        ));
        let overlap = r#"{"x":{"dtype":"U8","shape":[8],"data_offsets":[0,8]},"y":{"dtype":"U8","shape":[8],"data_offsets":[4,12]}}"#;
        image(&dir, "model.safetensors", overlap, 12);
        assert!(matches!(
            count(&dir, false),
            Err(Error::Header(tensorfold_safetensors::Error::OverlappingTensors))
        ));
        fs::remove_dir_all(&dir).unwrap();
    }
}

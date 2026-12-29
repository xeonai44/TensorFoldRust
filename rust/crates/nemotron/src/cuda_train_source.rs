//! Raw backward weights use the same language-model scope as the serving
//! loader.
//!
//! Port of `zig/src/families/nemotron/cuda_train_source.zig` (37 lines),
//! host only: the checkpoint open plus scope assignment and its test.

use std::path::Path;

use tensorfold_core::checkpoint::{Checkpoint, OpenError};

use crate::config::Config;

/// The checkpoint with `c.prefix()` applied as its tensor-name scope
/// (upstream `open`, cuda_train_source.zig:6).
///
/// Labelled adaptation: the allocator and `std.Io` arguments are omitted;
/// `core.Checkpoint.openModel` maps to [`Checkpoint::open_prefixes`] with an
/// empty prefix list so index bindings are validated exactly as upstream's
/// `openModelPrefixes`.
///
/// # Errors
/// [`OpenError`] when the checkpoint cannot be opened.
pub fn open(dir: &Path, c: &Config) -> Result<Checkpoint, OpenError> {
    let mut ck = Checkpoint::open_prefixes(dir, &[])?;
    ck.scope = c.prefix().to_owned();
    Ok(ck)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::safetensors::DType;
    use tensorfold_core::shard_edit::{self, New};

    fn temp_dir() -> std::path::PathBuf {
        let base = std::env::temp_dir();
        let unique = format!(
            "tf-train-source-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = base.join(unique);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn bf16_bytes(words: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 2);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Mirrors `cuda_train_source.zig:12` test "Omni learner: raw weights
    /// select the wrapped language model, leaving other tensors alone".
    #[test]
    fn omni_learner_raw_weights_select_the_wrapped_language_model_leaving_other_tensors_alone() {
        let dir = temp_dir();
        let path = dir.join("model.safetensors");
        let lm = bf16_bytes(&[0x3f80, 0x4000]);
        let other = bf16_bytes(&[0x4040, 0x4080]);
        let name = "backbone.layers.0.mixer.shared_experts.up_proj.weight";
        let wrapped = format!("language_model.{name}");
        shard_edit::create(
            &path,
            &[("format", "mlx")],
            &[
                New {
                    name: &wrapped,
                    dtype: DType::BF16,
                    shape: &[1, 2],
                    bytes: &lm,
                },
                New {
                    name,
                    dtype: DType::BF16,
                    shape: &[1, 2],
                    bytes: &other,
                },
                New {
                    name: "vision_model.weight",
                    dtype: DType::BF16,
                    shape: &[1, 2],
                    bytes: &other,
                },
            ],
        )
        .unwrap();
        for omni in [false, true] {
            let mut c = Config::new_for_tests();
            c.omni = omni;
            let ck = open(&dir, &c).unwrap();
            let got = ck.expect(name, DType::BF16, &[1, 2]).unwrap();
            assert_eq!(
                got.data,
                if omni { lm.as_slice() } else { other.as_slice() }
            );
            assert_eq!(1, ck.used_count());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

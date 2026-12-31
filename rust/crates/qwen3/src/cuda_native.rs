//! Host facts of the Qwen3 dense checkpoints on the native CUDA server: the
//! registry declaration constants and the reranker label vocabulary gate.
//!
//! Port of the host parts of `zig/src/families/qwen3/cuda/native.zig`
//! (constants `:15-23`, `labelOutside` `:115`; inline walk `:119`). The
//! `openEngine` path (driver probe, budget/window fit, head rows, lane host)
//! needs a CUDA driver, checkpoint mapping and the lanes host and is not part
//! of this slice.

/// The registry entry: `native/cuda.zig` opens `qwen3` checkpoints through it.
///
/// Upstream: `cuda/native.zig:15  pub const model_type`.
pub const MODEL_TYPE: &str = "qwen3";
/// Upstream: `cuda/native.zig:16  pub const formats`.
pub const FORMATS: [&str; 1] = ["bf16"];
/// The window when neither --context nor the checkpoint's config names one
/// (the Qwen3 8B serving default).
///
/// Upstream: `cuda/native.zig:18  pub const default_context`.
pub const DEFAULT_CONTEXT: i64 = 32_768;
/// A prompt-only engine writes no reply text, so no reasoning block
/// (`Info.reasoning`).
///
/// Upstream: `cuda/native.zig:20  pub const reasoning`.
pub const REASONING: bool = false;
/// Upstream: `cuda/native.zig:21  pub const drafter_refusal`.
pub const DRAFTER_REFUSAL: &str =
    "--drafter: Qwen3 dense checkpoints have no drafts to train; serve without --drafter";
/// Upstream: `cuda/native.zig:22  pub const record_refusal`.
pub const RECORD_REFUSAL: &str = "--record: qwen3 checkpoints give no rows to record on CUDA yet";

/// A reranker's two label token ids (`api.Rerank`).
///
/// Upstream: `engine_api.zig  pub const Rerank`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rerank {
    pub yes: u32,
    pub no: u32,
}

/// Whether a reranker's yes or no token is past the vocabulary's rows: its
/// head row would not exist.
///
/// Upstream: `cuda/native.zig:115  fn labelOutside`.
#[must_use]
pub fn label_outside(l: Rerank, vocab: usize) -> bool {
    l.yes as usize >= vocab || l.no as usize >= vocab
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda/native.zig:119` — a reranker's labels must both be rows of
    /// the vocabulary.
    #[test]
    fn a_rerankers_labels_must_both_be_rows_of_the_vocabulary() {
        assert!(!label_outside(
            Rerank {
                yes: 9693,
                no: 2152
            },
            151669
        ));
        assert!(!label_outside(Rerank { yes: 0, no: 2 }, 3));
        assert!(label_outside(Rerank { yes: 3, no: 0 }, 3));
        assert!(label_outside(Rerank { yes: 0, no: 3 }, 3));
        assert_eq!(MODEL_TYPE, "qwen3");
        assert_eq!(FORMATS, ["bf16"]);
        assert_eq!(DEFAULT_CONTEXT, 32_768);
        const {
            assert!(!REASONING);
            assert!(DRAFTER_REFUSAL.as_bytes()[0] == b'-');
            assert!(RECORD_REFUSAL.as_bytes()[0] == b'-');
        }
    }
}

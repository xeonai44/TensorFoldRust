//! Spark2.5 (MLX affine text) behind the native CUDA registry: plain and
//! copy-drafted decoding, prompt reuse.
//!
//! Port of the host-testable constants and refusal wording of
//! `zig/src/families/spark25/native.zig` (223 lines; CUDA loading and kernel
//! setup are skipped) and its host test (`native.zig:218`).

use crate::backend::MAX_WINDOW;
use crate::forward::{PROMPT_ROWS, ROUND_ROWS};

pub const MODEL_TYPE: &str = "spark2_5";
pub const FORMATS: [&str; 6] = [
    "mlx-q2g64",
    "mlx-q3g64",
    "mlx-q4g64",
    "mlx-q5g64",
    "mlx-q6g64",
    "mlx-q8g64",
];
pub const DEFAULT_CONTEXT: i64 = 32768;
pub const MAX_SEGMENTS: u32 = 1;
pub const PROMPT_ROWS_NATIVE: u32 = PROMPT_ROWS as u32;
pub const SNAP_LOOKAHEAD: u32 = 0;
pub const EXPLAINS_OPEN: bool = true;
/// A request's last verify window: its pages hold that many rows past its
/// prompt and reply.
pub const WINDOW_ROWS: u32 = MAX_WINDOW as u32;

/// The server's explanation of a refusal from this family, or `None` when the
/// error is not one of its own.
///
/// Upstream: `native.zig:192  pub fn explain`.
#[must_use]
pub fn explain(err: &str) -> Option<String> {
    let text = match err {
        "PastContext" => {
            "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens"
        }
        "NoFreeSlot" => "every stream's caches are in use: retry once another request ends",
        "NoDraftHead" => "Spark2.5 on CUDA has no draft head: it drafts from the prompt's own text",
        "SparkTextOnly" => "Spark2.5 is a text model: this request has images",
        "StructuresUnsupported" => "structured output is not built for Spark2.5 on CUDA yet",
        "NonFiniteLogits" => {
            "the model's logits went non-finite at this row: the request is stopped rather than answered from them"
        }
        "CapturedKernels" => {
            "Spark2.5 runs on the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS"
        }
        "UnsupportedSparkQuantization" => {
            "Spark2.5 on CUDA reads MLX affine checkpoints, one width (2-6 or 8 bits) in groups of 64: convert the bf16 release with tools/zig/spark25_convert.py (the Metal engine serves it as published)"
        }
        "UnsupportedSparkGeometry" | "UnsupportedSparkRotary" => {
            "this spark2_5 checkpoint's geometry is not the 4B's this engine serves"
        }
        "ParallelPastRound" => {
            return Some(format!(
                "--parallel: Spark2.5 on CUDA holds at most {ROUND_ROWS} streams (a round's rows): serve --parallel {ROUND_ROWS} or fewer, or auto"
            ));
        }
        "ParallelPastMemory" => {
            "--parallel: the CUDA memory budget fits fewer Spark2.5 streams than asked (each stream's caches are allocated at load): lower --parallel or --context, serve --parallel auto, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB"
        }
        "NoStreamFits" => {
            "the CUDA memory budget fits no Spark2.5 stream after the weights: lower --context, free device memory, or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB"
        }
        _ => return None,
    };
    Some(text.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_refusal_of_its_own_is_worded_the_rest_left_to_the_server() {
        // Mirrors native.zig:218.
        for e in [
            "PastContext",
            "NoFreeSlot",
            "NoDraftHead",
            "SparkTextOnly",
            "StructuresUnsupported",
            "NonFiniteLogits",
            "CapturedKernels",
            "UnsupportedSparkQuantization",
            "ParallelPastRound",
            "ParallelPastMemory",
            "NoStreamFits",
        ] {
            assert!(explain(e).is_some(), "{e}");
        }
        assert!(explain("OutOfMemory").is_none());
    }
}

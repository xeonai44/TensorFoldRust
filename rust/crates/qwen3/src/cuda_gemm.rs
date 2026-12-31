//! Host pieces of the Qwen3 CUDA cuBLASLt projections: plan cache keys,
//! reference rows, workspace budget and the one-K-order algorithm rule.
//!
//! Port of the host parts of `zig/src/families/qwen3/cuda/gemm.zig`
//! (`reference_rows` `:11`, `workspace_bytes` `:14`, `Config` `:17`, `key`
//! `:20`, `columns` `:25`, `oneOrder` `:30`). `config`/`Gemms` need the
//! cuBLASLt library handle and are not part of this slice.

/// Rows the algorithm is asked at: a prompt pass's rows, past the point where
/// any Qwen3 (n, k) needs to split K.
///
/// Upstream: `cuda/gemm.zig:11  pub const reference_rows`.
pub const REFERENCE_ROWS: usize = 4096;

/// Workspace bytes a plan may ask for, the budget `vit.Gemms` gives its own
/// algorithms.
///
/// Upstream: `cuda/gemm.zig:14  pub const workspace_bytes`.
pub const WORKSPACE_BYTES: usize = 32 << 20;

/// An algorithm's split-K factor and its reduction scheme.
///
/// Upstream: `cuda/gemm.zig:17  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub splitk: i32,
    pub scheme: i32,
}

/// The plan cache's key: an (n, k) alone, the row count set per call.
///
/// Upstream: `cuda/gemm.zig:20  pub fn key`.
#[must_use]
pub fn key(n: usize, k: usize) -> [u64; 2] {
    [n as u64, k as u64]
}

/// A layout's column count as cuBLASLt reads it: CUBLASLT_MATRIX_LAYOUT_COLS
/// is a uint64_t.
///
/// Upstream: `cuda/gemm.zig:25  pub fn columns`.
#[must_use]
pub fn columns(rows: usize) -> u64 {
    rows as u64
}

/// Whether an algorithm keeps a row's K sums in one order: split-K 1, no
/// reduction scheme; null claims nothing.
///
/// Upstream: `cuda/gemm.zig:30  pub fn oneOrder`.
#[must_use]
pub fn one_order(x: Config) -> bool {
    x.splitk <= 1 && x.scheme == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda/gemm.zig:149` — an algorithm keeps one K order unless it
    /// splits K or reduces partials.
    #[test]
    fn an_algorithm_keeps_one_k_order_unless_it_splits_k_or_reduces_partials() {
        assert!(one_order(Config {
            splitk: 1,
            scheme: 0
        }));
        assert!(!one_order(Config {
            splitk: 4,
            scheme: 0
        }));
        assert!(!one_order(Config {
            splitk: 1,
            scheme: 3
        }));
        assert!(!one_order(Config {
            splitk: 2,
            scheme: 2
        }));
        assert_eq!(key(12288, 4096), [12288, 4096]);
        assert_eq!(columns(4096), 4096);
        assert_eq!(REFERENCE_ROWS, 4096);
        assert_eq!(WORKSPACE_BYTES, 32 << 20);
    }
}

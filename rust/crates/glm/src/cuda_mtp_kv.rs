//! GLM's MTP draft KV capacity, from the CUDA latent cache's loaded
//! dimensions.
//!
//! Port of `zig/src/families/glm/cuda_mtp_kv.zig` (9 lines): `mtpKv` returns
//! the lanes `DraftKv` record (`bytes`, `dtype`, `scope = stream_limit`).
//! Upstream carries no inline test; a port-added walk pins the BF16/FP8
//! shapes and the latent width refusal.

use tensorfold_lanes::config::{DraftKv, KvDtype, KvScope};

/// `mtpKv` over `cuda_latent.cacheBytes(capacity, width, kv8)` (`cuda_mtp_kv.zig:3
/// pub fn mtpKv`).
///
/// # Panics
/// Where upstream's `catch unreachable` traps: an FP8 cache wider than the
/// 512-wide latent row, or a byte overflow.
#[must_use]
pub fn mtp_kv(capacity: usize, width: usize, kv8: bool) -> DraftKv {
    let bytes =
        crate::cuda_latent::cache_bytes(capacity, width, kv8).expect("mtpKv latent cache bytes");
    DraftKv {
        bytes: bytes as u64,
        dtype: if kv8 { KvDtype::Fp8 } else { KvDtype::Bf16 },
        scope: KvScope::StreamLimit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: BF16 and FP8 capacity bytes, dtype and stream-limit scope.
    #[test]
    fn mtp_kv_reports_bf16_and_fp8_capacity_with_stream_limit_scope() {
        assert_eq!(
            DraftKv {
                bytes: 1024,
                dtype: KvDtype::Bf16,
                scope: KvScope::StreamLimit,
            },
            mtp_kv(1, 512, false)
        );
        assert_eq!(
            DraftKv {
                bytes: 516,
                dtype: KvDtype::Fp8,
                scope: KvScope::StreamLimit,
            },
            mtp_kv(1, 512, true)
        );
        assert_eq!(516 * 4096, mtp_kv(4096, 512, true).bytes);
    }

    #[test]
    #[should_panic(expected = "mtpKv latent cache bytes")]
    fn mtp_kv_fp8_refuses_a_non_512_width() {
        let _ = mtp_kv(1, 256, true);
    }

    #[test]
    #[should_panic(expected = "mtpKv latent cache bytes")]
    fn mtp_kv_refuses_overflowing_capacity() {
        let _ = mtp_kv(usize::MAX, 512, true);
    }
}

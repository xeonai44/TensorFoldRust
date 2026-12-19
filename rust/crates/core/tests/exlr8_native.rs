//! Native expert values are checked in HF orientation for gate/up and down at
//! small and Qwen4 hidden widths.
//!
//! Port of `zig/src/core/exlr8_native_test.zig` (98 lines), the half walk:
//! the two native-store walks wait on the GPU host dense kernel
//! (`tf_exlr8_v4_host_dense`, unported).

use tensorfold_core::exlr8_codebooks::Codebook;
use tensorfold_core::exlr8_experts::{Half, Proj};
use tensorfold_core::xxhash64;

/// The fp16 bits of the f16 values.
fn f16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Upstream: `exlr8_native_test.zig:50  test "EXLR8 half: dynamic hidden
/// width and mixed codebook id participate in its exact checksum"`.
#[test]
fn dynamic_hidden_width_and_mixed_codebook_id_participate_in_the_exact_checksum() {
    let bytes = [3u8; 16 * 16 * 16];
    let channels = [0x3C00u16; 128];
    let blocks = [0x3C00u16; 16];
    let signs = [1i8; 2048];
    let mut hash = xxhash64::Hasher::init(0);
    hash.update(&bytes);
    hash.update(&f16_bytes(&channels));
    hash.update(&f16_bytes(&blocks));
    hash.update(&[1]);
    let h = Half {
        k: 1,
        half_width: 3,
        book: Codebook::Pmul1xF16,
        dims: 2048,
        codebook_id: Some(1),
        proj: Proj::Gate,
        trellis: &bytes,
        chan: &channels,
        block: &blocks,
        signs: &signs,
        checksum: hash.final_(),
        base_verified: false,
    };
    assert_eq!(h.rows(), 2048);
    assert_eq!(h.cols(), 128);
    assert_eq!(h.spec().unwrap().halves, 3);
    assert!(h.verify());
    let mut wrong = h.clone();
    wrong.codebook_id = Some(0);
    assert!(!wrong.verify());
}

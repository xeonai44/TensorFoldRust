//! Exhaustive oracle walks for TFQ3's shared arithmetic.
//!
//! Mirrors the four walks of `zig/src/core/tfq3_arith_test.zig` (`:45`,
//! `:63`, `:72`, `:82`), keeping upstream's pre-consolidation copies of
//! the arithmetic as inline oracles. `tfq3_format.rs` pins the selected
//! edge values; this module walks the full dims/widths and span product.

use crate::tfq3_format::{self as f, Span};

fn main_mat_words(r: usize, c: usize, bits: usize) -> Option<usize> {
    let rc = r.checked_mul(c)?;
    rc.checked_mul(bits).map(|all| all / 32)
}

fn main_valid_bits(bits: u32) -> bool {
    bits == 3 || bits == 4 || bits == 5
}

fn main_flash_next_overlap(head: usize, all: &[Span]) -> bool {
    for (i, a) in all.iter().enumerate() {
        if a.len > 0 && a.off < head {
            return true;
        }
        for b in &all[i + 1..] {
            if a.len > 0 && b.len > 0 && a.off < b.off + b.len && b.off < a.off + a.len {
                return true;
            }
        }
    }
    false
}

fn main_glm_overlap(head: usize, spans: &[Span]) -> bool {
    for (i, a) in spans.iter().enumerate() {
        if a.len > 0 && a.off < head {
            return true;
        }
        for b in &spans[i + 1..] {
            if a.len == 0 || b.len == 0 {
                continue;
            }
            if a.off < b.off + b.len && b.off < a.off + a.len {
                return true;
            }
        }
    }
    false
}

fn dims() -> Vec<usize> {
    let mut dims = vec![
        0,
        1,
        2,
        15,
        16,
        17,
        31,
        32,
        33,
        127,
        128,
        129,
        640,
        2048,
        2560,
        4096,
        u16::MAX as usize,
        u32::MAX as usize - 1,
        u32::MAX as usize,
    ];
    if cfg!(target_pointer_width = "64") {
        dims.push(1usize << 32);
        dims.push(1usize << 33);
    }
    dims.extend([
        usize::MAX / 32,
        usize::MAX / 5,
        usize::MAX / 4,
        usize::MAX / 3,
        usize::MAX / 2,
        usize::MAX - 1,
        usize::MAX,
    ]);
    dims
}

/// Upstream: `tfq3_arith_test.zig:45  test "TFQ3 arithmetic: matWords
/// equals main's checked body on every edge, null exactly where main
/// refused"`.
#[test]
fn mat_words_equals_mains_checked_body_on_every_edge() {
    let dims = dims();
    let widths = [
        0usize,
        1,
        2,
        3,
        4,
        5,
        6,
        8,
        16,
        32,
        u32::MAX as usize,
        usize::MAX,
    ];
    for &r in &dims {
        for &c in &dims {
            for &bits in &widths {
                let got = f::checked_mat_words(r, c, bits);
                assert_eq!(main_mat_words(r, c, bits), got);
            }
        }
    }
    assert_eq!(Some(204_800), f::checked_mat_words(640, 2560, 4));
    assert_eq!(Some(256_000), f::checked_mat_words(2560, 640, 5));
    assert_eq!(Some(786_432), f::checked_mat_words(2048, 4096, 3));
    assert_eq!(Some(0), f::checked_mat_words(1, 7, 4));
    assert_eq!(Some(1), f::checked_mat_words(1, 8, 4));
    assert_eq!(Some(274), f::checked_mat_words(17, 129, 4));
    let half = 1usize << (usize::BITS / 2 + 1);
    assert_eq!(None, f::checked_mat_words(half, half, 0));
    let quarter = 1usize << (usize::BITS - 2);
    assert_eq!(None, f::checked_mat_words(quarter, 1, 4));
    assert_eq!(
        Some(usize::MAX / 32),
        f::checked_mat_words(usize::MAX, 1, 1)
    );
}

/// Upstream: `tfq3_arith_test.zig:63  test "TFQ3 arithmetic: validBits is
/// CUDA's 3/4/5 and Flash Next's 3..5 range on every u32 edge"`.
#[test]
fn valid_bits_is_cudas_range_and_flash_nexts_range_on_every_u32_edge() {
    for bits in 0..70u32 {
        assert_eq!(main_valid_bits(bits), f::valid_bits(bits));
        assert_eq!((3..=5).contains(&bits), f::valid_bits(bits));
    }
    for b in [1u32 << 31, u32::MAX - 1, u32::MAX] {
        assert!(!f::valid_bits(b));
    }
}

/// Upstream: `tfq3_arith_test.zig:72  test "TFQ3 arithmetic: uint4Misaligned
/// is every copy's 4-bit, off-a-uint4 test, and nothing else"`.
#[test]
fn uint4_misaligned_is_the_4_bit_off_a_uint4_test_and_nothing_else() {
    let offs = [
        0u64,
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        12,
        15,
        16,
        17,
        204_800,
        204_801,
        u64::from(u32::MAX),
        1 << 32,
        u64::MAX - 3,
        u64::MAX - 1,
        u64::MAX,
    ];
    for bits in 0..9u32 {
        for &o in &offs {
            assert_eq!(bits == 4 && o % 4 != 0, f::uint4_misaligned(bits, o));
        }
    }
    assert!(f::uint4_misaligned(4, u64::MAX));
    assert!(!f::uint4_misaligned(4, u64::MAX - 3));
    assert!(!f::uint4_misaligned(5, 1));
    assert!(!f::uint4_misaligned(u32::MAX, 1));
}

/// Upstream: `tfq3_arith_test.zig:82  test "TFQ3 arithmetic: overlaps
/// refuses exactly what main's Flash Next loop and GLM disjoint refused"`.
#[test]
fn overlaps_refuses_exactly_what_mains_flash_next_and_glm_copies_refused() {
    let mut n: usize = 0;
    for head in [0usize, 3] {
        for x in 0..35usize {
            for y in 0..35usize {
                for z in 0..35usize {
                    let all = [
                        Span {
                            off: x / 5,
                            len: x % 5,
                        },
                        Span {
                            off: y / 5,
                            len: y % 5,
                        },
                        Span {
                            off: z / 5,
                            len: z % 5,
                        },
                    ];
                    let want = main_flash_next_overlap(head, &all);
                    assert_eq!(want, main_glm_overlap(head, &all));
                    assert_eq!(want, f::overlaps(head, &all));
                    n += usize::from(want);
                }
            }
        }
    }
    assert!(n > 0 && n < 2 * 35 * 35 * 35);
    let s = |off: usize, len: usize| Span { off, len };
    assert!(!f::overlaps(
        144,
        &[s(16_384, 32_768), s(49_152, 16), s(65_536, 1)]
    ));
    assert!(!f::overlaps(144, &[s(144, 10), s(154, 10), s(164, 10)]));
    assert!(!f::overlaps(144, &[s(400, 10), s(300, 10), s(200, 10)]));
    assert!(!f::overlaps(144, &[s(0, 0), s(200, 0), s(200, 0)]));
    assert!(f::overlaps(144, &[s(143, 1), s(200, 10), s(300, 10)]));
    assert!(f::overlaps(144, &[s(200, 10), s(300, 10), s(209, 1)]));
    assert!(f::overlaps(144, &[s(200, 100), s(250, 1), s(400, 1)]));
    assert!(!f::overlaps(0, &[]));
}

//! fp64 receipt helpers for `eh_proj`: no worse than the row kernel, worst
//! column + aggregate; decode and prompt shapes separate.
//!
//! Port of the host-testable part of `zig/src/families/glm/eh_check.zig`
//! (248 lines): the two pure helpers' tests. The first upstream test
//! (`eh_proj on the tensor units`) launches Metal pipelines (`glm_rows_bf16`
//! and `glm_rows_bf16_nax`) and is therefore a documented gap here; its
//! host-side math (`point_ok`, `sampled_rows`, `limit`, `few`, `acc_floor`)
//! is ported so the check can run once a backend seam exists.

use tensorfold_core::bf16_round;

/// Upstream: `eh_check.zig:15  const n`.
pub const N: usize = 4096;
/// Upstream: `eh_check.zig:16  const k`.
pub const K: usize = 8192;
/// Upstream: `eh_check.zig:17  const max_rows`.
pub const MAX_ROWS: usize = 8192;
/// Upstream: `eh_check.zig:18  const col_step`.
pub const COL_STEP: usize = 16;
/// attn_check's pair bar, and the ~2-step fp64 sanity bound.
pub const FEW: f64 = 2.0;
/// An fp32 reduction of this k can move a small column by more than one bf16 step.
pub const ACC_FLOOR: f64 = 0.1;

/// fp32 to bf16 bits, round to nearest even (`eh_check.zig:25`).
#[must_use]
pub fn bf16(v: f32) -> u16 {
    bf16_round::bits(v)
}

/// bf16 bits to fp32 (`eh_check.zig:27  fn f32of`).
#[must_use]
pub fn f32_of(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// The per-point error bar (`eh_check.zig:31  fn limit`).
#[must_use]
pub fn limit(scale: f64) -> f64 {
    (FEW * scale / 128.0).max(ACC_FLOOR)
}

/// At the cast floor the pair may differ a few bf16 steps; otherwise nax
/// must not exceed the row kernel (`eh_check.zig:34  fn pointOk`).
#[must_use]
pub fn point_ok(es: f64, en: f64, pair_abs: f64, scale: f64) -> bool {
    let step = scale / 128.0;
    if es > limit(scale) || en > limit(scale) {
        return false;
    }
    if es <= step.max(ACC_FLOOR) {
        return pair_abs <= limit(scale);
    }
    en <= es
}

/// Add row `r` to `list` when new and inside `rows` (`eh_check.zig:41  fn addRow`).
pub fn add_row(list: &mut [usize; 36], len: usize, r: usize, rows: usize) -> usize {
    if r >= rows {
        return len;
    }
    for &e in &list[..len] {
        if e == r {
            return len;
        }
    }
    list[len] = r;
    len + 1
}

/// 32 rows across the shape plus the 4 corner rows (`eh_check.zig:48  fn sampledRows`).
pub fn sampled_rows(rows: usize, list: &mut [usize; 36]) -> usize {
    let mut len = 0usize;
    let take = rows.min(32);
    if take <= 1 {
        len = add_row(list, len, 0, rows);
    } else {
        let span = rows - 1;
        for i in 0..take {
            len = add_row(list, len, i * span / (take - 1), rows);
        }
    }
    len = add_row(list, len, 0, rows);
    if rows >= 2 {
        len = add_row(list, len, 1, rows);
    }
    if rows >= 3 {
        len = add_row(list, len, rows - 2, rows);
    }
    if rows >= 1 {
        len = add_row(list, len, rows - 1, rows);
    }
    len
}

/// The fp64 reference dot product of one row of `x` and one row of `w`
/// (`eh_check.zig:57  fn dot`), over bf16 bits.
#[must_use]
pub fn dot(x: &[u16], w: &[u16], r: usize, j: usize) -> f64 {
    let xr = &x[r * K..][..K];
    let wr = &w[j * K..][..K];
    let mut s = 0.0f64;
    for (&a, &b) in xr.iter().zip(wr) {
        s += f64::from(f32_of(a)) * f64::from(f32_of(b));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eh_projs_bf16_is_cores_bits_0xffffffff_gives_a_nan_other_words_the_plain_copy_bits() {
        // upstream eh_check.zig:237
        assert!(f32_of(bf16(f32::from_bits(0xffff_ffff))).is_nan());
        // a deterministic xorshift stands in for Zig's DefaultPrng(1863) over
        // the same 2^19 iterations; the oracle is the plain + copy spelling.
        let lo = [0x7fffu32, 0x8000, 0x8001, 0xffff];
        let mut state: u32 = 1863;
        for i in 0..(1usize << 19) {
            let w: u32 = if i < (1 << 18) {
                ((i as u32) >> 2) << 16 | lo[i & 3]
            } else {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state
            };
            let v = f32::from_bits(w);
            if v.is_nan() {
                assert!(f32_of(bf16(v)).is_nan());
            } else {
                assert_eq!(
                    ((w.wrapping_add(0x7fff).wrapping_add((w >> 16) & 1)) >> 16) as u16,
                    bf16(v),
                    "{w:#010x}"
                );
            }
        }
    }

    /// The host-side helpers the Metal check uses stay pinned.
    #[test]
    fn eh_check_host_helpers_the_sampled_rows_and_pair_bar() {
        // port-added: pins the pure helpers around the GPU-only test.
        let mut list = [0usize; 36];
        let n = sampled_rows(1, &mut list);
        assert_eq!(&list[..n], &[0]);
        let n = sampled_rows(8192, &mut list);
        assert_eq!(n, 34);
        assert_eq!(list[0], 0);
        assert!(list[..n].contains(&8190) && list[..n].contains(&8191));
        assert!(point_ok(0.01, 0.02, 0.02, 1.0));
        assert!(!point_ok(0.5, 0.9, 0.9, 10.0));
    }
}

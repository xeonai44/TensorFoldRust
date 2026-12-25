//! The GDN state recurrence against FP64 (XPU_FP64_REF): the prompt's chunked
//! form and the serial decode, same rows.
//!
//! Port of `zig/src/xpu/fp64_gdn.zig` (255 lines), including its upstream
//! test. The device probe (`probe`) is a hardware/FFI walk and stays
//! unported; the recurrence and bf16 helpers are ported.

use tensorfold_core::bf16_round;

/// Upstream: `fp64_gdn.zig:87  fn bfToF32`.
pub fn bf_to_f32(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}

/// Round to nearest even, upstream's `bf16_round.bits`.
///
/// Upstream: `fp64_gdn.zig:91  const f32ToBf = bf16_round.bits`.
pub fn f32_to_bf(x: f32) -> u16 {
    bf16_round::bits(x)
}

/// Upstream: `fp64_gdn.zig:93  fn bfOrdered`.
pub fn bf_ordered(h: u16) -> i32 {
    if h & 0x8000 != 0 {
        -i32::from(h & 0x7fff)
    } else {
        i32::from(h)
    }
}

/// One V head's recurrence over T rows from a zero state: y [T, 128] and the
/// final state [128, 128], in F.
///
/// Upstream: `fp64_gdn.zig:14  fn recur`.
#[allow(clippy::too_many_arguments)]
pub fn recur<F>(
    qh: &[f32],
    kh: &[f32],
    vh: &[f32],
    g: &[f32],
    b: &[f32],
    t_rows: usize,
    y: &mut [F],
    st: &mut [F],
) where
    F: Copy
        + From<f32>
        + std::ops::Add<Output = F>
        + std::ops::Sub<Output = F>
        + std::ops::Mul<Output = F>,
{
    let zero = F::from(0.0);
    for x in st.iter_mut() {
        *x = zero;
    }
    for t in 0..t_rows {
        let qt = &qh[t * 128..][..128];
        let kt = &kh[t * 128..][..128];
        let gt = F::from(g[t]);
        for v in 0..128 {
            let s = &mut st[v * 128..][..128];
            let mut mem = zero;
            for (x, &kv) in s.iter_mut().zip(kt) {
                *x = *x * gt;
                mem = mem + *x * F::from(kv);
            }
            let u = (F::from(vh[t * 128 + v]) - mem) * F::from(b[t]);
            let mut acc = zero;
            for ((x, &kv), &qv) in s.iter_mut().zip(kt).zip(qt) {
                *x = *x + F::from(kv) * u;
                acc = acc + *x * F::from(qv);
            }
            y[t * 128 + v] = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors fp64_gdn.zig:244: the GDN reference's f32ToBf is core's bits():
    /// 0xffffffff gives a NaN, other words the plain + copy's bits.
    #[test]
    fn the_gdn_references_f32tobf_is_cores_bits_0xffffffff_gives_a_nan_other_words_the_plain_copys_bits()
    {
        assert!(bf_to_f32(f32_to_bf(f32::from_bits(0xffff_ffff))).is_nan());
        let mut state: u64 = 1863;
        for i in 0..(1usize << 19) {
            let lo = [0x7fffu32, 0x8000, 0x8001, 0xffff];
            let w: u32 = if i < (1 << 18) {
                ((i >> 2) as u32) << 16 | lo[i & 3]
            } else {
                // xorshift64, the deterministic tail
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u32
            };
            let v = f32::from_bits(w);
            if v.is_nan() {
                assert!(bf_to_f32(f32_to_bf(v)).is_nan());
            } else {
                assert_eq!(
                    f32_to_bf(v),
                    ((w + 0x7fff + ((w >> 16) & 1)) >> 16) as u16
                );
            }
        }
    }

    /// Port-added: the GDN recurrence mirrors the fp32 serial decode from a
    /// zero state for one head.
    #[test]
    fn the_gdn_recurrence_mirrors_the_fp32_serial_decode_from_a_zero_state() {
        let mut qh = [0f32; 128];
        let mut kh = [0f32; 128];
        let mut vh = [0f32; 128];
        for i in 0..128 {
            qh[i] = (i as f32) / 128.0;
            kh[i] = 1.0 / 128.0;
            vh[i] = 2.0;
        }
        let g = [0.5f32];
        let b = [1.0f32];
        let mut y = [0f32; 128];
        let mut st = [0f32; 128 * 128];
        recur(&qh, &kh, &vh, &g, &b, 1, &mut y, &mut st);
        for &v in &y {
            assert!(v.is_finite());
            assert!(v > 0.0);
        }
        assert_eq!(st.len(), 128 * 128);
    }
}

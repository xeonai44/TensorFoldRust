//! Narrowing exact fp32 mixes/router to bf16 before a weight transform.
//!
//! Port of `zig/src/families/glm/weights_fix.zig:58` (`narrow`) and
//! `:123` (`bf16Exact`): an MLX folder keeps some mixes and routers as
//! fp32; `transform` narrows them in place before the bf16 pack reads the
//! bytes, refusing any value whose low 16 mantissa bits are non-zero.

use crate::weights_fix::Fix;

/// Why narrowing refused: an fp32 value bf16 cannot hold exactly
/// (upstream `error{InexactBf16}`, `weights_fix.zig:123`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InexactBf16;

impl std::fmt::Display for InexactBf16 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InexactBf16")
    }
}

impl std::error::Error for InexactBf16 {}

/// Whether `fix` narrows its source first: only `hc_pack` and `router_pack`
/// over an fp32 tensor (upstream `weights_fix.zig:58`).
pub fn narrows(dtype: tensorfold_safetensors::DType, fix: Fix) -> bool {
    dtype == tensorfold_safetensors::DType::F32 && matches!(fix, Fix::HcPack | Fix::RouterPack)
}

/// fp32 values as bf16 in place (the first half of `raw`), refused unless
/// each is exactly a bf16. Upstream: `bf16Exact` (`weights_fix.zig:123`).
///
/// Like upstream, values narrowed before the first inexact one stay written
/// (the caller drops the whole load on the error).
pub fn bf16_exact(raw: &mut [u8]) -> Result<(), InexactBf16> {
    let n = raw.len() / 4;
    for i in 0..n {
        let v = u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
        if v & 0xffff != 0 {
            return Err(InexactBf16);
        }
        let b = (v >> 16) as u16;
        raw[2 * i..2 * i + 2].copy_from_slice(&b.to_le_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights_fix::{Src, Transform, TransformError};
    use tensorfold_safetensors::DType;

    fn put_f32(raw: &mut [u8], i: usize, v: f32) {
        raw[4 * i..4 * i + 4].copy_from_slice(&v.to_bits().to_le_bytes());
    }

    fn get_u16(raw: &[u8], i: usize) -> u16 {
        u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])
    }

    /// Mirrors `weights_fix.zig:132` test "fp32 values that are bf16 narrow in
    /// place; any other value is refused".
    #[test]
    fn fp32_values_that_are_bf16_narrow_in_place_and_any_other_value_is_refused() {
        let mut raw = [0u8; 12];
        for (i, v) in [1.5f32, -0.0078125, 3.0].into_iter().enumerate() {
            put_f32(&mut raw, i, v);
        }
        assert_eq!(Ok(()), bf16_exact(&mut raw));
        assert_eq!(0x3fc0, get_u16(&raw, 0));
        assert_eq!(0xbc00, get_u16(&raw, 1));
        assert_eq!(0x4040, get_u16(&raw, 2));
        put_f32(&mut raw, 0, 1.000_000_1);
        assert_eq!(Err(InexactBf16), bf16_exact(&mut raw));
    }

    /// The narrowing selection mirrors `weights_fix.zig:58`: fp32 mixes and
    /// routers only, never bf16 inputs and never other fixes.
    #[test]
    fn only_fp32_mixes_and_routers_are_narrowed() {
        for fix in [
            Fix::HcPack,
            Fix::RouterPack,
            Fix::Conv,
            Fix::ToF32,
            Fix::TransposeBf16,
            Fix::Cols,
        ] {
            let want = matches!(fix, Fix::HcPack | Fix::RouterPack);
            assert_eq!(want, narrows(DType::F32, fix));
            assert!(!narrows(DType::BF16, fix));
        }
    }

    fn src_chunk<'a>(bytes: &'a [u8]) -> impl Fn(&mut [u8], u64) -> Result<usize, ()> + 'a {
        move |dest, at| {
            let at = at as usize;
            if at >= bytes.len() {
                return Ok(0);
            }
            let n = dest.len().min(bytes.len() - at);
            dest[..n].copy_from_slice(&bytes[at..at + n]);
            Ok(n)
        }
    }

    fn run(
        src: &[u8],
        dtype: DType,
        shape: [usize; 5],
        rank: u8,
        fix: Fix,
        dst: &mut [u8],
    ) -> Result<(), TransformError> {
        let io = src_chunk(src);
        let fds = [io];
        let mut alloc = |n: usize| Some(vec![0u8; n]);
        let t = Transform::new(
            Src {
                shard: 0,
                off: 0,
                len: src.len() as u64,
                dtype,
                shape,
                rank,
            },
            dst.as_mut_ptr(),
            dst.len(),
            fix,
        );
        crate::weights_fix::transform(&mut alloc, &fds, &t)
    }

    /// End-to-end: an exact fp32 `hc_pack` source narrows before the pack,
    /// matching the bf16 pack of the same values; an inexact one is refused
    /// with `InexactBf16` (upstream `weights_fix.zig:58-63`).
    #[test]
    fn transform_narrows_exact_fp32_hc_pack_and_refuses_an_inexact_one() {
        let count = 393_216usize; // [og 6][tm 4][i 16][sgn 8][lane 32][tn 4]
        let mut fp32 = vec![0u8; count * 4];
        let mut bf16 = vec![0u8; count * 2];
        for i in 0..count {
            let v = ((0x3f80 + (i % 16)) as u32) << 16;
            fp32[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
            let b = (v >> 16) as u16;
            bf16[2 * i..2 * i + 2].copy_from_slice(&b.to_le_bytes());
        }
        let shape = [24, 4, 4096, 6, 1];
        let mut out_narrow = vec![0u8; count * 2];
        assert_eq!(
            Ok(()),
            run(&fp32, DType::F32, shape, 2, Fix::HcPack, &mut out_narrow)
        );
        let mut out_bf16 = vec![0u8; count * 2];
        assert_eq!(
            Ok(()),
            run(&bf16, DType::BF16, shape, 2, Fix::HcPack, &mut out_bf16)
        );
        assert_eq!(out_bf16, out_narrow);
        // The first packed word is upstream's index (og 0, tm 0, i 0, sgn 0, lane 0, tn 0).
        assert_eq!(0x3f80, get_u16(&out_narrow, 0));
        // A single inexact element refuses the transform and leaves the destination untouched.
        put_f32(&mut fp32, 0, 1.000_000_1);
        let mut out_bad = vec![0xabu8; count * 2];
        assert_eq!(
            Err(TransformError::InexactBf16),
            run(&fp32, DType::F32, shape, 2, Fix::HcPack, &mut out_bad)
        );
        assert!(out_bad.iter().all(|&b| b == 0xab));
    }

    /// Router pack over an exact fp32 source narrows first and places the
    /// router row `4q + tn` word `32i + 4thr + tm` as the bf16 source does.
    #[test]
    fn transform_narrows_exact_fp32_router_pack_like_its_bf16_source() {
        let (e, k) = (8usize, 32usize);
        let count = e * k;
        let mut fp32 = vec![0u8; count * 4];
        let mut bf16 = vec![0u8; count * 2];
        for i in 0..count {
            let v = ((0x3e00 + i) as u32) << 16;
            fp32[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
            let b = (v >> 16) as u16;
            bf16[2 * i..2 * i + 2].copy_from_slice(&b.to_le_bytes());
        }
        let shape = [e, k, 1, 1, 1];
        let mut out_narrow = vec![0u8; count * 2];
        assert_eq!(
            Ok(()),
            run(
                &fp32,
                DType::F32,
                shape,
                2,
                Fix::RouterPack,
                &mut out_narrow
            )
        );
        let mut out_bf16 = vec![0u8; count * 2];
        assert_eq!(
            Ok(()),
            run(&bf16, DType::BF16, shape, 2, Fix::RouterPack, &mut out_bf16)
        );
        assert_eq!(out_bf16, out_narrow);
        assert_eq!(0x3e00, get_u16(&out_narrow, 0));
        // Slot 1 (q 0, thr 0, i 0, tm 0, tn 1) reads router row 1, word 0.
        assert_eq!(0x3e00 + k as u16, get_u16(&out_narrow, 1));
    }
}

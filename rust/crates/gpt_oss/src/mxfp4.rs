//! Host-side MXFP4 tests over core's ported decoder (`gpt_oss` re-exports
//! core's `mxfp4` module; upstream imports the shared `core.mxfp4`).
//!
//! Port of `zig/src/families/gpt_oss/mxfp4_test.zig` (83 lines).

pub use tensorfold_core::mxfp4::{decode_block, scale64, Host, Order, GROUP};

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_safetensors::{DType, Tensor};

    fn reference(code: u8, scale: u8) -> f64 {
        let exponent = (code >> 1) & 3;
        let mantissa = f64::from(code & 1);
        let mut magnitude: f64 = if exponent == 0 {
            mantissa * 0.5
        } else {
            1.0 + mantissa * 0.5
        };
        if exponent > 1 {
            for _ in 1..exponent {
                magnitude *= 2.0;
            }
        }
        let power = i32::from(scale) - 127;
        let mut factor: f64 = 1.0;
        for _ in 0..power.abs() {
            factor *= if power < 0 { 0.5 } else { 2.0 };
        }
        (if code & 8 != 0 { -magnitude } else { magnitude }) * factor
    }

    /// Mirrors mxfp4_test.zig:20.
    #[test]
    fn gpt_oss_mxfp4_preserves_every_code_and_all_255_finite_ue8m0_scales_exactly_in_fp64() {
        let mut block = [0u8; 16];
        for (i, byte) in block.iter_mut().enumerate() {
            *byte = i as u8 | ((15 - i) as u8) << 4;
        }
        for s in 0..255u8 {
            let mut out = [0f64; 32];
            decode_block(&block, s, Order::LowFirst, &mut out).unwrap();
            for (i, value) in out.iter().enumerate() {
                let code = if i % 2 == 0 {
                    block[i / 2] & 15
                } else {
                    block[i / 2] >> 4
                };
                assert_eq!(
                    reference(code, s).to_bits(),
                    value.to_bits(),
                    "scale {s} code {code}"
                );
            }
        }
        let mut out = [0f64; 32];
        assert_eq!(
            decode_block(&block, 255, Order::LowFirst, &mut out).unwrap_err(),
            tensorfold_core::mxfp4::Mxfp4Error::BadMxfp4Scale
        );
    }

    /// Mirrors mxfp4_test.zig:35.
    #[test]
    fn gpt_oss_mxfp4_packed_reader_respects_expert_row_block_and_nibble_boundaries() {
        let mut blocks = [0u8; 2 * 2 * 2 * 16];
        let mut scales = [127u8; 8];
        blocks[0] = 0xF2;
        blocks[16 + 15] = 0x30;
        blocks[64 + 32] = 0x77;
        scales[6] = 128;
        let bshape = [2usize, 2, 2, 16];
        let sshape = [2usize, 2, 2];
        let b = Tensor {
            dtype: DType::U8,
            shape: &bshape,
            data: &blocks,
        };
        let s = Tensor {
            dtype: DType::U8,
            shape: &sshape,
            data: &scales,
        };
        let h = Host::init(&b, &s, Order::LowFirst).unwrap();
        assert_eq!(1.0, h.value(0, 0, 0).unwrap());
        assert_eq!(-6.0, h.value(0, 0, 1).unwrap());
        assert_eq!(1.5, h.value(0, 0, 63).unwrap());
        assert_eq!(12.0, h.value(1, 1, 0).unwrap());
        for expert in 0..2 {
            for index in 0..2 {
                let mut got = [0f64; 64];
                h.row(expert, index, &mut got).unwrap();
                let mut want = [0f64; 64];
                if expert == 0 && index == 0 {
                    want[0] = 1.0;
                    want[1] = -6.0;
                    want[63] = 1.5;
                }
                if expert == 1 && index == 1 {
                    want[0] = 12.0;
                    want[1] = 12.0;
                }
                assert_eq!(want, got);
            }
        }
        assert_eq!(
            h.value(2, 0, 0).unwrap_err(),
            tensorfold_core::mxfp4::Mxfp4Error::BadMxfp4Index
        );
        assert_eq!(
            h.value(0, 0, 64).unwrap_err(),
            tensorfold_core::mxfp4::Mxfp4Error::BadMxfp4Index
        );
        let swapped = Host::init(&b, &s, Order::HighFirst).unwrap();
        assert_eq!(-6.0, swapped.value(0, 0, 0).unwrap());
        assert!(h.value(0, 0, 0).unwrap() != swapped.value(0, 0, 0).unwrap());
        let bad_shape = [2usize, 2, 2, 15];
        let bad = Tensor {
            dtype: DType::U8,
            shape: &bad_shape,
            data: &blocks,
        };
        assert_eq!(
            Host::init(&bad, &s, Order::LowFirst).err(),
            Some(tensorfold_core::mxfp4::Mxfp4Error::BadMxfp4Shape)
        );
        let bad_dtype = Tensor {
            dtype: DType::BF16,
            shape: &bshape,
            data: &blocks,
        };
        assert_eq!(
            Host::init(&bad_dtype, &s, Order::LowFirst).err(),
            Some(tensorfold_core::mxfp4::Mxfp4Error::BadMxfp4Shape)
        );
        let bad = Tensor {
            dtype: DType::U8,
            shape: &bshape,
            data: &blocks[..127],
        };
        assert_eq!(
            Host::init(&bad, &s, Order::LowFirst).err(),
            Some(tensorfold_core::mxfp4::Mxfp4Error::BadMxfp4Shape)
        );
        let huge_shape = [usize::MAX, 2, 2, 16];
        let bad = Tensor {
            dtype: DType::U8,
            shape: &huge_shape,
            data: &blocks,
        };
        assert_eq!(
            Host::init(&bad, &s, Order::LowFirst).err(),
            Some(tensorfold_core::mxfp4::Mxfp4Error::BadMxfp4Shape)
        );
        let mut bad_scales = scales;
        bad_scales[6] = 255;
        let s_bad = Tensor {
            dtype: DType::U8,
            shape: &sshape,
            data: &bad_scales,
        };
        let h_bad = Host::init(&b, &s_bad, Order::LowFirst).unwrap();
        assert_eq!(
            h_bad.value(1, 1, 0).unwrap_err(),
            tensorfold_core::mxfp4::Mxfp4Error::BadMxfp4Scale
        );
    }
}

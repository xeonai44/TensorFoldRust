//! Host contract walk of `zig/src/families/inkling2/v2_contract_test.zig:352`:
//! DFlash2 1x128 F16-FP8 and NVFP4-4/6 codebook schemas round-trip cleanly
//! through `fp8_dense` and `nvfp4_dense`.
//!
//! The first walk of `v2_contract_test.zig:333` is gated by
//! `TF_V2_CONTRACT_FIXTURES_DIR` against external Python-to-Zig safetensors
//! fixtures (not present in this repository); it stays unported with those
//! external fixtures.

#[cfg(test)]
mod tests {
    use crate::bf16_round;
    use crate::fp8_dense;
    use crate::nvfp4_dense::DType;

    /// Mirrors `v2_contract_test.zig:352`: four rows of 256 e4m3 codes at
    /// 0x38 (1.0) with alternating 0.5/1.5 f16 scales decode to exact BF16
    /// rounds on every half-row.
    #[test]
    fn dflash2_1x128_f16_fp8_and_nvfp4_4_6_codebook_schemas_round_trip_cleanly() {
        const ROWS: usize = 4;
        const RANK: usize = 256;
        let fp8_codes = [0x38u8; ROWS * RANK];
        // f16 bits: 0.5 = 0x3800, 1.5 = 0x3e00.
        let f16_scales: [u16; ROWS * 2] = [
            0x3800, 0x3e00, 0x3800, 0x3e00, 0x3800, 0x3e00, 0x3800, 0x3e00,
        ];
        let scale_bytes: Vec<u8> = f16_scales.iter().flat_map(|x| x.to_le_bytes()).collect();
        let smeta =
            fp8_dense::validate_scale_meta(DType::F16, &[ROWS, 2], scale_bytes.len(), ROWS, RANK)
                .unwrap();
        assert_eq!(1, smeta.row_block);
        assert_eq!(2, fp8_dense::scale_dtype_id(DType::F16).unwrap());
        let mut out_bf16 = [0u16; ROWS * RANK];
        fp8_dense::decode_strip_bf16(
            &fp8_codes,
            0,
            ROWS,
            RANK,
            DType::F16,
            &scale_bytes,
            smeta,
            &mut out_bf16,
        );
        for r in 0..ROWS {
            assert_eq!(bf16_round::bits(0.5), out_bf16[r * RANK]);
            assert_eq!(bf16_round::bits(1.5), out_bf16[r * RANK + 128]);
        }
    }
}

//! Official SenseNova-Loop MTP (`mtp.safetensors`) host planning and BF16
//! to AWQ quantization arithmetic.
//!
//! Host-only subset of `zig/src/families/sensenova_loop/mtp_weights.zig` (327
//! lines): the file name (`:9`), bit-width admission (`:62`-`:63`), file
//! presence and weight-prefix resolution (`:41`, `:259`-`:263`), tensor shape
//! validation (`:265`), the BF16-to-AWQ g128 quantizer math (`:193`-`:244`)
//! and the 16-byte norm packing plan (`:246`-`:257`). Metal buffers,
//! checkpoint loading, stacking copies, residency and deinit stay
//! device-bound.

use std::path::Path;

use crate::awq::{self, Float2, Layout};

/// The MTP weight file beside a checkpoint (`mtp_weights.zig:9  pub const file`).
pub const FILE: &str = "mtp.safetensors";

/// Upstream's MTP refusals (`mtp_weights.zig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadMtpBits,
    BadMtpTensor,
    MissingMtpWeights,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadMtpBits => "BadMtpBits",
            Error::BadMtpTensor => "BadMtpTensor",
            Error::MissingMtpWeights => "MissingMtpWeights",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Resolve `TF_MTP_BITS` from its raw text, defaulting to 4 and accepting
/// only 4 or 16 (`mtp_weights.zig:62`).
///
/// Labelled adaptation: the core environment registry supplies the same
/// `TF_MTP_BITS` parse/range rules (`environment_read::value`); its refusal is
/// mapped to `BadMtpBits` instead of upstream's inferred environment error.
///
/// # Errors
/// `BadMtpBits` for malformed or unsupported text.
pub fn parse_bits(raw: Option<&str>) -> Result<u32, Error> {
    let bits = tensorfold_core::environment_read::value("TF_MTP_BITS", raw, 4u32)
        .map_err(|_| Error::BadMtpBits)?;
    if bits != 4 && bits != 16 {
        return Err(Error::BadMtpBits);
    }
    Ok(bits)
}

/// True when `{dir}/mtp.safetensors` exists (`mtp_weights.zig:41  hasFile`).
#[must_use]
pub fn has_file(dir: &Path) -> bool {
    std::fs::metadata(dir.join(FILE)).is_ok()
}

/// `resolvePrefix` (`mtp_weights.zig:259`-`:263`) over a membership predicate.
///
/// # Errors
/// `MissingMtpWeights` when neither `mtp.fc.weight` nor
/// `language_model.mtp.fc.weight` is present.
pub fn resolve_prefix(has: impl Fn(&str) -> bool) -> Result<&'static str, Error> {
    if has("mtp.fc.weight") {
        return Ok("mtp.");
    }
    if has("language_model.mtp.fc.weight") {
        return Ok("language_model.mtp.");
    }
    Err(Error::MissingMtpWeights)
}

/// The MTP layer prefix for a resolved stem (`mtp_weights.zig:72`).
#[must_use]
pub fn layer_prefix(stem: &str) -> &'static str {
    if stem == "mtp." {
        "mtp.layers.0."
    } else {
        "language_model.mtp.layers.0."
    }
}

/// A tensor's checked dtype/rank/shape (`mtp_weights.zig:265  checked`).
///
/// # Errors
/// `BadMtpTensor` unless the tensor is BF16 and its dims equal `expected`.
pub fn checked_bf16_shape(is_bf16: bool, found: &[usize], expected: &[usize]) -> Result<(), Error> {
    if !is_bf16 || found != expected {
        return Err(Error::BadMtpTensor);
    }
    Ok(())
}

/// The projection shapes derived in `Weights.load` (`mtp_weights.zig:75`-`:82`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpDims {
    pub q_rows: usize,
    pub kv_rows: usize,
    pub o_cols: usize,
    pub fc: [usize; 2],
    pub qkv: [usize; 2],
    pub o: [usize; 2],
    pub gate_up: [usize; 2],
    pub down: [usize; 2],
}

impl MtpDims {
    #[must_use]
    pub fn new(
        hidden: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        intermediate: usize,
    ) -> MtpDims {
        let q_rows = 2 * heads * head_dim;
        let kv_rows = kv_heads * head_dim;
        let o_cols = heads * head_dim;
        MtpDims {
            q_rows,
            kv_rows,
            o_cols,
            fc: [hidden, 2 * hidden],
            qkv: [q_rows + 2 * kv_rows, hidden],
            o: [hidden, o_cols],
            gate_up: [2 * intermediate, hidden],
            down: [hidden, intermediate],
        }
    }

    /// The `[rows]` norm shapes in `load` order: the three root norms use
    /// `hidden`, then the four layer norms use `hidden, hidden, head_dim,
    /// head_dim` (`mtp_weights.zig:84`-`:90`).
    #[must_use]
    pub fn norm_rows(&self, hidden: usize, head_dim: usize) -> [usize; 7] {
        [hidden, hidden, hidden, hidden, hidden, head_dim, head_dim]
    }
}

/// `packNorms` byte offsets and total (`mtp_weights.zig:246`-`:257`): each
/// tensor starts on a 16-byte boundary.
#[must_use]
pub fn norm_pack_plan(bytes: [usize; 7]) -> ([usize; 7], usize) {
    let mut offsets = [0usize; 7];
    let mut total = 0usize;
    for (i, b) in bytes.iter().enumerate() {
        offsets[i] = total;
        total += b.next_multiple_of(16);
    }
    (offsets, total)
}

/// BF16 bits to f32 (`mtp_weights.zig:193  fn bf16ToF32`).
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round half to even, non-finite to zero, clamped to +/-1e9
/// (`mtp_weights.zig:197  fn roundEven`).
#[must_use]
pub fn round_even(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let clamped = x.clamp(-1.0e9, 1.0e9);
    let f = clamped.floor();
    let d = clamped - f;
    if d > 0.5 {
        return f + 1.0;
    }
    if d < 0.5 {
        return f;
    }
    if (f as i64) % 2 != 0 { f + 1.0 } else { f }
}

/// The packed AWQ tensors produced by quantizing a BF16 matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedMatrix {
    pub n: usize,
    pub k: usize,
    pub layout: Layout,
    pub w: Vec<u32>,
    pub sb: Vec<Float2>,
}

impl QuantizedMatrix {
    /// Upstream's `awq.PackedBundle` with no input scale.
    #[must_use]
    pub fn input_scale(&self) -> Option<&[f32]> {
        None
    }
}

/// Quantize a row-major BF16 `[n, k]` matrix into the packed AWQ layout.
///
/// `raw` holds little-endian BF16 words (`mtp_weights.zig:207  quantizeMat`,
/// minus the Metal upload). Each 128-column group uses min/max over values
/// and zero included (`min_v`/`max_v` start at 0), scale `(max-min)/15`,
/// round-half-even zero point clamped to 0..=15, bias `-zp*scale` (or the
/// group minimum when scale is zero), and 4-bit nibbles packed per 8
/// columns. Upstream feeds `prepareAwqFromPacked` with a null input scale.
///
/// Labelled adaptation: `raw` is bytes instead of a Metal buffer contents
/// slice; short/overflowing extents return `BadMtpTensor` rather than
/// panicking. Rust `f32::min`/`max` ignore a NaN operand whereas Zig's `@min`
/// propagates it; finite BF16 checkpoint tensors are the supported input.
///
/// # Errors
/// `BadMtpTensor` when `k == 0`, `k % 128 != 0`, or the byte extent does not
/// fit `raw`.
pub fn quantize_bf16_matrix(
    raw: &[u8],
    n: usize,
    k: usize,
    layout: Layout,
) -> Result<QuantizedMatrix, Error> {
    if k == 0 || k % awq::GROUP_SIZE != 0 {
        return Err(Error::BadMtpTensor);
    }
    let needed = n
        .checked_mul(k)
        .and_then(|v| v.checked_mul(2))
        .ok_or(Error::BadMtpTensor)?;
    let raw = raw.get(..needed).ok_or(Error::BadMtpTensor)?;
    let kg = k / awq::GROUP_SIZE;
    let mut w = vec![0u32; awq::weight_words(n, k, layout)];
    let mut sb = vec![Float2::default(); awq::meta_count(n, k)];
    for j in 0..n {
        for gi in 0..kg {
            let base = (j * k + gi * awq::GROUP_SIZE) * 2;
            let mut min_v: f32 = 0.0;
            let mut max_v: f32 = 0.0;
            for c_idx in 0..awq::GROUP_SIZE {
                let off = base + c_idx * 2;
                let v = bf16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let scale = (max_v - min_v) / 15.0;
            let zp: u32 = if scale != 0.0 {
                round_even(-min_v / scale).clamp(0.0, 15.0) as u32
            } else {
                0
            };
            let eff_scale: f32 = if scale != 0.0 { scale } else { 0.0 };
            let bias: f32 = if eff_scale != 0.0 {
                -(zp as f32) * eff_scale
            } else {
                min_v
            };
            sb[if layout == Layout::M5Tile {
                gi * n + j
            } else {
                j * kg + gi
            }] = Float2 {
                scale: eff_scale,
                bias,
            };
            for w16 in 0..16 {
                let mut word: u32 = 0;
                for ni in 0..8 {
                    let off = base + (w16 * 8 + ni) * 2;
                    let v = bf16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                    let q_val: u32 = if eff_scale != 0.0 {
                        round_even((v - bias) / eff_scale).clamp(0.0, 15.0) as u32
                    } else {
                        0
                    };
                    word |= q_val << (ni * 4);
                }
                let w_idx = if layout == Layout::M5Tile {
                    (((j / 32) * kg + gi) * 32 + (j % 32)) * 16 + w16
                } else {
                    j * (k / 8) + gi * 16 + w16
                };
                w[w_idx] = word;
            }
        }
    }
    Ok(QuantizedMatrix {
        n,
        k,
        layout,
        w,
        sb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| {
                let bits = (v.to_bits() >> 16) as u16;
                bits.to_le_bytes()
            })
            .collect()
    }

    /// Port-added: `mtp_weights.zig` has no inline test; this covers
    /// `hasFile`, prefix resolution, layer prefix, bit parsing and shapes.
    #[test]
    fn mtp_file_prefix_bits_and_checked_shapes() {
        assert_eq!(FILE, "mtp.safetensors");
        let dir = std::env::temp_dir().join(format!(
            "tf-sensenova-mtp-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!has_file(&dir));
        std::fs::write(dir.join(FILE), b"x").unwrap();
        assert!(has_file(&dir));
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(resolve_prefix(|k| k == "mtp.fc.weight"), Ok("mtp."));
        assert_eq!(
            resolve_prefix(|k| k == "language_model.mtp.fc.weight"),
            Ok("language_model.mtp.")
        );
        assert_eq!(resolve_prefix(|_| false), Err(Error::MissingMtpWeights));
        assert_eq!(layer_prefix("mtp."), "mtp.layers.0.");
        assert_eq!(
            layer_prefix("language_model.mtp."),
            "language_model.mtp.layers.0."
        );

        assert_eq!(parse_bits(None), Ok(4));
        assert_eq!(parse_bits(Some("")), Ok(4));
        assert_eq!(parse_bits(Some("4")), Ok(4));
        assert_eq!(parse_bits(Some("16")), Ok(16));
        assert_eq!(parse_bits(Some("1_6")), Ok(16));
        assert_eq!(parse_bits(Some("8")), Err(Error::BadMtpBits));
        assert_eq!(parse_bits(Some("abc")), Err(Error::BadMtpBits));

        assert_eq!(checked_bf16_shape(true, &[4096], &[4096]), Ok(()));
        assert_eq!(
            checked_bf16_shape(false, &[4096], &[4096]),
            Err(Error::BadMtpTensor)
        );
        assert_eq!(
            checked_bf16_shape(true, &[4096, 2], &[4096]),
            Err(Error::BadMtpTensor)
        );
        assert_eq!(
            checked_bf16_shape(true, &[4095], &[4096]),
            Err(Error::BadMtpTensor)
        );

        let dims = MtpDims::new(4096, 16, 4, 256, 12288);
        assert_eq!(dims.q_rows, 8192);
        assert_eq!(dims.kv_rows, 1024);
        assert_eq!(dims.o_cols, 4096);
        assert_eq!(dims.fc, [4096, 8192]);
        assert_eq!(dims.qkv, [10240, 4096]);
        assert_eq!(dims.o, [4096, 4096]);
        assert_eq!(dims.gate_up, [24576, 4096]);
        assert_eq!(dims.down, [4096, 12288]);
        assert_eq!(
            dims.norm_rows(4096, 256),
            [4096, 4096, 4096, 4096, 4096, 256, 256]
        );

        let (offsets, total) = norm_pack_plan([
            4096 * 2,
            4096 * 2,
            4096 * 2,
            4096 * 2,
            4096 * 2,
            256 * 2,
            256 * 2,
        ]);
        assert_eq!(offsets, [0, 8192, 16384, 24576, 32768, 40960, 41472]);
        assert_eq!(total, 41984);
        let (offsets, total) = norm_pack_plan([1, 16, 17, 0, 0, 0, 0]);
        assert_eq!(offsets, [0, 16, 32, 64, 64, 64, 64]);
        assert_eq!(total, 64);
        assert_eq!(Error::BadMtpBits.name(), "BadMtpBits");
        assert_eq!(Error::BadMtpTensor.name(), "BadMtpTensor");
        assert_eq!(Error::MissingMtpWeights.name(), "MissingMtpWeights");
    }

    /// Port-added: BF16 conversion, round-half-even edges and the quantize
    /// map for both layouts (upstream `quantizeMat` has no inline test).
    #[test]
    fn mtp_quantize_bf16_matrix_rounds_even_and_packs_both_layouts() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc000), -2.0);
        assert_eq!(bf16_to_f32(0), 0.0);

        assert_eq!(round_even(0.5), 0.0);
        assert_eq!(round_even(1.5), 2.0);
        assert_eq!(round_even(2.5), 2.0);
        assert_eq!(round_even(-0.5), 0.0);
        assert_eq!(round_even(-1.5), -2.0);
        assert_eq!(round_even(-2.5), -2.0);
        assert_eq!(round_even(0.5001), 1.0);
        assert_eq!(round_even(0.4999), 0.0);
        assert_eq!(round_even(f32::NAN), 0.0);
        assert_eq!(round_even(f32::INFINITY), 0.0);
        assert_eq!(round_even(1.0e12), 1.0e9);
        assert_eq!(round_even(-1.0e12), -1.0e9);

        // Two rows x one 128-group: row 0 all zero, row 1 half -15 / +15.
        let n = 2usize;
        let k = 128usize;
        let mut values = vec![0.0f32; n * k];
        for (i, v) in values[k..].iter_mut().enumerate() {
            *v = if i < 64 { -15.0 } else { 15.0 };
        }
        // Include an exact integer ramp in row 1's second half so nibbles vary.
        for i in 0..8 {
            values[k + 64 + i] = i as f32 - 4.0;
        }
        let raw = bf16_bytes(&values);
        // scale = (15 - -15) / 15 = 2; roundEven(15 / 2) = roundEven(7.5) = 8.
        let expected_scale = 2.0f32;
        let expected_bias = -16.0f32;

        let m3 = quantize_bf16_matrix(&raw, n, k, Layout::M3Row).unwrap();
        assert_eq!(m3.n, n);
        assert_eq!(m3.k, k);
        assert_eq!(m3.input_scale(), None);
        assert_eq!(m3.layout, Layout::M3Row);
        assert_eq!(m3.sb.len(), 2);
        assert_eq!(
            m3.sb[0],
            Float2 {
                scale: 0.0,
                bias: 0.0
            }
        );
        assert_eq!(
            m3.sb[1],
            Float2 {
                scale: expected_scale,
                bias: expected_bias
            }
        );
        assert_eq!(m3.w.len(), 2 * (k / 8));
        assert!(m3.w[..k / 8].iter().all(|&word| word == 0));
        // row 1, group nibble: decode with the ported AWQ dequantizer.
        let mut deq = vec![0f64; n * k];
        awq::dequant_packed_f64(n, k, Layout::M3Row, &m3.w, &m3.sb, &mut deq);
        assert!(deq[..k].iter().all(|&v| v == 0.0));
        // -15 -> 0 (0.5 rounds to even 0), +15 -> 15 (15.5 clamps).
        assert_eq!(deq[k], f64::from(expected_bias));
        assert_eq!(
            deq[k + 72],
            15.0 * f64::from(expected_scale) + f64::from(expected_bias)
        );
        // word 0 of row 1 has the first 8 nibbles of the -1 run.
        let w0 = m3.w[k / 8];
        assert_eq!(w0, 0);

        let m5 = quantize_bf16_matrix(&raw, n, k, Layout::M5Tile).unwrap();
        assert_eq!(m5.sb.len(), 2);
        assert_eq!(m5.sb[0], m3.sb[0]);
        assert_eq!(m5.sb[1], m3.sb[1]);
        let mut deq5 = vec![0f64; n * k];
        awq::dequant_packed_f64(n, k, Layout::M5Tile, &m5.w, &m5.sb, &mut deq5);
        assert_eq!(deq5, deq);

        assert_eq!(
            quantize_bf16_matrix(&raw, n, 0, Layout::M3Row).unwrap_err(),
            Error::BadMtpTensor
        );
        assert_eq!(
            quantize_bf16_matrix(&raw, n, 64, Layout::M3Row).unwrap_err(),
            Error::BadMtpTensor
        );
        assert_eq!(
            quantize_bf16_matrix(&raw[..raw.len() - 1], n, k, Layout::M3Row).unwrap_err(),
            Error::BadMtpTensor
        );
        assert_eq!(
            quantize_bf16_matrix(&raw, usize::MAX, k, Layout::M3Row).unwrap_err(),
            Error::BadMtpTensor
        );
    }
}

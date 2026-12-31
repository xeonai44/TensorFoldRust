//! Dory's CUDA weights, host half: the fp32 scale vectors' torch steps and
//! the quantization admission that refuses host-only maps before any weight
//! or driver work.
//!
//! Port of `zig/src/families/dory/cuda_weights.zig` (211 lines): `Square`
//! `:94`, `Times` `:103`, `Weights.vector` `:84`, the quantization refusal in
//! `load` `:113`, and the host-only BF16/MXFP8 walk `:193`. Device uploads,
//! `Weights.proj`, `load`'s checkpoint mapping and the allocator-failure walk
//! `:172` stay device/allocator gaps.

use tensorfold_core::bf16_round;

use crate::config::{Config, Quant};
use crate::cuda_native::Error;

/// `(v * factor)^2` in fp32, as `dory.py` squares `sqk` and `s_gate` after
/// their factor.
///
/// Upstream: `cuda_weights.zig:94  const Square`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Square {
    pub f: f32,
}

impl Square {
    /// Upstream: `cuda_weights.zig:96  fn at`.
    #[must_use]
    pub fn at(self, v: f32) -> f32 {
        let t = v * self.f;
        t * t
    }
}

/// `v * factor` in fp32: `suv` by `sqrt(hidden)`, `logit_scale` by
/// `1 / std`.
///
/// Upstream: `cuda_weights.zig:103  const Times`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Times {
    pub f: f32,
}

impl Times {
    /// Upstream: `cuda_weights.zig:105  fn at`.
    #[must_use]
    pub fn at(self, v: f32) -> f32 {
        v * self.f
    }
}

/// What `Weights.vector`'s generic `f.at(bf16)` needs from a scale step.
pub trait Scale: Copy {
    /// Transform one bf16-rounded value.
    fn at(self, v: f32) -> f32;
}

impl Scale for Square {
    fn at(self, v: f32) -> f32 {
        Square::at(self, v)
    }
}

impl Scale for Times {
    fn at(self, v: f32) -> f32 {
        Times::at(self, v)
    }
}

/// Why the host scale-vector walk refused its input: a bf16 vector has an
/// even byte length.
///
/// Labelled adaptation: upstream's `t.bytes.len / 2` trusts the mapped
/// tensor's checked shape; the safe host slice refuses an odd trailing byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorError {
    OddBytes,
}

impl std::fmt::Display for VectorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OddBytes")
    }
}

impl std::error::Error for VectorError {}

/// The fp32 vector each little-endian bf16 value passes through `f`, as
/// torch's D3 scale steps form it; the upload is not part of the host walk.
///
/// Upstream: `cuda_weights.zig:84  fn vector`.
///
/// # Errors
/// [`VectorError::OddBytes`] when `bytes` does not hold whole bf16 values.
pub fn vector<S: Scale>(bytes: &[u8], f: S) -> Result<Vec<f32>, VectorError> {
    if bytes.len() % 2 != 0 {
        return Err(VectorError::OddBytes);
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        out.push(f.at(bf16_round::value(bits)));
    }
    Ok(out)
}

/// Dory's CUDA loader serves ModelOpt W4A16 NVFP4 only; a BF16 or MXFP8 map
/// refuses before opening weights or touching a driver.
///
/// Upstream: `cuda_weights.zig:113  if (c.quant != .nvfp4) return error.UnsupportedDoryCudaQuantization;`
/// Labelled adaptation: the host seam checks an already parsed config (the
/// Rust config half has `parse`/`pinned_text`, not upstream's `Config.read`),
/// and returns the existing named refusal.
///
/// # Errors
/// [`Error::UnsupportedDoryCudaQuantization`] for any quantization other
/// than [`Quant::Nvfp4`].
pub fn admit_quantization(c: &Config) -> Result<(), Error> {
    if c.quant != Quant::Nvfp4 {
        return Err(Error::UnsupportedDoryCudaQuantization);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};

    /// Mirrors `cuda_weights.zig:193` test "Dory loader: host-only BF16 and
    /// MXFP8 maps refuse before opening weights or touching a driver".
    #[test]
    fn dory_loader_host_only_bf16_and_mxfp8_maps_refuse_before_opening_weights_or_touching_a_driver()
     {
        let text = config::pinned_text();
        let at = text.find("\"quantization_config\"").unwrap();
        let end = text.find("\"head_dim\"").unwrap();
        let mx = "\"quantization_config\":{\"quant_method\":\"compressed-tensors\",\"config_groups\":{\"g\":{\"format\":\"mxfp8-quantized\",\"weights\":{\"num_bits\":8,\"type\":\"float\",\"group_size\":32}}}},";
        for quant in ["", mx] {
            let candidate = format!("{}{}{}", &text[..at], quant, &text[end..]);
            let mut why = Why::default();
            let c = config::parse(&candidate, &mut why).unwrap();
            assert_eq!(
                admit_quantization(&c),
                Err(Error::UnsupportedDoryCudaQuantization)
            );
        }
        // The pinned NVFP4 config is the one quantization the CUDA loader admits.
        let mut why = Why::default();
        let c = config::parse(&text, &mut why).unwrap();
        assert_eq!(c.quant, Quant::Nvfp4);
        assert_eq!(admit_quantization(&c), Ok(()));
    }

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| bf16_round::bits(v).to_le_bytes())
            .collect()
    }

    /// Port-added: the host half of `Weights.vector` (upstream `:84`, no
    /// isolated walk) applies `Square`/`Times` to bf16-rounded inputs in
    /// fp32, with the pinned config's factors.
    #[test]
    fn dory_host_scale_vectors_apply_torch_factors_to_bf16_values() {
        let text = config::pinned_text();
        let mut why = Why::default();
        let c = config::parse(&text, &mut why).unwrap();
        let f = c.factors();
        // Factors the CUDA loader multiplies: sqk/gate squared, suv sqrt(D), logit 1/std.
        assert_eq!(f.sqk, ((c.head_dim as f64).sqrt() / c.std) as f32);
        assert_eq!(f.gate, (c.gate_init.sqrt() / c.std) as f32);
        assert_eq!(f.suv, (c.hidden as f64).sqrt() as f32);
        assert_eq!(f.logit, 1.0 / (c.std as f32));

        let values = [
            -2.5f32,
            -0.011_718_75,
            0.0,
            -0.0,
            1.0,
            3.0,
            123.5,
            -0.75,
            1.0e-3,
            2.0,
        ];
        let bytes = bf16_bytes(&values);
        let run = |kind: u8, b: &[u8]| match kind {
            0 => vector(b, Square { f: f.sqk }).unwrap(),
            1 => vector(b, Square { f: f.gate }).unwrap(),
            2 => vector(b, Times { f: f.suv }).unwrap(),
            _ => vector(b, Times { f: f.logit }).unwrap(),
        };
        let cases: [(u8, f32, bool); 4] = [
            (0, f.sqk, true),
            (1, f.gate, true),
            (2, f.suv, false),
            (3, f.logit, false),
        ];
        for (kind, factor, square) in cases {
            let got = run(kind, &bytes);
            for (i, &g) in got.iter().enumerate() {
                let v = bf16_round::value(bf16_round::bits(values[i]));
                let want = if square {
                    let t = v * factor;
                    t * t
                } else {
                    v * factor
                };
                assert_eq!(g.to_bits(), want.to_bits(), "value {i}");
            }
        }
        // Direct transform checks: Square squares the scaled value; Times keeps sign.
        assert_eq!(Square { f: 2.0 }.at(0.5), 1.0);
        assert_eq!(Square { f: 2.0 }.at(-0.5), 1.0);
        assert_eq!(Times { f: 4.0 }.at(-0.25), -1.0);
    }

    /// Port-added: the safe host slice refuses an odd byte count and keeps
    /// empty input empty (upstream divides the mapped length by two).
    #[test]
    fn dory_host_vector_refuses_odd_bytes_and_keeps_empty_input_empty() {
        assert_eq!(vector(&[], Times { f: 2.0 }), Ok(Vec::new()));
        assert_eq!(vector(&[0u8], Times { f: 2.0 }), Err(VectorError::OddBytes));
        assert_eq!(
            vector(&[0u8; 3], Square { f: 2.0 }),
            Err(VectorError::OddBytes)
        );
        // 1.0 in bf16 little-endian is [0x80, 0x3f].
        assert_eq!(vector(&[0x80, 0x3f], Times { f: 2.0 }), Ok(vec![2.0]));
    }
}

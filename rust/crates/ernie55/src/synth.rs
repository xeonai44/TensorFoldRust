//! Synthetic ERNIE 5.5 weights for the layer gates, made from each tensor's
//! name (tools/zig/ernie5_5_synth.py too).
//!
//! Port of `zig/src/families/ernie5_5/synth.zig` (131 lines) and its host tests
//! `synth_test.zig` (79 lines).

use tensorfold_safetensors::DType;

use crate::config::Config;
use crate::names;

/// The release's sizes for the weight map's `any` dims
/// (fixtures/release_header.txt): the VHA rank, MultiMax's pieces.
pub const VHA_RANK: u64 = 16;
pub const MULTIMAX_PIECES: u64 = 4;

/// 32-bit FNV-1a of a tensor name: its seed.
#[must_use]
pub fn fnv1a(name: &str) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for b in name.bytes() {
        h = (h ^ u32::from(b)).wrapping_mul(0x0100_0193);
    }
    h
}

/// A 32-bit hash of `(seed, index)`, as `tools/zig/k3_synth.py`'s.
#[must_use]
pub fn mix(seed: u32, i: u32) -> u32 {
    let mut x = i ^ seed.wrapping_mul(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

/// An FP8 E4M3 code the fill makes: exponent field 6 to 9, so a normal value
/// from 2^-1 to 7.5, never NaN.
#[must_use]
pub fn code8_value(code: u8) -> f64 {
    let v = (1.0 + f64::from(code & 7) / 8.0) * 2f64.powi(i32::from((code >> 3) & 15) - 7);
    if code & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// The RMS of the fill's E4M3 codes over their exponents and mantissas, which
/// the block scales divide by.
#[must_use]
pub fn code8_rms() -> f64 {
    let mut s: f64 = 0.0;
    for e in 6..10u8 {
        for m in 0..8u8 {
            let v = code8_value((e << 3) | m);
            s += v * v;
        }
    }
    (s / 32.0).sqrt()
}

fn round_half_up(x: f64) -> i32 {
    (x + 0.5).floor() as i32
}

/// The exponent that puts a fan_in-wide row of 'w' values (a byte minus 128,
/// rms ~74) at unit scale, as k3_synth's.
#[must_use]
pub fn fan_exp(fan_in: u64) -> i32 {
    round_half_up((74.0 * (fan_in as f64).sqrt()).log2()) - 1
}

/// The exponent of the block scales that puts a fan_in-wide row of the fill's
/// E4M3 codes at unit scale.
#[must_use]
pub fn scale_exp(fan_in: u64) -> i32 {
    round_half_up((code8_rms() * (fan_in as f64).sqrt()).log2())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Byte,
    E8,
    Code8,
    Pow2,
    One,
    W,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule {
    pub kind: Kind,
    pub e0: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleError {
    SynthDtype,
    SynthShape,
}

impl std::fmt::Display for RuleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RuleError::SynthDtype => "SynthDtype",
            RuleError::SynthShape => "SynthShape",
        })
    }
}

impl std::error::Error for RuleError {}

/// The fill of a tensor: its kind and base exponent, from its dtype and then
/// its name.
///
/// Upstream: `synth.zig:49  pub fn rule`.
///
/// # Errors
/// [`RuleError::SynthDtype`] for a dtype the fill does not make.
pub fn rule(name: &str, dtype: DType, dims: &[u64]) -> Result<Rule, RuleError> {
    match dtype {
        DType::I8 => {
            return Ok(Rule {
                kind: Kind::Byte,
                e0: 0,
            })
        }
        DType::F8E8M0 => {
            return Ok(Rule {
                kind: Kind::E8,
                e0: 7,
            })
        }
        DType::F8E4M3 => {
            return Ok(Rule {
                kind: Kind::Code8,
                e0: 0,
            })
        }
        DType::BF16 | DType::F32 => {}
        _ => return Err(RuleError::SynthDtype),
    }
    if name.ends_with("_scale_inv") {
        let last = dims.last().copied().unwrap_or(0);
        return Ok(Rule {
            kind: Kind::Pow2,
            e0: scale_exp(128 * last),
        });
    }
    if name.ends_with("norm.weight") || name.ends_with("routed_scaling_factor_param") {
        return Ok(Rule {
            kind: Kind::One,
            e0: 0,
        });
    }
    if name.ends_with("bias") {
        return Ok(Rule {
            kind: Kind::W,
            e0: 8,
        });
    }
    if name.ends_with("mapping_proj.weight") || name.ends_with("hc_head_fn") {
        return Ok(Rule {
            kind: Kind::W,
            e0: fan_exp(dims[0]),
        });
    }
    if name.ends_with("embed_tokens.weight") {
        return Ok(Rule {
            kind: Kind::W,
            e0: 7,
        });
    }
    Ok(Rule {
        kind: Kind::W,
        e0: if dims.len() == 2 { fan_exp(dims[1]) } else { 6 },
    })
}

/// One element from its hash: a byte, an E8M0 or E4M3 code, or an exact float
/// (as f32 bits).
fn value(x: u32, r: Rule) -> u32 {
    match r.kind {
        Kind::Byte => x & 0xFF,
        Kind::E8 => (127 - r.e0 - ((x >> 8) & 3) as i32) as u32,
        Kind::Code8 => (((x >> 8) & 1) << 7) | ((6 + ((x >> 9) & 3)) << 3) | (x & 7),
        Kind::Pow2 => (2f32.powi(-(r.e0 + ((x >> 8) & 1) as i32))).to_bits(),
        Kind::One => (1.0 + ((x & 63) as f32 - 32.0) / 128.0).to_bits(),
        Kind::W => {
            let m = (x & 0xFF) as i32 - 128;
            let e = -(r.e0 + ((x >> 8) & 3) as i32);
            (m as f32 * 2f32.powi(e)).to_bits()
        }
    }
}

/// Elements `start .. start + out.len() / dtype size` of tensor `name` into
/// `out`, little-endian.
///
/// Upstream: `synth.zig:80  pub fn fill`.
///
/// # Errors
/// [`RuleError::SynthDtype`] or [`RuleError::SynthShape`].
pub fn fill(
    name: &str,
    dtype: DType,
    dims: &[u64],
    start: u64,
    out: &mut [u8],
) -> Result<(), RuleError> {
    let r = rule(name, dtype, dims)?;
    let size = dtype.size();
    if out.len() % size != 0 || start + (out.len() / size) as u64 > u64::from(u32::MAX) {
        return Err(RuleError::SynthShape);
    }
    let seed = fnv1a(name);
    for n in 0..out.len() / size {
        let v = value(mix(seed, start as u32 + n as u32), r);
        let at = &mut out[n * size..n * size + size];
        match size {
            1 => at[0] = v as u8,
            2 => at.copy_from_slice(&((v >> 16) as u16).to_le_bytes()),
            4 => at.copy_from_slice(&v.to_le_bytes()),
            _ => unreachable!(),
        }
    }
    Ok(())
}

/// A tensor of the weight map with its `any` dims at the release's sizes.
///
/// Upstream: `synth.zig:100  pub const Spec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub name: String,
    pub dtype: DType,
    pub dims: Vec<u64>,
}

/// Every tensor `names::all` gives for `c`, with the VHA rank and MultiMax's
/// pieces filled in.
///
/// Upstream: `synth.zig:103  pub fn specs`.
///
/// # Errors
/// [`names::Error`] from the weight map.
pub fn specs(c: &Config) -> Result<Vec<Spec>, names::Error> {
    struct Collect {
        out: Vec<Spec>,
    }
    impl names::Sink for Collect {
        fn put(&mut self, name: &str, dtype: DType, dims: &[u64]) -> Result<(), names::Error> {
            let mut d = dims.to_vec();
            for x in &mut d {
                if *x == names::ANY {
                    *x = if name.contains("multimax_") {
                        MULTIMAX_PIECES
                    } else {
                        VHA_RANK
                    };
                }
            }
            self.out.push(Spec {
                name: name.to_string(),
                dtype,
                dims: d,
            });
            Ok(())
        }
    }
    let mut sink = Collect { out: Vec::new() };
    names::all(c, &mut sink)?;
    Ok(sink.out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{parse, Problem};
    use crate::config_edit::RELEASE_JSON;

    fn golden() -> [(&'static str, DType, &'static [u64], &'static str); 8] {
        [
            (
                "model.layers.0.mlp.gate_proj.weight",
                DType::F8E4M3,
                &[14336, 4096],
                "cbbcb940b044c0c4",
            ),
            (
                "model.layers.0.mlp.gate_proj.weight_scale_inv",
                DType::F32,
                &[112, 32],
                "0000003b0000803b",
            ),
            (
                "model.layers.1.block_sparse_moe.experts.0.w1.weight",
                DType::I8,
                &[2048, 1024],
                "c00cdf8919e83574",
            ),
            (
                "model.layers.1.block_sparse_moe.experts.0.w1.weight_scale_inv",
                DType::F8E8M0,
                &[2048, 64],
                "7778767878767576",
            ),
            (
                "model.layers.0.input_layernorm.weight",
                DType::BF16,
                &[4096],
                "563f4c3f883f7e3f",
            ),
            (
                "model.embed_tokens.weight",
                DType::BF16,
                &[201216, 4096],
                "103dd43d00bb80bb",
            ),
            (
                "model.layers.0.self_attention_hyper_connection.mapping_proj.weight",
                DType::F32,
                &[16384, 24],
                "0000d8bc0000b0ba",
            ),
            (
                "model.layers.1.block_sparse_moe.e_score_correction_bias",
                DType::F32,
                &[512],
                "0000923e0000323e",
            ),
        ]
    }

    fn decode_hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
            .collect()
    }

    #[test]
    fn the_synthetic_weights_first_bytes_are_the_python_mirrors() {
        // Mirrors synth_test.zig:20.
        for (name, dtype, dims, hex) in golden() {
            let want = decode_hex(hex);
            let mut got = [0u8; 8];
            fill(name, dtype, dims, 0, &mut got).expect("fill");
            assert_eq!(want, got, "{name}");
        }
    }

    #[test]
    fn a_fill_from_an_offset_is_the_whole_tensors_slice_there() {
        // Mirrors synth_test.zig:30.
        let (name, dtype, dims, _) = golden()[5];
        let mut whole = [0u8; 64];
        fill(name, dtype, dims, 0, &mut whole).expect("whole");
        let mut part = [0u8; 16];
        fill(name, dtype, dims, 20, &mut part).expect("part");
        assert_eq!(&whole[40..56], &part);
        assert_eq!(
            fill(name, dtype, dims, 0, &mut whole[..3]),
            Err(RuleError::SynthShape)
        );
    }

    #[test]
    fn every_tensor_of_the_releases_map_has_a_fill_at_its_dtype_with_no_any_dims_nan_or_inf() {
        // Mirrors synth_test.zig:39.
        let mut pr = Problem::default();
        let c = parse(RELEASE_JSON, &mut pr).expect("release");
        let all = specs(&c).expect("specs");
        assert_eq!(140_457, all.len());
        let mut buf = [0u8; 4096];
        for x in &all {
            let mut n: u64 = 1;
            for d in &x.dims {
                n *= *d;
            }
            assert!(n > 0 && n <= u64::from(u32::MAX));
            let size = x.dtype.size();
            let elems = usize::try_from(n).expect("n");
            let len = elems.min(buf.len() / size) * size;
            let out = &mut buf[..len];
            fill(&x.name, x.dtype, &x.dims, 0, out).expect("fill");
            for i in 0..out.len() / size {
                match x.dtype {
                    DType::F8E4M3 => assert_ne!(out[i] & 0x7F, 0x7F),
                    DType::BF16 => {
                        let bits =
                            u32::from(u16::from_le_bytes([out[2 * i], out[2 * i + 1]])) << 16;
                        assert!(f32::from_bits(bits).is_finite());
                    }
                    DType::F32 => {
                        let bits = u32::from_le_bytes([
                            out[4 * i],
                            out[4 * i + 1],
                            out[4 * i + 2],
                            out[4 * i + 3],
                        ]);
                        assert!(f32::from_bits(bits).is_finite());
                    }
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn an_fp8_row_times_its_block_scales_against_a_unit_input_is_near_unit_scale() {
        // Mirrors synth_test.zig:65.
        let name = "model.layers.0.mlp.gate_proj.weight";
        let k = 4096usize;
        let mut codes = [0u8; 4096];
        fill(name, DType::F8E4M3, &[14336, k as u64], 0, &mut codes).expect("codes");
        let mut sb = [0u8; 4 * (4096 / 128)];
        fill(
            &format!("{name}_scale_inv"),
            DType::F32,
            &[112, (k / 128) as u64],
            0,
            &mut sb,
        )
        .expect("scales");
        let mut sq: f64 = 0.0;
        for i in 0..k {
            let scale = f32::from_le_bytes([
                sb[4 * (i / 128)],
                sb[4 * (i / 128) + 1],
                sb[4 * (i / 128) + 2],
                sb[4 * (i / 128) + 3],
            ]);
            let w = code8_value(codes[i]) * f64::from(scale);
            sq += w * w;
        }
        assert!(sq > 0.25 && sq < 4.0);
    }
}

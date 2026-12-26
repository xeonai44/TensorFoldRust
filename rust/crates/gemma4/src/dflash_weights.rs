//! z-lab's DFlash drafter for Gemma 4 31B: config admission and the host
//! 4-bit affine quantizer.
//!
//! Port of `zig/src/families/gemma4/dflash_weights.zig` (367 lines) — host
//! config admission, the group quantizer and bf16 casting. Checkpoint loads,
//! Metal buffers and packing stay device-bound gaps.

use std::path::Path;

use serde_json::{Map, Value};
use tensorfold_core::bf16_round;

use crate::config::{self, Geometry};

/// Why a DFlash config or weight was refused (dflash_weights.zig:45).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDraftConfig,
    NotDFlashV1,
    DraftForAnotherTarget,
    UnsupportedDraftMask,
    UnsupportedDraftShape,
    BadDraftWeight,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDraftConfig => "BadDraftConfig",
            Error::NotDFlashV1 => "NotDFlashV1",
            Error::DraftForAnotherTarget => "DraftForAnotherTarget",
            Error::UnsupportedDraftMask => "UnsupportedDraftMask",
            Error::UnsupportedDraftShape => "UnsupportedDraftShape",
            Error::BadDraftWeight => "BadDraftWeight",
        })
    }
}

impl std::error::Error for Error {}

/// The stock drafter's geometry, any other config refused with its reason
/// (dflash_weights.zig:16 `Config`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub taps: [u32; 8],
    pub tap_count: u32,
    pub layers: u32,
    pub hidden: u32,
    pub intermediate: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub block: u32,
    pub mask: u32,
    pub window: u32,
    pub eps: f32,
    pub theta: f32,
    /// Each layer's kind: true for a sliding layer, false for a full one.
    pub sliding: [bool; 8],
}

impl Config {
    /// `dir`/config.json against the target's geometry (dflash_weights.zig:32
    /// `read`).
    ///
    /// # Errors
    /// As [`Config::parse`], or [`Error::BadDraftConfig`] when the file is
    /// missing or unreadable.
    pub fn read(dir: &Path, geo: &Geometry) -> Result<Config, Error> {
        let bytes = std::fs::read(dir.join("config.json")).map_err(|_| Error::BadDraftConfig)?;
        Config::parse(&bytes, geo)
    }

    /// Admit a DFlash config's JSON against `geo` (dflash_weights.zig:38
    /// `parse`).
    ///
    /// # Errors
    /// Each refusal named: not DFlash v1, another target, unsupported mask or
    /// shape, or a malformed field.
    pub fn parse(bytes: &[u8], geo: &Geometry) -> Result<Config, Error> {
        let parsed: Value = serde_json::from_slice(bytes).map_err(|_| Error::BadDraftConfig)?;
        let o = parsed.as_object().ok_or(Error::BadDraftConfig)?;
        let archs = o.get("architectures").ok_or(Error::BadDraftConfig)?;
        let arch_ok = archs
            .as_array()
            .is_some_and(|a| a.len() == 1 && a[0].as_str() == Some("DFlashDraftModel"));
        if !arch_ok {
            return Err(Error::NotDFlashV1);
        }
        let d = o
            .get("dflash_config")
            .and_then(Value::as_object)
            .ok_or(Error::BadDraftConfig)?;
        let mut c = Config {
            taps: [0; 8],
            tap_count: 0,
            layers: u32::try_from(integer(o, "num_hidden_layers")?).map_err(|_| Error::BadDraftConfig)?,
            hidden: u32::try_from(integer(o, "hidden_size")?).map_err(|_| Error::BadDraftConfig)?,
            intermediate: u32::try_from(integer(o, "intermediate_size")?).map_err(|_| Error::BadDraftConfig)?,
            heads: u32::try_from(integer(o, "num_attention_heads")?).map_err(|_| Error::BadDraftConfig)?,
            kv_heads: u32::try_from(integer(o, "num_key_value_heads")?).map_err(|_| Error::BadDraftConfig)?,
            head_dim: u32::try_from(integer(o, "head_dim")?).map_err(|_| Error::BadDraftConfig)?,
            block: u32::try_from(if d.get("block_size").is_some() {
                integer(d, "block_size")?
            } else {
                integer(o, "block_size")?
            })
            .map_err(|_| Error::BadDraftConfig)?,
            mask: u32::try_from(integer(d, "mask_token_id")?).map_err(|_| Error::BadDraftConfig)?,
            window: u32::try_from(integer(o, "sliding_window")?).map_err(|_| Error::BadDraftConfig)?,
            eps: number(o, "rms_norm_eps")? as f32,
            theta: number(o, "rope_theta")? as f32,
            sliding: [true; 8],
        };
        if c.hidden as usize != geo.hidden {
            return Err(Error::DraftForAnotherTarget);
        }
        let taps = d.get("target_layer_ids").ok_or(Error::BadDraftConfig)?;
        let taps = taps.as_array().ok_or(Error::BadDraftConfig)?;
        if taps.is_empty() || taps.len() > 8 {
            return Err(Error::BadDraftConfig);
        }
        for (i, t) in taps.iter().enumerate() {
            let Some(v) = t.as_i64() else {
                return Err(Error::BadDraftConfig);
            };
            if v < 0 {
                return Err(Error::BadDraftConfig);
            }
            if v as usize >= geo.layers {
                return Err(Error::DraftForAnotherTarget);
            }
            c.taps[i] = v as u32;
        }
        c.tap_count = taps.len() as u32;
        if c.layers == 0 || c.layers > 8 {
            return Err(Error::BadDraftConfig);
        }
        if let Some(kinds) = o.get("layer_types") {
            let arr = kinds.as_array().ok_or(Error::BadDraftConfig)?;
            if arr.len() != c.layers as usize {
                return Err(Error::BadDraftConfig);
            }
            for (i, k) in arr.iter().enumerate() {
                c.sliding[i] = k.as_str() == Some("sliding_attention");
            }
        }
        if o.get("is_causal").is_some() {
            return Err(Error::UnsupportedDraftMask);
        }
        if c.heads == 0 || c.kv_heads == 0 {
            return Err(Error::BadDraftConfig);
        }
        if c.head_dim != 128
            || c.heads % c.kv_heads != 0
            || c.heads > 128
            || c.block != 16
            || c.window < 32
        {
            return Err(Error::UnsupportedDraftShape);
        }
        if c.hidden % 64 != 0
            || c.intermediate % 64 != 0
            || (c.heads * c.head_dim) % 32 != 0
            || (c.kv_heads * c.head_dim) % 64 != 0
        {
            return Err(Error::UnsupportedDraftShape);
        }
        if c.mask as usize >= config::VOCAB {
            return Err(Error::BadDraftConfig);
        }
        Ok(c)
    }
}

fn integer(o: &Map<String, Value>, key: &str) -> Result<i64, Error> {
    o.get(key)
        .and_then(Value::as_i64)
        .ok_or(Error::BadDraftConfig)
}

fn number(o: &Map<String, Value>, key: &str) -> Result<f64, Error> {
    let v = o.get(key).ok_or(Error::BadDraftConfig)?;
    match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadDraftConfig),
        _ => Err(Error::BadDraftConfig),
    }
}

/// MLX's affine 4-bit codes of 64 bf16 values: bias the larger edge, scale
/// |edge| / round(|edge| / ((max - min) / 15)) (dflash_weights.zig:124
/// `quantizeGroup`).
pub fn quantize_group(x: &[u16; 64], words: &mut [u32; 8], scale: &mut u16, bias: &mut u16) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in x {
        let f = bf16_to_f32(v);
        lo = lo.min(f);
        hi = hi.max(f);
    }
    let bins: f32 = 15.0;
    let scale0 = (hi - lo).max(1e-7) / bins;
    let from_min = lo.abs() > hi.abs();
    let edge = if from_min { lo } else { hi };
    let q0 = (edge.abs() / scale0).round();
    let s_f = if q0 == 0.0 {
        scale0
    } else {
        (if from_min { edge.abs() } else { -edge.abs() }) / q0
    };
    *scale = f32_to_bf16(s_f);
    *bias = f32_to_bf16(if q0 == 0.0 { lo } else { edge });
    let s = bf16_to_f32(*scale);
    let b = bf16_to_f32(*bias);
    words.fill(0);
    for (i, &v) in x.iter().enumerate() {
        let q = ((bf16_to_f32(v) - b) / s).round().clamp(0.0, bins);
        words[i / 8] |= (q as u32) << ((i % 8) * 4);
    }
}

/// bf16 bits as fp32 (dflash_weights.zig:155 `bf16ToF32`).
#[must_use]
pub fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

/// Round to nearest even, as MLX casts; NaN stays NaN (dflash_weights.zig:160
/// `f32ToBf16` = `bf16_round.bits`).
#[must_use]
pub fn f32_to_bf16(v: f32) -> u16 {
    bf16_round::bits(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DENSE31B, UNIFIED12B};

    const STOCK: &str = r#"{"architectures":["DFlashDraftModel"],"dflash_config":{"mask_token_id":4,"target_layer_ids":[1,12,23,35,46,57]},"block_size":16,
"hidden_size":5376,"intermediate_size":10752,"num_hidden_layers":5,"num_attention_heads":64,"num_key_value_heads":8,"head_dim":128,
"sliding_window":2048,"rms_norm_eps":1e-6,"rope_theta":1000000,"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"]}"#;

    /// Mirrors dflash_weights.zig:320: the stock drafter config is admitted
    /// and others refused with a reason.
    #[test]
    fn the_stock_drafter_config_is_admitted_and_others_refused_with_a_reason() {
        let c = Config::parse(STOCK.as_bytes(), &DENSE31B).unwrap();
        assert_eq!(6, c.tap_count);
        assert_eq!(57, c.taps[5]);
        assert!(c.sliding[3] && !c.sliding[4]);
        let two = STOCK.replace("DFlashDraftModel", "DFlash2DraftModel");
        assert_eq!(
            Err(Error::NotDFlashV1),
            Config::parse(two.as_bytes(), &DENSE31B)
        );
        let causal = STOCK.replace(
            "\"hidden_size\"",
            "\"is_causal\":false,\"hidden_size\"",
        );
        assert_eq!(
            Err(Error::UnsupportedDraftMask),
            Config::parse(causal.as_bytes(), &DENSE31B)
        );
        assert_eq!(
            Err(Error::DraftForAnotherTarget),
            Config::parse(STOCK.as_bytes(), &UNIFIED12B)
        );
        for (from, to) in [
            ("\"num_attention_heads\":64", "\"num_attention_heads\":0"),
            ("\"num_key_value_heads\":8", "\"num_key_value_heads\":0"),
        ] {
            let zero = STOCK.replace(from, to);
            assert_eq!(
                Err(Error::BadDraftConfig),
                Config::parse(zero.as_bytes(), &DENSE31B),
                "{from}"
            );
        }
    }

    /// Mirrors dflash_weights.zig:345: 4-bit quantization keeps the larger
    /// edge exact and zero within the scale's bf16 rounding, as MLX does.
    #[test]
    fn four_bit_quantization_keeps_the_larger_edge_exact_and_zero_within_the_scales_bf16_rounding_as_mlx_does() {
        let mut x = [0u16; 64];
        for (i, v) in x.iter_mut().enumerate() {
            *v = f32_to_bf16(i as f32 * 0.125 - 2.0); // -2.0 .. 5.875
        }
        let mut words = [0u32; 8];
        let (mut s, mut b) = (0u16, 0u16);
        quantize_group(&x, &mut words, &mut s, &mut b);
        let scale = bf16_to_f32(s);
        let bias = bf16_to_f32(b);
        assert!(scale < 0.0 && bias == 5.875);
        let q63: u32 = (words[7] >> 28) & 0xf;
        assert_eq!(0, q63);
        let q16: u32 = words[2] & 0xf;
        assert!((scale * q16 as f32 + bias - 0.0).abs() < 0.05);
        assert!((scale * q16 as f32 + bias).abs() < (scale.abs() / 2.0));
    }

    /// Mirrors dflash_weights.zig:358: DFlash scale and bias bf16 bits on
    /// every zero, subnormal, infinity and tie; a NaN scale stays NaN.
    #[test]
    fn dflash_scale_and_bias_bf16_todays_bits_on_every_zero_subnormal_infinity_and_tie_a_nan_scale_stays_nan() {
        fn spelled(f: f32) -> u16 {
            let bits = f.to_bits();
            if (bits & 0x7f80_0000) == 0x7f80_0000 {
                return (bits >> 16) as u16;
            }
            let round = 0x7fff + ((bits >> 16) & 1);
            ((bits.wrapping_add(round)) >> 16) as u16
        }
        fn kept(u: u32) {
            let v = f32::from_bits(u);
            let h = f32_to_bf16(v);
            if !v.is_nan() {
                assert_eq!(spelled(v), h, "u={u:#010x}");
            } else {
                assert!(bf16_to_f32(h).is_nan(), "u={u:#010x}");
                assert_eq!(u >> 31, (h >> 15) as u32);
            }
        }
        for i in 0..(1u32 << 25) {
            let top: u32 = if i & (1 << 23) != 0 { 0x7f80_0000 } else { 0 };
            kept(((i >> 24) << 31) | top | (i & 0x7f_ffff));
        }
        for hi in 0..(1u32 << 16) {
            for lo in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                kept((hi << 16) | lo);
            }
        }
        // Upstream's std.Random.DefaultPrng stream is replaced by SplitMix64:
        // the property under test is over arbitrary words, not the stream.
        let mut state: u64 = 1863;
        for _ in 0..(1u32 << 22) {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            kept((z ^ (z >> 31)) as u32);
        }
        assert_eq!(0x7f80, spelled(f32::from_bits(0x7f80_0001)));
        assert_eq!(0xff80, spelled(f32::from_bits(0xff80_ffff)));
        for u in [0x7f800001, 0xff80ffff, 0x7fc00000, 0xffffffff, 0x7fbfffff, 0xffa00000] {
            kept(u);
        }
        let mut x = [0x3f80u16; 64];
        x[5] = 0x7f80;
        let mut words = [0u32; 8];
        let (mut s, mut b) = (0u16, 0u16);
        quantize_group(&x, &mut words, &mut s, &mut b);
        assert_eq!(0x7f80, b);
        assert!(bf16_to_f32(s).is_nan());
    }
}

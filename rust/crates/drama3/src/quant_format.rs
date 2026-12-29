//! Packed expert metadata: checkpoint tensor headers, not config quantization labels, select the format.
//!
//! Port of `zig/src/families/drama3/metal/quant_format.zig` (84 lines) and its
//! three walks in `quant_format_test.zig` (99 lines). Host-only despite the
//! `metal/` upstream directory.

use serde_json::Value;
use std::collections::HashSet;
use tensorfold_core::safetensors::{DType, Tensor};

use crate::config::{EXPERTS, LAYERS, TOP_K};

/// The packed experts' metadata refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadExpertMap,
    UnsupportedCompactHead,
    UnlistedExpert,
    MissingExpert,
    BadNvfp4Shape,
    BadNvfp4Scale,
    BadScale,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadExpertMap => "BadExpertMap",
            Error::UnsupportedCompactHead => "UnsupportedCompactHead",
            Error::UnlistedExpert => "UnlistedExpert",
            Error::MissingExpert => "MissingExpert",
            Error::BadNvfp4Shape => "BadNvfp4Shape",
            Error::BadNvfp4Scale => "BadNvfp4Scale",
            Error::BadScale => "BadScale",
        })
    }
}

impl std::error::Error for Error {}

/// One layer's held expert ids; `ids[0..counts]` is ascending.
///
/// Upstream: `quant_format.zig:7  pub const Held`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Held {
    pub counts: [u16; LAYERS],
    pub ids: [[u8; EXPERTS]; LAYERS],
}

impl Default for Held {
    fn default() -> Held {
        Held {
            counts: [EXPERTS as u16; LAYERS],
            ids: [IDENTITY; LAYERS],
        }
    }
}

/// Upstream `Held.identity` (`quant_format.zig:10`): expert `i` at slot `i`.
pub const IDENTITY: [u8; EXPERTS] = {
    let mut ids = [0u8; EXPERTS];
    let mut i = 0usize;
    while i < EXPERTS {
        ids[i] = i as u8;
        i += 1;
    }
    ids
};

impl Held {
    /// Upstream: `quant_format.zig:15  pub fn slots` — expert id to slot, -1 unlisted.
    pub fn slots(&self, layer: usize) -> [i32; EXPERTS] {
        let mut out = [-1i32; EXPERTS];
        let count = usize::from(self.counts[layer]).min(EXPERTS);
        for (slot, &id) in self.ids[layer][..count].iter().enumerate() {
            out[usize::from(id)] = slot as i32;
        }
        out
    }

    /// Upstream: `quant_format.zig:20  pub fn total`.
    pub fn total(&self) -> usize {
        self.counts.iter().map(|&c| usize::from(c)).sum()
    }
}

fn object(value: &Value) -> Option<&serde_json::Map<String, Value>> {
    value.as_object()
}

/// Upstream: `quant_format.zig:27  pub fn parseHeld`.
pub fn parse_held(value: &Value) -> Result<Held, Error> {
    let map = object(value).ok_or(Error::BadExpertMap)?;
    if map.len() != LAYERS {
        return Err(Error::BadExpertMap);
    }
    let mut h = Held::default();
    for li in 0..LAYERS {
        let ids = map.get(&li.to_string()).ok_or(Error::BadExpertMap)?;
        let items = ids.as_array().ok_or(Error::BadExpertMap)?;
        if items.len() < TOP_K || items.len() > EXPERTS {
            return Err(Error::BadExpertMap);
        }
        for (s, id) in items.iter().enumerate() {
            let id = id.as_i64().ok_or(Error::BadExpertMap)?;
            if !(0..EXPERTS as i64).contains(&id) {
                return Err(Error::BadExpertMap);
            }
            if s > 0 && id <= i64::from(h.ids[li][s - 1]) {
                return Err(Error::BadExpertMap);
            }
            h.ids[li][s] = id as u8;
        }
        h.counts[li] = items.len() as u16;
    }
    Ok(h)
}

/// Upstream: `quant_format.zig:44  pub fn heldMetadata`.
pub fn held_metadata(metadata: Option<&Value>) -> Result<Held, Error> {
    let Some(meta) = metadata else {
        return Ok(Held::default());
    };
    let map = object(meta).ok_or(Error::BadExpertMap)?;
    if map.contains_key("drama_head_rows") {
        return Err(Error::UnsupportedCompactHead);
    }
    match map.get("drama_experts") {
        Some(v) => parse_held(v),
        None => Ok(Held::default()),
    }
}

/// The stored experts are exactly the map's: none unlisted, and every listed one's three projections present.
///
/// Upstream: `quant_format.zig:52  pub fn checkStored`.
pub fn check_stored(h: &Held, names: &HashSet<String>) -> Result<(), Error> {
    const PRE: &str = "model.language_model.layers.";
    for name in names {
        let Some(rest) = name.strip_prefix(PRE) else {
            continue;
        };
        let mut parts = rest.split('.');
        let li = parts.next().unwrap_or("");
        if parts.next().unwrap_or("") != "mlp" {
            continue;
        }
        if parts.next().unwrap_or("") != "experts" {
            continue;
        }
        let l: usize = li.parse().map_err(|_| Error::BadExpertMap)?;
        let e: u8 = parts
            .next()
            .ok_or(Error::BadExpertMap)?
            .parse()
            .map_err(|_| Error::BadExpertMap)?;
        let held = l < LAYERS && h.ids[l][..usize::from(h.counts[l])].contains(&e);
        if !held {
            return Err(Error::UnlistedExpert);
        }
    }
    for l in 0..LAYERS {
        for &e in &h.ids[l][..usize::from(h.counts[l])] {
            for p in ["gate_proj", "up_proj", "down_proj"] {
                let name = format!("{PRE}{l}.mlp.experts.{e}.{p}.weight");
                if !names.contains(&name) {
                    return Err(Error::MissingExpert);
                }
            }
        }
    }
    Ok(())
}

/// Upstream: `quant_format.zig:73  pub fn nvfp4` — validates shapes, scale
/// codes and the finite positive global scale.
pub fn nvfp4(
    w: &Tensor<'_>,
    s: &Tensor<'_>,
    g: &Tensor<'_>,
    n: usize,
    k: usize,
) -> Result<(), Error> {
    if k % 16 != 0
        || !w.is(DType::U8, &[n, k / 2])
        || !s.is(DType::F8E4M3, &[n, k / 16])
        || !g.is(DType::F32, &[])
    {
        return Err(Error::BadNvfp4Shape);
    }
    if w.data.len() != n * k / 2 || s.data.len() != n * k / 16 || g.data.len() != 4 {
        return Err(Error::BadNvfp4Shape);
    }
    if s.data.iter().any(|&b| b == 0x7f || b > 0x80) {
        return Err(Error::BadNvfp4Scale);
    }
    let global = f32::from_le_bytes([g.data[0], g.data[1], g.data[2], g.data[3]]);
    if !(global > 0.0 && global.is_finite()) {
        return Err(Error::BadScale);
    }
    Ok(())
}

/// Upstream: `quant_format.zig:81  pub fn bf16`.
pub fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant_reference as reference;

    fn tensor<'a>(dtype: DType, shape: &'a [usize], data: &'a [u8]) -> Tensor<'a> {
        Tensor { dtype, shape, data }
    }

    /// Mirrors `quant_format_test.zig:13`.
    #[test]
    fn nvfp4_rejects_shape_dtype_negative_nan_scales_and_invalid_globals() {
        let codes = [0x98u8; 32];
        let mut scales = [0x38u8; 4];
        let mut global: f32 = 1.0;
        let w = tensor(DType::U8, &[1, 32], &codes);
        let g_bytes = global.to_ne_bytes();
        let g = tensor(DType::F32, &[], &g_bytes);
        assert_eq!(
            nvfp4(&w, &tensor(DType::F8E4M3, &[1, 4], &scales), &g, 1, 64),
            Ok(())
        );
        for bad in [0x7f, 0x81, 0xff] {
            scales[0] = bad;
            assert_eq!(
                nvfp4(&w, &tensor(DType::F8E4M3, &[1, 4], &scales), &g, 1, 64),
                Err(Error::BadNvfp4Scale)
            );
        }
        for zero in [0, 0x80] {
            scales[0] = zero;
            assert_eq!(
                nvfp4(&w, &tensor(DType::F8E4M3, &[1, 4], &scales), &g, 1, 64),
                Ok(())
            );
        }
        for bad in [0.0f32, -1.0, f32::INFINITY, f32::NAN] {
            global = bad;
            let bytes = global.to_ne_bytes();
            let g = tensor(DType::F32, &[], &bytes);
            assert_eq!(
                nvfp4(&w, &tensor(DType::F8E4M3, &[1, 4], &scales), &g, 1, 64),
                Err(Error::BadScale)
            );
        }
        global = 1.0;
        let bytes = global.to_ne_bytes();
        let g = tensor(DType::F32, &[], &bytes);
        let s = tensor(DType::F8E4M3, &[1, 4], &scales);
        assert_eq!(
            nvfp4(&tensor(DType::F8E4M3, &[1, 32], &codes), &s, &g, 1, 64),
            Err(Error::BadNvfp4Shape)
        );
        assert_eq!(
            nvfp4(&w, &tensor(DType::F8E4M3, &[4, 1], &scales), &g, 1, 64),
            Err(Error::BadNvfp4Shape)
        );
        assert_eq!(
            nvfp4(&w, &s, &tensor(DType::F32, &[1], &bytes), 1, 64),
            Err(Error::BadNvfp4Shape)
        );
        assert_eq!(
            nvfp4(&tensor(DType::U8, &[1, 32], &codes[..31]), &s, &g, 1, 64),
            Err(Error::BadNvfp4Shape)
        );
        assert_eq!(
            nvfp4(&w, &s, &tensor(DType::F32, &[], &[]), 1, 64),
            Err(Error::BadNvfp4Shape)
        );
    }

    fn map_text(ids: &str, omit: bool) -> String {
        let mut text = String::from("{");
        let count = LAYERS - usize::from(omit);
        for i in 0..count {
            if i > 0 {
                text.push(',');
            }
            text.push_str(&format!("\"{i}\":{ids}"));
        }
        text.push('}');
        text
    }

    /// Mirrors `quant_format_test.zig:50`.
    #[test]
    fn expert_metadata_is_complete_ascending_unique_keeps_at_least_eight_original_ids_and_matches_the_stored_experts()
     {
        let good = "[1,3,5,7,9,11,13,255]";
        let bad_cases = [
            "[1,3,5,7,9,11,13,13]",
            "[3,1,5,7,9,11,13,15]",
            "[1,3,5,7,9,11,13,256]",
            "[1,3]",
            "[1,3,5,7,9,11,13,1.5]",
        ];
        let good_text = map_text(good, false);
        let value: Value = serde_json::from_str(&good_text).unwrap();
        let h = parse_held(&value).unwrap();
        let slots = h.slots(0);
        assert_eq!(slots[0], -1);
        assert_eq!(slots[255], 7);
        assert_eq!(h.total(), LAYERS * 8);
        let mut names: HashSet<String> = HashSet::new();
        for l in 0..LAYERS {
            for e in [1u8, 3, 5, 7, 9, 11, 13, 255] {
                for p in ["gate_proj", "up_proj", "down_proj"] {
                    names.insert(format!(
                        "model.language_model.layers.{l}.mlp.experts.{e}.{p}.weight"
                    ));
                }
            }
        }
        assert_eq!(check_stored(&h, &names), Ok(()));
        let extra = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight";
        names.insert(extra.to_string());
        assert_eq!(check_stored(&h, &names), Err(Error::UnlistedExpert));
        names.remove(extra);
        names.remove("model.language_model.layers.39.mlp.experts.255.down_proj.weight");
        assert_eq!(check_stored(&h, &names), Err(Error::MissingExpert));

        for ids in bad_cases {
            let text = map_text(ids, false);
            let value: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(parse_held(&value), Err(Error::BadExpertMap), "{ids}");
        }
        let text = map_text(good, true);
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parse_held(&value), Err(Error::BadExpertMap));
    }

    /// Mirrors `quant_format_test.zig:85`.
    #[test]
    fn independent_scalar_reference_covers_e2m1_signs_and_e4m3_boundary_scales() {
        let values = [0.0f64, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(v, reference::fp4(i as u8));
            assert_eq!(-v, reference::fp4((i + 8) as u8));
        }
        assert_eq!(1.0 / 512.0, reference::fp8(1));
        assert_eq!(7.0 / 512.0, reference::fp8(7));
        assert_eq!(1.0 / 64.0, reference::fp8(8));
        assert_eq!(1.0, reference::fp8(0x38));
        assert_eq!(448.0, reference::fp8(0x7e));
        for code in 0..127u8 {
            assert_eq!(-reference::fp8(code), reference::fp8(code + 128));
        }
        assert_eq!(1.0, reference::round_bf16(1.00390625));
        assert_eq!(1.015625, reference::round_bf16(1.01171875));
    }

    /// Port-added: `held_metadata`, `bf16` rounding and the identity default.
    #[test]
    fn held_metadata_bf16_and_default_identity() {
        assert_eq!(held_metadata(None), Ok(Held::default()));
        assert_eq!(held_metadata(Some(&Value::Null)), Err(Error::BadExpertMap));
        let compact = serde_json::json!({"drama_head_rows": 8});
        assert_eq!(
            held_metadata(Some(&compact)),
            Err(Error::UnsupportedCompactHead)
        );
        let absent = serde_json::json!({"other": 1});
        assert_eq!(held_metadata(Some(&absent)), Ok(Held::default()));
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(bf16(-2.0), 0xc000);
        assert_eq!(bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f80_8001)), 0x3f81);
        let h = Held::default();
        assert_eq!(h.total(), LAYERS * EXPERTS);
        assert_eq!(h.slots(LAYERS - 1)[255], 255);
    }
}

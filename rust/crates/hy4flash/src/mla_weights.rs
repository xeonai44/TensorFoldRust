//! Head-local BF16 K and V projections for absorbed Hy4-flash attention.
//!
//! Port of the host pure half of `zig/src/families/hy4_flash/mla_weights.zig`
//! (141 lines): geometry constants, [`Packed`], [`Weights`] and
//! [`split_bf16`] and [`read`] (checkpoint loading, `mla_weights.zig:79`).

/// Upstream: `mla_weights.zig:5  pub const latent`.
pub const LATENT: usize = 512;
/// Upstream: `mla_weights.zig:6  pub const nope`.
pub const NOPE: usize = 192;
/// Upstream: `mla_weights.zig:7  pub const rope`.
pub const ROPE: usize = 64;
/// Upstream: `mla_weights.zig:8  pub const value_width`.
pub const VALUE_WIDTH: usize = 256;
/// Upstream: `mla_weights.zig:9  pub const query_stride`.
pub const QUERY_STRIDE: usize = NOPE + ROPE;
/// Upstream: `mla_weights.zig:10  pub const absorbed_stride`.
pub const ABSORBED_STRIDE: usize = LATENT + ROPE;
/// Upstream: `mla_weights.zig:16  pub const max_heads`.
pub const MAX_HEADS: u32 = 64;
const PER_HEAD: usize = NOPE + VALUE_WIDTH;

/// The MLA path's head range (`mla_weights.zig:12  pub const HeadRange`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadRange {
    pub first: u32,
    pub count: u32,
}

use tensorfold_core::quant::slice::{self, Span};
use tensorfold_core::quant::mlx_dequant;
use tensorfold_safetensors::DType;

/// The module's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadHy4MlaWeight,
    UnsupportedHy4MlaGeometry,
    BadHeadRange,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadHy4MlaWeight => "BadHy4MlaWeight",
            Error::UnsupportedHy4MlaGeometry => "UnsupportedHy4MlaGeometry",
            Error::BadHeadRange => "BadHeadRange",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The checkpoint's own affine `kv_b` rows for the selected heads
/// (`mla_weights.zig:18  pub const Packed`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packed {
    pub bits: u8,
    pub words: Vec<u8>,
    pub scales: Vec<u8>,
    pub biases: Vec<u8>,
}

/// Upstream: `mla_weights.zig:29  pub const Weights`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Weights {
    pub key: Vec<u16>,
    pub value: Vec<u16>,
    pub packed_rows: Option<Packed>,
}

fn bf16_word(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]])
}

fn split_bf16_words(raw: &[u8], count: usize) -> Weights {
    let key_len = count * NOPE * LATENT;
    let value_len = count * VALUE_WIDTH * LATENT;
    let mut key = vec![0u16; key_len];
    let mut value = vec![0u16; value_len];
    for head in 0..count {
        let key_start = head * PER_HEAD * LATENT;
        let value_start = key_start + NOPE * LATENT;
        for (i, item) in key[head * NOPE * LATENT..][..NOPE * LATENT]
            .iter_mut()
            .enumerate()
        {
            *item = bf16_word(raw, key_start + i);
        }
        for (i, item) in value[head * VALUE_WIDTH * LATENT..][..VALUE_WIDTH * LATENT]
            .iter_mut()
            .enumerate()
        {
            *item = bf16_word(raw, value_start + i);
        }
    }
    Weights {
        key,
        value,
        packed_rows: None,
    }
}

/// Split contiguous BF16 `kv_b` rows for the selected heads without changing
/// their values (`mla_weights.zig:64  pub fn splitBf16`).
///
/// # Errors
/// [`Error::BadHy4MlaWeight`] for zero or more than [`MAX_HEADS`] heads, or
/// bytes not exactly `count * 448 * 512 * 2` long.
pub fn split_bf16(raw: &[u8], count: usize) -> Result<Weights, Error> {
    if count == 0
        || count > MAX_HEADS as usize
        || raw.len() != count * PER_HEAD * LATENT * 2
    {
        return Err(Error::BadHy4MlaWeight);
    }
    Ok(split_bf16_words(raw, count))
}

fn split_fp32(values: &[f32], count: usize) -> Result<Weights, Error> {
    if count == 0
        || count > MAX_HEADS as usize
        || values.len() != count * PER_HEAD * LATENT
    {
        return Err(Error::BadHy4MlaWeight);
    }
    let mut key = vec![0u16; count * NOPE * LATENT];
    let mut value = vec![0u16; count * VALUE_WIDTH * LATENT];
    for head in 0..count {
        let key_start = head * PER_HEAD * LATENT;
        let value_start = key_start + NOPE * LATENT;
        for (i, item) in key[head * NOPE * LATENT..][..NOPE * LATENT]
            .iter_mut()
            .enumerate()
        {
            *item = tensorfold_core::quant::convert::bf16(values[key_start + i]);
        }
        for (i, item) in value[head * VALUE_WIDTH * LATENT..][..VALUE_WIDTH * LATENT]
            .iter_mut()
            .enumerate()
        {
            *item = tensorfold_core::quant::convert::bf16(values[value_start + i]);
        }
    }
    Ok(Weights {
        key,
        value,
        packed_rows: None,
    })
}

/// The owning rank reads only its selected heads. DFly2 reads its own BF16
/// projection when sharing target KV (upstream `mla_weights.zig:79  pub fn read`).
///
/// # Errors
/// [`Error::UnsupportedHy4MlaGeometry`], [`Error::BadHeadRange`],
/// [`Error::BadHy4MlaWeight`], or a loader refusal.
pub fn read(
    model: &crate::loader::Loaded,
    kind: crate::loader::Attention,
    layer: u32,
    range: HeadRange,
) -> Result<Weights, crate::loader::Error> {
    let index = model.attention_target_layer(kind, layer)?;
    let t = &model.config.text_config;
    let shape = t.head_shape(index);
    if t.kv_lora_rank as usize != LATENT
        || shape.non_rotary as usize != NOPE
        || shape.rotary as usize != ROPE
        || shape.value as usize != VALUE_WIDTH
    {
        return Err(Error::UnsupportedHy4MlaGeometry.into());
    }
    if range.count == 0
        || range.count > MAX_HEADS
        || range.first > shape.heads
        || range.count > shape.heads - range.first
    {
        return Err(Error::BadHeadRange.into());
    }
    let prefix = match kind {
        crate::loader::Attention::Target => "model.layers",
        crate::loader::Attention::Draft => "model.dfly_layers",
    };
    let base = format!("{prefix}.{layer}.self_attn.kv_b_proj");
    let from = range.first as usize * PER_HEAD;
    let to = from + range.count as usize * PER_HEAD;
    let span = Span { from, to };
    let rows = shape.heads as usize * PER_HEAD;
    match kind {
        crate::loader::Attention::Draft => {
            let raw = model.checkpoint.expect(
                &format!("{base}.weight"),
                DType::BF16,
                &[rows, LATENT],
            )?;
            let selected = slice::take_rows(&raw, &[span]);
            Ok(split_bf16(&selected.data, range.count as usize)?)
        }
        crate::loader::Attention::Target => {
            let word_count = LATENT * usize::from(model.bits) / 32;
            let words = model.checkpoint.expect(
                &format!("{base}.weight"),
                DType::U32,
                &[rows, word_count],
            )?;
            let scales = model.checkpoint.expect(
                &format!("{base}.scales"),
                DType::BF16,
                &[rows, LATENT / 64],
            )?;
            let biases = model.checkpoint.expect(
                &format!("{base}.biases"),
                DType::BF16,
                &[rows, LATENT / 64],
            )?;
            let w_rows = slice::take_rows(&words, &[span]);
            let s_rows = slice::take_rows(&scales, &[span]);
            let b_rows = slice::take_rows(&biases, &[span]);
            let dequant = mlx_dequant::dequant(
                &w_rows.tensor(),
                &s_rows.tensor(),
                &b_rows.tensor(),
                64,
            )
            .map_err(|_| crate::loader::Error::Quant)?;
            let mut out = split_fp32(&dequant, range.count as usize)?;
            out.packed_rows = Some(Packed {
                bits: model.bits,
                words: w_rows.data.into_owned(),
                scales: s_rows.data.into_owned(),
                biases: b_rows.data.into_owned(),
            });
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: mla_weights.zig:127 "splitBf16 enforces the MLA head range and
    /// splits one head exactly".
    #[test]
    fn split_bf16_enforces_mla_head_range_and_splits_one_head_exactly() {
        assert_eq!(split_bf16(&[], 0), Err(Error::BadHy4MlaWeight));
        assert_eq!(
            split_bf16(&[], MAX_HEADS as usize + 1),
            Err(Error::BadHy4MlaWeight)
        );
        let mut raw = vec![0u8; PER_HEAD * LATENT * 2];
        for i in 0..PER_HEAD * LATENT {
            let word = (i as u16).wrapping_mul(7);
            raw[2 * i..2 * i + 2].copy_from_slice(&word.to_le_bytes());
        }
        let w = split_bf16(&raw, 1).unwrap();
        assert_eq!(w.key.len(), NOPE * LATENT);
        assert_eq!(w.value.len(), VALUE_WIDTH * LATENT);
        for (i, &got) in w.key.iter().enumerate() {
            assert_eq!(got, (i as u16).wrapping_mul(7));
        }
        for (i, &got) in w.value.iter().enumerate() {
            assert_eq!(got, ((NOPE * LATENT + i) as u16).wrapping_mul(7));
        }
        assert!(w.packed_rows.is_none());
    }

    /// Port-added: a payload one word off the required span is refused.
    #[test]
    fn port_added_split_refuses_wrong_byte_length() {
        let raw = vec![0u8; PER_HEAD * LATENT * 2 + 2];
        assert_eq!(split_bf16(&raw, 1), Err(Error::BadHy4MlaWeight));
    }
}

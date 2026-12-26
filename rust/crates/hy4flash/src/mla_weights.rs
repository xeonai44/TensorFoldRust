//! Head-local BF16 K and V projections for absorbed Hy4-flash attention.
//!
//! Port of the host pure half of `zig/src/families/hy4_flash/mla_weights.zig`
//! (141 lines): geometry constants, [`Packed`], [`Weights`] and
//! [`split_bf16`]. [`read`] (checkpoint loading, `mla_weights.zig:79`) is not
//! ported because the Hy4 checkpoint loader is absent.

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

/// The module's refusals reached by the ported half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadHy4MlaWeight,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadHy4MlaWeight")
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

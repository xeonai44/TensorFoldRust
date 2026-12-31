//! Keyed CUDA draws and raw BF16 argmax reuse the maintained images; readback
//! contains token IDs only.
//!
//! Port of the host buffer-size arithmetic of
//! `zig/src/families/qwen4/cuda_draw.zig` (104 lines): `Drawer::bytes`
//! (upstream `:21`). `C.sample.Rule` is the 32-byte extern rule
//! (`zig/src/cuda/sample.zig:25`, `@sizeOf(Rule) == 32`); the `Drawer`
//! device struct (module/function loads, argument packing, launches,
//! download) rides the unported CUDA device tranche.

/// The CUDA sample rule's byte size (`zig/src/cuda/sample.zig:17 Rule`:
/// seed u64, inv_t/top_p/near/min_log f32, top_k u32 and pad u32 = 32 bytes).
pub const RULE_BYTES: usize = 32;

/// The CUDA draw's refusal (upstream's `error.Qwen4DrawShape`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4DrawShape;

impl std::fmt::Display for Qwen4DrawShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Qwen4DrawShape")
    }
}

impl std::error::Error for Qwen4DrawShape {}

/// The draw buffers' bytes: the metadata rows (`Rule` plus the position word
/// and grammar mask words) plus the output rows and streams.
///
/// Upstream: `cuda_draw.zig:21  pub fn bytes`.
///
/// # Errors
/// [`Qwen4DrawShape`] for a zero/oversized vocabulary, rows or streams, or
/// `rows > i32::MAX / vocab`.
pub fn draw_bytes(vocab: usize, rows: usize, streams: usize) -> Result<usize, Qwen4DrawShape> {
    if vocab == 0
        || rows == 0
        || rows > 128
        || streams == 0
        || streams > 128
        || rows > i32::MAX as usize / vocab
    {
        return Err(Qwen4DrawShape);
    }
    let words = vocab.div_ceil(32);
    let metadata = rows
        .checked_mul(
            RULE_BYTES
                .checked_add(4)
                .and_then(|v| v.checked_add(words.checked_mul(4)?))
                .ok_or(Qwen4DrawShape)?,
        )
        .ok_or(Qwen4DrawShape)?;
    metadata
        .checked_add(
            rows.checked_add(streams)
                .and_then(|v| v.checked_mul(4))
                .ok_or(Qwen4DrawShape)?,
        )
        .ok_or(Qwen4DrawShape)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the CUDA draw bytes follow upstream's `rows * (Rule +
    /// position + mask words) + (rows + streams) * 4` formula and its shape
    /// gates.
    #[test]
    fn cuda_draw_bytes_cover_rule_position_mask_and_outputs() {
        // vocab 33 -> 2 mask words; 2 rows: 2*(32+4+8) + (2+3)*4 = 88 + 20 = 108
        assert_eq!(draw_bytes(33, 2, 3), Ok(108));
        assert_eq!(draw_bytes(32, 1, 1), Ok(32 + 4 + 4 + 8));
        assert_eq!(draw_bytes(0, 1, 1), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(1, 0, 1), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(1, 129, 1), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(1, 1, 0), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(1, 1, 129), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(1 << 30, 2, 1), Err(Qwen4DrawShape));
        // vocab 1024 -> 32 mask words; 2 rows: 2*(32+4+128) + (2+1)*4 = 340
        assert_eq!(draw_bytes(1024, 2, 1), Ok(340));
    }
}

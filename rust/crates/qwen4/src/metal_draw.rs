//! Keyed Metal draws and raw BF16 argmax reuse the maintained images;
//! readback contains token IDs only.
//!
//! Port of `zig/src/families/qwen4/metal_draw.zig` (122 lines) — the host
//! arithmetic `draw_bytes`; the `Drawer` device struct rides the Metal
//! device tranche.

/// The draw's refusal (upstream's `error.Qwen4DrawShape`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4DrawShape;

impl std::fmt::Display for Qwen4DrawShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Qwen4DrawShape")
    }
}

impl std::error::Error for Qwen4DrawShape {}

/// The draw buffers' bytes: the metadata words and one u32 a row plus the
/// streams (upstream metal_draw.zig:119 drawBytes).
pub fn draw_bytes(vocab: usize, rows: usize, streams: usize) -> Result<usize, Qwen4DrawShape> {
    if vocab == 0
        || rows == 0
        || rows > 128
        || streams == 0
        || streams > 128
        || rows > u32::MAX as usize / vocab
    {
        return Err(Qwen4DrawShape);
    }
    rows.checked_mul(1 + vocab.div_ceil(32))
        .and_then(|v| v.checked_add(rows.checked_add(streams)?))
        .and_then(|v| v.checked_mul(4))
        .ok_or(Qwen4DrawShape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_draw_bytes_cover_the_metadata_and_the_rows_plus_the_streams() {
        // upstream's mapped_admission_test.zig exercises drawBytes; this walk pins the formula and refusals
        assert_eq!(draw_bytes(32, 4, 2), Ok((4 * (1 + 1) + (4 + 2)) * 4));
        assert_eq!(draw_bytes(33, 1, 1), Ok(((1 + 2) + 2) * 4));
        assert_eq!(draw_bytes(0, 1, 1), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(1, 0, 1), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(1, 129, 1), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(1, 1, 129), Err(Qwen4DrawShape));
        assert_eq!(draw_bytes(u32::MAX as usize, 2, 1), Err(Qwen4DrawShape));
    }
}

//! Qwen27 projection scheduling by device and prompt width.
//!
//! Port of `zig/src/families/qwen27/quant_schedule.zig` (28 lines).

use tensorfold_core::lane_projection as lane;

/// Whether prompt chunks take one dispatch a projection
/// (`Kernels.long_prompt`): Ultras with tensor units only.
pub fn long_prompt(name: &str, tensor_units: bool) -> bool {
    tensor_units && name.ends_with(" Ultra")
}

/// Whether a reg projection's `rows` take its long key: prompt rows past
/// [`lane::REG_ROWS`] on a [`long_prompt`] chip.
pub fn long_key(long_prompt: bool, prompt: bool, rows: u32) -> bool {
    long_prompt && prompt && rows as usize > lane::REG_ROWS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk: long prompt dispatches only on an Ultra with tensor
    /// units.
    #[test]
    fn long_prompt_dispatches_only_on_an_ultra_with_tensor_units() {
        assert!(long_prompt("Apple M5 Ultra", true));
        assert!(!long_prompt("Apple M5 Max", true));
        assert!(!long_prompt("Apple M5 Pro", true));
        assert!(!long_prompt("Apple M3 Ultra", false));
    }

    /// Upstream's walk: only prompt chunks past 128 rows take the long key.
    #[test]
    fn only_prompt_chunks_past_128_rows_take_the_long_key() {
        assert!(long_key(true, true, 129));
        assert!(long_key(true, true, 2048));
        assert!(!long_key(true, true, 128));
        assert!(!long_key(true, false, 2048));
        assert!(!long_key(false, true, 2048));
    }
}

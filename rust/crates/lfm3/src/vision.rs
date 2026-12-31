//! LFM3-VL vision tower host geometry: the image-token budget guard and the
//! device scratch bytes for one bounded image pass.
//!
//! Port of the host helpers of `zig/src/families/lfm3/vision.zig`: `scratchBytes`
//! (`:16`) and the `max_tokens` guard of `Vision.load` (`:45`). The Metal tower
//! buffers, kernels and image pass stay device-bound gaps.

/// Most image tokens one tower open admits (`vision.zig:45`).
pub const MAX_TOKENS: u32 = 16_384;

/// The module's refusal (upstream `error.InvalidLfm3ImageBudget`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidLfm3ImageBudget,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::InvalidLfm3ImageBudget => "InvalidLfm3ImageBudget",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The `Vision.load` image-token guard (`vision.zig:45`): `max_tokens` must be
/// 1..=16384.
///
/// # Errors
/// [`Error::InvalidLfm3ImageBudget`] outside that range.
pub fn admit_max_tokens(max_tokens: u32) -> Result<(), Error> {
    if max_tokens == 0 || max_tokens > MAX_TOKENS {
        Err(Error::InvalidLfm3ImageBudget)
    } else {
        Ok(())
    }
}

/// Device scratch excluding checkpoint weights and the caller-owned projected
/// output rows.
///
/// Upstream: `vision.zig:16  pub fn scratchBytes`.
#[must_use]
pub fn scratch_bytes(max_tokens: u32) -> u64 {
    // The allocations in `Vision.load` (`vision.zig:55-63`): p = max_tokens * 4
    // patches, then patches/hidden-norm/conv/kv/ffn scratch and the projected
    // rows. Every patch buffer is bf16.
    const PATCH_FLOATS: u64 = 1536 + 5 * 1024 + 3072 + 2 * 512 + 3 * 2560;
    u64::from(max_tokens) * (4 * 2 * PATCH_FLOATS + 4096 * 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the formula equals the sum of every buffer `Vision.load`
    /// allocates (`vision.zig:55-63`), omits the caller-owned output, and
    /// scales linearly over the whole admitted and overflowing u32 range.
    #[test]
    fn scratch_bytes_matches_the_vision_load_allocations_and_scales() {
        for max_tokens in [1u32, 64, 256, 4096, MAX_TOKENS, u32::MAX] {
            let p = u64::from(max_tokens) * 4;
            let patches = p * 1536 * 2;
            let hidden = 5 * p * 1024 * 2;
            let bcx = p * 3072 * 2;
            let kv = 2 * p * 512 * 2;
            let ffn = 3 * p * 2560 * 2;
            let projected = u64::from(max_tokens) * 4096 * 2;
            let allocated = patches + hidden + bcx + kv + ffn + projected;
            assert_eq!(allocated, scratch_bytes(max_tokens));
            assert_eq!(
                u64::from(max_tokens) * scratch_bytes(1),
                scratch_bytes(max_tokens)
            );
        }
        assert_eq!(scratch_bytes(0), 0);
        assert_eq!(scratch_bytes(256), 39_845_888);
        assert_eq!(scratch_bytes(MAX_TOKENS), 2_550_136_832);
    }

    /// Port-added: the `Vision.load` guard admits 1..=16384 image tokens and
    /// refuses 0, over-budget and extreme values with the upstream name.
    #[test]
    fn image_token_budget_admits_one_to_16384_and_refuses_others() {
        for tokens in [1u32, 64, 256, 4096, MAX_TOKENS] {
            assert_eq!(admit_max_tokens(tokens), Ok(()));
        }
        for tokens in [0u32, MAX_TOKENS + 1, 100_000, u32::MAX] {
            assert_eq!(admit_max_tokens(tokens), Err(Error::InvalidLfm3ImageBudget));
        }
        assert_eq!(
            Error::InvalidLfm3ImageBudget.name(),
            "InvalidLfm3ImageBudget"
        );
        assert_eq!(
            Error::InvalidLfm3ImageBudget.to_string(),
            "InvalidLfm3ImageBudget"
        );
    }
}

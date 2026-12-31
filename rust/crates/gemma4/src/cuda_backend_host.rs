//! Host-side greedy grammar pick for Gemma 4's CUDA backend: the first
//! largest allowed token, with non-finite logits refused.
//!
//! Port of `zig/src/families/gemma4/cuda_backend.zig:551-584` (`pickAllowed`
//! and its inline walk). The CUDA streams, vtable, device draws and state
//! captures stay unported device gaps.

/// Why a greedy pick was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickError {
    /// Upstream `error.InvalidGrammarMasks`: no allowed token in the row.
    InvalidGrammarMasks,
    /// Upstream `error.NonFiniteLogits`: a row value is not finite.
    NonFiniteLogits,
}

impl std::fmt::Display for PickError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PickError::InvalidGrammarMasks => "InvalidGrammarMasks",
            PickError::NonFiniteLogits => "NonFiniteLogits",
        })
    }
}

impl std::error::Error for PickError {}

/// `tf_round_bf16_argmax`'s pick among `mask`'s allowed tokens: the first
/// largest; a non-finite logit is an error
/// (`cuda_backend.zig:552  fn pickAllowed`).
///
/// Labelled adaptation: a mask word past the given slice allows no token
/// instead of indexing out of bounds; every value is still checked for
/// finiteness first, as upstream scans the whole row.
///
/// # Errors
/// [`PickError::NonFiniteLogits`] when any logit is non-finite, or
/// [`PickError::InvalidGrammarMasks`] when no token is allowed.
pub fn pick_allowed(row: &[u16], mask: &[u32]) -> Result<u32, PickError> {
    let mut best: f32 = 0.0;
    let mut id: Option<u32> = None;
    for (t, &bits) in row.iter().enumerate() {
        let v = f32::from_bits(u32::from(bits) << 16);
        if !v.is_finite() {
            return Err(PickError::NonFiniteLogits);
        }
        let Some(word) = mask.get(t / 32) else {
            continue;
        };
        if (word >> (t % 32)) & 1 == 0 {
            continue;
        }
        if id.is_none() || v > best {
            best = v;
            id = Some(u32::try_from(t).map_err(|_| PickError::InvalidGrammarMasks)?);
        }
    }
    id.ok_or(PickError::InvalidGrammarMasks)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// bf16 bits of `f`, the top 16 bits of its f32 form
    /// (`cuda_backend.zig:568  bf.of`).
    fn bf(f: f32) -> u16 {
        (f.to_bits() >> 16) as u16
    }

    /// Mirrors `cuda_backend.zig:567` test "a greedy pick under a grammar:
    /// the first largest allowed token, refusals by name".
    #[test]
    fn a_greedy_pick_under_a_grammar_is_the_first_largest_allowed_token() {
        let mut row = [bf(0.5); 64];
        row[3] = bf(9.0);
        row[40] = bf(2.0);
        row[41] = bf(2.0);
        let mut mask = [0u32, (1 << 8) | (1 << 9)]; // tokens 40 and 41
        assert_eq!(Ok(40), pick_allowed(&row, &mask));
        mask[0] = 1 << 3;
        assert_eq!(Ok(3), pick_allowed(&row, &mask));
        assert_eq!(
            Err(PickError::InvalidGrammarMasks),
            pick_allowed(&row, &[0, 0])
        );
        row[10] = 0xFF80; // -inf, even where the grammar refuses it
        assert_eq!(Err(PickError::NonFiniteLogits), pick_allowed(&row, &mask));
    }

    /// Port-added: a short mask allows no token past its words, negative
    /// accepted logits still pick the largest, and NaN is refused.
    #[test]
    fn short_masks_negative_logits_and_nan_refusals_follow_the_safe_rule() {
        let mut row = [bf(-2.0); 70];
        row[0] = bf(-1.0);
        assert_eq!(Ok(0), pick_allowed(&row, &[1]));
        assert_eq!(
            Err(PickError::InvalidGrammarMasks),
            pick_allowed(&row, &[0])
        );
        row[69] = bf(-0.5);
        assert_eq!(Ok(69), pick_allowed(&row, &[0, 0, 1 << 5]));
        assert_eq!(
            Err(PickError::InvalidGrammarMasks),
            pick_allowed(&row, &[0, 0])
        );
        row[66] = bf(-3.0);
        assert_eq!(Ok(66), pick_allowed(&row, &[0, 0, 1 << 2]));
        row[2] = 0x7FC0; // quiet NaN, even where the grammar refuses it
        assert_eq!(
            Err(PickError::NonFiniteLogits),
            pick_allowed(&row, &[1 << 2])
        );
    }
}

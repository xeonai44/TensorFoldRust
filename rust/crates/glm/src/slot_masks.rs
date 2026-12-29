//! Structured-output mask staging for single-Mac GLM-5.3-Flash slots:
//! the host half of `zig/src/families/glm/slot_masks.zig` (`supported`
//! at :13 and pure host `stageBits` at :19). The grammar bits object
//! (`grammarBits`/`stage`/`firstMasked`/`heldTokens`) needs the Metal
//! mask pipeline and the slot engine and stays device-bound with the
//! rest of `slots.rs`.

/// One stream's rows in a shared window: its pending token, then the
/// drafts the slot holds, then host drafts, plus its optional grammar
/// rows (`masks`: empty means free).
///
/// Upstream: `slots.zig:17  Win`. Defined here so the host staging half
/// does not depend on the Metal-gated slots module; `slots` re-exports it.
#[derive(Clone, Debug)]
pub struct Win<'w> {
    pub slot: u32,
    pub pending: u32,
    pub held: u32,
    pub tokens: &'w [u32],
    pub masks: &'w [u32],
}

/// Why structured mask staging refused (upstream
/// `error.InvalidGrammarMasks`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskError {
    InvalidGrammarMasks,
}

impl std::fmt::Display for MaskError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidGrammarMasks")
    }
}

impl std::error::Error for MaskError {}

/// Whether structured output is enabled for this engine (one Mac only; a
/// speed-up pair refuses grammars).
///
/// Upstream: `slot_masks.zig:13  pub fn supported`.
#[must_use]
pub fn supported(is_pair: bool) -> bool {
    !is_pair
}

/// Pure host bit staging for `wins`: validates mask lengths and total
/// rows before writing `out` (false if all free).
///
/// Upstream: `slot_masks.zig:19  pub fn stageBits`.
///
/// # Errors
/// [`MaskError::InvalidGrammarMasks`] when a constrained window's mask
/// length is not `rows * words`, when the windows' rows exceed `max_rows`,
/// or when `out` is shorter than `total * words`.
pub fn stage_bits(
    words: usize,
    max_rows: usize,
    wins: &[Win<'_>],
    out: &mut [u32],
) -> Result<bool, MaskError> {
    let mut any = false;
    let mut total: usize = 0;
    for w in wins {
        let rows = 1 + w.held as usize + w.tokens.len();
        if total + rows > max_rows {
            return Err(MaskError::InvalidGrammarMasks);
        }
        if !w.masks.is_empty() {
            if w.masks.len() != rows * words {
                return Err(MaskError::InvalidGrammarMasks);
            }
            any = true;
        }
        total += rows;
    }
    if !any {
        return Ok(false);
    }
    if out.len() < total * words {
        return Err(MaskError::InvalidGrammarMasks);
    }
    let mut row: usize = 0;
    for w in wins {
        let rows = 1 + w.held as usize + w.tokens.len();
        let dst = &mut out[row * words..][..rows * words];
        if w.masks.is_empty() {
            // a free stream beside a grammar's: every token allowed
            dst.fill(0xffff_ffff);
        } else {
            dst.copy_from_slice(w.masks);
        }
        row += rows;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `zig/tests/glm_metal_structures_host.zig:187  test "GLM Metal
    /// structures: single-Mac supported and pair refused"`.
    #[test]
    fn glm_metal_structures_single_mac_supported_and_pair_refused() {
        assert!(supported(false));
        assert!(!supported(true));
    }

    /// Mirrors `zig/tests/glm_metal_structures_host.zig:192  test "GLM Metal
    /// structures: stageBits handles all-free, mixed constrained/free, and
    /// invalid inputs"`.
    #[test]
    fn glm_metal_structures_stage_bits_handles_all_free_mixed_constrained_free_and_invalid_inputs() {
        let words: usize = 2;
        let mut out = [0xAAAA_AAAAu32; 16 * 2];

        // All-free windows leave the staging buffer untouched and return false.
        let free_wins = [
            Win {
                slot: 0,
                pending: 1,
                held: 2,
                tokens: &[],
                masks: &[],
            },
            Win {
                slot: 1,
                pending: 2,
                held: 0,
                tokens: &[3, 4],
                masks: &[],
            },
        ];
        assert!(!stage_bits(words, 16, &free_wins, &mut out).unwrap());
        assert_eq!(0xAAAA_AAAAu32, out[0]);

        // Mixed: free stream (2 rows) + constrained stream (3 rows) + free stream (1 row).
        let m0 = [
            0x0001_0002u32,
            0x0003_0004,
            0x0005_0006,
            0x0007_0008,
            0x0009_000A,
            0x000B_000C,
        ];
        let mixed = [
            Win {
                slot: 0,
                pending: 1,
                held: 1,
                tokens: &[],
                masks: &[],
            },
            Win {
                slot: 1,
                pending: 2,
                held: 1,
                tokens: &[9],
                masks: &m0,
            },
            Win {
                slot: 2,
                pending: 3,
                held: 0,
                tokens: &[],
                masks: &[],
            },
        ];
        assert!(stage_bits(words, 16, &mixed, &mut out).unwrap());
        for w in &out[0..2 * words] {
            assert_eq!(0xffff_ffffu32, *w);
        }
        assert_eq!(&m0, &out[2 * words..5 * words]);
        for w in &out[5 * words..6 * words] {
            assert_eq!(0xffff_ffffu32, *w);
        }

        // Invalid mask word count fails before writing.
        out.fill(0x5555_5555);
        let bad_len = [Win {
            slot: 0,
            pending: 1,
            held: 1,
            tokens: &[],
            masks: &[1, 2, 3],
        }];
        assert_eq!(
            Err(MaskError::InvalidGrammarMasks),
            stage_bits(words, 16, &bad_len, &mut out)
        );
        assert_eq!(0x5555_5555u32, out[0]);

        // Row overflow fails cleanly.
        let overflow = [
            Win {
                slot: 0,
                pending: 1,
                held: 8,
                tokens: &[],
                masks: &[],
            },
            Win {
                slot: 1,
                pending: 2,
                held: 8,
                tokens: &[],
                masks: &m0,
            },
        ];
        assert_eq!(
            Err(MaskError::InvalidGrammarMasks),
            stage_bits(words, 16, &overflow, &mut out)
        );
    }

    /// Port-added: staging rejects a short output buffer before writing,
    /// accepts an exact max_rows boundary and a constrained row with no
    /// extra rows, and validates the mask length against every row type
    /// (pending + held + host tokens).
    #[test]
    fn stage_bits_checks_output_bounds_and_exact_row_boundaries() {
        let words = 2;
        let m = [1u32, 2, 3, 4, 5, 6];
        let exact = [Win {
            slot: 4,
            pending: 9,
            held: 1,
            tokens: &[7],
            masks: &m,
        }];
        let mut out = [0u32; 8];
        // total = 1 + 1 + 1 = 3 rows, max_rows 3 accepted
        assert!(stage_bits(words, 3, &exact, &mut out).unwrap());
        assert_eq!(m, out[0..6]);
        assert_eq!(0, out[6]);
        // one row over max_rows refused
        assert_eq!(
            Err(MaskError::InvalidGrammarMasks),
            stage_bits(words, 2, &exact, &mut out)
        );
        // out too short (needs 6 words) refused before writing anything
        let mut short = [0x1111_1111u32; 5];
        assert_eq!(
            Err(MaskError::InvalidGrammarMasks),
            stage_bits(words, 3, &exact, &mut short)
        );
        assert!(short.iter().all(|&w| w == 0x1111_1111));
        // zero words: no non-empty mask can satisfy rows * 0, so all-free
        let free = [Win {
            slot: 0,
            pending: 0,
            held: 0,
            tokens: &[],
            masks: &[],
        }];
        assert!(!stage_bits(0, 1, &free, &mut []).unwrap());
    }
}

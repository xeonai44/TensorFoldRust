//! Sampling admission rejects invalid positions, rules and empty grammar
//! rows before any metadata upload.
//!
//! Port of `zig/src/families/qwen4/draw_inputs.zig` (28 lines). The grammar
//! mask is checked for real vocabulary bits only: the padding bits of the
//! last word never turn an empty row into an allowed one.

use tensorfold_engine::Sampling;

/// The draw admission's refusals (upstream's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawError {
    Qwen4DrawPosition,
    Qwen4DrawRule,
    Qwen4DrawMask,
    Qwen4EmptyDrawMask,
}

impl std::fmt::Display for DrawError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DrawError::Qwen4DrawPosition => "Qwen4DrawPosition",
            DrawError::Qwen4DrawRule => "Qwen4DrawRule",
            DrawError::Qwen4DrawMask => "Qwen4DrawMask",
            DrawError::Qwen4EmptyDrawMask => "Qwen4EmptyDrawMask",
        })
    }
}

impl std::error::Error for DrawError {}

/// Admit a draw's inputs (upstream draw_inputs.zig:3 check): every position
/// positive and inside i32; the rule finite and in range when one rode; and
/// a grammar mask, when present, exactly one word a position per row with
/// at least one real bit a row.
pub fn check(
    vocab: usize,
    positions: &[u64],
    sampling: Option<&Sampling>,
    bits: &[u32],
) -> Result<(), DrawError> {
    for p in positions {
        if *p == 0 || *p > i32::MAX as u64 {
            return Err(DrawError::Qwen4DrawPosition);
        }
    }
    if let Some(s) = sampling {
        if !s.temperature.is_finite()
            || s.temperature < 0.0
            || !s.top_p.is_finite()
            || s.top_p < 0.0
            || s.top_p > 1.0
            || !s.min_p.is_finite()
            || s.min_p < 0.0
            || s.min_p > 1.0
        {
            return Err(DrawError::Qwen4DrawRule);
        }
    }
    if bits.is_empty() {
        return Ok(());
    }
    if vocab == 0 {
        return Err(DrawError::Qwen4DrawMask);
    }
    let words = vocab.div_ceil(32);
    if bits.len() != positions.len() * words {
        return Err(DrawError::Qwen4DrawMask);
    }
    for r in 0..positions.len() {
        let mut any = false;
        for (i, b) in bits[r * words..][..words].iter().enumerate() {
            let valid: u32 = if i + 1 == words && vocab % 32 != 0 {
                (1u32 << (vocab % 32)) - 1
            } else {
                u32::MAX
            };
            any = any || b & valid != 0;
        }
        if !any {
            return Err(DrawError::Qwen4EmptyDrawMask);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_bits_cannot_turn_an_empty_vocabulary_mask_into_an_allowed_row() {
        // upstream draw_inputs.zig:13's test
        let rule = Sampling {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            ..Sampling::default()
        };
        assert_eq!(check(33, &[1], Some(&rule), &[0, 1]), Ok(()));
        assert_eq!(
            check(33, &[1], None, &[0, 2]),
            Err(DrawError::Qwen4EmptyDrawMask)
        );
        assert_eq!(check(33, &[0], None, &[]), Err(DrawError::Qwen4DrawPosition));
        let nan = Sampling {
            temperature: f64::NAN,
            ..rule
        };
        assert_eq!(check(33, &[1], Some(&nan), &[]), Err(DrawError::Qwen4DrawRule));
    }
}

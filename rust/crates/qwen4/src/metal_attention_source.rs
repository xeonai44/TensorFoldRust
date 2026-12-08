//! The generated QSA Metal source's geometry knobs.
//!
//! Port of `zig/src/families/qwen4/metal_attention_source.zig` (103 lines)
//! — the host constants and the geometry gate. The source-text generation
//! (its `source`/`files` over the embedded kernel text) rides the Metal
//! source tranche.

use crate::cuda_attention::{AttentionError, Geometry};

/// The prompt's parts a round splits into (upstream
/// metal_attention_source.zig:6 parts).
pub const PARTS: usize = 16;

/// The Metal geometry's gate: the QSA bounds plus the index budget the
/// Metal selector reads (upstream metal_attention_source.zig:24 validate).
pub fn validate(g: Geometry) -> Result<(), AttentionError> {
    g.validate()?;
    if g.top > 512 {
        return Err(AttentionError::Qwen4AttentionShape);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g(top: usize) -> Geometry {
        Geometry {
            heads: 24,
            kv: 4,
            index_heads: 4,
            index_dim: 128,
            rotary: 64,
            ratio: 4,
            top,
        }
    }

    #[test]
    fn the_index_budget_is_the_metal_gates_extra_rule() {
        assert_eq!(validate(g(512)), Ok(()));
        assert_eq!(validate(g(513)), Err(AttentionError::Qwen4AttentionShape));
        assert_eq!(PARTS, 16);
    }
}

//! Native QSA uses the inference command session for compute and
//! token-major cache blits in one ordered buffer.
//!
//! Port of `zig/src/families/qwen4/metal_attention.zig` (131 lines) — the
//! host half: the eighteen buffers' sizes from the generated source's
//! geometry and the QSA table. The `Kernels` struct rides the Metal device
//! tranche with the command session.

use crate::cuda_attention::{self, AttentionError, Call, Geometry};
use crate::metal_attention_source;

/// The eighteen buffers' sizes and the score row stride (upstream
/// metal_attention.zig:8 Sizes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub bytes: [usize; 18],
    pub score_stride: usize,
}

/// Every buffer's bytes for a call (upstream metal_attention.zig:9 sizes).
pub fn sizes(g: Geometry, p: Call) -> Result<Sizes, AttentionError> {
    metal_attention_source::validate(g)?;
    let z = cuda_attention::sizes(g, p)?;
    let part = p
        .rows
        .checked_mul(g.heads)
        .and_then(|n| n.checked_mul(metal_attention_source::PARTS))
        .ok_or(AttentionError::Qwen4AttentionShape)?;
    Ok(Sizes {
        score_stride: z.score_stride,
        bytes: [
            z.bytes[0],
            1024,
            1024,
            g.index_dim * 4,
            g.index_dim * 4,
            (3 + g.rotary / 2) * 4,
            z.bytes[7],
            p.rows
                .checked_mul(g.kv)
                .and_then(|n| n.checked_mul(512))
                .ok_or(AttentionError::Qwen4AttentionShape)?,
            z.bytes[8],
            z.bytes[9],
            z.bytes[10],
            z.bytes[11],
            z.bytes[12],
            z.bytes[13],
            z.bytes[14],
            part.checked_mul(256 * 4)
                .ok_or(AttentionError::Qwen4AttentionShape)?,
            part.checked_mul(2 * 4)
                .ok_or(AttentionError::Qwen4AttentionShape)?,
            z.bytes[20],
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_metal_sizes_keep_the_qsa_table_and_add_the_generated_parts() {
        // upstream carries no test in the host half; the walk pins the
        // mapping against the QSA table
        let g = Geometry {
            heads: 24,
            kv: 4,
            index_heads: 4,
            index_dim: 128,
            rotary: 64,
            ratio: 4,
            top: 2,
        };
        let p = Call {
            rows: 8,
            start: 0,
            capacity: 64,
            eps: 1e-6,
            gate: true,
        };
        let z = cuda_attention::sizes(g, p).unwrap();
        let m = sizes(g, p).unwrap();
        assert_eq!(m.score_stride, z.score_stride);
        assert_eq!(m.bytes[0], z.bytes[0]);
        assert_eq!(m.bytes[1], 1024);
        assert_eq!(m.bytes[5], (3 + g.rotary / 2) * 4);
        assert_eq!(m.bytes[7], 8 * 4 * 512);
        assert_eq!(m.bytes[15], 8 * 24 * 16 * 256 * 4);
        assert_eq!(m.bytes[16], 8 * 24 * 16 * 2 * 4);
        // the index budget gates it
        let over = Geometry { top: 513, ..g };
        assert_eq!(sizes(over, p), Err(AttentionError::Qwen4AttentionShape));
    }
}

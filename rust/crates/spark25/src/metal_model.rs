//! Host-only glue enumeration and prompt-attention source header for
//! Spark2.5's Metal model.
//!
//! Port of the host-portable subset of
//! `zig/src/families/spark25/metal_model.zig` (172 lines): `glue_names` and
//! `Glue` (`:22`-`:23`), the `pipe` index mapping (`:146`-`:148`) and the
//! define-header half of `attentionSource` (`:168`-`:172`). Device setup,
//! checkpoint buffers, pipeline compilation and sampling sources stay
//! device-bound.

use crate::config::{HEAD_DIM, SCALE, SPARK4B, WINDOW};
use crate::metal_state::sliding_ring;

/// The glue shader entry-point names in `Model.glue` order
/// (`metal_model.zig:22  pub const glue_names`).
pub const GLUE_NAMES: [&str; 17] = [
    "sp_embed",
    "sp_embed_bf16",
    "sp_norm",
    "sp_add",
    "sp_add_norm",
    "sp_prep",
    "sp_gate",
    "sp_gelu_gu",
    "sp_decode_vec",
    "sp_merge_vec",
    "sp_argmax",
    "sp_matvec_1",
    "sp_matvec_2",
    "sp_matvec_4",
    "sp_matvec_8",
    "sp_matvec_16",
    "sp_matvec_32",
];

/// `metal_model.zig:23  pub const Glue`, in `GLUE_NAMES` order (its backing
/// integer is the pipeline slot).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Glue {
    Embed = 0,
    EmbedBf16 = 1,
    Norm = 2,
    Add = 3,
    AddNorm = 4,
    Prep = 5,
    Gate = 6,
    GeluGu = 7,
    DecodeVec = 8,
    MergeVec = 9,
    Argmax = 10,
    Matvec1 = 11,
    Matvec2 = 12,
    Matvec4 = 13,
    Matvec8 = 14,
    Matvec16 = 15,
    Matvec32 = 16,
}

impl Glue {
    /// Every glue variant in declaration order.
    pub const ALL: [Glue; 17] = [
        Glue::Embed,
        Glue::EmbedBf16,
        Glue::Norm,
        Glue::Add,
        Glue::AddNorm,
        Glue::Prep,
        Glue::Gate,
        Glue::GeluGu,
        Glue::DecodeVec,
        Glue::MergeVec,
        Glue::Argmax,
        Glue::Matvec1,
        Glue::Matvec2,
        Glue::Matvec4,
        Glue::Matvec8,
        Glue::Matvec16,
        Glue::Matvec32,
    ];

    /// The shader name at this variant's slot (`pipe` indexes `m.glue`).
    #[must_use]
    pub fn name(self) -> &'static str {
        GLUE_NAMES[self as usize]
    }

    /// The variant of `GLUE_NAMES[index]`, if in range.
    #[must_use]
    pub fn from_index(index: usize) -> Option<Glue> {
        Glue::ALL.get(index).copied()
    }
}

/// The define header `attentionSource` prepends to the attention body
/// (`metal_model.zig:171`).
///
/// Labelled adaptation: the body is supplied by the caller (the Metal
/// fragment preprocessor is device-bound); `SCALE` uses Rust's shortest
/// scientific rendering, which matches Zig's `{e}` for `0.0625` (`6.25e-2`).
#[must_use]
pub fn attention_header(sliding: bool) -> String {
    let geo = SPARK4B;
    let window = if sliding { WINDOW } else { 0 };
    let ring = if sliding { sliding_ring() } else { 0 };
    format!(
        "#define DH {HEAD_DIM}\n#define NQ {}\n#define G {}\n#define KVH {}\n#define WINDOW {window}\n#define RING {ring}\n#define SCALE {SCALE:e}f\n",
        geo.query_heads,
        geo.query_heads / geo.kv_heads,
        geo.kv_heads,
    )
}

/// `attentionSource`'s source text with a caller-supplied body
/// (`metal_model.zig:171`).
#[must_use]
pub fn attention_source(sliding: bool, body: &str) -> String {
    format!("{}{body}", attention_header(sliding))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: `metal_model.zig` has no inline test; this pins glue
    /// names/indices, the enum backing integers, and both attention headers.
    #[test]
    fn glue_names_and_attention_headers_match_upstream() {
        assert_eq!(GLUE_NAMES.len(), 17);
        assert_eq!(Glue::ALL.len(), 17);
        for (i, g) in Glue::ALL.into_iter().enumerate() {
            assert_eq!(g as usize, i);
            assert_eq!(g.name(), GLUE_NAMES[i]);
            assert_eq!(Glue::from_index(i), Some(g));
        }
        assert_eq!(Glue::from_index(17), None);
        assert_eq!(Glue::Embed.name(), "sp_embed");
        assert_eq!(Glue::Gate.name(), "sp_gate");
        assert_eq!(Glue::Argmax.name(), "sp_argmax");
        assert_eq!(Glue::Matvec32.name(), "sp_matvec_32");

        assert_eq!(
            attention_header(true),
            "#define DH 256\n#define NQ 16\n#define G 4\n#define KVH 4\n#define WINDOW 512\n#define RING 2560\n#define SCALE 6.25e-2f\n"
        );
        assert_eq!(
            attention_header(false),
            "#define DH 256\n#define NQ 16\n#define G 4\n#define KVH 4\n#define WINDOW 0\n#define RING 0\n#define SCALE 6.25e-2f\n"
        );
        assert_eq!(
            attention_source(false, "kernel void k() {}\n"),
            "#define DH 256\n#define NQ 16\n#define G 4\n#define KVH 4\n#define WINDOW 0\n#define RING 0\n#define SCALE 6.25e-2f\nkernel void k() {}\n"
        );
    }
}

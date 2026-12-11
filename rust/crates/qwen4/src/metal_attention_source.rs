//! QSA geometry changes retain the maintained norm, score, selection and
//! softmax operation order.
//!
//! Port of `zig/src/families/qwen4/metal_attention_source.zig` (103 lines):
//! the host constants, the geometry gate and the source-text generation over
//! the six embedded kernels.

use crate::cuda_attention::{AttentionError, Geometry};
use tensorfold_flashnext::geometry_source::{self, HybridGeometrySourceChanged};

/// The prompt's parts a round splits into (upstream
/// metal_attention_source.zig:6 parts).
pub const PARTS: usize = 16;

/// The generated kernels' names (metal_attention_source.zig:7 names).
pub const NAMES: [&str; 6] = [
    "qwen4_attn_prep",
    "qwen4_idx_pool",
    "qwen4_idx_scores",
    "qwen4_idx_select",
    "qwen4_attn_parts",
    "qwen4_attn_merge",
];

const FILES: [&str; 6] = [
    include_str!("../../../kernels/metal/flashnext/q4_attn_prep_63a42a6cd8e0434a.metal"),
    include_str!("../../../kernels/metal/flashnext/q4_idx_pool_6d826f5ebecec197.metal"),
    include_str!("../../../kernels/metal/flashnext/q4_idx_scores_44c714a153f460b5.metal"),
    include_str!("../../../kernels/metal/flashnext/q4_idx_select_4092b8bd389cc7ed.metal"),
    include_str!("../../../kernels/metal/flashnext/q4_attn_parts_f6b4ffe8e2609998.metal"),
    include_str!("../../../kernels/metal/flashnext/q4_attn_merge_gate_7070840cd3c22e98.metal"),
];

/// The MLX-generated names the kernel text carries
/// (metal_attention_source.zig:16 old_names).
const OLD_NAMES: [&str; 6] = [
    "custom_kernel_q4_attn_prep_63a42a6cd8e0434a_bfloat16_t_int32_t_float_float_float_floatc_floatc_bfloat16_t_bfloat16_t_bfloat16_t",
    "custom_kernel_q4_idx_pool_6d826f5ebecec197_bfloat16_t_int32_tc_float_floatc_floatc_bfloat16_t",
    "custom_kernel_q4_idx_scores_44c714a153f460b5_bfloat16_t_bfloat16_t_int32_t_float",
    "custom_kernel_q4_idx_select_4092b8bd389cc7ed_float_int32_t_int32_t_int32_t",
    "custom_kernel_q4_attn_parts_f6b4ffe8e2609998_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_int32_t_int32_t_floatc_float_float",
    "custom_kernel_q4_attn_merge_gate_7070840cd3c22e98_float_float_bfloat16_t_bfloat16_t",
];

/// Why the QSA source was not produced: the geometry's refusal or a moved
/// source boundary.
#[derive(Debug, PartialEq, Eq)]
pub enum SourceError {
    Attention(AttentionError),
    Changed,
}

impl std::fmt::Display for SourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SourceError::Attention(e) => e.fmt(f),
            SourceError::Changed => f.write_str("HybridGeometrySourceChanged"),
        }
    }
}

impl std::error::Error for SourceError {}

impl From<AttentionError> for SourceError {
    fn from(e: AttentionError) -> Self {
        SourceError::Attention(e)
    }
}

impl From<HybridGeometrySourceChanged> for SourceError {
    fn from(_: HybridGeometrySourceChanged) -> Self {
        SourceError::Changed
    }
}

/// The Metal geometry's gate: the QSA bounds plus the index budget the
/// Metal selector reads (upstream metal_attention_source.zig:24 validate).
pub fn validate(g: Geometry) -> Result<(), AttentionError> {
    g.validate()?;
    if g.top > 512 {
        return Err(AttentionError::Qwen4AttentionShape);
    }
    Ok(())
}

fn integer(text: &str, name: &str, old: usize, new: usize) -> Result<String, SourceError> {
    Ok(geometry_source::once(
        text,
        &format!("constexpr int {name} = {old};"),
        &format!("constexpr int {name} = {new};"),
    )?)
}

/// The six kernels' generated source for `g`
/// (metal_attention_source.zig:31 source).
///
/// # Errors
/// The geometry's refusal or a moved source boundary.
pub fn source(g: Geometry) -> Result<String, SourceError> {
    from(g, &FILES)
}

/// The source over caller-supplied kernel texts
/// (metal_attention_source.zig:33 from).
///
/// # Errors
/// The geometry's refusal or a moved source boundary.
pub fn from(g: Geometry, texts: &[&str; 6]) -> Result<String, SourceError> {
    validate(g)?;
    let mut body: [String; 6] = std::array::from_fn(|_| String::new());
    for i in 0..6 {
        let threads = if i == 3 {
            1024
        } else if i == 1 {
            128
        } else {
            256
        };
        let reserved =
            geometry_source::reserved_function(texts[i], OLD_NAMES[i], "[[kernel]]", threads)?;
        body[i] = geometry_source::once(&reserved, OLD_NAMES[i], NAMES[i])?;
    }
    body[0] = integer(&body[0], "NQ", 24, g.heads)?;
    body[0] = integer(&body[0], "NKV", 2, g.kv)?;
    body[0] = integer(&body[0], "RD", 64, g.rotary)?;
    body[0] = integer(&body[0], "PW", 13952, g.projection_width())?;
    body[0] = integer(&body[0], "NI", 4, g.index_heads)?;
    body[1] = integer(&body[1], "RD", 64, g.rotary)?;
    for (before, after) in [
        ("size_t(4 * b)", "size_t(RATIO * b)"),
        ("k < 4;", "k < RATIO;"),
        ("m * 0.25f", "m / float(RATIO)"),
        (
            "tf_rotary_scalar(i, 4 * b,",
            "tf_rotary_scalar(i, RATIO * b,",
        ),
    ] {
        body[1] = geometry_source::once(&body[1], before, after)?;
    }
    body[1] = format!("constant constexpr int RATIO = {};\n{}", g.ratio, body[1]);
    body[2] = integer(&body[2], "HI", 4, g.index_heads)?;
    body[2] = integer(&body[2], "TOP", 512, g.top)?;
    body[3] = integer(&body[3], "TOP", 512, g.top)?;
    body[3] = integer(&body[3], "KW", 2051, g.ids()?)?;
    // The two branch-local loops have the same bound; all other edits must
    // occur exactly once.
    if body[3].matches("j < 4;").count() != 2 {
        return Err(SourceError::Changed);
    }
    body[3] = body[3].replace("j < 4;", "j < RATIO;");
    for (before, after) in [
        (
            "keys[out * 4 + j] = 4 * (cid[i]) + j;",
            "keys[out * RATIO + j] = RATIO * (cid[i]) + j;",
        ),
        (
            "keys[out * 4 + j] = 4 * (i) + j;",
            "keys[out * RATIO + j] = RATIO * (i) + j;",
        ),
        ("int k = 4 * nb;", "int k = RATIO * nb;"),
        (
            "keys[4 * TOP + (k - 4 * nb)]",
            "keys[RATIO * TOP + (k - RATIO * nb)]",
        ),
    ] {
        body[3] = geometry_source::once(&body[3], before, after)?;
    }
    body[4] = integer(&body[4], "H", 24, g.heads)?;
    body[4] = integer(&body[4], "KVH", 2, g.kv)?;
    // Token-major caches share the state and snapshot layout with CUDA; only
    // address strides change.
    for (before, after) in [
        (
            "Kc + size_t(kvh) * cap * D + lane * PER",
            "Kc + size_t(kvh) * D + lane * PER",
        ),
        (
            "Vc + size_t(kvh) * cap * D + lane * PER",
            "Vc + size_t(kvh) * D + lane * PER",
        ),
        (
            "size_t(sparse ? ids[j] : j) * D",
            "size_t(sparse ? ids[j] : j) * KVH * D",
        ),
        ("  const size_t cap = size_t(Kc_shape[2]);\n", ""),
    ] {
        body[4] = geometry_source::once(&body[4], before, after)?;
    }
    body[5] = integer(&body[5], "H", 24, g.heads)?;
    body[5] = integer(&body[5], "PW", 13952, g.projection_width())?;
    body[5] = geometry_source::once(
        &body[5],
        &format!("  constexpr int PW = {};\n", g.projection_width()),
        "",
    )?;
    body[5] = geometry_source::once(
        &body[5],
        "  const float g = float(GP[r * PW + h * 2 * D + D + d]);\n  OUT[(size_t(r) * H + h) * D + d] = bfloat(float(bfloat(acc / total)) * bsig(g));",
        "  OUT[(size_t(r) * H + h) * D + d] = bfloat(acc / total);",
    )?;
    // Output gating uses the same explicit rounding-policy operator on both
    // backends.
    let rotary = geometry_source::once(
        geometry_source::function(texts[0], "inline TF_RotaryScalar tf_rotary_scalar(")?,
        "(float(i) / 32.0f)",
        &format!("(float(i) / {}.0f)", (g.rotary / 2).max(1)),
    )?;
    Ok([
        "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\nstruct TF_RotaryScalar { float frequency, angle, cosine, sine, co, si; };\n",
        &rotary,
        "\n",
        geometry_source::function(texts[3], "inline uint tf_key(")?,
        "\n",
        geometry_source::function(texts[3], "inline void cut_bin(")?,
        "\n",
        &body[0],
        "\n",
        &body[1],
        "\n",
        &body[2],
        "\n",
        &body[3],
        "\n",
        &body[4],
        "\n",
        &body[5],
        "\n",
    ]
    .concat())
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

    fn other() -> Geometry {
        Geometry {
            heads: 8,
            kv: 2,
            index_heads: 2,
            index_dim: 128,
            rotary: 32,
            ratio: 2,
            top: 64,
        }
    }

    #[test]
    fn the_index_budget_is_the_metal_gates_extra_rule() {
        assert_eq!(validate(g(512)), Ok(()));
        assert_eq!(validate(g(513)), Err(AttentionError::Qwen4AttentionShape));
        assert_eq!(PARTS, 16);
    }

    /// The geometry reaches every kernel's constants and the six kernels are
    /// named (upstream carries no test in the file; this walk pins the text).
    #[test]
    fn the_geometry_specializes_the_six_kernels() {
        let o = other();
        let text = source(o).unwrap();
        for name in NAMES {
            assert!(text.contains(name), "missing {name}");
        }
        for line in [
            "constexpr int NQ = 8;",
            "constexpr int NKV = 2;",
            "constexpr int RD = 32;",
            "constexpr int PW = 5504;",
            "constexpr int NI = 2;",
            "constexpr int RATIO = 2;",
            "constexpr int HI = 2;",
            "constexpr int TOP = 64;",
            "constexpr int KW = 130;",
            "constexpr int H = 8;",
            "constexpr int KVH = 2;",
        ] {
            assert!(text.contains(line), "missing {line}");
        }
        // the merge's gating and redundant PW line are gone
        assert!(text.contains("OUT[(size_t(r) * H + h) * D + d] = bfloat(acc / total);"));
        assert!(text.contains("(float(i) / 16.0f)"));
        assert_eq!(
            source(g(513)).err(),
            Some(SourceError::Attention(AttentionError::Qwen4AttentionShape))
        );
    }
}

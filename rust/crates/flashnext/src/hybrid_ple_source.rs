//! Dense PLE keeps the maintained CUDA operation order with packed inputs
//! and F32 convolution weight reads.
//!
//! Port of `zig/src/families/flashnext/hybrid_ple_source.zig` (22 lines):
//! the source specialization over the maintained CUDA kernel text (the
//! caller passes the text upstream embeds).

use crate::geometry_source::{self as edit, HybridGeometrySourceChanged};

/// The dense PLE kernels (gate, conv, sigmoid, silu) rewritten for packed
/// inputs and F32 convolution weights (upstream hybrid_ple_source.zig:5
/// cuda).
pub fn cuda(original: &str) -> Result<String, HybridGeometrySourceChanged> {
    let mut gate = edit::once(
        edit::function(original, "fn_ple_gate(")?,
        "fn_ple_gate(",
        "qwen4_ple_gate(",
    )?;
    if gate.matches("KEYS[row + d]").count() != 2 {
        return Err(HybridGeometrySourceChanged);
    }
    gate = gate.replace(
        "KEYS[row + d]",
        "KEYS[static_cast<long long>(r) * (S + 1) * D + s * D + d]",
    );
    gate = edit::once(
        &gate,
        "VALS[static_cast<long long>(r) * D + d]",
        "VALS[static_cast<long long>(r) * (S + 1) * D + d]",
    )?;
    gate = edit::once(
        &gate,
        "__fdiv_rn(dot, __fsqrt_rn(fd))",
        "__fdiv_rn(rbf(dot), __fsqrt_rn(fd))",
    )?;
    let mut conv = edit::once(
        edit::function(original, "fn_ple_conv(")?,
        "fn_ple_conv(",
        "qwen4_ple_conv(",
    )?;
    conv = edit::once(
        &conv,
        "const __nv_bfloat16* __restrict__ CW,",
        "const float* __restrict__ CW,",
    )?;
    conv = edit::once(
        &conv,
        "bf(CW[static_cast<long long>(e) * TAPS + t])",
        "CW[static_cast<long long>(e) * TAPS + t]",
    )?;
    let sigmoid = edit::once(
        edit::function(original, "__device__ __forceinline__ float bsig(")?,
        "return rbf(tf_sigmoid(x));",
        "const float e = tf_exp(-fabsf(x)); return rbf(__fdiv_rn(x < 0 ? e : 1.0f, __fadd_rn(1.0f, e)));",
    )?;
    let silu = edit::once(
        edit::function(original, "__device__ __forceinline__ float bsilu(")?,
        "return rbf(tf_silu(x));",
        "const float e = tf_exp(-fabsf(x)); return rbf(__fdiv_rn(x < 0 ? __fmul_rn(x, e) : x, __fadd_rn(1.0f, e)));",
    )?;
    const SUM: &str = "using tf_common::block_sum_serial;";
    if original.matches(SUM).count() != 1 {
        return Err(HybridGeometrySourceChanged);
    }
    Ok([
        "#include <cuda_bf16.h>\n#include \"common/glue_math.cuh\"\nusing namespace tf_glue;\n",
        &sigmoid,
        "\n",
        &silu,
        "\n",
        SUM,
        "\n",
        &gate,
        "\n",
        &conv,
        "\n",
    ]
    .concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A source carrying each anchor exactly once, as the maintained kernel does.
    fn original() -> String {
        let mut s = String::new();
        s.push_str("__global__ void fn_ple_gate(float* VALS, const float* KEYS) {\n  a = KEYS[row + d]; b = KEYS[row + d];\n  c = VALS[static_cast<long long>(r) * D + d];\n  g = __fdiv_rn(dot, __fsqrt_rn(fd));\n}\n");
        s.push_str("__global__ void fn_ple_conv(const __nv_bfloat16* __restrict__ CW, float* out) {\n  y = bf(CW[static_cast<long long>(e) * TAPS + t]);\n}\n");
        s.push_str("__device__ __forceinline__ float bsig(float x) { return rbf(tf_sigmoid(x)); }\n");
        s.push_str("__device__ __forceinline__ float bsilu(float x) { return rbf(tf_silu(x)); }\n");
        s.push_str("using tf_common::block_sum_serial;\n");
        s
    }

    #[test]
    fn the_ple_kernels_are_rewritten_for_packed_inputs_and_f32_weights() {
        // upstream carries no test in the file; the walk pins the edits
        let got = cuda(&original()).unwrap();
        assert!(got.contains("qwen4_ple_gate("));
        assert!(got.contains("qwen4_ple_conv("));
        assert!(got.contains("KEYS[static_cast<long long>(r) * (S + 1) * D + s * D + d]"));
        assert!(!got.contains("KEYS[row + d]"));
        assert!(got.contains("const float* __restrict__ CW,"));
        assert!(!got.contains("bf(CW["));
        assert!(got.contains("__fdiv_rn(rbf(dot), __fsqrt_rn(fd))"));
        assert!(got.contains("tf_exp(-fabsf(x))"));
        // a missing or repeated anchor fails closed
        assert!(cuda("nothing").is_err());
        let doubled = format!("{}{}", original(), original());
        assert!(cuda(&doubled).is_err());
    }
}

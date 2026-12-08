//! Checked specializations reuse maintained Flash Next kernels without
//! changing its existing source or entry points.
//!
//! Port of `zig/src/families/flashnext/hybrid_sources.zig` (82 lines): the
//! GDN Metal and CUDA specializations, every edit anchored exactly once.

/// The source edits' refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridSourceError {
    HybridSourceChanged,
    HybridGdnShape,
}

impl std::fmt::Display for HybridSourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HybridSourceError::HybridSourceChanged => "HybridSourceChanged",
            HybridSourceError::HybridGdnShape => "HybridGdnShape",
        })
    }
}

impl std::error::Error for HybridSourceError {}

fn once(source: &str, before: &str, after: &str) -> Result<String, HybridSourceError> {
    if source.matches(before).count() != 1 {
        return Err(HybridSourceError::HybridSourceChanged);
    }
    Ok(source.replacen(before, after, 1))
}

/// The GDN specializations.
pub struct Gdn;

impl Gdn {
    /// The Metal chain with runtime head counts and the widened weight reads
    /// (upstream hybrid_sources.zig:8 metal).
    pub fn metal(
        source: &str,
        recorded: &str,
        keys: usize,
        values: usize,
        sigmoid: bool,
    ) -> Result<String, HybridSourceError> {
        if keys == 0
            || values == 0
            || keys > values
            || values % keys != 0
            || values > i32::MAX as usize / (16 * 514)
        {
            return Err(HybridSourceError::HybridGdnShape);
        }
        let start = recorded
            .find("inline float bsig(")
            .ok_or(HybridSourceError::HybridSourceChanged)?;
        let last = recorded[start..]
            .find("inline float fsoftplus(")
            .map(|i| start + i)
            .ok_or(HybridSourceError::HybridSourceChanged)?;
        let end = last
            + recorded[last..]
                .find('\n')
                .ok_or(HybridSourceError::HybridSourceChanged)?;
        let mut math = &recorded[start..end];
        let mut math_owned;
        math_owned = once(
            math,
            "inline float bsig(float x) { return float(bfloat(1.0f / (1.0f + metal::exp(-x)))); }",
            "inline float bsig(float x) { const float e = metal::exp(-metal::abs(x)); return float(bfloat((x < 0 ? e : 1.0f) / (1.0f + e))); }",
        )?;
        math_owned = once(
            &math_owned,
            "inline float bsilu(float x) { return float(bfloat(x / (1.0f + metal::exp(-x)))); }",
            "inline float bsilu(float x) { const float e = metal::exp(-metal::abs(x)); return float(bfloat((x < 0 ? x * e : x) / (1.0f + e))); }",
        )?;
        math_owned = once(
            &math_owned,
            "inline float fsig(float x) { return 1.0f / (1.0f + metal::exp(-x)); }",
            "inline float fsig(float x) { const float e = metal::exp(-metal::abs(x)); return (x < 0 ? e : 1.0f) / (1.0f + e); }\ninline float fsilu(float x) { const float e = metal::exp(-metal::abs(x)); return (x < 0 ? x * e : x) / (1.0f + e); }",
        )?;
        math = &math_owned;
        let geometry = format!(
            "constant constexpr int GDN_NK = {keys}, GDN_NV = {values}, GDN_DK = 128, GDN_DV = 128, GDN_TAPS = 4, GDN_MAXR = 16;"
        );
        let mut text = once(
            source,
            "constant constexpr int GDN_NK = 16, GDN_NV = 48, GDN_DK = 128, GDN_DV = 128, GDN_TAPS = 4, GDN_MAXR = 16;",
            &geometry,
        )?;
        text = once(&text, "void fz_gdn(", "void qwen4_gdn_chain(")?;
        for (before, after) in [
            ("const device bfloat* CW [[buffer(3)]]", "const device float* CW [[buffer(3)]]"),
            ("const device bfloat* ALOG [[buffer(4)]]", "const device float* ALOG [[buffer(4)]]"),
            ("const device bfloat* DT [[buffer(5)]]", "const device float* DT [[buffer(5)]]"),
            ("const device bfloat* NW [[buffer(6)]]", "const device float* NW [[buffer(6)]]"),
        ] {
            text = once(&text, before, after)?;
        }
        text = once(
            &text,
            "bfloat(y * fsig(z))",
            if sigmoid { "bfloat(y * fsig(z))" } else { "bfloat(y * fsilu(z))" },
        )?;
        text = once(
            &text,
            "const bfloat act = bfloat(bsilu(conv));",
            "const bfloat act = bfloat(bsilu(CONV_ROUND ? float(bfloat(conv)) : conv));",
        )?;
        text = once(
            &text,
            "device float* SO [[buffer(11)]], constant uint& H0 [[buffer(12)]],",
            "device float* SO [[buffer(11)]], constant uint& H0 [[buffer(12)]], constant ulong& STATE_STRIDE [[buffer(14)]], constant uint& NORM_ROUND [[buffer(15)]], constant uint& CONV_ROUND [[buffer(16)]],",
        )?;
        text = once(
            &text,
            "const float y = float(bfloat(float(NW[d]) * float(bfloat(float(ys[r][d]) * red[r]))));",
            "const float weighted = float(NW[d]) * float(bfloat(float(ys[r][d]) * red[r]));\n    const float y = NORM_ROUND ? float(bfloat(weighted)) : weighted;",
        )?;
        text = once(
            &text,
            "CSO[(r * (TAPS - 1) + q) * C + c]",
            "CSO[size_t(r) * (STATE_STRIDE ? STATE_STRIDE / 2 : (TAPS - 1) * C) + q * C + c]",
        )?;
        text = once(
            &text,
            "SO4[((size_t(r) * NV + hv) * DV + sg * RPS + j) * DK / 4 + lane]",
            "SO4[size_t(r) * (STATE_STRIDE ? STATE_STRIDE / 16 : NV * DV * DK / 4) + ((size_t(hv) * DV + sg * RPS + j) * DK / 4 + lane)]",
        )?;
        Ok([
            "#include <metal_stdlib>\nusing namespace metal;\n#define FZ_GDN_REPLAY 0\n#define FZ_GDN_TREE 0\n",
            math,
            "\n",
            &text,
        ]
        .concat())
    }

    /// The CUDA chain with runtime head counts; native state and norm
    /// arithmetic retain 128-wide heads (upstream hybrid_sources.zig:37
    /// cuda).
    pub fn cuda(source: &str) -> Result<String, HybridSourceError> {
        let mut text = once(
            source,
            "constexpr int NK = 16, NV = 48, DK = 128, DV = 128, TAPS = 4;",
            "constexpr int DK = 128, DV = 128, TAPS = 4;",
        )?;
        text = once(&text, "flashnext_gdn_chain(", "qwen4_gdn_chain(")?;
        text = once(
            &text,
            "using tf_common::sigmoidf_;",
            "static __device__ __forceinline__ float sigmoidf_(float x) { const float e = expf(-fabsf(x)); return (x < 0 ? e : 1.0f) / (1.0f + e); }\nstatic __device__ __forceinline__ float siluf_(float x) { const float e = expf(-fabsf(x)); return (x < 0 ? x * e : x) / (1.0f + e); }",
        )?;
        text = once(&text, "const __nv_bfloat16* __restrict__ cw,", "const void* __restrict__ cw,")?;
        text = once(&text, "const __nv_bfloat16* __restrict__ norm_w,", "const void* __restrict__ norm_w,")?;
        text = once(
            &text,
            "float* __restrict__ state_out) {",
            "float* __restrict__ state_out, int NK, int NV, int gate, int weight_flags, unsigned long long STATE_STRIDE) {",
        )?;
        text = once(
            &text,
            "constexpr int C = 2 * NK * DK + NV * DV;",
            "const int C = 2 * NK * DK + NV * DV;",
        )?;
        text = once(
            &text,
            "constexpr int PW = C + NV * DV + 2 * NV;",
            "const int PW = C + NV * DV + 2 * NV;",
        )?;
        text = once(
            &text,
            "const float act = bf(acc / (1.0f + expf(-acc)));",
            "const float conv = (weight_flags & 8) ? bf(acc) : acc;\n            const float act = bf(siluf_(conv));",
        )?;
        text = once(
            &text,
            "__bfloat162float(cw[c * TAPS + tap])",
            "((weight_flags & 1) ? static_cast<const float*>(cw)[c * TAPS + tap] : __bfloat162float(static_cast<const __nv_bfloat16*>(cw)[c * TAPS + tap]))",
        )?;
        text = once(
            &text,
            "__bfloat162float(norm_w[t])",
            "((weight_flags & 2) ? static_cast<const float*>(norm_w)[t] : __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[t]))",
        )?;
        text = once(
            &text,
            "const float yn = bf(bf(ys[t] * rinv) * ((weight_flags & 2) ? static_cast<const float*>(norm_w)[t] : __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[t])));",
            "const float weighted = bf(ys[t] * rinv) * ((weight_flags & 2) ? static_cast<const float*>(norm_w)[t] : __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[t]));\n            const float yn = (weight_flags & 4) ? weighted : bf(weighted);",
        )?;
        text = once(
            &text,
            "const float o = bf(yn * sigmoidf_(z));",
            "const float o = bf(yn * (gate ? sigmoidf_(z) : siluf_(z)));",
        )?;
        // Keep every verified row, so partial acceptance restores its own
        // recurrent state without replay.
        text = once(&text, "const float* __restrict__ state_in,", "const float* state_in,")?;
        text = once(&text, "float* __restrict__ state_out, int NK,", "float* state_out, int NK,")?;
        text = once(
            &text,
            "    }\n    if (state_out != nullptr) {\n#pragma unroll\n        for (int j = 0; j < 4; ++j)\n#pragma unroll\n            for (int i = 0; i < 4; ++i)\n                state_out[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];\n    }\n}\n",
            "        if (state_out != nullptr) {\n#pragma unroll\n            for (int j = 0; j < 4; ++j)\n#pragma unroll\n                for (int i = 0; i < 4; ++i)\n                    state_out[(size_t)r * STATE_STRIDE + sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];\n        }\n    }\n}\n",
        )?;
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gdn_shape_gate_refuses_bad_head_counts() {
        // upstream carries no test in the file; the gate is walked here
        assert_eq!(Gdn::metal("", "", 0, 1, true).err(), Some(HybridSourceError::HybridGdnShape));
        assert_eq!(Gdn::metal("", "", 4, 2, true).err(), Some(HybridSourceError::HybridGdnShape));
        assert_eq!(Gdn::metal("", "", 4, 6, true).err(), Some(HybridSourceError::HybridGdnShape));
        // past the width the i32 dispatch allows
        assert_eq!(
            Gdn::metal("", "", 1, i32::MAX as usize / 8, true).err(),
            Some(HybridSourceError::HybridGdnShape)
        );
        // a moved boundary fails closed
        assert_eq!(Gdn::metal("", "", 16, 48, true).err(), Some(HybridSourceError::HybridSourceChanged));
        assert_eq!(Gdn::cuda("nothing").err(), Some(HybridSourceError::HybridSourceChanged));
    }
}

//! Geometry specializations read maintained Flash Next bodies and fail
//! closed at their source boundaries.
//!
//! Port of `zig/src/families/flashnext/hybrid_hc_sources.zig` (45 lines):
//! the exact source edits that specialize the HC norm/mix/activation kernels
//! for a stream count and hidden width.

use crate::geometry_source;

/// The source edits' refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcSourcesError {
    HybridHcSourceChanged,
    HybridHcGeometry,
}

impl std::fmt::Display for HcSourcesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HcSourcesError::HybridHcSourceChanged => "HybridHcSourceChanged",
            HcSourcesError::HybridHcGeometry => "HybridHcGeometry",
        })
    }
}

impl std::error::Error for HcSourcesError {}

fn once(source: &str, before: &str, after: &str) -> Result<String, HcSourcesError> {
    if source.matches(before).count() != 1 {
        return Err(HcSourcesError::HybridHcSourceChanged);
    }
    Ok(source.replacen(before, after, 1))
}

fn function<'a>(source: &'a str, name: &str) -> Result<&'a str, HcSourcesError> {
    geometry_source::function(source, name).map_err(|_| HcSourcesError::HybridHcSourceChanged)
}

fn reserved(source: &str, name: &str) -> Result<String, HcSourcesError> {
    geometry_source::reserved_function(source, name, "[[kernel]]", 256)
        .map_err(|_| HcSourcesError::HybridHcSourceChanged)
}

/// The HC norm/mix/act kernels for a geometry (the hidden width a multiple of
/// 256 within i32 over 8, 2-8 streams) (upstream hybrid_hc_sources.zig:25
/// metal).
pub fn metal(
    recorded: &str,
    prompt: &str,
    hidden: usize,
    streams: usize,
) -> Result<String, HcSourcesError> {
    if hidden == 0
        || hidden % 256 != 0
        || hidden > i32::MAX as usize / 8
        || !(2..=8).contains(&streams)
    {
        return Err(HcSourcesError::HybridHcGeometry);
    }
    const ORIGINAL: &str =
        "custom_kernel_q4_hc_norm_none_4e0640a899baccfe_bfloat16_t_bfloat16_t_float";
    let mut sums = once(&reserved(recorded, ORIGINAL)?, ORIGINAL, "qwen4_hc_sums")?;
    sums = once(&sums, "constexpr int S = 4;", &format!("constexpr int S = {streams};"))?;
    sums = once(&sums, "constexpr int D = 2560;", &format!("constexpr int D = {hidden};"))?;
    sums = once(&sums, "HN[r * W + e] = bfloat(hv);", "")?;
    let geometry = format!("constexpr int S = {streams}, D = {hidden}, W = S * D;");
    let mut norm = once(&reserved(prompt, "void pf_hc_normed(")?, "pf_hc_normed(", "qwen4_hc_normed(")?;
    norm = once(&norm, "constexpr int S = 4, D = 2560, W = S * D;", &geometry)?;
    let mut mix = once(&reserved(prompt, "void pf_hc_mix(")?, "pf_hc_mix(", "qwen4_hc_mix(")?;
    mix = once(&mix, "constexpr int S = 4, D = 2560, W = S * D;", &geometry)?;
    let act = once(&reserved(prompt, "void pf_act(")?, "pf_act(", "qwen4_dense_act(")?;
    let body = [sums, "\n".into(), norm, "\n".into(), mix, "\n".into(), act].concat();
    let silu = once(
        function(prompt, "float pf_bsilu(")?,
        "return float(bfloat(x / (1.0f + metal::exp(-x))));",
        "const float e = metal::exp(-metal::abs(x)); return float(bfloat((x < 0 ? x * e : x) / (1.0f + e)));",
    )?;
    Ok([
        "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n".into(),
        function(prompt, "float pf_bsig(")?.into(),
        "\n".into(),
        silu,
        "\n".into(),
        function(prompt, "float stream_rinv(")?.into(),
        "\n".into(),
        body,
    ]
    .concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A source carrying each anchor exactly once, as the maintained kernels do.
    fn recorded() -> String {
        let mut s = String::new();
        s.push_str("[[kernel]] void custom_kernel_q4_hc_norm_none_4e0640a899baccfe_bfloat16_t_bfloat16_t_float() {\n");
        s.push_str("constexpr int S = 4;\nconstexpr int D = 2560;\nHN[r * W + e] = bfloat(hv);\n}\n");
        s
    }

    fn prompt() -> String {
        let mut s = String::new();
        for name in ["void pf_hc_normed(", "void pf_hc_mix(", "void pf_act("] {
            s.push_str(&format!("[[kernel]] {name}) {{\nconstexpr int S = 4, D = 2560, W = S * D;\n}}\n"));
        }
        s.push_str("float pf_bsilu(float x) { return float(bfloat(x / (1.0f + metal::exp(-x)))); }\n");
        s.push_str("float pf_bsig(float x) { return x; }\n");
        s.push_str("float stream_rinv(float x) { return x; }\n");
        s
    }

    #[test]
    fn the_geometry_is_spliced_and_the_bad_cases_refuse() {
        // upstream carries no test in the file; the walk pins the edit
        let got = metal(&recorded(), &prompt(), 512, 2).unwrap();
        assert!(got.contains("constexpr int S = 2, D = 512, W = S * D;"));
        assert!(got.contains("qwen4_hc_sums"));
        assert!(got.contains("qwen4_hc_normed"));
        assert!(got.contains("qwen4_hc_mix"));
        assert!(got.contains("qwen4_dense_act"));
        assert!(got.contains("metal::abs(x)"));
        // the geometry gate
        assert_eq!(metal(&recorded(), &prompt(), 250, 2).err(), Some(HcSourcesError::HybridHcGeometry));
        assert_eq!(metal(&recorded(), &prompt(), 512, 1).err(), Some(HcSourcesError::HybridHcGeometry));
        // a moved boundary fails closed
        assert_eq!(metal("nothing", &prompt(), 512, 2).err(), Some(HcSourcesError::HybridHcSourceChanged));
        assert_eq!(metal(&recorded(), "nothing", 512, 2).err(), Some(HcSourcesError::HybridHcSourceChanged));
    }
}

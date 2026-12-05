//! The qwen27 runtime's embedded kernel sources: the specialization
//! templates the runtime-compiled pipelines cut at their Q27_SPECIALIZE
//! marks, byte-identical to `kernels/metal/qwen27/`.
//!
//! Upstream rides the `qwen_runtime_sources` module the build system
//! generates; the port embeds the same files with `include_str!`.

/// The xsum template (upstream's `sources.xsum`).
pub const XSUM: &str = include_str!("../../../kernels/metal/qwen27/xsum.metal");
/// The norm template over the mixer's sums (upstream's `sources.norm_xs`).
pub const NORM_XS: &str = include_str!("../../../kernels/metal/qwen27/norm_xs.metal");
/// The input norm template (upstream's `sources.norm_input`).
pub const NORM_INPUT: &str = include_str!("../../../kernels/metal/qwen27/norm_input.metal");
/// The MLP activation template (upstream's `sources.mlp_xs`).
pub const MLP_XS: &str = include_str!("../../../kernels/metal/qwen27/mlp_xs.metal");
/// The Neural Engine bridge template (upstream's `sources.mlp_ane`).
pub const MLP_ANE: &str = include_str!("../../../kernels/metal/qwen27/mlp_ane.metal");

#[cfg(test)]
mod tests {
    use super::*;

    /// Every template carries exactly one specialization mark (upstream's
    /// `get` finds one `Q27_SPECIALIZE` per template).
    #[test]
    fn the_templates_carry_one_mark() {
        for (name, text) in [
            ("xsum", XSUM),
            ("norm_xs", NORM_XS),
            ("norm_input", NORM_INPUT),
            ("mlp_xs", MLP_XS),
            ("mlp_ane", MLP_ANE),
        ] {
            assert_eq!(1, text.matches("Q27_SPECIALIZE").count(), "{name}");
        }
    }
}

pub const GLUE: &str = include_str!("../../../kernels/metal/qwen27/glue.metal");
pub const COPY: &str = include_str!("../../../kernels/metal/qwen27/copy.metal");
pub const ATTENTION_MPP: &str = include_str!("../../../kernels/metal/qwen27/attention_mpp.metal");
pub const ATTENTION_IO: &str = include_str!("../../../kernels/metal/qwen27/attention_io.metal");
pub const ATTENTION_PROMPT: &str = include_str!("../../../kernels/metal/qwen27/attention_prompt.metal");
pub const PROMPT_GLUE: &str = include_str!("../../../kernels/metal/qwen27/prompt_glue.metal");
pub const PROMPT_STATE: &str = include_str!("../../../kernels/metal/qwen27/prompt_state.metal");

//! GLM-5.3-Flash's checkpoint index in either layout (the original or
//! mlx-lm's), each tensor by its original name.
//!
//! Port of `zig/src/families/glm/names.zig` (107 lines). The index reader
//! (`read`, which needs Metal's `MappedFile`) rides the loader tape; the
//! pure name map and its test are here.

/// Upstream: `names.zig:12  const lm`.
const LM: &str = "model.language_model.";

/// A stored tensor's name in the original layout, or null for another
/// tower's (the vision tower is never read).
///
/// Upstream: `names.zig:15  pub fn original`.
#[must_use]
#[allow(clippy::manual_strip)] // strip_prefix here is inside a mixed branch, not a ?-able early return
pub fn original(name: &str, mtp_layer: u32) -> Option<String> {
    if name.starts_with(LM) || name.starts_with("lm_head.") {
        return Some(name.to_owned());
    }
    let mut short = name.strip_prefix("language_model.")?;
    if short.starts_with("lm_head.") {
        return Some(format!("lm_head.{}", &short["lm_head.".len()..]));
    }
    let mut head = String::new();
    if let Some(rest) = short.strip_prefix("model.") {
        short = rest;
    } else {
        short = short.strip_prefix("mtp.0.")?;
        if let Some(rest) = short.strip_prefix("block.") {
            short = rest;
        }
        if short == "norm.weight" {
            short = "shared_head.norm.weight";
        }
        head = format!("layers.{mtp_layer}.");
    }
    for site in ["attn", "ffn"] {
        for part in ["fn", "base", "scale"] {
            let tail = format!(".{site}_hc.{part}");
            if let Some(stem) = short.strip_suffix(&tail) {
                return Some(format!(
                    "{LM}{head}{stem}.hc_{site}_{part}"
                ));
            }
        }
    }
    let gate = ".self_attn.forget_gate.";
    if let Some(at) = short.find(gate) {
        let pre = &short[..at];
        let post = &short[at + gate.len()..];
        return Some(format!("{LM}{head}{pre}.self_attn.{post}"));
    }
    Some(format!("{LM}{head}{short}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_lms_names_map_onto_the_original_layouts_the_mtp_block_onto_layer_45() {
        // upstream names.zig:87
        let cases = [
            (
                "language_model.model.embed_tokens.weight",
                "model.language_model.embed_tokens.weight",
            ),
            ("language_model.lm_head.scales", "lm_head.scales"),
            ("lm_head.weight", "lm_head.weight"),
            (
                "model.language_model.layers.3.self_attn.kv_b_proj.weight",
                "model.language_model.layers.3.self_attn.kv_b_proj.weight",
            ),
            (
                "language_model.model.layers.7.attn_hc.fn",
                "model.language_model.layers.7.hc_attn_fn",
            ),
            (
                "language_model.model.layers.7.ffn_hc.scale",
                "model.language_model.layers.7.hc_ffn_scale",
            ),
            (
                "language_model.model.layers.3.mlp.switch_mlp.up_proj.biases",
                "model.language_model.layers.3.mlp.switch_mlp.up_proj.biases",
            ),
            (
                "language_model.model.layers.3.self_attn.embed_q.weight",
                "model.language_model.layers.3.self_attn.embed_q.weight",
            ),
            (
                "language_model.model.layers.0.self_attn.forget_gate.A_log",
                "model.language_model.layers.0.self_attn.A_log",
            ),
            (
                "language_model.mtp.0.block.self_attn.o_proj.weight",
                "model.language_model.layers.45.self_attn.o_proj.weight",
            ),
            (
                "language_model.mtp.0.eh_proj.weight",
                "model.language_model.layers.45.eh_proj.weight",
            ),
            (
                "language_model.mtp.0.enorm.weight",
                "model.language_model.layers.45.enorm.weight",
            ),
            (
                "language_model.mtp.0.norm.weight",
                "model.language_model.layers.45.shared_head.norm.weight",
            ),
        ];
        for (from, want) in cases {
            assert_eq!(original(from, 45).as_deref(), Some(want), "{from}");
        }
        for skip in [
            "vision_tower.blocks.0.attn.qkv.weight",
            "language_model.mtp.1.eh_proj.weight",
            "model.visual.x",
        ] {
            assert_eq!(original(skip, 45), None, "{skip}");
        }
    }
}

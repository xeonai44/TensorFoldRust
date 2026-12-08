//! Override keys by module: every spelling checkpoints and loaders give
//! one projection reduces to one canonical key.
//!
//! Port of `zig/src/core/quant/keys.zig` (44 lines).

/// The prefixes a module path may carry, each stripped at most once and in
/// this order (upstream keys.zig:7 prefixes).
const PREFIXES: [&str; 4] = [
    "model.language_model.",
    "language_model.",
    "text_model.",
    "model.",
];

/// The module `key` names, without a trailing `.weight` or the known
/// prefixes; a slice of `key` (upstream keys.zig:9 canonical).
pub fn canonical(key: &str) -> &str {
    let mut k = key;
    if let Some(stripped) = k.strip_suffix(".weight") {
        k = stripped;
    }
    for prefix in PREFIXES {
        if let Some(stripped) = k.strip_prefix(prefix) {
            k = stripped;
        }
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_prefix_form_and_a_trailing_weight_name_one_module() {
        // upstream keys.zig:17's test
        for key in [
            "layers.0.mlp.down_proj",
            "model.layers.0.mlp.down_proj",
            "language_model.model.layers.0.mlp.down_proj",
            "language_model.layers.0.mlp.down_proj",
            "model.language_model.layers.0.mlp.down_proj",
            "model.language_model.model.layers.0.mlp.down_proj",
            "text_model.layers.0.mlp.down_proj",
            "text_model.model.layers.0.mlp.down_proj",
            "layers.0.mlp.down_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "language_model.model.layers.0.mlp.down_proj.weight",
            "model.language_model.layers.0.mlp.down_proj.weight",
        ] {
            assert_eq!(canonical(key), "layers.0.mlp.down_proj", "{key}");
        }
    }

    #[test]
    fn multi_token_prediction_and_vision_modules_keep_their_own_names() {
        // upstream keys.zig:31's test
        for key in [
            "mtp.layers.0.mlp.gate_proj",
            "model.mtp.layers.0.mlp.gate_proj",
            "language_model.mtp.layers.0.mlp.gate_proj",
            "language_model.model.mtp.layers.0.mlp.gate_proj.weight",
        ] {
            assert_eq!(canonical(key), "mtp.layers.0.mlp.gate_proj", "{key}");
        }
        assert_eq!(
            canonical("vision_tower.blocks.0.attn.qkv.weight"),
            "vision_tower.blocks.0.attn.qkv"
        );
        assert_eq!(
            canonical("model.visual.blocks.0.attn.qkv"),
            "visual.blocks.0.attn.qkv"
        );
        assert_eq!(canonical("language_model.lm_head"), "lm_head");
        // a prefix only counts at the start and a suffix only at the end
        assert_eq!(canonical("layers.0.weight_proj"), "layers.0.weight_proj");
        assert_eq!(canonical("vision_tower.model.x"), "vision_tower.model.x");
    }
}

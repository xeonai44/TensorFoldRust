//! The PEFT adapter tensor naming shared by runtime overlays.
//!
//! Minimal port of `zig/src/core/lora_merge.zig` (255 lines): only the
//! PEFT name parser the runtime overlay path needs (upstream
//! `parseAdapterKey`, lora_merge.zig:25) is ported here. The merge and
//! fold arithmetic in upstream `lora_merge.zig` is not required by
//! `runtime_lora_overlay.zig` and remains unported.

/// Which LoRA factor a tensor holds (upstream `lora_merge.zig:22 Side`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    A,
    B,
}

/// A PEFT tensor name split into the checkpoint's module key and the LoRA
/// side it holds (upstream `lora_merge.zig:23 AdapterKey`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterKey<'a> {
    pub module: &'a str,
    pub side: Side,
}

/// `base_model.model.<module>.lora_{A,B}[.default].weight`, or `None` when
/// the name is anything else.
///
/// Upstream: `lora_merge.zig:25  pub fn parseAdapterKey`.
pub fn parse_adapter_key(name: &str) -> Option<AdapterKey<'_>> {
    const HEAD: &str = "base_model.model.";
    const ENDS: [(&str, Side); 4] = [
        (".lora_A.weight", Side::A),
        (".lora_B.weight", Side::B),
        (".lora_A.default.weight", Side::A),
        (".lora_B.default.weight", Side::B),
    ];
    let rest = name.strip_prefix(HEAD)?;
    for (suffix, side) in ENDS {
        if let Some(module) = rest.strip_suffix(suffix) {
            return Some(AdapterKey { module, side });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `lora_merge_test.zig:145  test "PEFT names map to
    /// checkpoint modules"`.
    #[test]
    fn peft_names_map_to_checkpoint_modules() {
        let k = parse_adapter_key(
            "base_model.model.backbone.layers.3.mixer.in_proj.lora_A.weight",
        )
        .expect("a lora_A name");
        assert_eq!(k.module, "backbone.layers.3.mixer.in_proj");
        assert_eq!(k.side, Side::A);
        let d = parse_adapter_key(
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight",
        )
        .expect("a lora_B.default name");
        assert_eq!(d.module, "model.layers.0.self_attn.q_proj");
        assert_eq!(d.side, Side::B);
        assert!(parse_adapter_key("backbone.layers.3.mixer.in_proj.lora_A.weight").is_none());
        assert!(parse_adapter_key("base_model.model.x.lora_magnitude_vector").is_none());
        assert!(parse_adapter_key("base_model.model.x.lora_embedding_A").is_none());
    }
}

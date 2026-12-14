//! Every family Living Weights knows, as data: the learner, the shard writer
//! and the server's view read these.
//!
//! Port of `zig/src/living/families.zig` (122 lines). serde_json stands in
//! for `std.json`.

use serde_json::{Map, Value};

use crate::family::{
    Activation, Experts, Family, Keys, Mtp, Names, Neuron, Quant, Widths,
};

/// Nemotron 3.5 Lightning (nemotron_h): relu^2 shared experts at the
/// pattern's MoE layers, 4-bit groups of 64.
///
/// Upstream: `families.zig:8  pub const nemotron_h`.
pub const NEMOTRON_H: Family = Family {
    model_type: "nemotron_h",
    names: Names {
        layers: "backbone.layers.",
        expert: "mixer.shared_experts.",
        inputs: &["up_proj"],
        output: "down_proj",
        mtp: Some(Mtp {
            file: Some("mtp-4bit.safetensors"),
            base: "layers.1.mixer.shared_experts.",
        }),
    },
    neuron: Neuron {
        act: Activation::Relu2,
        gated: false,
        margin: 0.25,
        sharp: 16.0,
    },
    quant: Quant { bits: 4, group: 64 },
    keys: Keys {
        scope: None,
        width: "moe_shared_expert_intermediate_size",
        pocket: "tensorfold_learned_neurons",
        layers: "num_hidden_layers",
        hidden: "hidden_size",
    },
    experts: Experts::Pattern,
    widths: Some(Widths {
        embedding: "backbone.embeddings",
        head: "lm_head",
        mixer: "mixer.",
        aliases: &["language_model."],
        residuals: &["out_proj", "o_proj", "shared_experts.down_proj"],
        mamba: &["in_proj", "out_proj"],
        attention: &["q_proj", "k_proj", "v_proj", "o_proj"],
        expert: &[
            "switch_mlp.fc1",
            "switch_mlp.fc2",
            "shared_experts.up_proj",
            "shared_experts.down_proj",
        ],
    }),
    neurons: 64,
};

/// Omni's language-model geometry lives under llm_config, with the same
/// writable widths as Nemotron.
///
/// Upstream: `families.zig:26  pub const nemotron_h_omni`.
pub const NEMOTRON_H_OMNI: Family = {
    let mut f = NEMOTRON_H;
    f.model_type = "nemotron_h_omni";
    f.keys.scope = Some("llm_config");
    f
};

/// Qwen3.8 Flash Next (qwen4_exp): a SwiGLU shared expert at every layer
/// behind its own gate, 4-bit groups of 32.
///
/// Upstream: `families.zig:35  pub const qwen4_exp`.
pub const QWEN4_EXP: Family = Family {
    model_type: "qwen4_exp",
    names: Names {
        layers: "language_model.model.layers.",
        expert: "mlp.shared_expert.",
        inputs: &["gate_proj", "up_proj"],
        output: "down_proj",
        mtp: Some(Mtp {
            file: None,
            base: "language_model.mtp.layers.0.mlp.shared_expert.",
        }),
    },
    // silu(gate) is not zero below it as relu is: a wider margin keeps
    // sigmoid(-16 * 0.5) = 3e-4 of it there
    neuron: Neuron {
        act: Activation::Swiglu,
        gated: true,
        margin: 0.5,
        sharp: 16.0,
    },
    quant: Quant { bits: 4, group: 32 },
    keys: Keys {
        scope: Some("text_config"),
        width: "shared_expert_intermediate_size",
        pocket: "tensorfold_learned_neurons",
        layers: "num_hidden_layers",
        hidden: "hidden_size",
    },
    experts: Experts::Every,
    widths: None,
    neurons: 64,
};

/// Dense Qwen3.8-27B.
///
/// Upstream: `families.zig:48  pub const qwen3_5`.
pub const QWEN3_5: Family = Family {
    model_type: "qwen3_5",
    names: Names {
        layers: "language_model.model.layers.",
        expert: "mlp.",
        inputs: &["gate_proj", "up_proj"],
        output: "down_proj",
        mtp: None,
    },
    neuron: Neuron {
        act: Activation::Swiglu,
        gated: false,
        margin: 0.5,
        sharp: 16.0,
    },
    quant: Quant { bits: 4, group: 64 },
    keys: Keys {
        scope: Some("text_config"),
        width: "intermediate_size",
        pocket: "tensorfold_learned_neurons",
        layers: "num_hidden_layers",
        hidden: "hidden_size",
    },
    experts: Experts::Every,
    widths: None,
    neurons: 64,
};

/// Upstream: `families.zig:58  pub const all`.
pub const ALL: [Family; 4] = [NEMOTRON_H, NEMOTRON_H_OMNI, QWEN4_EXP, QWEN3_5];

/// The family of a checkpoint's top-level model_type, or none.
///
/// Upstream: `families.zig:61  pub fn byModelType`.
pub fn by_model_type(model_type: &str) -> Option<Family> {
    ALL.into_iter().find(|f| f.model_type == model_type)
}

/// A config's layer letters (M mamba, E MoE, * attention, - MLP, ? other); a
/// family with an expert at each: all E.
///
/// Upstream: `families.zig:67  pub fn kinds`.
pub fn kinds(f: Family, o: &Map<String, Value>) -> Vec<u8> {
    let n = int_field(o, f.keys.layers);
    if f.experts == Experts::Every {
        let count = n.unwrap_or_else(|| match o.get("layer_types") {
            Some(Value::Array(items)) => items.len(),
            _ => 0,
        });
        return vec![b'E'; count];
    }
    if let Some(Value::String(pattern)) = o.get("hybrid_override_pattern") {
        if !pattern.is_empty() {
            return pattern.as_bytes().to_vec();
        }
    }
    if let Some(Value::Array(items)) = o.get("layers_block_type") {
        return items
            .iter()
            .map(|b| letter(b.as_str().unwrap_or("")))
            .collect();
    }
    vec![b'?'; n.unwrap_or(0)]
}

/// The object a family's model keys sit in (its scope, else the top level).
///
/// Upstream: `families.zig:88  pub fn scoped`.
pub fn scoped(f: Family, root: &Map<String, Value>) -> Option<&Map<String, Value>> {
    let Some(s) = f.keys.scope else {
        return Some(root);
    };
    root.get(s)?.as_object()
}

fn letter(name: &str) -> u8 {
    match name {
        "mamba" => b'M',
        "moe" => b'E',
        "attention" => b'*',
        "mlp" => b'-',
        _ => b'?',
    }
}

/// Upstream: `families.zig:96  pub fn intField`.
pub fn int_field(o: &Map<String, Value>, key: &str) -> Option<usize> {
    match o.get(key) {
        Some(Value::Number(n)) => n.as_u64().map(|v| v as usize),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `families.zig:101  test "each family's model type finds it;
    /// a pattern family's letters come from its pattern, an every-layer
    /// one's are E"`.
    #[test]
    fn each_family_finds_its_model_type_and_its_letters() {
        assert_eq!(by_model_type("nemotron_h").unwrap().model_type, "nemotron_h");
        assert_eq!(by_model_type("qwen4_exp").unwrap().model_type, "qwen4_exp");
        assert!(by_model_type("glm").is_none());

        let n = json!({"layers_block_type": ["mamba", "moe", "attention"]});
        assert_eq!(
            kinds(NEMOTRON_H, n.as_object().unwrap()),
            b"ME*".to_vec()
        );
        let q = json!({"text_config": {"num_hidden_layers": 3}});
        let root = q.as_object().unwrap();
        assert_eq!(
            kinds(QWEN4_EXP, scoped(QWEN4_EXP, root).unwrap()),
            b"EEE".to_vec()
        );
        let pattern = json!({"hybrid_override_pattern": "MEMEM"});
        assert_eq!(
            kinds(NEMOTRON_H, pattern.as_object().unwrap()),
            b"MEMEM".to_vec()
        );
    }
}

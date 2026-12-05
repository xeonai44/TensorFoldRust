//! What each tensor is for, from its name: the role decides how the
//! planner splits, replicates or spreads it.
//!
//! Port of `zig/src/cluster/roles.zig` (151 lines). The classifier walks
//! the checkpoint naming of DeepSeek, Kimi and GLM, with or without a
//! language_model prefix.

/// The roles (upstream roles.zig:4 Role).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Embed,
    Head,
    FinalNorm,
    Norm,
    /// Attention weights split by head: output rows (q, k, v, gates,
    /// per-head convs and biases).
    AttnCol,
    /// Attention output projections, split by input (head) columns;
    /// their partial sums need a reduction.
    AttnRow,
    /// Low-rank down projections and norms every head shares.
    AttnRep,
    Router,
    SharedCol,
    SharedRow,
    DenseCol,
    DenseRow,
    LatentIn,
    LatentOut,
    LatentNorm,
    Expert,
    Vision,
    Draft,
    Other,
}

/// A tensor's class (upstream roles.zig:29 Class).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Class {
    pub role: Role,
    pub layer: Option<u32>,
    pub expert: Option<u32>,
}

/// How a role's bytes divide over a tensor-parallel group (upstream
/// roles.zig:32 Split).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Column,
    Row,
    Replicate,
    Expert,
}

/// The role's split (upstream roles.zig:34 split).
pub fn split(r: Role) -> Split {
    match r {
        Role::AttnCol | Role::SharedCol | Role::DenseCol | Role::Head => Split::Column,
        Role::AttnRow | Role::SharedRow | Role::DenseRow => Split::Row,
        Role::Expert => Split::Expert,
        _ => Split::Replicate,
    }
}

/// Classify a checkpoint tensor by its name (upstream roles.zig:44
/// classify).
pub fn classify(name: &str) -> Class {
    let Some(layer_at) = name.find("layers.") else {
        return top(name);
    };
    let before = &name[..layer_at];
    if contains(before, "vision") || contains(before, "mtp") {
        return top(name);
    }
    let after = &name[layer_at + "layers.".len()..];
    let Some(dot) = after.find('.') else {
        return Class {
            role: Role::Other,
            layer: None,
            expert: None,
        };
    };
    let Ok(layer) = after[..dot].parse::<u32>() else {
        return Class {
            role: Role::Other,
            layer: None,
            expert: None,
        };
    };
    let rest = &after[dot + 1..];
    Class {
        role: in_layer(rest),
        layer: Some(layer),
        expert: expert_of(rest),
    }
}

fn top(name: &str) -> Class {
    let role = if contains(name, "vision")
        || contains(name, "mm_projector")
        || contains(name, "multi_modal_projector")
    {
        Role::Vision
    } else if contains(name, "mtp") || contains(name, "nextn") {
        Role::Draft
    } else if contains(name, "embed_tokens") || contains(name, "wte") {
        Role::Embed
    } else if contains(name, "lm_head") {
        Role::Head
    } else if contains(name, "norm") {
        Role::FinalNorm
    } else {
        Role::Other
    };
    Class {
        role,
        layer: None,
        expert: None,
    }
}

fn in_layer(rest: &str) -> Role {
    for p in ["self_attn.", "attn.", "linear_attn.", "mixer."] {
        if !rest.starts_with(p) {
            continue;
        }
        let seg = segment(&rest[p.len()..]);
        if seg == "o_proj" || seg == "out_proj" {
            return Role::AttnRow;
        }
        if seg == "indexer" {
            return Role::AttnRep;
        }
        if seg.ends_with("_a_proj") || seg == "kv_a_proj_with_mqa" || contains(seg, "norm") {
            return Role::AttnRep;
        }
        return Role::AttnCol;
    }
    if rest.starts_with("mlp.experts.") || rest.starts_with("block_sparse_moe.experts.") {
        return Role::Expert;
    }
    if rest.starts_with("mlp.shared_expert") {
        return if contains(rest, "down_proj") {
            Role::SharedRow
        } else {
            Role::SharedCol
        };
    }
    if rest.starts_with("mlp.gate.") || rest.starts_with("mlp.router") {
        return Role::Router;
    }
    if let Some(rest) = rest.strip_prefix("mlp.") {
        let seg = segment(rest);
        if seg == "gate_proj" || seg == "up_proj" || seg == "gate_up_proj" {
            return Role::DenseCol;
        }
        if seg == "down_proj" {
            return Role::DenseRow;
        }
        if contains(seg, "latent") || contains(seg, "_in") || contains(seg, "_out") {
            if contains(seg, "norm") {
                return Role::LatentNorm;
            }
            return if contains(seg, "out") {
                Role::LatentOut
            } else {
                Role::LatentIn
            };
        }
        if contains(seg, "norm") {
            return Role::Norm;
        }
        return Role::Other;
    }
    if contains(rest, "norm") {
        return Role::Norm;
    }
    Role::Other
}

fn expert_of(rest: &str) -> Option<u32> {
    const KEY: &str = "experts.";
    let at = rest.find(KEY)?;
    let tail = &rest[at + KEY.len()..];
    let end = tail.find('.').unwrap_or(tail.len());
    tail[..end].parse().ok()
}

fn segment(s: &str) -> &str {
    &s[..s.find('.').unwrap_or(s.len())]
}

fn contains(s: &str, needle: &str) -> bool {
    s.contains(needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kimi_deepseek_and_glm_names_land_in_their_roles() {
        // upstream roles.zig:110's test
        let cases: &[(&str, Role, Option<u32>, Option<u32>)] = &[
            ("language_model.model.embed_tokens.weight", Role::Embed, None, None),
            ("language_model.lm_head.weight", Role::Head, None, None),
            ("language_model.model.norm.weight", Role::FinalNorm, None, None),
            ("language_model.model.layers.12.self_attn.q_proj.weight", Role::AttnCol, Some(12), None),
            ("language_model.model.layers.12.self_attn.f_b_proj.weight", Role::AttnCol, Some(12), None),
            ("language_model.model.layers.12.self_attn.g_a_proj.weight", Role::AttnRep, Some(12), None),
            ("language_model.model.layers.12.self_attn.o_norm.weight", Role::AttnRep, Some(12), None),
            ("language_model.model.layers.12.self_attn.o_proj.weight", Role::AttnRow, Some(12), None),
            ("model.layers.3.self_attn.kv_a_proj_with_mqa.weight", Role::AttnRep, Some(3), None),
            ("model.layers.3.self_attn.kv_a_layernorm.weight", Role::AttnRep, Some(3), None),
            ("model.layers.3.self_attn.kv_b_proj.weight", Role::AttnCol, Some(3), None),
            ("model.layers.3.self_attn.indexer.wq_b.weight", Role::AttnRep, Some(3), None),
            ("model.layers.3.self_attn.o_proj.weight_scale_inv", Role::AttnRow, Some(3), None),
            ("model.layers.5.mlp.experts.895.down_proj.weight_scale", Role::Expert, Some(5), Some(895)),
            ("model.layers.5.mlp.shared_experts.down_proj.weight", Role::SharedRow, Some(5), None),
            ("model.layers.5.mlp.shared_experts.up_proj.weight", Role::SharedCol, Some(5), None),
            ("model.layers.5.mlp.gate.weight", Role::Router, Some(5), None),
            ("model.layers.5.mlp.gate.e_score_correction_bias", Role::Router, Some(5), None),
            ("model.layers.0.mlp.down_proj.weight", Role::DenseRow, Some(0), None),
            ("model.layers.0.mlp.gate_proj.weight", Role::DenseCol, Some(0), None),
            ("model.layers.5.mlp.latent_in_proj.weight", Role::LatentIn, Some(5), None),
            ("model.layers.5.mlp.latent_out_proj.weight", Role::LatentOut, Some(5), None),
            ("model.layers.5.mlp.latent_norm.weight", Role::LatentNorm, Some(5), None),
            ("model.layers.5.input_layernorm.weight", Role::Norm, Some(5), None),
            ("vision_tower.encoder.layers.3.attn.qkv.weight", Role::Vision, None, None),
            ("model.mtp.layers.0.eh_proj.weight", Role::Draft, None, None),
        ];
        for (name, role, layer, expert) in cases {
            let got = classify(name);
            assert_eq!(got.role, *role, "{name}: {:?}", got.role);
            assert_eq!(got.layer, *layer, "{name}");
            assert_eq!(got.expert, *expert, "{name}");
        }
        assert_eq!(split(Role::AttnRow), Split::Row);
        assert_eq!(split(Role::Head), Split::Column);
        assert_eq!(split(Role::Router), Split::Replicate);
    }
}

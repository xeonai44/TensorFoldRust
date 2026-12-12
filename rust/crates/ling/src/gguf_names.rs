//! Source layouts for the tiny bailingmoe3 GGUF; transformed roles must not
//! masquerade as native tensors.
//!
//! Port of `zig/src/families/ling/gguf_names.zig` (76 lines).

/// What a name is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Matrix,
    Vector,
    Convolution,
    PositiveExpDecay,
    Experts,
    MlaKeyTransposed,
    MlaValue,
}

/// One source-to-native mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Name {
    pub source: String,
    pub native: String,
    pub role: Role,
    pub rank: u8,
    pub dims: [u64; 3],
}

struct Builder {
    entries: Vec<Name>,
}

impl Builder {
    fn add(&mut self, layer: Option<usize>, src: &str, dst: &str, dims: &[u64], role: Role) {
        let mut shape = [1u64; 3];
        shape[..dims.len()].copy_from_slice(dims);
        let (source, native) = match layer {
            Some(l) => (format!("blk.{l}.{src}"), format!("model.layers.{l}.{dst}")),
            None => (src.to_string(), dst.to_string()),
        };
        self.entries.push(Name {
            source,
            native,
            role,
            rank: dims.len() as u8,
            dims: shape,
        });
    }
}

/// The tiny bailingmoe3 GGUF's plan.
///
/// Upstream: `gguf_names.zig:14  pub fn tiny`.
pub fn tiny() -> Vec<Name> {
    let mut b = Builder {
        entries: Vec::new(),
    };
    b.add(
        None,
        "token_embd.weight",
        "model.word_embeddings.weight",
        &[1536, 157184],
        Role::Matrix,
    );
    b.add(
        None,
        "output.weight",
        "lm_head.weight",
        &[1536, 157184],
        Role::Matrix,
    );
    b.add(
        None,
        "output_norm.weight",
        "model.norm.weight",
        &[1536],
        Role::Vector,
    );
    for l in 0..24 {
        b.add(
            Some(l),
            "attn_norm.weight",
            "input_layernorm.weight",
            &[1536],
            Role::Vector,
        );
        b.add(
            Some(l),
            "ffn_norm.weight",
            "post_attention_layernorm.weight",
            &[1536],
            Role::Vector,
        );
        if l % 4 != 3 {
            for part in ["q", "k", "v"] {
                b.add(
                    Some(l),
                    &format!("attn_{part}.weight"),
                    &format!("attention.{part}_proj.weight"),
                    &[1536, 2048],
                    Role::Matrix,
                );
                b.add(
                    Some(l),
                    &format!("ssm_conv1d_{part}.weight"),
                    &format!("attention.{part}_conv1d.weight"),
                    &[4, 1, 2048],
                    Role::Convolution,
                );
            }
            b.add(
                Some(l),
                "attn_output.weight",
                "attention.o_proj.weight",
                &[2048, 1536],
                Role::Matrix,
            );
            b.add(
                Some(l),
                "ssm_f_a.weight",
                "attention.f_proj.weight",
                &[1536, 2048],
                Role::Matrix,
            );
            b.add(
                Some(l),
                "ssm_g_a.weight",
                "attention.g_proj.weight",
                &[1536, 2048],
                Role::Matrix,
            );
            b.add(
                Some(l),
                "ssm_beta.weight",
                "attention.b_proj.weight",
                &[1536, 16],
                Role::Matrix,
            );
            b.add(
                Some(l),
                "ssm_a",
                "attention.A_log",
                &[1, 16],
                Role::PositiveExpDecay,
            );
            b.add(
                Some(l),
                "ssm_dt.bias",
                "attention.dt_bias",
                &[2048],
                Role::Vector,
            );
            b.add(
                Some(l),
                "ssm_norm.weight",
                "attention.o_norm.weight",
                &[128],
                Role::Vector,
            );
        } else {
            b.add(
                Some(l),
                "attn_q_a.weight",
                "attention.q_a_proj.weight",
                &[1536, 256],
                Role::Matrix,
            );
            b.add(
                Some(l),
                "attn_q_a_norm.weight",
                "attention.q_a_layernorm.weight",
                &[256],
                Role::Vector,
            );
            b.add(
                Some(l),
                "attn_q_b.weight",
                "attention.q_b_proj.weight",
                &[256, 3072],
                Role::Matrix,
            );
            b.add(
                Some(l),
                "attn_kv_a_mqa.weight",
                "attention.kv_a_proj_with_mqa.weight",
                &[1536, 576],
                Role::Matrix,
            );
            b.add(
                Some(l),
                "attn_kv_a_norm.weight",
                "attention.kv_a_layernorm.weight",
                &[512],
                Role::Vector,
            );
            b.add(
                Some(l),
                "attn_k_b.weight",
                "attention.kv_b_proj.weight",
                &[128, 512, 16],
                Role::MlaKeyTransposed,
            );
            b.add(
                Some(l),
                "attn_v_b.weight",
                "attention.kv_b_proj.weight",
                &[512, 128, 16],
                Role::MlaValue,
            );
            b.add(
                Some(l),
                "attn_gate.weight",
                "attention.g_proj.weight",
                &[1536, 16],
                Role::Matrix,
            );
            b.add(
                Some(l),
                "attn_output.weight",
                "attention.dense.weight",
                &[2048, 1536],
                Role::Matrix,
            );
        }
        if l == 0 {
            for part in ["gate", "up"] {
                b.add(
                    Some(l),
                    &format!("ffn_{part}.weight"),
                    &format!("mlp.{part}_proj.weight"),
                    &[1536, 4608],
                    Role::Matrix,
                );
            }
            b.add(
                Some(l),
                "ffn_down.weight",
                "mlp.down_proj.weight",
                &[4608, 1536],
                Role::Matrix,
            );
        } else {
            b.add(
                Some(l),
                "ffn_gate_inp.weight",
                "mlp.gate.weight",
                &[1536, 128],
                Role::Matrix,
            );
            b.add(
                Some(l),
                "exp_probs_b.bias",
                "mlp.gate.expert_bias",
                &[128],
                Role::Vector,
            );
            for part in ["gate", "up", "down"] {
                let down = part == "down";
                let k: u64 = if down { 512 } else { 1536 };
                let n: u64 = if down { 1536 } else { 512 };
                b.add(
                    Some(l),
                    &format!("ffn_{part}_exps.weight"),
                    &format!("mlp.experts.{{id}}.{part}_proj.weight"),
                    &[k, n, 128],
                    Role::Experts,
                );
                b.add(
                    Some(l),
                    &format!("ffn_{part}_shexp.weight"),
                    &format!("mlp.shared_experts.{part}_proj.weight"),
                    &[k, n],
                    Role::Matrix,
                );
            }
        }
    }
    b.entries
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(role: Role) -> usize {
        match role {
            Role::Matrix => 0,
            Role::Vector => 1,
            Role::Convolution => 2,
            Role::PositiveExpDecay => 3,
            Role::Experts => 4,
            Role::MlaKeyTransposed => 5,
            Role::MlaValue => 6,
        }
    }

    /// Mirrors gguf_names.zig:63: the tiny GGUF plan covers 526 unique source
    /// identities and explicit transformed roles.
    #[test]
    fn the_plan_covers_unique_sources_and_transformed_roles() {
        let entries = tiny();
        assert_eq!(entries.len(), 526);
        let mut roles = [0usize; 7];
        for (i, n) in entries.iter().enumerate() {
            roles[index(n.role)] += 1;
            for p in &entries[..i] {
                assert_ne!(p.source, n.source, "duplicate source {}", n.source);
            }
        }
        assert_eq!(roles[index(Role::Experts)], 69);
        assert_eq!(roles[index(Role::PositiveExpDecay)], 18);
        assert_eq!(roles[index(Role::MlaKeyTransposed)], 6);
        assert_eq!(entries[0].rank, 2);
        assert_eq!(entries[0].dims, [1536, 157184, 1]);
        assert_eq!(entries[2].native, "model.norm.weight");
        // the MLA key and value share one native tensor under distinct roles
        let key = entries
            .iter()
            .find(|n| n.role == Role::MlaKeyTransposed)
            .expect("a key");
        let value = entries
            .iter()
            .find(|n| n.role == Role::MlaValue)
            .expect("a value");
        assert_eq!(key.native, value.native);
        assert_eq!(key.dims, [128, 512, 16]);
        assert_eq!(value.dims, [512, 128, 16]);
    }
}

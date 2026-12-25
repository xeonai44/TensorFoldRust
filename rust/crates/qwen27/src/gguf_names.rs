//! Destination identities and shapes; GGUF decay and head order remain explicit source conventions, not native weights.
//!
//! Port of `zig/src/families/qwen27/gguf_names.zig` (44 lines).

use crate::config::{self, Config};

/// Upstream: `gguf_names.zig:4  pub const Role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Matrix,
    Vector,
    RmsGain,
    Convolution,
    NegativeExpDecay,
}

/// One source-to-native tensor identity and shape (gguf_names.zig:5 Name).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Name {
    pub gguf: String,
    pub native: String,
    pub rank: u8,
    pub dims: [usize; 3],
    pub role: Role,
}

fn add(
    names: &mut Vec<Name>,
    layer: Option<usize>,
    source: &str,
    dest: &str,
    dims: &[usize],
    role: Role,
) {
    let src = match layer {
        Some(l) => format!("blk.{l}.{source}"),
        None => source.to_owned(),
    };
    let dst = match layer {
        Some(l) => format!("model.layers.{l}.{dest}"),
        None => dest.to_owned(),
    };
    let mut shape = [1usize; 3];
    shape[..dims.len()].copy_from_slice(dims);
    names.push(Name {
        gguf: src,
        native: dst,
        rank: dims.len() as u8,
        dims: shape,
        role,
    });
}

/// All destination identities for `c` (upstream `plan`).
///
/// Upstream: `gguf_names.zig:16  pub fn plan`.
pub fn plan(c: Config) -> Vec<Name> {
    let mut names = Vec::new();
    add(&mut names, None, "token_embd.weight", "model.embed_tokens.weight", &[c.vocab, c.hidden], Role::Matrix);
    add(&mut names, None, "output.weight", "lm_head.weight", &[c.vocab, c.hidden], Role::Matrix);
    add(&mut names, None, "output_norm.weight", "model.norm.weight", &[c.hidden], Role::RmsGain);
    for l in 0..c.layers {
        add(&mut names, Some(l), "attn_norm.weight", "input_layernorm.weight", &[c.hidden], Role::RmsGain);
        add(&mut names, Some(l), "post_attention_norm.weight", "post_attention_layernorm.weight", &[c.hidden], Role::RmsGain);
        add(&mut names, Some(l), "ffn_gate.weight", "mlp.gate_proj.weight", &[c.intermediate, c.hidden], Role::Matrix);
        add(&mut names, Some(l), "ffn_up.weight", "mlp.up_proj.weight", &[c.intermediate, c.hidden], Role::Matrix);
        add(&mut names, Some(l), "ffn_down.weight", "mlp.down_proj.weight", &[c.hidden, c.intermediate], Role::Matrix);
        if c.kind(l) == config::Kind::Linear {
            add(&mut names, Some(l), "attn_qkv.weight", "linear_attn.in_proj_qkv.weight", &[c.gdn_qkv_dim(), c.hidden], Role::Matrix);
            add(&mut names, Some(l), "attn_gate.weight", "linear_attn.in_proj_z.weight", &[c.gdn_value_dim(), c.hidden], Role::Matrix);
            add(&mut names, Some(l), "ssm_alpha.weight", "linear_attn.in_proj_a.weight", &[c.v_heads, c.hidden], Role::Matrix);
            add(&mut names, Some(l), "ssm_beta.weight", "linear_attn.in_proj_b.weight", &[c.v_heads, c.hidden], Role::Matrix);
            add(&mut names, Some(l), "ssm_out.weight", "linear_attn.out_proj.weight", &[c.hidden, c.gdn_value_dim()], Role::Matrix);
            add(&mut names, Some(l), "ssm_conv1d.weight", "linear_attn.conv1d.weight", &[c.gdn_qkv_dim(), c.conv_kernel, 1], Role::Convolution);
            add(&mut names, Some(l), "ssm_a", "linear_attn.A_log", &[c.v_heads], Role::NegativeExpDecay);
            add(&mut names, Some(l), "ssm_dt.bias", "linear_attn.dt_bias", &[c.v_heads], Role::Vector);
            add(&mut names, Some(l), "ssm_norm.weight", "linear_attn.norm.weight", &[c.dv], Role::RmsGain);
        } else {
            add(&mut names, Some(l), "attn_q.weight", "self_attn.q_proj.weight", &[c.q_dim(), c.hidden], Role::Matrix);
            add(&mut names, Some(l), "attn_k.weight", "self_attn.k_proj.weight", &[c.kv_dim(), c.hidden], Role::Matrix);
            add(&mut names, Some(l), "attn_v.weight", "self_attn.v_proj.weight", &[c.kv_dim(), c.hidden], Role::Matrix);
            add(&mut names, Some(l), "attn_output.weight", "self_attn.o_proj.weight", &[c.hidden, c.heads * c.head_dim], Role::Matrix);
            add(&mut names, Some(l), "attn_q_norm.weight", "self_attn.q_norm.weight", &[c.head_dim], Role::RmsGain);
            add(&mut names, Some(l), "attn_k_norm.weight", "self_attn.k_norm.weight", &[c.head_dim], Role::RmsGain);
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    const JSON: &str = r#"{"model_type":"qwen3_5","hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":96,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"eos_token_id":[2,11]}"#;

    #[test]
    fn the_plan_names_globals_and_each_layers_mixer_tensors_with_upstream_roles() {
        // port-added: covers gguf_names.zig plan
        let c = config::parse(JSON.as_bytes(), None).unwrap();
        let p = plan(c);
        // 3 globals + 4 layers (5 common + 9 linear) with the last layer attention:
        assert_eq!(3 + 3 * 14 + 11, p.len());
        let conv = p
            .iter()
            .find(|n| n.gguf == "blk.0.ssm_conv1d.weight")
            .unwrap();
        assert_eq!("model.layers.0.linear_attn.conv1d.weight", conv.native);
        assert_eq!((3, [128, 4, 1]), (conv.rank, conv.dims));
        assert_eq!(Role::Convolution, conv.role);
        let decay = p.iter().find(|n| n.gguf == "blk.0.ssm_a").unwrap();
        assert_eq!(Role::NegativeExpDecay, decay.role);
        let q = p
            .iter()
            .find(|n| n.gguf == "blk.3.attn_q.weight")
            .unwrap();
        assert_eq!("model.layers.3.self_attn.q_proj.weight", q.native);
        assert_eq!([128, 64, 1], q.dims);
    }
}

//! Fixed tiny geometry admitted by cpu_gguf; GGUF tensor kinds remain
//! separate from safetensors dispatch.
//!
//! Port of `zig/src/families/ling/cpu_gguf_config.zig` (56 lines).

use tensorfold_core::gguf as g;

use crate::config::{Config, Quant, RopeStyle};
use crate::cpu_gguf_rows::Error;

/// The Ling-3.0-tiny config implied by the GGUF metadata's fixed geometry.
///
/// Upstream: `cpu_gguf_config.zig:5  pub fn tiny`.
///
/// # Errors
/// [`Error::BadLingGgufToken`] for an out-of-vocabulary token id,
/// [`Error::MissingLingGgufEos`] when no EOS id is present, or
/// [`Error::MetadataTypeMismatch`].
pub fn tiny(d: &g::Document<'_>) -> Result<Config, Error> {
    let mut c = Config {
        hidden: 1536,
        layers: 24,
        vocab: 157_184,
        eps: 0.000_001,
        rope_theta: 6_000_000.0,
        rope_dim: 64,
        rope_style: RopeStyle::Gptj,
        group: 4,
        dense_layers: 1,
        dense_inter: 4608,
        kda_heads: 16,
        kda_dim: 128,
        conv: 4,
        lower_bound: -5.0,
        mla_heads: 16,
        q_lora: 256,
        kv_lora: 512,
        nope: 128,
        v_dim: 128,
        head_gate: true,
        experts: 128,
        topk: 8,
        n_group: 8,
        topk_group: 4,
        routed_scale: 2.5,
        norm_topk: true,
        expert_bias: true,
        moe_inter: 512,
        shared_inter: 512,
        // GGUF bypasses safetensors quant dispatch; BF16-point activation nodes are unchanged.
        quant: Quant::Bf16,
        ..Config::default()
    };
    for suffix in ["eos_token_id", "eot_token_id", "eom_token_id"] {
        let full = format!("tokenizer.ggml.{suffix}");
        if let Some(v) = d.get(full.as_bytes()) {
            let id = v.unsigned().map_err(|_| Error::MetadataTypeMismatch)?;
            if id >= u64::from(c.vocab) {
                return Err(Error::BadLingGgufToken);
            }
            let token = id as u32;
            if !c.eos[..c.eos_n as usize].contains(&token) {
                c.eos[c.eos_n as usize] = token;
                c.eos_n += 1;
            }
        }
    }
    if c.eos_n == 0 {
        return Err(Error::MissingLingGgufEos);
    }
    if let Some(v) = d.get(b"tokenizer.ggml.bos_token_id") {
        let id = v.unsigned().map_err(|_| Error::MetadataTypeMismatch)?;
        if id >= u64::from(c.vocab) {
            return Err(Error::BadLingGgufToken);
        }
        c.bos = Some(id as u32);
    }
    Ok(c)
}

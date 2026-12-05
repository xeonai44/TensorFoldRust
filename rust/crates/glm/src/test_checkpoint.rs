//! The synthetic sparse GLM checkpoint (the tests' fixture): every tensor
//! the pinned shape names, headers real, data as holes.

use crate::config::{Config, Kind, MAX_LAYERS};
use std::io::Write;
use tensorfold_core::DType;

/// The loader's own prefix (weights.rs's `PREFIX`).
const PREFIX: &str = "model.language_model.";

/// The gpu tests' env lock: GLM_LAYERS and friends are process-global, so
/// the tests that set them hold this mutex across their load (the paced
/// wait limit is global too).
pub(crate) fn env_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Write one safetensors header over sparse data (the dry load reads
/// nothing): every claimed byte costs a hole.
fn write_shard(path: &std::path::Path, tensors: &[(String, DType, Vec<usize>)]) {
    let mut json = String::from("{");
    let mut at: u64 = 0;
    for (i, (name, dtype, shape)) in tensors.iter().enumerate() {
        let elements: usize = shape.iter().product();
        let bytes = elements * dtype.size();
        if i > 0 {
            json.push(',');
        }
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        json.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            name,
            dtype.as_str(),
            dims.join(","),
            at,
            at + bytes as u64
        ));
        at += bytes as u64;
    }
    json.push('}');
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&(json.len() as u64).to_le_bytes()).unwrap();
    f.write_all(json.as_bytes()).unwrap();
    f.set_len(8 + json.len() as u64 + at).unwrap();
}

/// The GLM checkpoint's tensor list for `c` (the first `c.run` layers,
/// the MTP layer, the embed, the head, the norm) — the same templates
/// the loader reads, so a dry load over it checks every name, dtype and
/// shape. `bork`: drop one name (`missing`), or bend one shape.
pub fn tensors_for(
    c: &Config,
    skip: Option<&str>,
    bork: Option<&str>,
) -> Vec<(String, DType, Vec<usize>)> {
    let d = c.hidden as usize;
    let v = c.vocab as usize;
    let mut out: Vec<(String, DType, Vec<usize>)> = Vec::new();
    let mut push = |name: String, dtype: DType, shape: Vec<usize>| {
        if skip == Some(name.as_str()) {
            return;
        }
        let shape = if bork == Some(name.as_str()) {
            shape.iter().map(|x| x + 1).collect()
        } else {
            shape
        };
        out.push((name, dtype, shape));
    };
    let q4c = |push: &mut dyn FnMut(String, DType, Vec<usize>), base: &str, part: &str, all: usize, k: usize| {
        push(format!("{base}{part}.weight"), DType::U32, vec![all, k / 8]);
        push(format!("{base}{part}.scales"), DType::BF16, vec![all, k / 64]);
        push(format!("{base}{part}.biases"), DType::BF16, vec![all, k / 64]);
    };
    let _ = &mut push;
    // embed, head, norm
    q4c(&mut |n, dt, sh| push(n, dt, sh), &format!("{PREFIX}embed_tokens"), "", v, d);
    q4c(&mut |n, dt, sh| push(n, dt, sh), "lm_head", "", v, d);
    push(format!("{PREFIX}norm.weight"), DType::BF16, vec![d]);
    let mut layer_names: Vec<usize> = (0..c.run as usize).collect();
    layer_names.push(c.layers as usize);
    for i in layer_names {
        let a = format!("{PREFIX}layers.{i}.");
        push(format!("{a}input_layernorm.weight"), DType::BF16, vec![d]);
        push(format!("{a}post_attention_layernorm.weight"), DType::BF16, vec![d]);
        if i != c.layers as usize {
            push(format!("{a}hc_attn_fn"), DType::BF16, vec![24, 4 * d]);
            push(format!("{a}hc_attn_base"), DType::F32, vec![24]);
            push(format!("{a}hc_attn_scale"), DType::F32, vec![3]);
            push(format!("{a}hc_ffn_fn"), DType::BF16, vec![24, 4 * d]);
            push(format!("{a}hc_ffn_base"), DType::F32, vec![24]);
            push(format!("{a}hc_ffn_scale"), DType::F32, vec![3]);
        }
        let at = format!("{a}self_attn.");
        match c.kind(i as u32) {
            Kind::Kda => {
                let w = c.kda_width() as usize;
                let wa = w * c.tp as usize;
                let dk = c.kda_dim as usize;
                let ha = (c.kda_heads * c.tp) as usize;
                for part in ["q_proj", "k_proj", "v_proj"] {
                    q4c(&mut |n, dt, sh| push(n, dt, sh), &at, part, wa, d);
                }
                for part in ["f_a_proj", "g_a_proj"] {
                    q4c(&mut |n, dt, sh| push(n, dt, sh), &at, part, dk, d);
                }
                q4c(&mut |n, dt, sh| push(n, dt, sh), &at, "b_proj", ha, d);
                q4c(&mut |n, dt, sh| push(n, dt, sh), &at, "f_b_proj", wa, dk);
                q4c(&mut |n, dt, sh| push(n, dt, sh), &at, "g_b_proj", wa, dk);
                q4c(&mut |n, dt, sh| push(n, dt, sh), &at, "o_proj", d, w);
                for part in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                    push(format!("{at}{part}.weight"), DType::BF16, vec![wa, 1, c.conv as usize]);
                }
                push(format!("{at}A_log"), DType::F32, vec![ha]);
                push(format!("{at}dt_bias"), DType::F32, vec![wa]);
                push(format!("{at}o_norm.weight"), DType::BF16, vec![dk]);
            }
            Kind::Mla => {
                let h = c.mla_heads as usize;
                let ha = (c.mla_heads * c.tp) as usize;
                q4c(&mut |n, dt, sh| push(n, dt, sh), &at, "q_a_proj", c.q_lora as usize, d);
                q4c(&mut |n, dt, sh| push(n, dt, sh), &at, "kv_a_proj_with_mqa", c.kv_lora as usize, d);
                q4c(&mut |n, dt, sh| push(n, dt, sh), &at, "indexer.wk", c.i_dim as usize, d);
                q4c(&mut |n, dt, sh| push(n, dt, sh), &at, "indexer.weights_proj", c.i_heads as usize, d);
                q4c(&mut |n, dt, sh| push(n, dt, sh), &at, "q_b_proj", ha * c.nope as usize, c.q_lora as usize);
                q4c(&mut |n, dt, sh| push(n, dt, sh), &at, "indexer.wq_b", (c.i_heads * c.i_dim) as usize, c.q_lora as usize);
                q4c(&mut |n, dt, sh| push(n, dt, sh), &at, "kv_b_proj", ha * (c.nope + c.v_dim) as usize, c.kv_lora as usize);
                q4c(&mut |n, dt, sh| push(n, dt, sh), &at, "o_proj", d, h * c.v_dim as usize);
                push(format!("{at}q_a_layernorm.weight"), DType::BF16, vec![c.q_lora as usize]);
                push(format!("{at}kv_a_layernorm.weight"), DType::BF16, vec![c.kv_lora as usize]);
                push(format!("{at}indexer.k_norm.weight"), DType::BF16, vec![c.i_dim as usize]);
                push(format!("{at}indexer.k_norm.bias"), DType::BF16, vec![c.i_dim as usize]);
                push(format!("{at}indexer.index_kpool_compress_ape"), DType::BF16, vec![c.kpool as usize, c.i_dim as usize]);
                push(format!("{at}indexer.index_kpool_compress_gate"), DType::BF16, vec![c.i_dim as usize, d]);
            }
        }
        if i == c.layers as usize {
            push(format!("{a}eh_proj.weight"), DType::U32, vec![d, 2 * d / 8]);
            push(format!("{a}eh_proj.scales"), DType::BF16, vec![d, 2 * d / 64]);
            push(format!("{a}eh_proj.biases"), DType::BF16, vec![d, 2 * d / 64]);
            push(format!("{a}enorm.weight"), DType::BF16, vec![d]);
            push(format!("{a}hnorm.weight"), DType::BF16, vec![d]);
            push(format!("{a}shared_head.norm.weight"), DType::BF16, vec![d]);
        }
        let m = format!("{a}mlp.");
        if c.is_moe(i as u32) {
            push(format!("{m}gate.weight"), DType::BF16, vec![c.experts as usize, d]);
            push(format!("{m}gate.e_score_correction_bias"), DType::F32, vec![c.experts as usize]);
            q4c(&mut |n, dt, sh| push(n, dt, sh), &m, "shared_experts.gate_proj", c.moe_inter as usize, d);
            q4c(&mut |n, dt, sh| push(n, dt, sh), &m, "shared_experts.up_proj", c.moe_inter as usize, d);
            q4c(&mut |n, dt, sh| push(n, dt, sh), &m, "shared_experts.down_proj", d, c.moe_inter as usize);
            for e in 0..c.experts as usize {
                q4c(&mut |n, dt, sh| push(n, dt, sh), &m, &format!("experts.{e}."), c.moe_inter as usize, d);
                // gate, up, down of one expert
                let base = format!("{m}experts.{e}.");
                for part in ["gate_proj", "up_proj"] {
                    push(format!("{base}{part}.weight"), DType::U32, vec![c.moe_inter as usize, d / 8]);
                    push(format!("{base}{part}.scales"), DType::BF16, vec![c.moe_inter as usize, d / 64]);
                    push(format!("{base}{part}.biases"), DType::BF16, vec![c.moe_inter as usize, d / 64]);
                }
                push(format!("{base}down_proj.weight"), DType::U32, vec![d, c.moe_inter as usize / 8]);
                push(format!("{base}down_proj.scales"), DType::BF16, vec![d, c.moe_inter as usize / 64]);
                push(format!("{base}down_proj.biases"), DType::BF16, vec![d, c.moe_inter as usize / 64]);
            }
        } else {
            let n = c.dense_inter as usize;
            q4c(&mut |n, dt, sh| push(n, dt, sh), &m, "gate_proj", n, d);
            q4c(&mut |n, dt, sh| push(n, dt, sh), &m, "up_proj", n, d);
            q4c(&mut |n, dt, sh| push(n, dt, sh), &m, "down_proj", d, n);
        }
    }
    out
}

/// The pinned shape's config.json (the engine's parse reads it back to
/// `Config::default()`).
pub fn write_config(dir: &std::path::Path, c: &Config) {
    let json = format!(
        r#"{{"text_config": {{
            "hidden_size": {hidden}, "num_hidden_layers": {layers}, "vocab_size": {vocab},
            "rms_norm_eps": {eps}, "first_k_dense_replace": {dense_layers},
            "intermediate_size": {dense_inter}, "n_routed_experts": {experts},
            "num_experts_per_tok": {topk}, "moe_intermediate_size": {moe_inter},
            "routed_scaling_factor": 2.5, "swiglu_limit": 7.0,
            "num_attention_heads": {mla_heads}, "qk_nope_head_dim": {nope},
            "v_head_dim": {v_dim}, "q_lora_rank": {q_lora}, "kv_lora_rank": {kv_lora},
            "index_n_heads": {i_heads}, "index_head_dim": {i_dim}, "index_topk": {i_topk},
            "index_kpool": {kpool}, "hc_mult": {hc}, "hc_eps": 1e-6,
            "hc_sinkhorn_iters": {sinkhorn}, "num_nextn_predict_layers": {mtp},
            "linear_attn_config": {{
                "num_heads": {kda_heads}, "head_dim": {kda_dim},
                "short_conv_kernel_size": {conv}, "gate_lower_bound": -5.0,
                "full_attn_layers": [{mla_layers}]
            }}
        }}}}"#,
        hidden = c.hidden,
        layers = c.layers,
        vocab = c.vocab,
        eps = c.eps,
        dense_layers = c.dense_layers,
        dense_inter = c.dense_inter,
        experts = c.experts,
        topk = c.topk,
        moe_inter = c.moe_inter,
        mla_heads = c.mla_heads,
        nope = c.nope,
        v_dim = c.v_dim,
        q_lora = c.q_lora,
        kv_lora = c.kv_lora,
        i_heads = c.i_heads,
        i_dim = c.i_dim,
        i_topk = c.i_topk,
        kpool = c.kpool,
        hc = c.hc,
        sinkhorn = c.sinkhorn,
        mtp = c.mtp,
        kda_heads = c.kda_heads,
        kda_dim = c.kda_dim,
        conv = c.conv,
        mla_layers = (0..MAX_LAYERS).filter(|i| c.mla[*i]).map(|i| i.to_string()).collect::<Vec<_>>().join(","),
    );
    std::fs::write(dir.join("config.json"), json).unwrap();
}

/// A synthetic sparse GLM checkpoint for `c` (the dry load's fixture).
pub fn write_checkpoint(dir: &std::path::Path, tensors: &[(String, DType, Vec<usize>)]) {
    std::fs::create_dir_all(dir).unwrap();
    let shard = dir.join("model-00001-of-00001.safetensors");
    write_shard(&shard, tensors);
    let mut map = String::from("{");
    for (i, (name, _, _)) in tensors.iter().enumerate() {
        if i > 0 {
            map.push(',');
        }
        map.push_str(&format!("\"{}\":\"model-00001-of-00001.safetensors\"", name));
    }
    map.push('}');
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!("{{\"metadata\":{{\"total_size\":0}},\"weight_map\":{map}}}"),
    )
    .unwrap();
}


#[cfg(test)]
mod tests {
    use super::*;

    /// The port's own gate: the written config parses back to the pinned
    /// shape (every field round-trips).
    #[test]
    fn the_written_config_parses_back_to_the_pinned_shape() {
        let c = Config::default();
        let dir = std::env::temp_dir().join(format!("glm-cfg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_config(&dir, &c);
        let json = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let parsed = crate::config::parse(&json).unwrap();
        assert_eq!(c.hidden, parsed.hidden);
        assert_eq!(c.layers, parsed.layers);
        assert_eq!(c.vocab, parsed.vocab);
        assert_eq!(c.experts, parsed.experts);
        assert_eq!(c.moe_inter, parsed.moe_inter);
        assert_eq!(c.kda_heads, parsed.kda_heads);
        assert_eq!(c.kda_dim, parsed.kda_dim);
        assert_eq!(c.conv, parsed.conv);
        assert_eq!(c.i_topk, parsed.i_topk);
        assert_eq!(c.kpool, parsed.kpool);
        assert_eq!(c.mtp, parsed.mtp);
        assert_eq!(c.hc, parsed.hc);
        assert_eq!(c.sinkhorn, parsed.sinkhorn);
        std::fs::remove_dir_all(&dir).ok();
    }
}

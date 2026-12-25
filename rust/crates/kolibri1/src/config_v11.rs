//! Kolibri 1.1's config fields over Kolibri-1's: dense MLP layers, layers reading
//! another's cache, the context cap.
//!
//! Port of `zig/src/families/kolibri1/config_v11.zig` (200 lines).

use serde_json::{Map, Value};

use crate::config::{Config, ConfigError, Why};

fn ints<'a>(
    o: &'a Map<String, Value>,
    key: &str,
    why: &mut Why,
) -> Result<&'a Vec<Value>, ConfigError> {
    let Some(v) = o.get(key) else {
        why.set(format!("config.json has no {key}"));
        return Err(ConfigError::BadConfig);
    };
    let Some(arr) = v.as_array() else {
        why.set(format!("config.json's {key} is not a list"));
        return Err(ConfigError::BadConfig);
    };
    for x in arr {
        if x.as_i64().is_none_or(|i| i < 0) {
            why.set(format!(
                "config.json's {key} holds something other than a layer number"
            ));
            return Err(ConfigError::BadConfig);
        }
    }
    Ok(arr)
}

fn positive(o: &Map<String, Value>, key: &str, why: &mut Why) -> Result<usize, ConfigError> {
    let Some(v) = o.get(key) else {
        why.set(format!("config.json has no {key}"));
        return Err(ConfigError::BadConfig);
    };
    match v.as_i64() {
        Some(i) if i > 0 => Ok(i as usize),
        _ => {
            why.set(format!("config.json's {key} is not a positive integer"));
            Err(ConfigError::BadConfig)
        }
    }
}

/// The 1.1 fields into `c`, whose layer kinds `parse` has read (`full`:
/// indexed_attention).
///
/// Upstream: `config_v11.zig:28  pub fn extend`.
///
/// # Errors
/// [`ConfigError`] with `why` filled.
pub fn extend(c: &mut Config, o: &Map<String, Value>, why: &mut Why) -> Result<(), ConfigError> {
    c.v11 = true;
    c.dense_width = positive(o, "mlp_only_intermediate_size", why)?;
    if c.dense_width % 128 != 0 {
        why.set(format!(
            "dense layers {} wide: this engine takes whole 128 blocks",
            c.dense_width
        ));
        return Err(ConfigError::UnsupportedShapes);
    }
    for x in ints(o, "mlp_only_layers", why)? {
        let i = x.as_u64().unwrap_or(u64::MAX) as usize;
        if i >= c.layers || c.dense[i] {
            why.set(format!(
                "mlp_only_layers names layer {i} twice or past the {} layers",
                c.layers
            ));
            return Err(ConfigError::BadConfig);
        }
        c.dense[i] = true;
    }
    let src = ints(o, "kv_source_layers", why)?;
    if src.len() != c.layers {
        why.set(format!(
            "kv_source_layers names {} layers, not {}",
            src.len(),
            c.layers
        ));
        return Err(ConfigError::BadConfig);
    }
    for (i, x) in src.iter().enumerate() {
        let s = x.as_u64().unwrap_or(u64::MAX) as usize;
        if s == i {
            continue;
        }
        // a layer reads an earlier indexed layer's own cache; sliding layers
        // keep theirs (rings, RoPE'd keys)
        if s > i
            || !c.full[i]
            || !c.full[s]
            || c.kv_from[s].is_some()
        {
            why.set(format!(
                "kv_source_layers: layer {i} reads layer {s}'s keys; this engine takes an earlier indexed layer that keeps its own"
            ));
            return Err(ConfigError::UnsupportedLayer);
        }
        c.kv_from[i] = Some(s as u8);
    }
    // the longest context: one scoring stage over every key, index_pool_size
    // (indexed.zig; two stages not wired yet)
    c.index = crate::config::Index {
        owners: [false; crate::config::MAX_LAYERS],
        topk: positive(o, "index_topk", why)?,
        local: positive(o, "index_num_local_tokens", why)?,
        sink: positive(o, "index_num_sink_tokens", why)?,
        pool: positive(o, "index_pool_size", why)?,
        compression: positive(o, "index_compression", why)?,
        heads: positive(o, "index_num_heads", why)?,
    };
    for x in ints(o, "index_layers", why)? {
        let i = x.as_u64().unwrap_or(u64::MAX) as usize;
        if i >= c.layers || !c.full[i] || c.index.owners[i] {
            why.set(format!(
                "index_layers names layer {i}: not an indexed layer, twice, or past the {} layers",
                c.layers
            ));
            return Err(ConfigError::BadConfig);
        }
        c.index.owners[i] = true;
    }
    if c.index.heads != c.heads / c.kv_heads {
        // the scores read one KV group's query heads (sparse.indexHeads)
        why.set(format!(
            "index_num_heads {}: this engine scores with one KV group's {} query heads",
            c.index.heads,
            c.heads / c.kv_heads
        ));
        return Err(ConfigError::UnsupportedLayer);
    }
    if c.index.topk + c.index.local + c.index.sink > c.index.pool {
        why.set(format!(
            "index_topk + local + sink {} past index_pool_size {}",
            c.index.topk + c.index.local + c.index.sink,
            c.index.pool
        ));
        return Err(ConfigError::BadConfig);
    }
    // index_compression: the second stage's, past index_pool_size keys, where
    // this engine's context stops
    c.max_context = c.index.pool;
    if let Some(v) = o.get("kv_cache_qat") {
        if v.as_bool() != Some(true) {
            why.set(format!(
                "kv_cache_qat {v}: this engine keeps indexed layers' K and V as NVFP4, as the checkpoint was trained"
            ));
            return Err(ConfigError::UnsupportedQuantization);
        }
    }
    Ok(())
}

/// Kolibri 1.1's config.json at e9515166 (indexed layers every fifth), its
/// module list cut to two entries.
pub const PINNED: &str = r#"{"model_type": "kolibri1_1", "hidden_size": 2560, "num_hidden_layers": 50, "num_attention_heads": 48,
 "num_key_value_heads": 4, "head_dim": 128, "rms_norm_eps": 1e-06, "vocab_size": 128000, "rope_theta": 10000.0,
 "num_experts": 384, "num_experts_per_tok": 6, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
 "mlp_only_layers": [0, 1], "mlp_only_intermediate_size": 3584,
 "norm_topk_prob": false, "sliding_window": 513, "eos_token_id": 127906, "pad_token_id": 127901,
 "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "indexed_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "indexed_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "indexed_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "indexed_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "indexed_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "indexed_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "indexed_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "indexed_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "indexed_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "indexed_attention"],
 "index_layers": [4, 14, 19, 29],
 "kv_source_layers": [0, 1, 2, 3, 4, 5, 6, 7, 8, 4, 10, 11, 12, 13, 4, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
  25, 26, 27, 28, 29, 30, 31, 32, 33, 29, 35, 36, 37, 38, 29, 40, 41, 42, 43, 29, 45, 46, 47, 48, 4],
 "index_topk": 2048, "index_pool_size": 16384, "index_compression": 16, "index_num_local_tokens": 128,
 "index_num_sink_tokens": 8, "index_num_heads": 12, "kv_cache_qat": true,
 "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
  "modules_to_not_convert": ["lm_head", "model.layers.0.self_attn.q_proj"]}}"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    fn refused(text: &str, err: ConfigError, word: &str) {
        let mut why = Why::default();
        assert_eq!(config::parse(text, &mut why), Err(err));
        assert!(
            why.text().contains(word),
            "refusal \"{}\" does not name \"{word}\"",
            why.text()
        );
    }

    /// Upstream: `config_v11.zig:139  test "kolibri1_1: dense layers, the shared caches and the 16,384-token cap from the pinned config"`.
    #[test]
    fn kolibri1_1_dense_layers_the_shared_caches_and_the_16384_token_cap_from_the_pinned_config() {
        let mut why = Why::default();
        let c = config::parse(PINNED, &mut why).unwrap();
        config::check_shapes(&c, &mut why).unwrap();
        assert!(c.v11 && c.dense[0] && c.dense[1] && !c.dense[2]);
        assert_eq!(c.dense_width, 3584);
        assert!(c.full[4] && c.full[49] && !c.full[5]);
        let want: [(usize, Option<u8>); 11] = [
            (4, None),
            (9, Some(4)),
            (14, Some(4)),
            (19, None),
            (24, None),
            (29, None),
            (34, Some(29)),
            (39, Some(29)),
            (44, Some(29)),
            (49, Some(4)),
            (0, None),
        ];
        for (layer, from) in want {
            assert_eq!(c.kv_from[layer], from);
        }
        assert_eq!(c.max_context, 16384);
    }

    /// Upstream: `config_v11.zig:151  test "kolibri1_1 activation scratch: 3,584-wide dense layers fit, a 3,712-wide one is sized for (no overrun)"`.
    #[test]
    fn kolibri1_1_activation_scratch_3584_wide_dense_layers_fit_a_3712_wide_one_is_sized_for_no_overrun() {
        let mut why = Why::default();
        let mut c = config::parse(PINNED, &mut why).unwrap();
        assert!(c.act_width() >= c.dense_width);
        c.dense_width = 3712;
        assert!((c.top_k + 1) * c.moe_width < c.dense_width);
        assert!(c.act_width() >= c.dense_width);
    }

    /// Upstream: `config_v11.zig:160  test "kolibri1_1 refusals: a sliding or later source, a source that borrows, bad dense lists, 1.1 fields on kolibri1, bf16 K/V"`.
    #[test]
    fn kolibri1_1_refusals_a_sliding_or_later_source_a_source_that_borrows_bad_dense_lists_11_fields_on_kolibri1_bf16_kv()
    {
        let sliding = PINNED.replace("[0, 1, 2, 3, 4,", "[0, 0, 2, 3, 4,");
        refused(&sliding, ConfigError::UnsupportedLayer, "layer 1 reads layer 0");
        let chain = PINNED.replace("29, 45, 46, 47, 48, 4]", "29, 45, 46, 47, 48, 9]");
        refused(&chain, ConfigError::UnsupportedLayer, "layer 49 reads layer 9");
        let later = PINNED.replace("23, 24,", "23, 29,");
        refused(&later, ConfigError::UnsupportedLayer, "layer 24 reads layer 29");
        let short = PINNED.replace(", 29, 45, 46, 47, 48, 4]", ", 29, 45, 46, 47, 48]");
        refused(&short, ConfigError::BadConfig, "49 layers, not 50");
        let twice = PINNED.replace("\"mlp_only_layers\": [0, 1]", "\"mlp_only_layers\": [0, 0]");
        refused(&twice, ConfigError::BadConfig, "layer 0 twice");
        let odd = PINNED.replace(
            "\"mlp_only_intermediate_size\": 3584",
            "\"mlp_only_intermediate_size\": 3500",
        );
        refused(&odd, ConfigError::UnsupportedShapes, "3500 wide");
        let nocap = PINNED.replace("\"index_topk\": 2048, ", "");
        refused(&nocap, ConfigError::BadConfig, "index_topk");
        let old = config::PINNED.replace(
            "\"norm_topk_prob\"",
            "\"mlp_only_layers\": [0], \"norm_topk_prob\"",
        );
        refused(&old, ConfigError::BadConfig, "belong to kolibri1_1");
        let plain = config::PINNED.replace(
            "\"norm_topk_prob\"",
            "\"index_layers\": [4], \"norm_topk_prob\"",
        );
        refused(&plain, ConfigError::BadConfig, "index_layers belongs to kolibri1_1");
        let mixed = PINNED.replace("\"indexed_attention\"]", "\"full_attention\"]");
        refused(&mixed, ConfigError::UnsupportedLayer, "full_attention");
        let heads = PINNED.replace("\"index_num_heads\": 12", "\"index_num_heads\": 16");
        refused(&heads, ConfigError::UnsupportedLayer, "index_num_heads 16");
        let wide = PINNED.replace("\"index_topk\": 2048", "\"index_topk\": 16300");
        refused(&wide, ConfigError::BadConfig, "past index_pool_size 16384");
        let bf16 = PINNED.replace("\"kv_cache_qat\": true", "\"kv_cache_qat\": false");
        refused(&bf16, ConfigError::UnsupportedQuantization, "kv_cache_qat false");
    }
}

//! Unlimited-OCR-2's geometry and the check that a checkpoint's config.json is that geometry.
//!
//! Port of `zig/src/families/uocr/config.zig` (224 lines).

use serde_json::Value;

/// The decoder: DeepSeek-V2's skeleton with plain multi-head attention.
/// Upstream: `config.zig:5  pub const hidden` .. `config.zig:15  pub const eps`.
pub const HIDDEN: usize = 1280;
pub const LAYERS: usize = 12;
pub const HEADS: usize = 10;
pub const HEAD_DIM: usize = 128;
pub const DENSE_FFN: usize = 6848;
pub const EXPERTS: usize = 64;
pub const EXPERT_FFN: usize = 896;
pub const SHARED_FFN: usize = 2 * EXPERT_FFN;
pub const TOP_K: usize = 6;
pub const VOCAB: usize = 129280;
pub const EPS: f32 = 1e-6;

/// Sparse attention constants. Upstream: `config.zig:18` .. `config.zig:28`.
pub const BLOCK: usize = 32;
pub const LOCAL_BLOCKS: usize = 4;
pub const LOCAL: usize = BLOCK * LOCAL_BLOCKS;
pub const READ_BLOCKS: usize = 12;
pub const RANKED_BLOCKS: usize = 16;
pub const ROUTER_DIM: usize = 128;
pub const ROUTER_FLOOR: f32 = 1e-4;
/// Upstream: `config.zig:26  pub const router_scale`.
pub fn router_scale() -> f32 {
    128.0 / (ROUTER_DIM as f32).sqrt()
}
pub const ROUTER_SCALE_NUMERATOR: f32 = 128.0;
/// Upstream: `config.zig:28  pub const page_image_tokens`.
pub const PAGE_IMAGE_TOKENS: usize = 273;

/// Upstream: `config.zig:31` .. `config.zig:34`.
pub const ROPE_PAIRS: usize = 64;
pub const TOK_PAIRS: usize = 63;
pub const TOK_THETA: f32 = 10000.0;
pub const PAGE_MOD: u32 = 2;

/// Pair i's inverse frequency: 1 / 10000^(f32(i) / 63), each step in fp32.
/// Upstream: `config.zig:37  pub fn invTok`.
#[must_use]
pub fn inv_tok(i: usize) -> f32 {
    let e = i as f32 / TOK_PAIRS as f32;
    let p = (TOK_THETA as f64).powf(e as f64) as f32;
    1.0 / p
}

/// fp32 to bf16, to nearest even; a NaN keeps its sign and is quieted like upstream.
/// Upstream: `config.zig:53  fn bf16`.
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    (b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1) >> 16) as u16
}

/// A position's rotary row: cos and sin of each pair's fp32 angle, rounded once to fp32 then bf16.
/// Upstream: `config.zig:44  pub fn rope`.
pub fn rope(tok: u32, page: u32, cos: &mut [u16; ROPE_PAIRS], sin: &mut [u16; ROPE_PAIRS]) {
    for i in 0..ROPE_PAIRS {
        let angle: f32 = if i < TOK_PAIRS {
            tok as f32 * inv_tok(i)
        } else {
            (page % PAGE_MOD) as f32
        };
        cos[i] = bf16((angle as f64).cos() as f32);
        sin[i] = bf16((angle as f64).sin() as f32);
    }
}

/// Upstream: `config.zig:60` .. `config.zig:69`.
pub const BOS: u32 = 0;
pub const EOS: u32 = 1;
pub const IMAGE_TOKEN: u32 = 128815;
pub const PAGE_TOKEN: u32 = 128827;
pub const INSTRUCTION: [u32; 4] = [37460, 4366, 76466, 16];
pub const MAX_PAGE_TOKENS: u32 = 20000;
pub const MAX_CONTEXT: usize = 131072;

/// The image encoder constants. Upstream: `config.zig:72` .. `config.zig:96`.
pub const BASE_SIZE: usize = 1024;
pub const TILE_SIZE: usize = 640;
pub const MAX_TILES: usize = 16;
pub const PATCH: usize = 16;
pub const SAM_WIDTH: usize = 768;
pub const SAM_LAYERS: usize = 12;
pub const SAM_HEADS: usize = 12;
pub const SAM_HEAD_DIM: usize = 64;
pub const SAM_FFN: usize = 3072;
pub const SAM_WINDOW: usize = 14;
pub const SAM_GLOBAL: [usize; 4] = [2, 5, 8, 11];
pub const SAM_GRID: usize = BASE_SIZE / PATCH;
pub const NECK_WIDTH: usize = 256;
pub const NET2_WIDTH: usize = 512;
pub const NET3_WIDTH: usize = 1024;
pub const SAM_EPS: f32 = 1e-6;
pub const CLIP_WIDTH: usize = 1024;
pub const CLIP_LAYERS: usize = 24;
pub const CLIP_HEADS: usize = 16;
pub const CLIP_HEAD_DIM: usize = 64;
pub const CLIP_FFN: usize = 4096;
pub const CLIP_POSITIONS: usize = 257;
pub const CLIP_EPS: f32 = 1e-5;
pub const FUSED: usize = CLIP_WIDTH + NET3_WIDTH;

/// Feature rows a side. Upstream: `config.zig:99  pub fn side`.
#[must_use]
pub fn side(size: usize) -> usize {
    size / PATCH / 4
}

/// Whether SAM block `i` attends globally rather than in 14 x 14 windows.
/// Upstream: `config.zig:102  pub fn isGlobal`.
#[must_use]
pub fn is_global(i: usize) -> bool {
    SAM_GLOBAL.contains(&i)
}

fn number(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

/// Why `config.json` is not Unlimited-OCR-2's geometry, or Ok(None) when it is.
/// Upstream: `config.zig:109  pub fn problem`.
///
/// # Errors
/// Never fails: a parse refusal is reported as `Ok(Some("config.json is not JSON"))`
/// exactly as upstream's caught parse returns that reason.
pub fn problem(text: &str) -> Result<Option<&'static str>, crate::ConfigError> {
    let root: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(_) => return Ok(Some("config.json is not JSON")),
    };
    let Some(o) = root.as_object() else {
        return Ok(Some("config.json is not an object"));
    };
    let want_ints: [(&str, i64, &'static str); 14] = [
        ("hidden_size", HIDDEN as i64, "hidden_size is not Unlimited-OCR-2's"),
        ("num_hidden_layers", LAYERS as i64, "num_hidden_layers is not Unlimited-OCR-2's"),
        ("num_attention_heads", HEADS as i64, "num_attention_heads is not Unlimited-OCR-2's"),
        ("num_key_value_heads", HEADS as i64, "num_key_value_heads is not Unlimited-OCR-2's"),
        ("intermediate_size", DENSE_FFN as i64, "intermediate_size is not Unlimited-OCR-2's"),
        ("moe_intermediate_size", EXPERT_FFN as i64, "moe_intermediate_size is not Unlimited-OCR-2's"),
        ("n_routed_experts", EXPERTS as i64, "n_routed_experts is not Unlimited-OCR-2's"),
        ("n_shared_experts", 2, "n_shared_experts is not Unlimited-OCR-2's"),
        ("num_experts_per_tok", TOP_K as i64, "num_experts_per_tok is not Unlimited-OCR-2's"),
        ("first_k_dense_replace", 1, "first_k_dense_replace is not Unlimited-OCR-2's"),
        ("moe_layer_freq", 1, "moe_layer_freq is not Unlimited-OCR-2's"),
        ("vocab_size", VOCAB as i64, "vocab_size is not Unlimited-OCR-2's"),
        ("bos_token_id", BOS as i64, "bos_token_id is not Unlimited-OCR-2's"),
        ("eos_token_id", EOS as i64, "eos_token_id is not Unlimited-OCR-2's"),
    ];
    for (key, want, why) in want_ints {
        let Some(v) = o.get(key) else {
            return Ok(Some(missing_msg(key)));
        };
        if v.as_i64() != Some(want) {
            return Ok(Some(why));
        }
    }
    let Some(mt) = o.get("model_type") else {
        return Ok(Some("config.json has no model_type"));
    };
    if mt.as_str() != Some("unlimited-ocr") {
        return Ok(Some("model_type is not unlimited-ocr"));
    }
    let flags = [
        ("norm_topk_prob", false, "norm_topk_prob is not Unlimited-OCR-2's"),
        ("use_mla", false, "use_mla is not Unlimited-OCR-2's"),
        ("attention_bias", false, "attention_bias is not Unlimited-OCR-2's"),
        ("tie_word_embeddings", false, "tie_word_embeddings is not Unlimited-OCR-2's"),
    ];
    for (key, want, why) in flags {
        if let Some(v) = o.get(key) {
            if v.as_bool() != Some(want) {
                return Ok(Some(why));
            }
        }
    }
    let strings = [
        ("topk_method", "greedy", "topk_method is not Unlimited-OCR-2's"),
        ("scoring_func", "softmax", "scoring_func is not Unlimited-OCR-2's"),
        ("hidden_act", "silu", "hidden_act is not Unlimited-OCR-2's"),
    ];
    for (key, want, why) in strings {
        let Some(v) = o.get(key) else {
            return Ok(Some(missing_msg(key)));
        };
        if v.as_str() != Some(want) {
            return Ok(Some(why));
        }
    }
    if let Some(v) = o.get("routed_scaling_factor") {
        if number(v) != 1.0 {
            return Ok(Some("routed_scaling_factor is not 1"));
        }
    }
    if let Some(v) = o.get("rms_norm_eps") {
        if number(v) != 1e-6 {
            return Ok(Some("rms_norm_eps is not 1e-6"));
        }
    }
    let Some(sp) = o.get("sparse_attention_config") else {
        return Ok(Some("config.json has no sparse_attention_config"));
    };
    let Some(spo) = sp.as_object() else {
        return Ok(Some("sparse_attention_config is not an object"));
    };
    let sp_ints: [(&str, i64, &'static str); 8] = [
        ("sparse_block_size", BLOCK as i64, "sparse_attention_config.sparse_block_size is not Unlimited-OCR-2's"),
        ("sparse_local_block", LOCAL_BLOCKS as i64, "sparse_attention_config.sparse_local_block is not Unlimited-OCR-2's"),
        ("dash_topk_blocks", READ_BLOCKS as i64, "sparse_attention_config.dash_topk_blocks is not Unlimited-OCR-2's"),
        ("image_token_id", IMAGE_TOKEN as i64, "sparse_attention_config.image_token_id is not Unlimited-OCR-2's"),
        ("page_token_id", PAGE_TOKEN as i64, "sparse_attention_config.page_token_id is not Unlimited-OCR-2's"),
        ("sparse_rope_page_pairs", 1, "sparse_attention_config.sparse_rope_page_pairs is not Unlimited-OCR-2's"),
        ("sparse_rope_page_mod", PAGE_MOD as i64, "sparse_attention_config.sparse_rope_page_mod is not Unlimited-OCR-2's"),
        ("per_page_image_tokens", PAGE_IMAGE_TOKENS as i64, "sparse_attention_config.per_page_image_tokens is not Unlimited-OCR-2's"),
    ];
    for (key, want, why) in sp_ints {
        let Some(v) = spo.get(key) else {
            return Ok(Some(sp_missing(key)));
        };
        if v.as_i64() != Some(want) {
            return Ok(Some(why));
        }
    }
    let sp_strings = [
        ("sparse_main_rope_mode", "page2d", "sparse_attention_config.sparse_main_rope_mode is not Unlimited-OCR-2's"),
        ("sparse_rope_mode", "page2d", "sparse_attention_config.sparse_rope_mode is not Unlimited-OCR-2's"),
        ("dash_stage0", "head_cls", "sparse_attention_config.dash_stage0 is not Unlimited-OCR-2's"),
    ];
    for (key, want, why) in sp_strings {
        let Some(v) = spo.get(key) else {
            return Ok(Some(sp_missing(key)));
        };
        if v.as_str() != Some(want) {
            return Ok(Some(why));
        }
    }
    let sp_numbers = [
        ("sparse_rope_tok_theta", 10000.0, "sparse_attention_config.sparse_rope_tok_theta is not Unlimited-OCR-2's"),
        ("sparse_rope_page_theta", 256.0, "sparse_attention_config.sparse_rope_page_theta is not Unlimited-OCR-2's"),
        ("dash_sigma", 1.0, "sparse_attention_config.dash_sigma is not Unlimited-OCR-2's"),
    ];
    for (key, want, why) in sp_numbers {
        let Some(v) = spo.get(key) else {
            return Ok(Some(sp_missing(key)));
        };
        if number(v) != want {
            return Ok(Some(why));
        }
    }
    let Some(tok_mode) = spo.get("sparse_main_rope_tok_freq_mode") else {
        return Ok(Some("sparse_attention_config lacks sparse_main_rope_tok_freq_mode"));
    };
    if tok_mode.as_str() != Some("resample") {
        return Ok(Some("sparse_attention_config.sparse_main_rope_tok_freq_mode is not resample"));
    }
    let per_layer = [
        ("dash_scale_per_layer", ROUTER_DIM as f64, "sparse_attention_config.dash_scale_per_layer is not Unlimited-OCR-2's"),
        ("dash_floor_per_layer", f64::from(ROUTER_FLOOR), "sparse_attention_config.dash_floor_per_layer is not Unlimited-OCR-2's"),
    ];
    for (key, want, why) in per_layer {
        let Some(v) = spo.get(key) else {
            return Ok(Some(sp_missing(key)));
        };
        let Some(arr) = v.as_array() else {
            return Ok(Some(one_per_layer(key)));
        };
        if arr.len() != LAYERS {
            return Ok(Some(one_per_layer(key)));
        }
        for x in arr {
            if (number(x) - want).abs() > 1e-6 * want {
                return Ok(Some(why));
            }
        }
    }
    Ok(None)
}

// Upstream concatenates the key at compile time (`"config.json lacks " ++ w[0]`).
// The port returns &'static str, so these helpers map the fixed keys to the same text.
fn missing_msg(key: &str) -> &'static str {
    match key {
        "hidden_size" => "config.json lacks hidden_size",
        "num_hidden_layers" => "config.json lacks num_hidden_layers",
        "num_attention_heads" => "config.json lacks num_attention_heads",
        "num_key_value_heads" => "config.json lacks num_key_value_heads",
        "intermediate_size" => "config.json lacks intermediate_size",
        "moe_intermediate_size" => "config.json lacks moe_intermediate_size",
        "n_routed_experts" => "config.json lacks n_routed_experts",
        "n_shared_experts" => "config.json lacks n_shared_experts",
        "num_experts_per_tok" => "config.json lacks num_experts_per_tok",
        "first_k_dense_replace" => "config.json lacks first_k_dense_replace",
        "moe_layer_freq" => "config.json lacks moe_layer_freq",
        "vocab_size" => "config.json lacks vocab_size",
        "bos_token_id" => "config.json lacks bos_token_id",
        "eos_token_id" => "config.json lacks eos_token_id",
        "topk_method" => "config.json lacks topk_method",
        "scoring_func" => "config.json lacks scoring_func",
        "hidden_act" => "config.json lacks hidden_act",
        _ => "config.json lacks a required field",
    }
}

fn sp_missing(key: &str) -> &'static str {
    match key {
        "sparse_block_size" => "sparse_attention_config lacks sparse_block_size",
        "sparse_local_block" => "sparse_attention_config lacks sparse_local_block",
        "dash_topk_blocks" => "sparse_attention_config lacks dash_topk_blocks",
        "image_token_id" => "sparse_attention_config lacks image_token_id",
        "page_token_id" => "sparse_attention_config lacks page_token_id",
        "sparse_rope_page_pairs" => "sparse_attention_config lacks sparse_rope_page_pairs",
        "sparse_rope_page_mod" => "sparse_attention_config lacks sparse_rope_page_mod",
        "per_page_image_tokens" => "sparse_attention_config lacks per_page_image_tokens",
        "sparse_main_rope_mode" => "sparse_attention_config lacks sparse_main_rope_mode",
        "sparse_rope_mode" => "sparse_attention_config lacks sparse_rope_mode",
        "dash_stage0" => "sparse_attention_config lacks dash_stage0",
        "sparse_rope_tok_theta" => "sparse_attention_config lacks sparse_rope_tok_theta",
        "sparse_rope_page_theta" => "sparse_attention_config lacks sparse_rope_page_theta",
        "dash_sigma" => "sparse_attention_config lacks dash_sigma",
        "dash_scale_per_layer" => "sparse_attention_config lacks dash_scale_per_layer",
        "dash_floor_per_layer" => "sparse_attention_config lacks dash_floor_per_layer",
        _ => "sparse_attention_config lacks a required field",
    }
}

fn one_per_layer(key: &str) -> &'static str {
    match key {
        "dash_scale_per_layer" => "sparse_attention_config.dash_scale_per_layer is not one value a layer",
        _ => "sparse_attention_config.dash_floor_per_layer is not one value a layer",
    }
}

/// Fails with the reason when `config.json` is not Unlimited-OCR-2's geometry.
/// Upstream: `config.zig:180  pub fn check`.
///
/// # Errors
/// [`crate::ConfigError::UnsupportedConfig`] with the reason.
pub fn check(text: &str) -> Result<(), crate::ConfigError> {
    match problem(text)? {
        Some(why) => Err(crate::ConfigError::UnsupportedConfig(why)),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `config.zig:188` — the release's geometry is admitted and a
    /// changed one is refused with its reason.
    #[test]
    fn the_releases_geometry_is_admitted_and_a_changed_one_is_refused_with_its_reason() {
        let good = "{\"model_type\":\"unlimited-ocr\",\"hidden_size\":1280,\"num_hidden_layers\":12,\"num_attention_heads\":10,\
\"num_key_value_heads\":10,\"intermediate_size\":6848,\"moe_intermediate_size\":896,\"n_routed_experts\":64,\
\"n_shared_experts\":2,\"num_experts_per_tok\":6,\"first_k_dense_replace\":1,\"moe_layer_freq\":1,\"vocab_size\":129280,\
\"bos_token_id\":0,\"eos_token_id\":1,\"norm_topk_prob\":false,\"use_mla\":false,\"attention_bias\":false,\
\"tie_word_embeddings\":false,\"topk_method\":\"greedy\",\"scoring_func\":\"softmax\",\"hidden_act\":\"silu\",\
\"routed_scaling_factor\":1.0,\"rms_norm_eps\":1e-06,\"sparse_attention_config\":{\"sparse_block_size\":32,\
\"sparse_local_block\":4,\"dash_topk_blocks\":12,\"image_token_id\":128815,\"page_token_id\":128827,\
\"sparse_rope_page_pairs\":1,\"sparse_rope_page_mod\":2,\"per_page_image_tokens\":273,\"sparse_main_rope_mode\":\"page2d\",\"sparse_rope_mode\":\"page2d\",\
\"dash_stage0\":\"head_cls\",\"sparse_rope_tok_theta\":10000.0,\"sparse_rope_page_theta\":256.0,\"dash_sigma\":1.0,\
\"sparse_main_rope_tok_freq_mode\":\"resample\",\"dash_scale_per_layer\":[128,128,128,128,128,128,128,128,128,128,128,128],\
\"dash_floor_per_layer\":[1e-4,1e-4,1e-4,1e-4,1e-4,1e-4,1e-4,1e-4,1e-4,1e-4,1e-4,1e-4]}}";
        assert_eq!(problem(good).unwrap(), None);
        let bad = good.replace("\"num_experts_per_tok\":6", "\"num_experts_per_tok\":8");
        assert_eq!(
            problem(&bad).unwrap(),
            Some("num_experts_per_tok is not Unlimited-OCR-2's")
        );
    }

    /// Mirrors `config.zig:208` — the rotary's inverse frequencies and a row's
    /// values are the release's. (`port-added`: Rust f32 bit casts.)
    #[test]
    fn the_rotarys_inverse_frequencies_and_a_rows_values_are_the_releases() {
        for (i, bits) in [0x3f800000u32, 0x3f5d2e59, 0x3f3f190e, 0x3f251b3a].into_iter().enumerate() {
            assert_eq!(bits, inv_tok(i).to_bits());
        }
        let mut c = [0u16; ROPE_PAIRS];
        let mut s = [0u16; ROPE_PAIRS];
        rope(1, 3, &mut c, &mut s);
        for (want, got) in [0.5390625f32, 0.6484375, 0.734375, 0.80078125].into_iter().zip(c[0..4].iter()) {
            assert_eq!(bf16(want), *got);
        }
        for (want, got) in [0.83984375f32, 0.76171875, 0.6796875, 0.6015625].into_iter().zip(s[0..4].iter()) {
            assert_eq!(bf16(want), *got);
        }
        assert_eq!(bf16(0.5390625), c[63]);
        rope(27143, 7, &mut c, &mut s);
        assert_eq!(bf16(0.9375), c[0]);
        assert_eq!(bf16(-181.0 / 512.0), s[0]);
    }
}

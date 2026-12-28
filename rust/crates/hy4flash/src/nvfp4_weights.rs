//! ModelOpt NVFP4 builds of Hy4-flash: the quantization block they carry,
//! and the tensor each name must be.
//!
//! Port of `zig/src/families/hy4_flash/nvfp4_weights.zig` (205 lines) and its
//! tests in `nvfp4_weights_test.zig` (101 lines). Upstream's allocator
//! arguments and `anytype` weights sink become a borrowed [`Weights`] sink.

use crate::config;

/// The NVFP4 group: one e4m3 scale for every 16 inputs of a row.
///
/// Upstream: `nvfp4_weights.zig:7  pub const group`.
pub const GROUP: usize = 16;

/// Stored tensor types the map distinguishes.
///
/// Upstream: `nvfp4_weights.zig:4  pub const DType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bf16,
    F32,
    I32,
    U8,
    F8E4M3,
}

/// The module's refusals (upstream's error names plus the config refusal
/// [`check`] propagates from [`config::Model::validate`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedHy4Quant,
    UnexpectedTensor,
    AskedTwice,
    Config(config::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedHy4Quant => f.write_str("UnsupportedHy4Quant"),
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            Error::AskedTwice => f.write_str("AskedTwice"),
            Error::Config(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        Error::Config(e)
    }
}

/// Where [`check`] reports each tensor by name, stored type and shape
/// (upstream's `anytype` weights argument).
pub trait Weights {
    /// Expect `name` to be stored as `dtype` with `shape`.
    ///
    /// # Errors
    /// The sink's refusal for a missing, repeated, or mismatched tensor.
    fn expect(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<(), Error>;
}

/// hf_quant_config.json's "quantization" block: ModelOpt NVFP4 in groups of
/// 16 is the one build this reads.
///
/// Upstream: `nvfp4_weights.zig:11  pub fn checkQuant`.
///
/// # Errors
/// [`Error::UnsupportedHy4Quant`] for malformed JSON, a missing or
/// non-object quantization block, another algorithm or group size, or a
/// non-null `kv_cache_quant_algo`.
pub fn check_quant(bytes: &[u8]) -> Result<(), Error> {
    let parsed: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|_| Error::UnsupportedHy4Quant)?;
    let root = parsed.as_object().ok_or(Error::UnsupportedHy4Quant)?;
    let q = root
        .get("quantization")
        .and_then(serde_json::Value::as_object)
        .ok_or(Error::UnsupportedHy4Quant)?;
    let algo = q.get("quant_algo").ok_or(Error::UnsupportedHy4Quant)?;
    if algo.as_str() != Some("NVFP4") {
        return Err(Error::UnsupportedHy4Quant);
    }
    let size = q.get("group_size").ok_or(Error::UnsupportedHy4Quant)?;
    if size.as_u64() != Some(GROUP as u64) {
        return Err(Error::UnsupportedHy4Quant);
    }
    if let Some(kv) = q.get("kv_cache_quant_algo") {
        if !kv.is_null() {
            return Err(Error::UnsupportedHy4Quant);
        }
    }
    Ok(())
}

fn expect<W: Weights + ?Sized>(
    weights: &mut W,
    prefix: &str,
    name: &str,
    suffix: &str,
    dtype: DType,
    shape: &[usize],
) -> Result<(), Error> {
    let full = format!("{prefix}{name}{suffix}");
    weights.expect(&full, dtype, shape)
}

/// One NVFP4 linear of `out` rows by `inputs` inputs: e2m1 codes two to a
/// byte, an e4m3 scale a 16 inputs, two f32 scalars.
///
/// Upstream: `nvfp4_weights.zig:29  fn linear`.
fn linear<W: Weights + ?Sized>(
    weights: &mut W,
    prefix: &str,
    name: &str,
    out: usize,
    inputs: usize,
) -> Result<(), Error> {
    if out == 0 || inputs == 0 || inputs % GROUP != 0 {
        return Err(Error::UnsupportedHy4Quant);
    }
    expect(
        weights,
        prefix,
        name,
        ".weight",
        DType::U8,
        &[out, inputs / 2],
    )?;
    expect(
        weights,
        prefix,
        name,
        ".weight_scale",
        DType::F8E4M3,
        &[out, inputs / GROUP],
    )?;
    expect(weights, prefix, name, ".weight_scale_2", DType::F32, &[])?;
    expect(weights, prefix, name, ".input_scale", DType::F32, &[])?;
    Ok(())
}

/// A SwiGLU MLP of width `inner` over `h`, its three projections NVFP4.
///
/// Upstream: `nvfp4_weights.zig:39  fn mlp`.
fn mlp<W: Weights + ?Sized>(
    weights: &mut W,
    prefix: &str,
    h: usize,
    inner: usize,
) -> Result<(), Error> {
    linear(weights, prefix, "gate_proj", inner, h)?;
    linear(weights, prefix, "up_proj", inner, h)?;
    linear(weights, prefix, "down_proj", h, inner)
}

/// Upstream: `nvfp4_weights.zig:46  fn bf16`.
fn bf16<W: Weights + ?Sized>(
    weights: &mut W,
    prefix: &str,
    name: &str,
    shape: &[usize],
) -> Result<(), Error> {
    expect(weights, prefix, name, ".weight", DType::Bf16, shape)
}

/// Upstream: `nvfp4_weights.zig:50  fn checkLayerNorms`.
fn check_layer_norms<W: Weights + ?Sized>(
    weights: &mut W,
    layer: &str,
    t: &config::Text,
) -> Result<(), Error> {
    for name in [
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.post_proj_norm",
    ] {
        bf16(weights, layer, name, &[t.hidden_size as usize])?;
    }
    bf16(
        weights,
        layer,
        "self_attn.q_a_layernorm",
        &[t.q_lora_rank as usize],
    )?;
    bf16(
        weights,
        layer,
        "self_attn.kv_a_layernorm",
        &[t.kv_lora_rank as usize],
    )
}

/// Upstream: `nvfp4_weights.zig:59  fn checkAttention`.
fn check_attention<W: Weights + ?Sized>(
    weights: &mut W,
    layer: &str,
    t: &config::Text,
    index: u32,
) -> Result<(), Error> {
    let h = t.hidden_size as usize;
    let heads = t.head_shape(index);
    let values = heads.heads as usize * heads.value as usize;
    check_layer_norms(weights, layer, t)?;
    bf16(
        weights,
        layer,
        "self_attn.q_a_proj",
        &[t.q_lora_rank as usize, h],
    )?;
    bf16(
        weights,
        layer,
        "self_attn.q_b_proj",
        &[heads.query_rows() as usize, t.q_lora_rank as usize],
    )?;
    bf16(
        weights,
        layer,
        "self_attn.kv_a_proj_with_mqa",
        &[t.kv_lora_rank as usize + heads.rotary as usize, h],
    )?;
    bf16(
        weights,
        layer,
        "self_attn.kv_b_proj",
        &[heads.kv_rows() as usize, t.kv_lora_rank as usize],
    )?;
    bf16(weights, layer, "self_attn.linear_gate", &[values, h])?;
    bf16(weights, layer, "self_attn.o_proj", &[h, values])?;
    expect(
        weights,
        layer,
        "self_attn.learnable_sink_param",
        "",
        DType::F32,
        &[heads.heads as usize],
    )?;
    if t.layer_types[index as usize] != config::Attention::DeepseekSparseAttention {
        return Ok(());
    }
    let c = t.compressed_indexer_head_dim as usize;
    let n = t.compressed_indexer_num_attention_heads as usize;
    let ix = "self_attn.compressed_indexer.";
    bf16(
        weights,
        layer,
        &format!("{ix}token_key_projection"),
        &[c, h],
    )?;
    bf16(
        weights,
        layer,
        &format!("{ix}query_projection"),
        &[n * c, t.q_lora_rank as usize],
    )?;
    bf16(
        weights,
        layer,
        &format!("{ix}head_weight_projection"),
        &[n, h],
    )?;
    expect(
        weights,
        layer,
        ix,
        "key_value_projection.weight",
        DType::F32,
        &[c, c],
    )?;
    expect(
        weights,
        layer,
        ix,
        "key_gate_projection.weight",
        DType::F32,
        &[c, c],
    )?;
    expect(
        weights,
        layer,
        ix,
        "intra_group_ape",
        DType::F32,
        &[t.compressed_indexer_compress_ratio as usize, c],
    )?;
    bf16(weights, layer, &format!("{ix}key_norm"), &[c])?;
    bf16(weights, layer, &format!("{ix}token_key_norm"), &[c])
}

/// Upstream: `nvfp4_weights.zig:86  fn checkStreams`.
fn check_streams<W: Weights + ?Sized>(
    weights: &mut W,
    layer: &str,
    t: &config::Text,
) -> Result<(), Error> {
    let hcs = t.hc_mult as usize;
    for hc in ["hc_attn_layer.hc_pre.", "hc_mlp_layer.hc_pre."] {
        expect(
            weights,
            layer,
            hc,
            "hc_fn",
            DType::F32,
            &[hcs * 2, hcs * t.hidden_size as usize],
        )?;
        expect(weights, layer, hc, "hc_base", DType::F32, &[hcs * 2])?;
        expect(weights, layer, hc, "hc_scale", DType::F32, &[2])?;
    }
    Ok(())
}

/// Upstream: `nvfp4_weights.zig:96  fn checkFeed`.
fn check_feed<W: Weights + ?Sized>(
    weights: &mut W,
    layer: &str,
    t: &config::Text,
    index: u32,
) -> Result<(), Error> {
    let h = t.hidden_size as usize;
    if t.mlp_layer_types[index as usize] == config::FeedForward::Dense {
        mlp(
            weights,
            &format!("{layer}mlp."),
            h,
            t.intermediate_size as usize,
        )?;
        return bf16(weights, layer, "mlp.post_fc2_norm", &[h]);
    }
    let inner = t.moe_intermediate_size as usize;
    let latent = t.routed_expert_hidden_size as usize;
    bf16(
        weights,
        layer,
        "mlp.gate",
        &[t.n_routed_experts as usize, h],
    )?;
    expect(
        weights,
        layer,
        "mlp.gate.e_score_correction_bias",
        "",
        DType::F32,
        &[t.n_routed_experts as usize],
    )?;
    bf16(weights, layer, "mlp.routed_expert_down_proj", &[latent, h])?;
    bf16(weights, layer, "mlp.routed_expert_up_proj", &[h, latent])?;
    bf16(weights, layer, "mlp.combine_output_norm", &[h])?;
    mlp(
        weights,
        &format!("{layer}mlp.shared_experts."),
        h,
        inner * t.n_shared_experts as usize,
    )?;
    for e in 0..t.n_routed_experts as usize {
        mlp(weights, &format!("{layer}mlp.experts.{e}."), latent, inner)?;
    }
    Ok(())
}

/// An Engram layer: its table is e4m3 rows with one BF16 scale a row,
/// everything else BF16 as released.
///
/// Upstream: `nvfp4_weights.zig:118  fn checkEngram`.
fn check_engram<W: Weights + ?Sized>(
    weights: &mut W,
    layer: &str,
    t: &config::Text,
    number: u32,
) -> Result<(), Error> {
    let orders = t.engram_max_ngram_size - 1;
    let rows = t.engram_rows(number)?;
    let head_width = (t.engram_n_embed_per_ngram / t.engram_n_head_per_ngram) as usize;
    let input = orders as usize * t.engram_n_embed_per_ngram as usize;
    let h = t.hidden_size as usize;
    let table = "engram_layer.multi_head_embedding.embedding.";
    expect(
        weights,
        layer,
        table,
        "weight",
        DType::F8E4M3,
        &[rows, head_width],
    )?;
    expect(
        weights,
        layer,
        table,
        "weight_scale_inv",
        DType::Bf16,
        &[rows],
    )?;
    expect(
        weights,
        layer,
        "engram_layer.lookup_table",
        "",
        DType::I32,
        &[t.engram_lookup_table_size as usize],
    )?;
    bf16(weights, layer, "engram_layer.value_proj", &[h, input])?;
    expect(
        weights,
        layer,
        "engram_layer.value_proj",
        ".bias",
        DType::Bf16,
        &[h],
    )?;
    expect(
        weights,
        layer,
        "engram_layer.unified_pre_gamma",
        "",
        DType::Bf16,
        &[h],
    )?;
    for head in 0..orders as usize * t.engram_n_head_per_ngram as usize {
        bf16(
            weights,
            layer,
            &format!("engram_layer.lookup_per_head_norms.{head}"),
            &[head_width],
        )?;
    }
    for stream in 0..t.hc_mult as usize {
        let key = format!("engram_layer.key_projs.{stream}");
        bf16(weights, layer, &key, &[h, input])?;
        expect(weights, layer, &key, ".bias", DType::Bf16, &[h])?;
        bf16(
            weights,
            layer,
            &format!("engram_layer.norm_key.{stream}"),
            &[h],
        )?;
        bf16(
            weights,
            layer,
            &format!("engram_layer.norm_query.{stream}"),
            &[h],
        )?;
        expect(
            weights,
            layer,
            &format!("engram_layer.unified_per_hc_scales.{stream}"),
            "",
            DType::Bf16,
            &[h],
        )?;
    }
    Ok(())
}

/// The DFly2 drafter, BF16 as released (its sink is BF16 too).
///
/// Upstream: `nvfp4_weights.zig:148  fn checkDraft`.
fn check_draft<W: Weights + ?Sized>(weights: &mut W, model: &config::Model) -> Result<(), Error> {
    let t = &model.text_config;
    let h = t.hidden_size as usize;
    let inner = match model.dfly_intermediate_size {
        Some(v) => v as usize,
        None => t
            .hidden_size
            .checked_mul(3)
            .ok_or(Error::Config(config::Error::Overflow))? as usize,
    };
    let root = "model.dfly_layers.";
    bf16(weights, root, "final_norm", &[h])?;
    bf16(weights, root, "confidence_head.proj", &[1, h])?;
    expect(
        weights,
        root,
        "confidence_head.proj.bias",
        "",
        DType::Bf16,
        &[1],
    )?;
    let fusion = format!("{root}mtp_fusion.");
    for name in ["enorm.weight", "hnorm.weight", "gate"] {
        expect(weights, &fusion, name, "", DType::Bf16, &[h])?;
    }
    bf16(weights, root, "mtp_fusion.eh_proj", &[h, h * 2])?;
    let correction = format!("{root}hidden_correction.");
    bf16(weights, &correction, "embed_norm", &[h])?;
    bf16(weights, &correction, "hidden_norm", &[h])?;
    bf16(weights, &correction, "gate_proj", &[h, h * 2])?;
    bf16(weights, &correction, "up_proj", &[h, h * 2])?;
    bf16(weights, &correction, "down_proj", &[h, h])?;
    for (draft_layer, &target_layer) in model.dfly_target_kv_layers.iter().enumerate() {
        let layer = format!("{root}{draft_layer}.");
        let heads = t.head_shape(target_layer);
        let channels = heads.heads as usize * heads.value as usize;
        check_layer_norms(weights, &layer, t)?;
        bf16(
            weights,
            &layer,
            "self_attn.q_a_proj",
            &[t.q_lora_rank as usize, h],
        )?;
        bf16(
            weights,
            &layer,
            "self_attn.q_b_proj",
            &[heads.query_rows() as usize, t.q_lora_rank as usize],
        )?;
        bf16(
            weights,
            &layer,
            "self_attn.kv_a_proj_with_mqa",
            &[t.kv_lora_rank as usize + heads.rotary as usize, h],
        )?;
        bf16(
            weights,
            &layer,
            "self_attn.kv_b_proj",
            &[heads.kv_rows() as usize, t.kv_lora_rank as usize],
        )?;
        bf16(weights, &layer, "self_attn.linear_gate", &[channels, h])?;
        bf16(weights, &layer, "self_attn.o_proj", &[h, channels])?;
        expect(
            weights,
            &layer,
            "self_attn.learnable_sink_param",
            "",
            DType::Bf16,
            &[heads.heads as usize],
        )?;
        bf16(weights, &layer, "mlp.gate_proj", &[inner, h])?;
        bf16(weights, &layer, "mlp.up_proj", &[inner, h])?;
        bf16(weights, &layer, "mlp.down_proj", &[h, inner])?;
    }
    Ok(())
}

/// Every text and drafter tensor of an NVFP4 build by name, stored type and
/// shape; the vision tower's patch embedding.
///
/// Upstream: `nvfp4_weights.zig:180  pub fn check`.
///
/// # Errors
/// The model's configuration refusal, [`Error::UnsupportedHy4Quant`] for a
/// zero or unaligned NVFP4 linear, or the [`Weights`] sink's refusal.
pub fn check<W: Weights + ?Sized>(weights: &mut W, model: &config::Model) -> Result<(), Error> {
    model.validate()?;
    let t = &model.text_config;
    let h = t.hidden_size as usize;
    let hcs = t.hc_mult as usize;
    bf16(
        weights,
        "model.",
        "embed_tokens",
        &[t.vocab_size as usize, h],
    )?;
    expect(
        weights,
        "",
        "lm_head.weight",
        "",
        DType::F32,
        &[t.vocab_size as usize, h],
    )?;
    bf16(weights, "model.", "norm", &[h])?;
    expect(
        weights,
        "model.hc_head.",
        "hc_head_fn",
        "",
        DType::F32,
        &[hcs, hcs * h],
    )?;
    expect(
        weights,
        "model.hc_head.",
        "hc_head_base",
        "",
        DType::F32,
        &[hcs],
    )?;
    expect(
        weights,
        "model.hc_head.",
        "hc_head_scale",
        "",
        DType::F32,
        &[1],
    )?;
    for i in 0..t.num_hidden_layers {
        let layer = format!("model.layers.{i}.");
        check_attention(weights, &layer, t, i)?;
        check_streams(weights, &layer, t)?;
        check_feed(weights, &layer, t, i)?;
        // Engram's layer numbers are one-based: number 2 sits in model.layers.1.
        if t.engram_layer_ids.contains(&(i + 1)) {
            check_engram(weights, &layer, t, i + 1)?;
        }
    }
    let v = &model.vision_config;
    bf16(
        weights,
        "vit.embeddings.",
        "patch_embedding",
        &[
            v.hidden_size as usize,
            3,
            v.patch_size as usize,
            v.patch_size as usize,
        ],
    )?;
    check_draft(weights, model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    const FIXTURE_CONFIG: &str = include_str!("../fixtures/config_fixture.json");
    const FIXTURE_HEADER: &str = include_str!("../fixtures/nvfp4_header.txt");

    #[derive(Clone, Copy)]
    struct Entry {
        dtype: DType,
        shape: [usize; 4],
        rank: usize,
        seen: bool,
    }

    /// Answers `check()` from a sample of a header: a name in the sample must
    /// match it, any other name is only counted.
    ///
    /// Upstream: `nvfp4_weights_test.zig:9  const Sample`.
    struct Sample {
        entries: BTreeMap<String, Entry>,
        asked: usize,
        rejected_buffer: [u8; 200],
        rejected: Option<usize>,
    }

    impl Sample {
        fn new() -> Sample {
            Sample {
                entries: BTreeMap::new(),
                asked: 0,
                rejected_buffer: [0; 200],
                rejected: None,
            }
        }

        fn load(&mut self, text: &str) {
            for line in text.split('\n') {
                if line.is_empty() {
                    continue;
                }
                let mut fields = line.split(' ').filter(|field| !field.is_empty());
                let name = fields.next().expect("name");
                let dtype_name = fields.next().expect("dtype");
                let dims = fields.next().expect("dims");
                let dtype = match dtype_name {
                    "BF16" => DType::Bf16,
                    "F32" => DType::F32,
                    "I32" => DType::I32,
                    "U8" => DType::U8,
                    "F8_E4M3" => DType::F8E4M3,
                    other => panic!("fixture dtype {other}"),
                };
                let mut entry = Entry {
                    dtype,
                    shape: [0; 4],
                    rank: 0,
                    seen: false,
                };
                if dims != "scalar" {
                    for d in dims.split('x').filter(|d| !d.is_empty()) {
                        entry.shape[entry.rank] = d.parse::<usize>().expect("dimension");
                        entry.rank += 1;
                    }
                }
                self.entries.insert(name.to_owned(), entry);
            }
        }

        fn rejected_name(&self) -> &str {
            let n = self.rejected.expect("a rejected tensor");
            std::str::from_utf8(&self.rejected_buffer[..n]).expect("utf8")
        }
    }

    impl Weights for Sample {
        fn expect(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<(), Error> {
            self.asked += 1;
            let Some(entry) = self.entries.get_mut(name) else {
                return Ok(());
            };
            if entry.seen {
                return Err(Error::AskedTwice);
            }
            entry.seen = true;
            if entry.dtype != dtype || &entry.shape[..entry.rank] != shape {
                self.rejected_buffer[..name.len()].copy_from_slice(name.as_bytes());
                self.rejected = Some(name.len());
                return Err(Error::UnexpectedTensor);
            }
            Ok(())
        }
    }

    /// Mirrors `nvfp4_weights_test.zig:55`: the NVFP4 map asks for every
    /// tensor of the published build, as it is stored.
    #[test]
    fn the_nvfp4_map_asks_for_every_tensor_of_the_published_build_as_it_is_stored() {
        let parsed = config::parse(FIXTURE_CONFIG.as_bytes()).expect("fixture config");
        let mut sample = Sample::new();
        sample.load(FIXTURE_HEADER);
        assert_eq!(344, sample.entries.len());
        if let Err(err) = check(&mut sample, &parsed) {
            let rejected = sample
                .rejected
                .map(|n| std::str::from_utf8(&sample.rejected_buffer[..n]).expect("utf8"))
                .unwrap_or("outside the sampled header");
            eprintln!("unexpected tensor {rejected}");
            panic!("check refused the fixture map: {err}");
        }
        let mut missed = false;
        for (name, entry) in &sample.entries {
            if !entry.seen {
                eprintln!("{name} is in the build but not in the map");
                missed = true;
            }
        }
        assert!(!missed, "MissedTensor");
        assert_eq!(253_728, sample.asked);
    }

    /// Mirrors `nvfp4_weights_test.zig:74`: a changed tensor refuses by name.
    #[test]
    fn a_changed_tensor_refuses_by_name() {
        let parsed = config::parse(FIXTURE_CONFIG.as_bytes()).expect("fixture config");
        let mut sample = Sample::new();
        sample.load(FIXTURE_HEADER);
        // An expert stored with BF16 block scales, as a build from another
        // tool might store it.
        sample
            .entries
            .get_mut("model.layers.41.mlp.experts.511.down_proj.weight_scale")
            .expect("sample entry")
            .dtype = DType::Bf16;
        assert_eq!(check(&mut sample, &parsed), Err(Error::UnexpectedTensor));
        assert_eq!(
            "model.layers.41.mlp.experts.511.down_proj.weight_scale",
            sample.rejected_name()
        );
    }

    const MODELOPT: &str = r#"{"producer": {"name": "modelopt", "version": "0.48.0"},
 "quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": null, "group_size": 16,
  "exclude_modules": ["lm_head", "model.layers.0.self_attn"]}}"#;

    /// Mirrors `nvfp4_weights_test.zig:87`: the quantization block, ModelOpt
    /// NVFP4 in groups of 16 only.
    #[test]
    fn the_quantization_block_modelopt_nvfp4_in_groups_of_16_only() {
        check_quant(MODELOPT.as_bytes()).expect("ModelOpt NVFP4");
        let other = [
            ("\"NVFP4\"", "\"FP8\""),
            ("\"group_size\": 16", "\"group_size\": 32"),
            (
                "\"kv_cache_quant_algo\": null",
                "\"kv_cache_quant_algo\": \"FP8\"",
            ),
            ("\"quantization\"", "\"quantisation\""),
        ];
        for (from, to) in other {
            let changed = MODELOPT.replace(from, to);
            assert_eq!(
                check_quant(changed.as_bytes()),
                Err(Error::UnsupportedHy4Quant)
            );
        }
        assert_eq!(check_quant(b"not json"), Err(Error::UnsupportedHy4Quant));
    }
}

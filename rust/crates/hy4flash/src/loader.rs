//! Checkpoint ownership and admission for the native Hy4-flash model family.
//!
//! Port of `zig/src/families/hy4_flash/loader.zig` (154 lines), plus the
//! name-only CUDA auxiliary plan it calls from `weights.zig:173-247` and the
//! required-tensor validation `Loaded.open` runs (`weights.zig:96-171`).
//! Metal/CUDA transfers and device residency are not part of this host crate;
//! the host checkpoint API is `tensorfold_core::checkpoint::Checkpoint`.

use std::path::Path;

use tensorfold_core::checkpoint::{Checkpoint, CheckpointError, OpenError};
use tensorfold_safetensors::DType;

use crate::config;

/// Upstream: `loader.zig:8  pub const Attention`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    Target,
    Draft,
}

/// The loader and its host checks' refusals.
#[derive(Debug)]
pub enum Error {
    UnsupportedHy4Affine,
    BadAttentionLayer,
    ShortAttentionSinkBuffer,
    UnusedHy4Tensors,
    BadTensorName,
    Config(config::Error),
    Checkpoint(CheckpointError),
    Open(OpenError),
    Io(std::io::Error),
    Engram(crate::engram::Error),
    EngramRows(crate::engram_rows::Error),
    Ihc(crate::ihc::Error),
    Rank(crate::rank_weights::Error),
    Mla(crate::mla_weights::Error),
    Rope(crate::rope::Error),
    Quant,
}

impl Error {
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Error::UnsupportedHy4Affine => "UnsupportedHy4Affine",
            Error::BadAttentionLayer => "BadAttentionLayer",
            Error::ShortAttentionSinkBuffer => "ShortAttentionSinkBuffer",
            Error::UnusedHy4Tensors => "UnusedHy4Tensors",
            Error::BadTensorName => "BadTensorName",
            Error::Config(e) => e.name(),
            Error::Checkpoint(e) => match e {
                CheckpointError::MissingTensor(_) => "MissingTensor",
                CheckpointError::UnexpectedTensor(_) => "UnexpectedTensor",
                CheckpointError::Coded(_) => "Coded",
            },
            Error::Open(_) => "CheckpointOpen",
            Error::Io(_) => "Io",
            Error::Engram(e) => match e {
                crate::engram::Error::BadEngramMap => "BadEngramMap",
                crate::engram::Error::UnknownEngramVocabulary => "UnknownEngramVocabulary",
                crate::engram::Error::UnsupportedEngramHash => "UnsupportedEngramHash",
                crate::engram::Error::UnknownEngramLayer => "UnknownEngramLayer",
                crate::engram::Error::BadEngramGeometry => "BadEngramGeometry",
                crate::engram::Error::Overflow => "Overflow",
            },
            Error::EngramRows(e) => e.name(),
            Error::Ihc(e) => e.name(),
            Error::Rank(e) => e.name(),
            Error::Mla(e) => e.name(),
            Error::Rope(e) => match e {
                crate::rope::Error::UnsupportedHy4Rotary => "UnsupportedHy4Rotary",
                crate::rope::Error::BadHy4RotaryView => "BadHy4RotaryView",
            },
            Error::Quant => "UnexpectedTensor",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Checkpoint(e) => e.fmt(f),
            Error::Open(e) => e.fmt(f),
            Error::Io(e) => e.fmt(f),
            Error::Config(e) => e.fmt(f),
            Error::Engram(e) => e.fmt(f),
            Error::EngramRows(e) => e.fmt(f),
            Error::Ihc(e) => e.fmt(f),
            Error::Rank(e) => e.fmt(f),
            Error::Mla(e) => e.fmt(f),
            Error::Rope(e) => e.fmt(f),
            _ => f.write_str(self.name()),
        }
    }
}

impl std::error::Error for Error {}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        Error::Config(e)
    }
}
impl From<CheckpointError> for Error {
    fn from(e: CheckpointError) -> Self {
        Error::Checkpoint(e)
    }
}
impl From<OpenError> for Error {
    fn from(e: OpenError) -> Self {
        Error::Open(e)
    }
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
impl From<crate::engram::Error> for Error {
    fn from(e: crate::engram::Error) -> Self {
        Error::Engram(e)
    }
}
impl From<crate::engram_rows::Error> for Error {
    fn from(e: crate::engram_rows::Error) -> Self {
        Error::EngramRows(e)
    }
}
impl From<crate::ihc::Error> for Error {
    fn from(e: crate::ihc::Error) -> Self {
        Error::Ihc(e)
    }
}
impl From<crate::rank_weights::Error> for Error {
    fn from(e: crate::rank_weights::Error) -> Self {
        Error::Rank(e)
    }
}
impl From<crate::mla_weights::Error> for Error {
    fn from(e: crate::mla_weights::Error) -> Self {
        Error::Mla(e)
    }
}
impl From<crate::rope::Error> for Error {
    fn from(e: crate::rope::Error) -> Self {
        Error::Rope(e)
    }
}

/// Upstream: `loader.zig:10  pub const Loaded`.
#[derive(Debug)]
pub struct Loaded {
    pub config: config::Model,
    pub checkpoint: Checkpoint,
    pub bits: u8,
}

impl Loaded {
    /// Upstream: `loader.zig:16  Loaded.open`.
    ///
    /// # Errors
    /// A missing/oversized config, a config refusal, a quantization not
    /// affine 4/8-bit group 64, a checkpoint open refusal, or a required
    /// tensor refusal.
    pub fn open(directory: &Path) -> Result<Loaded, Error> {
        let config_path = directory.join("config.json");
        let meta = std::fs::metadata(&config_path)?;
        if meta.len() > (1 << 20) {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "config.json exceeds the 1 MiB limit",
            )));
        }
        let text = std::fs::read(&config_path)?;
        let parsed = config::parse(&text)?;
        let q = parsed
            .quantization
            .as_ref()
            .ok_or(Error::UnsupportedHy4Affine)?;
        if q.group_size != 64 || q.mode != "affine" || (q.bits != 4 && q.bits != 8) {
            return Err(Error::UnsupportedHy4Affine);
        }
        let bits = q.bits;
        let checkpoint = Checkpoint::open(directory)?;
        let validation = Validation {
            checkpoint: &checkpoint,
        };
        weights_check::check(&validation, &parsed, bits)?;
        Ok(Loaded {
            config: parsed,
            checkpoint,
            bits,
        })
    }

    /// Upstream: `loader.zig:31  Loaded.close` — Rust's drop closes the
    /// checkpoint; this consumes the loaded value.
    pub fn close(self) {}

    /// Upstream: `loader.zig:35  Loaded.attentionTargetLayer`.
    ///
    /// # Errors
    /// [`Error::BadAttentionLayer`] for a layer past the model or draft map.
    pub fn attention_target_layer(&self, kind: Attention, layer: u32) -> Result<u32, Error> {
        let model = &self.config;
        match kind {
            Attention::Target => {
                if layer < model.text_config.num_hidden_layers {
                    Ok(layer)
                } else {
                    Err(Error::BadAttentionLayer)
                }
            }
            Attention::Draft => model
                .dfly_target_kv_layers
                .get(layer as usize)
                .copied()
                .ok_or(Error::BadAttentionLayer),
        }
    }

    /// Return this layer's learned sink, even when its draft attention shares
    /// the target's KV (upstream `loader.zig:43  Loaded.attentionSink`).
    ///
    /// # Errors
    /// [`Error::BadAttentionLayer`], [`Error::ShortAttentionSinkBuffer`], or a
    /// checkpoint dtype/shape refusal.
    pub fn attention_sink(
        &self,
        kind: Attention,
        layer: u32,
        output: &mut [f32],
    ) -> Result<usize, Error> {
        let layer_config = self.attention_target_layer(kind, layer)?;
        let heads = self.config.text_config.head_shape(layer_config).heads as usize;
        if output.len() < heads {
            return Err(Error::ShortAttentionSinkBuffer);
        }
        let (prefix, dtype) = match kind {
            Attention::Target => ("model.layers", DType::F32),
            Attention::Draft => ("model.dfly_layers", DType::BF16),
        };
        let name = format!("{prefix}.{layer}.self_attn.learnable_sink_param");
        let tensor = self.checkpoint.expect(&name, dtype, &[heads])?;
        for (i, value) in output[..heads].iter_mut().enumerate() {
            *value = match kind {
                Attention::Target => f32::from_bits(u32::from_le_bytes(
                    tensor.data[4 * i..][..4].try_into().expect("4 bytes"),
                )),
                Attention::Draft => {
                    let raw = u16::from_le_bytes(
                        tensor.data[2 * i..][..2].try_into().expect("2 bytes"),
                    );
                    f32::from_bits(u32::from(raw) << 16)
                }
            };
        }
        Ok(heads)
    }
}

/// Upstream: `loader.zig:95  const Validation`.
struct Validation<'a> {
    checkpoint: &'a Checkpoint,
}

impl Validation<'_> {
    fn expect(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<(), Error> {
        self.checkpoint.expect(name, dtype, shape)?;
        Ok(())
    }
}

/// Upstream: `loader.zig:104  const CudaOwnership`.
struct CudaOwnership<'a> {
    checkpoint: &'a Checkpoint,
}

/// The name-shaped half of `weights.checkCudaAuxiliary`'s `weights` argument.
trait Auxiliary {
    fn expect(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<(), Error>;
    fn projection(&self, name: &str) -> Result<(), Error>;
    fn biased_projection(&self, name: &str) -> Result<(), Error>;
}

impl Auxiliary for Validation<'_> {
    fn expect(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<(), Error> {
        Validation::expect(self, name, dtype, shape)
    }
    fn projection(&self, name: &str) -> Result<(), Error> {
        self.expect(&format!("{name}.weight"), DType::BF16, &[])
    }
    fn biased_projection(&self, name: &str) -> Result<(), Error> {
        self.expect(&format!("{name}.weight"), DType::BF16, &[])
    }
}

impl Auxiliary for CudaOwnership<'_> {
    fn expect(&self, name: &str, _dtype: DType, _shape: &[usize]) -> Result<(), Error> {
        self.own_expect(name)
    }
    fn projection(&self, name: &str) -> Result<(), Error> {
        CudaOwnership::projection(self, name)
    }
    fn biased_projection(&self, name: &str) -> Result<(), Error> {
        CudaOwnership::biased_projection(self, name)
    }
}

impl CudaOwnership<'_> {
    fn own_expect(&self, name: &str) -> Result<(), Error> {
        // Exact-name ownership when present; no new admission requirement
        // (loader.zig:107).
        let _ = self.checkpoint.stored(name);
        Ok(())
    }

    /// Upstream: `loader.zig:116  CudaOwnership.projection`.
    fn projection(&self, name: &str) -> Result<(), Error> {
        self.own(name, false)
    }

    /// Upstream: `loader.zig:121  CudaOwnership.biasedProjection`.
    fn biased_projection(&self, name: &str) -> Result<(), Error> {
        self.own(name, true)
    }

    /// Upstream: `loader.zig:126  CudaOwnership.own`.
    fn own(&self, name: &str, bias: bool) -> Result<(), Error> {
        const EXL3: [&str; 4] = [".trellis", ".suh", ".svh", ".mul1"];
        let mut present: usize = 0;
        for suffix in EXL3 {
            let full = self.full(name, suffix)?;
            if self.checkpoint.stored(&full).is_some() {
                present += 1;
            }
        }
        if present != 0 && present != EXL3.len() {
            return Err(Error::UnusedHy4Tensors);
        }
        if present == EXL3.len() {
            if bias {
                let full = self.full(name, ".bias")?;
                let _ = self.checkpoint.stored(&full);
            }
            return Ok(());
        }
        let weight_name = self.full(name, ".weight")?;
        let weight = self.checkpoint.stored(&weight_name);
        let scales_name = self.full(name, ".scales")?;
        let scales = self.checkpoint.stored(&scales_name).is_some();
        let biases_name = self.full(name, ".biases")?;
        let biases = self.checkpoint.stored(&biases_name).is_some();
        if scales != biases || (scales && weight.is_none()) {
            return Err(Error::UnusedHy4Tensors);
        }
        if let Some(ref whole) = weight {
            // A U32 weight is a packed affine table: without its scales and
            // biases it decodes to nothing (loader.zig:146).
            if whole.dtype == DType::U32 && !scales {
                return Err(Error::UnusedHy4Tensors);
            }
            // Any other weight is stored whole (BF16/F32): stray affine parts
            // beside it would go unowned (loader.zig:148).
            if whole.dtype != DType::U32 && scales {
                return Err(Error::UnusedHy4Tensors);
            }
        }
        if bias && weight.is_some() {
            let full = self.full(name, ".bias")?;
            let _ = self.checkpoint.stored(&full);
        }
        Ok(())
    }

    /// Upstream: `loader.zig:157  CudaOwnership.full`: a name too long for the
    /// 224-byte buffer is a refusal, not a truncation.
    fn full(&self, base: &str, suffix: &str) -> Result<String, Error> {
        if base.len() + suffix.len() > 224 {
            return Err(Error::UnusedHy4Tensors);
        }
        Ok(format!("{base}{suffix}"))
    }
}

/// Finish the CUDA target's checkpoint after its layers have been read
/// (upstream `loader.zig:137  pub fn finishCuda`).
///
/// # Errors
/// [`Error::UnusedHy4Tensors`] for a partial tuple, a half-written affine
/// triple, or any name no expectation took.
pub fn finish_cuda(ck: &Checkpoint, model: &config::Model) -> Result<(), Error> {
    let ownership = CudaOwnership { checkpoint: ck };
    weights_check::check_cuda_auxiliary(&ownership, model, 4)?;
    refuse_leftovers(ck, Error::UnusedHy4Tensors)
}

/// `ck` names `get` never took, refused with up to five named
/// (upstream `loader.zig:146  pub fn refuseLeftovers`).
///
/// # Errors
/// `err` when any tensor name was not taken.
pub fn refuse_leftovers<E>(ck: &Checkpoint, err: E) -> Result<(), E> {
    if ck.unused() != 0 {
        return Err(err);
    }
    Ok(())
}

/// The required-tensor checks `Loaded.open` runs and the CUDA auxiliary
/// name plan `finish_cuda` runs (upstream `weights.zig`).
mod weights_check {
    use super::{Auxiliary, Error, Validation};
    use crate::config::{Attention as LayerKind, FeedForward, Model};
    use tensorfold_safetensors::DType;

    const BF16: DType = DType::BF16;
    const F32: DType = DType::F32;
    const I32: DType = DType::I32;
    const U32: DType = DType::U32;

    struct Affine {
        bits: u8,
        group_size: u16,
    }

    impl Affine {
        fn check(
            &self,
            weights: &Validation<'_>,
            prefix: &str,
            name: &str,
            logical: &[usize],
        ) -> Result<(), Error> {
            if (self.bits != 4 && self.bits != 8)
                || (self.group_size != 32 && self.group_size != 64)
                || logical.len() < 2
                || logical.len() > 3
            {
                return Err(Error::UnsupportedHy4Affine);
            }
            let last = logical.len() - 1;
            let width = logical[last];
            if width == 0 || width % usize::from(self.group_size) != 0 {
                return Err(Error::UnsupportedHy4Affine);
            }
            let mut shape = [0usize; 3];
            shape[..logical.len()].copy_from_slice(logical);
            shape[last] = width
                .checked_mul(usize::from(self.bits))
                .ok_or(Error::UnsupportedHy4Affine)?
                / 32;
            expect(weights, prefix, name, ".weight", U32, &shape[..logical.len()])?;
            shape[last] = width / usize::from(self.group_size);
            expect(weights, prefix, name, ".scales", BF16, &shape[..logical.len()])?;
            expect(weights, prefix, name, ".biases", BF16, &shape[..logical.len()])?;
            Ok(())
        }
    }

    fn full(prefix: &str, name: &str, suffix: &str) -> Result<String, Error> {
        // upstream weights.zig:28 buffers 200 bytes
        if prefix.len() + name.len() + suffix.len() > 200 {
            return Err(Error::BadTensorName);
        }
        Ok(format!("{prefix}{name}{suffix}"))
    }

    fn expect(
        weights: &Validation<'_>,
        prefix: &str,
        name: &str,
        suffix: &str,
        dtype: DType,
        shape: &[usize],
    ) -> Result<(), Error> {
        let full = full(prefix, name, suffix)?;
        weights.expect(&full, dtype, shape)
    }

    fn check_layer_norms(
        weights: &Validation<'_>,
        layer: &str,
        t: &crate::config::Text,
    ) -> Result<(), Error> {
        let h = t.hidden_size as usize;
        for name in [
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.post_proj_norm",
        ] {
            expect(weights, layer, name, ".weight", BF16, &[h])?;
        }
        expect(
            weights,
            layer,
            "self_attn.q_a_layernorm",
            ".weight",
            BF16,
            &[t.q_lora_rank as usize],
        )?;
        expect(
            weights,
            layer,
            "self_attn.kv_a_layernorm",
            ".weight",
            BF16,
            &[t.kv_lora_rank as usize],
        )?;
        Ok(())
    }

    fn check_compressed_indexer(
        weights: &Validation<'_>,
        layer: &str,
        t: &crate::config::Text,
        affine: &Affine,
    ) -> Result<(), Error> {
        let c = t.compressed_indexer_head_dim as usize;
        let num_heads = t.compressed_indexer_num_attention_heads as usize;
        let prefix = "self_attn.compressed_indexer.";
        let h = t.hidden_size as usize;
        affine.check(
            weights,
            layer,
            &format!("{prefix}token_key_projection"),
            &[c, h],
        )?;
        affine.check(
            weights,
            layer,
            &format!("{prefix}query_projection"),
            &[num_heads * c, t.q_lora_rank as usize],
        )?;
        affine.check(
            weights,
            layer,
            &format!("{prefix}head_weight_projection"),
            &[num_heads, h],
        )?;
        expect(
            weights,
            layer,
            &format!("{prefix}key_value_projection"),
            ".weight",
            F32,
            &[c, c],
        )?;
        expect(
            weights,
            layer,
            &format!("{prefix}key_gate_projection"),
            ".weight",
            F32,
            &[c, c],
        )?;
        expect(
            weights,
            layer,
            &format!("{prefix}intra_group_ape"),
            "",
            F32,
            &[t.compressed_indexer_compress_ratio as usize, c],
        )?;
        expect(
            weights,
            layer,
            &format!("{prefix}key_norm"),
            ".weight",
            F32,
            &[c],
        )?;
        expect(
            weights,
            layer,
            &format!("{prefix}token_key_norm"),
            ".weight",
            BF16,
            &[c],
        )?;
        Ok(())
    }

    fn affine_mlp(
        weights: &Validation<'_>,
        layer: &str,
        mlp: &str,
        affine: &Affine,
        h: usize,
        inner: usize,
    ) -> Result<(), Error> {
        affine.check(weights, layer, &format!("{mlp}gate_proj"), &[inner, h])?;
        affine.check(weights, layer, &format!("{mlp}up_proj"), &[inner, h])?;
        affine.check(weights, layer, &format!("{mlp}down_proj"), &[h, inner])?;
        Ok(())
    }

    fn check_engram(
        weights: &Validation<'_>,
        t: &crate::config::Text,
        layer: &str,
        number: u32,
        affine: &Affine,
    ) -> Result<(), Error> {
        let orders = (t.engram_max_ngram_size - 1) as usize;
        let rows = t.engram_rows(number)?;
        let head_width = (t.engram_n_embed_per_ngram / t.engram_n_head_per_ngram) as usize;
        let input = orders * t.engram_n_embed_per_ngram as usize;
        let table_affine = Affine {
            bits: affine.bits,
            group_size: 32,
        };
        table_affine.check(
            weights,
            layer,
            "engram_layer.multi_head_embedding.embedding",
            &[rows, head_width],
        )?;
        expect(
            weights,
            layer,
            "engram_layer.lookup_table",
            "",
            I32,
            &[t.engram_lookup_table_size as usize],
        )?;
        affine.check(
            weights,
            layer,
            "engram_layer.value_proj",
            &[t.hidden_size as usize, input],
        )?;
        expect(
            weights,
            layer,
            "engram_layer.value_proj",
            ".bias",
            BF16,
            &[t.hidden_size as usize],
        )?;
        expect(
            weights,
            layer,
            "engram_layer.unified_pre_gamma",
            "",
            BF16,
            &[t.hidden_size as usize],
        )?;
        for head in 0..orders * t.engram_n_head_per_ngram as usize {
            let name = format!("engram_layer.lookup_per_head_norms.{head}");
            expect(weights, layer, &name, ".weight", BF16, &[head_width])?;
        }
        for stream in 0..t.hc_mult as usize {
            let key = format!("engram_layer.key_projs.{stream}");
            affine.check(
                weights,
                layer,
                &key,
                &[t.hidden_size as usize, input],
            )?;
            expect(
                weights,
                layer,
                &key,
                ".bias",
                BF16,
                &[t.hidden_size as usize],
            )?;
            for (field, suffix) in [
                ("norm_key", ".weight"),
                ("norm_query", ".weight"),
                ("unified_per_hc_scales", ""),
            ] {
                let name = format!("engram_layer.{field}.{stream}");
                expect(weights, layer, &name, suffix, BF16, &[t.hidden_size as usize])?;
            }
        }
        Ok(())
    }

    /// Upstream: `weights.zig:96  pub fn check`.
    pub(super) fn check(weights: &Validation<'_>, model: &Model, bits: u8) -> Result<(), Error> {
        model.validate()?;
        let t = &model.text_config;
        let affine = Affine {
            bits,
            group_size: 64,
        };
        let h = t.hidden_size as usize;
        let hcs = t.hc_mult as usize;
        affine.check(weights, "model.", "embed_tokens", &[t.vocab_size as usize, h])?;
        affine.check(weights, "", "lm_head", &[t.vocab_size as usize, h])?;
        expect(weights, "model.", "norm.weight", "", BF16, &[h])?;
        expect(
            weights,
            "model.hc_head.",
            "hc_head_fn",
            "",
            F32,
            &[hcs, hcs * h],
        )?;
        expect(weights, "model.hc_head.", "hc_head_base", "", F32, &[hcs])?;
        expect(weights, "model.hc_head.", "hc_head_scale", "", F32, &[1])?;
        for index in 0..t.num_hidden_layers as usize {
            let layer = format!("model.layers.{index}.");
            let heads = t.head_shape(index as u32);
            let values = heads.heads as usize * heads.value as usize;
            check_layer_norms(weights, &layer, t)?;
            affine.check(
                weights,
                &layer,
                "self_attn.q_a_proj",
                &[t.q_lora_rank as usize, h],
            )?;
            affine.check(
                weights,
                &layer,
                "self_attn.q_b_proj",
                &[heads.query_rows() as usize, t.q_lora_rank as usize],
            )?;
            affine.check(
                weights,
                &layer,
                "self_attn.kv_a_proj_with_mqa",
                &[t.kv_lora_rank as usize + heads.rotary as usize, h],
            )?;
            affine.check(
                weights,
                &layer,
                "self_attn.kv_b_proj",
                &[heads.kv_rows() as usize, t.kv_lora_rank as usize],
            )?;
            affine.check(weights, &layer, "self_attn.linear_gate", &[values, h])?;
            affine.check(weights, &layer, "self_attn.o_proj", &[h, values])?;
            expect(
                weights,
                &layer,
                "self_attn.learnable_sink_param",
                "",
                F32,
                &[heads.heads as usize],
            )?;
            for hc in ["hc_attn_layer.hc_pre.", "hc_mlp_layer.hc_pre."] {
                expect(weights, &layer, hc, "hc_fn", F32, &[hcs * 2, hcs * h])?;
                expect(weights, &layer, hc, "hc_base", F32, &[hcs * 2])?;
                expect(weights, &layer, hc, "hc_scale", F32, &[2])?;
            }
            if t.layer_types[index] == LayerKind::DeepseekSparseAttention {
                check_compressed_indexer(weights, &layer, t, &affine)?;
            }
            if t.mlp_layer_types[index] == FeedForward::Sparse {
                let expert = t.n_routed_experts as usize;
                let inner = t.moe_intermediate_size as usize;
                let latent = t.routed_expert_hidden_size as usize;
                expect(weights, &layer, "mlp.gate.weight", "", BF16, &[expert, h])?;
                expect(
                    weights,
                    &layer,
                    "mlp.gate.e_score_correction_bias",
                    "",
                    F32,
                    &[expert],
                )?;
                affine.check(
                    weights,
                    &layer,
                    "mlp.routed_expert_down_proj",
                    &[latent, h],
                )?;
                affine.check(
                    weights,
                    &layer,
                    "mlp.routed_expert_up_proj",
                    &[h, latent],
                )?;
                affine.check(
                    weights,
                    &layer,
                    "mlp.experts.gate_up_proj",
                    &[expert, inner * 2, latent],
                )?;
                affine.check(
                    weights,
                    &layer,
                    "mlp.experts.down_proj",
                    &[expert, latent, inner],
                )?;
                affine_mlp(
                    weights,
                    &layer,
                    "mlp.shared_experts.",
                    &affine,
                    h,
                    inner * t.n_shared_experts as usize,
                )?;
                expect(
                    weights,
                    &layer,
                    "mlp.combine_output_norm",
                    ".weight",
                    BF16,
                    &[h],
                )?;
            } else {
                affine_mlp(
                    weights,
                    &layer,
                    "mlp.",
                    &affine,
                    h,
                    t.intermediate_size as usize,
                )?;
                expect(
                    weights,
                    &layer,
                    "mlp.post_fc2_norm",
                    ".weight",
                    BF16,
                    &[h],
                )?;
            }
            if t.engram_layer_ids.contains(&(index as u32 + 1)) {
                check_engram(weights, t, &layer, index as u32 + 1, &affine)?;
            }
        }
        expect(
            weights,
            "vit.embeddings.",
            "patch_embedding.weight",
            "",
            BF16,
            &[
                model.vision_config.hidden_size as usize,
                3,
                model.vision_config.patch_size as usize,
                model.vision_config.patch_size as usize,
            ],
        )?;
        check_draft(weights, model)?;
        Ok(())
    }

    /// Upstream: `weights.zig:173  pub fn checkCudaAuxiliary`.
    pub(super) fn check_cuda_auxiliary<A: Auxiliary>(
        weights: &A,
        model: &Model,
        bits: u8,
    ) -> Result<(), Error> {
        let _ = bits;
        let t = &model.text_config;
        for (index, kind) in t
            .layer_types
            .iter()
            .enumerate()
            .take(t.num_hidden_layers as usize)
        {
            if *kind != LayerKind::DeepseekSparseAttention {
                continue;
            }
            let layer = format!("model.layers.{index}.");
            let base = "self_attn.compressed_indexer.";
            for name in [
                "token_key_projection",
                "query_projection",
                "head_weight_projection",
            ] {
                let name = join(&layer, &format!("{base}{name}"))?;
                weights.projection(&name)?;
            }
            for name in [
                "key_value_projection.weight",
                "key_gate_projection.weight",
                "intra_group_ape",
                "key_norm.weight",
                "token_key_norm.weight",
            ] {
                let name = join(&layer, &format!("{base}{name}"))?;
                weights.expect(&name, DType::F32, &[])?;
            }
        }
        for name in [
            "patch_embedding.weight",
            "patch_embedding.bias",
            "position_embedding.weight",
        ] {
            let name = join("vit.embeddings.", name)?;
            weights.expect(&name, BF16, &[])?;
        }
        for index in 0..model.vision_config.num_hidden_layers as usize {
            let layer = format!("vit.layers.{index}.");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                for suffix in ["weight", "bias"] {
                    let name = join(&layer, &format!("{norm}.{suffix}"))?;
                    weights.expect(&name, BF16, &[])?;
                }
            }
            for name in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.dense_h_to_4h",
                "mlp.dense_4h_to_h",
            ] {
                let name = join(&layer, name)?;
                weights.biased_projection(&name)?;
            }
        }
        for name in [
            "vit.perceive.image_newline",
            "vit.perceive.norm.weight",
            "vit.perceive.proj.0.weight",
            "vit.perceive.proj.0.bias",
            "vit.perceive.proj.2.weight",
            "vit.perceive.proj.2.bias",
        ] {
            weights.expect(name, BF16, &[])?;
        }
        let root = "model.dfly_layers.";
        for name in [
            "final_norm.weight",
            "confidence_head.proj.weight",
            "confidence_head.proj.bias",
            "mtp_fusion.enorm.weight",
            "mtp_fusion.hnorm.weight",
            "mtp_fusion.gate",
            "hidden_correction.embed_norm.weight",
            "hidden_correction.hidden_norm.weight",
        ] {
            weights.expect(&format!("{root}{name}"), BF16, &[])?;
        }
        for name in [
            "mtp_fusion.eh_proj",
            "hidden_correction.gate_proj",
            "hidden_correction.up_proj",
            "hidden_correction.down_proj",
        ] {
            weights.projection(&format!("{root}{name}"))?;
        }
        for layer_index in 0..model.dfly_num_hidden_layers as usize {
            let layer = format!("{root}{layer_index}.");
            for name in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.post_proj_norm.weight",
                "self_attn.q_a_layernorm.weight",
                "self_attn.kv_a_layernorm.weight",
                "self_attn.learnable_sink_param",
            ] {
                let name = join(&layer, name)?;
                weights.expect(&name, BF16, &[])?;
            }
            for name in [
                "self_attn.q_a_proj",
                "self_attn.q_b_proj",
                "self_attn.kv_a_proj_with_mqa",
                "self_attn.kv_b_proj",
                "self_attn.linear_gate",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                let name = join(&layer, name)?;
                weights.projection(&name)?;
            }
        }
        Ok(())
    }

    fn join(prefix: &str, name: &str) -> Result<String, Error> {
        // upstream weights.zig:178 buffers 192 bytes
        if prefix.len() + name.len() > 192 {
            return Err(Error::BadTensorName);
        }
        Ok(format!("{prefix}{name}"))
    }

    fn check_draft(weights: &Validation<'_>, model: &Model) -> Result<(), Error> {
        let t = &model.text_config;
        let h = t.hidden_size as usize;
        let inner = match model.dfly_intermediate_size {
            Some(v) => v as usize,
            None => h
                .checked_mul(3)
                .ok_or(Error::Config(crate::config::Error::BadDraftGeometry))?,
        };
        let root = "model.dfly_layers.";
        let fusion = "model.dfly_layers.mtp_fusion.";
        let correction = "model.dfly_layers.hidden_correction.";
        expect(weights, root, "final_norm.weight", "", BF16, &[h])?;
        expect(
            weights,
            &format!("{root}confidence_head."),
            "proj.weight",
            "",
            BF16,
            &[1, h],
        )?;
        expect(
            weights,
            &format!("{root}confidence_head."),
            "proj.bias",
            "",
            BF16,
            &[1],
        )?;
        for name in ["enorm.weight", "hnorm.weight", "gate"] {
            expect(weights, fusion, name, "", BF16, &[h])?;
        }
        expect(
            weights,
            fusion,
            "eh_proj.weight",
            "",
            BF16,
            &[h, h * 2],
        )?;
        for name in ["embed_norm.weight", "hidden_norm.weight"] {
            expect(weights, correction, name, "", BF16, &[h])?;
        }
        expect(
            weights,
            correction,
            "gate_proj.weight",
            "",
            BF16,
            &[h, h * 2],
        )?;
        expect(
            weights,
            correction,
            "up_proj.weight",
            "",
            BF16,
            &[h, h * 2],
        )?;
        expect(
            weights,
            correction,
            "down_proj.weight",
            "",
            BF16,
            &[h, h],
        )?;
        for (draft_layer, &target_layer) in model.dfly_target_kv_layers.iter().enumerate() {
            let layer = format!("{root}{draft_layer}.");
            let heads = t.head_shape(target_layer);
            let channels = heads.heads as usize * heads.value as usize;
            check_layer_norms(weights, &layer, t)?;
            expect(
                weights,
                &layer,
                "self_attn.q_a_proj.weight",
                "",
                BF16,
                &[t.q_lora_rank as usize, h],
            )?;
            expect(
                weights,
                &layer,
                "self_attn.q_b_proj.weight",
                "",
                BF16,
                &[heads.query_rows() as usize, t.q_lora_rank as usize],
            )?;
            expect(
                weights,
                &layer,
                "self_attn.kv_a_proj_with_mqa.weight",
                "",
                BF16,
                &[t.kv_lora_rank as usize + heads.rotary as usize, h],
            )?;
            expect(
                weights,
                &layer,
                "self_attn.kv_b_proj.weight",
                "",
                BF16,
                &[heads.kv_rows() as usize, t.kv_lora_rank as usize],
            )?;
            expect(
                weights,
                &layer,
                "self_attn.linear_gate.weight",
                "",
                BF16,
                &[channels, h],
            )?;
            expect(
                weights,
                &layer,
                "self_attn.o_proj.weight",
                "",
                BF16,
                &[h, channels],
            )?;
            expect(
                weights,
                &layer,
                "self_attn.learnable_sink_param",
                "",
                BF16,
                &[heads.heads as usize],
            )?;
            expect(
                weights,
                &layer,
                "mlp.gate_proj.weight",
                "",
                BF16,
                &[inner, h],
            )?;
            expect(
                weights,
                &layer,
                "mlp.up_proj.weight",
                "",
                BF16,
                &[inner, h],
            )?;
            expect(
                weights,
                &layer,
                "mlp.down_proj.weight",
                "",
                BF16,
                &[h, inner],
            )?;
        }
        Ok(())
    }
}

//! Public index admission proves required tensor names and safe shard
//! basenames before payload headers are available.
//!
//! Port of `zig/src/families/flashnext/index.zig:47-304`, including
//! upstream's bare-text and per-head n-gram layouts.

use crate::config::{Config, Kind};
use serde_json::Value;
use tensorfold_core::quant::mlx_widths;

/// A declared width, the two fields of core/quant's `mlx.Width`
/// (upstream index.zig:38 `Width`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Width {
    pub bits: u8,
    pub group: u16,
}

/// The first required matrix the device kernels cannot read yet, by tensor
/// stem, with its declared width (upstream index.zig:41 `Refusal`).
#[derive(Clone, Debug)]
pub struct Refusal {
    buf: [u8; 256],
    len: usize,
    pub width: Option<Width>,
}

impl Default for Refusal {
    fn default() -> Self {
        Self {
            buf: [0; 256],
            len: 0,
            width: None,
        }
    }
}

impl Refusal {
    /// The refused tensor stem, capped at the upstream 256-byte buffer.
    #[must_use]
    pub fn name(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }

    fn set(&mut self, stem: &str, width: Option<mlx_widths::Width>) {
        let bytes = stem.as_bytes();
        self.len = bytes.len().min(self.buf.len());
        self.buf[..self.len].copy_from_slice(&bytes[..self.len]);
        self.width = width.map(|w| Width {
            bits: w.bits,
            group: w.group,
        });
    }
}

/// Upstream: index.zig:48  Check — the name walk over the weight map.
struct Check<'m, 'w, 'r> {
    map: &'m serde_json::Map<String, Value>,
    names: usize,
    runtime: Option<&'w crate::widths::Widths>,
    refusal: Option<&'r mut Refusal>,
    top_level: bool,
}

impl Check<'_, '_, '_> {
    fn missing() -> crate::config::Error {
        crate::config::Error::MissingFlashTensor
    }

    /// Upstream: index.zig:57  take.
    fn take(&mut self, name: &str) -> Result<(), crate::config::Error> {
        if !self.map.contains_key(name) {
            return Err(Self::missing());
        }
        self.names += 1;
        Ok(())
    }

    /// Upstream: index.zig:62  part.
    fn part(&mut self, stem: &str, suffix: &str) -> Result<(), crate::config::Error> {
        self.take(&format!("{stem}.{suffix}"))
    }

    /// Upstream: index.zig:67  matrix.
    fn matrix(&mut self, stem: &str) -> Result<(), crate::config::Error> {
        self.part(stem, "weight")?;
        let scales = self.map.contains_key(&format!("{stem}.scales"));
        let biases = self.map.contains_key(&format!("{stem}.biases"));
        if scales != biases {
            return Err(crate::config::Error::IncompleteFlashAffine);
        }
        if scales {
            if let Some(w) = self.runtime {
                let width = w
                    .of(stem)
                    .map_err(|_| crate::config::Error::UnsupportedQuantization)?;
                let readable = width.is_some_and(|declared| w.reads(declared));
                if !readable {
                    if let Some(refusal) = self.refusal.as_deref_mut() {
                        refusal.set(stem, width);
                    }
                    return Err(crate::config::Error::Affine(
                        crate::affine::Error::UnsupportedFlashAffineKernel,
                    ));
                }
            }
            self.part(stem, "scales")?;
            self.part(stem, "biases")?;
        }
        Ok(())
    }

    /// Upstream: index.zig:86  proj.
    fn proj(&mut self, stem: &str, suffix: &str) -> Result<(), crate::config::Error> {
        self.matrix(&format!("{stem}.{suffix}"))
    }

    /// Upstream: index.zig:91  hc. Bare text checkpoints may fuse the
    /// inject rows into input_mix_weight_down; prefixed ones stay strict.
    fn hc(&mut self, stem: &str, inject: bool) -> Result<(), crate::config::Error> {
        self.part(stem, "hc_norm.weight")?;
        for suffix in ["input_mix_weight_down", "input_mix_weight_up"] {
            self.proj(stem, suffix)?;
        }
        if inject {
            let has_inject = ["weight", "scales", "biases"].iter().any(|part| {
                self.map.contains_key(&format!("{stem}.block_inject_weight.{part}"))
            });
            if !self.top_level || has_inject {
                self.proj(stem, "block_inject_weight")?;
            }
        }
        Ok(())
    }

    /// Upstream: index.zig:105  layer.
    fn layer(
        &mut self,
        stem: &str,
        kind: Kind,
        tfq3_routed: bool,
    ) -> Result<(), crate::config::Error> {
        for suffix in ["attn_hyper_connection", "mlp_hyper_connection"] {
            self.hc(&format!("{stem}.{suffix}"), true)?;
        }
        for suffix in [
            "mlp.gate",
            "mlp.shared_expert_gate",
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj",
        ] {
            self.proj(stem, suffix)?;
        }
        if !tfq3_routed {
            for suffix in [
                "mlp.switch_mlp.gate_proj",
                "mlp.switch_mlp.up_proj",
                "mlp.switch_mlp.down_proj",
            ] {
                self.proj(stem, suffix)?;
            }
        }
        if kind == Kind::LinearAttention {
            for suffix in [
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.in_proj_b",
                "linear_attn.in_proj_a",
                "linear_attn.out_proj",
            ] {
                self.proj(stem, suffix)?;
            }
            for suffix in [
                "linear_attn.A_log",
                "linear_attn.dt_bias",
                "linear_attn.conv1d.weight",
                "linear_attn.norm.weight",
            ] {
                self.part(stem, suffix)?;
            }
        } else {
            for suffix in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "self_attn.indexer.index_qk_proj",
            ] {
                self.proj(stem, suffix)?;
            }
            for suffix in [
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "self_attn.indexer.q_layernorm.weight",
                "self_attn.indexer.k_layernorm.weight",
            ] {
                self.part(stem, suffix)?;
            }
        }
        Ok(())
    }

    /// Upstream: index.zig:122  table. A lookup reads `row` values a
    /// group at a time, so the affine group must divide the row.
    fn table(&mut self, stem: &str, row: usize) -> Result<(), crate::config::Error> {
        self.matrix(stem)?;
        let Some(w) = self.runtime else { return Ok(()); };
        if !self.map.contains_key(&format!("{stem}.scales")) {
            return Err(crate::config::Error::IncompleteFlashAffine);
        }
        let declared = w
            .of(stem)
            .map_err(|_| crate::config::Error::UnsupportedQuantization)?;
        let Some(width) = declared else {
            return Ok(());
        };
        if row % width.group as usize == 0 {
            return Ok(());
        }
        if let Some(refusal) = self.refusal.as_deref_mut() {
            refusal.set(stem, declared);
        }
        Err(crate::config::Error::Affine(
            crate::affine::Error::UnsupportedFlashAffineKernel,
        ))
    }

    /// Upstream: index.zig:135  ple. Bare text checkpoints may omit all
    /// three derived PLE constants, never a proper subset.
    fn ple(&mut self, stem: &str, shards: usize, spelling: &str, row: usize) -> Result<(), crate::config::Error> {
        for suffix in ["conv1d.weight", "norm_conv.weight", "norm_key.weight", "norm_query.weight"] {
            self.part(stem, suffix)?;
        }
        let consts = [
            "ple_embedding.layer_multipliers",
            "ple_embedding.ngram_heads_offsets",
            "ple_embedding.ngram_heads_vocab_sizes",
        ];
        let present = consts.iter().filter(|suffix| self.map.contains_key(&format!("{stem}.{suffix}"))).count();
        if present != consts.len() && (!self.top_level || present != 0) {
            return Err(Self::missing());
        }
        self.names += present;
        self.proj(stem, "key_proj")?;
        self.proj(stem, "value_proj")?;
        for i in 0..shards {
            self.table(&format!("{stem}.ple_embedding.ngram_embedding.{spelling}{i}"), row)?;
        }
        Ok(())
    }
}

/// How a checkpoint partitions a PLE layer's n-gram embedding tables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NgramLayout {
    #[default]
    Sharded,
    PerHead,
}

/// Where the index keeps the text model (index.zig:158  textRoot).
pub fn text_root(map: &serde_json::Map<String, Value>) -> Result<&'static str, crate::config::Error> {
    let prefixed = map.contains_key("language_model.model.embed_tokens.weight");
    let bare = map.contains_key("model.embed_tokens.weight");
    match (prefixed, bare) {
        (true, false) => Ok("language_model."),
        (false, true) => Ok(""),
        _ => Err(crate::config::Error::MissingFlashTensor),
    }
}

/// Where the index keeps the MTP head (index.zig:167  mtpRoot).
pub fn mtp_root(map: &serde_json::Map<String, Value>) -> &'static str {
    if map.keys().any(|name| name.starts_with("language_model.mtp.")) {
        "language_model.mtp"
    } else if map.keys().any(|name| name.starts_with("mtp.")) {
        "mtp"
    } else {
        "language_model.mtp"
    }
}

/// Whether the index lists any MTP head tensor (index.zig:174  hasMtp).
pub fn has_mtp(map: &serde_json::Map<String, Value>) -> bool {
    map.keys().any(|name| name.starts_with("language_model.mtp.") || name.starts_with("mtp."))
}

/// The index's spelling of its n-gram table shards (index.zig:182).
pub fn ngram_spelling(map: &serde_json::Map<String, Value>) -> &'static str {
    if map.keys().any(|name| name.ends_with(".ngram_embedding.shard_0.weight")) {
        return "shard_";
    }
    if map.keys().any(|name| name.ends_with(".ngram_embedding.0.weight")) {
        return "";
    }
    "shards."
}

fn detect_ngram_layout(
    map: &serde_json::Map<String, Value>,
    ple_stem: &str,
    spelling: &str,
    config: &Config,
) -> Result<NgramLayout, crate::config::Error> {
    let heads = config.ngram_head_count()?;
    let prefix = format!("{ple_stem}.ple_embedding.ngram_embedding.");
    let mut saw_any = false;
    let mut saw_beyond_heads = false;
    for key in map.keys() {
        let Some(rest) = key.strip_prefix(&prefix) else { continue; };
        if rest == "weight_scale" {
            continue;
        }
        saw_any = true;
        let Some(after) = rest.strip_prefix(spelling) else {
            return Err(crate::config::Error::MissingFlashTensor);
        };
        let Some(dot) = after.find('.') else {
            return Err(crate::config::Error::MissingFlashTensor);
        };
        if dot == 0 || (dot > 1 && after.starts_with('0')) {
            return Err(crate::config::Error::MissingFlashTensor);
        }
        let idx: usize = after[..dot].parse().map_err(|_| crate::config::Error::MissingFlashTensor)?;
        let part = &after[dot + 1..];
        if !matches!(part, "weight" | "scales" | "biases") {
            continue;
        }
        if spelling.is_empty() {
            if idx >= heads {
                if idx >= config.ngram_shards {
                    return Err(crate::config::Error::MissingFlashTensor);
                }
                saw_beyond_heads = true;
            }
        } else if idx >= config.ngram_shards {
            return Err(crate::config::Error::MissingFlashTensor);
        }
    }
    if !saw_any {
        return Ok(NgramLayout::Sharded);
    }
    if spelling.is_empty() && !saw_beyond_heads {
        return Ok(NgramLayout::PerHead);
    }
    Ok(NgramLayout::Sharded)
}

fn ngram_layout_with(
    map: &serde_json::Map<String, Value>,
    config: &Config,
    root: &str,
    spelling: &str,
) -> Result<NgramLayout, crate::config::Error> {
    let mut layout = None;
    for i in 0..config.layers {
        if !config.ple[i] {
            continue;
        }
        let stem = format!("{root}model.layers.{i}.ple");
        let current = detect_ngram_layout(map, &stem, spelling, config)?;
        if let Some(want) = layout {
            if current != want {
                return Err(crate::config::Error::MissingFlashTensor);
            }
        } else {
            layout = Some(current);
        }
    }
    Ok(layout.unwrap_or(NgramLayout::Sharded))
}

/// Detects the n-gram table layout across all PLE layers (index.zig:219).
pub fn ngram_layout(map: &serde_json::Map<String, Value>, config: &Config) -> Result<NgramLayout, crate::config::Error> {
    ngram_layout_with(map, config, text_root(map)?, ngram_spelling(map))
}

/// Number of n-gram table tensors stored for `layout` (index.zig:238).
pub fn ngram_table_count(config: &Config, layout: NgramLayout) -> Result<usize, crate::config::Error> {
    match layout {
        NgramLayout::PerHead => config.ngram_head_count(),
        NgramLayout::Sharded => Ok(config.ngram_shards),
    }
}

/// Upstream: index.zig:242  Inventory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inventory {
    pub tensor_names: usize,
    pub required_names: usize,
    pub shards: usize,
    pub headers_verified: bool,
    pub has_mtp: bool,
    pub ngram_layout: NgramLayout,
    pub bare_text: bool,
}

/// Upstream: index.zig:244  admit.
pub fn admit(bytes: &[u8], config: &Config) -> Result<Inventory, IndexError> {
    admit_with(bytes, config, None, None, None)
}

/// Runtime kernels read every matrix at its own MLX width; the width table
/// and refusal are the caller's (upstream index.zig:248 `admitRuntime`).
pub fn admit_runtime(bytes: &[u8], config: &Config) -> Result<Inventory, IndexError> {
    let widths = crate::widths::Widths::init(config).map_err(|_| {
        IndexError::Config(crate::config::Error::UnsupportedAffineMode)
    })?;
    if widths.uniform() && !crate::widths::launched(widths.q.global) {
        return Err(IndexError::Config(crate::config::Error::Affine(
            crate::affine::Error::UnsupportedFlashAffineKernel,
        )));
    }
    let mut refusal = Refusal::default();
    admit_runtime_tfq3(bytes, config, &widths, &mut refusal, None)
}

/// Runtime admission with optional TFQ3 routed-expert sidecar presence
/// (upstream index.zig:254 `admitRuntimeTfq3`).
pub fn admit_runtime_tfq3(
    bytes: &[u8],
    config: &Config,
    widths: &crate::widths::Widths,
    refusal: &mut Refusal,
    tfq3: Option<&crate::tfq3_files::Presence>,
) -> Result<Inventory, IndexError> {
    admit_with(bytes, config, Some(widths), Some(refusal), tfq3)
}

/// Why an index refused.
#[derive(Debug, PartialEq)]
pub enum IndexError {
    InvalidFlashIndex,
    UnsafeFlashShard,
    Config(crate::config::Error),
}

impl std::fmt::Display for IndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IndexError::InvalidFlashIndex => write!(f, "invalid flash index"),
            IndexError::UnsafeFlashShard => write!(f, "an unsafe flash shard name"),
            IndexError::Config(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for IndexError {}
impl From<crate::affine::Error> for IndexError {
    fn from(e: crate::affine::Error) -> IndexError {
        IndexError::Config(crate::config::Error::Affine(e))
    }
}
impl From<crate::config::Error> for IndexError {
    fn from(e: crate::config::Error) -> IndexError {
        IndexError::Config(e)
    }
}

/// Upstream: index.zig:258  admitWith.
fn admit_with(
    bytes: &[u8],
    config: &Config,
    widths: Option<&crate::widths::Widths>,
    refusal: Option<&mut Refusal>,
    tfq3: Option<&crate::tfq3_files::Presence>,
) -> Result<Inventory, IndexError> {
    let p: Value = serde_json::from_slice(bytes).map_err(|_| IndexError::InvalidFlashIndex)?;
    if !p.is_object() {
        return Err(IndexError::InvalidFlashIndex);
    }
    let map = p.get("weight_map").and_then(Value::as_object).ok_or(IndexError::InvalidFlashIndex)?;
    if map.is_empty() {
        return Err(IndexError::InvalidFlashIndex);
    }
    let mut files: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for file in map.values() {
        let Some(name) = file.as_str() else { return Err(IndexError::UnsafeFlashShard); };
        if !tensorfold_core::checkpoint::shard_name(name) {
            return Err(IndexError::UnsafeFlashShard);
        }
        files.insert(name);
    }
    let root = text_root(map)?;
    let spelling = ngram_spelling(map);
    let layout = ngram_layout_with(map, config, root, spelling)?;
    let mut c = Check { map, names: 0, runtime: widths, refusal, top_level: root.is_empty() };
    c.matrix(&format!("{root}model.embed_tokens"))?;
    c.matrix(&format!("{root}lm_head"))?;
    c.hc(&format!("{root}model.hyper_connection_mixer"), false)?;
    for i in 0..config.layers {
        let layer = format!("{root}model.layers.{i}");
        let has_tfq3 = tfq3
            .is_some_and(|t| i < crate::tfq3_files::MAX_LAYERS && t.layers[i]);
        c.layer(&layer, config.kind(i)?, has_tfq3)?;
        if config.ple[i] {
            let heads = config.ngram_head_count()?;
            c.ple(&format!("{layer}.ple"), ngram_table_count(config, layout)?, spelling, config.ple_dim / heads)?;
        }
    }
    let is_35b = crate::shape::match_config(config).map(|s| s.id == crate::shape::Id::Qwen4_35b).unwrap_or(false);
    // A 35B checkpoint may ship text-only; once any MTP tensor is listed,
    // the whole head is required (upstream index.zig:291-293).
    let check_mtp = config.mtp.layers > 0 && (!is_35b || has_mtp(map));
    if check_mtp {
        let root = mtp_root(map);
        for suffix in ["fc_embedding", "fc_hidden"] {
            c.proj(root, suffix)?;
        }
        for suffix in ["pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight"] {
            c.part(root, suffix)?;
        }
        c.hc(&format!("{root}.hyper_connection_mixer"), false)?;
        let mtp_tfq3 = tfq3.is_some_and(|t| t.mtp);
        for (i, kind) in config.mtp.kinds.iter().enumerate().take(config.mtp.layers) {
            c.layer(&format!("{root}.layers.{i}"), *kind, i == 0 && mtp_tfq3)?;
        }
    }
    Ok(Inventory {
        tensor_names: map.len(),
        required_names: c.names,
        shards: files.len(),
        headers_verified: false,
        has_mtp: check_mtp,
        ngram_layout: layout,
        bare_text: c.top_level,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    // Mirrors `zig/src/families/flashnext/index.zig:306-383` (three walks).
    // The fixture files are byte-identical to the upstream ones (`cmp`).

    #[test]
    fn admission_takes_nvidias_tensors_shard_folder_and_keeps_the_escape_refusal() {
        let c = config::parse(include_bytes!("../fixtures/config.json")).unwrap();
        let bytes = include_str!("../fixtures/index.json");
        let flat = admit(bytes.as_bytes(), &c).unwrap();
        assert!(flat.shards > 1);
        // The publisher's own export maps every tensor to `tensors/model-000NN-of-00021.safetensors`.
        let nested = bytes.replace("\":\"model-", "\":\"tensors/model-");
        assert_eq!(flat, admit(nested.as_bytes(), &c).unwrap());
        let escaped = bytes.replace("\":\"model-", "\":\"../model-");
        assert!(matches!(
            admit(escaped.as_bytes(), &c),
            Err(IndexError::UnsafeFlashShard)
        ));
    }

    #[test]
    fn a_shard_may_sit_in_a_folder_inside_the_model_folder_and_escapes_keep_their_refusal() {
        // NVIDIA's own export writes `tensors/model-000NN-of-00021.safetensors`.
        for name in [
            "model-00001-of-00021.safetensors",
            "tensors/model-00001-of-00021.safetensors",
            "a/b/c.safetensors",
        ] {
            assert!(
                tensorfold_core::checkpoint::shard_name(name),
                "expected accepted shard {name:?}"
            );
        }
        for name in [
            "",                              // nothing to open
            "model.bin",                     // not a safetensors file
            "/model.safetensors",            // absolute
            "../model.safetensors",          // leaves the folder
            "tensors/../model.safetensors",  // leaves it through a subfolder
            "tensors//model.safetensors",    // an empty part
            ".cache/model.safetensors",      // hidden folder
            "tensors/.hidden.safetensors",   // hidden file
            "C:/model.safetensors",          // a drive name
            "tensors\\model.safetensors",    // a Windows separator
            "tensors/nul.safetensors",       // a reserved device stem
            "tensors/model.safetensors ",    // trailing space
        ] {
            assert!(
                !tensorfold_core::checkpoint::shard_name(name),
                "expected refused shard {name:?}"
            );
        }
    }

    #[test]
    fn top_level_model_lm_head_checkpoints_with_plain_shards_admit_while_strict_language_model_rules_hold() {
        let c = config::parse(include_bytes!("../fixtures/config.json")).unwrap();
        let bytes = include_str!("../fixtures/index.json");
        let prefixed = admit(bytes.as_bytes(), &c).unwrap();
        let bare_prefix = bytes.replace("\"language_model.", "\"");
        let plain_ngram = bare_prefix.replace("ngram_embedding.shard_", "ngram_embedding.");
        let mut bare = admit(plain_ngram.as_bytes(), &c).unwrap();
        assert!(!prefixed.bare_text);
        assert!(bare.bare_text);
        bare.bare_text = false;
        assert_eq!(prefixed, bare);
        fn missing(r: Result<Inventory, IndexError>) -> bool {
            matches!(r, Err(IndexError::Config(config::Error::MissingFlashTensor)))
        }
        // language_model.* checkpoints still require block_inject_weight and all three PLE constants
        let no_inject = bytes.replace(
            "layers.0.attn_hyper_connection.block_inject_weight.",
            "layers.0.attn_hyper_connection.other.",
        );
        assert!(missing(admit(no_inject.as_bytes(), &c)));
        let partial_consts = bytes.replace(
            "ple_embedding.layer_multipliers",
            "ple_embedding.other",
        );
        assert!(missing(admit(partial_consts.as_bytes(), &c)));
        // weight_scale beside sharded tables stays sharded and admitted
        let scaled = bytes.replace(
            "\"weight_map\":{",
            "\"weight_map\":{\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":\"model-00001-of-00030.safetensors\",",
        );
        let scaled_inv = admit(scaled.as_bytes(), &c).unwrap();
        assert_eq!(NgramLayout::Sharded, scaled_inv.ngram_layout);
        // mixing prefixes or shard spellings is refused
        let mixed_head = plain_ngram.replace("\"lm_head.", "\"language_model.lm_head.");
        assert!(missing(admit(mixed_head.as_bytes(), &c)));
        let mixed_shard = plain_ngram.replace("ngram_embedding.0.", "ngram_embedding.shard_0.");
        assert!(missing(admit(mixed_shard.as_bytes(), &c)));
        // dual prefixes in one index are refused as ambiguous
        let dual = bytes.replace(
            "\"weight_map\":{",
            "\"weight_map\":{\"model.embed_tokens.weight\":\"model-00001-of-00030.safetensors\",",
        );
        assert!(missing(admit(dual.as_bytes(), &c)));
    }
}

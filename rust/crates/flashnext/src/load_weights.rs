//! Metadata-only upper bounds for transformed packs and their overlapping
//! host construction storage.
//!
//! Port of `zig/src/families/flashnext/load_weights.zig:1-165`, including
//! upstream 9b1390290's per-open-checkpoint seen-name scope. TFQ3 sidecar
//! accounting remains with the TFQ3 files tranche.

use crate::affine::Spec;
use crate::shape::{Id, Shape, FLASHNEXT_125B};
use std::collections::HashSet;
use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_safetensors::DType;

pub const CONVERSION_SCRATCH_COPIES: u64 = 2;
pub type Width = Spec;

#[derive(Clone, Copy, Debug)]
pub struct Inventory {
    pub raw: u64,
    pub source: u64,
    pub decode: u64,
    pub prompt: u64,
    pub tensors: u64,
    pub routed: u64,
    pub ple: u64,
    pub expert_parts: [u64; 9],
    pub experts: u64,
    pub shape: Shape,
    pub has_mtp: bool,
}

impl Default for Inventory {
    fn default() -> Self {
        Self {
            raw: 0,
            source: 0,
            decode: 0,
            prompt: 0,
            tensors: 0,
            routed: 0,
            ple: 0,
            expert_parts: [0; 9],
            experts: 512,
            shape: FLASHNEXT_125B,
            has_mtp: true,
        }
    }
}

#[derive(Debug)]
pub enum Error {
    Overflow,
    BadExpertTensor,
    UnsupportedQuantization,
    DuplicateTensor,
    Config(crate::config::Error),
    CheckpointOpen(tensorfold_core::CheckpointOpenError),
    MissingTensor(tensorfold_core::checkpoint::MissingTensor),
    Tfq3(crate::tfq3_files::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Overflow => f.write_str("inventory arithmetic overflow"),
            Self::BadExpertTensor => {
                f.write_str("expert tensor bytes do not divide by the expert count")
            }
            Self::UnsupportedQuantization => f.write_str("unsupported quantization width"),
            Self::DuplicateTensor => f.write_str("duplicate tensor in one opened checkpoint"),
            Self::Config(e) => write!(f, "{e}"),
            Self::CheckpointOpen(e) => write!(f, "{e}"),
            Self::MissingTensor(e) => write!(f, "{e}"),
            Self::Tfq3(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<crate::config::Error> for Error {
    fn from(e: crate::config::Error) -> Self {
        Self::Config(e)
    }
}
impl From<tensorfold_core::CheckpointOpenError> for Error {
    fn from(e: tensorfold_core::CheckpointOpenError) -> Self {
        Self::CheckpointOpen(e)
    }
}
impl From<tensorfold_core::checkpoint::MissingTensor> for Error {
    fn from(e: tensorfold_core::checkpoint::MissingTensor) -> Self {
        Self::MissingTensor(e)
    }
}
impl From<tensorfold_core::checkpoint::CheckpointError> for Error {
    fn from(e: tensorfold_core::checkpoint::CheckpointError) -> Self {
        Self::MissingTensor(tensorfold_core::checkpoint::MissingTensor::from(e))
    }
}
impl From<crate::tfq3_files::Error> for Error {
    fn from(e: crate::tfq3_files::Error) -> Self {
        Self::Tfq3(e)
    }
}

fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

impl Inventory {
    /// Source pages, one retained output phase, and operation-local scratch.
    pub fn building(self) -> Result<u64, Error> {
        add(
            self.source,
            add(
                self.decode.max(self.prompt),
                mul(self.decode, CONVERSION_SCRATCH_COPIES)?,
            )?,
        )
    }

    pub fn resident(self) -> Result<u64, Error> {
        add(self.decode, self.prompt)
    }

    /// Raw expert, embedding and PLE tensors already fit in the original
    /// checkpoint-byte charge.
    pub fn include(&mut self, name: &str, dtype: DType, bytes: u64) -> Result<(), Error> {
        self.include_width(
            name,
            dtype,
            bytes,
            Width {
                bits: 2,
                group: 128,
            },
        )
    }

    pub fn include_width(
        &mut self,
        name: &str,
        dtype: DType,
        bytes: u64,
        width: Width,
    ) -> Result<(), Error> {
        if !packed_tensor(name) {
            if raw_tensor(name) {
                self.raw = add(self.raw, bytes)?;
                if let Some(part) = expert_part(name) {
                    if self.experts == 0 || bytes == 0 || bytes % self.experts != 0 {
                        return Err(Error::BadExpertTensor);
                    }
                    self.routed = add(self.routed, bytes)?;
                    self.expert_parts[part] = self.expert_parts[part].max(bytes / self.experts);
                }
                if name.contains(".ngram_embedding.") {
                    self.ple = add(self.ple, bytes)?;
                }
            }
            return Ok(());
        }
        let bound = match dtype {
            DType::U32 if name.ends_with(".weight") => code_bytes(name, bytes, width)?,
            DType::BF16 => {
                let factor = if name.ends_with(".scales") || name.ends_with(".biases") {
                    width.group as u64 / 32
                } else {
                    2
                };
                mul(bytes, factor)?
            }
            _ => bytes,
        };
        self.source = add(self.source, bytes)?;
        let is_head = head_tensor(name);
        self.decode = add(self.decode, if is_head { mul(bound, 2)? } else { bound })?;
        // Include an extra full head for every possible draft vocabulary.
        self.prompt = add(self.prompt, if is_head { mul(bound, 2)? } else { bytes })?;
        self.tensors = add(self.tensors, 1)?;
        Ok(())
    }
}

/// Stored routed components; shared experts and projection packs stay resident.
fn expert_part(name: &str) -> Option<usize> {
    let bases = [
        ".mlp.switch_mlp.gate_proj.",
        ".mlp.switch_mlp.up_proj.",
        ".mlp.switch_mlp.down_proj.",
    ];
    for (i, base) in bases.into_iter().enumerate() {
        if name.contains(base) {
            for (j, suffix) in ["weight", "scales", "biases"].into_iter().enumerate() {
                if name.ends_with(suffix) {
                    return Some(i * 3 + j);
                }
            }
        }
    }
    None
}

fn head_tensor(name: &str) -> bool {
    name.starts_with("language_model.lm_head.") || name.starts_with("lm_head.")
}

fn raw_tensor(name: &str) -> bool {
    let payload =
        name.ends_with(".weight") || name.ends_with(".scales") || name.ends_with(".biases");
    payload
        && (name.contains(".ngram_embedding.")
            || name.starts_with("language_model.model.embed_tokens.")
            || name.starts_with("model.embed_tokens.")
            || name.contains(".mlp.switch_mlp.")
            || name.contains(".mlp.shared_expert."))
}

fn packed_tensor(name: &str) -> bool {
    let text = name.starts_with("language_model.")
        || name.starts_with("mtp.")
        || name.starts_with("lm_head.")
        || name.starts_with("model.layers.")
        || name.starts_with("model.hyper_connection_mixer.");
    text && !name.contains(".ngram_embedding.")
        && !name.contains(".embed_tokens.")
        && !name.contains(".mlp.switch_mlp.")
        && !name.contains(".mlp.shared_expert.")
}

fn code_bytes(name: &str, bytes: u64, width: Width) -> Result<u64, Error> {
    let bits = u64::from(width.bits);
    if !(2..=8).contains(&bits) || bits == 7 {
        return Err(Error::UnsupportedQuantization);
    }
    if name.ends_with(".gate.weight") || name.ends_with(".shared_expert_gate.weight") {
        return mul(bytes, 16)?
            .checked_add(bits - 1)
            .ok_or(Error::Overflow)
            .map(|n| n / bits);
    }
    if name.contains("hyper_connection") {
        return mul(bytes, 8)?
            .checked_add(bits - 1)
            .ok_or(Error::Overflow)
            .map(|n| n / bits);
    }
    Ok(bytes)
}

/// Scan one independently opened checkpoint. Its seen set is deliberately
/// constructed inside this function (upstream 9b1390290): names observed by
/// a previous open cannot cause a false DuplicateTensor here.
fn scan_prefix_set(
    dir: &std::path::Path,
    prefixes: &[&str],
    config: &crate::config::Config,
    out: &mut Inventory,
) -> Result<usize, Error> {
    let checkpoint = match prefixes {
        [prefix] => Checkpoint::open_prefix(dir, prefix)?,
        _ => Checkpoint::open(dir)?,
    };
    let mut seen: HashSet<&str> = HashSet::new();
    let mut count = 0usize;
    for name in checkpoint.names() {
        if prefixes.len() != 1 && !prefixes.iter().any(|prefix| name.starts_with(prefix)) {
            continue;
        }
        if !seen.insert(name) {
            return Err(Error::DuplicateTensor);
        }
        count += 1;
        if name.starts_with("language_model.mtp.") || name.starts_with("mtp.") {
            out.has_mtp = true;
        }
        let stem = [".weight", ".scales", ".biases"]
            .into_iter()
            .find_map(|suffix| name.strip_suffix(suffix))
            .unwrap_or(name);
        let entry = checkpoint.get(name)?;
        let width = if packed_tensor(name)
            && (entry.dtype == DType::U32 || name.ends_with(".scales") || name.ends_with(".biases"))
        {
            config.quantization(stem)?.unwrap_or(config.global_affine)
        } else {
            config.global_affine
        };
        out.include_width(name, entry.dtype, entry.data.len() as u64, width)?;
    }
    Ok(count)
}

/// Read only validated config/index/header metadata; no tensor payload is
/// transformed by this inventory pass.
pub fn read(dir: &std::path::Path) -> Result<Inventory, Error> {
    let config = crate::config::Config::read(dir.to_str().ok_or(Error::UnsupportedQuantization)?)?;
    let detected = crate::shape::match_config(&config).ok();
    let mut out = Inventory {
        experts: config.experts as u64,
        shape: detected.unwrap_or(FLASHNEXT_125B),
        has_mtp: detected
            .map(|shape| shape.id == Id::Flashnext125b)
            .unwrap_or(true),
        ..Default::default()
    };
    let lm_count = scan_prefix_set(dir, &["language_model."], &config, &mut out)?;
    let _ = scan_prefix_set(dir, &["mtp."], &config, &mut out)?;
    if lm_count == 0 {
        let _ = scan_prefix_set(
            dir,
            &[
                "model.embed_tokens.",
                "model.hyper_connection_mixer.",
                "model.layers.",
                "lm_head.",
            ],
            &config,
            &mut out,
        )?;
    }
    let tfq3 = crate::tfq3_files::scan(dir, config.layers)?;
    out.raw = out.raw.saturating_add(tfq3.routed_bytes);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transformed_weights_and_conversion_overlap_pin() {
        let mut p = Inventory::default();
        p.include(
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight",
            DType::U32,
            1 << 30,
        )
        .unwrap();
        p.include(
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            DType::U32,
            1 << 30,
        )
        .unwrap();
        assert_eq!(0, p.source);
        p.include(
            "language_model.model.layers.0.self_attn.q_proj.weight",
            DType::U32,
            100,
        )
        .unwrap();
        p.include(
            "language_model.model.layers.0.self_attn.q_proj.scales",
            DType::BF16,
            20,
        )
        .unwrap();
        p.include(
            "language_model.model.layers.0.mlp.gate.weight",
            DType::U32,
            10,
        )
        .unwrap();
        assert_eq!(260, p.decode);
        assert_eq!(130, p.prompt);
        assert_eq!(910, p.building().unwrap());
        assert_eq!(390, p.resident().unwrap());
        let overflow = Inventory {
            decode: u64::MAX,
            ..Default::default()
        };
        assert!(matches!(overflow.building(), Err(Error::Overflow)));
    }

    #[test]
    fn declared_widths_and_groups_price_each_tensor() {
        for (bits, router) in [(2, 960), (3, 640), (4, 480), (5, 384), (6, 320), (8, 240)] {
            let mut native = Inventory::default();
            native
                .include_width(
                    "language_model.model.layers.0.self_attn.q_proj.weight",
                    DType::U32,
                    120,
                    Width { bits, group: 32 },
                )
                .unwrap();
            assert_eq!(120, native.decode);
            let mut gate = Inventory::default();
            gate.include_width(
                "language_model.model.layers.0.mlp.gate.weight",
                DType::U32,
                120,
                Width { bits, group: 32 },
            )
            .unwrap();
            assert_eq!(router, gate.decode);
        }
        for (group, bytes) in [(32, 20), (64, 40), (128, 80)] {
            let mut scale = Inventory::default();
            scale
                .include_width(
                    "language_model.model.layers.0.self_attn.q_proj.scales",
                    DType::BF16,
                    20,
                    Width { bits: 4, group },
                )
                .unwrap();
            assert_eq!(bytes, scale.decode);
        }
    }

    #[test]
    fn expert_count_and_bare_text_inventory_pin() {
        let mut p = Inventory {
            experts: 256,
            shape: crate::shape::QWEN4_35B,
            has_mtp: false,
            ..Default::default()
        };
        p.include_width(
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight",
            DType::U32,
            256 * 1024,
            Width { bits: 8, group: 64 },
        )
        .unwrap();
        assert_eq!(256 * 1024, p.routed);
        assert_eq!(1024, p.expert_parts[0]);
        assert!(matches!(
            p.include_width(
                "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight",
                DType::U32,
                255,
                Width { bits: 8, group: 64 }
            ),
            Err(Error::BadExpertTensor)
        ));

        let mut bare = Inventory {
            experts: 256,
            shape: crate::shape::QWEN4_35B,
            has_mtp: false,
            ..Default::default()
        };
        bare.include_width(
            "model.embed_tokens.weight",
            DType::U32,
            4096,
            Width { bits: 4, group: 64 },
        )
        .unwrap();
        bare.include_width(
            "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight",
            DType::U32,
            8192,
            Width { bits: 4, group: 64 },
        )
        .unwrap();
        bare.include_width(
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            DType::U32,
            256 * 512,
            Width { bits: 4, group: 64 },
        )
        .unwrap();
        bare.include_width(
            "model.layers.0.self_attn.q_proj.weight",
            DType::U32,
            1000,
            Width { bits: 4, group: 64 },
        )
        .unwrap();
        bare.include_width(
            "lm_head.weight",
            DType::U32,
            2000,
            Width { bits: 4, group: 64 },
        )
        .unwrap();
        bare.include_width(
            "model.vision_tower.blocks.0.attn.qkv.weight",
            DType::BF16,
            99_999,
            Width { bits: 4, group: 64 },
        )
        .unwrap();
        assert_eq!(4096 + 8192 + 256 * 512, bare.raw);
        assert_eq!(8192, bare.ple);
        assert_eq!(256 * 512, bare.routed);
        assert_eq!(3000, bare.source);
        assert_eq!(5000, bare.decode);
        assert_eq!(5000, bare.prompt);
        assert_eq!(2, bare.tensors);
    }

    fn write_one_tensor_checkpoint(dir: &std::path::Path) {
        std::fs::create_dir_all(dir).unwrap();
        let name = "language_model.model.embed_tokens.weight";
        let header =
            format!("{{\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}}}");
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&0x3F80u16.to_le_bytes());
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            format!("{{\"weight_map\":{{\"{name}\":\"model.safetensors\"}}}}"),
        )
        .unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{
          "model_type":"qwen4_exp","hidden_size":32,"num_attention_heads":2,"head_dim":8,
          "vocab_size":128,"num_hidden_layers":2,"rms_norm_eps":1e-6,"num_key_value_heads":1,
          "linear_num_key_heads":1,"linear_key_head_dim":8,"linear_num_value_heads":1,
          "linear_value_head_dim":32,"linear_conv_kernel_dim":4,"num_experts":4,
          "num_experts_per_tok":1,"moe_intermediate_size":16,"shared_expert_intermediate_size":16,
          "hc_count":1,"hc_lowrank":32,"ngram_size":3,"heads_per_ngram":1,
          "split_ngram_parts":16,"ple_embed_dim":8,"ple_layer_ids":[2],
          "layer_types":["linear_attention","full_attention"],
          "quantization":{"bits":6,"group_size":32,"quant_method":"mlx"}
        }"#,
        )
        .unwrap();
    }

    #[test]
    fn seen_names_are_scoped_to_each_opened_checkpoint() {
        let dir =
            std::env::temp_dir().join(format!("flash-load-weights-seen-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_one_tensor_checkpoint(&dir);
        let config = crate::config::Config::read(dir.to_str().unwrap()).unwrap();
        let mut first = Inventory::default();
        let mut second = Inventory::default();
        assert_eq!(
            1,
            scan_prefix_set(&dir, &["language_model."], &config, &mut first).unwrap()
        );
        // A second independent open sees the same tensor again without a
        // false duplicate from the first open's set.
        assert_eq!(
            1,
            scan_prefix_set(&dir, &["language_model."], &config, &mut second).unwrap()
        );
        assert_eq!(first.raw, second.raw);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

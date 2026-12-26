//! ModelOpt checkpoints of the Qwen3.5 hybrids: NVFP4, FP8 and bf16
//! projections on qlinear.
//!
//! Port of the pure host planning/admission half of
//! `zig/src/families/qwen3_5/cuda_modelopt.zig`: recipe kinds, single-format
//! and compressed-tensors index detection, NVFP4 admission, packed/raw byte
//! sizes, the ModelOpt capability floor, the QMMF slice-partial workspace
//! and the FP8G row-scale tiles. The full CUDA geometry parser (`parse`),
//! kernel loading, weight staging and device launches stay device/FS gaps.

use serde_json::{Map, Value};
use tensorfold_core::modelopt::{admit_recipes, Recipe, Recipes};

use crate::cuda_sm110::{Geometry, Kind, Kinds, Slot};

/// The language model's tensors under this prefix, the head at `lm_head`
/// (HF's spelling, not MLX's).
///
/// Upstream: `cuda_modelopt.zig:19  pub const prefix`.
pub const PREFIX: &str = "model.language_model.";

/// Rows in one forward at most (`cuda_round.zig  max_rows`).
pub const MAX_ROWS: usize = 8192;

const ALL_SLOTS: [Slot; 12] = [
    Slot::Gate,
    Slot::Up,
    Slot::Down,
    Slot::Qkv,
    Slot::Z,
    Slot::A,
    Slot::B,
    Slot::Out,
    Slot::Q,
    Slot::K,
    Slot::V,
    Slot::O,
];

/// Each slot's module under its layer (`layers.{i}.` before it), as the
/// config's quantization table names it.
///
/// Upstream: `cuda_geometry.zig:19  slot_modules`.
pub fn slot_module(slot: Slot) -> &'static str {
    match slot {
        Slot::Gate => "mlp.gate_proj",
        Slot::Up => "mlp.up_proj",
        Slot::Down => "mlp.down_proj",
        Slot::Qkv => "linear_attn.in_proj_qkv",
        Slot::Z => "linear_attn.in_proj_z",
        Slot::A => "linear_attn.in_proj_a",
        Slot::B => "linear_attn.in_proj_b",
        Slot::Out => "linear_attn.out_proj",
        Slot::Q => "self_attn.q_proj",
        Slot::K => "self_attn.k_proj",
        Slot::V => "self_attn.v_proj",
        Slot::O => "self_attn.o_proj",
    }
}

/// A module's recipe as this engine serves it: NVFP4 (W4A16 too),
/// per-tensor FP8, or bf16 where none is declared.
///
/// Upstream: `cuda_modelopt.zig:23  fn kindOf`.
fn kind_of(r: Option<Recipe>) -> Result<Kind, crate::Error> {
    let Some(recipe) = r else {
        return Ok(Kind::Bf16);
    };
    match recipe {
        Recipe::Nvfp4 => Ok(Kind::Nvfp4),
        Recipe::W4a16Nvfp4 => Ok(Kind::Nvfp4W16),
        Recipe::Fp8 => Ok(Kind::Fp8),
        _ => Err(crate::Error::UnsupportedQwenQuantization),
    }
}

/// A single-format NVFP4 config's `ignore` (or `exclude_modules`) names:
/// modules, or prefixes ending in `*`.
struct Ignored {
    names: Vec<String>,
}

impl Ignored {
    fn read(config: &str) -> Result<Ignored, crate::Error> {
        let doc: Value =
            serde_json::from_str(config).map_err(|_| crate::Error::UnsupportedQwenQuantization)?;
        let root = doc
            .as_object()
            .ok_or(crate::Error::UnsupportedQwenQuantization)?;
        let q = root
            .get("quantization_config")
            .and_then(Value::as_object)
            .ok_or(crate::Error::UnsupportedQwenQuantization)?;
        let Some(list) = q.get("ignore").or_else(|| q.get("exclude_modules")) else {
            return Ok(Ignored { names: Vec::new() });
        };
        let list = list
            .as_array()
            .ok_or(crate::Error::UnsupportedQwenQuantization)?;
        let names = list
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        Ok(Ignored { names })
    }

    fn has(&self, module: &str) -> bool {
        for n in &self.names {
            if let Some(prefix) = n.strip_suffix('*') {
                if module.starts_with(prefix) {
                    return true;
                }
            }
            if n == module {
                return true;
            }
        }
        false
    }
}

/// Whether layer `i` of `g` has `slot`: a dense MLP, linear or full attention.
///
/// Upstream: `cuda_modelopt.zig:56  fn slotUsed`.
#[must_use]
pub fn slot_used(g: &Geometry, i: usize, slot: Slot) -> bool {
    match slot {
        Slot::Gate | Slot::Up | Slot::Down => !g.moe(),
        Slot::Qkv | Slot::Z | Slot::A | Slot::B | Slot::Out => g.linear[i],
        Slot::Q | Slot::K | Slot::V | Slot::O => !g.linear[i],
    }
}

fn is_nvfp4(kind: Kind) -> bool {
    kind == Kind::Nvfp4 || kind == Kind::Nvfp4W16
}

/// Whether a ModelOpt or compressed-tensors checkpoint contains NVFP4 weights.
///
/// Upstream: `cuda_modelopt.zig:71  pub fn hasNvfp4`.
#[must_use]
pub fn has_nvfp4(g: &Geometry) -> bool {
    if !g.kinds.modelopt {
        return false;
    }
    if (g.heads && is_nvfp4(g.kinds.head)) || (g.moe() && is_nvfp4(g.kinds.experts)) {
        return true;
    }
    for i in g.first..g.first + g.layers {
        for slot in ALL_SLOTS {
            if slot_used(g, i, slot) && is_nvfp4(g.kinds.of(i, slot)) {
                return true;
            }
        }
    }
    false
}

fn workspace_bytes(kind: Kind, n: usize, k: usize, clusters: bool) -> usize {
    let w = match kind {
        Kind::Nvfp4 | Kind::Nvfp4W16 => Some(tensorfold_cuda::nvfp4::weight(0, 0, 1.0, n, k)),
        Kind::Fp8 => Some(tensorfold_cuda::modelopt::fp8_weight(0, 1.0, n, k)),
        Kind::Bf16 => Some(tensorfold_cuda::modelopt::bf16_weight(0, n, k)),
        Kind::Fp8c => Some(tensorfold_cuda::fp8::weight(0, 0, n, k)),
        Kind::Affine => None,
    };
    if let Some(weight) = w {
        let rows = MAX_ROWS.min(tensorfold_cuda::qmmf::FUSED_ROWS - 1);
        let plan = tensorfold_cuda::qmmf::plan_for(rows, weight, clusters);
        return tensorfold_cuda::qmmf_part_bytes::required(
            rows,
            weight.n as usize,
            plan.sk,
            plan.reduce,
        );
    }
    0
}

/// Exact deterministic scratch allocated by `Kernels.reserveParts`, from the
/// served geometry.
///
/// Upstream: `cuda_modelopt.zig:95  pub fn reservePartsBytes`.
#[must_use]
pub fn reserve_parts_bytes(g: &Geometry, clusters: bool) -> usize {
    let mut most = 0usize;
    if g.heads {
        most = workspace_bytes(g.kinds.head, g.vocab, g.hidden, clusters);
    }
    for i in g.first..g.first + g.layers {
        for slot in ALL_SLOTS {
            if slot_used(g, i, slot) {
                let nk = g.projection_shape(slot);
                most = most.max(workspace_bytes(g.kinds.of(i, slot), nk[0], nk[1], clusters));
            }
        }
    }
    most
}

/// A plain BF16 checkpoint's kinds: every module and the head bf16 (a tied
/// head packs embed_tokens), on HF names.
///
/// Upstream: `cuda_modelopt.zig:110  pub fn plain`.
///
/// # Errors
/// [`crate::Error::UnsupportedQwenQuantization`] for a MoE geometry.
pub fn plain(g: &Geometry) -> Result<Kinds, crate::Error> {
    if g.moe() {
        return Err(crate::Error::UnsupportedQwenQuantization);
    }
    let mut out = Kinds {
        modelopt: true,
        head: Kind::Bf16,
        ..Kinds::default()
    };
    for (i, layer) in out.proj.iter_mut().enumerate().take(g.layers) {
        for slot in ALL_SLOTS {
            if slot_used(g, i, slot) {
                layer[slot as usize] = Kind::Bf16;
            }
        }
    }
    Ok(out)
}

/// A MoE layer's module names under `PREFIX`: experts 0..experts-1 then the
/// shared one, each projection; the router's.
fn expert_name(layer: usize, x: usize, g: &Geometry, proj: &str) -> String {
    if x < g.experts {
        format!("{PREFIX}layers.{layer}.mlp.experts.{x}.{proj}")
    } else {
        format!("{PREFIX}layers.{layer}.mlp.shared_expert.{proj}")
    }
}

fn router_name(layer: usize, which: &str) -> String {
    format!("{PREFIX}layers.{layer}.mlp.{which}")
}

const EXPERT_PROJS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
const ROUTER_ROWS: [&str; 2] = ["gate", "shared_expert_gate"];

/// The routed and shared experts' one NVFP4 recipe, read for every projection
/// (a child entry overrides its parent).
fn moe_kinds(r: &Recipes, g: &Geometry) -> Result<Kind, crate::Error> {
    let mut first: Option<Recipe> = None;
    for i in 0..g.layers {
        for x in 0..g.experts + 1 {
            for proj in EXPERT_PROJS {
                let got = r
                    .of(&expert_name(i, x, g, proj))
                    .ok_or(crate::Error::UnsupportedQwenQuantization)?;
                if got != Recipe::Nvfp4 && got != Recipe::W4a16Nvfp4 {
                    return Err(crate::Error::UnsupportedQwenQuantization);
                }
                if first.is_some_and(|f| f != got) {
                    return Err(crate::Error::UnsupportedQwenQuantization);
                }
                first = Some(got);
            }
        }
        for w in ROUTER_ROWS {
            if r.of(&router_name(i, w)).is_some() {
                return Err(crate::Error::UnsupportedQwenQuantization); // bf16 rows
            }
        }
    }
    kind_of(Some(first.ok_or(crate::Error::UnsupportedQwenQuantization)?))
}

/// A single-format NVFP4 MoE: no expert projection ignored (they are one
/// table), the router's rows ignored (bf16).
fn moe_ignored(ig: &Ignored, g: &Geometry) -> Result<(), crate::Error> {
    for i in 0..g.layers {
        for x in 0..g.experts + 1 {
            for proj in EXPERT_PROJS {
                if ig.has(&expert_name(i, x, g, proj)) {
                    return Err(crate::Error::UnsupportedQwenQuantization);
                }
            }
        }
        for w in ROUTER_ROWS {
            if !ig.has(&router_name(i, w)) {
                return Err(crate::Error::UnsupportedQwenQuantization);
            }
        }
    }
    Ok(())
}

/// Whether quantization_config is compressed-tensors' (unsloth's export): its
/// kinds are read from the tensors.
fn compressed_tensors(config: &str) -> Result<bool, crate::Error> {
    let doc: Value =
        serde_json::from_str(config).map_err(|_| crate::Error::UnsupportedQwenQuantization)?;
    let Some(q) = doc.as_object().and_then(|o| o.get("quantization_config")) else {
        return Ok(false);
    };
    let Some(q) = q.as_object() else {
        return Ok(false);
    };
    let Some(m) = q.get("quant_method") else {
        return Ok(false);
    };
    Ok(m.as_str() == Some("compressed-tensors"))
}

fn weight_map_kind(map: &Map<String, Value>, module: &str) -> Kind {
    if map.contains_key(&format!("{module}.weight_packed")) {
        return Kind::Nvfp4;
    }
    if map.contains_key(&format!("{module}.weight_scale")) {
        return Kind::Fp8c;
    }
    Kind::Bf16
}

/// A compressed-tensors export's kinds by its index: `weight_packed` NVFP4,
/// a `weight_scale` FP8 (a row's), else bf16.
///
/// Upstream: `cuda_modelopt.zig:234  pub fn ctKindsBytes`.
///
/// # Errors
/// [`crate::Error::UnsupportedQwenQuantization`] for a malformed index or a
/// quantized embedding.
pub fn ct_kinds_bytes(bytes: &[u8], g: &Geometry) -> Result<Kinds, crate::Error> {
    let doc: Value =
        serde_json::from_slice(bytes).map_err(|_| crate::Error::UnsupportedQwenQuantization)?;
    let root = doc
        .as_object()
        .ok_or(crate::Error::UnsupportedQwenQuantization)?;
    let map = root
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or(crate::Error::UnsupportedQwenQuantization)?;
    if weight_map_kind(map, &format!("{PREFIX}embed_tokens")) != Kind::Bf16 {
        return Err(crate::Error::UnsupportedQwenQuantization);
    }
    let mut out = Kinds {
        modelopt: true,
        ct: true,
        head: weight_map_kind(map, "lm_head"),
        ..Kinds::default()
    };
    for i in 0..g.layers {
        for slot in ALL_SLOTS {
            let used = match slot {
                Slot::Gate | Slot::Up | Slot::Down => true,
                Slot::Qkv | Slot::Z | Slot::A | Slot::B | Slot::Out => g.linear[i],
                Slot::Q | Slot::K | Slot::V | Slot::O => !g.linear[i],
            };
            if used {
                let name = format!("{PREFIX}layers.{i}.{}", slot_module(slot));
                out.proj[i][slot as usize] = weight_map_kind(map, &name);
            }
        }
    }
    Ok(out)
}

/// The same index admission over a directory's `model.safetensors.index.json`.
///
/// Upstream: `cuda_modelopt.zig:226  pub fn ctKinds`.
///
/// # Errors
/// [`crate::Error::UnsupportedQwenQuantization`] for an unreadable or
/// malformed index, or a quantized embedding.
pub fn ct_kinds(dir: &std::path::Path, g: &Geometry) -> Result<Kinds, crate::Error> {
    let bytes = std::fs::read(dir.join("model.safetensors.index.json"))
        .map_err(|_| crate::Error::UnsupportedQwenQuantization)?;
    ct_kinds_bytes(&bytes, g)
}

/// quant_algo NVFP4 throughout (Inferact's export): every linear NVFP4 but
/// those `ignore` names, which stay bf16.
fn single(config: &str, g: &Geometry) -> Result<Kinds, crate::Error> {
    let ig = Ignored::read(config)?;
    if !ig.has(&format!("{PREFIX}embed_tokens")) {
        return Err(crate::Error::UnsupportedQwenQuantization);
    }
    if g.moe() {
        moe_ignored(&ig, g)?;
    }
    let mut out = Kinds {
        modelopt: true,
        head: if ig.has("lm_head") {
            Kind::Bf16
        } else {
            Kind::Nvfp4
        },
        experts: if g.moe() {
            Kind::Nvfp4
        } else {
            Kind::Affine
        },
        ..Kinds::default()
    };
    for i in 0..g.layers {
        for slot in ALL_SLOTS {
            let used = match slot {
                Slot::Gate | Slot::Up | Slot::Down => true,
                Slot::Qkv | Slot::Z | Slot::A | Slot::B | Slot::Out => g.linear[i],
                Slot::Q | Slot::K | Slot::V | Slot::O => !g.linear[i],
            };
            let name = format!("{PREFIX}layers.{i}.{}", slot_module(slot));
            if used {
                out.proj[i][slot as usize] = if ig.has(&name) {
                    Kind::Bf16
                } else {
                    Kind::Nvfp4
                };
            }
        }
    }
    Ok(out)
}

/// Every module's kind: a MIXED_PRECISION config's quantized_layers, or a
/// single-format NVFP4 one's `ignore` list.
///
/// Upstream: `cuda_modelopt.zig:125  pub fn kinds`.
///
/// # Errors
/// [`crate::Error::UnsupportedQwenQuantization`] for an unserved recipe,
/// quantized embedding or tied head.
pub fn kinds(config: &str, g: &Geometry) -> Result<Kinds, crate::Error> {
    if compressed_tensors(config)? {
        return Ok(Kinds {
            modelopt: true,
            ct: true,
            ..Kinds::default()
        });
    }
    let mut why = tensorfold_core::modelopt::Why::default();
    let r = admit_recipes(config, &mut why)
        .map_err(|_| crate::Error::UnsupportedQwenQuantization)?;
    if g.tied {
        return Err(crate::Error::UnsupportedQwenQuantization);
    }
    if r.modules.is_empty() {
        return single(config, g);
    }
    if r.of(&format!("{PREFIX}embed_tokens")).is_some() {
        return Err(crate::Error::UnsupportedQwenQuantization); // the rows stay bf16
    }
    let mut out = Kinds {
        modelopt: true,
        head: kind_of(r.of("lm_head"))?,
        experts: if g.moe() {
            moe_kinds(&r, g)?
        } else {
            Kind::Affine
        },
        ..Kinds::default()
    };
    for (i, layer) in out.proj.iter_mut().enumerate().take(g.layers) {
        for slot in ALL_SLOTS {
            if slot_used(g, i, slot) {
                let name = format!("{PREFIX}layers.{i}.{}", slot_module(slot));
                layer[slot as usize] = kind_of(r.of(&name))?;
            }
        }
    }
    Ok(out)
}

/// The device bytes of an n-by-k projection of `kind` in the lane's layout
/// (rows padded to 128).
///
/// Upstream: `cuda_modelopt.zig:312  pub fn packedBytes`.
///
/// # Panics
/// For [`Kind::Affine`], which upstream marks `unreachable`.
#[must_use]
pub fn packed_bytes(n: usize, k: usize, kind: Kind) -> usize {
    let np = tensorfold_cuda::nvfp4::padded(n);
    let aligned = |bytes: usize| bytes.div_ceil(256) * 256;
    match kind {
        Kind::Nvfp4 | Kind::Nvfp4W16 => aligned(np * k / 2) + aligned(np * k / 16),
        Kind::Fp8 => aligned(np * k),
        Kind::Fp8c => aligned(np * k) + aligned(np * (k / 64) * 4),
        Kind::Bf16 => aligned(np * k * 2),
        Kind::Affine => panic!("affine has no ModelOpt packed layout"),
    }
}

/// The checkpoint's bytes of an n-by-k projection of `kind`: codes, then
/// block scales.
///
/// Upstream: `cuda_modelopt.zig:322  pub fn rawBytes`.
///
/// # Panics
/// For [`Kind::Affine`], which upstream marks `unreachable`.
#[must_use]
pub fn raw_bytes(n: usize, k: usize, kind: Kind) -> usize {
    match kind {
        Kind::Nvfp4 | Kind::Nvfp4W16 => n * k / 2 + n * k / 16,
        Kind::Fp8 | Kind::Fp8c => n * k,
        Kind::Bf16 => n * k * 2,
        Kind::Affine => panic!("affine has no ModelOpt raw layout"),
    }
}

/// FP8 and NVFP4 weights decode to bf16 for mma.sync (sm_80 up), as the
/// Nemotron lane does.
///
/// Upstream: `cuda_modelopt.zig:331  pub const modelopt_min`.
pub const MODELOPT_MIN: u32 = 80;

/// Why a ModelOpt checkpoint cannot load at `capability` (10 * major + minor),
/// or null when it may.
///
/// Upstream: `cuda_modelopt.zig:334  pub fn modeloptRefusal`.
#[must_use]
pub fn modelopt_refusal(capability: u32) -> Option<&'static str> {
    if capability >= MODELOPT_MIN {
        return None;
    }
    Some(
        "FP8 and NVFP4 weights decode to bf16 for mma.sync: \
         a ModelOpt checkpoint needs compute capability 8.0 or newer",
    )
}

/// A bf16 scale a row as FP8G's tiles [npad/64][k/64][64] of fp32
/// (fp8.pack_scales' order), rows past n one.
///
/// Upstream: `cuda_modelopt.zig:430  pub fn rowScales`.
pub fn row_scales(out: &mut [f32], rows: &[u16], n: usize, k: usize) {
    let kg = k / 64;
    let np = tensorfold_cuda::nvfp4::padded(n);
    for t in 0..np / 64 {
        for g in 0..kg {
            for c in 0..64 {
                let row = t * 64 + c;
                out[(t * kg + g) * 64 + c] = if row < n {
                    f32::from_bits(u32::from(rows[row]) << 16)
                } else {
                    1.0
                };
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;

    fn text_config() -> &'static str {
        r#""text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu","head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":2,"vocab_size":248320,"linear_num_key_heads":16,"linear_num_value_heads":48,"num_attention_heads":24,"num_key_value_heads":4,"rms_norm_eps":1e-06,"max_position_embeddings":262144,"tie_word_embeddings":false,"layer_types":["linear_attention","full_attention"],"rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}"#
    }

    /// The 27B-shaped geometry the upstream tests obtain from `cuda_geometry.parse`.
    /// Port-adjusted: the full config parser is a separate gap, so the fields
    /// are built directly (the same values the parsed config yields).
    fn geometry() -> Geometry {
        let mut g = Geometry::default();
        g.hidden = 5120;
        g.intermediate = 17408;
        g.layers = 2;
        g.vocab = 248320;
        g.k_heads = 16;
        g.v_heads = 48;
        g.q_heads = 24;
        g.kv_heads = 4;
        g.eps = 1e-6;
        g.tied = false;
        g.context = 262144;
        g.linear[0] = true;
        g.linear[1] = false;
        g.bits.embed = 16;
        g.bits.head = 16;
        g
    }

    /// Mirrors `cuda_modelopt.zig:429  test "kinds from nvidia/Qwen3.8-27B-NVFP4's recipes: NVFP4 MLPs and head, FP8 mixers, bf16 a and b"`.
    #[test]
    fn kinds_from_nvidia_qwen38_27b_nvfp4_recipes() {
        let text = format!(
            r#"{{"model_type":"qwen3_5","tie_word_embeddings":false,
 "quantization_config":{{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{{
   "lm_head":{{"quant_algo":"NVFP4","group_size":16}},
   "model.language_model.layers.0.linear_attn.in_proj_qkv":{{"quant_algo":"FP8"}},
   "model.language_model.layers.0.linear_attn.in_proj_z":{{"quant_algo":"FP8"}},
   "model.language_model.layers.0.linear_attn.out_proj":{{"quant_algo":"FP8"}},
   "model.language_model.layers.0.mlp.gate_proj":{{"quant_algo":"NVFP4","group_size":16}},
   "model.language_model.layers.0.mlp.up_proj":{{"quant_algo":"NVFP4","group_size":16}},
   "model.language_model.layers.0.mlp.down_proj":{{"quant_algo":"NVFP4","group_size":16}},
   "model.language_model.layers.1.self_attn.q_proj":{{"quant_algo":"FP8"}},
   "model.language_model.layers.1.self_attn.k_proj":{{"quant_algo":"FP8"}},
   "model.language_model.layers.1.self_attn.v_proj":{{"quant_algo":"FP8"}},
   "model.language_model.layers.1.self_attn.o_proj":{{"quant_algo":"FP8"}},
   "model.language_model.layers.1.mlp.gate_proj":{{"quant_algo":"NVFP4","group_size":16}},
   "model.language_model.layers.1.mlp.up_proj":{{"quant_algo":"NVFP4","group_size":16}},
   "model.language_model.layers.1.mlp.down_proj":{{"quant_algo":"NVFP4","group_size":16}}}}}},
 {}}}"#,
            text_config()
        );
        let g = geometry();
        let k = kinds(&text, &g).unwrap();
        assert!(k.modelopt);
        assert_eq!(k.head, Kind::Nvfp4);
        assert_eq!(k.of(0, Slot::Qkv), Kind::Fp8);
        assert_eq!(k.of(0, Slot::A), Kind::Bf16);
        assert_eq!(k.of(0, Slot::B), Kind::Bf16);
        assert_eq!(k.of(0, Slot::Down), Kind::Nvfp4);
        assert_eq!(k.of(1, Slot::O), Kind::Fp8);
        assert_eq!(k.of(1, Slot::Qkv), Kind::Affine); // not this layer's mixer
        assert_eq!(g.bits.embed, 16); // bf16 rows: learning refuses them
        // a recipe the lane does not serve here (block FP8) is refused by name,
        // as is a quantized embedding
        let pb = text.replace(
            "layers.0.linear_attn.out_proj\":{\"quant_algo\":\"FP8\"}",
            "layers.0.linear_attn.out_proj\":{\"quant_algo\":\"FP8_PB_WO\",\"weight_block_size\":[128,128]}",
        );
        assert_eq!(
            kinds(&pb, &g),
            Err(crate::Error::UnsupportedQwenQuantization)
        );
        assert_eq!(packed_bytes(500, 5120, Kind::Nvfp4), 512 * 5120 / 2 + 512 * 5120 / 16);
        assert_eq!(raw_bytes(48, 5120, Kind::Bf16), 48 * 5120 * 2);
    }

    /// Mirrors `cuda_modelopt.zig:473  test "kinds from a single-format NVFP4 config (Inferact's): NVFP4 but its ignore list, W4A16 recipes weight-only"`.
    #[test]
    fn kinds_from_single_format_nvfp4_and_w4a16_recipes() {
        let head = r#"{"model_type":"qwen3_5","tie_word_embeddings":false,
 "quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4","config_groups":{"group_0":
   {"weights":{"num_bits":4,"type":"float","group_size":16},"targets":["Linear"]}},
   "ignore":["lm_head","model.language_model.embed_tokens","model.language_model.layers.0.linear_attn.in_proj_qkv",
     "model.language_model.layers.0.linear_attn.in_proj_a","model.language_model.layers.0.linear_attn.in_proj_b","mtp*"]},"#;
        let text = format!("{head}{}}}", text_config());
        let g = geometry();
        let k = kinds(&text, &g).unwrap();
        assert_eq!(k.head, Kind::Bf16);
        assert_eq!(k.of(0, Slot::Qkv), Kind::Bf16);
        assert_eq!(k.of(0, Slot::Z), Kind::Nvfp4); // not in the list
        assert_eq!(k.of(0, Slot::Out), Kind::Nvfp4);
        assert_eq!(k.of(1, Slot::Q), Kind::Nvfp4);
        assert_eq!(k.of(1, Slot::Down), Kind::Nvfp4);
        // an embedding the list leaves out would be NVFP4 rows: refused
        let quantized_rows = text.replace("\"model.language_model.embed_tokens\",", "");
        assert_eq!(
            kinds(&quantized_rows, &g),
            Err(crate::Error::UnsupportedQwenQuantization)
        );
        let w16 = format!(
            r#"{{"model_type":"qwen3_5","tie_word_embeddings":false,
 "quantization_config":{{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{{
   "model.language_model.layers.0.mlp.down_proj":{{"quant_algo":"W4A16_NVFP4","group_size":16}},
   "model.language_model.layers.0.linear_attn.out_proj":{{"quant_algo":"FP8"}}}}}},
 {}}}"#,
            text_config()
        );
        let h = geometry();
        let k = kinds(&w16, &h).unwrap();
        assert_eq!(k.of(0, Slot::Down), Kind::Nvfp4W16);
        assert_eq!(k.head, Kind::Bf16);
    }

    /// Mirrors `cuda_modelopt.zig:512  test "a row's FP8 scale fills its column of every 64-input tile, padding rows one"`.
    #[test]
    fn a_rows_fp8_scale_fills_its_column_of_every_64_input_tile_padding_rows_one() {
        let n = 130;
        let k = 128;
        let mut rows = [0u16; 130];
        for (i, r) in rows.iter_mut().enumerate() {
            *r = (0x3f80u16).wrapping_add(i as u16);
        }
        let mut out = [0f32; 256 * 2];
        row_scales(&mut out, &rows, n, k);
        let bf = |h: u16| f32::from_bits(u32::from(h) << 16);
        assert_eq!(bf(rows[5]), out[64 + 5]); // tile 0, group 1, row 5
        assert_eq!(bf(rows[129]), out[4 * 64 + 1]); // tile 2: rows 128..
        assert_eq!(1.0f32, out[5 * 64 + 2]); // row 130: padding
    }

    /// Mirrors `cuda_modelopt.zig:529  test "ModelOpt's floor refuses pre-Ampere cards and admits non-cluster reductions"`.
    #[test]
    fn modelopts_floor_refuses_pre_ampere_cards_and_admits_non_cluster_reductions() {
        for c in [70u32, 75] {
            assert!(modelopt_refusal(c).is_some());
        }
        for c in [80u32, 86, 87, 89, 90, 100, 120, 121] {
            assert!(modelopt_refusal(c).is_none());
        }
        assert_eq!(
            modelopt_refusal(75).unwrap(),
            "FP8 and NVFP4 weights decode to bf16 for mma.sync: a ModelOpt checkpoint needs compute capability 8.0 or newer"
        );
    }

    /// Mirrors `cuda_modelopt.zig:535  test "NVFP4 admission detection covers W4A16 and compressed tensors only in the active geometry"`.
    #[test]
    fn nvfp4_admission_detection_covers_w4a16_and_compressed_tensors_only_in_active_geometry() {
        let mut g = Geometry::default();
        g.hidden = 512;
        g.intermediate = 1024;
        g.layers = 1;
        g.vocab = 256;
        g.k_heads = 1;
        g.v_heads = 1;
        g.q_heads = 1;
        g.kv_heads = 1;
        g.eps = 1e-6;
        g.tied = false;
        g.context = 128;
        g.kinds = Kinds {
            modelopt: true,
            head: Kind::Bf16,
            ..Kinds::default()
        };
        assert!(!has_nvfp4(&g)); // BF16 only
        g.kinds.head = Kind::Fp8;
        g.kinds.proj[0][Slot::Down as usize] = Kind::Fp8;
        assert!(!has_nvfp4(&g)); // FP8 only
        g.kinds.head = Kind::Nvfp4W16;
        g.heads = false;
        assert!(!has_nvfp4(&g)); // an inactive stage head is not owned
        g.heads = true;
        assert!(has_nvfp4(&g)); // W4A16_NVFP4 output head
        g.kinds.head = Kind::Bf16;
        g.heads = false;
        g.first = 1;
        g.layers = 1;
        g.kinds.proj[0][Slot::Down as usize] = Kind::Nvfp4;
        g.kinds.proj[1][Slot::Down as usize] = Kind::Fp8;
        assert!(!has_nvfp4(&g)); // layer zero is outside [first, first + layers)
        g.kinds.proj[1][Slot::Down as usize] = Kind::Nvfp4W16;
        assert!(has_nvfp4(&g));
        g.kinds.ct = true;
        g.kinds.proj[1][Slot::Down as usize] = Kind::Nvfp4;
        assert!(has_nvfp4(&g)); // compressed-tensors (including Unsloth) NVFP4
    }

    /// Mirrors `cuda_modelopt.zig:560  test "ModelOpt reserveParts admission uses the same QMMF workspace function as allocation"`.
    #[test]
    fn modelopt_reserve_parts_admission_uses_the_same_qmmf_workspace_function_as_allocation() {
        let mut g = Geometry::default();
        g.hidden = 5120;
        g.intermediate = 17408;
        g.layers = 1;
        g.vocab = 248320;
        g.k_heads = 16;
        g.v_heads = 48;
        g.q_heads = 24;
        g.kv_heads = 4;
        g.eps = 1e-6;
        g.tied = false;
        g.context = 4096;
        g.heads = false;
        g.kinds = Kinds {
            modelopt: true,
            ..Kinds::default()
        };
        g.kinds.proj[0][Slot::Down as usize] = Kind::Nvfp4;
        let expected_weight = tensorfold_cuda::nvfp4::weight(0, 0, 1.0, g.hidden, g.intermediate);
        let rows = MAX_ROWS.min(tensorfold_cuda::qmmf::FUSED_ROWS - 1);
        let plan = tensorfold_cuda::qmmf::plan_for(rows, expected_weight, false);
        let expected = tensorfold_cuda::qmmf_part_bytes::required(
            rows,
            expected_weight.n as usize,
            plan.sk,
            plan.reduce,
        );
        assert_eq!(expected, reserve_parts_bytes(&g, false));
        assert!(reserve_parts_bytes(&g, false) > 0);
        assert_eq!(0, reserve_parts_bytes(&g, true));
    }

    /// Mirrors `cuda_modelopt.zig:572  test "compressed-tensors index detects Unsloth NVFP4 rows while BF16 and FP8 exports stay on device"`.
    #[test]
    fn compressed_tensors_index_detects_unsloth_nvfp4_rows_while_bf16_and_fp8_stay_on_device() {
        let mut g = Geometry::default();
        g.hidden = 512;
        g.intermediate = 1024;
        g.layers = 1;
        g.vocab = 256;
        g.k_heads = 1;
        g.v_heads = 1;
        g.q_heads = 1;
        g.kv_heads = 1;
        g.eps = 1e-6;
        g.tied = false;
        g.context = 128;
        let nvfp4_index = r#"{"weight_map":{"model.language_model.embed_tokens.weight":"model.safetensors","lm_head.weight_packed":"model.safetensors","model.language_model.layers.0.mlp.down_proj.weight_packed":"model.safetensors"}}"#;
        g.kinds = ct_kinds_bytes(nvfp4_index.as_bytes(), &g).unwrap();
        assert!(g.kinds.ct && has_nvfp4(&g));

        let fp8_index = r#"{"weight_map":{"model.language_model.embed_tokens.weight":"model.safetensors","lm_head.weight_scale":"model.safetensors","model.language_model.layers.0.mlp.down_proj.weight_scale":"model.safetensors"}}"#;
        g.kinds = ct_kinds_bytes(fp8_index.as_bytes(), &g).unwrap();
        assert!(g.kinds.ct && !has_nvfp4(&g));

        let bf16_index = r#"{"weight_map":{"model.language_model.embed_tokens.weight":"model.safetensors","lm_head.weight":"model.safetensors","model.language_model.layers.0.mlp.down_proj.weight":"model.safetensors"}}"#;
        g.kinds = ct_kinds_bytes(bf16_index.as_bytes(), &g).unwrap();
        assert!(g.kinds.ct && !has_nvfp4(&g));
    }
}

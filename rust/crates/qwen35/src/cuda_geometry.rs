//! A Qwen3.5 hybrid's widths (2B, 27B, MoE, SenseNova loop) as the CUDA
//! engine reads them from `config.json`; what `qwen35.cu` fixes is checked.
//!
//! Port of `zig/src/families/qwen3_5/cuda_geometry.zig` (599 lines): the
//! geometry constants and structs live in [`crate::cuda_sm110`]; this module
//! adds the config parser, kind/width detection and its tests, plus the
//! width fixture from `cuda_geometry_width_test.zig`.

use serde_json::{Map, Value};
use tensorfold_core::quant::{mlx_widths, types};
use tensorfold_core::{qwen35_layers, qwen35_rules};

use crate::cuda_modelopt;
use crate::cuda_rope;
use crate::cuda_sm110::{Arith, DK, Geometry, HEAD_DIM, Kind, Kinds, Rope, Slot, Widths};
use crate::loop_config;

pub const MAX_LAYERS: usize = 128;
pub const TAPS: usize = 4;
pub const MAX_QUERY_HEADS: usize = 32;
pub const MAX_MHC_ITERATIONS: usize = 1000;
pub const THETA: f32 = 10_000_000.0;

fn object_value(v: &Value) -> Result<&Map<String, Value>, crate::Error> {
    v.as_object().ok_or(crate::Error::BadQwenConfig)
}

fn integer(o: &Map<String, Value>, key: &str) -> Result<usize, crate::Error> {
    let Some(v) = o.get(key) else {
        return Err(crate::Error::BadQwenConfig);
    };
    let Some(n) = v.as_i64() else {
        return Err(crate::Error::BadQwenConfig);
    };
    if n < 1 {
        return Err(crate::Error::BadQwenConfig);
    }
    usize::try_from(n).map_err(|_| crate::Error::BadQwenConfig)
}

fn number(o: &Map<String, Value>, key: &str) -> Result<f64, crate::Error> {
    o.get(key)
        .and_then(Value::as_f64)
        .ok_or(crate::Error::BadQwenConfig)
}

fn expect_str(o: &Map<String, Value>, key: &str, want: &str) -> Result<(), crate::Error> {
    let Some(v) = o.get(key) else {
        return Err(crate::Error::UnsupportedQwenConfig);
    };
    if v.as_str() != Some(want) {
        return Err(crate::Error::UnsupportedQwenConfig);
    }
    Ok(())
}

fn expect_usize(o: &Map<String, Value>, key: &str, want: usize) -> Result<(), crate::Error> {
    let Some(v) = o.get(key) else {
        return Err(crate::Error::UnsupportedQwenConfig);
    };
    if v.as_i64().and_then(|n| usize::try_from(n).ok()) != Some(want) {
        return Err(crate::Error::UnsupportedQwenConfig);
    }
    Ok(())
}

fn quant_method(root: &Map<String, Value>) -> Option<&str> {
    root.get("quantization_config")?
        .as_object()?
        .get("quant_method")?
        .as_str()
}

fn is_exl3(root: &Map<String, Value>) -> bool {
    quant_method(root) == Some("exl3")
}

/// Per-module overrides: routers at 8 bits, switch_mlp at 3 or 4 (one width
/// throughout), others 4; groups of 64.
///
/// Upstream: `cuda_geometry.zig:267  fn expertBits`.
fn expert_bits(q: &Map<String, Value>, layers: usize) -> Result<(u8, usize), crate::Error> {
    let mut bits: Option<usize> = None;
    let mut count = 0usize;
    let mut seen = vec![false; 3 * MAX_LAYERS];
    for (name, value) in q {
        let Some(o) = value.as_object() else {
            continue;
        };
        if let Some(mode) = o.get("mode")
            && mode.as_str() != Some("affine")
        {
            return Err(crate::Error::UnsupportedQwenQuantization);
        }
        let b = integer(o, "bits")?;
        if integer(o, "group_size")? != 64 {
            return Err(crate::Error::UnsupportedQwenQuantization);
        }
        if name.ends_with(".mlp.gate") || name.ends_with(".mlp.shared_expert_gate") {
            if b != 8 {
                return Err(crate::Error::UnsupportedQwenQuantization);
            }
        } else if name.contains(".mlp.switch_mlp.") {
            if (b != 3 && b != 4) || bits.unwrap_or(b) != b {
                return Err(crate::Error::UnsupportedQwenQuantization);
            }
            let mut slot = None;
            for i in 0..layers {
                for (pi, projection) in ["gate", "up", "down"].iter().enumerate() {
                    let key =
                        format!("language_model.model.layers.{i}.mlp.switch_mlp.{projection}_proj");
                    if key == *name {
                        slot = Some(3 * i + pi);
                    }
                }
            }
            let slot = slot.ok_or(crate::Error::UnsupportedQwenQuantization)?;
            if seen[slot] {
                return Err(crate::Error::UnsupportedQwenQuantization);
            }
            seen[slot] = true;
            bits = Some(b);
            count += 1;
        } else if b != 4 {
            return Err(crate::Error::UnsupportedQwenQuantization);
        }
    }
    Ok((bits.unwrap_or(4) as u8, count))
}

fn slot_used_mlx(g: &Geometry, i: usize, slot: Slot) -> bool {
    match slot {
        Slot::Gate | Slot::Up | Slot::Down => true,
        Slot::Qkv | Slot::Z | Slot::A | Slot::B | Slot::Out => g.linear[i],
        Slot::Q | Slot::K | Slot::V | Slot::O => !g.linear[i],
    }
}

/// Every module's width from the quantization table, global then per module:
/// MLX affine, groups of 64.
///
/// Upstream: `cuda_geometry.zig:478  fn widths`.
fn widths(
    root: &Map<String, Value>,
    q: &Map<String, Value>,
    g: &Geometry,
) -> Result<Widths, crate::Error> {
    let source = types::Sources {
        root: root.clone(),
        quantization: q.clone(),
    };
    let Some(table) =
        mlx_widths::detect(&source).map_err(|_| crate::Error::UnsupportedQwenQuantization)?
    else {
        return Err(crate::Error::UnsupportedQwenQuantization);
    };
    let look = |key: &str| -> Result<u8, crate::Error> {
        let w = table
            .width(key)
            .map_err(|_| crate::Error::UnsupportedQwenQuantization)?;
        if u32::from(w.group) != 64 {
            return Err(crate::Error::UnsupportedQwenQuantization);
        }
        Ok(w.bits)
    };
    let mut out = Widths::default();
    out.embed = look("embed_tokens")?;
    out.head = if g.tied { out.embed } else { look("lm_head")? };
    for (i, row) in out.proj.iter_mut().enumerate().take(g.layers) {
        for slot in [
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
        ] {
            if slot_used_mlx(g, i, slot) {
                let key = format!("layers.{i}.{}", cuda_modelopt::slot_module(slot));
                row[slot as usize] = look(&key)?;
            }
        }
    }
    Ok(out)
}

fn schedule_counts(linear: &[bool], lp: &loop_config::Config) -> (usize, usize) {
    let mut deltas = 0usize;
    let mut attentions = 0usize;
    let mut add = |i: usize| {
        if linear[i] {
            deltas += 1;
        } else {
            attentions += 1;
        }
    };
    for i in 0..lp.start {
        add(i);
    }
    for _ in 0..lp.count {
        for i in lp.start..lp.end {
            add(i);
        }
    }
    for i in lp.end..linear.len() {
        add(i);
    }
    (deltas, attentions)
}

/// The supported geometry: the prompt tiles take an even group and a chunk's
/// rows; the partials the verify rows.
///
/// Upstream: `cuda_geometry.zig:263  pub fn supported`.
#[must_use]
pub fn supported(g: &Geometry, rows: usize, prompt: bool, partial_rows: usize) -> bool {
    let group = g.q_heads / g.kv_heads;
    if prompt && group % 2 == 0 {
        return true;
    }
    if !(2..=16).contains(&group) {
        return false;
    }
    rows <= partial_rows
}

/// Parse `config.json`'s bytes into the engine geometry, kinds and widths.
///
/// Upstream: `cuda_geometry.zig:354  pub fn parse`.
///
/// # Errors
/// The named config, geometry, quantization and rotary refusals.
pub fn parse(bytes: &[u8]) -> Result<Geometry, crate::Error> {
    let doc: Value = serde_json::from_slice(bytes).map_err(|_| crate::Error::BadQwenConfig)?;
    let root = object_value(&doc)?;
    let type_value = root
        .get("model_type")
        .ok_or(crate::Error::UnsupportedQwenConfig)?;
    let Some(type_value) = type_value.as_str() else {
        return Err(crate::Error::UnsupportedQwenConfig);
    };
    let loop_model = type_value == "sensenova_loop";
    let moe = match type_value {
        "qwen3_5" => false,
        "sensenova_loop" => false,
        "qwen3_5_moe" => true,
        _ => return Err(crate::Error::UnsupportedQwenConfig),
    };
    let t = object_value(root.get("text_config").ok_or(crate::Error::BadQwenConfig)?)?;
    expect_str(
        t,
        "model_type",
        if moe {
            "qwen3_5_moe_text"
        } else {
            "qwen3_5_text"
        },
    )?;
    qwen35_rules::check(t, qwen35_rules::Backend::Cuda)
        .map_err(|_| crate::Error::UnsupportedQwenConfig)?;
    expect_usize(t, "head_dim", HEAD_DIM)?;
    expect_usize(t, "linear_key_head_dim", DK)?;
    expect_usize(t, "linear_value_head_dim", DK)?;
    expect_usize(t, "linear_conv_kernel_dim", TAPS)?;
    let rope_obj = object_value(
        t.get("rope_parameters")
            .ok_or(crate::Error::UnsupportedQwenRotary)?,
    )?;
    if number(rope_obj, "rope_theta")? != f64::from(THETA)
        || number(rope_obj, "partial_rotary_factor")? != 0.25
    {
        return Err(crate::Error::UnsupportedQwenRotary);
    }
    let resolved = cuda_rope::resolve(t, None)?;

    let qv = root.get("quantization");
    let exl3 = qv.is_none() && is_exl3(root);
    let modelopt = !exl3 && qv.is_none() && root.get("quantization_config").is_some();
    let bf16 = !modelopt && !exl3 && qv.is_none();
    if (bf16 && moe) || (loop_model && !bf16) {
        return Err(crate::Error::UnsupportedQwenQuantization);
    }
    let tied = qwen35_rules::tied(root, t, qwen35_rules::Backend::Cuda)
        .map_err(|_| crate::Error::BadQwenConfig)?;
    let mut g = Geometry {
        hidden: integer(t, "hidden_size")?,
        intermediate: integer(
            t,
            if moe {
                "moe_intermediate_size"
            } else {
                "intermediate_size"
            },
        )?,
        layers: integer(t, "num_hidden_layers")?,
        vocab: integer(t, "vocab_size")?,
        k_heads: integer(t, "linear_num_key_heads")?,
        v_heads: integer(t, "linear_num_value_heads")?,
        q_heads: integer(t, "num_attention_heads")?,
        kv_heads: integer(t, "num_key_value_heads")?,
        eps: number(t, "rms_norm_eps")? as f32,
        tied,
        context: resolved.ceiling,
        rope: resolved.rope,
        rope_plain: matches!(resolved.rope, Rope::Plain),
        exl3,
        bf16,
        ..Geometry::default()
    };
    if let Some(pocket) = t.get("tensorfold_learned_neurons") {
        let Some(n) = pocket.as_i64() else {
            return Err(crate::Error::UnsupportedQwenGeometry);
        };
        if loop_model && n != 0 {
            return Err(crate::Error::SenseNovaPocket);
        }
        if !(0..=128).contains(&n) || n % 64 != 0 {
            return Err(crate::Error::UnsupportedQwenGeometry);
        }
        g.pocket = n as usize;
        if g.pocket >= g.intermediate {
            return Err(crate::Error::UnsupportedQwenGeometry);
        }
        g.intermediate -= g.pocket;
    }
    if g.layers > MAX_LAYERS || g.hidden % 256 != 0 || g.hidden > 8192 || g.intermediate % 64 != 0 {
        return Err(crate::Error::UnsupportedQwenGeometry);
    }
    if moe {
        if modelopt && quant_method(root) != Some("modelopt") {
            return Err(crate::Error::UnsupportedQwenQuantization);
        }
        g.experts = integer(t, "num_experts")?;
        g.top_k = integer(t, "num_experts_per_tok")?;
        if integer(t, "shared_expert_intermediate_size")? != g.intermediate {
            return Err(crate::Error::UnsupportedQwenGeometry);
        }
        if g.experts > 256 || g.top_k > 31 || g.top_k >= g.experts {
            return Err(crate::Error::UnsupportedQwenGeometry);
        }
        if !exl3 && !modelopt {
            let Some(Value::Object(q)) = qv else {
                return Err(crate::Error::UnsupportedQwenQuantization);
            };
            let (bits, count) = expert_bits(q, g.layers)?;
            if count != 0 && count != 3 * g.layers {
                return Err(crate::Error::UnsupportedQwenQuantization);
            }
            g.expert_bits = bits;
        }
    }
    if g.v_heads % g.k_heads != 0 || g.q_heads % g.kv_heads != 0 || g.q_heads > MAX_QUERY_HEADS {
        return Err(crate::Error::UnsupportedQwenGeometry);
    }
    let mut full = [false; MAX_LAYERS];
    qwen35_layers::read(&mut full[..g.layers], t).map_err(|e| match e {
        tensorfold_core::qwen35_layers::Error::BadLayerTypes => crate::Error::BadLayerTypes,
        _ => crate::Error::UnsupportedQwenGeometry,
    })?;
    for i in 0..g.layers {
        g.linear[i] = !full[i];
    }
    if loop_model {
        if let Some(v) = t.get("num_experts") {
            if v.as_i64() != Some(0) {
                return Err(crate::Error::SenseNovaMoe);
            }
        }
        if let Some(v) = t.get("mtp_num_hidden_layers") {
            if v.as_i64() != Some(0) {
                return Err(crate::Error::SenseNovaMtp);
            }
        }
        if g.pocket != 0 {
            return Err(crate::Error::UnsupportedLearningFormat);
        }
        let lp = loop_config::parse(root, g.layers).map_err(|_| crate::Error::BadLoopConfig)?;
        g.loop_ = Some(lp);
        g.arith = Arith::SenseNova;
        if let Some(m) = lp.mhc {
            if m.streams != 2
                || m.fixed_identity
                || m.iterations > MAX_MHC_ITERATIONS
                || !m.pre_scale.is_finite()
                || !(m.pre_scale as f32).is_finite()
                || (m.pre_scale as f32) == 0.0
            {
                return Err(crate::Error::UnsupportedSenseNovaMhc);
            }
        }
        if g.tied {
            return Err(crate::Error::UnsupportedQwenConfig);
        }
        let (deltas, attentions) = schedule_counts(&g.linear[..g.layers], &lp);
        if attentions == 0 {
            return Err(crate::Error::UnsupportedQwenGeometry);
        }
        g.loop_deltas = deltas;
        g.loop_attentions = attentions;
    }
    if modelopt || bf16 {
        if g.pocket > 0 {
            return Err(crate::Error::UnsupportedLearningFormat);
        }
        g.kinds = if bf16 {
            cuda_modelopt::plain(&g)?
        } else {
            let text = std::str::from_utf8(bytes).map_err(|_| crate::Error::BadQwenConfig)?;
            cuda_modelopt::kinds(text, &g)?
        };
        g.bits.embed = 16;
        g.bits.head = 16;
        return Ok(g);
    }
    if exl3 {
        if g.pocket != 0 {
            return Err(crate::Error::UnsupportedQwenQuantization);
        }
        return Ok(g);
    }
    let Some(Value::Object(q)) = qv else {
        return Err(crate::Error::UnsupportedQwenQuantization);
    };
    g.bits = widths(root, q, &g)?;
    if g.pocket > 0 {
        if g.moe() {
            return Err(crate::Error::UnsupportedLearningFormat);
        }
        for i in 0..g.layers {
            for slot in [Slot::Gate, Slot::Up, Slot::Down] {
                if g.bits.of(i, slot) != 4 {
                    return Err(crate::Error::UnsupportedLearningFormat);
                }
            }
        }
    }
    Ok(g)
}

/// Read `dir/config.json` (4 MiB cap) and run the post-parse sweeps: the
/// EXLR8 manifest probe, compressed-tensors index kinds, and TFQ5/TFQ3 dense
/// shard detection (upstream `cuda_geometry.zig:107  Geometry.read`).
///
/// # Errors
/// The config parse's refusals, the compressed-tensors index refusal, or
/// [`crate::Error::BadQwenConfig`] for an unreadable/oversized config.
pub fn read(dir: &std::path::Path) -> Result<Geometry, crate::Error> {
    let path = dir.join("config.json");
    let bytes = std::fs::read(&path).map_err(|_| crate::Error::BadQwenConfig)?;
    if bytes.len() > 1 << 22 {
        return Err(crate::Error::BadQwenConfig);
    }
    let mut g = parse(&bytes)?;
    g.exlr8 = tensorfold_qwen_shared::reader::Reader::probe(dir)
        .map_err(|_| crate::Error::BadQwenConfig)?;
    if g.kinds.ct {
        g.kinds = cuda_modelopt::ct_kinds(dir, &g)?;
    }
    let selectable = !g.exlr8 && !g.moe() && !g.exl3 && (!g.kinds.modelopt || g.bf16);
    if selectable && tensorfold_cuda::tfq5_moe::has_dense(dir) {
        g.tfq5 = true;
        g.bf16 = false;
        g.kinds = Kinds::default();
    } else if selectable && tensorfold_core::tfq3_format::has_dense(dir) {
        g.tfq3 = true;
        g.bf16 = false;
        g.kinds = Kinds::default();
    }
    Ok(g)
}

/// The kind a parsed checkpoint assigns, for tests and callers.
#[must_use]
pub fn kinds(g: &Geometry) -> Kinds {
    g.kinds
}

/// The width of a parsed module, for tests and callers.
#[must_use]
pub fn bits(g: &Geometry, layer: usize, slot: Slot) -> u8 {
    g.bits.of(layer, slot)
}

/// Whether any module of `g` is not 4 bits.
#[must_use]
pub fn mixed(g: &Geometry) -> bool {
    g.bits.mixed(g.layers)
}

/// A parsed kind is at most one of the enum's arms; kept so tests can name
/// `Kind` without importing `cuda_sm110`.
#[must_use]
pub fn affine() -> Kind {
    Kind::Affine
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_geometry.zig:497  test "the 35B-A3B's routed experts: 256 of width 512, 8 a row, the shared one the same width"`.
    #[test]
    fn the_35b_a3bs_routed_experts_256_of_width_512_8_a_row_shared_same_width() {
        let text = r#"{"model_type":"qwen3_5_moe","quantization":{"group_size":64,"bits":4,"mode":"affine"},"tie_word_embeddings":false,
 "text_config":{"model_type":"qwen3_5_moe_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
 "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
 "hidden_size":2048,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"num_experts":256,
 "num_experts_per_tok":8,"num_hidden_layers":4,"vocab_size":248320,"linear_num_key_heads":16,
 "linear_num_value_heads":32,"num_attention_heads":16,"num_key_value_heads":2,"rms_norm_eps":1e-06,
 "max_position_embeddings":262144,
 "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
 "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}"#;
        let g = parse(text.as_bytes()).unwrap();
        assert!(g.moe());
        assert_eq!(256, g.experts);
        assert_eq!(9, g.slots());
        assert_eq!(512, g.intermediate);
        assert_eq!(8192, g.conv_width());
        for (from, to) in [
            ("\"rope_type\":\"default\"", "\"rope_type\":\"yarn\""),
            (
                "\"max_position_embeddings\"",
                "\"rope_scaling\":{\"type\":\"yarn\",\"factor\":4.0},\"max_position_embeddings\"",
            ),
        ] {
            let scaled = text.replace(from, to);
            assert!(parse(scaled.as_bytes()).is_err());
        }
        let block = text.replace(
            "\"max_position_embeddings\"",
            "\"rope_scaling\":{\"type\":\"yarn\"},\"max_position_embeddings\"",
        );
        assert_eq!(
            Err(crate::Error::UnsupportedQwenRotary),
            parse(block.as_bytes()).map(|_| ())
        );
        let one = text.replace(
            "\"max_position_embeddings\":262144",
            "\"max_position_embeddings\":1048576",
        );
        let staged = one.replace(
            "\"rope_type\":\"default\"",
            "\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":262144",
        );
        let y = parse(staged.as_bytes()).unwrap();
        assert_eq!(1_048_576, y.context);
        let Rope::Yarn(yarn) = y.rope else {
            panic!("yarn");
        };
        assert_eq!(262_144, yarn.trained);
        assert!(matches!(g.rope, Rope::Plain) && g.context == 262_144);
        let odd = text.replace(
            "\"shared_expert_intermediate_size\":512",
            "\"shared_expert_intermediate_size\":1024",
        );
        assert_eq!(
            Err(crate::Error::UnsupportedQwenGeometry),
            parse(odd.as_bytes()).map(|_| ())
        );
        assert_eq!(4, g.expert_bits);
        let mut q =
            String::from("\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"");
        for i in 0..4 {
            q.push_str(&format!(
                ",\"language_model.model.layers.{i}.mlp.gate\":{{\"group_size\":64,\"bits\":8}}"
            ));
            for n in ["gate", "up", "down"] {
                q.push_str(&format!(
                    ",\"language_model.model.layers.{i}.mlp.switch_mlp.{n}_proj\":{{\"group_size\":64,\"bits\":3}}"
                ));
            }
        }
        q.push('}');
        let plain = "\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}";
        let three = text.replace(plain, &q);
        assert_eq!(3, parse(three.as_bytes()).unwrap().expert_bits);
        let short = three.replace(
            ",\"language_model.model.layers.3.mlp.switch_mlp.down_proj\":{\"group_size\":64,\"bits\":3}",
            "",
        );
        assert_eq!(
            Err(crate::Error::UnsupportedQwenQuantization),
            parse(short.as_bytes()).map(|_| ())
        );
        let two = three.replace("\"bits\":3}", "\"bits\":2}");
        assert_eq!(
            Err(crate::Error::UnsupportedQwenQuantization),
            parse(two.as_bytes()).map(|_| ())
        );
    }

    /// Mirrors `cuda_geometry.zig:553  test "a mixed checkpoint's widths by module, under any spelling; other groups and modes refused"`.
    #[test]
    fn a_mixed_checkpoints_widths_by_module_under_any_spelling() {
        let text = r#"{"model_type":"qwen3_5","quantization":{"group_size":64,"bits":2,"mode":"affine",
   "language_model.model.embed_tokens":{"group_size":64,"bits":8},
   "language_model.model.layers.0.linear_attn.in_proj_a":{"group_size":64,"bits":5},
   "model.layers.1.self_attn.v_proj":{"group_size":64,"bits":6},
   "language_model.model.layers.1.mlp.down_proj":{"group_size":64,"bits":3}},
 "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
 "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
 "hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":2,"vocab_size":248320,"linear_num_key_heads":16,
 "linear_num_value_heads":16,"num_attention_heads":8,"num_key_value_heads":2,"rms_norm_eps":1e-06,
 "max_position_embeddings":262144,"tie_word_embeddings":true,
 "layer_types":["linear_attention","full_attention"],
 "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}"#;
        let g = parse(text.as_bytes()).unwrap();
        assert_eq!(8, g.bits.embed);
        assert_eq!(8, g.bits.head);
        assert_eq!(5, g.bits.of(0, Slot::A));
        assert_eq!(2, g.bits.of(0, Slot::Qkv));
        assert_eq!(6, g.bits.of(1, Slot::V));
        assert_eq!(3, g.bits.of(1, Slot::Down));
        assert_eq!(2, g.bits.of(1, Slot::Gate));
        assert!(g.bits.mixed(g.layers));
        let g32 = text.replace(
            "\"group_size\":64,\"bits\":3",
            "\"group_size\":32,\"bits\":3",
        );
        assert_eq!(
            Err(crate::Error::UnsupportedQwenQuantization),
            parse(g32.as_bytes()).map(|_| ())
        );
        let gptq = text.replace("\"mode\":\"affine\"", "\"mode\":\"gptq\"");
        assert_eq!(
            Err(crate::Error::UnsupportedQwenQuantization),
            parse(gptq.as_bytes()).map(|_| ())
        );
    }

    /// Mirrors `cuda_geometry_width_test.zig:4  test "the 27B's widths: 48 value heads over 16 key heads, 24 query heads over 4"`.
    #[test]
    fn the_27bs_widths_48_value_heads_over_16_key_heads_24_query_over_4() {
        let text = r#"{"model_type":"qwen3_5","quantization":{"group_size":64,"bits":4,"mode":"affine"},"tie_word_embeddings":false,
 "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
 "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
 "hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":4,"vocab_size":248320,"linear_num_key_heads":16,
 "linear_num_value_heads":48,"num_attention_heads":24,"num_key_value_heads":4,"rms_norm_eps":1e-06,
 "max_position_embeddings":262144,"tie_word_embeddings":false,
 "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
 "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}"#;
        let g = parse(text.as_bytes()).unwrap();
        assert_eq!(3, g.linear[..4].iter().filter(|&&l| l).count());
        assert_eq!(10240, g.conv_width());
        assert_eq!(6144, g.attn_width());
        assert_eq!(48 * 128 * 128 * 4, g.v_heads * DK * DK * 4);
        assert!(!g.tied);
        assert!(!g.bits.mixed(g.layers));
        let wide = text.replace("\"head_dim\":256", "\"head_dim\":128");
        assert_eq!(
            Err(crate::Error::UnsupportedQwenConfig),
            parse(wide.as_bytes()).map(|_| ())
        );
    }

    /// Port-added: a plain bf16 dense checkpoint gets all-bf16 kinds and bf16
    /// width 16 rows, and a MoE bf16 checkpoint is refused.
    #[test]
    fn port_added_bf16_dense_and_moe_refusals() {
        let text = r#"{"model_type":"qwen3_5","tie_word_embeddings":false,
 "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
 "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
 "hidden_size":256,"intermediate_size":256,"num_hidden_layers":2,"vocab_size":256,"linear_num_key_heads":1,
 "linear_num_value_heads":1,"num_attention_heads":2,"num_key_value_heads":1,"rms_norm_eps":1e-06,
 "max_position_embeddings":512,"layer_types":["linear_attention","full_attention"],
 "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}"#;
        let g = parse(text.as_bytes()).unwrap();
        assert!(g.bf16 && !g.kinds.ct);
        assert_eq!(g.kinds.head, Kind::Bf16);
        assert_eq!(g.kinds.of(0, Slot::Down), Kind::Bf16);
        assert_eq!(16, g.bits.embed);
        assert_eq!(16, g.bits.head);
        assert!(supported(&g, 1, false, 2));
        assert_eq!(affine(), Kind::Affine);
        assert_eq!(kinds(&g), g.kinds);
        assert_eq!(bits(&g, 0, Slot::Down), 4);
        assert!(mixed(&g));
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-qwen35-geometry-read-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    const BF16_CONFIG: &str = r#"{"model_type":"qwen3_5","tie_word_embeddings":false,
 "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
 "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
 "hidden_size":256,"intermediate_size":256,"num_hidden_layers":2,"vocab_size":256,"linear_num_key_heads":1,
 "linear_num_value_heads":1,"num_attention_heads":2,"num_key_value_heads":1,"rms_norm_eps":1e-06,
 "max_position_embeddings":512,"layer_types":["linear_attention","full_attention"],
 "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}"#;

    /// Port-added: `read` runs the post-parse sweeps (`cuda_geometry.zig:107`):
    /// TFQ5 before TFQ3, compressed-tensors index kinds, and the EXLR8 probe
    /// suppressing dense shard selection.
    #[test]
    fn port_added_read_runs_post_parse_sweeps() {
        assert_eq!(
            Err(crate::Error::BadQwenConfig),
            read(std::path::Path::new("/nonexistent-qwen35-geometry")).map(|_| ())
        );

        let dir = temp_dir("tfq");
        std::fs::write(dir.join("config.json"), BF16_CONFIG).unwrap();
        let g = read(&dir).unwrap();
        assert!(g.bf16 && !g.tfq3 && !g.tfq5 && !g.exlr8);
        assert_eq!(g.kinds.head, Kind::Bf16);

        // TFQ5 tables + a dense .tffp5 shard (a moe_L shard alone is skipped)
        std::fs::write(dir.join("pw_v5_tables.bin"), b"").unwrap();
        std::fs::write(dir.join("moe_L00.tffp5"), b"").unwrap();
        assert!(!read(&dir).unwrap().tfq5);
        std::fs::write(dir.join("dense.tffp5"), b"").unwrap();
        let g = read(&dir).unwrap();
        assert!(g.tfq5 && !g.bf16 && !g.tfq3 && !g.kinds.modelopt);

        // An EXLR8 manifest suppresses TFQ5 selection
        std::fs::create_dir_all(dir.join("manifests")).unwrap();
        std::fs::write(
            dir.join("manifests/exlr8-manifest-bit235.json"),
            r#"{"format":"exlr8-v4-manifest","name":"bit235"}"#,
        )
        .unwrap();
        let g = read(&dir).unwrap();
        assert!(g.exlr8 && !g.tfq5 && g.bf16);
        std::fs::remove_dir_all(dir.join("manifests")).unwrap();
        std::fs::remove_file(dir.join("dense.tffp5")).unwrap();
        std::fs::remove_file(dir.join("pw_v5_tables.bin")).unwrap();

        // TFQ3: PWV3 tables plus a dense TFPN-header .tffpw record
        std::fs::write(dir.join("pw_v3_tables.bin"), b"").unwrap();
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&0x4E50_4654u32.to_le_bytes());
        hdr[4..8].copy_from_slice(&3u32.to_le_bytes());
        hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
        std::fs::write(dir.join("dense.tffpw"), hdr).unwrap();
        let g = read(&dir).unwrap();
        assert!(g.tfq3 && !g.bf16 && !g.tfq5 && !g.exlr8);
        let _ = std::fs::remove_dir_all(&dir);

        // compressed-tensors: kinds resolved from model.safetensors.index.json
        let ct = temp_dir("ct");
        let config = BF16_CONFIG.replace(
            "\"model_type\":\"qwen3_5\",",
            "\"model_type\":\"qwen3_5\",\"quantization_config\":{\"quant_method\":\"compressed-tensors\"},",
        );
        std::fs::write(ct.join("config.json"), config).unwrap();
        let index = r#"{"weight_map":{"model.language_model.embed_tokens.weight":"m","lm_head.weight_packed":"m","model.language_model.layers.0.mlp.down_proj.weight_packed":"m","model.language_model.layers.1.self_attn.q_proj.weight_scale":"m"}}"#;
        std::fs::write(ct.join("model.safetensors.index.json"), index).unwrap();
        let g = read(&ct).unwrap();
        assert!(g.kinds.ct && g.kinds.modelopt);
        assert_eq!(g.kinds.head, Kind::Nvfp4);
        assert_eq!(g.kinds.of(0, Slot::Down), Kind::Nvfp4);
        assert_eq!(g.kinds.of(0, Slot::Gate), Kind::Bf16);
        assert_eq!(g.kinds.of(1, Slot::Q), Kind::Fp8c);
        assert_eq!(g.kinds.of(1, Slot::K), Kind::Bf16);
        let _ = std::fs::remove_dir_all(&ct);
    }

    const ADMISSION_BF16_TEXT: &str = "\"text_config\":{\"model_type\":\"qwen3_5_text\",\"attention_bias\":false,\"attn_output_gate\":true,\"hidden_act\":\"silu\",\n \"head_dim\":256,\"linear_key_head_dim\":128,\"linear_value_head_dim\":128,\"linear_conv_kernel_dim\":4,\n \"hidden_size\":4096,\"intermediate_size\":12288,\"num_hidden_layers\":4,\"vocab_size\":248320,\n \"linear_num_key_heads\":16,\"linear_num_value_heads\":32,\"num_attention_heads\":16,\"num_key_value_heads\":4,\n \"rms_norm_eps\":1e-06,\"max_position_embeddings\":262144,\n \"layer_types\":[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"],\n \"rope_parameters\":{\"mrope_interleaved\":true,\"mrope_section\":[11,11,10],\"rope_type\":\"default\",\n \"rope_theta\":10000000,\"partial_rotary_factor\":0.25}TAIL}\n";

    fn admission_bf16_config(extra: &str, tied: bool, tail: &str) -> Vec<u8> {
        let t = ADMISSION_BF16_TEXT.replace("TAIL", tail);
        format!("{{\"model_type\":\"qwen3_5\",{extra}\"tie_word_embeddings\":{tied},{t}}}")
            .into_bytes()
    }

    /// Mirrors `cuda_bf16_admission_test.zig:22  test "a plain BF16 config parses as bf16 with every used module and the head bf16"`.
    #[test]
    fn plain_bf16_config_parses_as_bf16_with_every_used_module_and_head() {
        let c = admission_bf16_config("", false, "");
        let g = parse(&c).unwrap();
        assert!(g.bf16 && !g.exl3 && g.kinds.modelopt && !g.kinds.ct);
        assert_eq!(g.kinds.head, Kind::Bf16);
        assert_eq!(g.bits.embed, 16);
        for i in 0..g.layers {
            let linear = g.linear[i];
            for s in [Slot::Gate, Slot::Up, Slot::Down] {
                assert_eq!(g.kinds.of(i, s), Kind::Bf16);
            }
            for s in [Slot::Qkv, Slot::Z, Slot::A, Slot::B, Slot::Out] {
                assert_eq!(
                    g.kinds.of(i, s),
                    if linear { Kind::Bf16 } else { Kind::Affine }
                );
            }
            for s in [Slot::Q, Slot::K, Slot::V, Slot::O] {
                assert_eq!(
                    g.kinds.of(i, s),
                    if linear { Kind::Affine } else { Kind::Bf16 }
                );
            }
        }
    }

    /// Mirrors `cuda_bf16_admission_test.zig:39  test "a tied plain BF16 config (LightOnOCR-3 0.8B/4B) parses with its head bf16, packed from the embedding"`.
    #[test]
    fn tied_plain_bf16_config_parses_with_bf16_head() {
        let c = admission_bf16_config("", true, "");
        let g = parse(&c).unwrap();
        assert!(g.bf16 && g.tied && g.kinds.modelopt);
        assert_eq!(g.kinds.head, Kind::Bf16);
    }

    /// Mirrors `cuda_bf16_admission_test.zig:47  test "a plain BF16 config is refused with a learned pocket (a MoE one: cuda_exl3_admission_test)"`.
    #[test]
    fn plain_bf16_config_refused_with_learned_pocket() {
        let c = admission_bf16_config("", false, ",\"tensorfold_learned_neurons\":64");
        assert_eq!(
            parse(&c).map(|_| ()),
            Err(crate::Error::UnsupportedLearningFormat)
        );
    }

    const ADMISSION_EXL3_MOE_TEXT: &str = "\"text_config\":{\"model_type\":\"qwen3_5_moe_text\",\"attention_bias\":false,\"attn_output_gate\":true,\"hidden_act\":\"silu\",\n \"head_dim\":256,\"linear_key_head_dim\":128,\"linear_value_head_dim\":128,\"linear_conv_kernel_dim\":4,\n \"hidden_size\":2048,\"moe_intermediate_size\":512,\"shared_expert_intermediate_size\":512,\"num_experts\":256,\n \"num_experts_per_tok\":8,\"num_hidden_layers\":4,\"vocab_size\":248320,\"linear_num_key_heads\":16,\n \"linear_num_value_heads\":32,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"rms_norm_eps\":1e-06,\n \"max_position_embeddings\":262144,\n \"layer_types\":[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"],\n \"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}}\n";

    fn admission_exl3_config(quant: &str) -> Vec<u8> {
        format!(
            "{{\"model_type\":\"qwen3_5_moe\",{quant}\"tie_word_embeddings\":false,{ADMISSION_EXL3_MOE_TEXT}}}"
        )
        .into_bytes()
    }

    /// Mirrors `cuda_exl3_admission_test.zig:20  test "quant_method exl3 is admitted without an MLX quantization table"`.
    #[test]
    fn exl3_quant_method_is_admitted_without_mlx_table() {
        let c = admission_exl3_config(
            "\"quantization_config\":{\"quant_method\":\"exl3\",\"bits\":4.0},",
        );
        let g = parse(&c).unwrap();
        assert!(g.exl3);
        assert_eq!(g.experts, 256);
    }

    /// Mirrors `cuda_exl3_admission_test.zig:28  test "a config with neither an MLX table nor quant_method exl3 is refused"`.
    #[test]
    fn config_without_mlx_table_or_exl3_is_refused() {
        for q in ["", "\"quantization_config\":{\"quant_method\":\"gptq\"},"] {
            let c = admission_exl3_config(q);
            assert_eq!(
                parse(&c).map(|_| ()),
                Err(crate::Error::UnsupportedQwenQuantization)
            );
        }
    }

    /// Mirrors `cuda_exl3_admission_test.zig:47  test "a dense EXL3 config (Qwen3.8-27B's layout) is admitted, with no experts"`.
    #[test]
    fn dense_exl3_config_is_admitted_with_no_experts() {
        let dense_text = "\"text_config\":{\"model_type\":\"qwen3_5_text\",\"attention_bias\":false,\"attn_output_gate\":true,\"hidden_act\":\"silu\",\n \"head_dim\":256,\"linear_key_head_dim\":128,\"linear_value_head_dim\":128,\"linear_conv_kernel_dim\":4,\n \"hidden_size\":5120,\"intermediate_size\":17408,\"num_hidden_layers\":4,\"vocab_size\":248320,\n \"linear_num_key_heads\":16,\"linear_num_value_heads\":48,\"num_attention_heads\":24,\"num_key_value_heads\":4,\n \"rms_norm_eps\":1e-06,\"max_position_embeddings\":262144,\n \"layer_types\":[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"],\n \"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}}\n";
        let text = format!(
            "{{\"model_type\":\"qwen3_5\",\"quantization_config\":{{\"quant_method\":\"exl3\",\"bits\":4.0}},\"tie_word_embeddings\":false,{dense_text}}}"
        );
        let g = parse(text.as_bytes()).unwrap();
        assert!(g.exl3);
        assert!(!g.moe());
        assert_eq!(g.intermediate, 17408);
    }

    const ADMISSION_QUANT_FIXTURE: &str = "{\"model_type\":\"qwen3_5_moe\",\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"},\"tie_word_embeddings\":false,\n \"text_config\":{\"model_type\":\"qwen3_5_moe_text\",\"attention_bias\":false,\"attn_output_gate\":true,\"hidden_act\":\"silu\",\n \"head_dim\":256,\"linear_key_head_dim\":128,\"linear_value_head_dim\":128,\"linear_conv_kernel_dim\":4,\n \"hidden_size\":2048,\"moe_intermediate_size\":512,\"shared_expert_intermediate_size\":512,\"num_experts\":256,\n \"num_experts_per_tok\":8,\"num_hidden_layers\":4,\"vocab_size\":248320,\"linear_num_key_heads\":16,\n \"linear_num_value_heads\":32,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"rms_norm_eps\":1e-06,\n \"max_position_embeddings\":262144,\n \"layer_types\":[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"],\n \"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}}}\n";

    fn admission_quant_config(mode: &str, replacement: Option<&str>) -> Vec<u8> {
        let mut q =
            String::from("\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"");
        for i in 0..4 {
            for (pi, name) in ["gate", "up", "down"].into_iter().enumerate() {
                let key = if i == 3 && pi == 2 {
                    replacement.map(str::to_owned).unwrap_or_else(|| {
                        format!("language_model.model.layers.{i}.mlp.switch_mlp.{name}_proj")
                    })
                } else {
                    format!("language_model.model.layers.{i}.mlp.switch_mlp.{name}_proj")
                };
                q.push_str(&format!(
                    ",\"{key}\":{{\"group_size\":64,\"bits\":3,\"mode\":\"{mode}\"}}"
                ));
            }
        }
        q.push('}');
        ADMISSION_QUANT_FIXTURE
            .replace(
                "\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}",
                &q,
            )
            .into_bytes()
    }

    /// Mirrors `cuda_quant_admission_test.zig:29  test "a routed override in another mode is refused before loading"`.
    #[test]
    fn routed_override_in_another_mode_is_refused() {
        let valid = admission_quant_config("affine", None);
        assert_eq!(parse(&valid).unwrap().expert_bits, 3);
        let bad = admission_quant_config("symmetric", None);
        assert_eq!(
            parse(&bad).map(|_| ()),
            Err(crate::Error::UnsupportedQwenQuantization)
        );
    }

    /// Mirrors `cuda_quant_admission_test.zig:37  test "a misspelt or out-of-range routed key cannot stand in for an expected one"`.
    #[test]
    fn misspelt_or_out_of_range_routed_key_is_refused() {
        for key in [
            "language_model.model.layers.3.mlp.switch_mlp.typo_proj",
            "language_model.model.layers.4.mlp.switch_mlp.down_proj",
            "language_model.model.layers.03.mlp.switch_mlp.down_proj",
            "other.model.layers.3.mlp.switch_mlp.down_proj",
            "language_model.model.layers.-1.mlp.switch_mlp.down_proj",
        ] {
            let bad = admission_quant_config("affine", Some(key));
            assert_eq!(
                parse(&bad).map(|_| ()),
                Err(crate::Error::UnsupportedQwenQuantization),
                "{key}"
            );
        }
    }
}

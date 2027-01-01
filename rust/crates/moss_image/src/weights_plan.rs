//! Host tensor plan of MOSS-Image's transformer and prompt encoder:
//! the exact names, dtypes, shapes and 16-byte alignment upstream reads,
//! checked without Metal or checkpoint buffers.
//!
//! Port of the host-checkable slice of `zig/src/families/moss_image/weights.zig`
//! (`typed`/`take` `:53`-`:65`, tensor reads `:87`-`:116`) and
//! `encoder_weights.zig` (`take` `:38`-`:46`, tensor reads `:70`-`:113`).
//! Upstream has no inline walks in these device loaders; the port adds walks
//! over the expected inventories. The Metal `Weights.load` buffer handles,
//! index-driven shard selection (`weights.zig:35`-`:50`,
//! `encoder_weights.zig:50`-`:66`) and uploads stay device gaps.

use crate::config as cfg;
use crate::encoder_config as enc;

/// Checkpoint element dtypes the two loaders read (`weights.zig:53`,
/// `encoder_weights.zig:38`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bf16,
    F32,
}

impl DType {
    /// Upstream's spelling in logs (`weights.zig:56`).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            DType::Bf16 => "bf16",
            DType::F32 => "f32",
        }
    }
}

/// One tensor the loader reads: its name, dtype and exact shape
/// (`weights.zig:53`, `encoder_weights.zig:38`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expected {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

/// One tensor present in the checkpoint inventory, as `Checkpoint.get`
/// reports it: dtype, shape and file offset (`weights.zig:54`-`:60`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorRecord {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offset: usize,
}

/// The loader refusals (`weights.zig:53`-`:60`, `:113`, `:115`;
/// `encoder_weights.zig:38`-`:44`, `:110`, `:112`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    MissingTensor(String),
    UnexpectedTensor(String),
    UnalignedTensor(String),
    UnexpectedTensors { expected: usize, got: usize },
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::MissingTensor(name) => write!(f, "MissingTensor({name})"),
            PlanError::UnexpectedTensor(name) => write!(f, "UnexpectedTensor({name})"),
            PlanError::UnalignedTensor(name) => write!(f, "UnalignedTensor({name})"),
            PlanError::UnexpectedTensors { expected, got } => {
                write!(f, "UnexpectedTensors({expected} != {got})")
            }
        }
    }
}

impl std::error::Error for PlanError {}

fn exp(name: String, dtype: DType, shape: &[usize]) -> Expected {
    Expected {
        name,
        dtype,
        shape: shape.to_vec(),
    }
}

/// Every transformer tensor `weights.zig:87`-`:111` reads, in load order:
/// 10 fields per joint block, 14 per text-refiner block, the six projection
/// and norm refs, the f32 `rope.bands`, and the eight modulation tables.
#[must_use]
pub fn transformer_expected() -> Vec<Expected> {
    let h = cfg::HIDDEN;
    let f = cfg::FFN;
    let d = cfg::HEAD_DIM;
    let mut out = Vec::with_capacity(transformer_tensor_count());
    for i in 0..cfg::LAYERS {
        for (field, shape) in [
            ("proj.q.weight", vec![h, h]),
            ("proj.k.weight", vec![h, h]),
            ("proj.v.weight", vec![h, h]),
            ("proj.o.weight", vec![h, h]),
            ("proj.ffn_up_gate.weight", vec![2 * f, h]),
            ("proj.ffn_down.weight", vec![h, f]),
            ("norm1.weight", vec![h]),
            ("norm2.weight", vec![h]),
            ("q_norm.weight", vec![d]),
            ("k_norm.weight", vec![d]),
        ] {
            out.push(exp(format!("layers.{i}.{field}"), DType::Bf16, &shape));
        }
    }
    for i in 0..cfg::TEXT_LAYERS {
        for (field, shape) in [
            ("norm1.weight", vec![h]),
            ("norm2.weight", vec![h]),
            ("q_norm.weight", vec![d]),
            ("k_norm.weight", vec![d]),
            ("qkv.weight", vec![3 * h, h]),
            ("qkv.bias", vec![3 * h]),
            ("proj.weight", vec![h, h]),
            ("proj.bias", vec![h]),
            ("ffn_gate.weight", vec![f, h]),
            ("ffn_gate.bias", vec![f]),
            ("ffn_up.weight", vec![f, h]),
            ("ffn_up.bias", vec![f]),
            ("ffn_down.weight", vec![h, f]),
            ("ffn_down.bias", vec![h]),
        ] {
            out.push(exp(
                format!("text_embedder.blocks.{i}.{field}"),
                DType::Bf16,
                &shape,
            ));
        }
    }
    for (name, shape) in [
        ("text_embedder.proj.weight", vec![h, cfg::CONTEXT]),
        ("text_embedder.proj.bias", vec![h]),
        ("video_embedder.weight", vec![h, cfg::CHANNELS]),
        ("video_embedder.bias", vec![h]),
        ("final_norm_video.weight", vec![h]),
        ("final_linear_video.weight", vec![cfg::CHANNELS, h]),
        ("rope.bands", vec![cfg::BANDS]),
        ("time_embedding.0.weight", vec![h, cfg::TIME_DIM]),
        ("time_embedding.0.bias", vec![h]),
        ("time_embedding.2.weight", vec![h, h]),
        ("time_embedding.2.bias", vec![h]),
        ("shared_block_modulation.weight", vec![6 * h, h]),
        ("shared_block_modulation.bias", vec![6 * h]),
        ("video_head_modulation.weight", vec![2 * h, h]),
        ("video_head_modulation.bias", vec![2 * h]),
    ] {
        let dtype = if name == "rope.bands" {
            DType::F32
        } else {
            DType::Bf16
        };
        out.push(exp(name.to_string(), dtype, &shape));
    }
    out
}

/// Upstream's transformer tensor count (`weights.zig:112 read`).
#[must_use]
pub const fn transformer_tensor_count() -> usize {
    10 * cfg::LAYERS + 14 * cfg::TEXT_LAYERS + 2 + 2 + 2 + 1 + 8
}

/// The prompt encoder's language-model prefix (`encoder_weights.zig:36`).
pub const ENCODER_PREFIX: &str = "language_model.";

/// Every prompt-encoder tensor `encoder_weights.zig:70`-`:107` reads, in
/// load order with the `language_model.` prefix.
#[must_use]
pub fn encoder_expected() -> Vec<Expected> {
    let h = enc::HIDDEN;
    let d = enc::HEAD_DIM;
    let vd = enc::V_HEADS * enc::V_DIM;
    let mut out = Vec::with_capacity(encoder_tensor_count());
    let p = ENCODER_PREFIX;
    for i in 0..enc::LAYERS {
        let mut push = |field: &str, shape: &[usize]| {
            out.push(exp(format!("{p}layers.{i}.{field}"), DType::Bf16, shape));
        };
        push("input_layernorm.weight", &[h]);
        push("post_attention_layernorm.weight", &[h]);
        push("mlp.gate_proj.weight", &[enc::FFN, h]);
        push("mlp.up_proj.weight", &[enc::FFN, h]);
        push("mlp.down_proj.weight", &[h, enc::FFN]);
        if enc::is_full(i) {
            push("self_attn.q_proj.weight", &[2 * enc::HEADS * d, h]);
            push("self_attn.k_proj.weight", &[enc::KV_HEADS * d, h]);
            push("self_attn.v_proj.weight", &[enc::KV_HEADS * d, h]);
            push("self_attn.o_proj.weight", &[h, enc::HEADS * d]);
            push("self_attn.q_norm.weight", &[d]);
            push("self_attn.k_norm.weight", &[d]);
        } else {
            push("linear_attn.in_proj_qkv.weight", &[enc::MIX, h]);
            push("linear_attn.in_proj_z.weight", &[vd, h]);
            push("linear_attn.in_proj_b.weight", &[enc::V_HEADS, h]);
            push("linear_attn.in_proj_a.weight", &[enc::V_HEADS, h]);
            push("linear_attn.conv1d.weight", &[enc::MIX, 1, enc::CONV_TAPS]);
            push("linear_attn.A_log", &[enc::V_HEADS]);
            push("linear_attn.dt_bias", &[enc::V_HEADS]);
            push("linear_attn.norm.weight", &[enc::V_DIM]);
            push("linear_attn.out_proj.weight", &[h, vd]);
        }
    }
    out.push(exp(
        format!("{p}embed_tokens.weight"),
        DType::Bf16,
        &[enc::VOCAB, h],
    ));
    out.push(exp(format!("{p}norm.weight"), DType::Bf16, &[h]));
    out
}

/// Upstream's prompt-encoder tensor count (`encoder_weights.zig:109 read`).
#[must_use]
pub const fn encoder_tensor_count() -> usize {
    let full = enc::LAYERS / enc::FULL_EVERY;
    5 * enc::LAYERS + 6 * full + 9 * (enc::LAYERS - full) + 2
}

fn check_inventory(expected: &[Expected], records: &[TensorRecord]) -> Result<(), PlanError> {
    for want in expected {
        let Some(got) = records.iter().find(|r| r.name == want.name) else {
            return Err(PlanError::MissingTensor(want.name.clone()));
        };
        if got.dtype != want.dtype || got.shape != want.shape {
            return Err(PlanError::UnexpectedTensor(want.name.clone()));
        }
        if got.offset % 16 != 0 {
            return Err(PlanError::UnalignedTensor(want.name.clone()));
        }
    }
    if records.len() != expected.len() {
        return Err(PlanError::UnexpectedTensors {
            expected: expected.len(),
            got: records.len(),
        });
    }
    Ok(())
}

/// Checks a transformer checkpoint inventory against
/// `transformer_expected`, in load order (`weights.zig:87`-`:116`).
///
/// # Errors
/// [`PlanError`] for a missing, wrong-dtype/shape, misaligned or extra
/// tensor.
pub fn validate_transformer(records: &[TensorRecord]) -> Result<(), PlanError> {
    check_inventory(&transformer_expected(), records)
}

/// Checks a prompt-encoder `language_model.` inventory against
/// `encoder_expected`, in load order (`encoder_weights.zig:70`-`:113`).
///
/// # Errors
/// [`PlanError`] for a missing, wrong-dtype/shape, misaligned or extra
/// tensor.
pub fn validate_encoder(records: &[TensorRecord]) -> Result<(), PlanError> {
    check_inventory(&encoder_expected(), records)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inventory(expected: &[Expected]) -> Vec<TensorRecord> {
        expected
            .iter()
            .enumerate()
            .map(|(i, e)| TensorRecord {
                name: e.name.clone(),
                dtype: e.dtype,
                shape: e.shape.clone(),
                offset: i * 32,
            })
            .collect()
    }

    #[test]
    fn expected_plans_pin_release_counts_and_names() {
        let t = transformer_expected();
        assert_eq!(t.len(), transformer_tensor_count());
        assert_eq!(t.len(), 463);
        assert_eq!(t[0].name, "layers.0.proj.q.weight");
        assert_eq!(t[0].shape, vec![3072, 3072]);
        assert_eq!(t[9].name, "layers.0.k_norm.weight");
        assert_eq!(t[10].name, "layers.1.proj.q.weight");
        let text = 10 * cfg::LAYERS;
        assert_eq!(t[text].name, "text_embedder.blocks.0.norm1.weight");
        assert_eq!(t[text + 13].name, "text_embedder.blocks.0.ffn_down.bias");
        assert_eq!(t[text + 14].name, "text_embedder.blocks.1.norm1.weight");
        let tail = text + 14 * cfg::TEXT_LAYERS;
        assert_eq!(t[tail].name, "text_embedder.proj.weight");
        assert_eq!(t[tail].shape, vec![3072, 4096]);
        assert_eq!(t[tail + 6].name, "rope.bands");
        assert_eq!(t[tail + 6].dtype, DType::F32);
        assert_eq!(t[tail + 6].shape, vec![16]);
        assert_eq!(t[tail + 14].name, "video_head_modulation.bias");
        assert_eq!(t[tail + 14].shape, vec![6144]);

        let e = encoder_expected();
        assert_eq!(e.len(), encoder_tensor_count());
        assert_eq!(e.len(), 426);
        assert_eq!(e[0].name, "language_model.layers.0.input_layernorm.weight");
        assert_eq!(e[4].name, "language_model.layers.0.mlp.down_proj.weight");
        assert_eq!(
            e[5].name,
            "language_model.layers.0.linear_attn.in_proj_qkv.weight"
        );
        assert_eq!(e[5].shape, vec![8192, 4096]);
        assert_eq!(
            e[13].name,
            "language_model.layers.0.linear_attn.out_proj.weight"
        );
        assert_eq!(e[14].name, "language_model.layers.1.input_layernorm.weight");
        assert_eq!(
            e[14 + 5].name,
            "language_model.layers.1.linear_attn.in_proj_qkv.weight"
        );
        // Layer 3 is the first full-attention layer (is_full: i % 4 == 3).
        assert_eq!(e[42].name, "language_model.layers.3.input_layernorm.weight");
        assert_eq!(
            e[42 + 5].name,
            "language_model.layers.3.self_attn.q_proj.weight"
        );
        assert_eq!(e[42 + 5].shape, vec![2 * 16 * 256, 4096]);
        assert_eq!(
            e[42 + 10].name,
            "language_model.layers.3.self_attn.k_norm.weight"
        );
        assert_eq!(e[53].name, "language_model.layers.4.input_layernorm.weight");
        assert_eq!(e[e.len() - 2].name, "language_model.embed_tokens.weight");
        assert_eq!(e[e.len() - 2].shape, vec![248320, 4096]);
        assert_eq!(e[e.len() - 1].name, "language_model.norm.weight");
    }

    #[test]
    fn transformer_inventory_accepts_the_full_plan_and_refuses_changes() {
        let expected = transformer_expected();
        let good = inventory(&expected);
        assert_eq!(validate_transformer(&good), Ok(()));

        let mut missing = good.clone();
        missing.remove(17);
        assert_eq!(
            validate_transformer(&missing),
            Err(PlanError::MissingTensor(expected[17].name.clone()))
        );

        let mut reshaped = good.clone();
        reshaped[0].shape = vec![3072, 1536];
        assert_eq!(
            validate_transformer(&reshaped),
            Err(PlanError::UnexpectedTensor(expected[0].name.clone()))
        );

        let mut retyped = good.clone();
        let bands = expected
            .iter()
            .position(|e| e.name == "rope.bands")
            .unwrap();
        retyped[bands].dtype = DType::Bf16;
        assert_eq!(
            validate_transformer(&retyped),
            Err(PlanError::UnexpectedTensor("rope.bands".to_string()))
        );

        let mut misaligned = good.clone();
        misaligned[9].offset = 8;
        assert_eq!(
            validate_transformer(&misaligned),
            Err(PlanError::UnalignedTensor(expected[9].name.clone()))
        );

        let mut extra = good.clone();
        extra.push(TensorRecord {
            name: "layers.42.proj.q.weight".to_string(),
            dtype: DType::Bf16,
            shape: vec![3072, 3072],
            offset: 0,
        });
        assert_eq!(
            validate_transformer(&extra),
            Err(PlanError::UnexpectedTensors {
                expected: 463,
                got: 464
            })
        );
    }

    #[test]
    fn encoder_inventory_accepts_the_full_plan_and_refuses_changes() {
        let expected = encoder_expected();
        let good = inventory(&expected);
        assert_eq!(validate_encoder(&good), Ok(()));

        let mut missing = good.clone();
        let idx = expected
            .iter()
            .position(|e| e.name.ends_with("linear_attn.A_log"))
            .unwrap();
        missing.remove(idx);
        assert_eq!(
            validate_encoder(&missing),
            Err(PlanError::MissingTensor(expected[idx].name.clone()))
        );

        let mut wrong = good.clone();
        wrong[idx].shape = vec![64];
        assert_eq!(
            validate_encoder(&wrong),
            Err(PlanError::UnexpectedTensor(expected[idx].name.clone()))
        );

        let mut extra = good.clone();
        extra.push(TensorRecord {
            name: "language_model.vision_tower.weight".to_string(),
            dtype: DType::Bf16,
            shape: vec![1],
            offset: 0,
        });
        assert_eq!(
            validate_encoder(&extra),
            Err(PlanError::UnexpectedTensors {
                expected: 426,
                got: 427
            })
        );
        assert_eq!(DType::Bf16.name(), "bf16");
        assert_eq!(DType::F32.name(), "f32");
        assert_eq!(
            PlanError::UnexpectedTensors {
                expected: 1,
                got: 2
            }
            .to_string(),
            "UnexpectedTensors(1 != 2)"
        );
    }
}

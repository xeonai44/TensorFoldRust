//! A Qwen3 dense checkpoint on CUDA: host-side metadata validation for the
//! tensors `cuda/weights.zig` loads (BF16 projections, fp32-widened norms, the
//! stored head name).
//!
//! Port of `zig/src/families/qwen3/cuda/weights.zig` host subset (`Layer` `:13`,
//! `Model.head`/`load`/`fromCheckpoint` `:27`–`:56`, `projection` `:65`,
//! `norm` `:70`, `layer` `:78`, `layerName` `:98`). CUDA device buffers,
//! `store.Store` uploads and `core.checkpoint.Checkpoint` file mapping need a
//! driver/files and are not part of this slice; the host map here is built
//! from the safetensors header entries `names.rs` already reads.

use std::collections::BTreeMap;

use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::safetensors::Entry;

use crate::config::Spec;
use crate::names;

/// One decoder layer's full checkpoint tensor names, in `cuda/weights.zig:83`–`:93`
/// order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    pub input_norm: String,
    pub post_norm: String,
    pub q_norm: String,
    pub k_norm: String,
    pub q: String,
    pub k: String,
    pub v: String,
    pub o: String,
    pub gate: String,
    pub up: String,
    pub down: String,
}

/// The validated checkpoint metadata: the stored head name (`names.headKey`),
/// scope, embedding and final norm names, and every layer's tensor names.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelLayout {
    pub spec: Spec,
    pub scope: &'static str,
    /// The stored name of the output head's rows (tied embeddings reuse the
    /// embedding, else `lm_head.weight`).
    pub head: String,
    /// The embedding table `[vocab, hidden]`.
    pub embed: String,
    pub final_norm: String,
    pub layers: Vec<Layer>,
}

/// The stored name of layer `i`'s tensor `rest`.
///
/// Upstream: `cuda/weights.zig:98  fn layerName`.
#[must_use]
pub fn layer_name(i: usize, rest: &str) -> String {
    format!("layers.{i}.{rest}")
}

fn require_bf16(
    entries: &BTreeMap<String, Entry>,
    name: &str,
    shape: &[usize],
) -> Result<(), names::Error> {
    let e = entries.get(name).ok_or(names::Error::UnexpectedTensor)?;
    if e.dtype != DType::BF16 || e.shape != shape {
        return Err(names::Error::UnexpectedTensor);
    }
    Ok(())
}

/// The host checkpoint validation `cuda/weights.zig:48 fromCheckpoint` runs:
/// scope from `names.scopeOf`, head from `names.headKey(spec.tied, scope)`,
/// and every projection/norm requested as BF16 of its exact shape.
///
/// Upstream: `cuda/weights.zig:48  pub fn fromCheckpoint` (with `projection`
/// `:65`, `norm` `:70`, `layer` `:78`). Missing tensors map to the existing
/// [`names::Error::UnexpectedTensor`] (no distinct `MissingTensor` in
/// `names::Error`; labelled adaptation).
///
/// # Errors
/// [`names::Error::UnexpectedTensor`] on a missing, mistyped or mis-shaped tensor.
pub fn validate(
    entries: &BTreeMap<String, Entry>,
    spec: Spec,
) -> Result<ModelLayout, names::Error> {
    let scope = names::scope_of(entries);
    let qw = spec.heads * spec.head_dim;
    let kvw = spec.kv_heads * spec.head_dim;
    let embed = format!("{scope}embed_tokens.weight");
    let final_norm = format!("{scope}norm.weight");
    require_bf16(entries, &embed, &[spec.vocab, spec.hidden])?;
    require_bf16(entries, &final_norm, &[spec.hidden])?;
    let mut layers = Vec::with_capacity(spec.layers);
    for i in 0..spec.layers {
        let p = format!("{scope}layers.{i}.");
        let a = format!("{p}self_attn.");
        let m = format!("{p}mlp.");
        let names = Layer {
            input_norm: format!("{p}input_layernorm.weight"),
            post_norm: format!("{p}post_attention_layernorm.weight"),
            q_norm: format!("{a}q_norm.weight"),
            k_norm: format!("{a}k_norm.weight"),
            q: format!("{a}q_proj.weight"),
            k: format!("{a}k_proj.weight"),
            v: format!("{a}v_proj.weight"),
            o: format!("{a}o_proj.weight"),
            gate: format!("{m}gate_proj.weight"),
            up: format!("{m}up_proj.weight"),
            down: format!("{m}down_proj.weight"),
        };
        for (name, shape) in [
            (&names.input_norm, vec![spec.hidden]),
            (&names.post_norm, vec![spec.hidden]),
            (&names.q_norm, vec![spec.head_dim]),
            (&names.k_norm, vec![spec.head_dim]),
            (&names.q, vec![qw, spec.hidden]),
            (&names.k, vec![kvw, spec.hidden]),
            (&names.v, vec![kvw, spec.hidden]),
            (&names.o, vec![spec.hidden, qw]),
            (&names.gate, vec![spec.inter, spec.hidden]),
            (&names.up, vec![spec.inter, spec.hidden]),
            (&names.down, vec![spec.hidden, spec.inter]),
        ] {
            require_bf16(entries, name, &shape)?;
        }
        layers.push(names);
    }
    Ok(ModelLayout {
        spec,
        scope,
        head: names::head_key(spec.tied, scope),
        embed,
        final_norm,
        layers,
    })
}

/// Widens `n` little-endian BF16 norm values to fp32 host words: each BF16
/// value's bits shifted into the top half (`cuda/weights.zig:74`).
///
/// Upstream: `cuda/weights.zig:70  fn norm` (the widening loop).
///
/// # Errors
/// [`names::Error::UnexpectedTensor`] when `bytes` does not hold exactly `n`
/// BF16 values.
pub fn widen_norm(bytes: &[u8], n: usize) -> Result<Vec<f32>, names::Error> {
    if bytes.len() != n * 2 {
        return Err(names::Error::UnexpectedTensor);
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(layers: usize, tied: bool) -> Spec {
        Spec {
            layers,
            hidden: 256,
            heads: 4,
            kv_heads: 2,
            head_dim: 128,
            inter: 512,
            vocab: 100,
            eps: 1e-6,
            theta: 1e6,
            max_positions: 4096,
            tied,
        }
    }

    fn entry(dtype: DType, shape: &[usize]) -> Entry {
        Entry {
            dtype,
            shape: shape.to_vec(),
            start: 0,
            end: 0,
        }
    }

    fn valid_entries(scope: &str, spec: &Spec) -> BTreeMap<String, Entry> {
        let mut e = BTreeMap::new();
        let qw = spec.heads * spec.head_dim;
        let kvw = spec.kv_heads * spec.head_dim;
        e.insert(
            format!("{scope}embed_tokens.weight"),
            entry(DType::BF16, &[spec.vocab, spec.hidden]),
        );
        e.insert(
            format!("{scope}norm.weight"),
            entry(DType::BF16, &[spec.hidden]),
        );
        if !spec.tied {
            e.insert(
                "lm_head.weight".to_string(),
                entry(DType::BF16, &[spec.vocab, spec.hidden]),
            );
        }
        for i in 0..spec.layers {
            let p = format!("{scope}layers.{i}.");
            let a = format!("{p}self_attn.");
            let m = format!("{p}mlp.");
            e.insert(
                format!("{p}input_layernorm.weight"),
                entry(DType::BF16, &[spec.hidden]),
            );
            e.insert(
                format!("{p}post_attention_layernorm.weight"),
                entry(DType::BF16, &[spec.hidden]),
            );
            e.insert(
                format!("{a}q_norm.weight"),
                entry(DType::BF16, &[spec.head_dim]),
            );
            e.insert(
                format!("{a}k_norm.weight"),
                entry(DType::BF16, &[spec.head_dim]),
            );
            e.insert(
                format!("{a}q_proj.weight"),
                entry(DType::BF16, &[qw, spec.hidden]),
            );
            e.insert(
                format!("{a}k_proj.weight"),
                entry(DType::BF16, &[kvw, spec.hidden]),
            );
            e.insert(
                format!("{a}v_proj.weight"),
                entry(DType::BF16, &[kvw, spec.hidden]),
            );
            e.insert(
                format!("{a}o_proj.weight"),
                entry(DType::BF16, &[spec.hidden, qw]),
            );
            e.insert(
                format!("{m}gate_proj.weight"),
                entry(DType::BF16, &[spec.inter, spec.hidden]),
            );
            e.insert(
                format!("{m}up_proj.weight"),
                entry(DType::BF16, &[spec.inter, spec.hidden]),
            );
            e.insert(
                format!("{m}down_proj.weight"),
                entry(DType::BF16, &[spec.hidden, spec.inter]),
            );
        }
        e
    }

    /// Mirrors `cuda/weights.zig:48`/`:78`/`:98`: both the bare embedding scope
    /// (tied head = embed) and the reranker `model.` scope (untied head =
    /// `lm_head.weight`) validate, and every layer name matches `layerName`.
    #[test]
    fn cuda_weights_validate_both_scopes_and_the_stored_head_name() {
        let s = spec(2, true);
        let entries = valid_entries("", &s);
        let l = validate(&entries, s).unwrap();
        assert_eq!(l.scope, "");
        assert_eq!(l.head, "embed_tokens.weight");
        assert_eq!(l.embed, "embed_tokens.weight");
        assert_eq!(l.final_norm, "norm.weight");
        assert_eq!(l.layers.len(), 2);
        assert_eq!(l.layers[1].q, layer_name(1, "self_attn.q_proj.weight"));
        assert_eq!(l.layers[0].down, "layers.0.mlp.down_proj.weight");

        let s = spec(1, false);
        let entries = valid_entries("model.", &s);
        let l = validate(&entries, s).unwrap();
        assert_eq!(l.scope, "model.");
        assert_eq!(l.head, "lm_head.weight");
        assert_eq!(l.embed, "model.embed_tokens.weight");
        assert_eq!(l.final_norm, "model.norm.weight");
        assert_eq!(
            l.layers[0].k,
            layer_name(0, "self_attn.k_proj.weight").replace("layers.", "model.layers.")
        );

        // A missing, mistyped or wrong-shape tensor refuses.
        let mut bad = entries.clone();
        bad.remove("model.layers.0.self_attn.q_norm.weight");
        assert_eq!(validate(&bad, s), Err(names::Error::UnexpectedTensor));
        let mut bad = entries.clone();
        bad.get_mut("model.layers.0.mlp.gate_proj.weight")
            .unwrap()
            .dtype = DType::F16;
        assert_eq!(validate(&bad, s), Err(names::Error::UnexpectedTensor));
        let mut bad = entries;
        bad.get_mut("model.layers.0.mlp.down_proj.weight")
            .unwrap()
            .shape = vec![512, 256];
        assert_eq!(validate(&bad, s), Err(names::Error::UnexpectedTensor));
    }

    /// Port-added: `cuda/weights.zig:70`'s BF16-to-fp32 norm widening keeps
    /// the top 16 bits and rejects a short buffer.
    #[test]
    fn port_added_widen_norm_matches_the_bf16_widening_loop() {
        let bytes = [
            0x80, 0x3f, // 1.0 bf16 (0x3f80)
            0x80, 0xbf, // -1.0 bf16 (0xbf80)
            0x00, 0x00, // 0.0
        ];
        assert_eq!(widen_norm(&bytes, 3).unwrap(), vec![1.0, -1.0, 0.0]);
        assert_eq!(widen_norm(&bytes, 2), Err(names::Error::UnexpectedTensor));
        assert_eq!(
            widen_norm(&bytes[..4], 3),
            Err(names::Error::UnexpectedTensor)
        );
    }
}

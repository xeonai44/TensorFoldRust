//! Qwen3 embedding weights' host names on Metal: the checkpoint scope and the
//! tensors `metal/weights.zig` loads (BF16 in place, embedding reused as head).
//!
//! Port of `zig/src/families/qwen3/metal/weights.zig` (`load` `:6`, scope
//! `:7`, embed/head/norm `:8`–`:9`, layer names `:11`–`:18`). The Metal
//! `w.Dense`/`w.Norm` buffer handles and `llama/weights.zig` device uploads
//! need Metal and are not part of this slice; the host validation here mirrors
//! the BF16 dtype and exact-shape checks of `llama/weights.zig`'s `dense`/`norm`.

use std::collections::BTreeMap;

use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::safetensors::Entry;

use crate::config::Spec;
use crate::names;

/// A named tensor in the layout: the full checkpoint name, expected dtype and
/// expected shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorName {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

/// One decoder layer's tensors in the order `weights.zig:18` loads them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    pub prefix: String,
    pub attn_prefix: String,
    pub mlp_prefix: String,
    pub input_norm: TensorName,
    pub post_norm: TensorName,
    pub q: TensorName,
    pub k: TensorName,
    pub v: TensorName,
    pub o: TensorName,
    pub q_norm: TensorName,
    pub k_norm: TensorName,
    pub gate: TensorName,
    pub up: TensorName,
    pub down: TensorName,
}

/// The whole embedding checkpoint layout; `head` aliases `embed` (the output
/// head is not required or copied, `weights.zig:1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub scope: &'static str,
    pub embed: TensorName,
    pub head: TensorName,
    pub norm: TensorName,
    pub layers: Vec<Layer>,
}

fn query_width(s: &Spec) -> usize {
    s.heads * s.head_dim
}

fn kv_width(s: &Spec) -> usize {
    s.kv_heads * s.head_dim
}

fn expected(scope: &str, rest: &str, shape: &[usize]) -> TensorName {
    TensorName {
        name: format!("{scope}{rest}"),
        dtype: DType::BF16,
        shape: shape.to_vec(),
    }
}

/// The host layout `metal/weights.zig:load` requires for `spec` under `scope`.
///
/// Upstream: `metal/weights.zig:6  pub fn load` (the names and shapes it
/// requests from `w.dense`/`w.norm`).
#[must_use]
pub fn layout(spec: &Spec, scope: &'static str) -> Layout {
    let hidden = spec.hidden;
    let qw = query_width(spec);
    let kvw = kv_width(spec);
    let embed = expected(scope, "embed_tokens.weight", &[spec.vocab, hidden]);
    let norm = expected(scope, "norm.weight", &[hidden]);
    let mut layers = Vec::with_capacity(spec.layers);
    for i in 0..spec.layers {
        let prefix = format!("{scope}layers.{i}.");
        let attn_prefix = format!("{prefix}self_attn.");
        let mlp_prefix = format!("{prefix}mlp.");
        let t = |p: &str, rest: &str, shape: &[usize]| -> TensorName {
            TensorName {
                name: format!("{p}{rest}"),
                dtype: DType::BF16,
                shape: shape.to_vec(),
            }
        };
        layers.push(Layer {
            input_norm: t(&prefix, "input_layernorm.weight", &[hidden]),
            post_norm: t(&prefix, "post_attention_layernorm.weight", &[hidden]),
            q: t(&attn_prefix, "q_proj.weight", &[qw, hidden]),
            k: t(&attn_prefix, "k_proj.weight", &[kvw, hidden]),
            v: t(&attn_prefix, "v_proj.weight", &[kvw, hidden]),
            o: t(&attn_prefix, "o_proj.weight", &[hidden, qw]),
            q_norm: t(&attn_prefix, "q_norm.weight", &[128]),
            k_norm: t(&attn_prefix, "k_norm.weight", &[128]),
            gate: t(&mlp_prefix, "gate_proj.weight", &[spec.inter, hidden]),
            up: t(&mlp_prefix, "up_proj.weight", &[spec.inter, hidden]),
            down: t(&mlp_prefix, "down_proj.weight", &[hidden, spec.inter]),
            prefix,
            attn_prefix,
            mlp_prefix,
        });
    }
    Layout {
        scope,
        embed: embed.clone(),
        head: embed,
        norm,
        layers,
    }
}

/// The scope `metal/weights.zig:7` picks from the checkpoint's names: `model.`
/// when a reranker's save keeps the base model prefixed, bare for the embedding.
///
/// Upstream: `metal/weights.zig:7` (`if (c.has("model.embed_tokens.weight")) "model." else ""`).
#[must_use]
pub fn scope_for(entries: &BTreeMap<String, Entry>) -> &'static str {
    names::scope_of(entries)
}

fn check(entries: &BTreeMap<String, Entry>, t: &TensorName) -> Result<(), names::Error> {
    let e = entries.get(&t.name).ok_or(names::Error::UnexpectedTensor)?;
    if e.dtype != t.dtype || e.shape != t.shape {
        return Err(names::Error::UnexpectedTensor);
    }
    Ok(())
}

/// Validates every tensor `layout` names against `entries`, picking the scope
/// from the checkpoint itself as `metal/weights.zig:7` does.
///
/// # Errors
/// [`names::Error::UnexpectedTensor`] when a required tensor is missing, not
/// BF16, or has another shape (the Rust `names::Error` has no distinct
/// `MissingTensor`, so missing tensors map here, labelled adaptation).
pub fn validate(entries: &BTreeMap<String, Entry>, spec: &Spec) -> Result<Layout, names::Error> {
    let scope = scope_for(entries);
    let l = layout(spec, scope);
    check(entries, &l.embed)?;
    check(entries, &l.norm)?;
    for layer in &l.layers {
        for t in [
            &layer.input_norm,
            &layer.post_norm,
            &layer.q,
            &layer.k,
            &layer.v,
            &layer.o,
            &layer.q_norm,
            &layer.k_norm,
            &layer.gate,
            &layer.up,
            &layer.down,
        ] {
            check(entries, t)?;
        }
    }
    Ok(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(layers: usize) -> Spec {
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
            tied: true,
        }
    }

    fn entries_for(l: &Layout) -> BTreeMap<String, Entry> {
        let mut out = BTreeMap::new();
        let mut add = |t: &TensorName, start: usize| {
            let end = start + 2 * t.shape.iter().product::<usize>();
            out.insert(
                t.name.clone(),
                Entry {
                    dtype: t.dtype,
                    shape: t.shape.clone(),
                    start,
                    end,
                },
            );
        };
        add(&l.embed, 0);
        add(&l.norm, 0);
        for layer in &l.layers {
            for t in [
                &layer.input_norm,
                &layer.post_norm,
                &layer.q,
                &layer.k,
                &layer.v,
                &layer.o,
                &layer.q_norm,
                &layer.k_norm,
                &layer.gate,
                &layer.up,
                &layer.down,
            ] {
                add(t, 0);
            }
        }
        out
    }

    /// Mirrors `metal/weights.zig:7`/`:18` and `metal/config.zig:21`'s
    /// query-width-different-from-hidden geometry: reranker `model.` scope and
    /// bare embedding scope both map every tensor, with q/o widths 512 != hidden 256.
    #[test]
    fn the_embedding_scope_maps_both_prefixed_and_bare_checkpoints() {
        let s = spec(2);
        let bare = layout(&s, "");
        assert_eq!(bare.head, bare.embed);
        assert_eq!(bare.embed.name, "embed_tokens.weight");
        assert_eq!(bare.norm.name, "norm.weight");
        assert_eq!(bare.layers[1].prefix, "layers.1.");
        assert_eq!(bare.layers[1].attn_prefix, "layers.1.self_attn.");
        assert_eq!(bare.layers[1].mlp_prefix, "layers.1.mlp.");
        assert_eq!(
            bare.layers[0].q,
            TensorName {
                name: "layers.0.self_attn.q_proj.weight".to_string(),
                dtype: DType::BF16,
                shape: vec![4 * 128, 256],
            }
        );
        assert_eq!(bare.layers[0].o.shape, vec![256, 4 * 128]);
        assert_eq!(bare.layers[0].k.shape, vec![2 * 128, 256]);
        assert_eq!(bare.layers[0].q_norm.shape, vec![128]);
        assert_eq!(bare.layers[0].down.shape, vec![256, 512]);
        let bare_entries = entries_for(&bare);
        assert_eq!(validate(&bare_entries, &s).unwrap(), bare);
        assert_eq!(scope_for(&bare_entries), "");

        let mut prefixed = bare.clone();
        prefixed.scope = "model.";
        prefixed.embed.name = "model.embed_tokens.weight".to_string();
        prefixed.head = prefixed.embed.clone();
        prefixed.norm.name = "model.norm.weight".to_string();
        for layer in &mut prefixed.layers {
            layer.prefix = format!("model.{}", layer.prefix);
            layer.attn_prefix = format!("model.{}", layer.attn_prefix);
            layer.mlp_prefix = format!("model.{}", layer.mlp_prefix);
            for t in [
                &mut layer.input_norm,
                &mut layer.post_norm,
                &mut layer.q,
                &mut layer.k,
                &mut layer.v,
                &mut layer.o,
                &mut layer.q_norm,
                &mut layer.k_norm,
                &mut layer.gate,
                &mut layer.up,
                &mut layer.down,
            ] {
                t.name = format!("model.{}", t.name);
            }
        }
        let mut prefixed_entries = entries_for(&prefixed);
        assert_eq!(scope_for(&prefixed_entries), "model.");
        assert_eq!(validate(&prefixed_entries, &s).unwrap(), prefixed);
        // A wrong dtype or shape is refused.
        let mut bad = prefixed_entries.clone();
        bad.get_mut("model.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .dtype = DType::F32;
        assert_eq!(validate(&bad, &s), Err(names::Error::UnexpectedTensor));
        let mut bad = prefixed_entries.clone();
        bad.get_mut("model.layers.1.mlp.down_proj.weight")
            .unwrap()
            .shape = vec![128, 256];
        assert_eq!(validate(&bad, &s), Err(names::Error::UnexpectedTensor));
        // Missing required tensor refuses.
        prefixed_entries.remove("model.norm.weight");
        assert_eq!(
            validate(&prefixed_entries, &s),
            Err(names::Error::UnexpectedTensor)
        );
    }
}

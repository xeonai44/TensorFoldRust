//! BF16 tensor requirements and header-only checkpoint admission for dots.mocr.
//!
//! Port of `zig/src/families/dots_mocr/weights.zig` (129 lines): `Spec`, `inventory`
//! and `check`. `inspect` walks real checkpoint directories and reads shards through
//! the filesystem; that OS walk is not part of this host slice.

use std::collections::HashMap;

use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::{Entry, Header};

use crate::config::{Config, DotsError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightError {
    DotsDType,
    DotsShape,
    DotsExtent,
    DotsMissingTensor,
    DotsTensorCount,
    DotsIndexMismatch,
}

impl From<DotsError> for WeightError {
    fn from(_: DotsError) -> WeightError {
        WeightError::DotsDType
    }
}

impl std::fmt::Display for WeightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for WeightError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub name: String,
    pub shape: [usize; 4],
    pub rank: usize,
}

impl Spec {
    #[must_use]
    pub fn bytes(&self) -> usize {
        let mut n = 2usize;
        for &d in &self.shape[..self.rank] {
            n *= d;
        }
        n
    }

    /// Upstream: `weights.zig:12  Spec.check`.
    pub fn check(&self, e: &Entry) -> Result<(), WeightError> {
        if e.dtype != DType::BF16 {
            return Err(WeightError::DotsDType);
        }
        if e.shape.len() != self.rank || e.shape.as_slice() != &self.shape[..self.rank] {
            return Err(WeightError::DotsShape);
        }
        if e.end < e.start || e.end - e.start != self.bytes() {
            return Err(WeightError::DotsExtent);
        }
        Ok(())
    }
}

fn add(out: &mut Vec<Spec>, name: String, shape: &[usize]) {
    let mut s = Spec {
        name,
        shape: [1; 4],
        rank: shape.len(),
    };
    s.shape[..shape.len()].copy_from_slice(shape);
    out.push(s);
}

fn sub(out: &mut Vec<Spec>, prefix: &str, suffix: &str, shape: &[usize]) {
    add(out, format!("{prefix}{suffix}"), shape);
}

/// Names and shapes for the released graph; device loading uses this same inventory.
/// Upstream: `weights.zig:29  pub fn inventory`.
#[must_use]
pub fn inventory(c: &Config) -> Vec<Spec> {
    let mut out = Vec::new();
    let h = c.hidden as usize;
    let k = c.kv_width() as usize;
    let m = c.intermediate as usize;
    add(&mut out, "model.embed_tokens.weight".to_string(), &[c.vocab as usize, h]);
    add(&mut out, "lm_head.weight".to_string(), &[c.vocab as usize, h]);
    add(&mut out, "model.norm.weight".to_string(), &[h]);
    for i in 0..c.layers as usize {
        let p = format!("model.layers.{i}.");
        sub(&mut out, &p, "input_layernorm.weight", &[h]);
        sub(&mut out, &p, "post_attention_layernorm.weight", &[h]);
        for (name, width) in [("q", h), ("k", k), ("v", k)] {
            sub(
                &mut out,
                &p,
                &format!("self_attn.{name}_proj.weight"),
                &[width, h],
            );
            sub(&mut out, &p, &format!("self_attn.{name}_proj.bias"), &[width]);
        }
        sub(&mut out, &p, "self_attn.o_proj.weight", &[h, h]);
        sub(&mut out, &p, "mlp.gate_proj.weight", &[m, h]);
        sub(&mut out, &p, "mlp.up_proj.weight", &[m, h]);
        sub(&mut out, &p, "mlp.down_proj.weight", &[h, m]);
    }
    let v = &c.vision;
    let vh = v.hidden as usize;
    let vm = v.intermediate as usize;
    let merged = v.merged() as usize;
    let p = "vision_tower.";
    sub(
        &mut out,
        p,
        "patch_embed.patchifier.proj.weight",
        &[vh, 3, v.patch as usize, v.patch as usize],
    );
    sub(&mut out, p, "patch_embed.patchifier.proj.bias", &[vh]);
    sub(&mut out, p, "patch_embed.patchifier.norm.weight", &[vh]);
    for i in 0..v.layers as usize {
        let b = format!("{p}blocks.{i}.");
        sub(&mut out, &b, "norm1.weight", &[vh]);
        sub(&mut out, &b, "norm2.weight", &[vh]);
        sub(&mut out, &b, "attn.qkv.weight", &[3 * vh, vh]);
        sub(&mut out, &b, "attn.proj.weight", &[vh, vh]);
        sub(&mut out, &b, "mlp.fc1.weight", &[vm, vh]);
        sub(&mut out, &b, "mlp.fc3.weight", &[vm, vh]);
        sub(&mut out, &b, "mlp.fc2.weight", &[vh, vm]);
    }
    sub(&mut out, p, "post_trunk_norm.weight", &[vh]);
    sub(&mut out, p, "merger.ln_q.weight", &[vh]);
    sub(&mut out, p, "merger.ln_q.bias", &[vh]);
    sub(&mut out, p, "merger.mlp.0.weight", &[merged, merged]);
    sub(&mut out, p, "merger.mlp.0.bias", &[merged]);
    sub(&mut out, p, "merger.mlp.2.weight", &[h, merged]);
    sub(&mut out, p, "merger.mlp.2.bias", &[h]);
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Summary {
    pub tensors: usize,
    pub weight_bytes: usize,
    pub file_bytes: usize,
    pub shards: usize,
}

/// Validate every graph tensor against a merged header.
/// Upstream: `weights.zig:96  pub fn check`.
pub fn check(c: &Config, entries: &Header) -> Result<usize, WeightError> {
    let specs = inventory(c);
    if entries.len() != specs.len() {
        return Err(WeightError::DotsTensorCount);
    }
    let mut bytes: usize = 0;
    for s in &specs {
        let e = entries
            .get(&s.name)
            .ok_or(WeightError::DotsMissingTensor)?;
        s.check(e)?;
        bytes += s.bytes();
    }
    Ok(bytes)
}

/// A header map from an ordered entry list, the shape the safetensors host parser yields.
#[must_use]
pub fn header_from_entries(entries: Vec<(String, Entry)>) -> Header {
    entries.into_iter().collect::<HashMap<_, _>>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, GENERATION, SAMPLE};

    /// Mirrors weights_test.zig:7 "dots: inventory covers the released parameter count
    /// and biased projections".
    #[test]
    fn inventory_covers_parameter_count_and_biased_projections() {
        let c = Config::parse(SAMPLE, GENERATION).unwrap();
        let specs = inventory(&c);
        assert_eq!(specs.len(), 643);
        let mut entries: Header = Header::new();
        let mut bytes = 0usize;
        for s in &specs {
            let e = Entry {
                dtype: DType::BF16,
                shape: s.shape[..s.rank].to_vec(),
                start: bytes,
                end: bytes + s.bytes(),
            };
            assert!(!entries.contains_key(&s.name));
            entries.insert(s.name.clone(), e);
            bytes += s.bytes();
        }
        assert_eq!(check(&c, &entries).unwrap(), 6_078_358_528);
        assert_eq!(
            entries["model.layers.0.self_attn.k_proj.bias"].shape[0],
            256
        );
        assert_eq!(entries["vision_tower.merger.mlp.0.bias"].shape[0], 6144);
        assert!(entries.contains_key("vision_tower.patch_embed.patchifier.proj.bias"));
        let key = "model.layers.0.self_attn.q_proj.bias";
        let original = entries[key].clone();
        entries.get_mut(key).unwrap().dtype = DType::F16;
        assert_eq!(check(&c, &entries), Err(WeightError::DotsDType));
        entries.insert(key.to_string(), original.clone());
        entries.get_mut(key).unwrap().shape[0] -= 1;
        assert_eq!(check(&c, &entries), Err(WeightError::DotsShape));
        entries.insert(key.to_string(), original.clone());
        entries.get_mut(key).unwrap().end -= 2;
        assert_eq!(check(&c, &entries), Err(WeightError::DotsExtent));
        entries.remove(key);
        entries.insert(
            "model.layers.0.self_attn.o_proj.bias".to_string(),
            original,
        );
        assert_eq!(check(&c, &entries), Err(WeightError::DotsMissingTensor));
    }
}

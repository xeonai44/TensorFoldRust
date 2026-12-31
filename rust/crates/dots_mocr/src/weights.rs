//! BF16 tensor requirements and header-only checkpoint admission for dots.mocr.
//!
//! Port of `zig/src/families/dots_mocr/weights.zig` (129 lines): `Spec`,
//! `inventory`, `check` and the header-only `inspect` directory walk. `inspect`
//! reads existing shards' headers only (via the core `Metadata::read`) and the
//! sparse synthetic checkpoint walk of `sparse_checkpoint_test.zig` (67 lines)
//! is mirrored in the tests.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::safetensors::Metadata;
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
    /// Upstream `error.DotsWeightsDoNotFit` from the HIP weight layout budget admission.
    DotsWeightsDoNotFit,
    /// Upstream `error.BadIndex` from the shared checkpoint index schema.
    BadIndex,
    /// Upstream filesystem errors from the index read and shard metadata reads.
    Io,
    /// Upstream `safetensors` header errors (non-IO).
    BadSafetensors,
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
    add(
        &mut out,
        "model.embed_tokens.weight".to_string(),
        &[c.vocab as usize, h],
    );
    add(
        &mut out,
        "lm_head.weight".to_string(),
        &[c.vocab as usize, h],
    );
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
            sub(
                &mut out,
                &p,
                &format!("self_attn.{name}_proj.bias"),
                &[width],
            );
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
        let e = entries.get(&s.name).ok_or(WeightError::DotsMissingTensor)?;
        s.check(e)?;
        bytes += s.bytes();
    }
    Ok(bytes)
}

/// Read existing shards' headers only; verify index agreement, complete extents
/// and every served tensor.
///
/// Upstream: `weights.zig:110  pub fn inspect`.
///
/// # Errors
/// [`WeightError::Io`] for a missing/unreadable index or shard,
/// [`WeightError::BadIndex`] for malformed index JSON or schema,
/// [`WeightError::BadSafetensors`] for an unreadable shard header, and the
/// [`WeightError`] shape/index refusals from `Spec::check` and the index walks.
pub fn inspect(dir: &Path, c: &Config) -> Result<Summary, WeightError> {
    const INDEX_LIMIT: usize = 1 << 20;
    let index_path = dir.join("model.safetensors.index.json");
    let meta = std::fs::metadata(&index_path).map_err(|_| WeightError::Io)?;
    if meta.len() > INDEX_LIMIT as u64 {
        return Err(WeightError::Io);
    }
    let text = std::fs::read(&index_path).map_err(|_| WeightError::Io)?;
    let root: serde_json::Value =
        serde_json::from_slice(&text).map_err(|_| WeightError::BadIndex)?;
    let map =
        tensorfold_core::checkpoint_names::weight_map(&root).map_err(|_| WeightError::BadIndex)?;
    let mut seen: HashSet<String> = HashSet::new();
    let mut entries: Header = Header::new();
    let mut file_bytes: usize = 0;
    for shard in map.values() {
        let name = shard.as_str().ok_or(WeightError::BadIndex)?;
        if !seen.insert(name.to_string()) {
            continue;
        }
        let path = dir.join(name);
        let md = Metadata::read(&path).map_err(|e| match e {
            tensorfold_safetensors::Error::Io => WeightError::Io,
            _ => WeightError::BadSafetensors,
        })?;
        let mut extent: usize = 0;
        for (key, e) in &md.names {
            let target = map.get(key).ok_or(WeightError::DotsIndexMismatch)?;
            if target.as_str() != Some(name) || entries.contains_key(key) {
                return Err(WeightError::DotsIndexMismatch);
            }
            entries.insert(key.clone(), e.clone());
            extent = extent.max(e.end);
        }
        if md.data.checked_add(extent) != Some(md.file_size) {
            return Err(WeightError::DotsExtent);
        }
        file_bytes = file_bytes
            .checked_add(md.file_size)
            .ok_or(WeightError::DotsExtent)?;
    }
    if entries.len() != map.len() {
        return Err(WeightError::DotsIndexMismatch);
    }
    let bytes = check(c, &entries)?;
    Ok(Summary {
        tensors: entries.len(),
        weight_bytes: bytes,
        file_bytes,
        shards: seen.len(),
    })
}

/// A header map from an ordered entry list, the shape the safetensors host parser yields.
#[must_use]
pub fn header_from_entries(entries: Vec<(String, Entry)>) -> Header {
    entries.into_iter().collect::<HashMap<_, _>>()
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::path::PathBuf;

    use super::*;
    use crate::config::{Config, GENERATION, SAMPLE};

    /// Upstream `sparse_checkpoint_test.zig:19`'s `Dir`: a checkpoint dir in
    /// the test's temp folder holding the released configs and, optionally, one
    /// sparse shard whose header names every inventory tensor but `drop`, plus
    /// its index. The port writes into a unique temp directory and removes it
    /// on drop.
    struct SparseDir {
        path: PathBuf,
    }

    impl Drop for SparseDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    impl SparseDir {
        fn init(shards: bool, drop: Option<&str>, extra_index: Option<&str>) -> SparseDir {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "tf-dots-sparse-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            fs::write(path.join("config.json"), SAMPLE).unwrap();
            fs::write(path.join("generation_config.json"), GENERATION).unwrap();
            let d = SparseDir { path };
            if shards {
                d.shard(drop, extra_index);
            }
            d
        }

        /// Upstream `sparse_checkpoint_test.zig:33  fn shard`: one shard's
        /// header naming every inventory tensor but `drop`, its data left
        /// sparse, and its index.
        fn shard(&self, drop: Option<&str>, extra_index: Option<&str>) {
            let c = Config::parse(SAMPLE, GENERATION).unwrap();
            let mut header = String::from("{");
            let mut index = String::from("{\"weight_map\":{");
            let mut at: usize = 0;
            let mut first = true;
            for s in inventory(&c) {
                if drop == Some(s.name.as_str()) {
                    continue;
                }
                let comma = if first { "" } else { "," };
                first = false;
                header.push_str(&format!(
                    "{comma}\"{}\":{{\"dtype\":\"BF16\",\"shape\":[",
                    s.name
                ));
                for (i, &x) in s.shape[..s.rank].iter().enumerate() {
                    let sep = if i == 0 { "" } else { "," };
                    header.push_str(&format!("{sep}{x}"));
                }
                header.push_str(&format!("],\"data_offsets\":[{at},{}]}}", at + s.bytes()));
                index.push_str(&format!("{comma}\"{}\":\"model.safetensors\"", s.name));
                at += s.bytes();
            }
            if let Some(extra) = extra_index {
                index.push_str(&format!(",\"{extra}\":\"model.safetensors\""));
            }
            header.push('}');
            index.push_str("}}");
            let h = header.as_bytes();
            let file = fs::File::create(self.path.join("model.safetensors")).unwrap();
            let mut file = file;
            file.write_all(&(h.len() as u64).to_le_bytes()).unwrap();
            file.write_all(h).unwrap();
            file.set_len(8 + h.len() as u64 + at as u64).unwrap();
            fs::write(self.path.join("model.safetensors.index.json"), index).unwrap();
        }
    }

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
        entries.insert("model.layers.0.self_attn.o_proj.bias".to_string(), original);
        assert_eq!(check(&c, &entries), Err(WeightError::DotsMissingTensor));
    }
    /// Mirrors `weights_test.zig:41` "dots: existing local checkpoint headers
    /// agree with index and every graph tensor", over the sparse synthetic
    /// checkpoint of `sparse_checkpoint_test.zig` (the real model's env var and
    /// two-shard file are replaced by one sparse shard; no tensor data is read).
    #[test]
    fn existing_local_checkpoint_headers_agree_with_index_and_every_graph_tensor() {
        let d = SparseDir::init(true, None, None);
        let c = Config::parse(SAMPLE, GENERATION).unwrap();
        let s = inspect(&d.path, &c).unwrap();
        assert_eq!(s.tensors, 643);
        assert_eq!(s.shards, 1);
        assert_eq!(s.weight_bytes, 6_078_358_528);
        let file_len = fs::metadata(d.path.join("model.safetensors"))
            .unwrap()
            .len() as usize;
        assert_eq!(s.file_bytes, file_len);
        // Trailing bytes past the last tensor's extent are refused.
        let file = fs::OpenOptions::new()
            .write(true)
            .open(d.path.join("model.safetensors"))
            .unwrap();
        file.set_len(file_len as u64 + 1).unwrap();
        assert_eq!(inspect(&d.path, &c), Err(WeightError::DotsExtent));
    }

    /// Port-added refusal walk over the same sparse checkpoint: a dropped
    /// tensor, an index entry without a header tensor, missing index and
    /// malformed index.
    #[test]
    fn inspect_refuses_dropped_tensors_index_mismatch_and_bad_or_missing_index() {
        let c = Config::parse(SAMPLE, GENERATION).unwrap();
        let dropped = SparseDir::init(true, Some("model.norm.weight"), None);
        assert_eq!(
            inspect(&dropped.path, &c),
            Err(WeightError::DotsTensorCount)
        );
        let extra = SparseDir::init(true, None, Some("extra.weight"));
        assert_eq!(
            inspect(&extra.path, &c),
            Err(WeightError::DotsIndexMismatch)
        );
        let no_shard = SparseDir::init(false, None, None);
        assert_eq!(inspect(&no_shard.path, &c), Err(WeightError::Io));
        fs::write(
            no_shard.path.join("model.safetensors.index.json"),
            "not json",
        )
        .unwrap();
        assert_eq!(inspect(&no_shard.path, &c), Err(WeightError::BadIndex));
    }
}

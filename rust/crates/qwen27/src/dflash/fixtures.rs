//! Tiny owned BF16 fixtures exercise native metadata without a model or
//! GPU: the toy drafter graph over an in-memory shard.
//!
//! Port of `zig/src/families/qwen27/dflash/fixtures.zig` (81 lines) — the
//! toy config's store as a real safetensors shard (the fake source became a
//! file, the same choice the qwen27 weights tests made).

use crate::checkpoint::Linear;
use crate::dflash::config::Config;
use crate::dflash::weights::{self, Graph};
use tensorfold_safetensors::Tensor;

/// The toy drafter (upstream fixtures.zig:7  toy).
pub fn toy() -> Config {
    Config {
        hidden: 64,
        intermediate: 128,
        vocab: 64,
        heads: 8,
        kv_heads: 4,
        head_dim: 8,
        mask: 63,
        window: 16,
        rank: 16,
        topk: 2,
        ..Default::default()
    }
}

/// The toy tensor's shape by name (upstream fixtures.zig:41  dims).
fn dims(name: &str, c: &Config) -> Vec<usize> {
    if name == "fc.weight" {
        return vec![c.hidden as usize, c.tap_width() as usize];
    }
    if name == "candidate_selector.hidden_projection.weight" {
        return vec![c.rank as usize, c.hidden as usize];
    }
    if name.starts_with("candidate_selector.") {
        return vec![c.vocab as usize, c.rank as usize];
    }
    if name.ends_with("base_kernel") {
        return vec![2, 2, c.hidden as usize];
    }
    if name.ends_with("kernel_projection.weight") {
        return vec![c.dynamic_width() as usize, c.hidden as usize];
    }
    if name.ends_with("q_proj.weight") {
        return vec![c.q_width() as usize, c.hidden as usize];
    }
    if name.ends_with("k_proj.weight") || name.ends_with("v_proj.weight") {
        return vec![c.kv_width() as usize, c.hidden as usize];
    }
    if name.ends_with("o_proj.weight") {
        return vec![c.hidden as usize, c.q_width() as usize];
    }
    if name.ends_with("gate_proj.weight") || name.ends_with("up_proj.weight") {
        return vec![c.intermediate as usize, c.hidden as usize];
    }
    if name.ends_with("down_proj.weight") {
        return vec![c.hidden as usize, c.intermediate as usize];
    }
    if name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") {
        return vec![c.head_dim as usize];
    }
    vec![c.hidden as usize]
}

/// The toy store: one shard whose tensors carry the names' shapes, plus the
/// target's embed/head as dense f16 (upstream fixtures.zig:10  Store).
pub struct Store {
    pub dir: std::path::PathBuf,
    names_list: Vec<String>,
    shapes: std::collections::HashMap<String, Vec<usize>>,
    broken: Option<Error>,
    patches: Vec<(String, usize, Vec<u8>)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    DraftNativeDType,
    ProjectionShape,
}

impl Store {
    pub fn init() -> Store {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let c = toy();
        let dir = std::env::temp_dir().join(format!("q27-dflash-fixtures-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let names_list = weights::names(&c);
        let mut shapes = std::collections::HashMap::new();
        for name in &names_list {
            shapes.insert(name.clone(), dims(name, &c));
        }
        Store {
            dir,
            names_list,
            shapes,
            broken: None,
            patches: Vec::new(),
        }
    }

    /// The (possibly broken) dtype and shape for a tensor.
    fn dtype_shape(&self, i: usize, name: &str) -> (&'static str, Vec<usize>) {
        let shape = &self.shapes[name];
        match self.broken {
            Some(Error::DraftNativeDType) if i == 0 => ("F16", shape.clone()),
            Some(Error::ProjectionShape) if i == 0 => {
                let mut wrong = shape.clone();
                wrong[1] -= 1;
                ("BF16", wrong)
            }
            _ => ("BF16", shape.clone()),
        }
    }

    /// The shard's path, the tensors' data sized to their shapes.
    fn write(&self) -> std::path::PathBuf {
        let c = toy();
        let mut header = String::from("{");
        let mut at = 0u64;
        for (i, name) in self.names_list.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let (dtype_text, shape) = self.dtype_shape(i, name);
            let count: u64 = shape.iter().product::<usize>() as u64 * 2;
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype_text}\",\"shape\":[{}],\"data_offsets\":[{at},{after}]}}",
                shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","),
                after = at + count
            ));
            at += count;
        }
        // the target's embed/head as BF16 dense matrices
        let (vocab, hidden) = (c.vocab as u64, c.hidden as u64);
        for name in ["model.embed_tokens.weight", "lm_head.weight"] {
            header.push_str(&format!(
                ",\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{vocab},{hidden}],\"data_offsets\":[{at},{after}]}}",
                after = at + vocab * hidden * 2
            ));
            at += vocab * hidden * 2;
        }
        header.push('}');
        let mut padded = header;
        while (8 + padded.len()) % 4 != 0 {
            padded.push(' ');
        }
        let mut image = Vec::new();
        image.extend_from_slice(&(padded.len() as u64).to_le_bytes());
        image.extend_from_slice(padded.as_bytes());
        image.extend(std::iter::repeat_n(0u8, at as usize));
        // the codebook patches land in the data region
        let data_at = image.len() - at as usize;
        for (name, offset, bytes) in &self.patches {
            let mut tensor_at = data_at;
            for (i, n) in self.names_list.iter().enumerate() {
                if n == name {
                    break;
                }
                let (_, shape) = self.dtype_shape(i, n);
                tensor_at += shape.iter().product::<usize>() * 2;
            }
            let at = tensor_at + offset;
            image[at..at + bytes.len()].copy_from_slice(bytes);
        }
        std::fs::write(self.dir.join("model.safetensors"), &image).unwrap();
        self.dir.join("model.safetensors")
    }

    /// The graph over the toy shard (upstream fixtures.zig:27  graph).
    pub fn graph(&self) -> Graph {
        let c = toy();
        self.write();
        let ck = tensorfold_core::checkpoint::Checkpoint::open(&self.dir).unwrap();
        let ck: &'static tensorfold_core::checkpoint::Checkpoint = Box::leak(Box::new(ck));
        let embed = ck
            .get("model.embed_tokens.weight")
            .map(|t| Linear::Dense(unsafe { std::mem::transmute::<Tensor<'_>, Tensor<'static>>(t) }))
            .unwrap();
        let head = ck
            .get("lm_head.weight")
            .map(|t| Linear::Dense(unsafe { std::mem::transmute::<Tensor<'_>, Tensor<'static>>(t) }))
            .unwrap();
        let refs: Vec<&str> = self.names_list.iter().map(|s| s.as_str()).collect();
        weights::load(ck, &weights::Inventory { names: &refs }, &c, &embed, &head).unwrap()
    }

    /// Patch a tensor's data bytes before the shard opens (upstream's
    /// post-load codebook writes ride the fixture's bytes here).
    pub fn patch(&mut self, name: &str, byte_offset: usize, bytes: &[u8]) {
        self.patches
            .push((name.to_string(), byte_offset, bytes.to_vec()));
    }

    /// Break the first tensor's metadata (upstream's broken-metadata test).
    pub fn break_first(&mut self, which: Error) {
        self.broken = Some(which);
    }

    /// The names' count (the inventory's 81).
    pub fn tensor_count(&self) -> usize {
        self.names_list.len()
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Complete tiny graph preserves every native tensor and target binding
    /// pointer (upstream's first test).
    #[test]
    fn the_toy_graph_preserves_the_tensors() {
        let s = Store::init();
        let g = s.graph();
        assert_eq!(81, s.tensor_count());
        assert!(g.native_bytes().unwrap() > 0);
        // the target bindings are the dense embed/head
        assert!(matches!(&g.embed, Linear::Dense(_)));
        assert!(matches!(&g.head, Linear::Dense(_)));
    }

    /// Wrong BF16 metadata or shape cannot be fixed through a cast
    /// (upstream's second test).
    #[test]
    fn the_broken_metadata_refuses() {
        fn load_broken(which: Error) -> Result<Graph, weights::Error> {
            let mut s = Store::init();
            s.break_first(which);
            let c = toy();
            s.write();
            let ck = tensorfold_core::checkpoint::Checkpoint::open(&s.dir).unwrap();
            let ck: &'static tensorfold_core::checkpoint::Checkpoint =
                Box::leak(Box::new(ck));
            let embed = ck
                .get("model.embed_tokens.weight")
                .map(|t| Linear::Dense(unsafe { std::mem::transmute::<Tensor<'_>, Tensor<'static>>(t) }))
                .unwrap();
            let head = ck
                .get("lm_head.weight")
                .map(|t| Linear::Dense(unsafe { std::mem::transmute::<Tensor<'_>, Tensor<'static>>(t) }))
                .unwrap();
            let refs: Vec<&str> = s.names_list.iter().map(|x| x.as_str()).collect();
            weights::load(ck, &weights::Inventory { names: &refs }, &c, &embed, &head)
        }
        assert!(matches!(
            load_broken(Error::DraftNativeDType),
            Err(weights::Error::DraftNativeDType)
        ));
        assert!(matches!(
            load_broken(Error::ProjectionShape),
            Err(weights::Error::ProjectionShape)
        ));
    }
}

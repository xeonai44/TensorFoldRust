//! The checkpoint's safetensors shards with no copy: a file is mapped
//! whole, one Metal buffer over it, when first used.
//!
//! Port of `zig/src/families/kimi_k3/shards.zig` (116 lines) — the index,
//! the lazy mapping, and the checked get. macOS-gated.

#![cfg(target_os = "macos")]

use std::collections::HashMap;

use tensorfold_metal::{Device, MappedFile, MTLResourceOptions};

use crate::store::{DType, Error, Ref, Source, Tensor};

struct Entry {
    offset: usize,
    bytes: usize,
    dtype: DType,
    shape: [u32; 3],
    rank: u8,
}

struct File {
    path: std::path::PathBuf,
    map: Option<MappedFile>,
    buffer: Option<tensorfold_metal::Buffer>,
    entries: HashMap<String, Entry>,
}

/// Our tensor name for a checkpoint name: the language model's prefixes
/// dropped; None for vision tensors (upstream shards.zig:10  shortName).
pub fn short_name(name: &str) -> Option<&str> {
    for p in ["language_model.model.", "language_model."] {
        if let Some(rest) = name.strip_prefix(p) {
            return Some(rest);
        }
    }
    None
}

/// The shard set (upstream shards.zig:19  Shards).
pub struct Shards {
    device: Device,
    files: Vec<File>,
    /// Our short name to the index of the file that holds it, from
    /// model.safetensors.index.json.
    where_: HashMap<String, u32>,
}

impl Shards {
    /// Read `dir`'s index only; files are mapped as their tensors are asked
    /// for (upstream shards.zig:26  open).
    pub fn open(device: &Device, dir: &str) -> Result<Shards, Error> {
        let index_path = std::path::Path::new(dir).join("model.safetensors.index.json");
        let index = std::fs::read(&index_path).map_err(|_| Error::TensorShape)?;
        let parsed: serde_json::Value =
            serde_json::from_slice(&index).map_err(|_| Error::TensorShape)?;
        let weight_map = parsed
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or(Error::TensorShape)?;
        let mut files: Vec<File> = Vec::new();
        let mut file_of: HashMap<&str, u32> = HashMap::new();
        let mut where_: HashMap<String, u32> = HashMap::new();
        for (name, file) in weight_map {
            let file = file.as_str().ok_or(Error::TensorShape)?;
            let index = *file_of.entry(file).or_insert_with(|| {
                files.push(File {
                    path: std::path::Path::new(dir).join(file),
                    map: None,
                    buffer: None,
                    entries: HashMap::new(),
                });
                (files.len() - 1) as u32
            });
            if let Some(short) = short_name(name) {
                where_.insert(short.to_string(), index);
            }
        }
        Ok(Shards {
            device: device.clone(),
            files,
            where_,
        })
    }

    /// Map file `i` and wrap it in a no-copy buffer; its header must put
    /// every tensor 8-byte aligned (upstream shards.zig:44  load).
    fn load(&mut self, i: u32) -> Result<(), Error> {
        if self.files[i as usize].buffer.is_some() {
            return Ok(());
        }
        let map = MappedFile::open(&self.files[i as usize].path)
            .map_err(|_| Error::TensorShape)?;
        let bytes = unsafe { std::slice::from_raw_parts(map.bytes, map.size) };
        let header_len =
            u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]]);
        let data = 8 + header_len as usize;
        if data % 8 != 0 || data > map.size {
            return Err(Error::TensorShape);
        }
        let header: serde_json::Value =
            serde_json::from_slice(&bytes[8..data]).map_err(|_| Error::TensorShape)?;
        let object = header.as_object().ok_or(Error::TensorShape)?;
        let mut entries = HashMap::new();
        for (name, value) in object {
            let Some(name) = short_name(name) else {
                continue;
            };
            let off = value
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or(Error::TensorShape)?;
            let shape = value
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or(Error::TensorShape)?;
            if shape.len() > 3 {
                return Err(Error::TensorShape);
            }
            let start = off[0].as_u64().ok_or(Error::TensorShape)? as usize;
            let end = off[1].as_u64().ok_or(Error::TensorShape)? as usize;
            let dtype = DType::parse(
                value
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .ok_or(Error::TensorShape)?,
            )?;
            let mut e = Entry {
                offset: data + start,
                bytes: end - start,
                dtype,
                shape: [1, 1, 1],
                rank: shape.len() as u8,
            };
            for (k, d) in shape.iter().enumerate() {
                e.shape[k] = d.as_u64().ok_or(Error::TensorShape)? as u32;
            }
            if e.offset % 8 != 0 || e.offset + e.bytes > map.size {
                return Err(Error::TensorShape);
            }
            entries.insert(name.to_string(), e);
        }
        // Safety: the mapping's pages outlive the buffer (the file holds
        // its map beside it, like upstream).
        let buffer = self
            .device
            .buffer_no_copy(map.bytes, map.size, MTLResourceOptions::StorageModeShared)
            .map_err(|_| Error::TensorShape)?;
        let f = &mut self.files[i as usize];
        f.entries = entries;
        f.buffer = Some(buffer);
        f.map = Some(map);
        Ok(())
    }
}

impl Source for Shards {
    /// The checked tensor (upstream shards.zig:79  getFn).
    fn get(&mut self, name: &str, dtype: DType, shape: &[u32]) -> Result<Tensor, Error> {
        let Some(&i) = self.where_.get(name) else {
            eprintln!("the index has no tensor {name}");
            return Err(Error::TensorShape);
        };
        self.load(i)?;
        let f = &self.files[i as usize];
        let Some(e) = f.entries.get(name) else {
            eprintln!("{name} is not in {}'s header", f.path.display());
            return Err(Error::TensorShape);
        };
        let t = Tensor {
            ref_: Ref {
                buf: f.buffer.as_ref().unwrap().clone(),
                off: e.offset,
            },
            dtype: e.dtype,
            shape: e.shape,
            rank: e.rank,
        };
        if shape.is_empty() {
            if t.dtype != dtype {
                return Err(Error::TensorShape);
            }
        } else {
            t.expect(dtype, shape)?;
        }
        Ok(t)
    }
}

impl Shards {
    /// The buffers of every file mapped so far, for a residency set
    /// (upstream shards.zig:99  buffers).
    pub fn buffers(&self) -> Vec<tensorfold_metal::Buffer> {
        self.files
            .iter()
            .filter_map(|f| f.buffer.clone())
            .collect()
    }
}

impl Drop for Shards {
    fn drop(&mut self) {
        for f in &mut self.files {
            if let Some(b) = f.buffer.take() {
                drop(b);
            }
            if let Some(m) = f.map.as_mut() {
                m.deinit();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checkpoint names map to ours (upstream shards.zig's test).
    #[test]
    fn checkpoint_names_map_to_ours() {
        assert_eq!(
            "layers.0.self_attn.q_proj.weight",
            short_name("language_model.model.layers.0.self_attn.q_proj.weight").unwrap()
        );
        assert_eq!("lm_head.weight", short_name("language_model.lm_head.weight").unwrap());
        assert!(short_name("vision_tower.patch_embed.proj.weight").is_none());
    }
}

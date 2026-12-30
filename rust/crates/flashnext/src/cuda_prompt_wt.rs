//! The compiled `cuda_prompt_wt` / `cuda_gdn` / `geometry.today` constants the
//! FlashNext CUDA host slices are sized against, and the checkpoint header /
//! weight-map adapter those host slices read.
//!
//! Port of the constant declarations of
//! `zig/src/families/flashnext/{cuda_prompt_wt,cuda_gdn,geometry}.zig`, plus
//! the host-only checkpoint surface of `cuda_prompt_wt.zig`: `hostOnly`
//! (`:405`), `deviceBytes` (`:414`), and the weight-map/alias checks of
//! `Store` (`:126-326`, `open` and `resolveKey` `:263`).
//!
//! Labelled adaptations / gaps:
//! - Upstream's `Store` memory-maps shards (`Shard`, `held`, `released`,
//!   `hold`, `tensor`, `copyOf`, `pinned`, page-cache drop) and owns device
//!   staging. This port is a safe header-only [`HeaderStore`] over
//!   `model.safetensors.index.json` and `safetensors::Metadata::read`
//!   (headers alone; no mapping or tensor payload). The mapped-store walks
//!   (`cuda_prompt_wt_test.zig:33`, `:88`) stay unported.
//! - `resolveKey` fills a caller buffer upstream to avoid an allocation; the
//!   safe Rust helper returns an owned `String`.
//! - `Entry` mirrors `core.safetensors.Entry` (`dtype`, `rank`, `shape[5]`,
//!   `begin`, `end`, `dim`) because the shared Rust `Entry` stores a `Vec`
//!   shape without `rank`/`dim`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use tensorfold_safetensors::safetensors::Metadata;
use tensorfold_safetensors::{DType, Error as SafetensorsError};

/// Upstream: `geometry.today` (48 layers, 36 DeltaNet, 12 attention).
pub const LAYERS: usize = 48;
pub const LINEAR_N: usize = 36;
pub const ATTN_N: usize = 12;
pub const DIMS: usize = 2560;
pub const STREAMS: usize = 4;
pub const LOW: usize = 320;
pub const EXPERTS_N: usize = 512;
pub const SLOTS: usize = 11;
pub const MOE_W: usize = 640;
/// Upstream: `cuda_prompt_wt.zig:32  pub const proj_n` (`geometry.today.projN()`).
pub const PROJ_N: usize = 13_952;
pub const Q_HEADS: usize = 24;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const INDEX_HEADS: usize = 4;
pub const INDEX_DIM: usize = 128;
pub const KEY_HEADS: usize = 16;
pub const VALUE_HEADS: usize = 48;
pub const VOCAB: usize = 248_320;
/// Upstream: `geometry.zig:31  pub fn outK` (`q_heads * head_dim`).
pub const OUT_K: usize = Q_HEADS * HEAD_DIM;
/// Upstream: `cuda_prompt_wt.zig:11  pub const wide`.
pub const WIDE: usize = STREAMS * DIMS;
/// Upstream: `cuda_prompt_wt.zig:39  pub const index_top`.
pub const INDEX_TOP: usize = 512;
/// Upstream: `cuda_prompt_wt.zig:38  pub const index_ratio`.
pub const INDEX_RATIO: usize = 4;
/// Upstream: `cuda_prompt_wt.zig:43  pub const dense_keys`.
pub const DENSE_KEYS: usize = (512 + 1) * INDEX_RATIO - 1;
/// The model's window (config max_position_embeddings).
pub const WINDOW: usize = 262_144;
/// Upstream: `cuda_prompt_wt.zig:49  pub const ple_tail_n`.
pub const PLE_TAIL_N: usize = 9;
/// Upstream: `cuda_prompt_wt.zig:51  pub const hc_sk`.
pub const HC_SK: usize = 32;
/// Upstream: `cuda_prompt_wt.zig:52  pub const out_sk`.
pub const OUT_SK: usize = 8;
/// Upstream: `cuda_gdn.zig:9-13  nk/nv/dk/dv/taps`.
pub const GDN_NK: usize = KEY_HEADS;
pub const GDN_NV: usize = VALUE_HEADS;
pub const GDN_DK: usize = 128;
pub const GDN_DV: usize = 128;
pub const GDN_TAPS: usize = 4;
/// Upstream: `cuda_gdn.zig:15  pub const conv_dim`.
pub const GDN_CONV_DIM: usize = 2 * GDN_NK * GDN_DK + GDN_NV * GDN_DV;
/// Upstream: `cuda_gdn.zig:16  pub const proj_width`.
pub const GDN_PROJ_WIDTH: usize = GDN_CONV_DIM + GDN_NV * GDN_DV + 2 * GDN_NV;
/// Upstream: `cuda_gdn.zig:17  pub const value_dim`.
pub const GDN_VALUE_DIM: usize = GDN_NV * GDN_DV;

/// Upstream: `core.safetensors.max_rank`.
pub const MAX_RANK: usize = 5;

/// The host header adapter's refusals: upstream `Store.open`/`resolveKey`
/// names plus the shared safetensors header reader's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreError {
    MissingTensor,
    BadIndex,
    BadSafetensors,
    Io,
    Overflow,
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            StoreError::MissingTensor => "MissingTensor",
            StoreError::BadIndex => "BadIndex",
            StoreError::BadSafetensors => "BadSafetensors",
            StoreError::Io => "Io",
            StoreError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for StoreError {}

/// One checkpoint tensor header (`core.safetensors.Entry`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub dtype: DType,
    pub rank: usize,
    pub shape: [usize; MAX_RANK],
    pub begin: usize,
    pub end: usize,
}

impl Entry {
    /// Upstream: `core/safetensors.zig:72  pub fn dim` — trailing axes are 1.
    #[must_use]
    pub fn dim(&self, i: usize) -> usize {
        if i < self.rank { self.shape[i] } else { 1 }
    }

    /// Convert the shared safetensors parser's header entry.
    ///
    /// # Errors
    /// [`StoreError::BadSafetensors`] for a rank above [`MAX_RANK`].
    pub fn from_header(entry: &tensorfold_safetensors::Entry) -> Result<Entry, StoreError> {
        if entry.shape.len() > MAX_RANK {
            return Err(StoreError::BadSafetensors);
        }
        let mut shape = [0usize; MAX_RANK];
        shape[..entry.shape.len()].copy_from_slice(&entry.shape);
        Ok(Entry {
            dtype: entry.dtype,
            rank: entry.shape.len(),
            shape,
            begin: entry.start,
            end: entry.end,
        })
    }
}

/// The compatibility aliases `Store.resolveKey` accepts (upstream
/// `cuda_prompt_wt.zig:266-270`).
const ALIASES: [(&str, &str); 3] = [
    ("language_model.model.", "model.language_model."),
    ("language_model.lm_head.", "lm_head."),
    ("language_model.mtp.", "mtp."),
];

/// A tuple the engine leaves off the device: the n-gram tables, the draft
/// head and the vision tower.
///
/// Upstream: `cuda_prompt_wt.zig:405  pub fn hostOnly`.
#[must_use]
pub fn host_only(name: &str) -> bool {
    name.contains(".ple_embedding.ngram_embedding.")
        || name.starts_with("language_model.mtp.")
        || name.starts_with("mtp.")
        || name.starts_with("model.visual.")
        || name.starts_with("vision_tower.")
}

fn metadata_error(e: SafetensorsError) -> StoreError {
    match e {
        SafetensorsError::Io => StoreError::Io,
        _ => StoreError::BadSafetensors,
    }
}

/// Resolve a requested tensor name against a validated `weight_map`: the exact
/// stored key wins, else the canonical compatibility alias when present.
///
/// Upstream: `cuda_prompt_wt.zig:263  Store.resolveKey` (the returned name is
/// owned rather than written into the caller's buffer).
///
/// # Errors
/// [`StoreError::MissingTensor`] when neither the exact name nor an alias is
/// in the map.
pub fn resolve_key(weight_map: &Map<String, Value>, requested: &str) -> Result<String, StoreError> {
    if weight_map.contains_key(requested) {
        return Ok(requested.to_string());
    }
    for (from, to) in ALIASES {
        if let Some(rest) = requested.strip_prefix(from) {
            let name = format!("{to}{rest}");
            if weight_map.contains_key(&name) {
                return Ok(name);
            }
        }
    }
    Err(StoreError::MissingTensor)
}

/// The safe host checkpoint header adapter: the index's validated `weight_map`
/// plus header-only reads of the named shards.
///
/// Upstream: the host-only surface of `cuda_prompt_wt.zig:126-326`
/// (`Store.open`, `resolveKey`, `shard`, `has`); no mmap, tensor payload,
/// staging, or page-cache management.
#[derive(Clone, Debug)]
pub struct HeaderStore {
    dir: PathBuf,
    weight_map: Map<String, Value>,
}

impl HeaderStore {
    /// Read and validate `<dir>/model.safetensors.index.json`'s `weight_map`.
    ///
    /// Upstream: `cuda_prompt_wt.zig:126  Store.open`.
    ///
    /// # Errors
    /// [`StoreError::Io`] when the index does not read; [`StoreError::BadIndex`]
    /// for malformed JSON or a refused weight map.
    pub fn open(dir: &Path) -> Result<HeaderStore, StoreError> {
        let bytes =
            std::fs::read(dir.join("model.safetensors.index.json")).map_err(|_| StoreError::Io)?;
        let parsed: Value = serde_json::from_slice(&bytes).map_err(|_| StoreError::BadIndex)?;
        let weight_map = tensorfold_core::checkpoint_names::weight_map(&parsed)
            .map_err(|_| StoreError::BadIndex)?;
        Ok(HeaderStore {
            dir: dir.to_path_buf(),
            weight_map,
        })
    }

    /// Build a store over an already parsed weight map (the tests' parsed
    /// index, upstream `Store{ .parsed = ... }`).
    #[must_use]
    pub fn from_weight_map(dir: impl Into<PathBuf>, weight_map: Map<String, Value>) -> HeaderStore {
        HeaderStore {
            dir: dir.into(),
            weight_map,
        }
    }

    /// Upstream: `cuda_prompt_wt.zig:263  Store.resolveKey`.
    ///
    /// # Errors
    /// [`StoreError::MissingTensor`] when the requested name is unresolved.
    pub fn resolve_key(&self, requested: &str) -> Result<String, StoreError> {
        resolve_key(&self.weight_map, requested)
    }

    /// Upstream: `cuda_prompt_wt.zig:280  Store.shard` — the shard filename
    /// for a resolved key.
    ///
    /// # Errors
    /// [`StoreError::MissingTensor`] for an unindexed tensor;
    /// [`StoreError::BadIndex`] for a non-string shard entry.
    pub fn shard_file(&self, resolved_key: &str) -> Result<String, StoreError> {
        self.weight_map
            .get(resolved_key)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or(StoreError::MissingTensor)
    }

    /// Upstream: `cuda_prompt_wt.zig:326  Store.has` — the exact or
    /// compatibility name is indexed, without reading a shard.
    #[must_use]
    pub fn has(&self, requested: &str) -> bool {
        self.resolve_key(requested).is_ok()
    }

    /// The distinct shard filenames the weight map names, in sorted order (the
    /// unique-file walk of `deviceBytes`/rank memory; upstream uses a hash
    /// set, so order is immaterial to the sum).
    ///
    /// # Errors
    /// [`StoreError::BadIndex`] for a non-string shard entry.
    pub fn shard_files(&self) -> Result<Vec<String>, StoreError> {
        let mut files = BTreeSet::new();
        for value in self.weight_map.values() {
            let name = value.as_str().ok_or(StoreError::BadIndex)?;
            files.insert(name.to_string());
        }
        Ok(files.into_iter().collect())
    }

    /// The header entries of one shard (`safetensors::Metadata::read`), with
    /// no payload read or mapping; names are sorted for determinism.
    ///
    /// # Errors
    /// [`StoreError::Io`]/[`StoreError::BadSafetensors`] from the header reader.
    pub fn shard_entries(&self, rel: &str) -> Result<Vec<(String, Entry)>, StoreError> {
        let metadata = Metadata::read(&self.dir.join(rel)).map_err(metadata_error)?;
        let mut out = Vec::with_capacity(metadata.names.len());
        for (name, entry) in &metadata.names {
            out.push((name.clone(), Entry::from_header(entry)?));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }

    /// The dtype of a requested tensor's header entry.
    ///
    /// Upstream: `cuda_prompt_wt.zig:315  Store.tensor` (header fields only).
    ///
    /// # Errors
    /// [`StoreError::MissingTensor`] for an absent tensor or entry; header
    /// reader refusals from [`HeaderStore::shard_entries`].
    pub fn tensor_dtype(&self, requested: &str) -> Result<DType, StoreError> {
        let key = self.resolve_key(requested)?;
        let rel = self.shard_file(&key)?;
        let entries = self.shard_entries(&rel)?;
        entries
            .iter()
            .find(|(name, _)| name == &key)
            .map(|(_, entry)| entry.dtype)
            .ok_or(StoreError::MissingTensor)
    }
}

/// The checkpoint's tensor bytes the engine uploads, every shard the index
/// names read for its header alone (`host_only` tensors excluded).
///
/// Upstream: `cuda_prompt_wt.zig:414  pub fn deviceBytes`.
///
/// # Errors
/// [`HeaderStore::open`] refusals, shard header refusals, or
/// [`StoreError::Overflow`] past `u64`.
pub fn device_bytes(dir: &Path) -> Result<u64, StoreError> {
    let store = HeaderStore::open(dir)?;
    let mut total: u64 = 0;
    for rel in store.shard_files()? {
        let path = dir.join(&rel);
        let metadata = Metadata::read(&path).map_err(metadata_error)?;
        for (name, entry) in &metadata.names {
            if !host_only(name) {
                let bytes =
                    u64::try_from(entry.end - entry.start).map_err(|_| StoreError::Overflow)?;
                total = total.checked_add(bytes).ok_or(StoreError::Overflow)?;
            }
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_prompt_wt_test.zig:7  test "the n-gram tables, the draft head and the vision tower stay off the device"`.
    #[test]
    fn the_n_gram_tables_the_draft_head_and_the_vision_tower_stay_off_the_device() {
        assert!(host_only(
            "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.shards.7.weight"
        ));
        assert!(host_only(
            "language_model.mtp.layers.0.mlp.switch_mlp.up_proj.weight"
        ));
        assert!(host_only("vision_tower.blocks.0.attn.qkv.weight"));
        assert!(!host_only(
            "language_model.model.layers.2.ple.ple_embedding.ngram_heads_offsets"
        ));
        assert!(!host_only(
            "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight"
        ));
        assert!(!host_only("language_model.lm_head.weight"));
    }

    /// Mirrors `cuda_prompt_wt_test.zig:16  test "canonical checkpoint aliases preserve exact stored namespace and prefer a direct key"`.
    #[test]
    fn canonical_checkpoint_aliases_preserve_exact_stored_namespace_and_prefer_a_direct_key() {
        let parsed: Value = serde_json::from_str(
            r#"{"weight_map":{"model.language_model.layers.0.x.weight":"a","lm_head.weight":"b","mtp.x":"c","language_model.model.direct":"d","model.language_model.direct":"e"}}"#,
        )
        .unwrap();
        let weight_map = parsed
            .get("weight_map")
            .and_then(Value::as_object)
            .unwrap()
            .clone();
        let store = HeaderStore::from_weight_map("", weight_map);
        assert_eq!(
            store.resolve_key("language_model.model.layers.0.x.weight"),
            Ok("model.language_model.layers.0.x.weight".to_string())
        );
        assert_eq!(
            store.resolve_key("language_model.lm_head.weight"),
            Ok("lm_head.weight".to_string())
        );
        assert_eq!(
            store.resolve_key("language_model.mtp.x"),
            Ok("mtp.x".to_string())
        );
        assert_eq!(
            store.resolve_key("language_model.model.direct"),
            Ok("language_model.model.direct".to_string())
        );
        assert_eq!(
            store.resolve_key("language_model.model.missing"),
            Err(StoreError::MissingTensor)
        );
        assert!(host_only("model.visual.weight"));
        assert!(host_only("mtp.layers.0.weight"));
    }

    #[test]
    fn port_added_index_store_reports_indexed_names_and_reads_shard_headers_without_payloads() {
        let root = std::env::temp_dir().join(format!(
            "tensorfold-flashnext-header-store-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let header = r#"{"w":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]},"language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"U8","shape":[1],"data_offsets":[16,17]}}"#;
        let mut image = Vec::new();
        image.extend_from_slice(&(header.len() as u64).to_le_bytes());
        image.extend_from_slice(header.as_bytes());
        image.extend_from_slice(&[0u8; 17]);
        std::fs::write(root.join("model.safetensors"), &image).unwrap();
        std::fs::write(
            root.join("model.safetensors.index.json"),
            r#"{"weight_map":{"w":"model.safetensors","language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight":"model.safetensors"}}"#,
        )
        .unwrap();
        let store = HeaderStore::open(&root).unwrap();
        assert!(store.has("w"));
        assert!(!store.has("missing"));
        assert_eq!(store.tensor_dtype("w"), Ok(DType::BF16));
        assert_eq!(store.shard_files().unwrap(), vec!["model.safetensors"]);
        assert_eq!(device_bytes(&root), Ok(16));
        let _ = std::fs::remove_dir_all(&root);
    }
}

//! Metal TFP5 v5 shard loader (`pw_v5_tables.bin`, dense `.tffp5` and
//! `moe_L{ll}.tffp5` with TP slicing).
//!
//! Port of `zig/src/core/tfq5_metal_store.zig` (291 lines). The shard bytes
//! are mapped, validated, and uploaded into shared Metal buffers; the store
//! keeps the tensors' views and releases them on drop.

use crate::tfq_tp::{self, TpError};
use crate::tfq5_format::{self, Error, LUT_FP16_OFFSET, };
use crate::tfq5_metal::{MoeLayer, Ref, Weight};
use crate::tfq5_mixed;
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use tensorfold_metal::{Buffer, Device, MappedFile};

/// The n-gram tables' file beside the shards.
pub const TABLES: &str = "pw_v5_tables.bin";

/// Why a store operation fails: the shard's, the TP split's, a file's, or a
/// duplicated tensor.
#[derive(Debug)]
pub enum StoreError {
    Tfq5(Error),
    Tp(TpError),
    Io(std::io::Error),
    DuplicateTfq5Tensor,
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::Tfq5(e) => e.fmt(f),
            StoreError::Tp(e) => e.fmt(f),
            StoreError::Io(e) => e.fmt(f),
            StoreError::DuplicateTfq5Tensor => f.write_str("DuplicateTfq5Tensor"),
        }
    }
}

impl std::error::Error for StoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            StoreError::Tfq5(e) => Some(e),
            StoreError::Tp(e) => Some(e),
            StoreError::Io(e) => Some(e),
            StoreError::DuplicateTfq5Tensor => None,
        }
    }
}

impl From<Error> for StoreError {
    fn from(e: Error) -> Self {
        StoreError::Tfq5(e)
    }
}

impl From<TpError> for StoreError {
    fn from(e: TpError) -> Self {
        StoreError::Tp(e)
    }
}

impl From<std::io::Error> for StoreError {
    fn from(e: std::io::Error) -> Self {
        StoreError::Io(e)
    }
}

/// Strip the common HF/MLX prefixes and a trailing `.weight`
/// (tfq5_metal_store.zig:10 canonicalName).
pub fn canonical_name(raw: &[u8]) -> &[u8] {
    let mut s = raw;
    for p in [
        b"language_model.model.".as_slice(),
        b"model.language_model.",
        b"language_model.",
        b"model.",
    ] {
        if let Some(stripped) = s.strip_prefix(p) {
            s = stripped;
            break;
        }
    }
    if let Some(stripped) = s.strip_suffix(b".weight") {
        s = stripped;
    }
    s
}

fn header_matches(path: &Path, magic: u32, count_words: bool) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; 16];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes(hdr[i * 4..i * 4 + 4].try_into().expect("four bytes"));
    word(0) == magic && word(1) == tfq5_format::FORMAT_VERSION && (!count_words || word(2) > 0)
}

/// Whether `dir/pw_v5_tables.bin` exists with a valid PWV5 v5 header
/// (tfq5_metal_store.zig:23 hasTables).
pub fn has_tables(dir: &Path) -> bool {
    header_matches(&dir.join(TABLES), tfq5_format::MAGIC_PWV5, false)
}

/// Whether `dir` has the tables file and at least one dense `.tffp5` shard
/// (excluding `moe_L*`/`moe_mtp*`) (tfq5_metal_store.zig:35 hasDense).
pub fn has_dense(dir: &Path) -> bool {
    if !has_tables(dir) {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        if !entry.path().is_file() && !entry.path().is_symlink() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.ends_with(".tffp5") {
            continue;
        }
        if name.starts_with("moe_L") || name.starts_with("moe_mtp") {
            continue;
        }
        return true;
    }
    false
}

fn check_moe_shard(dir: &Path, fname: &str) -> Option<PathBuf> {
    let path = dir.join(fname);
    if header_matches(&path, tfq5_format::MAGIC_TFP5, true) {
        Some(path)
    } else {
        None
    }
}

/// `dir/moe_L{layer:02}.tffp5`, or the fallback `dir/layer_{layer:02}.tffp5`,
/// when present with the TFP5 v5 header (tfq5_metal_store.zig:67
/// findMoeShard).
pub fn find_moe_shard(dir: &Path, layer: usize) -> Option<PathBuf> {
    check_moe_shard(dir, &format!("moe_L{layer:02}.tffp5"))
        .or_else(|| check_moe_shard(dir, &format!("layer_{layer:02}.tffp5")))
}

/// Whether the layer's MoE shard exists (tfq5_metal_store.zig:78
/// hasMoeLayer).
pub fn has_moe_layer(dir: &Path, layer: usize) -> bool {
    find_moe_shard(dir, layer).is_some()
}

fn upload_shared(device: &Device, raw: &[u8]) -> Buffer {
    let mut b = device.buffer_with_len(raw.len().max(16));
    if !raw.is_empty() {
        b.bytes_mut()[..raw.len()].copy_from_slice(raw);
    }
    b
}

/// Load and validate `dir/pw_v5_tables.bin` into a shared Metal buffer
/// (tfq5_metal_store.zig:91 loadTables).
///
/// # Errors
/// The file's or the table's refusal.
pub fn load_tables(device: &Device, dir: &Path) -> Result<Buffer, StoreError> {
    let bytes = std::fs::read(dir.join(TABLES))?;
    tfq5_format::validate_pwv5_tables(&bytes)?;
    Ok(upload_shared(device, &bytes))
}

/// Owned Metal TFP5 dense shard collection with O(1) canonical tensor lookup
/// (tfq5_metal_store.zig:101 Tfp5MetalStore). Its teardown is its drop.
pub struct Tfp5MetalStore {
    tables: Buffer,
    buffers: Vec<Buffer>,
    tensors: HashMap<Vec<u8>, Weight>,
    bytes: usize,
}

impl Tfp5MetalStore {
    /// Every dense shard in `dir` and the tables loaded (tfq5_metal_store.zig
    /// :108 loadDir).
    ///
    /// # Errors
    /// A missing or invalid tables file, a shard's refusal, or a duplicate
    /// tensor.
    pub fn load_dir(device: &Device, dir: &Path) -> Result<Tfp5MetalStore, StoreError> {
        let tables = load_tables(device, dir)?;
        let mut store = Tfp5MetalStore {
            tables,
            buffers: Vec::new(),
            tensors: HashMap::new(),
            bytes: tfq5_format::ALIGN_16K,
        };
        let mut paths: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            if !entry.path().is_file() && !entry.path().is_symlink() {
                continue;
            }
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !name.ends_with(".tffp5") {
                continue;
            }
            if name.starts_with("moe_L") || name.starts_with("moe_mtp") {
                continue;
            }
            paths.push(entry.path());
        }
        paths.sort();
        if paths.is_empty() {
            return Err(StoreError::Tfq5(Error::InvalidTfq5Shard));
        }
        for p in &paths {
            store.add_file(device, p)?;
        }
        Ok(store)
    }

    /// Map, validate and upload one shard, then record each tensor's views
    /// (tfq5_metal_store.zig:137 addFile).
    ///
    /// # Errors
    /// The shard's refusal, a duplicate name, or a device/upload failure.
    pub fn add_file(&mut self, device: &Device, path: &Path) -> Result<(), StoreError> {
        let mut map = MappedFile::open(path)?;
        let result = self.add_mapped(device, &map);
        map.deinit();
        result
    }

    fn add_mapped(&mut self, device: &Device, map: &MappedFile) -> Result<(), StoreError> {
        // SAFETY: the mapping is read-only and lives in `map` for the whole
        // borrow; nothing here outlives it.
        let bytes = unsafe { std::slice::from_raw_parts(map.bytes, map.size) };
        let parsed = tfq5_format::validate_tfp5_shard(bytes)?;
        let h = parsed.header();
        let sc_raw = bytes
            .get(h.off_scales as usize..)
            .and_then(|s| s.get(..h.total_scale_halfs as usize * 2))
            .ok_or(Error::InvalidTfq5Shard)?;
        let susv_raw = bytes
            .get(h.off_su_sv as usize..h.off_weights as usize)
            .ok_or(Error::InvalidTfq5Shard)?;
        let w_raw = bytes
            .get(h.off_weights as usize..)
            .and_then(|s| s.get(..h.total_weight_words as usize * 4))
            .ok_or(Error::InvalidTfq5Shard)?;

        let b_sc = upload_shared(device, sc_raw);
        let b_susv = if !susv_raw.is_empty() {
            Some(upload_shared(device, susv_raw))
        } else {
            None
        };
        let b_w = upload_shared(device, w_raw);
        self.buffers.push(b_sc.clone());
        if let Some(b) = &b_susv {
            self.buffers.push(b.clone());
        }
        self.buffers.push(b_w.clone());
        self.bytes += sc_raw.len() + susv_raw.len() + w_raw.len();

        let lut_ref = Ref {
            buf: self.tables.clone(),
            off: LUT_FP16_OFFSET,
        };
        for m in parsed.metas() {
            let name = canonical_name(m.name_slice());
            if self.tensors.contains_key(name) {
                return Err(StoreError::DuplicateTfq5Tensor);
            }
            let mut rb_rates_ref = None;
            let mut rb_offs_ref = None;
            if m.is_mixed() {
                let rm = parsed.rowblk_meta(m).ok_or(Error::InvalidTfq5Shard)?;
                let rates = upload_shared(device, &rm.rates);
                let offs_bytes: Vec<u8> =
                    rm.word_offs.iter().flat_map(|v| v.to_le_bytes()).collect();
                let offs = upload_shared(device, &offs_bytes);
                self.buffers.push(rates.clone());
                self.buffers.push(offs.clone());
                self.bytes += rm.rates.len() + rm.word_offs.len() * 8;
                rb_rates_ref = Some(Ref { buf: rates, off: 0 });
                rb_offs_ref = Some(Ref { buf: offs, off: 0 });
            }
            let su = if m.has_su() {
                Some(Ref {
                    buf: b_susv.as_ref().ok_or(Error::InvalidTfq5Shard)?.clone(),
                    off: m.su_off as usize * 2,
                })
            } else {
                None
            };
            let sv = if m.has_sv() {
                Some(Ref {
                    buf: b_susv.as_ref().ok_or(Error::InvalidTfq5Shard)?.clone(),
                    off: m.sv_off as usize * 2,
                })
            } else {
                None
            };
            let weight = Weight {
                words: Ref {
                    buf: b_w.clone(),
                    off: usize::try_from(m.word_off * 4).map_err(|_| Error::InvalidTfq5Shard)?,
                },
                scales: Ref {
                    buf: b_sc.clone(),
                    off: m.sc_off as usize * 2,
                },
                lut_fp16: lut_ref.clone(),
                su,
                sv,
                rowblk_rates: rb_rates_ref,
                rowblk_word_offs: rb_offs_ref,
                n: m.r,
                k: m.c,
                rate_x2: m.rate_x2,
            };
            self.tensors.insert(name.to_vec(), weight);
        }
        Ok(())
    }

    /// A tensor by canonical name (tfq5_metal_store.zig:198 get).
    pub fn get(&self, name: &[u8]) -> Option<&Weight> {
        self.tensors.get(canonical_name(name))
    }

    /// The bytes this store holds resident (tfq5_metal_store.zig:202
    /// residentBytes).
    pub fn resident_bytes(&self) -> usize {
        self.bytes
    }
}

/// One MoE layer's Metal buffers and its kernel views
/// (tfq5_metal_store.zig:218 OwnedMoeLayer). Its teardown is its drop.
pub struct OwnedMoeLayer {
    pub layer: MoeLayer,
    pub w_buf: Buffer,
    pub s_buf: Buffer,
    pub susv_buf: Buffer,
    pub m_buf: Buffer,
    pub bytes: usize,
}

/// Load `moe_L{ll}.tffp5` for rank `rank` of `world`, validating every expert
/// and slicing to `[first, first + count)` (tfq5_metal_store.zig:236
/// loadMoeLayerRank).
///
/// # Errors
/// The TP split's, the shard's, the MoE metadata's, or the file's.
#[allow(clippy::too_many_arguments)]
pub fn load_moe_layer_rank(
    device: &Device,
    path: &Path,
    tables_buf: &Buffer,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    world: u32,
    rank: u32,
) -> Result<OwnedMoeLayer, StoreError> {
    let range = tfq_tp::compute_expert_range(num_experts, world, rank)?;
    let mut map = MappedFile::open(path)?;
    let result = load_moe_mapped(
        device,
        &map,
        tables_buf,
        num_experts,
        hidden,
        inter,
        range.start,
        range.count,
    );
    map.deinit();
    result
}

#[allow(clippy::too_many_arguments)]
fn load_moe_mapped(
    device: &Device,
    map: &MappedFile,
    tables_buf: &Buffer,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    first: u32,
    count: u32,
) -> Result<OwnedMoeLayer, StoreError> {
    // SAFETY: the mapping is read-only and lives in `map` for the whole
    // borrow; nothing here outlives it.
    let bytes = unsafe { std::slice::from_raw_parts(map.bytes, map.size) };
    let parsed = tfq5_format::validate_tfp5_shard(bytes)?;
    let metas = tfq5_mixed::build_moe_metas(&parsed, num_experts, hidden, inter, first, count)?;
    let h = parsed.header();
    let sc_raw = bytes
        .get(h.off_scales as usize..)
        .and_then(|s| s.get(..h.total_scale_halfs as usize * 2))
        .ok_or(Error::InvalidTfq5Shard)?;
    let susv_raw = bytes
        .get(h.off_su_sv as usize..h.off_weights as usize)
        .ok_or(Error::InvalidTfq5Shard)?;
    let w_raw = bytes
        .get(h.off_weights as usize..)
        .and_then(|s| s.get(..h.total_weight_words as usize * 4))
        .ok_or(Error::InvalidTfq5Shard)?;

    let w_buf = upload_shared(device, w_raw);
    let s_buf = upload_shared(device, sc_raw);
    let susv_buf = upload_shared(device, susv_raw);
    let meta_bytes: Vec<u8> = metas.iter().flat_map(|m| m.as_bytes()).collect();
    let m_buf = upload_shared(device, &meta_bytes);

    let layer = MoeLayer {
        words: Ref {
            buf: w_buf.clone(),
            off: 0,
        },
        scales: Ref {
            buf: s_buf.clone(),
            off: 0,
        },
        su_sv: Ref {
            buf: susv_buf.clone(),
            off: 0,
        },
        metas: Ref {
            buf: m_buf.clone(),
            off: 0,
        },
        lut_fp16: Ref {
            buf: tables_buf.clone(),
            off: LUT_FP16_OFFSET,
        },
        num_experts: count,
        expert_first: first,
        dims: hidden,
        inter,
    };
    Ok(OwnedMoeLayer {
        layer,
        w_buf,
        s_buf,
        susv_buf,
        m_buf,
        bytes: w_raw.len() + sc_raw.len() + susv_raw.len() + metas.len() * 80,
    })
}

#[cfg(test)]
mod tests {
    use crate::tfq5_fixtures::{moe_shard, one_tensor_shard};
    use crate::tfq5_format::build_canonical_pwv5;
    use tensorfold_metal::Gpu;

    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-tfq5-{tag}-{}-{now}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The name canonicalizes through every converter prefix and the
    /// `.weight` tail (tfq5_metal_store.zig:10).
    #[test]
    fn the_tensor_name_canonicalizes() {
        assert_eq!(
            canonical_name(b"model.layers.0.mlp.down_proj"),
            b"layers.0.mlp.down_proj"
        );
        assert_eq!(
            canonical_name(b"language_model.model.layers.0.mlp.down_proj.weight"),
            b"layers.0.mlp.down_proj"
        );
        assert_eq!(
            canonical_name(b"model.language_model.layers.0.mlp.down_proj.weight"),
            b"layers.0.mlp.down_proj"
        );
        assert_eq!(
            canonical_name(b"language_model.layers.0.mlp.down_proj"),
            b"layers.0.mlp.down_proj"
        );
        assert_eq!(
            canonical_name(b"layers.0.mlp.down_proj.weight"),
            b"layers.0.mlp.down_proj"
        );
    }

    /// A directory with the canonical tables and one dense and one MoE shard
    /// loads into the store, finds its tensors under any spelling, and slices
    /// the MoE layer for one rank (tfq5_metal_store.zig carries no test; this
    /// walk pins the loader end to end on the GPU).
    #[test]
    fn the_store_loads_tables_dense_and_moe_shards() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let dir = temp_dir("store");
        std::fs::write(dir.join(TABLES), build_canonical_pwv5()).unwrap();
        std::fs::write(dir.join("model-0001.tffp5"), one_tensor_shard()).unwrap();
        std::fs::write(dir.join("moe_L00.tffp5"), moe_shard()).unwrap();

        assert!(has_tables(&dir));
        assert!(has_dense(&dir));
        assert!(has_moe_layer(&dir, 0));
        assert!(!has_moe_layer(&dir, 1));

        let store = Tfp5MetalStore::load_dir(gpu.device(), &dir).unwrap();
        assert!(store.resident_bytes() > tfq5_format::ALIGN_16K);
        let w = store.get(b"layers.0.mlp.down_proj").unwrap();
        assert_eq!((w.n, w.k, w.rate_x2), (128, 128, 6));
        assert!(w.su.is_some() && w.sv.is_some() && !w.is_mixed());
        assert!(store.get(b"model.layers.0.mlp.down_proj.weight").is_some());
        assert!(store.get(b"absent").is_none());

        let path = find_moe_shard(&dir, 0).unwrap();
        let owned =
            load_moe_layer_rank(gpu.device(), &path, &store.tables, 1, 128, 128, 1, 0).unwrap();
        assert_eq!(owned.layer.num_experts, 1);
        assert_eq!(owned.layer.expert_first, 0);
        assert_eq!((owned.layer.dims, owned.layer.inter), (128, 128));
        assert!(owned.bytes > 0);

        // a world the expert count does not divide refuses
        assert!(matches!(
            load_moe_layer_rank(gpu.device(), &path, &store.tables, 1, 128, 128, 2, 0),
            Err(StoreError::Tp(TpError::UnalignedTpShard))
        ));

        // a corrupted shard is refused by add_file
        let bad = dir.join("bad.tffp5");
        let mut bytes = one_tensor_shard();
        bytes[0] ^= 1;
        std::fs::write(&bad, bytes).unwrap();
        assert!(matches!(
            Tfp5MetalStore::load_dir(gpu.device(), &dir),
            Err(StoreError::Tfq5(Error::InvalidTfq5Shard))
        ));
        std::fs::remove_file(&bad).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

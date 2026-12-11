//! CUDA TFQ5 MoE: the layer record, rank slicing, directory discovery and
//! the activation scratch rule.
//!
//! Port of `zig/src/cuda/tfq5_moe.zig` (421 lines), the host half so far:
//! `MoeLayer`, `expertSlice`, the shard discovery and `ActScratch`. The
//! device upload and the launches follow.

use std::path::{Path, PathBuf};
use tensorfold_core::tfq5_format::Error;

/// The tables file beside the shards.
pub const TABLES: &str = "pw_v5_tables.bin";

/// The device view of one TFQ5 routed MoE layer (tfq5_moe.zig:16 MoeLayer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeLayer {
    pub words: u64,
    pub scales: u64,
    pub su_sv: u64,
    pub metas: u64,
    pub lut_fp16: u64,
    pub dims: u32,
    pub inter: u32,
    pub experts: u32,
    pub first_expert: u32,
    pub total_experts: u32,
}

/// The `(first, count)` expert partition of EP-in-TP rank `rank` of `world`
/// (tfq5_moe.zig:103 expertSlice).
///
/// # Errors
/// A zero world or total, a rank outside it, or an empty partition.
pub fn expert_slice(total: usize, world: usize, rank: usize) -> Result<(usize, usize), Error> {
    if world == 0 || rank >= world || total == 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    let base_n = total / world;
    let rem = total % world;
    let first = rank * base_n + rank.min(rem);
    let count = base_n + usize::from(rank < rem);
    if count == 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    Ok((first, count))
}

/// Whether `dir/pw_v5_tables.bin` is present (tfq5_moe.zig:58 hasTables).
pub fn has_tables(dir: &Path) -> bool {
    dir.join(TABLES).is_file()
}

/// Whether `dir` holds the tables file and at least one non-MoE `.tffp5`
/// shard (tfq5_moe.zig:65 hasDense).
pub fn has_dense(dir: &Path) -> bool {
    if !has_tables(dir) {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        if !entry.path().is_file() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.ends_with(".tffp5") || name.starts_with("moe_L") {
            continue;
        }
        return true;
    }
    false
}

/// `dir/moe_L{layer:02}.tffp5`, or `dir/moe_L{layer}.tffp5`
/// (tfq5_moe.zig:80 findMoeShard).
pub fn find_moe_shard(dir: &Path, layer: usize) -> Option<PathBuf> {
    for name in [
        format!("moe_L{layer:02}.tffp5"),
        format!("moe_L{layer}.tffp5"),
    ] {
        let path = dir.join(name);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

/// Whether `dir` has the tables file and the layer's MoE shard
/// (tfq5_moe.zig:95 hasMoeLayer).
pub fn has_moe_layer(dir: &Path, layer: usize) -> bool {
    has_tables(dir) && find_moe_shard(dir, layer).is_some()
}

/// Why a scratch query fails: the geometry's, or no reserved scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScratchError {
    Tfq5(Error),
    Tfq5ScratchNotReserved,
}

impl std::fmt::Display for ScratchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScratchError::Tfq5(e) => e.fmt(f),
            ScratchError::Tfq5ScratchNotReserved => f.write_str("Tfq5ScratchNotReserved"),
        }
    }
}

impl std::error::Error for ScratchError {}

impl From<Error> for ScratchError {
    fn from(e: Error) -> Self {
        ScratchError::Tfq5(e)
    }
}

/// The reserved MoE activation scratch (tfq5_moe.zig:310 ActScratch).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActScratch {
    pub ptr: u64,
    pub elements: usize,
    pub fp32: bool,
}

impl ActScratch {
    /// Whole rows the scratch holds for `top` picks by `intermediate`
    /// (tfq5_moe.zig:314 rowCapacity).
    ///
    /// # Errors
    /// [`Error::InvalidTfq5Geometry`] for a zero pick or width, or
    /// [`ScratchError::Tfq5ScratchNotReserved`] when no row fits.
    pub fn row_capacity(&self, top: u32, intermediate: usize) -> Result<usize, ScratchError> {
        if top == 0 || intermediate == 0 {
            return Err(ScratchError::Tfq5(Error::InvalidTfq5Geometry));
        }
        let per_row = (top as usize)
            .checked_mul(intermediate)
            .ok_or(ScratchError::Tfq5(Error::Tfq5Overflow))?;
        let capacity = self.elements / per_row;
        if capacity == 0 {
            return Err(ScratchError::Tfq5ScratchNotReserved);
        }
        Ok(capacity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's own walk (tfq5_moe.zig:500): the staging capacity is the
    /// actual reserved element count, not the requested rows.
    #[test]
    fn expert_row_chunks_use_the_actual_staging_capacity() {
        let mut scratch = ActScratch {
            ptr: 0,
            elements: 4095,
            fp32: false,
        };
        assert_eq!(
            scratch.row_capacity(8, 512),
            Err(ScratchError::Tfq5ScratchNotReserved)
        );
        scratch.elements = 8191;
        assert_eq!(scratch.row_capacity(8, 512), Ok(1));
        scratch.elements = 8192;
        assert_eq!(scratch.row_capacity(8, 512), Ok(2));
        assert_eq!(
            scratch.row_capacity(0, 512),
            Err(ScratchError::Tfq5(Error::InvalidTfq5Geometry))
        );
    }

    /// The rank partition is even with the remainder on the first ranks,
    /// and an impossible split refuses (tfq5_moe.zig:103).
    #[test]
    fn the_expert_slice_splits_the_rank_range() {
        assert_eq!(expert_slice(256, 4, 0), Ok((0, 64)));
        assert_eq!(expert_slice(256, 4, 3), Ok((192, 64)));
        assert_eq!(expert_slice(10, 3, 0), Ok((0, 4)));
        assert_eq!(expert_slice(10, 3, 1), Ok((4, 3)));
        assert_eq!(expert_slice(10, 3, 2), Ok((7, 3)));
        assert_eq!(expert_slice(0, 3, 0), Err(Error::InvalidTfq5Geometry));
        assert_eq!(expert_slice(10, 0, 0), Err(Error::InvalidTfq5Geometry));
        assert_eq!(expert_slice(10, 3, 3), Err(Error::InvalidTfq5Geometry));
        // two experts over four ranks leaves ranks 2 and 3 empty
        assert_eq!(expert_slice(2, 4, 2), Err(Error::InvalidTfq5Geometry));
    }

    /// The discovery finds both shard spellings and needs the tables file
    /// (tfq5_moe.zig:58-100).
    #[test]
    fn the_shard_discovery_names_both_spellings() {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("tensorfold-tfq5-moe-{}-{now}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(TABLES), [0u8; 8]).unwrap();
        std::fs::write(dir.join("model-0001.tffp5"), [0u8; 8]).unwrap();
        std::fs::write(dir.join("moe_L00.tffp5"), [0u8; 8]).unwrap();
        std::fs::write(dir.join("moe_L7.tffp5"), [0u8; 8]).unwrap();

        assert!(has_tables(&dir));
        assert!(has_dense(&dir));
        assert!(find_moe_shard(&dir, 0).unwrap().ends_with("moe_L00.tffp5"));
        assert!(find_moe_shard(&dir, 7).unwrap().ends_with("moe_L7.tffp5"));
        assert!(find_moe_shard(&dir, 1).is_none());
        assert!(has_moe_layer(&dir, 0));
        assert!(!has_moe_layer(&dir, 1));

        std::fs::remove_file(dir.join(TABLES)).unwrap();
        assert!(!has_tables(&dir));
        assert!(!has_dense(&dir));
        assert!(!has_moe_layer(&dir, 0));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

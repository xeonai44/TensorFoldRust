//! BF16 dense MTP weights for SenseNova Loop, packed in the target's lane
//! format.
//!
//! Port of the pure host planning half of
//! `zig/src/families/qwen3_5/cuda_mtp_dense.zig` (lines 1-84): shard open,
//! duplicate detection, norm/projection validation and the resident/staging
//! allocation plan. The device load stays a device gap.

use std::io::Read;
use std::path::{Path, PathBuf};

use tensorfold_core::safetensors::Header;
use tensorfold_core::DType;

use crate::cuda_mtp_dense_file::{self, Location};
use crate::cuda_mtp_weights::{
    checked_add, checked_aligned, checked_mul, dense_tensors, validate_geometry, AllocationPlan,
    MtpError,
};

struct Shards {
    headers: Vec<Header>,
}

fn read_header(path: &Path) -> Result<Header, MtpError> {
    let mut file = std::fs::File::open(path).map_err(|_| MtpError::Io)?;
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).map_err(|_| MtpError::Io)?;
    let len = u64::from_le_bytes(prefix) as usize;
    if len > 100_000_000 {
        return Err(MtpError::BadSafetensors);
    }
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf).map_err(|_| MtpError::Io)?;
    let text = std::str::from_utf8(&buf).map_err(|_| MtpError::BadSafetensors)?;
    let meta_len = file
        .metadata()
        .map_err(|_| MtpError::Io)?
        .len() as usize;
    if meta_len < 8 + len {
        return Err(MtpError::BadSafetensors);
    }
    let data_len = meta_len - 8 - len;
    tensorfold_core::safetensors::parse_header(text, data_len)
        .map_err(|_| MtpError::BadSafetensors)
}

fn safetensors_in(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .map(|n| n.to_string_lossy().ends_with(".safetensors"))
                        .unwrap_or(false)
                        && p.is_file()
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    files
}

fn open(dir: &Path) -> Result<Shards, MtpError> {
    let loc = cuda_mtp_dense_file::discover(dir)?;
    let paths = match loc {
        Location::Root => vec![dir.join("mtp.safetensors")],
        Location::Child => safetensors_in(&dir.join("mtp")),
        Location::Direct => safetensors_in(dir),
    };
    let mut headers = Vec::with_capacity(paths.len());
    for path in paths {
        headers.push(read_header(&path)?);
    }
    Ok(Shards { headers })
}

impl Shards {
    fn has(&self, name: &str) -> bool {
        self.headers.iter().any(|h| h.contains_key(name))
    }

    fn head_tensor(&self, name: &str) -> Result<(DType, Vec<usize>), MtpError> {
        let mut found: Option<(DType, Vec<usize>)> = None;
        for shard in &self.headers {
            let Some(e) = shard.get(name) else {
                continue;
            };
            if found.is_some() {
                return Err(MtpError::DuplicateTensor);
            }
            found = Some((e.dtype, e.shape.clone()));
        }
        found.ok_or(MtpError::MissingTensor)
    }
}

fn packed_bytes(rows: usize, cols: usize) -> Result<usize, MtpError> {
    let padded = checked_mul(checked_add(rows, 127)? / 128, 128)?;
    checked_aligned(checked_mul(checked_mul(padded, cols)?, 2)?)
}

fn norm_bytes(shards: &Shards, name: &str, n: usize) -> Result<usize, MtpError> {
    let (dtype, shape) = shards.head_tensor(name)?;
    let _ = cuda_mtp_dense_file::raw_norm(dtype, &shape, n, true)?;
    checked_aligned(checked_mul(n, 2)?)
}

fn plan(shards: &Shards, g: &crate::cuda_sm110::Geometry) -> Result<AllocationPlan, MtpError> {
    validate_geometry(g)?;
    let mut bytes = AllocationPlan {
        resident: 0,
        staging: 0,
    };
    for spec in dense_tensors(g) {
        let [n, k] = spec.shape;
        if spec.rank == 1 {
            bytes.resident = checked_add(bytes.resident, norm_bytes(shards, spec.name, n)?)?;
            continue;
        }
        let (dtype, shape) = shards.head_tensor(spec.name)?;
        cuda_mtp_dense_file::projection(dtype, &shape, n, k)?;
        let parts: usize = if spec.split_fc { 2 } else { 1 };
        let cols = k / parts;
        let packed = packed_bytes(n, cols)?;
        bytes.resident =
            checked_add(bytes.resident, checked_mul(parts, packed)?)?;
        bytes.staging = bytes
            .staging
            .max(checked_mul(checked_mul(n, cols)?, 2)?);
    }
    if shards.has("mtp.main_norm.weight") {
        bytes.resident = checked_add(
            bytes.resident,
            norm_bytes(shards, "mtp.main_norm.weight", g.hidden)?,
        )?;
    }
    Ok(bytes)
}

/// Upstream: `cuda_mtp_dense.zig:73  pub fn allocationPlan`.
///
/// # Errors
/// The discovery, header or validation refusal.
pub fn allocation_plan(
    g: &crate::cuda_sm110::Geometry,
    dir: &Path,
) -> Result<AllocationPlan, MtpError> {
    let shards = open(dir)?;
    plan(&shards, g)
}

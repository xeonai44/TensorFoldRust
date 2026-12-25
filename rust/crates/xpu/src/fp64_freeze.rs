//! Frozen GEMM input capture/replay for FP64 probes (XPU_FP64_SAVE_X /
//! XPU_FP64_LOAD_X directories).
//!
//! Port of `zig/src/xpu/fp64_freeze.zig` (122 lines). The GPU copy into the
//! replay buffers and file descriptors stay hardware/FFI; the header format,
//! correction size and path naming are ported.

use crate::qwen27;
use crate::qwen27_config;

/// Upstream: `fp64_freeze.zig:14  const MAGIC`.
pub const MAGIC: u64 = 0x4650_5a49_5f46_3634; // FPZI_F64
/// Upstream: `fp64_freeze.zig:15  const HEADER`.
pub const HEADER: usize = 32;

/// Upstream: `fp64_freeze.zig:18  pub fn corrBytes`.
pub fn corr_bytes(tp: u32) -> usize {
    let sh = qwen27_config::tp_shape_for(tp);
    let h_cols = qwen27_config::HIDDEN.max(sh.ff as usize).max(sh.od as usize);
    qwen27::max_rows() as usize * qwen27::g_stride(h_cols / 64) * 2
}

/// Upstream: `fp64_freeze.zig:24  fn pathOf`.
pub fn path_of(dir: &str, layer: usize, site: u32) -> String {
    format!("{dir}/fp64_l{layer}_s{site}.bin")
}

/// The frozen file's 32-byte header fields.
///
/// Upstream: `fp64_freeze.zig:67  fn save`'s writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub magic: u64,
    pub rows: u32,
    pub k: u32,
    pub corr_bytes: u64,
    pub reserved: u64,
}

impl Header {
    pub fn to_bytes(&self) -> [u8; HEADER] {
        let mut b = [0u8; HEADER];
        b[0..8].copy_from_slice(&self.magic.to_le_bytes());
        b[8..12].copy_from_slice(&self.rows.to_le_bytes());
        b[12..16].copy_from_slice(&self.k.to_le_bytes());
        b[16..24].copy_from_slice(&self.corr_bytes.to_le_bytes());
        b[24..32].copy_from_slice(&self.reserved.to_le_bytes());
        b
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Header> {
        if bytes.len() < HEADER {
            return None;
        }
        Some(Header {
            magic: u64::from_le_bytes(bytes[0..8].try_into().ok()?),
            rows: u32::from_le_bytes(bytes[8..12].try_into().ok()?),
            k: u32::from_le_bytes(bytes[12..16].try_into().ok()?),
            corr_bytes: u64::from_le_bytes(bytes[16..24].try_into().ok()?),
            reserved: u64::from_le_bytes(bytes[24..32].try_into().ok()?),
        })
    }
}

/// Validates a replay file's bytes for the expected geometry.
///
/// Upstream: `fp64_freeze.zig:91  pub fn prepare`'s `BadFrozenInput` checks.
pub fn check_replay(
    bytes: &[u8],
    t_rows: usize,
    k: usize,
    tp: u32,
) -> Result<Header, FrozenInputError> {
    let Some(h) = Header::from_bytes(bytes) else {
        return Err(FrozenInputError::BadFrozenInput);
    };
    let cb = corr_bytes(tp);
    let xb = t_rows * k * 2;
    if h.magic != MAGIC
        || h.rows as usize != t_rows
        || h.k as usize != k
        || h.corr_bytes as usize != cb
        || bytes.len() != HEADER + xb + 2 * cb
    {
        return Err(FrozenInputError::BadFrozenInput);
    }
    Ok(h)
}

/// Upstream: `fp64_freeze.zig`'s named errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrozenInputError {
    FrozenInputModeConflict,
    FrozenInputMissing,
    FrozenInputReadFailed,
    FrozenInputWriteFailed,
    BadFrozenInput,
}

impl std::fmt::Display for FrozenInputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for FrozenInputError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: frozen probe headers round-trip and refuse wrong
    /// geometry or magic.
    #[test]
    fn frozen_probe_headers_round_trip_and_refuse_wrong_geometry_or_magic() {
        let tp = 1;
        let cb = corr_bytes(tp);
        assert_eq!(cb, qwen27::max_rows() as usize * qwen27::g_stride(17408 / 64) * 2);
        let t_rows = 1;
        let k = 64;
        let xb = t_rows * k * 2;
        let h = Header {
            magic: MAGIC,
            rows: t_rows as u32,
            k: k as u32,
            corr_bytes: cb as u64,
            reserved: 0,
        };
        let mut bytes = vec![0u8; HEADER + xb + 2 * cb];
        bytes[..HEADER].copy_from_slice(&h.to_bytes());
        assert_eq!(check_replay(&bytes, t_rows, k, tp), Ok(h));
        assert_eq!(
            check_replay(&bytes, t_rows, k + 1, tp),
            Err(FrozenInputError::BadFrozenInput)
        );
        bytes[0] ^= 1;
        assert_eq!(
            check_replay(&bytes, t_rows, k, tp),
            Err(FrozenInputError::BadFrozenInput)
        );
        assert_eq!(
            path_of("/tmp/x", 3, 2),
            "/tmp/x/fp64_l3_s2.bin"
        );
    }
}

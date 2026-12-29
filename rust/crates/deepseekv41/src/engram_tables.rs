//! Neutral table identities for resident separate arrays and packed per-rank
//! rows.
//!
//! Port of `zig/src/families/deepseek_v41/engram_tables.zig` (27 lines).
//! Uses the full [`crate::pack`] registry (`pack.zig`'s `Pack`/`Info`) so the
//! packer and manifest read the same tensor records as upstream; the earlier
//! header-only duplicate of `Pack`/`Info` was replaced.

use tensorfold_core::DType;

use crate::pack::{Info, Pack};

/// Why a table identity is refused (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEngramTable,
    MissingTensor,
    BadSafetensors,
    DuplicateTensor,
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidEngramTable => "InvalidEngramTable",
            Error::MissingTensor => "MissingTensor",
            Error::BadSafetensors => "BadSafetensors",
            Error::DuplicateTensor => "DuplicateTensor",
            Error::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for Error {}

fn map_pack_error(e: crate::pack::Error) -> Error {
    match e {
        crate::pack::Error::MissingTensor => Error::MissingTensor,
        crate::pack::Error::DuplicateTensor => Error::DuplicateTensor,
        _ => Error::BadSafetensors,
    }
}

/// Upstream: `engram_tables.zig:5  pub const Plan`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub layer: u32,
    pub rows: u64,
    pub weight: Info,
    pub scale: Info,
}

impl Plan {
    /// Upstream: `engram_tables.zig:10  Plan.fromPack`.
    ///
    /// # Errors
    /// [`Error::InvalidEngramTable`] for zero/too-wide rows or a weight/scale
    /// that is not `F8_E4M3 [rows,256]` / `F8_E8M0 [rows,8]`, or a pack
    /// refusal.
    pub fn from_pack(pack: &Pack, layer: u32, rows: u64) -> Result<Plan, Error> {
        if rows == 0 || rows > u64::from(u32::MAX) {
            return Err(Error::InvalidEngramTable);
        }
        let weight = pack
            .need(&format!("layers.{layer}.engram.embed.weight"))
            .map_err(map_pack_error)?;
        let scale = pack
            .need(&format!("layers.{layer}.engram.embed.scale"))
            .map_err(map_pack_error)?;
        let r = usize::try_from(rows).map_err(|_| Error::InvalidEngramTable)?;
        if !weight.is(DType::F8E4M3, &[r, 256]) || !scale.is(DType::F8E8M0, &[r, 8]) {
            return Err(Error::InvalidEngramTable);
        }
        Ok(Plan {
            layer,
            rows,
            weight,
            scale,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: engram_tables.zig:20 "separate rowwise scales use eight
    /// entries per row, not a matrix scale grid".
    #[test]
    fn separate_rowwise_scales_use_eight_entries_per_row_not_matrix_grid() {
        let mut p = Pack::new();
        p.add_header(
            "table",
            r#"{"layers.1.engram.embed.weight":{"dtype":"F8_E4M3","shape":[4,256],"data_offsets":[0,1024]},"layers.1.engram.embed.scale":{"dtype":"F8_E8M0","shape":[4,8],"data_offsets":[1024,1056]}}"#,
            1056,
        )
        .unwrap();
        let plan = Plan::from_pack(&p, 1, 4).unwrap();
        assert_eq!(plan.layer, 1);
        assert_eq!(plan.rows, 4);
        assert_eq!(plan.weight.nbytes, 1024);
        assert_eq!(plan.scale.nbytes, 32);
        assert_eq!(Plan::from_pack(&p, 1, 5), Err(Error::InvalidEngramTable));
    }

    /// Port-added: a missing tensor and a matrix-grid scale shape are refused.
    #[test]
    fn port_added_missing_tensor_and_grid_scale() {
        let mut p = Pack::new();
        p.add_header(
            "table",
            r#"{"layers.1.engram.embed.weight":{"dtype":"F8_E4M3","shape":[4,256],"data_offsets":[0,1024]},"layers.1.engram.embed.scale":{"dtype":"F8_E8M0","shape":[8,4],"data_offsets":[1024,1056]}}"#,
            1056,
        )
        .unwrap();
        assert_eq!(Plan::from_pack(&p, 1, 4), Err(Error::InvalidEngramTable));
        assert_eq!(Plan::from_pack(&p, 2, 4), Err(Error::MissingTensor));
    }
}

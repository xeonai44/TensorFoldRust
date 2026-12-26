//! Neutral table identities for resident separate arrays and packed per-rank
//! rows.
//!
//! Port of `zig/src/families/deepseek_v41/engram_tables.zig` (27 lines).
//! Upstream reads a [`pack.zig`] [`Pack`], whose header parser is the
//! safetensors crate's; here a minimal header-only [`Pack`] keeps the same
//! dtype/shape checks so the identity rules are host-testable without the
//! full pack folder reader.

use std::collections::BTreeMap;

use serde_json::Value;

/// The safetensors element type names this module compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F8E4M3,
    F8E8M0,
    Other,
}

impl DType {
    fn parse(name: &str) -> Result<DType, Error> {
        match name {
            "F8_E4M3" => Ok(DType::F8E4M3),
            "F8_E8M0" => Ok(DType::F8E8M0),
            "" => Err(Error::BadSafetensors),
            _ => Ok(DType::Other),
        }
    }
}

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

/// One stored tensor's header identity (`pack.zig:15  Info`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Info {
    pub file: u32,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub start: u64,
    pub nbytes: u64,
}

impl Info {
    /// Upstream: `pack.zig:25  Info.is`.
    #[must_use]
    pub fn is(&self, dtype: DType, shape: &[usize]) -> bool {
        self.dtype == dtype && self.shape == shape
    }
}

/// A header-only pack folder registry: the subset of `pack.zig`'s `Pack`
/// `engram_tables.zig` needs (`addHeader`, `need`).
#[derive(Clone, Debug, Default)]
pub struct Pack {
    pub files: Vec<String>,
    pub names: BTreeMap<String, Info>,
}

impl Pack {
    #[must_use]
    pub fn new() -> Pack {
        Pack::default()
    }

    /// Upstream: `pack.zig:122  Pack.addHeader`: parse the shard header JSON
    /// (tensor name -> dtype, shape, data_offsets) and register each tensor.
    ///
    /// # Errors
    /// [`Error::BadSafetensors`] for malformed JSON or offsets past
    /// `data_len`, [`Error::DuplicateTensor`] for a repeated name.
    pub fn add_header(
        &mut self,
        file_name: &str,
        json: &str,
        data_len: u64,
    ) -> Result<(), Error> {
        let value: Value = serde_json::from_str(json).map_err(|_| Error::BadSafetensors)?;
        let obj = value.as_object().ok_or(Error::BadSafetensors)?;
        let id = self.files.len() as u32;
        let mut parsed = Vec::new();
        for (name, entry) in obj {
            if name == "__metadata__" {
                continue;
            }
            let e = entry.as_object().ok_or(Error::BadSafetensors)?;
            let dtype = DType::parse(
                e.get("dtype")
                    .and_then(Value::as_str)
                    .ok_or(Error::BadSafetensors)?,
            )?;
            let shape_arr = e
                .get("shape")
                .and_then(Value::as_array)
                .ok_or(Error::BadSafetensors)?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for d in shape_arr {
                shape.push(d.as_u64().ok_or(Error::BadSafetensors)? as usize);
            }
            let offsets = e
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or(Error::BadSafetensors)?;
            if offsets.len() != 2 {
                return Err(Error::BadSafetensors);
            }
            let begin = offsets[0].as_u64().ok_or(Error::BadSafetensors)?;
            let end = offsets[1].as_u64().ok_or(Error::BadSafetensors)?;
            if end < begin || end > data_len {
                return Err(Error::BadSafetensors);
            }
            if self.names.contains_key(name) {
                return Err(Error::DuplicateTensor);
            }
            parsed.push((
                name.clone(),
                Info {
                    file: id,
                    dtype,
                    shape,
                    start: begin,
                    nbytes: end - begin,
                },
            ));
        }
        self.files.push(file_name.to_owned());
        for (name, info) in parsed {
            if self.names.insert(name, info).is_some() {
                return Err(Error::DuplicateTensor);
            }
        }
        Ok(())
    }

    /// Upstream: `pack.zig:186  Pack.need`: a required tensor; a missing name
    /// is refused.
    ///
    /// # Errors
    /// [`Error::MissingTensor`].
    pub fn need(&self, name: &str) -> Result<Info, Error> {
        self.names.get(name).cloned().ok_or(Error::MissingTensor)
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
        let weight = pack.need(&format!("layers.{layer}.engram.embed.weight"))?;
        let scale = pack.need(&format!("layers.{layer}.engram.embed.scale"))?;
        let r = rows as usize;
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
        assert_eq!(
            Plan::from_pack(&p, 1, 5),
            Err(Error::InvalidEngramTable)
        );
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
        assert_eq!(
            Plan::from_pack(&p, 1, 4),
            Err(Error::InvalidEngramTable)
        );
        assert_eq!(Plan::from_pack(&p, 2, 4), Err(Error::MissingTensor));
    }
}

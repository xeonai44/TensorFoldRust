//! Strict matrix descriptions, legacy-field agreement and rotation names
//! from FORMAT.md 4376bd61.
//!
//! Port of `zig/src/core/exlr8_descriptions.zig` (97 lines).

use serde_json::Value;
use tensorfold_safetensors::{DType, Tensor};

use crate::exlr8_codebooks::{Codebook, Trellis};
use crate::exlr8_dense::{Format, Record, Side};
use crate::exlr8_metadata::{self as meta, Error as MetaError, View};

/// The descriptions' refusals (their own set over the metadata's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadExlr8Record,
    Exlr8V4DescriptionInV2,
    MissingExlr8Description,
    Exlr8DescriptionWithoutMatrix,
    Exlr8LegacyDisagreement,
    UnsupportedExlr8DescriptionKey,
    UnsupportedExlr8Format,
    UnsupportedExlr8Side,
    BadExlr8Unit,
    UnsupportedExlr8Solve,
    BadExlr8Rotation,
    BadExlr8RowTrellis,
    Metadata,
    Codebooks,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadExlr8Record => "BadExlr8Record",
            Error::Exlr8V4DescriptionInV2 => "Exlr8V4DescriptionInV2",
            Error::MissingExlr8Description => "MissingExlr8Description",
            Error::Exlr8DescriptionWithoutMatrix => "Exlr8DescriptionWithoutMatrix",
            Error::Exlr8LegacyDisagreement => "Exlr8LegacyDisagreement",
            Error::UnsupportedExlr8DescriptionKey => "UnsupportedExlr8DescriptionKey",
            Error::UnsupportedExlr8Format => "UnsupportedExlr8Format",
            Error::UnsupportedExlr8Side => "UnsupportedExlr8Side",
            Error::BadExlr8Unit => "BadExlr8Unit",
            Error::UnsupportedExlr8Solve => "UnsupportedExlr8Solve",
            Error::BadExlr8Rotation => "BadExlr8Rotation",
            Error::BadExlr8RowTrellis => "BadExlr8RowTrellis",
            Error::Metadata => "Metadata",
            Error::Codebooks => "Codebooks",
        })
    }
}

impl std::error::Error for Error {}

impl From<MetaError> for Error {
    fn from(_: MetaError) -> Self {
        Error::Metadata
    }
}

impl From<crate::exlr8_codebooks::Error> for Error {
    fn from(_: crate::exlr8_codebooks::Error) -> Self {
        Error::Codebooks
    }
}

/// The eight int64 words of a record tensor (exlr8_descriptions.zig:8).
///
/// # Errors
/// [`Error::BadExlr8Record`] unless it is an i64\[8\].
pub fn fields(t: &Tensor<'_>) -> Result<[i64; 8], Error> {
    if !t.is(DType::I64, &[8]) {
        return Err(Error::BadExlr8Record);
    }
    let mut out = [0i64; 8];
    for (i, v) in out.iter_mut().enumerate() {
        *v = i64::from_le_bytes(t.data[8 * i..][..8].try_into().expect("8 bytes"));
    }
    Ok(out)
}

/// The record of `name`, from the v4 description table when the file has one,
/// every described matrix reconciled with its words
/// (exlr8_descriptions.zig:14).
///
/// # Errors
/// A missing description or matrix, a disagreement, or the description's own
/// refusal.
pub fn parse(view: &View<'_>, name: &str, tensor: &Tensor<'_>) -> Result<Record, Error> {
    let values = fields(tensor)?;
    if !view.meta.contains_key("matrices") {
        return Record::parse(tensor).map_err(|_| Error::BadExlr8Record);
    }
    if meta::string(view.meta.get("format"))? != "exlr8-v4" {
        return Err(Error::Exlr8V4DescriptionInV2);
    }
    let document = view.metadata_json("matrices")?;
    let descriptions = meta::object(Some(&document))?;
    for key in view.names.keys() {
        if let Some(base) = key.strip_suffix(".record")
            && !descriptions.contains_key(base)
        {
            return Err(Error::MissingExlr8Description);
        }
    }
    for (key, value) in descriptions {
        let record = view
            .get(&format!("{key}.record"))
            .ok_or(Error::Exlr8DescriptionWithoutMatrix)?;
        let _ = reconcile(&description(view, value)?, fields(&record)?)?;
    }
    let described = description(
        view,
        descriptions.get(name).ok_or(Error::MissingExlr8Description)?,
    )?;
    reconcile(&described, values)
}

/// The described record with the legacy words' shapes, refusing a disagreement
/// (exlr8_descriptions.zig:31).
fn reconcile(described: &Record, values: [i64; 8]) -> Result<Record, Error> {
    let mut r = *described;
    r.out = usize::try_from(values[1]).map_err(|_| Error::BadExlr8Record)?;
    r.r#in = usize::try_from(values[2]).map_err(|_| Error::BadExlr8Record)?;
    let expected = [
        if r.format == Format::Int8 {
            0
        } else {
            i64::from(r.format as u8)
        },
        values[1],
        values[2],
        if r.halves & 1 != 0 || values[3] < 0 {
            -i64::from(r.halves)
        } else {
            i64::from(r.k)
        },
        r.side as i64,
        r.channels as i64,
        i64::from(r.rotation),
        i64::from(r.solve),
    ];
    for (i, (actual, wanted)) in values.iter().zip(expected).enumerate() {
        if i != 1 && i != 2 && *actual != 0 && *actual != wanted {
            return Err(Error::Exlr8LegacyDisagreement);
        }
    }
    if r.r#in == 0 || r.out == 0 {
        return Err(Error::BadExlr8Record);
    }
    Ok(r)
}

/// One matrix's description object as a record
/// (exlr8_descriptions.zig:42).
fn description(view: &View<'_>, value: &Value) -> Result<Record, Error> {
    let obj = meta::object(Some(value))?;
    for key in obj.keys() {
        if !["format", "side", "unit", "rotation", "solve"].contains(&key.as_str()) {
            return Err(Error::UnsupportedExlr8DescriptionKey);
        }
    }
    let mut r = Record {
        format: Format::Fp32,
        ..Record::DEFAULT
    };
    let format = meta::string(obj.get("format"))?;
    if format.starts_with("trellis ") || format.starts_with("row-trellis ") {
        let row = format.starts_with("row-");
        let t = Trellis::parse(&format[if row { 12 } else { 8 }..], Codebook::PmcgxF16)?;
        r.format = if row {
            Format::RowTrellis
        } else {
            Format::Trellis
        };
        r.halves = t.halves;
        r.k = t.halves / 2;
    } else if let Some(group) = format.strip_prefix("int8 g") {
        r.format = Format::Int8;
        r.group = group.parse().map_err(|_| Error::UnsupportedExlr8Format)?;
        if r.group < 16 || r.group > 128 || !r.group.is_power_of_two() {
            return Err(Error::UnsupportedExlr8Format);
        }
    } else {
        let names = [
            "int4 g32",
            "mxfp8",
            "fp8 b128",
            "fp8 row",
            "bf16",
            "fp32",
            "fp8 b32",
        ];
        let formats = [
            Format::Int4,
            Format::Mxfp8,
            Format::Fp8Block,
            Format::Fp8Row,
            Format::Bf16,
            Format::Fp32,
            Format::Fp8B32,
        ];
        let found = names
            .iter()
            .zip(formats)
            .find(|(text, _)| text.as_bytes() == format.as_bytes())
            .map(|(_, f)| f);
        r.format = found.ok_or(Error::UnsupportedExlr8Format)?;
    }
    let side = meta::string(obj.get("side"))?;
    r.side = if side == "replicated" {
        Side::Replicated
    } else if side == "out" {
        Side::Output
    } else if side == "in" {
        Side::Input
    } else {
        return Err(Error::UnsupportedExlr8Side);
    };
    if let Some(unit) = obj.get("unit") {
        let n = unit.as_i64().ok_or(Error::BadExlr8Unit)?;
        if r.side == Side::Replicated || n <= 0 {
            return Err(Error::BadExlr8Unit);
        }
        r.channels = usize::try_from(n).map_err(|_| Error::BadExlr8Unit)?;
    } else if r.side != Side::Replicated {
        return Err(Error::BadExlr8Unit);
    }
    let solve = meta::string(obj.get("solve"))?;
    r.solve = if solve == "hessian" {
        1
    } else if solve == "rtn" || solve == "copy" {
        0
    } else {
        return Err(Error::UnsupportedExlr8Solve);
    };
    if let Some(rotation) = obj.get("rotation") {
        if r.format != Format::Trellis && r.format != Format::RowTrellis {
            return Err(Error::BadExlr8Rotation);
        }
        let name = meta::string(Some(rotation))?;
        if name != "own" {
            let rotations = match view.meta.get("rotations") {
                Some(v) => meta::string(Some(v))?.to_owned(),
                None => "attn_in,q_resid,mlp_in".to_owned(),
            };
            let mut index: u8 = 1;
            let mut found = false;
            for text in rotations.split(',') {
                if name == text.trim_matches(' ') {
                    r.rotation = index;
                    found = true;
                    break;
                }
                index = index.checked_add(1).ok_or(Error::BadExlr8Rotation)?;
            }
            if !found {
                return Err(Error::BadExlr8Rotation);
            }
        }
    }
    if r.format == Format::RowTrellis && (r.side != Side::Output || r.channels != 1) {
        return Err(Error::BadExlr8RowTrellis);
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exlr8_fixture::{record, view, Item};
    use serde_json::json;

    /// The words read as a record and the word check keeps their shape
    /// (exlr8_descriptions.zig:8-31).
    #[test]
    fn the_fields_and_record_read() {
        let bytes = record([7, 2, 32, 0, 0, 0, 0, 0]);
        let t = Tensor {
            dtype: DType::I64,
            shape: &[8],
            data: &bytes,
        };
        assert_eq!(fields(&t).unwrap(), [7, 2, 32, 0, 0, 0, 0, 0]);
        assert_eq!(
            fields(&Tensor { shape: &[7], ..t }).err(),
            Some(Error::BadExlr8Record)
        );
        let r = Record::parse(&t).unwrap();
        assert_eq!(reconcile(&r, fields(&t).unwrap()).unwrap(), r);
        // a disagreeing legacy word refuses
        let mut words = fields(&t).unwrap();
        words[0] = 5;
        assert_eq!(
            reconcile(&r, words).err(),
            Some(Error::Exlr8LegacyDisagreement)
        );
    }

    /// A v4 description table names every matrix and reads its keys
    /// (exlr8_descriptions.zig:14-97).
    #[test]
    fn the_description_table_reads() {
        let rec = record([1, 16384, 2048, 2, 1, 256, 0, 1]);
        let payload = [0u8; 8];
        let matrices = json!({
            "m": {"format": "trellis k2", "side": "out", "unit": 256, "rotation": "own", "solve": "hessian"}
        });
        let metadata = json!({
            "format": "exlr8-v4",
            "model": "GlmMoeDsaForCausalLM",
            "matrices": matrices.to_string(),
        });
        let v = view(
            &metadata,
            &[
                Item { name: "m.record", dtype: "I64", shape: &[8], bytes: &rec },
                Item { name: "m.trellis", dtype: "U8", shape: &[8], bytes: &payload },
            ],
        )
        .unwrap();
        let t = v.get("m.record").unwrap();
        let r = parse(&v, "m", &t).unwrap();
        assert_eq!(r.format, Format::Trellis);
        // "trellis k2" is two halves a k: four halves
        assert_eq!(r.halves, 4);
        assert_eq!(r.k, 2);
        assert_eq!(r.side, Side::Output);
        assert_eq!(r.channels, 256);
        assert_eq!(r.solve, 1);
        // an unknown key refuses
        let bad = json!({"format": "fp32", "side": "replicated", "solve": "rtn", "nope": 1});
        let metadata = json!({
            "format": "exlr8-v4",
            "model": "GlmMoeDsaForCausalLM",
            "matrices": json!({"m": bad}).to_string(),
        });
        let v = view(
            &metadata,
            &[Item { name: "m.record", dtype: "I64", shape: &[8], bytes: &rec }],
        )
        .unwrap();
        assert_eq!(
            parse(&v, "m", &v.get("m.record").unwrap()).err(),
            Some(Error::UnsupportedExlr8DescriptionKey)
        );
    }
}

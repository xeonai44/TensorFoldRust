//! Width-selected dense matrices and row ranges of large split matrices
//! retain the full record shape.
//!
//! Port of `zig/src/core/exlr8_dense_files.zig` (58 lines): the split matrix.
//! `selected` waits on the profiles document of the experts cluster.

use crate::exlr8_dense::{self as d, Error, Format, Matrix, Record, Side};
use crate::exlr8_descriptions;
use crate::exlr8_metadata::{self as meta, View};

/// A large matrix stored as row ranges of one full record
/// (exlr8_dense_files.zig:24 Split).
pub struct Split<'a> {
    pub full: Record,
    pub first: usize,
    pub end: usize,
    pub parts: usize,
    pub matrix: Matrix<'a>,
}

impl<'a> Split<'a> {
    /// The split matrix named `name`, its rows range and part count read from
    /// the file's metadata (exlr8_dense_files.zig:30).
    ///
    /// # Errors
    /// A missing record, the description's refusal, a malformed range or
    /// part count, or a sharded input side on a format that needs row-major
    /// data.
    pub fn from_view(view: &'a View<'a>, name: &str) -> Result<Split<'a>, Error> {
        let tensor = view
            .get(&format!("{name}.record"))
            .ok_or(Error::MissingExlr8Tensor)?;
        let full = descriptions::parse(view, name, &tensor)?;
        let rows = meta::string(view.meta.get("rows"))?;
        let mut range = rows.split('-');
        let first: usize = range
            .next()
            .ok_or(Error::BadExlr8Split)?
            .parse()
            .map_err(|_| Error::BadExlr8Split)?;
        let end: usize = range
            .next()
            .ok_or(Error::BadExlr8Split)?
            .parse()
            .map_err(|_| Error::BadExlr8Split)?;
        let parts: usize = meta::string(view.meta.get("parts"))?
            .parse()
            .map_err(|_| Error::BadExlr8Split)?;
        if range.next().is_some() || first % 128 != 0 || first >= end || end > full.out || parts == 0
        {
            return Err(Error::BadExlr8Split);
        }
        let mut partial = full;
        partial.out = end - first;
        if full.side == Side::Input
            && matches!(
                full.format,
                Format::Trellis | Format::Int4 | Format::Int8 | Format::Fp8B32
            )
        {
            return Err(Error::Exlr8SplitNeedsRowMajorData);
        }
        Ok(Split {
            full,
            first,
            end,
            parts,
            matrix: Matrix::from_record(view, name, partial)?,
        })
    }
}

/// The matrix `name` at the width the profiles document gives it, or the one
/// matrix the file stores (exlr8_dense_files.zig:6 selected). Deferred: the
/// profiles document is the experts cluster's.
pub fn selected() {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exlr8_fixture::{record, view, Item};
    use serde_json::json;

    /// A split file reads its full record, the rows range and the part count,
    /// and refuses a bad range (exlr8_dense_files.zig:30).
    #[test]
    fn the_split_reads_its_range() {
        let rec = record([7, 256, 32, 0, 0, 0, 0, 0]);
        let payload = [0u8; 256 * 32 * 4];
        let metadata = json!({
            "format": "exlr8-v2",
            "model": "GlmMoeDsaForCausalLM",
            "rows": "128-256",
            "parts": "2",
        });
        let v = view(
            &metadata,
            &[
                Item { name: "m.record", dtype: "I64", shape: &[8], bytes: &rec },
                Item { name: "m.fp32", dtype: "F32", shape: &[256, 32], bytes: &payload },
            ],
        )
        .unwrap();
        let split = Split::from_view(&v, "m").unwrap();
        assert_eq!((split.first, split.end, split.parts), (128, 256, 2));
        assert_eq!(split.matrix.record.out, 128);
        // a first row off the 128 boundary refuses
        let bad = json!({
            "format": "exlr8-v2",
            "model": "GlmMoeDsaForCausalLM",
            "rows": "100-256",
            "parts": "2",
        });
        let v = view(
            &bad,
            &[
                Item { name: "m.record", dtype: "I64", shape: &[8], bytes: &rec },
                Item { name: "m.fp32", dtype: "F32", shape: &[256, 32], bytes: &payload },
            ],
        )
        .unwrap();
        assert_eq!(
            Split::from_view(&v, "m").err().map(|e| e.to_string()),
            Some("BadExlr8Split".to_owned())
        );
    }
}

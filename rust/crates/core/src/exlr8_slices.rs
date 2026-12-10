//! Packed cyclic TP index slices, including native stores, mixed ids and
//! pre-healed manifest bundles.
//!
//! Port of `zig/src/core/exlr8_slices.zig` (233 lines), first part: the slice
//! and its layer identity. The unit reads follow.

use serde_json::Value;

use crate::exlr8_codebooks::Codebook;
use crate::exlr8_metadata::{self as meta, Geometry, Store, View};

/// The slices' refusals (their own set over the metadata's, the experts' and
/// the codec's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadExlr8Slice,
    BadExlr8Shard,
    BadExlr8Geometry,
    MissingExlr8Tensor,
    BadExlr8Shape,
    BadExlr8Offset,
    BadExlr8Expert,
    BadExlr8Unit,
    BadExlr8Signs,
    BadExlr8CodebookTable,
    BadExlr8CodebookId,
    BadExlr8Layer,
    BadExlr8OverlayShape,
    DuplicateExlr8Unit,
    Exlr8SliceIdentity,
    Exlr8SliceCodebookMismatch,
    Exlr8SliceBaseMismatch,
    Exlr8ChecksumMismatch,
    NonfiniteExlr8Overlay,
    Metadata,
    Widths,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadExlr8Slice => "BadExlr8Slice",
            Error::BadExlr8Shard => "BadExlr8Shard",
            Error::BadExlr8Geometry => "BadExlr8Geometry",
            Error::MissingExlr8Tensor => "MissingExlr8Tensor",
            Error::BadExlr8Shape => "BadExlr8Shape",
            Error::BadExlr8Offset => "BadExlr8Offset",
            Error::BadExlr8Expert => "BadExlr8Expert",
            Error::BadExlr8Unit => "BadExlr8Unit",
            Error::BadExlr8Signs => "BadExlr8Signs",
            Error::BadExlr8CodebookTable => "BadExlr8CodebookTable",
            Error::BadExlr8CodebookId => "BadExlr8CodebookId",
            Error::BadExlr8Layer => "BadExlr8Layer",
            Error::BadExlr8OverlayShape => "BadExlr8OverlayShape",
            Error::DuplicateExlr8Unit => "DuplicateExlr8Unit",
            Error::Exlr8SliceIdentity => "Exlr8SliceIdentity",
            Error::Exlr8SliceCodebookMismatch => "Exlr8SliceCodebookMismatch",
            Error::Exlr8SliceBaseMismatch => "Exlr8SliceBaseMismatch",
            Error::Exlr8ChecksumMismatch => "Exlr8ChecksumMismatch",
            Error::NonfiniteExlr8Overlay => "NonfiniteExlr8Overlay",
            Error::Metadata => "Metadata",
            Error::Widths => "UnsupportedExlr8Width",
        })
    }
}

impl std::error::Error for Error {}

impl From<meta::Error> for Error {
    fn from(_: meta::Error) -> Self {
        Error::Metadata
    }
}

impl From<crate::exlr8_codebooks::Error> for Error {
    fn from(_: crate::exlr8_codebooks::Error) -> Self {
        Error::Widths
    }
}

/// One rank's packed slice of a layer's experts (exlr8_slices.zig:8 Slice).
#[derive(Clone)]
pub struct Slice<'a> {
    pub view: View<'a>,
    pub store: Store,
    pub tp: usize,
    pub rank: usize,
    pub unit_bytes: usize,
    /// A manifest bundle already healed, so its units are read as stored.
    pub prehealed: bool,
}

impl<'a> Slice<'a> {
    /// The slice admitted: its format, store, TP ranks and unit size checked,
    /// every `Lnnn.units` tensor's layer read, and the set identity when one is
    /// expected (exlr8_slices.zig:16).
    ///
    /// # Errors
    /// A wrong format, store, rank or size, a mismatched set, or a layer's
    /// refusal.
    pub fn init(view: View<'a>, expected_set: Option<&str>) -> Result<Slice<'a>, Error> {
        let format = meta::string(view.meta.get("format"))?;
        if format != "exlr8-v2-index-slice" && format != "exlr8-v4-index-slice" {
            return Err(Error::BadExlr8Slice);
        }
        let store: Store = match view.meta.get("store") {
            Some(value) => Store::named(meta::string(Some(value))?),
            None => {
                let text = meta::string(view.meta.get("k"))?;
                let number: f64 = text.parse().map_err(|_| Error::BadExlr8Slice)?;
                Store::parse(&Value::from(number))
            }
        }
        .map_err(|_| Error::BadExlr8Slice)?;
        let tp = number(&view, "tp")?;
        let rank = number(&view, "rank")?;
        if tp == 0 || rank >= tp {
            return Err(Error::BadExlr8Shard);
        }
        let unit_bytes = store
            .unit_bytes(view.geometry.hidden)
            .map_err(|_| Error::BadExlr8Slice)?;
        let declared = number(
            &view,
            if matches!(store, Store::Trellis(_)) {
                "half_bytes"
            } else {
                "unit_bytes"
            },
        )?;
        if unit_bytes != declared {
            return Err(Error::BadExlr8Slice);
        }
        if let Some(wanted) = expected_set
            && wanted != meta::string(view.meta.get("set_id"))?
        {
            return Err(Error::Exlr8SliceIdentity);
        }
        let s = Slice {
            view,
            store,
            tp,
            rank,
            unit_bytes,
            prehealed: false,
        };
        let mut found = false;
        for name in s.view.names.keys() {
            if name.ends_with(".units") {
                if name.len() != 10 || !name.starts_with('L') {
                    return Err(Error::BadExlr8Slice);
                }
                let layer_id: u16 = name[1..4].parse().map_err(|_| Error::BadExlr8Slice)?;
                let _ = s.layer(layer_id)?;
                found = true;
            }
        }
        if !found {
            return Err(Error::BadExlr8Slice);
        }
        Ok(s)
    }

    /// One layer of the slice, its geometry refined by the index's experts
    /// (exlr8_slices.zig:49).
    ///
    /// # Errors
    /// A missing or malformed tensor, a bad codebook table or id, or an
    /// expert the rank does not own or lists twice.
    pub fn layer<'s>(&'s self, layer_id: u16) -> Result<Layer<'s>, Error> {
        let mut geometry: Geometry = self.view.geometry;
        if self.view.meta.contains_key("layer_experts")
            && let Some(value) = layer_value(&self.view.metadata_json("layer_experts")?, layer_id)?
        {
            let n = value.as_u64().ok_or(Error::BadExlr8Geometry)?;
            if n == 0 {
                return Err(Error::BadExlr8Geometry);
            }
            geometry.experts = n as usize;
        }
        let block_rows = geometry.block_rows().map_err(|_| Error::BadExlr8Geometry)?;
        let units = self
            .view
            .get(&format!("L{layer_id:03}.units"))
            .ok_or(Error::MissingExlr8Tensor)?;
        let n = units.shape[0];
        if !units.is(tensorfold_safetensors::DType::I16, &[n, 2]) {
            return Err(Error::BadExlr8Shape);
        }
        let offsets = self.view.tensor(
            &format!("L{layer_id:03}.offset"),
            tensorfold_safetensors::DType::I64,
            &[n, 3],
        )?;
        let sums = self.view.tensor(
            &format!("L{layer_id:03}.checksum"),
            tensorfold_safetensors::DType::U64,
            &[n, 3],
        )?;
        let mut l: Layer<'s> = Layer {
            slice: self,
            number: layer_id,
            geometry,
            units,
            offsets,
            sums,
            chan: None,
            block: None,
            signs: None,
            ids: None,
            books: Vec::new(),
        };
        if matches!(self.store, Store::Trellis(_)) {
            l.chan = Some(self.view.tensor(
                &format!("L{layer_id:03}.chan"),
                tensorfold_safetensors::DType::F16,
                &[n, 3, 128],
            )?);
            l.block = Some(self.view.tensor(
                &format!("L{layer_id:03}.block"),
                tensorfold_safetensors::DType::F16,
                &[block_rows, 3, geometry.hidden / 128],
            )?);
            let signs = self.view.tensor(
                &format!("L{layer_id:03}.signs"),
                tensorfold_safetensors::DType::I8,
                &[2, geometry.hidden],
            )?;
            for sign in signs.data {
                if *sign != 1 && *sign != 0xff {
                    return Err(Error::BadExlr8Signs);
                }
            }
            l.signs = Some(signs);
            l.ids = self.view.get(&format!("L{layer_id:03}.codebook"));
            if let Some(ids) = l.ids.as_ref()
                && !ids.is(tensorfold_safetensors::DType::U8, &[n])
            {
                return Err(Error::BadExlr8Shape);
            }
            let definitions_value = layer_value(&self.view.metadata_json("codebooks")?, layer_id)?;
            let definitions = meta::string(definitions_value.as_ref())?;
            let mut books: Vec<Codebook> = Vec::new();
            for entry in definitions.split(';') {
                let book = crate::exlr8_metadata::definition_book(entry)?;
                let _ = crate::exlr8_codebooks::Trellis::init(self.store_width()?, book)?;
                books.push(book);
            }
            l.books = books;
            if l.books.is_empty() || (l.ids.is_none() && l.books.len() != 1) {
                return Err(Error::BadExlr8CodebookTable);
            }
            if let Some(ids) = l.ids.as_ref() {
                for id in ids.data {
                    if usize::from(*id) >= l.books.len() {
                        return Err(Error::BadExlr8CodebookId);
                    }
                }
            }
        }
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for i in 0..n {
            let (e, u) = l.identity(i)?;
            if geometry
                .owner(layer_id as usize, e, u, self.tp)
                .map_err(|_| Error::BadExlr8Shard)?
                != self.rank
            {
                return Err(Error::BadExlr8Shard);
            }
            let key = e * geometry.units() + u;
            if !seen.insert(key) {
                return Err(Error::DuplicateExlr8Unit);
            }
        }
        Ok(l)
    }

    /// The trellis width a slice's store names (the trellis variant's own).
    fn store_width(&self) -> Result<u8, Error> {
        match self.store {
            Store::Trellis(h) => Ok(h),
            _ => Err(Error::BadExlr8Slice),
        }
    }
}

/// One layer's packed tensors (exlr8_slices.zig:102 Layer).
pub struct Layer<'s> {
    pub slice: &'s Slice<'s>,
    pub number: u16,
    pub geometry: Geometry,
    pub units: tensorfold_safetensors::Tensor<'s>,
    pub offsets: tensorfold_safetensors::Tensor<'s>,
    pub sums: tensorfold_safetensors::Tensor<'s>,
    pub chan: Option<tensorfold_safetensors::Tensor<'s>>,
    pub block: Option<tensorfold_safetensors::Tensor<'s>>,
    pub signs: Option<tensorfold_safetensors::Tensor<'s>>,
    pub ids: Option<tensorfold_safetensors::Tensor<'s>>,
    pub books: Vec<Codebook>,
}

impl Layer<'_> {
    /// The expert and unit a packed entry names, checked against the geometry
    /// (exlr8_slices.zig:117 identity).
    ///
    /// # Errors
    /// [`Error::BadExlr8Unit`] past the units or the expert's width, or
    /// [`Error::BadExlr8Expert`] for a negative expert.
    pub fn identity(&self, at: usize) -> Result<(usize, usize), Error> {
        if at >= self.units.shape[0] {
            return Err(Error::BadExlr8Unit);
        }
        let raw_e = i16::from_le_bytes(self.units.data[4 * at..][..2].try_into().expect("2 bytes"));
        let e = usize::try_from(raw_e).map_err(|_| Error::BadExlr8Expert)?;
        let raw_u = i16::from_le_bytes(
            self.units.data[4 * at + 2..][..2]
                .try_into()
                .expect("2 bytes"),
        );
        let u = usize::try_from(raw_u).map_err(|_| Error::BadExlr8Unit)?;
        let count = if e == self.geometry.experts {
            self.geometry
                .shared_intermediate
                .unwrap_or(self.geometry.intermediate)
                / 128
        } else {
            self.geometry.units()
        };
        if e > self.geometry.experts || u >= count {
            return Err(Error::BadExlr8Unit);
        }
        Ok((e, u))
    }
}

/// A metadata count by its key (exlr8_slices.zig:196 number).
fn number(view: &View<'_>, key: &str) -> Result<usize, Error> {
    let text = meta::string(view.meta.get(key))?;
    text.parse().map_err(|_| Error::BadExlr8Slice)
}

/// A layer's value in a per-layer JSON object (exlr8_slices.zig:200
/// layerValue).
fn layer_value(value: &Value, layer: u16) -> Result<Option<Value>, Error> {
    let entries = value.as_object().ok_or(Error::Metadata)?;
    for (key, entry) in entries {
        let number: u16 = key.parse().map_err(|_| Error::BadExlr8Layer)?;
        if number == layer {
            return Ok(Some(entry.clone()));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exlr8_fixture::{Item, view};

    /// One rank's slice admits its store, ranks and unit size, reads its
    /// layer's packed tensors and identity, and refuses a wrong set or rank
    /// (exlr8_slices.zig:16-120).
    #[test]
    fn a_slice_reads_its_layer_identity() {
        let units: Vec<u8> = [0i16, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let offsets = vec![0u8; 3 * 8];
        let sums = vec![0u8; 3 * 8];
        let chan = vec![0u8; 3 * 128 * 2];
        // block rows: experts + 1 = 257, three projections, one hidden group
        let block = vec![0u8; 257 * 3 * 2];
        let signs = vec![1u8; 2 * 128];
        let codebook = [0u8];
        let metadata = serde_json::json!({
            "format": "exlr8-v2-index-slice",
            "model": "GlmMoeDsaForCausalLM",
            "hidden_size": "128",
            "tp": "1",
            "rank": "0",
            "k": "2",
            "half_bytes": "4096",
            "set_id": "set-a",
            "codebooks": "{\"0\": \"mcg 0xCBAC1FED\"}",
        });
        let items = [
            Item {
                name: "L000.units",
                dtype: "I16",
                shape: &[1, 2],
                bytes: &units,
            },
            Item {
                name: "L000.offset",
                dtype: "I64",
                shape: &[1, 3],
                bytes: &offsets,
            },
            Item {
                name: "L000.checksum",
                dtype: "U64",
                shape: &[1, 3],
                bytes: &sums,
            },
            Item {
                name: "L000.chan",
                dtype: "F16",
                shape: &[1, 3, 128],
                bytes: &chan,
            },
            Item {
                name: "L000.block",
                dtype: "F16",
                shape: &[257, 3, 1],
                bytes: &block,
            },
            Item {
                name: "L000.signs",
                dtype: "I8",
                shape: &[2, 128],
                bytes: &signs,
            },
            Item {
                name: "L000.codebook",
                dtype: "U8",
                shape: &[1],
                bytes: &codebook,
            },
        ];
        let v = view(&metadata, &items).unwrap();
        v.tensor("L000.offset", tensorfold_safetensors::DType::I64, &[1, 3])
            .unwrap();
        v.tensor("L000.checksum", tensorfold_safetensors::DType::U64, &[1, 3])
            .unwrap();
        v.tensor(
            "L000.chan",
            tensorfold_safetensors::DType::F16,
            &[1, 3, 128],
        )
        .unwrap();
        v.tensor(
            "L000.block",
            tensorfold_safetensors::DType::F16,
            &[257, 3, 1],
        )
        .unwrap();
        v.tensor("L000.signs", tensorfold_safetensors::DType::I8, &[2, 128])
            .unwrap();
        v.tensor("L000.codebook", tensorfold_safetensors::DType::U8, &[1])
            .unwrap();
        let slice = Slice::init(v, Some("set-a")).unwrap();
        assert_eq!((slice.tp, slice.rank), (1, 0));
        assert_eq!(slice.unit_bytes, 4096);
        let layer = slice.layer(0).unwrap();
        assert_eq!(layer.identity(0).unwrap(), (0, 0));
        assert_eq!(layer.identity(1).err(), Some(Error::BadExlr8Unit));
        assert_eq!(layer.books.len(), 1);
        // a wrong set identity refuses
        let v = view(&metadata, &items).unwrap();
        assert_eq!(
            Slice::init(v, Some("set-b")).err(),
            Some(Error::Exlr8SliceIdentity)
        );
        // a rank past its TP count refuses
        let bad = serde_json::json!({
            "format": "exlr8-v2-index-slice",
            "model": "GlmMoeDsaForCausalLM",
            "hidden_size": "128",
            "tp": "1",
            "rank": "1",
            "k": "2",
            "half_bytes": "4096",
        });
        let v = view(&bad, &items).unwrap();
        assert_eq!(Slice::init(v, None).err(), Some(Error::BadExlr8Shard));
    }
}

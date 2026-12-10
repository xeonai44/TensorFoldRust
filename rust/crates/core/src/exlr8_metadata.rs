//! EXLR8 file identities, model geometry, store names and tensor-selected
//! codebooks from FORMAT.md 4376bd61.
//!
//! Port of `zig/src/core/exlr8_metadata.zig` (212 lines).

use serde_json::{Map, Value};
use tensorfold_safetensors::safetensors::{Entry, Header, parse_header};
use tensorfold_safetensors::{DType, Tensor, header_size};

use crate::exlr8_codebooks::{Codebook, Trellis};

/// The metadata's refusals (its own set over the codebooks').
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingExlr8Metadata,
    BadExlr8Metadata,
    UnsupportedExlr8Width,
    UnsupportedExlr8Store,
    BadExlr8Geometry,
    MissingExlr8Geometry,
    BadExlr8Shard,
    BadSafetensors,
    UnsupportedExlr8Version,
    MissingExlr8Tensor,
    BadExlr8Shape,
    MissingExlr8Codebook,
    BadExlr8CodebookTable,
    BadExlr8CodebookId,
    BadExlr8Expert,
    BadExlr8CodebookDefinition,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingExlr8Metadata => "MissingExlr8Metadata",
            Error::BadExlr8Metadata => "BadExlr8Metadata",
            Error::UnsupportedExlr8Width => "UnsupportedExlr8Width",
            Error::UnsupportedExlr8Store => "UnsupportedExlr8Store",
            Error::BadExlr8Geometry => "BadExlr8Geometry",
            Error::MissingExlr8Geometry => "MissingExlr8Geometry",
            Error::BadExlr8Shard => "BadExlr8Shard",
            Error::BadSafetensors => "BadSafetensors",
            Error::UnsupportedExlr8Version => "UnsupportedExlr8Version",
            Error::MissingExlr8Tensor => "MissingExlr8Tensor",
            Error::BadExlr8Shape => "BadExlr8Shape",
            Error::MissingExlr8Codebook => "MissingExlr8Codebook",
            Error::BadExlr8CodebookTable => "BadExlr8CodebookTable",
            Error::BadExlr8CodebookId => "BadExlr8CodebookId",
            Error::BadExlr8Expert => "BadExlr8Expert",
            Error::BadExlr8CodebookDefinition => "BadExlr8CodebookDefinition",
        })
    }
}

impl std::error::Error for Error {}

impl From<crate::exlr8_codebooks::Error> for Error {
    fn from(e: crate::exlr8_codebooks::Error) -> Self {
        match e {
            crate::exlr8_codebooks::Error::UnsupportedExlr8Width => Error::UnsupportedExlr8Width,
            crate::exlr8_codebooks::Error::UnsupportedExlr8Codebook => Error::BadExlr8CodebookTable,
            crate::exlr8_codebooks::Error::BadExlr8Tile => Error::BadExlr8Shape,
        }
    }
}

/// A metadata string.
///
/// # Errors
/// Missing or non-string.
pub fn string(v: Option<&Value>) -> Result<&str, Error> {
    let x = v.ok_or(Error::MissingExlr8Metadata)?;
    x.as_str().ok_or(Error::BadExlr8Metadata)
}

/// A metadata object.
///
/// # Errors
/// Missing or non-object.
pub fn object(v: Option<&Value>) -> Result<&Map<String, Value>, Error> {
    let x = v.ok_or(Error::MissingExlr8Metadata)?;
    x.as_object().ok_or(Error::BadExlr8Metadata)
}

/// A metadata array.
///
/// # Errors
/// Missing or non-array.
pub fn array(v: Option<&Value>) -> Result<&Vec<Value>, Error> {
    let x = v.ok_or(Error::MissingExlr8Metadata)?;
    x.as_array().ok_or(Error::BadExlr8Metadata)
}

/// A width in halves from a JSON number (2 to 12, whole halves)
/// (exlr8_metadata.zig:20).
///
/// # Errors
/// [`Error::UnsupportedExlr8Width`] for anything else.
pub fn width(v: &Value) -> Result<u8, Error> {
    let number = v.as_f64().ok_or(Error::UnsupportedExlr8Width)?;
    if !number.is_finite()
        || !(0.5..=6.0).contains(&number)
        || (number * 2.0).trunc() != number * 2.0
    {
        return Err(Error::UnsupportedExlr8Width);
    }
    Ok((number * 2.0) as u8)
}

/// A stored tensor's format: a trellis at its width, or a named one
/// (exlr8_metadata.zig:31).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Store {
    Trellis(u8),
    Mxfp4,
    Fp8b32,
}

impl Store {
    /// The store a JSON value names: a non-string is a trellis width.
    ///
    /// # Errors
    /// The width's or the name's refusal.
    pub fn parse(v: &Value) -> Result<Store, Error> {
        if !v.is_string() {
            return Ok(Store::Trellis(width(v)?));
        }
        Store::named(v.as_str().unwrap_or(""))
    }

    /// The store a name gives: `mxfp4`, `fp8b32` or a `kN` trellis.
    ///
    /// # Errors
    /// [`Error::UnsupportedExlr8Store`] for another name.
    pub fn named(text: &str) -> Result<Store, Error> {
        if text == "mxfp4" {
            return Ok(Store::Mxfp4);
        }
        if text == "fp8b32" {
            return Ok(Store::Fp8b32);
        }
        if text.len() < 2 || !text.starts_with('k') {
            return Err(Error::UnsupportedExlr8Store);
        }
        Ok(Store::Trellis(
            Trellis::parse(text, Codebook::PmcgxF16)?.halves,
        ))
    }

    /// The store's name.
    pub fn name(self) -> String {
        match self {
            Store::Mxfp4 => "mxfp4".to_owned(),
            Store::Fp8b32 => "fp8b32".to_owned(),
            Store::Trellis(h) => format!("k{}{}", h / 2, if h & 1 != 0 { "p5" } else { "" }),
        }
    }

    /// The bytes a 128-row unit takes of `hidden` columns
    /// (exlr8_metadata.zig:53).
    ///
    /// # Errors
    /// [`Error::BadExlr8Geometry`] for a hidden not in 128s or an overflow.
    pub fn unit_bytes(self, hidden: usize) -> Result<usize, Error> {
        if hidden == 0 || hidden % 128 != 0 {
            return Err(Error::BadExlr8Geometry);
        }
        let per = match self {
            Store::Trellis(h) => 8 * usize::from(h),
            Store::Mxfp4 => 68,
            Store::Fp8b32 => 128,
        };
        let bytes = hidden.checked_mul(per).ok_or(Error::BadExlr8Geometry)?;
        if self == Store::Fp8b32 {
            return bytes.checked_add(hidden / 8).ok_or(Error::BadExlr8Geometry);
        }
        Ok(bytes)
    }
}

/// The model geometry the metadata declares, with GLM-5.3's defaults
/// (exlr8_metadata.zig:64).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub hidden: usize,
    pub intermediate: usize,
    pub experts: usize,
    pub layers: usize,
    pub first_moe: usize,
    pub shared_intermediate: Option<usize>,
}

impl Default for Geometry {
    fn default() -> Self {
        Geometry {
            hidden: 6144,
            intermediate: 2048,
            experts: 256,
            layers: 78,
            first_moe: 3,
            shared_intermediate: None,
        }
    }
}

impl Geometry {
    /// The declared geometry, every dimension checked.
    ///
    /// # Errors
    /// A missing field, a malformed one or an impossible geometry.
    pub fn parse(meta: &Map<String, Value>) -> Result<Geometry, Error> {
        if let Some(model) = meta.get("model")
            && string(Some(model))? != "GlmMoeDsaForCausalLM"
        {
            for key in [
                "hidden_size",
                "moe_intermediate_size",
                "n_routed_experts",
                "num_hidden_layers",
                "first_moe_layer",
            ] {
                if !meta.contains_key(key) {
                    return Err(Error::MissingExlr8Geometry);
                }
            }
        }
        let g = Geometry {
            hidden: Geometry::number(meta, "hidden_size", 6144)?,
            intermediate: Geometry::number(meta, "moe_intermediate_size", 2048)?,
            experts: Geometry::number(meta, "n_routed_experts", 256)?,
            layers: Geometry::number(meta, "num_hidden_layers", 78)?,
            first_moe: Geometry::number(meta, "first_moe_layer", 3)?,
            shared_intermediate: if meta.contains_key("shared_intermediate_size") {
                Some(Geometry::number(meta, "shared_intermediate_size", 0)?)
            } else {
                None
            },
        };
        if g.hidden == 0
            || g.hidden % 128 != 0
            || g.intermediate % 128 != 0
            || g.layers == 0
            || g.first_moe > g.layers
        {
            return Err(Error::BadExlr8Geometry);
        }
        if let Some(size) = g.shared_intermediate
            && (size == 0 || size % 128 != 0)
        {
            return Err(Error::BadExlr8Geometry);
        }
        Ok(g)
    }

    fn number(meta: &Map<String, Value>, key: &str, fallback: usize) -> Result<usize, Error> {
        let Some(text) = meta.get(key) else {
            return Ok(fallback);
        };
        string(Some(text))?
            .parse()
            .map_err(|_| Error::BadExlr8Geometry)
    }

    /// The 128-row units of the intermediate width.
    pub fn units(&self) -> usize {
        self.intermediate / 128
    }

    /// Routed experts plus the shared row, checked with the block tensor's
    /// element and byte counts (exlr8_metadata.zig:99).
    ///
    /// # Errors
    /// [`Error::BadExlr8Geometry`] on an overflow.
    pub fn block_rows(&self) -> Result<usize, Error> {
        let rows = self.experts.checked_add(1).ok_or(Error::BadExlr8Geometry)?;
        let per_row = 3usize
            .checked_mul(self.hidden / 128)
            .ok_or(Error::BadExlr8Geometry)?;
        let count = rows.checked_mul(per_row).ok_or(Error::BadExlr8Geometry)?;
        let _ = count.checked_mul(2).ok_or(Error::BadExlr8Geometry)?;
        Ok(rows)
    }

    /// The rank owning `(layer, expert, unit)`, every expert's units round-robin.
    ///
    /// # Errors
    /// [`Error::BadExlr8Shard`] for no ranks, an expert past the count or a
    /// unit past its width.
    pub fn owner(
        &self,
        layer: usize,
        expert: usize,
        unit: usize,
        ranks: usize,
    ) -> Result<usize, Error> {
        let limit = if expert == self.experts {
            self.shared_intermediate.unwrap_or(self.intermediate) / 128
        } else {
            self.units()
        };
        if ranks == 0 || expert > self.experts || unit >= limit {
            return Err(Error::BadExlr8Shard);
        }
        let offset = self
            .units()
            .checked_mul(expert)
            .and_then(|n| n.checked_add(unit))
            .ok_or(Error::BadExlr8Shard)?;
        offset
            .checked_add(layer)
            .ok_or(Error::BadExlr8Shard)
            .map(|n| n % ranks)
    }
}

/// One EXLR8 safetensors file: its memory, data start, header, metadata and
/// geometry (exlr8_metadata.zig:114).
#[derive(Clone, Debug)]
pub struct View<'a> {
    pub memory: &'a [u8],
    pub data: usize,
    pub names: Header,
    pub meta: Map<String, Value>,
    pub geometry: Geometry,
}

impl<'a> View<'a> {
    /// The file parsed from its whole bytes.
    ///
    /// # Errors
    /// A short or malformed header, a missing metadata block or geometry, or
    /// an unsupported format name.
    pub fn parse(memory: &'a [u8]) -> Result<View<'a>, Error> {
        if memory.len() < 8 {
            return Err(Error::BadSafetensors);
        }
        let size = header_size(
            u64::from_le_bytes(memory[..8].try_into().expect("8 bytes")),
            memory.len() as u64,
        )
        .map_err(|_| Error::BadSafetensors)?;
        let root: Value =
            serde_json::from_slice(&memory[8..8 + size]).map_err(|_| Error::BadSafetensors)?;
        let root = object(Some(&root))?;
        let meta = object(root.get("__metadata__"))?.clone();
        let format = string(meta.get("format"))?;
        let allowed = [
            "exlr8-v2",
            "exlr8-v4",
            "exlr8-v2-index-slice",
            "exlr8-v4-index-slice",
            "exlr8-v4-manifest",
        ];
        if !allowed.contains(&format) {
            return Err(Error::UnsupportedExlr8Version);
        }
        let header =
            std::str::from_utf8(&memory[8..8 + size]).map_err(|_| Error::BadSafetensors)?;
        Ok(View {
            memory,
            data: 8 + size,
            names: parse_header(header, memory.len() - 8 - size)
                .map_err(|_| Error::BadSafetensors)?,
            meta: meta.clone(),
            geometry: Geometry::parse(&meta)?,
        })
    }

    /// The tensor named `name`, its bytes from the data region.
    pub fn get(&self, name: &str) -> Option<Tensor<'_>> {
        let entry: &Entry = self.names.get(name)?;
        Some(Tensor {
            dtype: entry.dtype,
            shape: &entry.shape,
            data: &self.memory[self.data + entry.start..self.data + entry.end],
        })
    }

    /// The tensor named `name`, its dtype and shape checked.
    ///
    /// # Errors
    /// [`Error::MissingExlr8Tensor`] or [`Error::BadExlr8Shape`].
    pub fn tensor(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<Tensor<'_>, Error> {
        let t = self.get(name).ok_or(Error::MissingExlr8Tensor)?;
        if !t.is(dtype, shape) {
            return Err(Error::BadExlr8Shape);
        }
        Ok(t)
    }

    /// The trellis (and, for a mixed table, the expert book ids) of `base`:
    /// the tensor itself, its `.{book}` variants (each declared), or its
    /// `.mix` with the table (exlr8_metadata.zig:145 resolve).
    ///
    /// # Errors
    /// A missing tensor or codebook, a table that disagrees, or a book id past
    /// the table.
    pub fn resolve(
        &'a self,
        base: &str,
        halves: u8,
        experts: usize,
    ) -> Result<Selection<'a>, Error> {
        if let Some(tensor) = self.get(base) {
            return Ok(Selection {
                tensor,
                single: Trellis::init(halves, Codebook::Mcg)?,
                ids: None,
                books: Vec::new(),
            });
        }
        for book in Codebook::ALL {
            if book == Codebook::Mcg {
                continue;
            }
            if let Some(tensor) = self.get(&format!("{base}.{}", book.name())) {
                let definitions = match self.meta.get("codebooks") {
                    Some(defs) => string(Some(defs))?.to_owned(),
                    None => string(self.meta.get("codebook"))?.to_owned(),
                };
                if !declares(&definitions, book)? {
                    return Err(Error::MissingExlr8Codebook);
                }
                return Ok(Selection {
                    tensor,
                    single: Trellis::init(halves, book)?,
                    ids: None,
                    books: Vec::new(),
                });
            }
        }
        let tensor = self
            .get(&format!("{base}.mix"))
            .ok_or(Error::MissingExlr8Codebook)?;
        if string(self.meta.get("codebook"))? != "mix" {
            return Err(Error::BadExlr8CodebookTable);
        }
        let shared = base.starts_with("shared.");
        let ids = self.tensor(
            if shared {
                "shared.trellis.codebook"
            } else {
                "trellis.codebook"
            },
            DType::U8,
            &[experts],
        )?;
        let mut books: Vec<Codebook> = Vec::new();
        for definition in string(self.meta.get("codebooks"))?.split(';') {
            let book = definition_book(definition)?;
            let _ = Trellis::init(halves, book)?;
            books.push(book);
        }
        if books.is_empty() || books.len() > 256 {
            return Err(Error::BadExlr8CodebookTable);
        }
        for id in ids.data {
            if usize::from(*id) >= books.len() {
                return Err(Error::BadExlr8CodebookId);
            }
        }
        Ok(Selection {
            tensor,
            single: Trellis::init(halves, books[0])?,
            ids: Some(ids.data),
            books,
        })
    }

    /// A metadata JSON document by its key.
    ///
    /// # Errors
    /// A missing or non-string key, or a malformed document.
    pub fn metadata_json(&self, key: &str) -> Result<Value, Error> {
        serde_json::from_str(string(self.meta.get(key))?).map_err(|_| Error::BadExlr8Metadata)
    }
}

/// One tensor's trellis, or the expert table selecting them
/// (exlr8_metadata.zig:172).
pub struct Selection<'a> {
    pub tensor: Tensor<'a>,
    pub single: Trellis,
    pub ids: Option<&'a [u8]>,
    pub books: Vec<Codebook>,
}

impl Selection<'_> {
    /// The trellis of `expert`, the table's book or the single one.
    ///
    /// # Errors
    /// [`Error::BadExlr8Expert`] past the table, or the width's.
    pub fn trellis(&self, expert: usize) -> Result<Trellis, Error> {
        let Some(ids) = self.ids else {
            return Ok(self.single);
        };
        if expert >= ids.len() {
            return Err(Error::BadExlr8Expert);
        }
        Ok(Trellis::init(
            self.single.halves,
            self.books[ids[expert] as usize],
        )?)
    }
}

/// One codebook definition: its book name then its expected hash words in
/// hex (exlr8_metadata.zig:185).
///
/// # Errors
/// A missing or unknown book, or a hash that does not match the book.
pub fn definition_book(definition: &str) -> Result<Codebook, Error> {
    let mut words = definition
        .split([' ', '\t', '\r', '\n'])
        .filter(|w| !w.is_empty());
    let book = Codebook::parse(words.next().ok_or(Error::BadExlr8CodebookTable)?)?;
    let expected: &[u32] = match (book as u8) & 3 {
        0 => &[0xCBAC1FED],
        1 => &[0x83DCD12D],
        2 => &[0xCBAC1FED, 0xBCA14C51],
        _ => &[0x13755EC1, 0xF8D9B559],
    };
    let mut found: usize = 0;
    let mut cursor: usize = 0;
    while let Some(start) = definition[cursor..].find("0x").map(|i| i + cursor) {
        let mut end = start + 2;
        while end < definition.len() && definition.as_bytes()[end].is_ascii_hexdigit() {
            end += 1;
        }
        let word = u32::from_str_radix(&definition[start + 2..end], 16)
            .map_err(|_| Error::BadExlr8CodebookDefinition)?;
        if found >= expected.len() || word != expected[found] {
            return Err(Error::BadExlr8CodebookDefinition);
        }
        found += 1;
        cursor = end;
    }
    if found != expected.len() {
        return Err(Error::BadExlr8CodebookDefinition);
    }
    Ok(book)
}

/// Whether a `;`-separated table declares `wanted`
/// (exlr8_metadata.zig:208).
///
/// # Errors
/// A malformed definition.
pub fn declares(definitions: &str, wanted: Codebook) -> Result<bool, Error> {
    for definition in definitions.split(';') {
        if definition_book(definition)? == wanted {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A store reads its name or width and names itself, its unit bytes per 128 columns
    /// (exlr8_metadata.zig:20-53).
    #[test]
    fn the_stores_read_and_name() {
        assert_eq!(width(&json!(4)), Ok(8));
        assert_eq!(width(&json!(4.5)), Ok(9));
        assert_eq!(width(&json!(4.25)), Err(Error::UnsupportedExlr8Width));
        assert_eq!(width(&json!(7)), Err(Error::UnsupportedExlr8Width));
        assert_eq!(width(&json!(-1)), Err(Error::UnsupportedExlr8Width));
        assert_eq!(width(&json!("x")), Err(Error::UnsupportedExlr8Width));
        let s = Store::parse(&json!("mxfp4")).unwrap();
        assert_eq!(s, Store::Mxfp4);
        assert_eq!(s.name(), "mxfp4");
        let t = Store::parse(&json!("k4")).unwrap();
        assert_eq!(t, Store::Trellis(8));
        assert_eq!(t.name(), "k4");
        let odd = Store::parse(&json!("k4p5")).unwrap();
        assert_eq!(odd.name(), "k4p5");
        assert_eq!(
            Store::parse(&json!("nope")),
            Err(Error::UnsupportedExlr8Store)
        );
        // a trellis unit is eight bytes a half a column
        assert_eq!(t.unit_bytes(128).unwrap(), 128 * 64);
        assert_eq!(Store::Fp8b32.unit_bytes(128).unwrap(), 128 * 128 + 16);
        assert_eq!(t.unit_bytes(0), Err(Error::BadExlr8Geometry));
        assert_eq!(t.unit_bytes(100), Err(Error::BadExlr8Geometry));
    }

    /// The geometry parses its dimensions with defaults and checks them
    /// (exlr8_metadata.zig:72).
    #[test]
    fn the_geometry_parses_and_checks() {
        let meta = json!({"hidden_size": "6144", "moe_intermediate_size": "2048"});
        let g = Geometry::parse(meta.as_object().unwrap()).unwrap();
        assert_eq!(g, Geometry::default());
        assert_eq!(g.units(), 16);
        assert_eq!(g.block_rows().unwrap(), 257);
        assert_eq!(g.owner(0, 1, 0, 4).unwrap(), 16 % 4);
        // the shared expert is the last row with its own width
        assert_eq!(
            Geometry {
                shared_intermediate: Some(256),
                ..Geometry::default()
            }
            .owner(0, 256, 1, 4)
            .unwrap(),
            (16 * 256 + 1) % 4
        );
        assert!(Geometry::default().owner(0, 257, 0, 4).is_err());
        assert!(Geometry::default().owner(0, 0, 0, 0).is_err());
        // a hidden not in 128s is refused
        let bad = json!({"hidden_size": "100"});
        assert_eq!(
            Geometry::parse(bad.as_object().unwrap()).err(),
            Some(Error::BadExlr8Geometry)
        );
        // a shared width of zero is refused
        let zero = json!({"hidden_size": "128", "shared_intermediate_size": "0"});
        assert_eq!(
            Geometry::parse(zero.as_object().unwrap()).err(),
            Some(Error::BadExlr8Geometry)
        );
    }

    /// A file's metadata and tensors read, an unsupported format refuses, and
    /// a tensor's dtype and shape are checked (exlr8_metadata.zig:121-144).
    #[test]
    fn the_view_reads_its_metadata_and_tensors() {
        let image_with = |format: &str| -> Vec<u8> {
            let header = format!(
                r#"{{"__metadata__":{{"format":"{format}","model":"GlmMoeDsaForCausalLM","hidden_size":"128","moe_intermediate_size":"128","n_routed_experts":"2","num_hidden_layers":"1","first_moe_layer":"0","extra":"{{\"a\":1}}"}},"t":{{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}}}"#
            );
            let mut image = Vec::new();
            let mut head = header.into_bytes();
            while (8 + head.len()) % 8 != 0 {
                head.push(b' ');
            }
            image.extend_from_slice(&(head.len() as u64).to_le_bytes());
            image.extend_from_slice(&head);
            image.extend_from_slice(&[1, 2, 3, 4]);
            image
        };
        let image = image_with("exlr8-v2");
        let v = View::parse(&image).unwrap();
        assert_eq!(v.geometry.hidden, 128);
        assert_eq!(v.get("t").unwrap().data, [1, 2, 3, 4]);
        assert_eq!(v.tensor("t", DType::U8, &[4]).unwrap().data.len(), 4);
        assert_eq!(
            v.tensor("t", DType::U8, &[2]).err(),
            Some(Error::BadExlr8Shape)
        );
        assert_eq!(
            v.tensor("x", DType::U8, &[4]).err(),
            Some(Error::MissingExlr8Tensor)
        );
        assert_eq!(v.metadata_json("extra").unwrap(), json!({"a": 1}));
        // a manifest format is admitted, another refuses
        assert!(View::parse(&image_with("exlr8-v4-manifest")).is_ok());
        let other = image_with("exlr8-v9");
        assert_eq!(
            View::parse(&other).err(),
            Some(Error::UnsupportedExlr8Version)
        );
    }

    /// A codebook definition carries its name and exactly its hashes
    /// (exlr8_metadata.zig:185).
    #[test]
    fn the_codebook_definitions_check_their_hashes() {
        assert_eq!(definition_book("mcg 0xCBAC1FED").unwrap(), Codebook::Mcg);
        assert_eq!(
            definition_book("pmcgx 0xCBAC1FED 0xBCA14C51").unwrap(),
            Codebook::Pmcgx
        );
        assert_eq!(
            definition_book("mcg 0x11111111"),
            Err(Error::BadExlr8CodebookDefinition)
        );
        assert_eq!(
            definition_book("mcg"),
            Err(Error::BadExlr8CodebookDefinition)
        );
        assert_eq!(definition_book(""), Err(Error::BadExlr8CodebookTable));
        assert!(declares("mcg 0xCBAC1FED;mul1 0x83DCD12D", Codebook::Mul1).unwrap());
        assert!(!declares("mcg 0xCBAC1FED", Codebook::Mul1).unwrap());
        // a selection's expert table picks a book
        let ids = [0u8, 1];
        let sel = Selection {
            tensor: Tensor {
                dtype: DType::U8,
                shape: &[2],
                data: &[0, 0],
            },
            single: Trellis {
                halves: 8,
                book: Codebook::Mcg,
            },
            ids: Some(&ids),
            books: vec![Codebook::Mcg, Codebook::Mul1],
        };
        assert_eq!(sel.trellis(1).unwrap().book, Codebook::Mul1);
        assert_eq!(sel.trellis(2).err(), Some(Error::BadExlr8Expert));
    }
}

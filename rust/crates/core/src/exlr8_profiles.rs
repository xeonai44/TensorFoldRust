//! Generic v2/v4 profile metadata; safetensors manifests retain their qheal
//! and bundled-slice payloads.
//!
//! Port of `zig/src/core/exlr8_profiles.zig` (146 lines).

use serde_json::{Map, Value};

use crate::exlr8_codebooks::Trellis;
use crate::exlr8_metadata::{self as meta, Store, View};

/// The three expert projections of a layer (exlr8_profiles.zig:6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    Gate,
    Up,
    Down,
}

impl Proj {
    fn tag(self) -> &'static str {
        match self {
            Proj::Gate => "gate",
            Proj::Up => "up",
            Proj::Down => "down",
        }
    }
}

/// The profiles' refusals (their own set over the metadata's, the stores' and
/// the codec's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedExlr8Manifest,
    MissingExlr8Requirements,
    BadExlr8Layer,
    BadExlr8Geometry,
    BadExlr8Expert,
    BadExlr8Unit,
    BadExlr8Widths,
    MissingExlr8Projection,
    MissingExlr8DenseWidth,
    UnsupportedExlr8Requirement,
    BadExlr8Requirements,
    UnsupportedExlr8Mixing,
    Exlr8ManifestIdentity,
    Metadata,
    Store,
    Codec,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedExlr8Manifest => "UnsupportedExlr8Manifest",
            Error::MissingExlr8Requirements => "MissingExlr8Requirements",
            Error::BadExlr8Layer => "BadExlr8Layer",
            Error::BadExlr8Geometry => "BadExlr8Geometry",
            Error::BadExlr8Expert => "BadExlr8Expert",
            Error::BadExlr8Unit => "BadExlr8Unit",
            Error::BadExlr8Widths => "BadExlr8Widths",
            Error::MissingExlr8Projection => "MissingExlr8Projection",
            Error::MissingExlr8DenseWidth => "MissingExlr8DenseWidth",
            Error::UnsupportedExlr8Requirement => "UnsupportedExlr8Requirement",
            Error::BadExlr8Requirements => "BadExlr8Requirements",
            Error::UnsupportedExlr8Mixing => "UnsupportedExlr8Mixing",
            Error::Exlr8ManifestIdentity => "Exlr8ManifestIdentity",
            Error::Metadata => "Metadata",
            Error::Store => "Store",
            Error::Codec => "Codec",
        })
    }
}

impl std::error::Error for Error {}

impl From<meta::Error> for Error {
    fn from(_: meta::Error) -> Self {
        Error::Metadata
    }
}

impl From<crate::exlr8_qheal::Error> for Error {
    fn from(_: crate::exlr8_qheal::Error) -> Self {
        Error::Metadata
    }
}

impl From<crate::exlr8_codebooks::Error> for Error {
    fn from(_: crate::exlr8_codebooks::Error) -> Self {
        Error::Codec
    }
}

/// One parsed manifest (exlr8_profiles.zig:8 Document; the arena is Rust's
/// own and the payload view is borrowed).
#[derive(Clone, Debug)]
pub struct Document<'a> {
    pub root: Map<String, Value>,
    pub name: String,
    pub layers: Map<String, Value>,
    pub dense: Option<Map<String, Value>>,
    pub payload: Option<View<'a>>,
}

impl<'a> Document<'a> {
    /// The manifest text parsed and validated: the format, the requirements
    /// (mandatory at v4), every layer's name and widths, and the dense table's.
    ///
    /// # Errors
    /// A malformed document, an unsupported format or requirement, or a bad
    /// width.
    pub fn parse(text: &str) -> Result<Document<'static>, Error> {
        let root: Value = serde_json::from_str(text).map_err(|_| Error::Metadata)?;
        let root = meta::object(Some(&root))?.clone();
        let format = meta::string(root.get("format"))?;
        let v4 = format == "exlr8-v4-manifest";
        if !v4 && format != "exlr8-v2-manifest" {
            return Err(Error::UnsupportedExlr8Manifest);
        }
        if let Some(requirements) = root.get("requires") {
            validate_requires(requirements)?;
        } else if v4 {
            return Err(Error::MissingExlr8Requirements);
        }
        let d = Document {
            name: meta::string(root.get("name"))?.to_owned(),
            layers: meta::object(root.get("layers"))?.clone(),
            dense: match root.get("dense") {
                Some(value) => Some(meta::object(Some(value))?.clone()),
                None => None,
            },
            root,
            payload: None,
        };
        for (key, value) in &d.layers {
            key.parse::<u16>().map_err(|_| Error::BadExlr8Layer)?;
            validate_layer(meta::object(Some(value))?, !v4)?;
        }
        if let Some(dense) = &d.dense {
            for (key, layer) in dense {
                key.parse::<u16>().map_err(|_| Error::BadExlr8Layer)?;
                for (_, matrix) in meta::object(Some(layer))? {
                    let _ = meta::width(matrix)?;
                }
            }
        }
        Ok(d)
    }

    /// The manifest a safetensors view carries, its identity and set checked and
    /// its qheal overlay admitted (exlr8_profiles.zig:39).
    ///
    /// # Errors
    /// The format's, the manifest's, the identity's, or the overlay's refusal.
    pub fn from_view(view: View<'a>) -> Result<Document<'a>, Error> {
        if meta::string(view.meta.get("format"))? != "exlr8-v4-manifest" {
            return Err(Error::UnsupportedExlr8Manifest);
        }
        let mut d: Document<'a> = Document {
            payload: None,
            ..Document::parse(meta::string(view.meta.get("manifest"))?)?
        };
        if let Some(name) = view.meta.get("name")
            && d.name != meta::string(Some(name))?
        {
            return Err(Error::Exlr8ManifestIdentity);
        }
        if let Some(set) = view.meta.get("set_id")
            && let Some(wanted) = d.root.get("set_id")
            && meta::string(Some(set))? != meta::string(Some(wanted))?
        {
            return Err(Error::Exlr8ManifestIdentity);
        }
        let _ = crate::exlr8_qheal::Overlay::init(view.clone())?;
        d.payload = Some(view);
        Ok(d)
    }

    /// The store of one layer's expert (or shared) projection unit
    /// (exlr8_profiles.zig:52).
    ///
    /// # Errors
    /// A missing layer or projection, or a bad expert or unit.
    pub fn selected(
        &self,
        layer: usize,
        expert: Option<usize>,
        proj: Proj,
        unit: usize,
    ) -> Result<Store, Error> {
        let widths =
            meta::object(self.layers.get(&layer.to_string())).map_err(|_| Error::BadExlr8Layer)?;
        let object = if expert.is_none() {
            meta::object(widths.get("shared")).map_err(|_| Error::BadExlr8Layer)?
        } else {
            widths
        };
        let value = object
            .get(proj.tag())
            .ok_or(Error::MissingExlr8Projection)?;
        if !value.is_array() {
            return Store::parse(value).map_err(|_| Error::Store);
        }
        match expert {
            Some(e) => {
                let row = meta::array(Some(value))?;
                if e >= row.len() {
                    return Err(Error::BadExlr8Expert);
                }
                if proj == Proj::Down {
                    Store::parse(&row[e]).map_err(|_| Error::Store)
                } else {
                    Self::at(&row[e], unit)
                }
            }
            None => {
                if proj == Proj::Down {
                    Store::parse(value).map_err(|_| Error::Store)
                } else {
                    Self::at(value, unit)
                }
            }
        }
    }

    /// The dense width a layer's matrix is stored at
    /// (exlr8_profiles.zig:65).
    ///
    /// # Errors
    /// [`Error::MissingExlr8DenseWidth`] without the dense table or the name.
    pub fn dense_width(&self, layer: usize, name: &str) -> Result<u8, Error> {
        let dense = self.dense.as_ref().ok_or(Error::MissingExlr8DenseWidth)?;
        let widths = meta::object(dense.get(&layer.to_string()))
            .map_err(|_| Error::MissingExlr8DenseWidth)?;
        Ok(meta::width(
            widths.get(name).ok_or(Error::MissingExlr8DenseWidth)?,
        )?)
    }

    fn at(value: &Value, unit: usize) -> Result<Store, Error> {
        let row = meta::array(Some(value))?;
        if unit >= row.len() {
            return Err(Error::BadExlr8Unit);
        }
        Store::parse(&row[unit]).map_err(|_| Error::Store)
    }
}

fn check_row(value: &Value, count: Option<usize>) -> Result<usize, Error> {
    let row = meta::array(Some(value))?;
    if row.is_empty() || count.is_some_and(|c| row.len() != c) {
        return Err(Error::BadExlr8Widths);
    }
    for item in row {
        let _ = Store::parse(item).map_err(|_| Error::Store)?;
    }
    Ok(row.len())
}

fn validate_layer(layer: &Map<String, Value>, scalars: bool) -> Result<(), Error> {
    if scalars && !layer.get("down").is_some_and(Value::is_array) {
        for name in ["up", "down"] {
            let _ = Store::parse(layer.get(name).ok_or(Error::MissingExlr8Projection)?)
                .map_err(|_| Error::Store)?;
        }
        if let Some(value) = layer.get("gate") {
            let _ = Store::parse(value).map_err(|_| Error::Store)?;
        }
        if let Some(value) = layer.get("shared") {
            let shared = meta::object(Some(value))?;
            for name in ["up", "down"] {
                let _ = Store::parse(shared.get(name).ok_or(Error::MissingExlr8Projection)?)
                    .map_err(|_| Error::Store)?;
            }
            if let Some(gate) = shared.get("gate") {
                let _ = Store::parse(gate).map_err(|_| Error::Store)?;
            }
        }
        return Ok(());
    }
    let down = meta::array(layer.get("down"))?;
    if down.is_empty() {
        return Err(Error::BadExlr8Widths);
    }
    for value in down {
        let _ = Store::parse(value).map_err(|_| Error::Store)?;
    }
    let mut units: Option<usize> = None;
    for name in ["gate", "up"] {
        if name == "gate" && !layer.contains_key(name) {
            continue;
        }
        let grid = meta::array(layer.get(name))?;
        if grid.len() != down.len() {
            return Err(Error::BadExlr8Widths);
        }
        for row in grid {
            units = Some(check_row(row, units)?);
        }
    }
    if let Some(value) = layer.get("shared") {
        let shared = meta::object(Some(value))?;
        let mut shared_units: Option<usize> = None;
        for name in ["up", "gate"] {
            if name == "gate" && !shared.contains_key(name) {
                continue;
            }
            shared_units = Some(check_row(
                shared.get(name).ok_or(Error::MissingExlr8Projection)?,
                shared_units,
            )?);
        }
        let _ = Store::parse(shared.get("down").ok_or(Error::MissingExlr8Projection)?)
            .map_err(|_| Error::Store)?;
    }
    Ok(())
}

/// The requirements block: known keys, sorted trellis and store lists, and a
/// known mixing mode (exlr8_profiles.zig:116).
///
/// # Errors
/// An unknown key, an unsorted or malformed list, or an unknown mixing mode.
pub fn validate_requires(value: &Value) -> Result<(), Error> {
    let requirements = meta::object(Some(value))?;
    for key in requirements.keys() {
        if !["trellis", "stores", "mixing"].contains(&key.as_str()) {
            return Err(Error::UnsupportedExlr8Requirement);
        }
    }
    let mut previous: &str = "";
    for entry in meta::array(requirements.get("trellis"))? {
        let text = meta::string(Some(entry))?;
        if previous >= text {
            return Err(Error::BadExlr8Requirements);
        }
        previous = text;
        let mut fields = text.split(' ');
        let width = fields.next().ok_or(Error::BadExlr8Requirements)?;
        let book_text = fields.next().ok_or(Error::BadExlr8Requirements)?;
        let book = crate::exlr8_codebooks::Codebook::parse(book_text).map_err(|_| Error::Codec)?;
        if fields.next().is_some() {
            return Err(Error::BadExlr8Requirements);
        }
        let _ = Trellis::parse(width, book).map_err(|_| Error::Codec)?;
    }
    previous = "";
    for entry in meta::array(requirements.get("stores"))? {
        let text = meta::string(Some(entry))?;
        if previous >= text {
            return Err(Error::BadExlr8Requirements);
        }
        previous = text;
        // upstream propagates the store name's refusal (`try Store.named`),
        // a trellis in the stores list being the bad requirement
        match Store::named(text) {
            Ok(Store::Trellis(_)) => return Err(Error::BadExlr8Requirements),
            Ok(_) => {}
            Err(_) => return Err(Error::Store),
        }
    }
    let mixing = meta::string(requirements.get("mixing"))?;
    if !["none", "width", "expert"].contains(&mixing) {
        return Err(Error::UnsupportedExlr8Mixing);
    }
    Ok(())
}

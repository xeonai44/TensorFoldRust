//! Dynamic EXLR8 expert indices and immutable width/native files; legacy half
//! APIs keep integer widths.
//!
//! Port of `zig/src/core/exlr8_layer.zig` (263 lines), first part: the layer's
//! shape and the host helpers around it. The opening services follow.

use tensorfold_safetensors::Tensor;

use crate::exlr8_experts::{Entry, Half, Proj};
use crate::exlr8_metadata::{self as meta, Geometry, Store, View};
use crate::exlr8_native::Native;

/// One expert unit: a trellis half or a native stored unit
/// (exlr8_layer.zig:9 Unit).
pub enum Unit<'a> {
    Trellis(Half<'a>),
    Native(Native<'a>),
}

/// One expert layer: its index view and the width views over it
/// (exlr8_layer.zig:11 Layer; the mapped files are leaked views, the port's
/// arena stand-in).
pub struct Layer<'a> {
    pub number: u16,
    pub index: View<'a>,
    pub view: View<'a>,
    pub shape: Geometry,
    pub shared_units: usize,
    pub projections: usize,
    pub files: [Option<View<'a>>; 15],
    pub views: [Option<View<'a>>; 15],
    pub selections: [[[Option<crate::exlr8_metadata::Selection<'a>>; 3]; 2]; 15],
    pub widths: [bool; 15],
    pub shared_widths: [bool; 15],
    pub signs_in: Vec<i8>,
    pub signs_out: Vec<i8>,
}

impl<'a> Layer<'a> {
    /// The store a width slot holds (exlr8_layer.zig:225 storeAt).
    pub fn store_at(slot: usize) -> Store {
        if slot == 13 {
            Store::Mxfp4
        } else if slot == 14 {
            Store::Fp8b32
        } else {
            Store::Trellis(slot as u8)
        }
    }

    /// The slot a store lives in (exlr8_layer.zig:229 slotOf).
    ///
    /// # Errors
    /// [`Error::UnsupportedExlr8Width`] for a trellis width past twelve.
    pub fn slot_of(store: Store) -> Result<usize, Error> {
        match store {
            Store::Trellis(h) => {
                if h > 0 && h <= 12 {
                    Ok(usize::from(h))
                } else {
                    Err(Error::UnsupportedExlr8Width)
                }
            }
            Store::Mxfp4 => Ok(13),
            Store::Fp8b32 => Ok(14),
        }
    }

    /// Whether expert `expert`'s width-k unit is stored
    /// (exlr8_layer.zig:117 stored).
    pub fn stored(&self, expert: usize, k: u8) -> bool {
        if k == 0 || k > 6 || expert > self.shape.experts {
            return false;
        }
        if expert == self.shape.experts {
            self.shared_widths[2 * usize::from(k)]
        } else {
            self.widths[2 * usize::from(k)]
        }
    }

    /// One expert half's read entry at width k (1 to 6) (exlr8_layer.zig:130 entry).
    ///
    /// # Errors
    /// [`Error::UnsupportedExlr8Width`] for a width outside one to six.
    pub fn entry(&self, expert: usize, proj: Proj, h: usize, k: u8) -> Result<Entry<'_>, Error> {
        if k == 0 || k > 6 {
            return Err(Error::UnsupportedExlr8Width);
        }
        self.store_entry(expert, proj, h, Store::Trellis(2 * k))
    }

    /// One expert half's read entry for a store: its offset and bytes from the
    /// index, its checksum, and the channel, block and codebook of a trellis
    /// (exlr8_layer.zig:134 storeEntry).
    ///
    /// # Errors
    /// A bad expert, half, store or offset.
    pub fn store_entry(
        &self,
        expert: usize,
        proj: Proj,
        h: usize,
        store: Store,
    ) -> Result<Entry<'_>, Error> {
        let slot = Self::slot_of(store)?;
        if expert > self.shape.experts {
            return Err(Error::BadExlr8Expert);
        }
        let shared = expert == self.shape.experts;
        let units = if shared {
            self.shared_units
        } else {
            self.shape.units()
        };
        let experts = if shared { 1 } else { self.shape.experts };
        if h >= units {
            return Err(Error::BadExlr8Half);
        }
        if !(if shared {
            self.shared_widths[slot]
        } else {
            self.widths[slot]
        }) {
            return Err(Error::WidthNotStored);
        }
        let prefix = format!("{}{}", if shared { "shared." } else { "" }, store.name());
        let index = self.view.tensor(
            &format!("{prefix}.index"),
            tensorfold_safetensors::DType::I64,
            &[experts, self.projections, units, 2],
        )?;
        let e = if shared { 0 } else { expert };
        let p = proj as usize;
        let table_proj = if self.projections == 2 {
            if proj == Proj::Gate {
                return Err(Error::UnsupportedExlr8Gate);
            }
            p - 1
        } else {
            p
        };
        let at = (e * self.projections + table_proj) * units + h;
        let word = |start: usize| {
            i64::from_le_bytes(index.data[start..][..8].try_into().expect("8 bytes"))
        };
        let off = usize::try_from(word(at * 16)).map_err(|_| Error::BadExlr8Offset)?;
        let bytes = usize::try_from(word(at * 16 + 8)).map_err(|_| Error::BadExlr8Offset)?;
        if bytes
            != store
                .unit_bytes(self.shape.hidden)
                .map_err(|_| Error::BadExlr8Offset)?
        {
            return Err(Error::BadExlr8Offset);
        }
        let sums = self.view.tensor(
            &format!("{prefix}.checksum"),
            tensorfold_safetensors::DType::U64,
            &[experts, self.projections, units],
        )?;
        let checksum = u64::from_le_bytes(sums.data[at * 8..][..8].try_into().expect("8 bytes"));
        let mut en = Entry {
            off,
            len: bytes,
            chan: &[],
            block: &[],
            checksum,
            codebook_id: None,
        };
        if let Store::Trellis(_) = store {
            let channel = self.view.tensor(
                &format!(
                    "{prefix}.{}.{}",
                    proj.name(),
                    if proj == Proj::Down { "suh" } else { "svh" }
                ),
                tensorfold_safetensors::DType::F16,
                &[experts, units * 128],
            )?;
            let blocks = self.view.tensor(
                &format!(
                    "{prefix}.{}.{}",
                    proj.name(),
                    if proj == Proj::Down {
                        "sv_block"
                    } else {
                        "su_block"
                    }
                ),
                tensorfold_safetensors::DType::F16,
                &[experts, self.shape.hidden / 128],
            )?;
            en.chan = &channel.data[(e * units + h) * 256..][..256];
            en.block = &blocks.data[e * self.shape.hidden / 64..][..self.shape.hidden / 64];
            if let Some(s) = self.selections[slot][usize::from(shared)][p].as_ref()
                && let Some(ids) = s.ids
            {
                en.codebook_id = Some(ids[e]);
            }
        }
        Ok(en)
    }

    /// A half of a width k (1 to 6) (exlr8_layer.zig:126 half).
    ///
    /// # Errors
    /// [`Error::UnsupportedExlr8Width`] outside one to six, or the unit's.
    pub fn half(&self, expert: usize, proj: Proj, h: usize, k: u8) -> Result<Half<'_>, Error> {
        if k == 0 || k > 6 {
            return Err(Error::UnsupportedExlr8Width);
        }
        match self.unit(expert, proj, h, Store::Trellis(2 * k))? {
            Unit::Trellis(half) => Ok(half),
            Unit::Native(_) => Err(Error::BadExlr8Shape),
        }
    }

    /// One expert half from its width file: the entry's bytes at their offset,
    /// checked against the selected tensor, and the half's checksum (or the
    /// native unit's) verified (exlr8_layer.zig:178 unit).
    ///
    /// # Errors
    /// A missing width file, codebook or tensor, a bad offset, or a failed
    /// checksum.
    pub fn unit(
        &self,
        expert: usize,
        proj: Proj,
        h: usize,
        store: Store,
    ) -> Result<Unit<'_>, Error> {
        let en = self.store_entry(expert, proj, h, store)?;
        let slot = Self::slot_of(store)?;
        let file = self.files[slot].as_ref().ok_or(Error::WidthFileMissing)?;
        if en.off < file.data || en.off > file.memory.len() || en.len > file.memory.len() - en.off {
            return Err(Error::BadExlr8Offset);
        }
        let data = &file.memory[en.off..][..en.len];
        let shared = expert == self.shape.experts;
        let e = if shared { 0 } else { expert };
        if let Store::Trellis(_) = store {
            let s = self.selections[slot][usize::from(shared)][proj as usize]
                .as_ref()
                .ok_or(Error::MissingExlr8Codebook)?;
            let start = s.tensor.data.as_ptr() as usize - file.memory.as_ptr() as usize;
            if en.off < start
                || en.off - start > s.tensor.data.len()
                || en.len > s.tensor.data.len() - (en.off - start)
            {
                return Err(Error::BadExlr8Offset);
            }
            let t = s.trellis(e).map_err(|_| Error::MissingExlr8Codebook)?;
            let half = Half {
                k: t.halves / 2,
                half_width: t.halves,
                book: t.book,
                dims: self.shape.hidden,
                codebook_id: en.codebook_id,
                proj,
                trellis: data,
                chan: f16_slice(en.chan),
                block: f16_slice(en.block),
                signs: if proj == Proj::Down {
                    &self.signs_out
                } else {
                    &self.signs_in
                },
                checksum: en.checksum,
                base_verified: false,
            };
            if !half.verify() {
                return Err(Error::Exlr8ChecksumMismatch);
            }
            return Ok(Unit::Trellis(half));
        }
        let tensor = self.views[slot]
            .as_ref()
            .ok_or(Error::WidthFileMissing)?
            .get(&format!(
                "{}{}.{}",
                if shared { "shared." } else { "" },
                store.name(),
                proj.name()
            ))
            .ok_or(Error::MissingExlr8Tensor)?;
        let start = tensor.data.as_ptr() as usize - file.memory.as_ptr() as usize;
        if en.off < start
            || en.off - start > tensor.data.len()
            || en.len > tensor.data.len() - (en.off - start)
        {
            return Err(Error::BadExlr8Offset);
        }
        let native = crate::exlr8_native::Native {
            store,
            hidden: self.shape.hidden,
            down: proj == Proj::Down,
            bytes: data,
            checksum: en.checksum,
        };
        if !native.verify() {
            return Err(Error::Exlr8ChecksumMismatch);
        }
        Ok(Unit::Native(native))
    }

    /// The unit the manifest selects for an expert, healed when the document has a payload
    /// (exlr8_layer.zig:169 selected).
    ///
    /// # Errors
    /// The document's, the unit's or the overlay's.
    pub fn selected(
        &self,
        document: &crate::exlr8_profiles::Document<'_>,
        expert: usize,
        proj: Proj,
        h: usize,
    ) -> Result<Unit<'_>, Error> {
        let shared = if expert == self.shape.experts {
            None
        } else {
            Some(expert)
        };
        let p = match proj {
            Proj::Gate => crate::exlr8_profiles::Proj::Gate,
            Proj::Up => crate::exlr8_profiles::Proj::Up,
            Proj::Down => crate::exlr8_profiles::Proj::Down,
        };
        let store = document
            .selected(self.number as usize, shared, p, h)
            .map_err(|_| Error::BadExlr8Shape)?;
        let mut result = self.unit(expert, proj, h, store)?;
        if let Some(payload) = &document.payload
            && let Unit::Trellis(half) = &mut result
        {
            let overlay = crate::exlr8_qheal::Overlay::init(payload.clone())?;
            *half = overlay.half(
                &self.view,
                self.number as usize,
                expert,
                h,
                store,
                half.clone(),
            )?;
        }
        Ok(result)
    }

    /// The layer's index opened and read, its widths and signs loaded
    /// (exlr8_layer.zig:92 openIndex).
    ///
    /// # Errors
    /// A missing or malformed index, a tensor shape disagreement, or a bad width list.
    pub fn open_index(root: &str, number: u16) -> Result<Layer<'static>, Error> {
        let path = format!("{root}/experts/exlr8-layer-{number:03}.index.safetensors");
        let bytes = std::fs::read(&path).map_err(|_| Error::MissingExlr8Index)?;
        let memory: &'static [u8] = Box::leak(bytes.into_boxed_slice());
        let v = View::parse(memory)?;
        let shape = Layer::infer_geometry(&v)?;
        let mut l: Layer<'static> = Layer {
            number,
            index: v.clone(),
            view: v,
            shape,
            shared_units: shape.units(),
            projections: 3,
            files: std::array::from_fn(|_| None),
            views: std::array::from_fn(|_| None),
            selections: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| None))
            }),
            widths: [false; 15],
            shared_widths: [false; 15],
            signs_in: Vec::new(),
            signs_out: Vec::new(),
        };
        let mut has_index = false;
        for (name, tensor_entry) in &l.view.names {
            if !name.ends_with(".index") {
                continue;
            }
            if tensor_entry.dtype != tensorfold_safetensors::DType::I64
                || tensor_entry.shape.len() != 4
                || (tensor_entry.shape[1] != 3 && tensor_entry.shape[1] != 2)
                || tensor_entry.shape[3] != 2
            {
                return Err(Error::BadExlr8Shape);
            }
            if has_index && tensor_entry.shape[1] != l.projections {
                return Err(Error::BadExlr8Shape);
            }
            l.projections = tensor_entry.shape[1];
            if name.starts_with("shared.") {
                if tensor_entry.shape[0] != 1 || tensor_entry.shape[2] == 0 {
                    return Err(Error::BadExlr8Shape);
                }
                l.shared_units = tensor_entry.shape[2];
            } else {
                if tensor_entry.shape[0] != shape.experts || tensor_entry.shape[2] != shape.units()
                {
                    return Err(Error::BadExlr8Geometry);
                }
                has_index = true;
            }
        }
        if !has_index {
            return Err(Error::MissingExlr8Index);
        }
        l.shape.shared_intermediate = Some(
            l.shared_units
                .checked_mul(128)
                .ok_or(Error::BadExlr8Geometry)?,
        );
        let view = l.view.clone();
        parse_list(&view, "widths", &mut l.widths, true)?;
        parse_list(&view, "shared_widths", &mut l.shared_widths, true)?;
        parse_list(&view, "stores", &mut l.widths, false)?;
        parse_list(&view, "shared_stores", &mut l.shared_widths, false)?;
        for slot in 1..13 {
            if l.widths[slot] || l.shared_widths[slot] {
                l.signs_in = signs(&view, "signs.in", shape.hidden)?;
                l.signs_out = signs(&view, "signs.out", shape.hidden)?;
                break;
            }
        }
        Ok(l)
    }

    /// Every stored width opened (exlr8_layer.zig:31 open).
    ///
    /// # Errors
    /// As [`Layer::open_selected`].
    pub fn open(root: &str, number: u16) -> Result<Layer<'static>, Error> {
        Layer::open_selected(root, number, [true; 15])
    }

    /// The requested width and native slots opened, each checked against the
    /// index's selections (exlr8_layer.zig:35 openSelected).
    ///
    /// # Errors
    /// A file read, a mismatched layer number or width, a geometry or shape disagreement.
    pub fn open_selected(
        root: &str,
        number: u16,
        wanted: [bool; 15],
    ) -> Result<Layer<'static>, Error> {
        let mut l = Layer::open_index(root, number)?;
        for slot in 1..15usize {
            if !(wanted[slot] && (l.widths[slot] || l.shared_widths[slot])) {
                continue;
            }
            let store = Layer::store_at(slot);
            let path = format!(
                "{root}/experts/exlr8-layer-{number:03}.{}.safetensors",
                store.name()
            );
            let bytes = match std::fs::read(&path) {
                Ok(bytes) => bytes,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    l.files[slot] = None;
                    continue;
                }
                Err(_) => return Err(Error::WidthFileMissing),
            };
            let memory: &'static [u8] = Box::leak(bytes.into_boxed_slice());
            // the selections borrow the view's header, so it lives as long as
            // the mapping (the port's arena stand-in)
            let v: &'static View<'static> = Box::leak(Box::new(View::parse(memory)?));
            if let Some(value) = v.meta.get("layer") {
                if meta::string(Some(value))?
                    .parse::<u16>()
                    .map_err(|_| Error::BadExlr8Layer)?
                    != number
                {
                    return Err(Error::BadExlr8Layer);
                }
            }
            if let Store::Trellis(h) = store
                && let Some(value) = v.meta.get("k")
            {
                let w = meta::width(&serde_json::Value::from(
                    meta::string(Some(value))?
                        .parse::<f64>()
                        .map_err(|_| Error::BadExlr8Widths)?,
                ))?;
                if w != h {
                    return Err(Error::BadExlr8Widths);
                }
            }
            l.views[slot] = Some((*v).clone());
            for group in 0..2 {
                if !(if group == 0 {
                    l.widths[slot]
                } else {
                    l.shared_widths[slot]
                }) {
                    continue;
                }
                for (i, p) in [Proj::Gate, Proj::Up, Proj::Down].into_iter().enumerate() {
                    if l.projections == 2 && p == Proj::Gate {
                        continue;
                    }
                    let name = format!(
                        "{}{}.{}",
                        if group == 0 { "" } else { "shared." },
                        if matches!(store, Store::Trellis(_)) {
                            "trellis".to_owned()
                        } else {
                            store.name()
                        },
                        p.name()
                    );
                    let units = if group == 0 {
                        l.shape.units()
                    } else {
                        l.shared_units
                    };
                    let experts = if group == 0 { l.shape.experts } else { 1 };
                    let bytes = store.unit_bytes(l.shape.hidden)?;
                    let mut stride = bytes;
                    if matches!(store, Store::Trellis(_))
                        && let Some(value) = v.meta.get("pad_halves")
                        && meta::string(Some(value))? == "true"
                    {
                        stride =
                            bytes.checked_add(65535).ok_or(Error::BadExlr8Geometry)? & !0xFFFFusize;
                    }
                    let expected = experts
                        .checked_mul(units)
                        .and_then(|n| n.checked_mul(stride))
                        .ok_or(Error::BadExlr8Geometry)?;
                    if let Store::Trellis(h) = store {
                        let s = v
                            .resolve(&name, h, experts)
                            .map_err(|_| Error::MissingExlr8Codebook)?;
                        if !s.tensor.is(tensorfold_safetensors::DType::U8, &[expected]) {
                            return Err(Error::BadExlr8Shape);
                        }
                        l.selections[slot][group][i] = Some(s);
                    } else {
                        let _ = v.tensor(
                            name.as_str(),
                            tensorfold_safetensors::DType::U8,
                            &[expected],
                        )?;
                    }
                }
            }
            l.files[slot] = Some((*v).clone());
        }
        Ok(l)
    }

    /// The geometry the index declares, its signs tensor the hidden width
    /// (exlr8_layer.zig:246 inferGeometry).
    ///
    /// # Errors
    /// [`Error::BadExlr8Geometry`] for a signs tensor of another dtype, rank
    /// or width, or an index disagreeing with the metadata.
    pub fn infer_geometry(v: &View<'_>) -> Result<Geometry, Error> {
        let mut g = v.geometry;
        if let Some(entry) = v.names.get("signs.in") {
            if entry.dtype != tensorfold_safetensors::DType::I8 || entry.shape.len() != 1 {
                return Err(Error::BadExlr8Geometry);
            }
            if v.meta.contains_key("hidden_size") && entry.shape[0] != g.hidden {
                return Err(Error::BadExlr8Geometry);
            }
            g.hidden = entry.shape[0];
        }
        for (name, entry) in &v.names {
            if !name.ends_with(".index") || name.starts_with("shared.") {
                continue;
            }
            if entry.shape.len() != 4 || entry.shape[2] == 0 {
                return Err(Error::BadExlr8Geometry);
            }
            let intermediate = entry.shape[2]
                .checked_mul(128)
                .ok_or(Error::BadExlr8Geometry)?;
            if v.meta.contains_key("moe_intermediate_size") && intermediate != g.intermediate {
                return Err(Error::BadExlr8Geometry);
            }
            if v.meta.contains_key("n_routed_experts") && g.experts != entry.shape[0] {
                return Err(Error::BadExlr8Geometry);
            }
            g.experts = entry.shape[0];
            g.intermediate = intermediate;
            break;
        }
        if g.hidden == 0
            || g.hidden % 128 != 0
            || g.intermediate == 0
            || g.intermediate % 128 != 0
            || g.experts == 0
        {
            return Err(Error::BadExlr8Geometry);
        }
        Ok(g)
    }
}

/// The experts' refusals (their own set over the metadata's and the
/// experts').
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadExlr8Geometry,
    BadExlr8Shape,
    BadExlr8Layer,
    BadExlr8Widths,
    BadExlr8Expert,
    BadExlr8Half,
    BadExlr8Offset,
    BadExlr8Signs,
    UnsupportedExlr8Width,
    UnsupportedExlr8Gate,
    WidthNotStored,
    WidthFileMissing,
    MissingExlr8Index,
    MissingExlr8Tensor,
    MissingExlr8Codebook,
    Exlr8ChecksumMismatch,
    Qheal,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadExlr8Geometry => "BadExlr8Geometry",
            Error::BadExlr8Shape => "BadExlr8Shape",
            Error::BadExlr8Layer => "BadExlr8Layer",
            Error::BadExlr8Widths => "BadExlr8Widths",
            Error::BadExlr8Expert => "BadExlr8Expert",
            Error::BadExlr8Half => "BadExlr8Half",
            Error::BadExlr8Offset => "BadExlr8Offset",
            Error::BadExlr8Signs => "BadExlr8Signs",
            Error::UnsupportedExlr8Width => "UnsupportedExlr8Width",
            Error::UnsupportedExlr8Gate => "UnsupportedExlr8Gate",
            Error::WidthNotStored => "WidthNotStored",
            Error::WidthFileMissing => "WidthFileMissing",
            Error::MissingExlr8Index => "MissingExlr8Index",
            Error::MissingExlr8Tensor => "MissingExlr8Tensor",
            Error::MissingExlr8Codebook => "MissingExlr8Codebook",
            Error::Exlr8ChecksumMismatch => "Exlr8ChecksumMismatch",
            Error::Qheal => "Qheal",
        })
    }
}

impl std::error::Error for Error {}

impl From<meta::Error> for Error {
    fn from(_: meta::Error) -> Self {
        Error::BadExlr8Geometry
    }
}

impl From<crate::exlr8_qheal::Error> for Error {
    fn from(_: crate::exlr8_qheal::Error) -> Self {
        Error::Qheal
    }
}

impl From<crate::exlr8_profiles::Error> for Error {
    fn from(_: crate::exlr8_profiles::Error) -> Self {
        Error::BadExlr8Geometry
    }
}

/// The fp16 bits of a byte slice, in an owning slice (the port's arena
/// stand-in).
fn f16_slice(bytes: &[u8]) -> &[u16] {
    let values: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().expect("2 bytes")))
        .collect();
    Box::leak(values.into_boxed_slice())
}

/// The signs tensor's values, each 1 or -1
/// (exlr8_layer.zig:237 signs).
///
/// # Errors
/// [`Error::BadExlr8Signs`] for any other value.
pub fn signs(v: &View<'_>, name: &str, hidden: usize) -> Result<Vec<i8>, Error> {
    let t: Tensor<'_> = v
        .tensor(name, tensorfold_safetensors::DType::I8, &[hidden])
        .map_err(|_| Error::BadExlr8Signs)?;
    let values: Vec<i8> = t.data.iter().map(|b| *b as i8).collect();
    if values.iter().any(|value| *value != 1 && *value != -1) {
        return Err(Error::BadExlr8Signs);
    }
    Ok(values)
}

/// A comma list of widths (as f64) or store names into the 15 slots
/// (exlr8_layer.zig:233 parseList).
///
/// # Errors
/// A non-number width or an unknown store.
pub fn parse_list(
    v: &View<'_>,
    name: &str,
    out: &mut [bool; 15],
    widths: bool,
) -> Result<(), Error> {
    let Some(value) = v.meta.get(name) else {
        return Ok(());
    };
    for part in meta::string(Some(value))?.split(',') {
        // upstream tokenizes: empty fields are skipped, whitespace-only ones
        // still refuse
        if part.is_empty() {
            continue;
        }
        let text = part.trim_matches(' ');
        let store = if widths {
            let h: f64 = text.parse().map_err(|_| Error::BadExlr8Widths)?;
            Store::parse(&serde_json::Value::from(h)).map_err(|_| Error::BadExlr8Widths)?
        } else {
            Store::named(text).map_err(|_| Error::BadExlr8Widths)?
        };
        out[Layer::slot_of(store)?] = true;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exlr8_fixture::{Item, view};
    use serde_json::json;

    /// The slots round-trip the stores, the trellis ones only to twelve
    /// (exlr8_layer.zig:225).
    #[test]
    fn the_slots_round_trip_the_stores() {
        for slot in 1..=12usize {
            let store = Layer::store_at(slot);
            assert_eq!(store, Store::Trellis(slot as u8));
            assert_eq!(Layer::slot_of(store), Ok(slot));
        }
        assert_eq!(Layer::store_at(13), Store::Mxfp4);
        assert_eq!(Layer::store_at(14), Store::Fp8b32);
        assert_eq!(Layer::slot_of(Store::Mxfp4), Ok(13));
        assert_eq!(
            Layer::slot_of(Store::Trellis(13)),
            Err(Error::UnsupportedExlr8Width)
        );
        // a list marks its slots
        let mut out = [false; 15];
        let metadata = json!({"format": "exlr8-v2", "model": "GlmMoeDsaForCausalLM", "widths": "2, 4", "stores": "mxfp4"});
        let v = view(&metadata, &[]).unwrap();
        parse_list(&v, "widths", &mut out, true).unwrap();
        assert!(out[4] && out[8]);
        parse_list(&v, "stores", &mut out, false).unwrap();
        assert!(out[13]);
    }

    /// The geometry comes from the index: the signs tensor sets the hidden
    /// width and an index its experts and intermediate
    /// (exlr8_layer.zig:246).
    #[test]
    fn the_geometry_is_inferred_from_the_index() {
        let signs_bytes = vec![1u8; 128];
        // four i64 words a 4-d entry: [2, 3, 1, 2] is 96 bytes
        let index = vec![0u8; 96];
        let metadata = json!({"format": "exlr8-v2", "model": "GlmMoeDsaForCausalLM"});
        let v = view(
            &metadata,
            &[
                Item {
                    name: "signs.in",
                    dtype: "I8",
                    shape: &[128],
                    bytes: &signs_bytes,
                },
                Item {
                    name: "k1.index",
                    dtype: "I64",
                    shape: &[2, 3, 1, 2],
                    bytes: &index,
                },
            ],
        )
        .unwrap();
        let g = Layer::infer_geometry(&v).unwrap();
        assert_eq!(g.hidden, 128);
        assert_eq!(g.experts, 2);
        assert_eq!(g.intermediate, 128);
        // the signs are 1 or -1 only
        assert_eq!(signs(&v, "signs.in", 128).unwrap().len(), 128);
        let mut bad = vec![1u8; 128];
        bad[0] = 2;
        let metadata = json!({"format": "exlr8-v2", "model": "GlmMoeDsaForCausalLM"});
        let v = view(
            &metadata,
            &[Item {
                name: "signs.in",
                dtype: "I8",
                shape: &[128],
                bytes: &bad,
            }],
        )
        .unwrap();
        assert_eq!(signs(&v, "signs.in", 128), Err(Error::BadExlr8Signs));
    }
    /// A file-backed layer reads one unit at its offset with the selected
    /// book and side vectors, its checksum verified, and a tampered one
    /// refuses (exlr8_layer.zig:178).
    #[test]
    fn a_layer_reads_a_verified_unit() {
        use crate::exlr8_fixture::{view, Item};
        use crate::xxhash64;
        let d = std::env::temp_dir().join(format!("fz-exlr8-layer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("experts")).unwrap();

        let hidden = 128usize;
        let experts = 2usize;
        let units = 2usize;
        let projections = 3usize;
        let unit_bytes = hidden * 8 * 2; // halves 2
        // the index words: expert 1, gate, unit 1 at offset 0 of length unit_bytes
        let mut words = vec![0i64; experts * projections * units * 2];
        let at = projections * units + 1;
        words[at * 2] = 0;
        words[at * 2 + 1] = unit_bytes as i64;
        let sums = vec![0u8; experts * projections * units * 8];
        let signs = vec![1u8; hidden];
        let channel = vec![0u8; experts * units * 128 * 2];
        let blocks = vec![0u8; experts * (hidden / 128) * 2];
        // the checksum over the trellis, channel and block bytes of the unit read
        let trellis = vec![0u8; unit_bytes];
        let chan = &channel[(units + 1) * 256..][..256];
        let block = &blocks[hidden / 64..][..hidden / 64];
        let mut hasher = xxhash64::Hasher::init(0);
        hasher.update(&trellis);
        hasher.update(chan);
        hasher.update(block);
        let checksum = hasher.final_();
        let mut sums = sums;
        sums[at * 8..][..8].copy_from_slice(&checksum.to_le_bytes());

        let index_meta = serde_json::json!({
            "format": "exlr8-v2",
            "model": "GlmMoeDsaForCausalLM",
            "hidden_size": "128",
            "widths": "1",
        });
        let width_meta = serde_json::json!({"format": "exlr8-v2", "model": "GlmMoeDsaForCausalLM", "hidden_size": "128"});
        let width_data = vec![0u8; experts * units * unit_bytes];
        let width = view(
            &width_meta,
            &[
                Item {
                    name: "trellis.gate",
                    dtype: "U8",
                    shape: &[experts * units * unit_bytes],
                    bytes: &width_data,
                },
                Item {
                    name: "trellis.up",
                    dtype: "U8",
                    shape: &[experts * units * unit_bytes],
                    bytes: &width_data,
                },
                Item {
                    name: "trellis.down",
                    dtype: "U8",
                    shape: &[experts * units * unit_bytes],
                    bytes: &width_data,
                },
            ],
        )
        .unwrap();
        // the offset is absolute in the width file, known once its header is built
        words[at * 2] = width.data as i64;
        let words_bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        // write both files as the layer opens them from disk
        fn write_image(path: &std::path::Path, meta: &serde_json::Value, items: &[Item<'_>]) {
            let v = view(meta, items).unwrap();
            let end = v.memory.len();
            std::fs::write(path, &v.memory[..end]).unwrap();
        }
        write_image(
            &d.join("experts/exlr8-layer-000.index.safetensors"),
            &index_meta,
            &[
                Item {
                    name: "signs.in",
                    dtype: "I8",
                    shape: &[128],
                    bytes: &signs,
                },
                Item {
                    name: "signs.out",
                    dtype: "I8",
                    shape: &[128],
                    bytes: &signs,
                },
                Item {
                    name: "k1.index",
                    dtype: "I64",
                    shape: &[experts, projections, units, 2],
                    bytes: &words_bytes,
                },
                Item {
                    name: "k1.checksum",
                    dtype: "U64",
                    shape: &[experts, projections, units],
                    bytes: &sums,
                },
                Item {
                    name: "k1.gate.svh",
                    dtype: "F16",
                    shape: &[experts, units * 128],
                    bytes: &channel,
                },
                Item {
                    name: "k1.gate.su_block",
                    dtype: "F16",
                    shape: &[experts, hidden / 128],
                    bytes: &blocks,
                },
            ],
        );
        write_image(
            &d.join("experts/exlr8-layer-000.k1.safetensors"),
            &width_meta,
            &[
                Item {
                    name: "trellis.gate",
                    dtype: "U8",
                    shape: &[experts * units * unit_bytes],
                    bytes: &width_data,
                },
                Item {
                    name: "trellis.up",
                    dtype: "U8",
                    shape: &[experts * units * unit_bytes],
                    bytes: &width_data,
                },
                Item {
                    name: "trellis.down",
                    dtype: "U8",
                    shape: &[experts * units * unit_bytes],
                    bytes: &width_data,
                },
            ],
        );
        let root = d.to_str().unwrap();
        let mut wanted = [false; 15];
        wanted[2] = true;
        let layer = Layer::open_selected(root, 0, wanted).unwrap();
        assert_eq!(layer.shape.hidden, hidden);
        assert_eq!(layer.shape.experts, experts);
        let unit = layer.unit(1, Proj::Gate, 1, Store::Trellis(2)).unwrap();
        let Unit::Trellis(half) = unit else {
            panic!("a trellis")
        };
        assert_eq!(half.half_width, 2);
        assert_eq!(half.book, crate::exlr8_codebooks::Codebook::Mcg);
        assert_eq!(half.chan.len(), 128);
        // the same unit by its k reads the same
        assert_eq!(layer.half(1, Proj::Gate, 1, 1).unwrap().half_width, 2);
        // a unit not stored refuses
        assert_eq!(
            layer.half(0, Proj::Gate, 0, 1).err(),
            Some(Error::BadExlr8Offset)
        );
        std::fs::remove_dir_all(&d).unwrap();
    }
}

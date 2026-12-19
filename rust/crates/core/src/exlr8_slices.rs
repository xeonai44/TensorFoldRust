//! Packed cyclic TP index slices, including native stores, mixed ids and
//! pre-healed manifest bundles.
//!
//! Port of `zig/src/core/exlr8_slices.zig` (233 lines), first part: the slice
//! and its layer identity. The unit reads follow.

use serde_json::Value;

use crate::exl3_format::f64_of_f16_bits;
use crate::exlr8_codebooks::Codebook;
use crate::exlr8_experts::Proj;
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

impl From<crate::exlr8_qheal::Error> for Error {
    fn from(_: crate::exlr8_qheal::Error) -> Self {
        Error::NonfiniteExlr8Overlay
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
    /// A unit of `weights` at `at`, the shared expert's own index folded
    /// (exlr8_slices.zig:123 unit).
    ///
    /// # Errors
    /// As [`Layer::read_unit`] with no base to verify.
    pub fn unit<'w>(
        &'w self,
        weights: &'w View<'w>,
        at: usize,
        proj: Proj,
    ) -> Result<crate::exlr8_layer::Unit<'w>, Error> {
        self.read_unit(weights, None, at, proj)
    }

    /// One packed unit read from `weights`, its tensor checked and its half's side vectors
    /// taken from the slice (exlr8_slices.zig:127 readUnit).
    ///
    /// # Errors
    /// A bad offset, a codebook mismatch, a checksum mismatch, or a bad identity.
    pub fn read_unit<'w>(
        &'w self,
        weights: &'w View<'w>,
        base_index: Option<&'w View<'w>>,
        at: usize,
        proj: Proj,
    ) -> Result<crate::exlr8_layer::Unit<'w>, Error> {
        use crate::exlr8_layer::Unit;
        let (e, u) = self.identity(at)?;
        let p = proj as usize;
        let index = at * 3 + p;
        let offset = i64::from_le_bytes(
            self.offsets.data[index * 8..][..8]
                .try_into()
                .expect("8 bytes"),
        );
        let offset = usize::try_from(offset).map_err(|_| Error::BadExlr8Offset)?;
        let count = self.slice.unit_bytes;
        if offset < weights.data
            || offset > weights.memory.len()
            || count > weights.memory.len() - offset
        {
            return Err(Error::BadExlr8Offset);
        }
        let bytes = &weights.memory[offset..][..count];
        let sum = u64::from_le_bytes(
            self.sums.data[index * 8..][..8]
                .try_into()
                .expect("8 bytes"),
        );
        let shared = e == self.geometry.experts;
        let base = format!(
            "{}{}.{}",
            if shared { "shared." } else { "" },
            // upstream names the weights tensor "trellis"; the store's own
            // name is only for the base index (exlr8_slices.zig:133)
            if matches!(self.slice.store, Store::Trellis(_)) {
                "trellis".to_owned()
            } else {
                store_name(self.slice.store)
            },
            proj.name()
        );
        let (tensor, result) = match self.slice.store {
            Store::Trellis(h) => {
                let selected =
                    weights.resolve(&base, h, if shared { 1 } else { self.geometry.experts })?;
                let book = self.books[if let Some(ids) = self.ids.as_ref() {
                    usize::from(ids.data[at])
                } else {
                    0
                }];
                let t = crate::exlr8_codebooks::Trellis::init(h, book)?;
                let authoritative = selected.trellis(if shared { 0 } else { e })?;
                if t != authoritative || self.ids.is_none() != selected.ids.is_none() {
                    return Err(Error::Exlr8SliceCodebookMismatch);
                }
                let authoritative_at = if shared { 0 } else { e };
                if let Some(ids) = self.ids.as_ref()
                    && ids.data[at] != selected.ids.expect("checked above")[authoritative_at]
                {
                    return Err(Error::Exlr8SliceCodebookMismatch);
                }
                let b = (e * 3 + p) * self.geometry.hidden / 128;
                let mut half = crate::exlr8_experts::Half {
                    k: t.halves / 2,
                    half_width: t.halves,
                    book: t.book,
                    dims: self.geometry.hidden,
                    codebook_id: self.ids.as_ref().map(|ids| ids.data[at]),
                    proj,
                    trellis: bytes,
                    chan: f16_slice(
                        self.chan.as_ref().expect("trellis has chan").data,
                        (at * 3 + p) * 128,
                        128,
                    ),
                    block: f16_slice(
                        self.block.as_ref().expect("trellis has block").data,
                        b,
                        self.geometry.hidden / 128,
                    ),
                    signs: i8_slice(
                        self.signs.as_ref().expect("trellis has signs").data,
                        if proj == Proj::Down {
                            self.geometry.hidden
                        } else {
                            0
                        },
                        self.geometry.hidden,
                    ),
                    checksum: sum,
                    base_verified: false,
                };
                if let Some(base_view) = base_index {
                    self.verify_base(base_view, &half, e, u, offset)?;
                    half.base_verified = true;
                }
                if !half.verify() {
                    return Err(Error::Exlr8ChecksumMismatch);
                }
                (selected.tensor, Unit::Trellis(half))
            }
            store => {
                let tensor = weights.get(&base).ok_or(Error::MissingExlr8Tensor)?;
                let n = crate::exlr8_native::Native {
                    store,
                    hidden: self.geometry.hidden,
                    down: proj == Proj::Down,
                    bytes,
                    checksum: sum,
                };
                if !n.verify() {
                    return Err(Error::Exlr8ChecksumMismatch);
                }
                (tensor, Unit::Native(n))
            }
        };
        let start = tensor.data.as_ptr() as usize - weights.memory.as_ptr() as usize;
        if offset < start
            || offset - start > tensor.data.len()
            || count > tensor.data.len() - (offset - start)
        {
            return Err(Error::BadExlr8Offset);
        }
        Ok(result)
    }

    /// The rank's healed unit: the overlay substitutes eligible side vectors after the base checksum
    /// (exlr8_slices.zig:117 healedUnit).
    ///
    /// # Errors
    /// As [`Layer::unit`] and the overlay's.
    pub fn healed_unit<'w>(
        &'w self,
        weights: &'w View<'w>,
        base_index: &'w View<'w>,
        overlay: &crate::exlr8_qheal::Overlay<'w>,
        at: usize,
        proj: Proj,
    ) -> Result<crate::exlr8_layer::Unit<'w>, Error> {
        if self.slice.prehealed {
            return self.read_unit(weights, Some(base_index), at, proj);
        }
        let mut result = self.unit(weights, at, proj)?;
        if let crate::exlr8_layer::Unit::Trellis(half) = &mut result {
            let (e, u) = self.identity(at)?;
            *half = overlay
                .half(
                    base_index,
                    self.number as usize,
                    e,
                    u,
                    self.slice.store,
                    half.clone(),
                )
                .map_err(|_| Error::Exlr8ChecksumMismatch)?;
            let prefix = format!(
                "slices.tp{}.{}.rank{}.L{:03}",
                self.slice.tp,
                store_name(self.slice.store),
                self.slice.rank,
                self.number
            );
            if let Some(chan) = slice_override(
                &overlay.view,
                &prefix,
                "chan",
                self.chan.as_ref().expect("chan"),
            )? {
                half.chan = f16_slice(chan.data, (at * 3 + proj as usize) * 128, 128);
            }
            if let Some(block) = slice_override(
                &overlay.view,
                &prefix,
                "block",
                self.block.as_ref().expect("block"),
            )? {
                let offset = (e * 3 + proj as usize) * self.geometry.hidden / 128;
                half.block = f16_slice(block.data, offset, self.geometry.hidden / 128);
            }
        }
        Ok(result)
    }

    /// The base index's checksum, offset, channel and block against the healed half
    /// (exlr8_slices.zig:181 verifyBase).
    ///
    /// # Errors
    /// A base mismatch or a non-finite healed value.
    fn verify_base(
        &self,
        base: &View<'_>,
        healed: &crate::exlr8_experts::Half<'_>,
        expert: usize,
        unit_: usize,
        offset: usize,
    ) -> Result<(), Error> {
        let shared = expert == self.geometry.experts;
        let prefix = if shared { "shared." } else { "" };
        let store = store_name(self.slice.store);
        let experts = if shared { 1 } else { self.geometry.experts };
        let units = if shared {
            self.geometry
                .shared_intermediate
                .unwrap_or(self.geometry.intermediate)
                / 128
        } else {
            self.geometry.units()
        };
        let e = if shared { 0 } else { expert };
        let p = healed.proj as usize;
        let index = (e * 3 + p) * units + unit_;
        let offsets = base.tensor(
            &format!("{prefix}{store}.index"),
            tensorfold_safetensors::DType::I64,
            &[experts, 3, units, 2],
        )?;
        let sums = base.tensor(
            &format!("{prefix}{store}.checksum"),
            tensorfold_safetensors::DType::U64,
            &[experts, 3, units],
        )?;
        let base_offset =
            i64::from_le_bytes(offsets.data[index * 16..][..8].try_into().expect("8 bytes"));
        let base_length = i64::from_le_bytes(
            offsets.data[index * 16 + 8..][..8]
                .try_into()
                .expect("8 bytes"),
        );
        let (base_offset, base_length) = (
            usize::try_from(base_offset).map_err(|_| Error::BadExlr8Offset)?,
            usize::try_from(base_length).map_err(|_| Error::BadExlr8Offset)?,
        );
        let sum = u64::from_le_bytes(sums.data[index * 8..][..8].try_into().expect("8 bytes"));
        if base_offset != offset || base_length != self.slice.unit_bytes || sum != healed.checksum {
            return Err(Error::Exlr8SliceBaseMismatch);
        }
        let channel = base.tensor(
            &format!(
                "{prefix}{store}.{}.{}",
                healed.proj.name(),
                if healed.proj == Proj::Down {
                    "suh"
                } else {
                    "svh"
                }
            ),
            tensorfold_safetensors::DType::F16,
            &[experts, units * 128],
        )?;
        let blocks = base.tensor(
            &format!(
                "{prefix}{store}.{}.{}",
                healed.proj.name(),
                if healed.proj == Proj::Down {
                    "sv_block"
                } else {
                    "su_block"
                }
            ),
            tensorfold_safetensors::DType::F16,
            &[experts, self.geometry.hidden / 128],
        )?;
        let signs = base.tensor(
            if healed.proj == Proj::Down {
                "signs.out"
            } else {
                "signs.in"
            },
            tensorfold_safetensors::DType::I8,
            &[self.geometry.hidden],
        )?;
        if signs.data
            != healed
                .signs
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        {
            return Err(Error::Exlr8SliceBaseMismatch);
        }
        let mut original = healed.clone();
        original.chan = f16_slice(channel.data, (e * units + unit_) * 128, 128);
        original.block = f16_slice(
            blocks.data,
            e * self.geometry.hidden / 128,
            self.geometry.hidden / 128,
        );
        if !original.verify() {
            return Err(Error::Exlr8ChecksumMismatch);
        }
        for v in healed.chan {
            if !(f64_of_f16_bits(*v) as f32).is_finite() {
                return Err(Error::NonfiniteExlr8Overlay);
            }
        }
        for v in healed.block {
            if !(f64_of_f16_bits(*v) as f32).is_finite() {
                return Err(Error::NonfiniteExlr8Overlay);
            }
        }
        Ok(())
    }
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

/// The store's file stem.
fn store_name(store: Store) -> String {
    store.name()
}

/// The fp16 bits at `start` in an owning slice (the port's arena stand-in).
fn f16_slice(bytes: &[u8], start: usize, n: usize) -> &'static [u16] {
    let values: Vec<u16> = bytes[start * 2..][..n * 2]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().expect("2 bytes")))
        .collect();
    Box::leak(values.into_boxed_slice())
}

/// The signed bytes at `start` in an owning slice.
fn i8_slice(bytes: &[u8], start: usize, n: usize) -> &'static [i8] {
    let values: Vec<i8> = bytes[start..][..n].iter().map(|b| *b as i8).collect();
    Box::leak(values.into_boxed_slice())
}

/// One sliced tensor's override, its dtype and shape checked (exlr8_slices.zig:210
/// sliceOverride).
///
/// # Errors
/// [`Error::BadExlr8OverlayShape`] for a mismatched dtype, rank or shape, or a
/// non-finite value.
fn slice_override<'v>(
    view: &'v View<'v>,
    prefix: &str,
    suffix: &str,
    base: &tensorfold_safetensors::Tensor<'v>,
) -> Result<Option<tensorfold_safetensors::Tensor<'v>>, Error> {
    let Some(replacement) = view.get(&format!("{prefix}.{suffix}")) else {
        return Ok(None);
    };
    if replacement.dtype != base.dtype || replacement.shape != base.shape {
        return Err(Error::BadExlr8OverlayShape);
    }
    crate::exlr8_qheal::finite(&replacement)?;
    Ok(Some(replacement))
}

/// A manifest's pre-healed bundle for one rank, when it has one
/// (exlr8_slices.zig:216 bundled): the slice's metadata is the manifest's
/// `slices` entry, its names the prefixed ones, and it is marked pre-healed.
///
/// # Errors
/// The slice's refusal, or an identity mismatch.
pub fn bundled<'a>(
    manifest: &'a View<'a>,
    tp: usize,
    store: Store,
    rank: usize,
    set: Option<&str>,
) -> Result<Option<Slice<'a>>, Error> {
    let identity = format!("tp{tp}/{}/rank{rank}", store.name());
    if !manifest.meta.contains_key("slices") {
        return Ok(None);
    }
    let document = manifest.metadata_json("slices")?;
    let metadata = meta::object(Some(&document))?;
    let Some(entry) = metadata.get(&identity) else {
        return Ok(None);
    };
    let mut view = manifest.clone();
    view.names.clear();
    view.meta = meta::object(Some(entry))?.clone();
    view.meta.insert(
        "format".to_owned(),
        Value::String("exlr8-v4-index-slice".to_owned()),
    );
    view.geometry = Geometry::parse(&view.meta)?;
    let prefix = format!("slices.tp{tp}.{}.rank{rank}.", store.name());
    for (name, tensor) in &manifest.names {
        if name.starts_with(&prefix) {
            view.names
                .insert(name[prefix.len()..].to_owned(), tensor.clone());
        }
    }
    let mut slice = Slice::init(view, set)?;
    slice.prehealed = true;
    if slice.tp != tp || slice.rank != rank || slice.store != store {
        return Err(Error::Exlr8SliceIdentity);
    }
    Ok(Some(slice))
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
        // a manifest bundles the same slice pre-healed under its prefix
        let manifest_meta = serde_json::json!({
            "format": "exlr8-v4-manifest",
            "slices": format!("{{\"tp1/k2/rank0\": {metadata}}}"),
        });
        let mut bundled_items: Vec<Item> = Vec::new();
        for item in &items {
            let prefixed = format!("slices.tp1.k2.rank0.{}", item.name);
            bundled_items.push(Item {
                name: Box::leak(prefixed.into_boxed_str()),
                dtype: item.dtype,
                shape: item.shape,
                bytes: item.bytes,
            });
        }
        let v = view(&manifest_meta, &bundled_items).unwrap();
        let bundled_slice = bundled(&v, 1, Store::Trellis(4), 0, Some("set-a"))
            .unwrap()
            .unwrap();
        assert!(bundled_slice.prehealed);
        assert_eq!(bundled_slice.layer(0).unwrap().identity(0).unwrap(), (0, 0));
        // a missing identity is no bundle, a mismatched one refuses
        assert!(
            bundled(&v, 2, Store::Trellis(4), 0, None)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            bundled(&v, 1, Store::Trellis(4), 0, Some("set-b")).err(),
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

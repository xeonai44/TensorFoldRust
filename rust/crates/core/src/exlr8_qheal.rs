//! Qheal substitutes only eligible finite side data, after the original
//! stored bytes pass their checksums.
//!
//! Port of `zig/src/core/exlr8_qheal.zig` (150 lines): the overlay and its
//! address grammar. `half` waits on the experts' `Half` and the layer
//! geometry.

use tensorfold_safetensors::{DType, Tensor};

use crate::exlr8_dense as dense;
use crate::exlr8_metadata::{self as meta, View};

/// The overlay's refusals (its own set over the metadata's and the dense's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    IneligibleExlr8Overlay,
    BadExlr8OverlayShape,
    Exlr8OverlayTargetMissing,
    BadExlr8OverlayNamespace,
    NonfiniteExlr8Overlay,
    Exlr8ChecksumMismatch,
    Metadata,
    Dense,
    Layer,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::IneligibleExlr8Overlay => "IneligibleExlr8Overlay",
            Error::BadExlr8OverlayShape => "BadExlr8OverlayShape",
            Error::Exlr8OverlayTargetMissing => "Exlr8OverlayTargetMissing",
            Error::BadExlr8OverlayNamespace => "BadExlr8OverlayNamespace",
            Error::NonfiniteExlr8Overlay => "NonfiniteExlr8Overlay",
            Error::Exlr8ChecksumMismatch => "Exlr8ChecksumMismatch",
            Error::Metadata => "Metadata",
            Error::Dense => "Dense",
            Error::Layer => "Layer",
        })
    }
}

impl std::error::Error for Error {}

impl From<meta::Error> for Error {
    fn from(_: meta::Error) -> Self {
        Error::Metadata
    }
}

impl From<dense::Error> for Error {
    fn from(_: dense::Error) -> Self {
        Error::Dense
    }
}

impl From<crate::exlr8_layer::Error> for Error {
    fn from(_: crate::exlr8_layer::Error) -> Self {
        Error::Layer
    }
}

/// One tensor's place in the overlay (exlr8_qheal.zig:81 Address).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Address<'a> {
    pub namespace: &'a str,
    pub name: &'a str,
    pub expert: bool,
    pub slice: bool,
}

/// The overlay view over a manifest's sidecar (exlr8_qheal.zig:7 Overlay).
#[derive(Clone, Debug)]
pub struct Overlay<'a> {
    pub view: View<'a>,
}

impl<'a> Overlay<'a> {
    /// The overlay admitted: every name a legal address, every non-slice one
    /// eligible, and the finite `chan`/`block` slices checked
    /// (exlr8_qheal.zig:9).
    ///
    /// # Errors
    /// [`Error::BadExlr8OverlayNamespace`], [`Error::IneligibleExlr8Overlay`]
    /// or [`Error::NonfiniteExlr8Overlay`].
    pub fn init(view: View<'a>) -> Result<Overlay<'a>, Error> {
        for name in view.names.keys() {
            let target = address(name)?;
            if !target.slice && !eligible(target.name, target.expert) {
                return Err(Error::IneligibleExlr8Overlay);
            }
            if target.slice && (target.name == "chan" || target.name == "block") {
                finite(&view.get(name).expect("named in the header"))?;
            }
        }
        Ok(Overlay { view })
    }

    /// Every overlay tensor of `namespace` checked against the base
    /// (exlr8_qheal.zig:17).
    ///
    /// # Errors
    /// [`Error::Exlr8OverlayTargetMissing`] or a replacement's refusal.
    pub fn validate(&self, base: &View<'_>, namespace: &str) -> Result<(), Error> {
        for name in self.view.names.keys() {
            let target = address(name)?;
            if target.slice || namespace != target.namespace {
                continue;
            }
            let _ = self.replace(base, namespace, target.name)?;
        }
        Ok(())
    }

    /// The base tensor `name` replaced by the overlay's when one is there, the
    /// dtype, rank and shape checked, the suffix allowed and the value finite
    /// (exlr8_qheal.zig:24).
    ///
    /// # Errors
    /// A missing target, an ineligible one, a shape's or a non-finite value.
    pub fn replace(
        &self,
        base: &View<'_>,
        namespace: &str,
        name: &str,
    ) -> Result<Tensor<'static>, Error> {
        let original = static_of(base.get(name).ok_or(Error::Exlr8OverlayTargetMissing)?);
        let full = format!("{namespace}.{name}");
        let Some(replacement) = self.view.get(&full) else {
            return Ok(original);
        };
        let target = address(&full)?;
        if target.slice || !eligible(name, target.expert) {
            return Err(Error::IneligibleExlr8Overlay);
        }
        if original.dtype != replacement.dtype || original.shape != replacement.shape {
            return Err(Error::BadExlr8OverlayShape);
        }
        if !target.expert && original.shape.len() > 1 {
            let dot = name.rfind('.').ok_or(Error::IneligibleExlr8Overlay)?;
            let suffix = &name[dot + 1..];
            if !["suh", "svh", "s4", "s8", "scale", "e8m0"].contains(&suffix) {
                return Err(Error::IneligibleExlr8Overlay);
            }
        }
        finite(&replacement)?;
        Ok(static_of(replacement))
    }

    /// The matrix with its data tensors healed, the base's checksums first
    /// (exlr8_qheal.zig:43).
    ///
    /// # Errors
    /// A failed checksum, a missing target, or the healed matrix's check.
    pub fn matrix(
        &self,
        base: &View<'_>,
        namespace: &str,
        m: &dense::Matrix<'_>,
    ) -> Result<dense::Matrix<'static>, Error> {
        if !m.verify().map_err(|_| Error::Dense)? {
            return Err(Error::Exlr8ChecksumMismatch);
        }
        self.validate(base, namespace)?;
        let mut data: [Option<Tensor<'static>>; 3] = [None, None, None];
        for (i, slot) in data
            .iter_mut()
            .enumerate()
            .take(dense::parts(m.record.format).len())
        {
            let part = m.part(i);
            let mut found = false;
            for name in base.names.keys() {
                let original = base.get(name).expect("named in the header");
                if std::ptr::eq(original.data.as_ptr(), part.data.as_ptr())
                    && original.data.len() == part.data.len()
                {
                    *slot = Some(self.replace(base, namespace, name)?);
                    found = true;
                    break;
                }
            }
            if !found {
                return Err(Error::Exlr8OverlayTargetMissing);
            }
        }
        let healed = dense::Matrix {
            record: m.record,
            data,
            checksum: m.checksum.as_ref().map(|t| {
                static_of(Tensor {
                    dtype: t.dtype,
                    shape: t.shape,
                    data: t.data,
                })
            }),
            book: m.book,
            base_verified: true,
            source_file: m.source_file,
        };
        healed.check()?;
        Ok(healed)
    }
}

/// The fp16 bits at `start` in an owning slice (the port's arena stand-in).
fn f16_static(bytes: &[u8], start: usize, n: usize) -> &'static [u16] {
    let values: Vec<u16> = bytes[start * 2..][..n * 2]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().expect("2 bytes")))
        .collect();
    Box::leak(values.into_boxed_slice())
}

impl Overlay<'_> {
    /// The half healed by the overlay: its channel and block vectors replaced
    /// from eligible finite side data, after the stored bytes' checksums
    /// (exlr8_qheal.zig:60).
    ///
    /// # Errors
    /// A failed checksum, a target's address or shape, or a missing tensor.
    pub fn half(
        &self,
        base: &View<'_>,
        layer: usize,
        expert: usize,
        unit: usize,
        store: crate::exlr8_metadata::Store,
        h: crate::exlr8_experts::Half<'static>,
    ) -> Result<crate::exlr8_experts::Half<'static>, Error> {
        if !h.verify() {
            return Err(Error::Exlr8ChecksumMismatch);
        }
        let namespace = format!("experts.L{layer:03}");
        self.validate(base, &namespace)?;
        let geometry = crate::exlr8_layer::Layer::infer_geometry(base)?;
        let shared = expert == geometry.experts;
        let e = if shared { 0 } else { expert };
        let prefix = if shared { "shared." } else { "" };
        let key = store.name();
        let channel = self.replace(
            base,
            &namespace,
            &format!(
                "{prefix}{key}.{}.{}",
                h.proj.name(),
                if h.proj == crate::exlr8_experts::Proj::Down {
                    "suh"
                } else {
                    "svh"
                }
            ),
        )?;
        let blocks = self.replace(
            base,
            &namespace,
            &format!(
                "{prefix}{key}.{}.{}",
                h.proj.name(),
                if h.proj == crate::exlr8_experts::Proj::Down {
                    "sv_block"
                } else {
                    "su_block"
                }
            ),
        )?;
        let mut healed = h.clone();
        let units = channel.shape[1] / 128;
        healed.chan = f16_static(channel.data, (e * units + unit) * 256, 256);
        healed.block = f16_static(blocks.data, e * h.dims / 64, h.dims / 64);
        healed.base_verified = true;
        Ok(healed)
    }
}

/// A tensor owning its bytes (the healed matrix outlives the base view).
fn static_of(t: Tensor<'_>) -> Tensor<'static> {
    Tensor {
        dtype: t.dtype,
        shape: Box::leak(t.shape.to_vec().into_boxed_slice()),
        data: Box::leak(t.data.to_vec().into_boxed_slice()),
    }
}

/// The namespace and tensor name a full overlay key names
/// (exlr8_qheal.zig:82).
///
/// # Errors
/// [`Error::BadExlr8OverlayNamespace`] for a key off the grammar.
pub fn address(name: &str) -> Result<Address<'_>, Error> {
    let mut fields = name.split('.');
    let family = fields.next().ok_or(Error::BadExlr8OverlayNamespace)?;
    let expert = family == "experts";
    if family == "vocab" {
        if name.len() <= 6 {
            return Err(Error::BadExlr8OverlayNamespace);
        }
        return Ok(Address {
            namespace: &name[..5],
            name: &name[6..],
            expert: false,
            slice: false,
        });
    }
    if family == "slices" {
        let tp = fields.next().ok_or(Error::BadExlr8OverlayNamespace)?;
        let store = fields.next().ok_or(Error::BadExlr8OverlayNamespace)?;
        let rank = fields.next().ok_or(Error::BadExlr8OverlayNamespace)?;
        let layer = fields.next().ok_or(Error::BadExlr8OverlayNamespace)?;
        let tensor = fields.next().ok_or(Error::BadExlr8OverlayNamespace)?;
        if !tp.starts_with("tp")
            || !rank.starts_with("rank")
            || layer.len() != 4
            || !layer.starts_with('L')
            || fields.next().is_some()
        {
            return Err(Error::BadExlr8OverlayNamespace);
        }
        let ranks: usize = tp[2..]
            .parse()
            .map_err(|_| Error::BadExlr8OverlayNamespace)?;
        let r: usize = rank[4..]
            .parse()
            .map_err(|_| Error::BadExlr8OverlayNamespace)?;
        if ranks == 0 || r >= ranks {
            return Err(Error::BadExlr8OverlayNamespace);
        }
        let _ = meta::Store::named(store).map_err(|_| Error::BadExlr8OverlayNamespace)?;
        let _: u16 = layer[1..]
            .parse()
            .map_err(|_| Error::BadExlr8OverlayNamespace)?;
        if ![
            "units", "offset", "checksum", "chan", "block", "signs", "codebook",
        ]
        .contains(&tensor)
        {
            return Err(Error::BadExlr8OverlayNamespace);
        }
        return Ok(Address {
            namespace: &name[..name.len() - tensor.len() - 1],
            name: tensor,
            expert: false,
            slice: true,
        });
    }
    if !expert && family != "dense" && family != "extra" {
        return Err(Error::BadExlr8OverlayNamespace);
    }
    let section = fields.next().ok_or(Error::BadExlr8OverlayNamespace)?;
    if family == "extra"
        && section
            .chars()
            .any(|c| !c.is_ascii_alphanumeric() && c != '-' && c != '_')
    {
        return Err(Error::BadExlr8OverlayNamespace);
    }
    if section.is_empty() || name.len() <= family.len() + section.len() + 2 {
        return Err(Error::BadExlr8OverlayNamespace);
    }
    if family != "extra" {
        if section.len() != 4 || !section.starts_with('L') {
            return Err(Error::BadExlr8OverlayNamespace);
        }
        let _: u16 = section[1..]
            .parse()
            .map_err(|_| Error::BadExlr8OverlayNamespace)?;
    }
    let end = family.len() + 1 + section.len();
    Ok(Address {
        namespace: &name[..end],
        name: &name[end + 1..],
        expert,
        slice: false,
    })
}

/// Whether a name may be healed: no stored data of a matrix or expert, no
/// error rows, and an expert's only its scale-block parts
/// (exlr8_qheal.zig:121).
fn eligible(name: &str, expert: bool) -> bool {
    for part in name.split('.') {
        if [
            "trellis",
            "rows",
            "q4",
            "q8",
            "fp8",
            "bf16",
            "fp32",
            "record",
            "index",
            "checksum",
            "signs",
            "heldout_tokens",
        ]
        .contains(&part)
            || part.starts_with("err_")
        {
            return false;
        }
    }
    let Some(dot) = name.rfind('.') else {
        return !expert;
    };
    let suffix = &name[dot + 1..];
    if expert {
        let Some(proj_dot) = name[..dot].rfind('.') else {
            return false;
        };
        let proj = &name[proj_dot + 1..dot];
        return (proj == "gate" || proj == "up") && (suffix == "svh" || suffix == "su_block")
            || proj == "down" && (suffix == "suh" || suffix == "sv_block");
    }
    true
}

/// Every element finite (a dtype the check does not read passes)
/// (exlr8_qheal.zig:139).
///
/// # Errors
/// [`Error::NonfiniteExlr8Overlay`] for a NaN or infinite value.
pub fn finite(t: &Tensor<'_>) -> Result<(), Error> {
    let size = t.dtype.size();
    for i in 0..t.data.len() / size {
        let value: f64 = match t.dtype {
            DType::F16 => crate::exl3_format::f64_of_f16_bits(u16::from_le_bytes(
                t.data[2 * i..][..2].try_into().expect("2 bytes"),
            )),
            DType::BF16 => f64::from(f32::from_bits(
                u32::from(u16::from_le_bytes(
                    t.data[2 * i..][..2].try_into().expect("2 bytes"),
                )) << 16,
            )),
            DType::F32 => f64::from(f32::from_le_bytes(
                t.data[4 * i..][..4].try_into().expect("4 bytes"),
            )),
            DType::F64 => f64::from_le_bytes(t.data[8 * i..][..8].try_into().expect("8 bytes")),
            _ => continue,
        };
        if !value.is_finite() {
            return Err(Error::NonfiniteExlr8Overlay);
        }
    }
    Ok(())
}

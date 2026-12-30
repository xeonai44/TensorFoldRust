//! Projection loading preserves dense BF16 bits and MXFP8 codes/scales;
//! affine layouts keep their existing packer.
//!
//! Port of `zig/src/families/flashnext/cuda_projection_load.zig` (564 lines):
//! the owned plane readers, stitched reads, row/column cuts, pointed row
//! ranges, and dequantization to BF16. The CUDA uploads (`load`,
//! `loadCut`, `loadStitched`, `loadStitchedCut`, `loadHead`, `loadNativeHc`)
//! wait for the flashnext CUDA tranche; their host validation lives in the
//! pure functions here.

use crate::cuda_modelopt_experts::Cut;
use tensorfold_core::quant;
use tensorfold_safetensors::{DType, Tensor};

/// The module's refusals (upstream's inline error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingTensor,
    UnexpectedTensor,
    UnsupportedQuantization,
    BadSplit,
    UnevenExpertSplit,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingTensor => "MissingTensor",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
            Error::BadSplit => "BadSplit",
            Error::UnevenExpertSplit => "UnevenExpertSplit",
        })
    }
}

impl std::error::Error for Error {}

/// A tensor source for the projection loaders (upstream's `store: anytype`
/// with `tensor(name) !Tensor`).
pub trait Store {
    fn tensor<'a>(&'a mut self, name: &str) -> Result<Tensor<'a>, Error>;
}

/// Owned MXFP8 planes (upstream `cuda_projection_load.zig:11  pub const Micro`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Micro {
    pub n: usize,
    pub k: usize,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
}

/// Own each plane before the store advances to a possibly different mapped shard.
pub fn read_micro<S: Store + ?Sized>(store: &mut S, prefix: &str) -> Result<Micro, Error> {
    let w = store.tensor(&format!("{prefix}.weight"))?;
    if w.dtype != DType::F8E4M3
        || w.rank() != 2
        || w.dim(0) == 0
        || w.dim(1) == 0
        || w.dim(1) % 64 != 0
    {
        return Err(Error::UnexpectedTensor);
    }
    let n = w.dim(0);
    let k = w.dim(1);
    let count = n.checked_mul(k).ok_or(Error::UnexpectedTensor)?;
    if w.data.len() != count {
        return Err(Error::UnexpectedTensor);
    }
    let codes = w.data.to_vec();
    let s = store.tensor(&format!("{prefix}.weight_scale"))?;
    let scale_shape = [n, k / 32];
    if !s.is(DType::U8, &scale_shape) || s.data.len() != count / 32 {
        return Err(Error::UnexpectedTensor);
    }
    let scales = s.data.to_vec();
    Ok(Micro {
        n,
        k,
        codes,
        scales,
    })
}

/// Concatenate output rows of compatible projections without converting or
/// recalibrating either plane.
pub fn read_stitched<S: Store + ?Sized>(
    store: &mut S,
    prefix: &str,
    names: &[&str],
) -> Result<Micro, Error> {
    if names.is_empty() || names.len() > 6 {
        return Err(Error::UnexpectedTensor);
    }
    let mut parts: Vec<Micro> = Vec::with_capacity(names.len());
    let mut n: usize = 0;
    let mut k: usize = 0;
    for name in names {
        let part = read_micro(store, &format!("{prefix}{name}"))?;
        if k != 0 && k != part.k {
            return Err(Error::UnexpectedTensor);
        }
        k = part.k;
        n = n.checked_add(part.n).ok_or(Error::UnexpectedTensor)?;
        parts.push(part);
    }
    let count = n.checked_mul(k).ok_or(Error::UnexpectedTensor)?;
    let mut codes = vec![0u8; count];
    let mut scales = vec![0u8; count / 32];
    let mut row: usize = 0;
    for part in &parts {
        codes[row * k..][..part.codes.len()].copy_from_slice(&part.codes);
        scales[row * (k / 32)..][..part.scales.len()].copy_from_slice(&part.scales);
        row += part.n;
    }
    Ok(Micro {
        n,
        k,
        codes,
        scales,
    })
}

/// Owned NVFP4 planes (upstream `cuda_projection_load.zig:102  pub const Nvfp4`).
#[derive(Clone, Debug, PartialEq)]
pub struct Nvfp4 {
    pub n: usize,
    pub k: usize,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    pub global_scale: f32,
}

pub fn read_nvfp4<S: Store + ?Sized>(store: &mut S, prefix: &str) -> Result<Nvfp4, Error> {
    let w = store.tensor(&format!("{prefix}.weight"))?;
    if w.dtype != DType::U8
        || w.rank() != 2
        || w.dim(0) == 0
        || w.dim(1) == 0
        || w.dim(1) % 32 != 0
    {
        return Err(Error::UnexpectedTensor);
    }
    let n = w.dim(0);
    let k = w.dim(1) * 2;
    if w.data.len() != n * (k / 2) {
        return Err(Error::UnexpectedTensor);
    }
    let codes = w.data.to_vec();
    let s = store.tensor(&format!("{prefix}.weight_scale"))?;
    let scale_shape = [n, k / 16];
    if !s.is(DType::F8E4M3, &scale_shape) || s.data.len() != n * (k / 16) {
        return Err(Error::UnexpectedTensor);
    }
    let scales = s.data.to_vec();
    let s2 = store.tensor(&format!("{prefix}.weight_scale_2"))?;
    if s2.dtype != DType::F32 || s2.data.len() != 4 {
        return Err(Error::UnexpectedTensor);
    }
    let gs = f32::from_le_bytes(s2.data[..4].try_into().expect("4 bytes"));
    if !gs.is_finite() {
        return Err(Error::UnexpectedTensor);
    }
    Ok(Nvfp4 {
        n,
        k,
        codes,
        scales,
        global_scale: gs,
    })
}

/// One part of joined NVFP4 projections (upstream `pub const Nvfp4Part`).
#[derive(Clone, Debug, PartialEq)]
pub struct Nvfp4Part {
    pub value: Nvfp4,
    pub whole_n: usize,
}

/// Joined NVFP4 parts preserving each part's stored codes, scales and
/// weight_scale_2 without recalibration.
#[derive(Clone, Debug, PartialEq)]
pub struct Nvfp4Parts {
    pub items: Vec<Nvfp4Part>,
    pub n: usize,
    pub k: usize,
    pub same_scale: bool,
}

impl Default for Nvfp4Parts {
    fn default() -> Self {
        Self::new()
    }
}

impl Nvfp4Parts {
    pub fn new() -> Nvfp4Parts {
        Nvfp4Parts {
            items: Vec::new(),
            n: 0,
            k: 0,
            same_scale: true,
        }
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn join(&self) -> Result<Nvfp4, Error> {
        if self.items.is_empty() || !self.same_scale {
            return Err(Error::UnexpectedTensor);
        }
        let mut codes = vec![0u8; self.n * (self.k / 2)];
        let mut scales = vec![0u8; self.n * (self.k / 16)];
        let mut row: usize = 0;
        for it in &self.items {
            codes[row * (self.k / 2)..][..it.value.codes.len()].copy_from_slice(&it.value.codes);
            scales[row * (self.k / 16)..][..it.value.scales.len()]
                .copy_from_slice(&it.value.scales);
            row += it.value.n;
        }
        Ok(Nvfp4 {
            n: self.n,
            k: self.k,
            codes,
            scales,
            global_scale: self.items[0].value.global_scale,
        })
    }
}

/// Read joined NVFP4 parts keeping each part's own weight_scale_2; same_scale
/// is true when all match.
pub fn read_nvfp4_parts<S: Store + ?Sized>(
    store: &mut S,
    prefix: &str,
    names: &[&str],
) -> Result<Nvfp4Parts, Error> {
    if names.is_empty() || names.len() > 6 {
        return Err(Error::UnexpectedTensor);
    }
    let mut out = Nvfp4Parts::new();
    for name in names {
        let part = read_nvfp4(store, &format!("{prefix}{name}"))?;
        if !out.items.is_empty() {
            if out.k != part.k {
                out.items.push(Nvfp4Part {
                    whole_n: part.n,
                    value: part,
                });
                return Err(Error::UnexpectedTensor);
            }
            if out.items[0].value.global_scale != part.global_scale {
                out.same_scale = false;
            }
        } else {
            out.k = part.k;
        }
        out.n = out.n.checked_add(part.n).ok_or(Error::UnexpectedTensor)?;
        out.items.push(Nvfp4Part {
            whole_n: part.n,
            value: part,
        });
    }
    Ok(out)
}

/// Concatenate output rows of NVFP4 projections that share a single qmmf
/// global scale (weight_scale_2).
pub fn read_stitched_nvfp4<S: Store + ?Sized>(
    store: &mut S,
    prefix: &str,
    names: &[&str],
) -> Result<Nvfp4, Error> {
    let parts = read_nvfp4_parts(store, prefix, names)?;
    parts.join()
}

/// What a rank's cut of a projection keeps: output rows, or each row's input columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Rows,
    Cols,
}

/// A rank's own BF16 [cut, k] rows or [n, cut] input columns, copied before
/// the store moves on.
pub fn cut_bytes(t: &Tensor<'_>, cut: Cut, axis: Axis) -> Result<Vec<u8>, Error> {
    if t.dtype != DType::BF16 || t.rank() != 2 || t.dim(0) == 0 || t.dim(1) == 0 {
        return Err(Error::UnexpectedTensor);
    }
    let n = t.dim(0);
    let k = t.dim(1);
    if t.data.len() != n * k * 2 {
        return Err(Error::UnexpectedTensor);
    }
    let limit = if axis == Axis::Rows { n } else { k };
    if cut.from >= cut.to || cut.to > limit {
        return Err(Error::UnexpectedTensor);
    }
    let w = cut.width();
    match axis {
        Axis::Rows => Ok(t.data[cut.from * k * 2..][..w * k * 2].to_vec()),
        Axis::Cols => {
            if w % 64 != 0 {
                return Err(Error::UnexpectedTensor);
            }
            let mut out = vec![0u8; n * w * 2];
            for row in 0..n {
                out[row * w * 2..][..w * 2]
                    .copy_from_slice(&t.data[(row * k + cut.from) * 2..][..w * 2]);
            }
            Ok(out)
        }
    }
}

/// One rank's cut of an MXFP8 [n, k] projection along output rows or input columns.
pub fn cut_micro(v: &Micro, cut: Cut, axis: Axis) -> Result<Micro, Error> {
    if v.n == 0 || v.k == 0 || v.k % 64 != 0 {
        return Err(Error::UnexpectedTensor);
    }
    if v.codes.len() != v.n.checked_mul(v.k).ok_or(Error::UnexpectedTensor)?
        || v.scales.len() != v.codes.len() / 32
    {
        return Err(Error::UnexpectedTensor);
    }
    let limit = if axis == Axis::Rows { v.n } else { v.k };
    if cut.from >= cut.to || cut.to > limit {
        return Err(Error::UnexpectedTensor);
    }
    let w = cut.width();
    let rows = if axis == Axis::Rows { w } else { v.n };
    let cols = if axis == Axis::Rows { v.k } else { w };
    if axis == Axis::Cols && (w % 64 != 0 || cut.from % 32 != 0) {
        return Err(Error::UnexpectedTensor);
    }
    let mut codes = vec![0u8; rows * cols];
    let mut scales = vec![0u8; codes.len() / 32];
    match axis {
        Axis::Rows => {
            codes.copy_from_slice(&v.codes[cut.from * v.k..][..w * v.k]);
            scales.copy_from_slice(&v.scales[cut.from * (v.k / 32)..][..w * (v.k / 32)]);
        }
        Axis::Cols => {
            for r in 0..v.n {
                codes[r * w..][..w].copy_from_slice(&v.codes[r * v.k + cut.from..][..w]);
                scales[r * (w / 32)..][..w / 32]
                    .copy_from_slice(&v.scales[r * (v.k / 32) + cut.from / 32..][..w / 32]);
            }
        }
    }
    Ok(Micro {
        n: rows,
        k: cols,
        codes,
        scales,
    })
}

/// One rank's cut of an NVFP4 [n, k] projection along output rows or input columns.
pub fn cut_nvfp4(v: &Nvfp4, cut: Cut, axis: Axis) -> Result<Nvfp4, Error> {
    if v.n == 0 || v.k == 0 || v.k % 64 != 0 {
        return Err(Error::UnexpectedTensor);
    }
    if v.codes.len() != v.n * (v.k / 2) || v.scales.len() != v.n * (v.k / 16) {
        return Err(Error::UnexpectedTensor);
    }
    let limit = if axis == Axis::Rows { v.n } else { v.k };
    if cut.from >= cut.to || cut.to > limit {
        return Err(Error::UnexpectedTensor);
    }
    let w = cut.width();
    let rows = if axis == Axis::Rows { w } else { v.n };
    let cols = if axis == Axis::Rows { v.k } else { w };
    if axis == Axis::Cols && (w % 64 != 0 || cut.from % 16 != 0) {
        return Err(Error::UnexpectedTensor);
    }
    let mut codes = vec![0u8; rows * (cols / 2)];
    let mut scales = vec![0u8; rows * (cols / 16)];
    match axis {
        Axis::Rows => {
            codes.copy_from_slice(&v.codes[cut.from * (v.k / 2)..][..w * (v.k / 2)]);
            scales.copy_from_slice(&v.scales[cut.from * (v.k / 16)..][..w * (v.k / 16)]);
        }
        Axis::Cols => {
            for r in 0..v.n {
                codes[r * (w / 2)..][..w / 2]
                    .copy_from_slice(&v.codes[r * (v.k / 2) + cut.from / 2..][..w / 2]);
                scales[r * (w / 16)..][..w / 16]
                    .copy_from_slice(&v.scales[r * (v.k / 16) + cut.from / 16..][..w / 16]);
            }
        }
    }
    Ok(Nvfp4 {
        n: rows,
        k: cols,
        codes,
        scales,
        global_scale: v.global_scale,
    })
}

/// Up to four [from, to) output-row ranges kept of one stitched part, copied in order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ranges {
    pub cuts: [Cut; 4],
    pub len: usize,
}

impl Ranges {
    pub fn of(cuts: &[Cut]) -> Ranges {
        assert!(cuts.len() <= 4, "at most four ranges");
        let mut out = Ranges {
            len: cuts.len(),
            ..Ranges::default()
        };
        out.cuts[..cuts.len()].copy_from_slice(cuts);
        out
    }

    pub fn items(&self) -> &[Cut] {
        &self.cuts[..self.len]
    }

    pub fn rows(&self) -> usize {
        self.items().iter().map(|c| c.width()).sum()
    }
}

/// Copy `kept` rows of a row-major `src` into the front of `dst`, in order;
/// returns the bytes written.
pub fn copy_ranges(
    dst: &mut [u8],
    src: &[u8],
    row_bytes: usize,
    kept: Ranges,
) -> Result<usize, Error> {
    let mut at: usize = 0;
    for c in kept.items() {
        let end = c.to.checked_mul(row_bytes).ok_or(Error::UnexpectedTensor)?;
        if c.from >= c.to || end > src.len() {
            return Err(Error::UnexpectedTensor);
        }
        let len = c.width() * row_bytes;
        if len > dst.len() - at {
            return Err(Error::UnexpectedTensor);
        }
        dst[at..][..len].copy_from_slice(&src[c.from * row_bytes..][..len]);
        at += len;
    }
    Ok(at)
}

/// One rank's BF16 [n, k] rows of a stitched projection: each part's ranges
/// in order, copied before the store moves on.
pub fn stitch_cut<S: Store + ?Sized>(
    store: &mut S,
    prefix: &str,
    parts: &[&str],
    ranges: &[Ranges],
    n: usize,
    k: usize,
) -> Result<Vec<u8>, Error> {
    if parts.is_empty() || parts.len() != ranges.len() {
        return Err(Error::UnexpectedTensor);
    }
    let mut out = vec![0u8; n.checked_mul(k).ok_or(Error::UnexpectedTensor)? * 2];
    let mut at: usize = 0;
    for (name, kept) in parts.iter().zip(ranges.iter()) {
        let t = store.tensor(&format!("{prefix}{name}.weight"))?;
        if t.dtype != DType::BF16 {
            return Err(Error::UnsupportedQuantization);
        }
        let expected = t
            .dim(0)
            .checked_mul(k)
            .and_then(|x| x.checked_mul(2))
            .ok_or(Error::UnexpectedTensor)?;
        if t.rank() != 2 || t.dim(0) == 0 || t.dim(1) != k || t.data.len() != expected {
            return Err(Error::UnexpectedTensor);
        }
        at += copy_ranges(&mut out[at..], t.data, k * 2, *kept)?;
    }
    if at != out.len() {
        return Err(Error::UnexpectedTensor);
    }
    Ok(out)
}

pub fn stitch_cut_micro<S: Store + ?Sized>(
    store: &mut S,
    prefix: &str,
    parts: &[&str],
    ranges: &[Ranges],
    n: usize,
    k: usize,
) -> Result<Micro, Error> {
    if parts.is_empty() || parts.len() != ranges.len() || k % 64 != 0 {
        return Err(Error::UnexpectedTensor);
    }
    let mut codes = vec![0u8; n.checked_mul(k).ok_or(Error::UnexpectedTensor)?];
    let mut scales = vec![0u8; codes.len() / 32];
    let mut cat: usize = 0;
    let mut sat: usize = 0;
    for (name, kept) in parts.iter().zip(ranges.iter()) {
        let v = read_micro(store, &format!("{prefix}{name}"))?;
        if v.k != k {
            return Err(Error::UnexpectedTensor);
        }
        cat += copy_ranges(&mut codes[cat..], &v.codes, k, *kept)?;
        sat += copy_ranges(&mut scales[sat..], &v.scales, k / 32, *kept)?;
    }
    if cat != codes.len() || sat != scales.len() {
        return Err(Error::UnexpectedTensor);
    }
    Ok(Micro {
        n,
        k,
        codes,
        scales,
    })
}

/// One rank's sliced NVFP4 parts preserving each part's own weight_scale_2
/// and whole row count for K-slice pinning.
pub fn cut_nvfp4_parts<S: Store + ?Sized>(
    store: &mut S,
    prefix: &str,
    parts: &[&str],
    ranges: &[Ranges],
    n: usize,
    k: usize,
) -> Result<Nvfp4Parts, Error> {
    if parts.is_empty() || parts.len() > 6 || parts.len() != ranges.len() || k % 64 != 0 {
        return Err(Error::UnexpectedTensor);
    }
    let mut out = Nvfp4Parts::new();
    out.k = k;
    for (name, kept) in parts.iter().zip(ranges.iter()) {
        let v = read_nvfp4(store, &format!("{prefix}{name}"))?;
        if v.k != k {
            return Err(Error::UnexpectedTensor);
        }
        let rn = kept.rows();
        if rn == 0 {
            return Err(Error::UnexpectedTensor);
        }
        let mut codes = vec![0u8; rn.checked_mul(k / 2).ok_or(Error::UnexpectedTensor)?];
        let mut scales = vec![0u8; rn.checked_mul(k / 16).ok_or(Error::UnexpectedTensor)?];
        if copy_ranges(&mut codes, &v.codes, k / 2, *kept)? != codes.len()
            || copy_ranges(&mut scales, &v.scales, k / 16, *kept)? != scales.len()
        {
            return Err(Error::UnexpectedTensor);
        }
        if let Some(first) = out.items.first()
            && first.value.global_scale != v.global_scale
        {
            out.same_scale = false;
        }
        out.items.push(Nvfp4Part {
            value: Nvfp4 {
                n: rn,
                k,
                codes,
                scales,
                global_scale: v.global_scale,
            },
            whole_n: v.n,
        });
        out.n = out.n.checked_add(rn).ok_or(Error::UnexpectedTensor)?;
    }
    if out.n != n {
        return Err(Error::UnexpectedTensor);
    }
    Ok(out)
}

/// One rank's NVFP4 rows across stitched parts sharing a single qmmf global scale.
pub fn stitch_cut_nvfp4<S: Store + ?Sized>(
    store: &mut S,
    prefix: &str,
    parts: &[&str],
    ranges: &[Ranges],
    n: usize,
    k: usize,
) -> Result<Nvfp4, Error> {
    let sliced = cut_nvfp4_parts(store, prefix, parts, ranges, n, k)?;
    sliced.join()
}

/// UE8M0 scale byte matching qmmf.cu::e8m0f: 0 -> 2^-127, 255 -> NaN, else 2^(b-127).
fn ue8m0(b: u8) -> f32 {
    let bits: u32 = if b == 0 {
        0x0040_0000
    } else if b == 255 {
        0x7FC0_0000
    } else {
        (b as u32) << 23
    };
    f32::from_bits(bits)
}

/// Dequantize all or selected rows of an MXFP8 projection into BF16 u16s, preserving NaNs.
pub fn dequant_micro_bf16(
    codes: &[u8],
    scales: &[u8],
    n: usize,
    k: usize,
    ids: Option<&[u32]>,
) -> Result<Vec<u16>, Error> {
    let out_rows = ids.map_or(n, <[u32]>::len);
    let total = out_rows.checked_mul(k).ok_or(Error::UnexpectedTensor)?;
    let mut out = vec![0u16; total];
    let sg = k / 32;
    for oi in 0..out_rows {
        let ri: usize = ids.map_or(oi, |s| s[oi] as usize);
        if ri >= n {
            return Err(Error::UnexpectedTensor);
        }
        let crow = &codes[ri * k..][..k];
        let srow = &scales[ri * sg..][..sg];
        let dst = &mut out[oi * k..][..k];
        for g in 0..sg {
            let sc = ue8m0(srow[g]);
            for j in 0..32 {
                dst[g * 32 + j] =
                    quant::convert::bf16((quant::fp8::e4m3(crow[g * 32 + j]) as f32) * sc);
            }
        }
    }
    Ok(out)
}

/// Dequantize all or selected rows of an NVFP4 projection into BF16 u16s,
/// matching core/nvfp4_rows.zig rounding.
pub fn dequant_nvfp4_bf16(
    codes: &[u8],
    scales: &[u8],
    gs: f32,
    n: usize,
    k: usize,
    ids: Option<&[u32]>,
) -> Result<Vec<u16>, Error> {
    let out_rows = ids.map_or(n, <[u32]>::len);
    let total = out_rows.checked_mul(k).ok_or(Error::UnexpectedTensor)?;
    let mut out = vec![0u16; total];
    let half_k = k / 2;
    let sg = k / 16;
    for oi in 0..out_rows {
        let ri: usize = ids.map_or(oi, |s| s[oi] as usize);
        if ri >= n {
            return Err(Error::UnexpectedTensor);
        }
        let crow = &codes[ri * half_k..][..half_k];
        let srow = &scales[ri * sg..][..sg];
        let dst = &mut out[oi * k..][..k];
        for g in 0..sg {
            let sc = quant::fp8::e4m3(srow[g]) as f32;
            for j in 0..8 {
                let b = crow[g * 8 + j];
                let lo = quant::nvfp4::e2m1(b & 0xF) as f32;
                let hi = quant::nvfp4::e2m1(b >> 4) as f32;
                dst[g * 16 + j * 2] = quant::convert::bf16((lo * sc) * gs);
                dst[g * 16 + j * 2 + 1] = quant::convert::bf16((hi * sc) * gs);
            }
        }
    }
    Ok(out)
}

/// Dequantize all rows (ids == null) or selected rows of an MXFP8 or NVFP4
/// projection into BF16 u16s.
pub fn dequant_rows_bf16<S: Store + ?Sized>(
    store: &mut S,
    prefix: &str,
    n: usize,
    k: usize,
    ids: Option<&[u32]>,
) -> Result<Vec<u16>, Error> {
    let dtype = store.tensor(&format!("{prefix}.weight"))?.dtype;
    match dtype {
        DType::F8E4M3 => {
            let v = read_micro(store, prefix)?;
            if v.n != n || v.k != k {
                return Err(Error::UnexpectedTensor);
            }
            dequant_micro_bf16(&v.codes, &v.scales, n, k, ids)
        }
        DType::U8 => {
            let v = read_nvfp4(store, prefix)?;
            if v.n != n || v.k != k {
                return Err(Error::UnexpectedTensor);
            }
            dequant_nvfp4_bf16(&v.codes, &v.scales, v.global_scale, n, k, ids)
        }
        _ => Err(Error::UnsupportedQuantization),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_heads::Heads;
    use crate::heads_cut;
    use tensorfold_cuda::{modelopt, qmmf};
    use tensorfold_safetensors::{DType, Tensor};

    // Upstream: cuda_projection_load_test.zig

    struct Fake {
        scratch: [u8; 1024],
        bad: Bad,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Bad {
        None,
        Weight,
        Scale,
        Extent,
        Width,
        Missing,
    }

    impl Fake {
        fn new() -> Fake {
            Fake {
                scratch: [0; 1024],
                bad: Bad::None,
            }
        }

        fn tensor(&mut self, name: &str) -> Result<Tensor<'_>, Error> {
            let part: usize = if name.starts_with("root.a.") {
                0
            } else if name.starts_with("root.b.") {
                1
            } else {
                return Err(Error::MissingTensor);
            };
            let n: usize = if part == 0 { 3 } else { 5 };
            let k: usize = if self.bad == Bad::Width && part == 1 {
                128
            } else {
                64
            };
            let scale = name.ends_with(".weight_scale");
            if scale && self.bad == Bad::Missing {
                return Err(Error::MissingTensor);
            }
            if !scale && !name.ends_with(".weight") {
                return Err(Error::MissingTensor);
            }
            let cols = if scale { k / 32 } else { k };
            let len = n * cols;
            self.scratch.fill(0xee);
            for (i, v) in self.scratch[0..len].iter_mut().enumerate() {
                *v = (i.wrapping_mul(17)
                    .wrapping_add(part * 53)
                    .wrapping_add(if scale { 129 } else { 7 })) as u8;
            }
            let dtype = if scale {
                if self.bad == Bad::Scale {
                    DType::F8E4M3
                } else {
                    DType::U8
                }
            } else if self.bad == Bad::Weight {
                DType::BF16
            } else {
                DType::F8E4M3
            };
            let shape: &'static [usize] = if part == 0 {
                if scale {
                    &[3, 2]
                } else {
                    &[3, 64]
                }
            } else if scale {
                if k == 128 { &[5, 4] } else { &[5, 2] }
            } else if k == 128 {
                &[5, 128]
            } else {
                &[5, 64]
            };
            let len = len - usize::from(self.bad == Bad::Extent);
            Ok(Tensor {
                dtype,
                shape,
                data: &self.scratch[..len],
            })
        }
    }

    impl Store for Fake {
        fn tensor<'a>(&'a mut self, name: &str) -> Result<Tensor<'a>, Error> {
            Fake::tensor(self, name)
        }
    }

    fn trial_micro() {
        let mut fake = Fake::new();
        let value = read_stitched(&mut fake, "root", &[".a", ".b"]).unwrap();
        assert_eq!(value.n, 8);
        assert_eq!(value.k, 64);
        for part in 0..2 {
            let start: usize = if part == 0 { 0 } else { 3 };
            let n: usize = if part == 0 { 3 } else { 5 };
            for i in 0..n * 64 {
                assert_eq!(
                    value.codes[start * 64 + i],
                    (i.wrapping_mul(17)
                        .wrapping_add(part * 53)
                        .wrapping_add(7)) as u8
                );
            }
            for i in 0..n * 2 {
                assert_eq!(
                    value.scales[start * 2 + i],
                    (i.wrapping_mul(17)
                        .wrapping_add(part * 53)
                        .wrapping_add(129)) as u8
                );
            }
        }
    }

    #[test]
    fn mxfp8_fusion_owns_each_shard_plane_and_preserves_exact_output_row_order() {
        // upstream cuda_projection_load_test.zig:47
        trial_micro();
    }

    #[test]
    fn mxfp8_source_refuses_incompatible_shapes_dtypes_extents_and_missing_scales() {
        // upstream cuda_projection_load_test.zig:55
        for bad in [Bad::Weight, Bad::Scale, Bad::Extent, Bad::Width] {
            let mut fake = Fake::new();
            fake.bad = bad;
            assert_eq!(
                read_stitched(&mut fake, "root", &[".a", ".b"]).err(),
                Some(Error::UnexpectedTensor)
            );
        }
        let mut fake = Fake::new();
        fake.bad = Bad::Missing;
        assert_eq!(
            read_micro(&mut fake, "root.a").err(),
            Some(Error::MissingTensor)
        );
        let mut fake = Fake::new();
        assert_eq!(
            read_stitched(&mut fake, "root", &[]).err(),
            Some(Error::UnexpectedTensor)
        );
        assert_eq!(
            read_stitched(
                &mut fake,
                "root",
                &[".a", ".a", ".a", ".a", ".a", ".a", ".a"]
            )
            .err(),
            Some(Error::UnexpectedTensor)
        );
    }

    const ROWS6: usize = 6;
    const COLS256: usize = 256;

    fn dense(bytes: &mut [u8; ROWS6 * COLS256 * 2]) -> Tensor<'_> {
        for i in 0..ROWS6 * COLS256 {
            bytes[i * 2..][..2].copy_from_slice(&((i + 1) as u16).to_le_bytes());
        }
        Tensor {
            dtype: DType::BF16,
            shape: &[ROWS6, COLS256],
            data: bytes,
        }
    }

    fn at(bytes: &[u8], i: usize) -> u16 {
        u16::from_le_bytes(bytes[i * 2..][..2].try_into().unwrap())
    }

    #[test]
    fn bf16_row_and_column_cuts_equal_the_source_and_two_ranks_cover_every_element_once() {
        // upstream cuda_projection_load_test.zig:80
        let mut bytes = [0u8; ROWS6 * COLS256 * 2];
        let t = dense(&mut bytes);
        let mut seen = [0u8; ROWS6 * COLS256];
        for r in 0..2 {
            let cut = Cut::init(COLS256, 2, r).unwrap();
            let cols = cut_bytes(&t, cut, Axis::Cols).unwrap();
            assert_eq!(cols.len(), ROWS6 * 128 * 2);
            for row in 0..ROWS6 {
                for c in 0..128 {
                    let v = at(&cols, row * 128 + c);
                    assert_eq!(at(t.data, row * COLS256 + cut.from + c), v);
                    seen[v as usize - 1] += 1;
                }
            }
            let half = Cut {
                from: 3 * r,
                to: 3 * r + 3,
            };
            let rows = cut_bytes(&t, half, Axis::Rows).unwrap();
            assert_eq!(
                &rows[..],
                &t.data[half.from * COLS256 * 2..][..3 * COLS256 * 2]
            );
            for i in 0..rows.len() / 2 {
                seen[at(&rows, i) as usize - 1] += 1;
            }
        }
        for count in seen {
            assert_eq!(count, 2);
        }
    }

    #[test]
    fn bf16_cuts_refuse_other_formats_a_wrong_extent_and_a_column_width_not_a_multiple_of_64() {
        // upstream cuda_projection_load_test.zig:125
        let mut bytes = [0u8; ROWS6 * COLS256 * 2];
        let t = dense(&mut bytes);
        let half = Cut { from: 128, to: 256 };
        let other = Tensor {
            dtype: DType::F8E4M3,
            shape: t.shape,
            data: t.data,
        };
        assert_eq!(
            cut_bytes(&other, half, Axis::Cols).err(),
            Some(Error::UnexpectedTensor)
        );
        let short = Tensor {
            dtype: t.dtype,
            shape: t.shape,
            data: &t.data[..t.data.len() - 2],
        };
        assert_eq!(
            cut_bytes(&short, half, Axis::Cols).err(),
            Some(Error::UnexpectedTensor)
        );
        assert_eq!(
            cut_bytes(&t, Cut { from: 128, to: 320 }, Axis::Cols).err(),
            Some(Error::UnexpectedTensor)
        );
        assert_eq!(
            cut_bytes(&t, Cut { from: 3, to: 7 }, Axis::Rows).err(),
            Some(Error::UnexpectedTensor)
        );
        assert_eq!(
            cut_bytes(&t, Cut { from: 4, to: 4 }, Axis::Rows).err(),
            Some(Error::UnexpectedTensor)
        );
        assert_eq!(
            cut_bytes(&t, Cut::init(COLS256, 8, 1).unwrap(), Axis::Cols).err(),
            Some(Error::UnexpectedTensor)
        );
    }

    const DELTA_PARTS: [&str; 4] = [".in_proj_qkv", ".in_proj_z", ".in_proj_b", ".in_proj_a"];
    const WHOLE_NAMES: [&str; 8] = [
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "q_proj",
        "k_proj",
        "v_proj",
        "indexer.index_qk_proj",
    ];
    const WHOLE_COUNTS: [usize; 8] = [10240, 6144, 48, 48, 12288, 512, 512, 640];
    const K64: usize = 64;

    struct Whole {
        scratch: Vec<u8>,
        dtype: DType,
    }

    impl Whole {
        fn new() -> Whole {
            Whole {
                scratch: vec![0u8; 12288 * K64 * 2],
                dtype: DType::BF16,
            }
        }

        fn part(name: &str) -> Result<usize, Error> {
            if !name.starts_with("root.") || !name.ends_with(".weight") {
                return Err(Error::MissingTensor);
            }
            let stem = &name["root.".len()..name.len() - ".weight".len()];
            WHOLE_NAMES
                .iter()
                .position(|n| *n == stem)
                .ok_or(Error::MissingTensor)
        }

        fn value(p: usize, i: usize) -> u16 {
            let x = ((i.wrapping_add(p * 0x1000003)).wrapping_mul(0x9E3779B1)) as u32;
            (x >> 16) as u16
        }

        fn tensor(&mut self, name: &str) -> Result<Tensor<'_>, Error> {
            let p = Self::part(name)?;
            let n = WHOLE_COUNTS[p];
            let len = match self.dtype {
                DType::F8E4M3 => n * K64,
                DType::U32 => n * (K64 / 8) * 4,
                _ => n * K64 * 2,
            };
            self.scratch.fill(0xee);
            for i in 0..n * K64 {
                let v = Self::value(p, i);
                self.scratch[i * 2..][..2].copy_from_slice(&v.to_le_bytes());
            }
            const SHAPES_BF16: [[usize; 2]; 8] = [
                [10240, K64], [6144, K64], [48, K64], [48, K64],
                [12288, K64], [512, K64], [512, K64], [640, K64],
            ];
            const SHAPES_U32: [[usize; 2]; 8] = [
                [10240, K64 / 8], [6144, K64 / 8], [48, K64 / 8], [48, K64 / 8],
                [12288, K64 / 8], [512, K64 / 8], [512, K64 / 8], [640, K64 / 8],
            ];
            let shape: &'static [usize] = if self.dtype == DType::U32 {
                &SHAPES_U32[p]
            } else {
                &SHAPES_BF16[p]
            };
            Ok(Tensor {
                dtype: self.dtype,
                shape,
                data: &self.scratch[..len],
            })
        }
    }

    impl Store for Whole {
        fn tensor<'a>(&'a mut self, name: &str) -> Result<Tensor<'a>, Error> {
            Whole::tensor(self, name)
        }
    }

    #[test]
    fn stitched_cuts_refuse_affine_and_f32_parts_other_widths_and_a_wrong_local_row_count() {
        // upstream cuda_projection_load_test.zig:305 (driver-touching loadCut checks omitted)
        let mut whole = Whole::new();
        let ranges = [
            Ranges::of(&[Cut { from: 0, to: 1024 }, Cut { from: 2048, to: 3072 }, Cut { from: 4096, to: 7168 }]),
            Ranges::of(&[Cut { from: 0, to: 3072 }]),
            Ranges::of(&[Cut { from: 0, to: 24 }]),
            Ranges::of(&[Cut { from: 0, to: 24 }]),
        ];
        let s_n = 8240;
        for dtype in [DType::F32, DType::U32] {
            whole.dtype = dtype;
            assert_eq!(
                stitch_cut(&mut whole, "root", &DELTA_PARTS, &ranges, s_n, K64).err(),
                Some(Error::UnsupportedQuantization)
            );
        }
        whole.dtype = DType::BF16;
        assert_eq!(
            stitch_cut(&mut whole, "root", &DELTA_PARTS, &ranges, s_n, 128).err(),
            Some(Error::UnexpectedTensor)
        );
        assert_eq!(
            stitch_cut(&mut whole, "root", &DELTA_PARTS, &ranges, s_n + 1, K64).err(),
            Some(Error::UnexpectedTensor)
        );
        assert_eq!(
            stitch_cut(&mut whole, "root", &DELTA_PARTS[..3], &ranges, s_n, K64).err(),
            Some(Error::UnexpectedTensor)
        );
        let mut past = ranges;
        past[2] = Ranges::of(&[Cut { from: 40, to: 64 }]);
        assert_eq!(
            stitch_cut(&mut whole, "root", &DELTA_PARTS, &past, s_n, K64).err(),
            Some(Error::UnexpectedTensor)
        );
    }

    struct FakeNvfp4 {
        scratch: [u8; 1024],
        gs_b: f32,
        bad: BadNvfp4,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BadNvfp4 {
        None,
        Weight,
        Scale,
        Scale2,
        Extent,
        Width,
        Missing,
    }

    impl FakeNvfp4 {
        fn new() -> FakeNvfp4 {
            FakeNvfp4 {
                scratch: [0; 1024],
                gs_b: 0.25,
                bad: BadNvfp4::None,
            }
        }

        fn tensor(&mut self, name: &str) -> Result<Tensor<'_>, Error> {
            let part: usize = if name.starts_with("root.a.") {
                0
            } else if name.starts_with("root.b.") {
                1
            } else {
                return Err(Error::MissingTensor);
            };
            let n: usize = if part == 0 { 3 } else { 5 };
            let k: usize = if self.bad == BadNvfp4::Width && part == 1 {
                128
            } else {
                64
            };
            if name.ends_with(".weight_scale_2") {
                if self.bad == BadNvfp4::Missing {
                    return Err(Error::MissingTensor);
                }
                let gs: f32 = if part == 0 { 0.25 } else { self.gs_b };
                self.scratch[..4].copy_from_slice(&gs.to_le_bytes());
                return Ok(Tensor {
                    dtype: if self.bad == BadNvfp4::Scale2 {
                        DType::BF16
                    } else {
                        DType::F32
                    },
                    shape: &[],
                    data: &self.scratch[..4],
                });
            }
            let is_scale = name.ends_with(".weight_scale");
            if !is_scale && !name.ends_with(".weight") {
                return Err(Error::MissingTensor);
            }
            let cols = if is_scale { k / 16 } else { k / 2 };
            let len = n * cols;
            self.scratch.fill(0xee);
            for (i, v) in self.scratch[0..len].iter_mut().enumerate() {
                *v = (i.wrapping_mul(19)
                    .wrapping_add(part * 47)
                    .wrapping_add(if is_scale { 97 } else { 11 })) as u8;
            }
            let dtype = if is_scale {
                if self.bad == BadNvfp4::Scale {
                    DType::U8
                } else {
                    DType::F8E4M3
                }
            } else if self.bad == BadNvfp4::Weight {
                DType::BF16
            } else {
                DType::U8
            };
            let shape: &'static [usize] = if part == 0 {
                if is_scale {
                    &[3, 4]
                } else {
                    &[3, 32]
                }
            } else if is_scale {
                if k == 128 { &[5, 8] } else { &[5, 4] }
            } else if k == 128 {
                &[5, 64]
            } else {
                &[5, 32]
            };
            let len = len - usize::from(self.bad == BadNvfp4::Extent);
            Ok(Tensor {
                dtype,
                shape,
                data: &self.scratch[..len],
            })
        }
    }

    impl Store for FakeNvfp4 {
        fn tensor<'a>(&'a mut self, name: &str) -> Result<Tensor<'a>, Error> {
            FakeNvfp4::tensor(self, name)
        }
    }

    fn trial_nvfp4() {
        let mut fake = FakeNvfp4::new();
        let value = read_stitched_nvfp4(&mut fake, "root", &[".a", ".b"]).unwrap();
        assert_eq!(value.n, 8);
        assert_eq!(value.k, 64);
        assert_eq!(value.global_scale, 0.25);
        for part in 0..2 {
            let start: usize = if part == 0 { 0 } else { 3 };
            let n: usize = if part == 0 { 3 } else { 5 };
            for i in 0..n * 32 {
                assert_eq!(
                    value.codes[start * 32 + i],
                    (i.wrapping_mul(19)
                        .wrapping_add(part * 47)
                        .wrapping_add(11)) as u8
                );
            }
            for i in 0..n * 4 {
                assert_eq!(
                    value.scales[start * 4 + i],
                    (i.wrapping_mul(19)
                        .wrapping_add(part * 47)
                        .wrapping_add(97)) as u8
                );
            }
        }
    }

    #[test]
    fn nvfp4_stitching_owns_each_shard_plane_preserves_row_order_and_refuses_mismatched_or_non_finite_global_scales() {
        // upstream cuda_projection_load_test.zig:371
        trial_nvfp4();
        for bad in [
            BadNvfp4::Weight,
            BadNvfp4::Scale,
            BadNvfp4::Scale2,
            BadNvfp4::Extent,
            BadNvfp4::Width,
        ] {
            let mut fake = FakeNvfp4::new();
            fake.bad = bad;
            assert_eq!(
                read_stitched_nvfp4(&mut fake, "root", &[".a", ".b"]).err(),
                Some(Error::UnexpectedTensor)
            );
        }
        let mut diff = FakeNvfp4::new();
        diff.gs_b = 0.5;
        assert_eq!(
            read_stitched_nvfp4(&mut diff, "root", &[".a", ".b"]).err(),
            Some(Error::UnexpectedTensor)
        );
        let mut nan_gs = FakeNvfp4::new();
        nan_gs.gs_b = f32::NAN;
        assert_eq!(
            read_nvfp4(&mut nan_gs, "root.b").err(),
            Some(Error::UnexpectedTensor)
        );
        let mut miss = FakeNvfp4::new();
        miss.bad = BadNvfp4::Missing;
        assert_eq!(
            read_nvfp4(&mut miss, "root.a").err(),
            Some(Error::MissingTensor)
        );
    }

    #[test]
    fn mxfp8_and_nvfp4_row_and_column_cuts_match_the_whole_tensors_codes_and_scales() {
        // upstream cuda_projection_load_test.zig:387
        let mut mc = vec![0u8; ROWS6 * COLS256];
        let mut ms = vec![0u8; ROWS6 * (COLS256 / 32)];
        for (i, b) in mc.iter_mut().enumerate() {
            *b = (i * 13 + 3) as u8;
        }
        for (i, b) in ms.iter_mut().enumerate() {
            *b = (i * 29 + 5) as u8;
        }
        let micro = Micro {
            n: ROWS6,
            k: COLS256,
            codes: mc.clone(),
            scales: ms.clone(),
        };
        for r in 0..2 {
            let rcut = Cut {
                from: 3 * r,
                to: 3 * r + 3,
            };
            let rc = cut_micro(&micro, rcut, Axis::Rows).unwrap();
            assert_eq!(&rc.codes[..], &mc[rcut.from * COLS256..][..3 * COLS256]);
            assert_eq!(&rc.scales[..], &ms[rcut.from * 8..][..3 * 8]);
            let ccut = Cut::init(COLS256, 2, r).unwrap();
            let cc = cut_micro(&micro, ccut, Axis::Cols).unwrap();
            for row in 0..ROWS6 {
                assert_eq!(
                    &cc.codes[row * 128..][..128],
                    &mc[row * COLS256 + ccut.from..][..128]
                );
                assert_eq!(
                    &cc.scales[row * 4..][..4],
                    &ms[row * 8 + ccut.from / 32..][..4]
                );
            }
        }
        assert_eq!(
            cut_micro(&micro, Cut { from: 16, to: 80 }, Axis::Cols).err(),
            Some(Error::UnexpectedTensor)
        );
        assert_eq!(
            cut_micro(&micro, Cut { from: 0, to: 32 }, Axis::Cols).err(),
            Some(Error::UnexpectedTensor)
        );

        let mut nc = vec![0u8; ROWS6 * (COLS256 / 2)];
        let mut ns = vec![0u8; ROWS6 * (COLS256 / 16)];
        for (i, b) in nc.iter_mut().enumerate() {
            *b = (i * 17 + 9) as u8;
        }
        for (i, b) in ns.iter_mut().enumerate() {
            *b = (i * 23 + 1) as u8;
        }
        let fp4 = Nvfp4 {
            n: ROWS6,
            k: COLS256,
            codes: nc.clone(),
            scales: ns.clone(),
            global_scale: 0.75,
        };
        for r in 0..2 {
            let rcut = Cut {
                from: 3 * r,
                to: 3 * r + 3,
            };
            let rc = cut_nvfp4(&fp4, rcut, Axis::Rows).unwrap();
            assert_eq!(rc.global_scale, fp4.global_scale);
            assert_eq!(&rc.codes[..], &nc[rcut.from * 128..][..3 * 128]);
            assert_eq!(&rc.scales[..], &ns[rcut.from * 16..][..3 * 16]);
            let ccut = Cut::init(COLS256, 2, r).unwrap();
            let cc = cut_nvfp4(&fp4, ccut, Axis::Cols).unwrap();
            assert_eq!(cc.global_scale, fp4.global_scale);
            for row in 0..ROWS6 {
                assert_eq!(
                    &cc.codes[row * 64..][..64],
                    &nc[row * 128 + ccut.from / 2..][..64]
                );
                assert_eq!(
                    &cc.scales[row * 8..][..8],
                    &ns[row * 16 + ccut.from / 16..][..8]
                );
            }
        }
        assert_eq!(
            cut_nvfp4(&fp4, Cut { from: 8, to: 72 }, Axis::Cols).err(),
            Some(Error::UnexpectedTensor)
        );
        assert_eq!(
            cut_nvfp4(&fp4, Cut { from: 0, to: 32 }, Axis::Cols).err(),
            Some(Error::UnexpectedTensor)
        );
    }

    #[test]
    fn stitch_cut_micro_and_stitch_cut_nvfp4_slice_ranged_rows_across_parts_and_match_whole_part_bytes() {
        // upstream cuda_projection_load_test.zig:436
        let parts = [".a", ".b"];
        let ranges = [
            Ranges::of(&[Cut { from: 0, to: 1 }, Cut { from: 2, to: 3 }]),
            Ranges::of(&[Cut { from: 1, to: 4 }]),
        ];
        let mut mf = Fake::new();
        let m_whole_a = read_micro(&mut mf, "root.a").unwrap();
        let m_whole_b = read_micro(&mut mf, "root.b").unwrap();
        let m_cut = stitch_cut_micro(&mut mf, "root", &parts, &ranges, 5, 64).unwrap();
        assert_eq!(&m_whole_a.codes[0..64], &m_cut.codes[0..64]);
        assert_eq!(&m_whole_a.codes[2 * 64..][..64], &m_cut.codes[64..128]);
        assert_eq!(&m_whole_b.codes[64..][..3 * 64], &m_cut.codes[128..][..3 * 64]);
        assert_eq!(&m_whole_a.scales[0..2], &m_cut.scales[0..2]);
        assert_eq!(&m_whole_a.scales[4..6], &m_cut.scales[2..4]);
        assert_eq!(&m_whole_b.scales[2..8], &m_cut.scales[4..10]);

        let mut nf = FakeNvfp4::new();
        let n_whole_a = read_nvfp4(&mut nf, "root.a").unwrap();
        let n_whole_b = read_nvfp4(&mut nf, "root.b").unwrap();
        let n_cut = stitch_cut_nvfp4(&mut nf, "root", &parts, &ranges, 5, 64).unwrap();
        assert_eq!(n_cut.global_scale, 0.25);
        assert_eq!(&n_whole_a.codes[0..32], &n_cut.codes[0..32]);
        assert_eq!(&n_whole_a.codes[2 * 32..][..32], &n_cut.codes[32..64]);
        assert_eq!(&n_whole_b.codes[32..][..3 * 32], &n_cut.codes[64..][..3 * 32]);
        assert_eq!(&n_whole_a.scales[0..4], &n_cut.scales[0..4]);
        assert_eq!(&n_whole_a.scales[8..12], &n_cut.scales[4..8]);
        assert_eq!(&n_whole_b.scales[4..16], &n_cut.scales[8..20]);
        let mut diff = FakeNvfp4::new();
        diff.gs_b = 0.5;
        assert_eq!(
            stitch_cut_nvfp4(&mut diff, "root", &parts, &ranges, 5, 64).err(),
            Some(Error::UnexpectedTensor)
        );
        // Per-part loaders retain distinct weight_scale_2 values (0.25 and 0.5) without recalibrating codes or scales.
        let raw_parts = read_nvfp4_parts(&mut diff, "root", &parts).unwrap();
        assert!(!raw_parts.same_scale && raw_parts.len() == 2);
        assert_eq!(raw_parts.n, 8);
        assert_eq!(raw_parts.k, 64);
        assert_eq!(raw_parts.items[0].value.global_scale, 0.25);
        assert_eq!(raw_parts.items[1].value.global_scale, 0.5);
        assert_eq!(raw_parts.items[0].value.codes, n_whole_a.codes);
        assert_eq!(raw_parts.items[0].value.scales, n_whole_a.scales);
        assert_eq!(raw_parts.items[1].value.codes, n_whole_b.codes);
        assert_eq!(raw_parts.items[1].value.scales, n_whole_b.scales);
        let cut_parts = cut_nvfp4_parts(&mut diff, "root", &parts, &ranges, 5, 64).unwrap();
        assert!(!cut_parts.same_scale && cut_parts.len() == 2);
        assert_eq!(cut_parts.n, 5);
        assert_eq!(cut_parts.items[0].whole_n, 3);
        assert_eq!(cut_parts.items[1].whole_n, 5);
        assert_eq!(cut_parts.items[0].value.global_scale, 0.25);
        assert_eq!(cut_parts.items[1].value.global_scale, 0.5);
        assert_eq!(&n_whole_a.codes[0..32], &cut_parts.items[0].value.codes[0..32]);
        assert_eq!(&n_whole_a.codes[64..96], &cut_parts.items[0].value.codes[32..64]);
        assert_eq!(&n_whole_b.codes[32..128], &cut_parts.items[1].value.codes[..]);
        assert_eq!(&n_whole_b.scales[4..16], &cut_parts.items[1].value.scales[..]);
    }

    enum Mode {
        Mxfp8,
        Nvfp4,
    }

    struct DequantStore {
        mode: Mode,
        codes: Vec<u8>,
        scales: Vec<u8>,
        gs: f32,
        gs_buf: [u8; 4],
        n: usize,
        k: usize,
    }

    impl DequantStore {
        fn tensor(&mut self, name: &str) -> Result<Tensor<'_>, Error> {
            if name.ends_with(".weight_scale_2") {
                self.gs_buf = self.gs.to_le_bytes();
                return Ok(Tensor {
                    dtype: DType::F32,
                    shape: &[],
                    data: &self.gs_buf,
                });
            }
            const SHAPE_SCALE_MX: [usize; 2] = [2, 2];
            const SHAPE_SCALE_NV: [usize; 2] = [2, 4];
            const SHAPE_WEIGHT_MX: [usize; 2] = [2, 64];
            const SHAPE_WEIGHT_NV: [usize; 2] = [2, 32];
            let _ = (self.n, self.k);
            if name.ends_with(".weight_scale") {
                return Ok(match self.mode {
                    Mode::Mxfp8 => Tensor {
                        dtype: DType::U8,
                        shape: &SHAPE_SCALE_MX,
                        data: &self.scales,
                    },
                    Mode::Nvfp4 => Tensor {
                        dtype: DType::F8E4M3,
                        shape: &SHAPE_SCALE_NV,
                        data: &self.scales,
                    },
                });
            }
            if name.ends_with(".weight") {
                return Ok(match self.mode {
                    Mode::Mxfp8 => Tensor {
                        dtype: DType::F8E4M3,
                        shape: &SHAPE_WEIGHT_MX,
                        data: &self.codes,
                    },
                    Mode::Nvfp4 => Tensor {
                        dtype: DType::U8,
                        shape: &SHAPE_WEIGHT_NV,
                        data: &self.codes,
                    },
                });
            }
            Err(Error::MissingTensor)
        }
    }

    impl Store for DequantStore {
        fn tensor<'a>(&'a mut self, name: &str) -> Result<Tensor<'a>, Error> {
            DequantStore::tensor(self, name)
        }
    }

    fn is_bf16_nan(bits: u16) -> bool {
        (bits & 0x7FFF) > 0x7F80
    }

    #[test]
    fn dequant_rows_bf16_decodes_known_mxfp8_and_nvfp4_bytes_preserves_nans_and_matches_nvfp4_rows_rounding() {
        // upstream cuda_projection_load_test.zig:530
        // MXFP8: 2 rows x 64 cols (2 UE8M0 scale groups per row)
        let mut m_codes = vec![0x38u8; 2 * 64]; // E4M3 1.0
        m_codes[1] = 0xC0; // -2.0
        m_codes[2] = 0x01; // subnormal 2^-9
        m_codes[3] = 0x7E; // 448.0
        m_codes[4] = 0x7F; // +NaN
        m_codes[5] = 0xFF; // -NaN
        m_codes[64] = 0x40; // row 1 col 0: 2.0
        let m_scales = vec![127u8, 128, 0, 255];
        let mut ms = DequantStore {
            mode: Mode::Mxfp8,
            codes: m_codes,
            scales: m_scales,
            gs: 1.0,
            gs_buf: [0; 4],
            n: 2,
            k: 64,
        };
        let m_all = dequant_rows_bf16(&mut ms, "p", 2, 64, None).unwrap();
        assert_eq!(m_all[0], 0x3F80);
        assert_eq!(m_all[1], 0xC000);
        assert_eq!(m_all[2], 0x3B00);
        assert_eq!(m_all[3], 0x43E0);
        assert!(is_bf16_nan(m_all[4]) && is_bf16_nan(m_all[5]));
        assert_eq!(m_all[32], 0x4000);
        assert_eq!(m_all[64], 0x0080);
        assert!(is_bf16_nan(m_all[96]));
        let m_sel = dequant_rows_bf16(&mut ms, "p", 2, 64, Some(&[1, 0])).unwrap();
        assert_eq!(&m_sel[0..64], &m_all[64..128]);
        assert_eq!(&m_sel[64..128], &m_all[0..64]);
        assert_eq!(
            dequant_rows_bf16(&mut ms, "p", 2, 64, Some(&[2])).err(),
            Some(Error::UnexpectedTensor)
        );

        // NVFP4: 2 rows x 64 cols (4 E4M3 scale groups per row)
        let mut n_codes = vec![0u8; 2 * 32];
        n_codes[0] = 0xA3; // lo=1.5, hi=-1.0
        n_codes[1] = 0xF7; // lo=6.0, hi=-6.0
        n_codes[32] = 0x03; // row 1 col 0: lo=1.5 (rounding-order vector)
        let n_scales = vec![0x38u8, 0x7F, 0x38, 0x38, 0x05, 0x38, 0x38, 0x38];
        let mut ns = DequantStore {
            mode: Mode::Nvfp4,
            codes: n_codes,
            scales: n_scales,
            gs: 0.5,
            gs_buf: [0; 4],
            n: 2,
            k: 64,
        };
        let n_all = dequant_rows_bf16(&mut ns, "p", 2, 64, None).unwrap();
        assert_eq!(n_all[0], 0x3F40);
        assert_eq!(n_all[1], 0xBF00);
        assert_eq!(n_all[2], 0x4040);
        assert_eq!(n_all[3], 0xC040);
        assert!(is_bf16_nan(n_all[16]));
        // Exact rounding order matching core/nvfp4_rows.zig: (1.5 * e4m3(0x05)) * 0x42891112 -> 0x3F81
        ns.gs = f32::from_bits(0x4289_1112);
        let n_round = dequant_rows_bf16(&mut ns, "p", 2, 64, Some(&[1])).unwrap();
        assert_eq!(n_round[0], 0x3F81);
    }

    // Port-added: the range copier's refusals and width over several ranges.
    #[test]
    fn copy_ranges_copies_in_order_and_refuses_out_of_bounds_or_overfull_dst() {
        let src: Vec<u8> = (0u8..100).collect();
        let ranges = Ranges::of(&[Cut { from: 1, to: 3 }, Cut { from: 10, to: 12 }]);
        assert_eq!(ranges.rows(), 4);
        let mut dst = [0u8; 16];
        let wrote = copy_ranges(&mut dst, &src, 4, ranges).unwrap();
        assert_eq!(wrote, 16);
        assert_eq!(&dst, &[4, 5, 6, 7, 8, 9, 10, 11, 40, 41, 42, 43, 44, 45, 46, 47]);
        let mut small = [0u8; 12];
        assert_eq!(
            copy_ranges(&mut small, &src, 4, ranges).err(),
            Some(Error::UnexpectedTensor)
        );
        let bad = Ranges::of(&[Cut { from: 20, to: 30 }]);
        assert_eq!(
            copy_ranges(&mut small, &src, 4, bad).err(),
            Some(Error::UnexpectedTensor)
        );
        let empty = Ranges::of(&[Cut { from: 3, to: 3 }]);
        assert_eq!(
            copy_ranges(&mut small, &src, 4, empty).err(),
            Some(Error::UnexpectedTensor)
        );
    }

    fn expect_ranges(want: &[(usize, usize)], got: Ranges) {
        assert_eq!(want.len(), got.len);
        for (&(from, to), c) in want.iter().zip(got.items()) {
            assert_eq!((c.from, c.to), (from, to));
        }
    }

    /// Mirrors `cuda_projection_load_test.zig:194`.
    #[test]
    fn the_head_split_keeps_each_stitched_parts_ranged_rows_in_order_and_two_ranks_cover_every_row() {
        let mut fake = Whole::new();
        for linear in [true, false] {
            let parts: &[&str] = if linear {
                &heads_cut::DELTA_PARTS
            } else {
                &heads_cut::ATTENTION_PARTS
            };
            let first: usize = if linear { 0 } else { 4 };
            let mut seen = [[0u8; 12_288]; 4];
            for r in 0..2 {
                let s = if linear {
                    heads_cut::delta(Heads::HALF, r).unwrap()
                } else {
                    heads_cut::attention(Heads::HALF, r).unwrap()
                };
                assert_eq!(s.n, if linear { 8240 } else { 7296 });
                let bytes = stitch_cut(&mut fake, "root", parts, &s.ranges, s.n, K64).unwrap();
                assert_eq!(bytes.len(), s.n * K64 * 2);
                let mut pos: usize = 0;
                for (i, (name, kept)) in parts.iter().zip(s.ranges.iter()).enumerate() {
                    let whole_name = format!("root{name}.weight");
                    let whole = fake.tensor(&whole_name).unwrap().data.to_vec();
                    assert_eq!(whole.len(), WHOLE_COUNTS[first + i] * K64 * 2);
                    for c in kept.items() {
                        let len = c.width() * K64 * 2;
                        assert_eq!(
                            &whole[c.from * K64 * 2..][..len],
                            &bytes[pos..][..len]
                        );
                        for cell in &mut seen[i][c.from..c.to] {
                            *cell += 1;
                        }
                        pos += len;
                    }
                }
                assert_eq!(bytes.len(), pos);
            }
            for i in 0..4 {
                for &count in &seen[i][..WHOLE_COUNTS[first + i]] {
                    assert_eq!(count, if !linear && i == 3 { 2 } else { 1 });
                }
            }
        }
    }

    /// Mirrors `cuda_projection_load_test.zig:237`.
    #[test]
    fn each_ranks_ranges_are_the_designs_q_k_v_z_b_a_the_attention_heads_the_indexer_whole() {
        for r in 0..2 {
            let d = heads_cut::delta(Heads::HALF, r).unwrap();
            let qkv = [
                (1024 * r, 1024 * r + 1024),
                (2048 + 1024 * r, 3072 + 1024 * r),
                (4096 + 3072 * r, 7168 + 3072 * r),
            ];
            expect_ranges(&qkv, d.ranges[0]);
            expect_ranges(&[(3072 * r, 3072 * r + 3072)], d.ranges[1]);
            for kept in &d.ranges[2..] {
                expect_ranges(&[(24 * r, 24 * r + 24)], *kept);
            }
            expect_ranges(&qkv, heads_cut::conv_channels(Heads::HALF, r).unwrap());
            let t = heads_cut::attention(Heads::HALF, r).unwrap();
            expect_ranges(&[(6144 * r, 6144 * r + 6144)], t.ranges[0]);
            for kept in &t.ranges[1..3] {
                expect_ranges(&[(256 * r, 256 * r + 256)], *kept);
            }
            expect_ranges(&[(0, 640)], t.ranges[3]);
        }
        let whole = heads_cut::delta(Heads::FULL, 0).unwrap();
        assert_eq!(whole.n, 16_480);
        expect_ranges(&[(0, 6144)], whole.ranges[1]);
        assert_eq!(heads_cut::attention(Heads::FULL, 0).unwrap().n, 13_952);
        assert_eq!(
            heads_cut::delta(Heads::FULL, 1).unwrap_err(),
            heads_cut::Error::UnevenHeadSplit
        );
        assert_eq!(
            heads_cut::attention(Heads::HALF, 2).unwrap_err(),
            heads_cut::Error::UnevenHeadSplit
        );
        assert_eq!(
            heads_cut::delta(
                Heads {
                    nk: 8,
                    nv: 24,
                    q: 24,
                    kv: 2
                },
                0
            )
            .unwrap_err(),
            heads_cut::Error::UnevenHeadSplit
        );
        assert_eq!(
            heads_cut::value_heads(
                Heads {
                    nk: 0,
                    nv: 24,
                    q: 12,
                    kv: 1
                },
                0
            )
            .unwrap_err(),
            heads_cut::Error::UnevenHeadSplit
        );
        assert_eq!(
            heads_cut::value_heads(
                Heads {
                    nk: 8,
                    nv: 0x8000_0018,
                    q: 12,
                    kv: 1
                },
                0
            )
            .unwrap_err(),
            heads_cut::Error::UnevenHeadSplit
        );
    }

    /// Mirrors `cuda_projection_load_test.zig:261`.
    #[test]
    fn a_cut_projection_pins_the_whole_stitched_shapes_k_slices_so_each_kept_row_plans_as_the_whole_one_does()
    {
        for linear in [true, false] {
            let whole_n: usize = if linear { 16_480 } else { 13_952 };
            for r in 0..2 {
                let s = if linear {
                    heads_cut::delta(Heads::HALF, r).unwrap()
                } else {
                    heads_cut::attention(Heads::HALF, r).unwrap()
                };
                assert_eq!(s.sk, qmmf::split_k(whole_n, 2560));
                assert_ne!(qmmf::split_k(s.n, 2560), s.sk);
                let w = qmmf::pinned(modelopt::bf16_weight(0, s.n, 2560), s.sk).unwrap();
                for cl in [true, false] {
                    for m in [1usize, 16, 64, 1536] {
                        assert_eq!(qmmf::plan(m, whole_n, 2560, cl), qmmf::plan_for(m, w, cl));
                    }
                }
            }
        }
    }

    /// Mirrors `cuda_projection_load_test.zig:276`.
    #[test]
    fn conv1d_keeps_the_ranks_q_k_and_v_channels_and_a_log_and_dt_bias_its_24_value_heads() {
        let mut whole = vec![0u8; 10_240 * 4 * 2];
        for i in 0..10_240 * 4 {
            let v = Whole::value(9, i);
            whole[i * 2..][..2].copy_from_slice(&v.to_le_bytes());
        }
        let t = Tensor {
            dtype: DType::BF16,
            shape: &[10_240, 1, 4, 1, 1],
            data: &whole,
        };
        let values: Vec<f32> = (0..48).map(|i| i as f32).collect();
        for r in 0..2 {
            let local = heads_cut::conv_rows(&t, Heads::HALF, r).unwrap();
            assert_eq!(local.len(), 5120 * 4 * 2);
            for row in 0..5120 {
                let channel = if row < 1024 {
                    1024 * r + row
                } else if row < 2048 {
                    2048 + 1024 * r + row - 1024
                } else {
                    4096 + 3072 * r + row - 2048
                };
                assert_eq!(
                    &whole[channel * 8..][..8],
                    &local[row * 8..][..8]
                );
            }
            let kept = heads_cut::value_slice(&values, Heads::HALF, r).unwrap();
            assert_eq!(kept.len(), 24);
            for (i, &v) in kept.iter().enumerate() {
                assert_eq!(v, (24 * r + i) as f32);
            }
        }
        let short = Tensor {
            dtype: DType::BF16,
            shape: t.shape,
            data: &whole[..whole.len() - 2],
        };
        assert_eq!(
            heads_cut::conv_rows(&short, Heads::HALF, 0).unwrap_err(),
            heads_cut::Error::UnexpectedTensor
        );
        let other = Tensor {
            dtype: DType::F32,
            shape: t.shape,
            data: &whole,
        };
        assert_eq!(
            heads_cut::conv_rows(&other, Heads::HALF, 0).unwrap_err(),
            heads_cut::Error::UnexpectedTensor
        );
        assert_eq!(
            heads_cut::value_slice(&values[..24], Heads::HALF, 0).unwrap_err(),
            heads_cut::Error::UnexpectedTensor
        );
    }
}

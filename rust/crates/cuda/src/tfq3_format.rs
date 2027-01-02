//! Shared TFQ3 binary format headers, validators, and directory discovery
//! (PWV3, TFPN, TFPW v3).
//!
//! Host-only port of the validation half of `zig/src/cuda/tfq3_format.zig`
//! (`canonicalName` `:63`, `validateTables` `:72`, `validateTfpnNamed` `:96`,
//! `validateTfpw` `:169`) plus the inline walks at `:331`, `:412`, `:472` and
//! `:510`. Wire constants, headers and the shared range walk come from
//! `tensorfold_core::tfq3_format`; the directory discovery helpers live there
//! too. Device uploads, memory maps and kernel launches stay in the unported
//! CUDA runtime.

use tensorfold_core::tfq3_format::{
    FORMAT_VERSION, LAYER_HEADER_BYTES, LayerHeader, MAGIC_LAYER, MAGIC_NONMOE, MAGIC_TABLES,
    NON_MOE_HEADER_BYTES, NonMoeHeader, Range, SECTION_ALIGN, TABLES_BYTES, first_shared,
    uint4_misaligned, valid_bits,
};
use tensorfold_core::tfq3_row_signs;
use tensorfold_core::tfq4_format::is_valid_hybrid_bits;
use tensorfold_core::xxhash64;

/// `tfq3_format.zig`'s re-exported constants and predicates.
pub use tensorfold_core::tfq3_format::{
    MAGIC_LAYER as magic_tfpw, MAGIC_NONMOE as magic_tfpn, MAGIC_TABLES as magic_tables,
    TABLES_BYTES as tables_min_bytes, TABLES_FILE_BYTES as tables_file_bytes,
    valid_bits as valid_bits_alias,
};

/// Why a TFQ3 format buffer was refused (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidTfq3Tables,
    InvalidTfq3Shard,
    Tfq3ChecksumMismatch,
    MisalignedTfq3Tensor,
    Tfq3SharedRange,
    Tfq3LayerMismatch,
}

impl Error {
    /// Upstream's `@errorName`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::InvalidTfq3Tables => "InvalidTfq3Tables",
            Error::InvalidTfq3Shard => "InvalidTfq3Shard",
            Error::Tfq3ChecksumMismatch => "Tfq3ChecksumMismatch",
            Error::MisalignedTfq3Tensor => "MisalignedTfq3Tensor",
            Error::Tfq3SharedRange => "Tfq3SharedRange",
            Error::Tfq3LayerMismatch => "Tfq3LayerMismatch",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// An error with the offending tensor's name borrowed from the input bytes
/// (upstream's optional `bad_name` out-parameter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NamedError<'a> {
    pub error: Error,
    pub name: Option<&'a [u8]>,
}

impl std::fmt::Display for NamedError<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.error.name())
    }
}

impl std::error::Error for NamedError<'_> {}

/// One dense tensor descriptor in a `TFPN` shard (upstream
/// `tfq3_format.zig:22  TfpnTensorMeta`, 128 bytes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TfpnTensorMeta {
    pub name: [u8; 80],
    pub r: u32,
    pub c: u32,
    pub b_bits: u32,
    pub sc_off: u32,
    pub word_off: u64,
    pub word_count: u64,
    pub snr_db: f32,
    pub pad: [u32; 3],
}

impl TfpnTensorMeta {
    pub const BYTES: usize = 128;

    /// Upstream's `nameSlice`: up to the first NUL or the full 80 bytes.
    #[must_use]
    pub fn name_slice(&self) -> &[u8] {
        let end = self.name.iter().position(|&b| b == 0).unwrap_or(80);
        &self.name[..end]
    }

    /// Read one descriptor at `off` little-endian.
    fn read(bytes: &[u8], off: usize) -> Option<Self> {
        let b = bytes.get(off..off + Self::BYTES)?;
        let u32_at = |at: usize| -> u32 {
            u32::from_le_bytes(b[at..at + 4].try_into().expect("four bytes"))
        };
        let u64_at = |at: usize| -> u64 {
            u64::from_le_bytes(b[at..at + 8].try_into().expect("eight bytes"))
        };
        let mut name = [0u8; 80];
        name.copy_from_slice(&b[..80]);
        Some(Self {
            name,
            r: u32_at(80),
            c: u32_at(84),
            b_bits: u32_at(88),
            sc_off: u32_at(92),
            word_off: u64_at(96),
            word_count: u64_at(104),
            snr_db: f32::from_bits(u32_at(112)),
            pad: [u32_at(116), u32_at(120), u32_at(124)],
        })
    }
}

/// Validated `TFPN` dense shard (upstream `DenseShard`).
#[derive(Clone, Debug, PartialEq)]
pub struct DenseShard {
    pub header: NonMoeHeader,
    pub metas: Vec<TfpnTensorMeta>,
}

/// Validated `TFPW` MoE layer shard with hybrid TFQ3 (`3/4/5b`) and TFQ4
/// (`2/225`) bit-width flags (upstream `TfpwShard`).
#[derive(Clone, Debug, PartialEq)]
pub struct TfpwShard {
    pub header: LayerHeader,
    pub metas: Vec<tensorfold_core::tfq3_format::ExpertMeta>,
    pub has_tfq3: bool,
    pub has_tfq4: bool,
    pub needs_e8p1024: bool,
}

/// Packed `u32` weight word count for a dense `[r, c]` matrix.
///
/// Upstream: `tfq3_format.zig:52  pub fn tensorWords`.
#[must_use]
pub fn tensor_words(r: u32, c: u32, bits: u32) -> u64 {
    let r = u64::from(r);
    let c = u64::from(c);
    let bits = u64::from(bits);
    if bits == 2 {
        return r * (c / 16);
    }
    if bits == 225 {
        return r * (c / 128) * 9;
    }
    (r / 16) * (c / 128) * (bits * 2) * 32
}

/// Number of half-precision scale slots for a dense `[r, c]` matrix.
///
/// Upstream: `tfq3_format.zig:59  pub fn tensorScales`.
#[must_use]
pub fn tensor_scales(r: u32, c: u32) -> u64 {
    u64::from(r / 128) * u64::from(c / 128)
}

/// Strips HF/MLX namespace prefixes so tensor lookups match across layouts.
///
/// Upstream: `tfq3_format.zig:63  pub fn canonicalName`.
#[must_use]
pub fn canonical_name(name: &[u8]) -> &[u8] {
    let mut s = name;
    if let Some(rest) = s.strip_prefix(b"language_model.") {
        s = rest;
    }
    if let Some(rest) = s.strip_prefix(b"model.language_model.") {
        s = rest;
    }
    if let Some(rest) = s.strip_prefix(b"model.") {
        s = rest;
    }
    s
}

/// Scans up to the first NUL inside a fixed 80-byte name field of `bytes`.
fn raw_name(bytes: &[u8], meta_off: usize) -> Option<&[u8]> {
    let field = bytes.get(meta_off..meta_off + 80)?;
    let len = field.iter().position(|&b| b == 0).unwrap_or(80);
    Some(&field[..len])
}

/// Validates a `pw_v3_tables.bin` buffer: magic, version, minimum active
/// length, row signs declaration, finite affine header scales and LUTs.
///
/// Upstream: `tfq3_format.zig:72  pub fn validateTables`.
///
/// # Errors
/// [`Error::InvalidTfq3Tables`] for a short, foreign, ambiguous or non-finite
/// table buffer.
pub fn validate_tables(bytes: &[u8]) -> Result<(), Error> {
    if bytes.len() < TABLES_BYTES {
        return Err(Error::InvalidTfq3Tables);
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().expect("four bytes"));
    let ver = u32::from_le_bytes(bytes[4..8].try_into().expect("four bytes"));
    if magic != MAGIC_TABLES || ver != FORMAT_VERSION {
        return Err(Error::InvalidTfq3Tables);
    }
    tfq3_row_signs::from_tables(bytes).map_err(|_| Error::InvalidTfq3Tables)?;
    for i in 0..6 {
        let at = 8 + i * 4;
        let v = f32::from_bits(u32::from_le_bytes(
            bytes[at..at + 4].try_into().expect("four bytes"),
        ));
        if !v.is_finite() {
            return Err(Error::InvalidTfq3Tables);
        }
    }
    let mut at = 64;
    while at < TABLES_BYTES {
        let half = u16::from_le_bytes(bytes[at..at + 2].try_into().expect("two bytes"));
        if half & 0x7c00 == 0x7c00 {
            return Err(Error::InvalidTfq3Tables);
        }
        at += 2;
    }
    Ok(())
}

/// Validates a `TFPN` shard header and all tensor descriptors against the
/// buffer length.
///
/// Upstream: `tfq3_format.zig:91  pub fn validateTfpn`.
///
/// # Errors
/// [`Error::InvalidTfq3Shard`], [`Error::Tfq3ChecksumMismatch`],
/// [`Error::MisalignedTfq3Tensor`] or [`Error::Tfq3SharedRange`].
pub fn validate_tfpn(bytes: &[u8]) -> Result<DenseShard, Error> {
    validate_tfpn_named(bytes).map_err(|e| e.error)
}

/// Validates a `TFPN` shard; on an alignment or shared-range refusal the
/// returned [`NamedError::name`] borrows the offending descriptor's name from
/// `bytes` (upstream `validateTfpnNamed`'s `bad_name`).
///
/// Upstream: `tfq3_format.zig:96  pub fn validateTfpnNamed`.
///
/// # Errors
/// [`NamedError`] carrying the refusal and the offending name where upstream
/// fills `bad_name`.
pub fn validate_tfpn_named(bytes: &[u8]) -> Result<DenseShard, NamedError<'_>> {
    let fail = |error: Error| NamedError { error, name: None };
    if bytes.len() < NON_MOE_HEADER_BYTES {
        return Err(fail(Error::InvalidTfq3Shard));
    }
    let h = NonMoeHeader::read(bytes).ok_or_else(|| fail(Error::InvalidTfq3Shard))?;
    if h.magic != MAGIC_NONMOE || h.version != FORMAT_VERSION {
        return Err(fail(Error::InvalidTfq3Shard));
    }
    if h.off_scales % SECTION_ALIGN as u64 != 0 || h.off_weights % SECTION_ALIGN as u64 != 0 {
        return Err(fail(Error::InvalidTfq3Shard));
    }
    let meta_bytes = u64::from(h.num_tensors)
        .checked_mul(TfpnTensorMeta::BYTES as u64)
        .ok_or_else(|| fail(Error::InvalidTfq3Shard))?;
    let meta_end = h
        .off_meta
        .checked_add(meta_bytes)
        .ok_or_else(|| fail(Error::InvalidTfq3Shard))?;
    let sc_bytes = h
        .total_scale_halfs
        .checked_mul(2)
        .ok_or_else(|| fail(Error::InvalidTfq3Shard))?;
    let sc_end = h
        .off_scales
        .checked_add(sc_bytes)
        .ok_or_else(|| fail(Error::InvalidTfq3Shard))?;
    let w_bytes = h
        .total_weight_words
        .checked_mul(4)
        .ok_or_else(|| fail(Error::InvalidTfq3Shard))?;
    let w_end = h
        .off_weights
        .checked_add(w_bytes)
        .ok_or_else(|| fail(Error::InvalidTfq3Shard))?;
    if h.off_meta < NON_MOE_HEADER_BYTES as u64
        || meta_end > h.off_scales
        || sc_end > h.off_weights
        || w_end > bytes.len() as u64
    {
        return Err(fail(Error::InvalidTfq3Shard));
    }
    let meta_start = h.off_meta as usize;
    let meta_end = meta_end as usize;
    let raw_meta = &bytes[meta_start..meta_end];
    if h.pad0 & 0x1 != 0 {
        let mut hasher = xxhash64::Hasher::init(0);
        hasher.update(raw_meta);
        hasher.update(&bytes[h.off_scales as usize..sc_end as usize]);
        hasher.update(&bytes[h.off_weights as usize..w_end as usize]);
        if hasher.final_() != h.pad1 {
            return Err(fail(Error::Tfq3ChecksumMismatch));
        }
    }
    let count = h.num_tensors as usize;
    let mut metas = Vec::with_capacity(count);
    for i in 0..count {
        let off = meta_start + i * TfpnTensorMeta::BYTES;
        let m = TfpnTensorMeta::read(bytes, off).ok_or_else(|| fail(Error::InvalidTfq3Shard))?;
        if !valid_bits(m.b_bits) || m.r == 0 || m.c == 0 || m.r % 128 != 0 || m.c % 128 != 0 {
            return Err(fail(Error::InvalidTfq3Shard));
        }
        if uint4_misaligned(m.b_bits, m.word_off) {
            return Err(NamedError {
                error: Error::MisalignedTfq3Tensor,
                name: raw_name(bytes, off),
            });
        }
        let ew = tensor_words(m.r, m.c, m.b_bits);
        let es = tensor_scales(m.r, m.c);
        let Some(w_last) = m.word_off.checked_add(m.word_count) else {
            return Err(fail(Error::InvalidTfq3Shard));
        };
        let Some(s_last) = u64::from(m.sc_off).checked_add(es) else {
            return Err(fail(Error::InvalidTfq3Shard));
        };
        if m.word_count != ew || w_last > h.total_weight_words || s_last > h.total_scale_halfs {
            return Err(fail(Error::InvalidTfq3Shard));
        }
        metas.push(m);
    }
    let shared = first_shared(count, &metas, |metas, i| {
        let m = metas[i];
        Some([
            Range {
                section: 0,
                off: m.word_off,
                len: m.word_count,
            },
            Range {
                section: 1,
                off: u64::from(m.sc_off),
                len: tensor_scales(m.r, m.c),
            },
        ])
    });
    if let Some(i) = shared {
        let off = meta_start + i * TfpnTensorMeta::BYTES;
        return Err(NamedError {
            error: Error::Tfq3SharedRange,
            name: raw_name(bytes, off),
        });
    }
    Ok(DenseShard { header: h, metas })
}

/// Validates a `TFPW` MoE layer shard header and all expert descriptors
/// against the buffer length and expected shape.
///
/// Upstream: `tfq3_format.zig:169  pub fn validateTfpw`.
///
/// # Errors
/// [`Error::InvalidTfq3Shard`], [`Error::Tfq3LayerMismatch`],
/// [`Error::Tfq3ChecksumMismatch`], [`Error::MisalignedTfq3Tensor`] or
/// [`Error::Tfq3SharedRange`].
#[allow(clippy::too_many_arguments)]
pub fn validate_tfpw(
    bytes: &[u8],
    expect_experts: Option<u32>,
    expect_hidden: Option<u32>,
    expect_inter: Option<u32>,
    expect_layer: Option<u32>,
) -> Result<TfpwShard, Error> {
    if bytes.len() < LAYER_HEADER_BYTES {
        return Err(Error::InvalidTfq3Shard);
    }
    let h = LayerHeader::read(bytes).ok_or(Error::InvalidTfq3Shard)?;
    if h.magic != MAGIC_LAYER || h.version != FORMAT_VERSION {
        return Err(Error::InvalidTfq3Shard);
    }
    if let Some(layer) = expect_layer {
        if h.layer_idx != layer {
            return Err(Error::Tfq3LayerMismatch);
        }
    }
    if h.num_experts == 0
        || h.hidden_size == 0
        || h.moe_inter == 0
        || h.hidden_size % 128 != 0
        || h.moe_inter % 128 != 0
    {
        return Err(Error::InvalidTfq3Shard);
    }
    if expect_experts.is_some_and(|e| h.num_experts != e)
        || expect_hidden.is_some_and(|d| h.hidden_size != d)
        || expect_inter.is_some_and(|i| h.moe_inter != i)
    {
        return Err(Error::InvalidTfq3Shard);
    }
    if h.off_scales % SECTION_ALIGN as u64 != 0 || h.off_weights % SECTION_ALIGN as u64 != 0 {
        return Err(Error::InvalidTfq3Shard);
    }
    const EXPERT_BYTES: u64 = tensorfold_core::tfq3_format::EXPERT_META_BYTES as u64;
    let meta_bytes = u64::from(h.num_experts)
        .checked_mul(EXPERT_BYTES)
        .ok_or(Error::InvalidTfq3Shard)?;
    let meta_end = h
        .off_meta
        .checked_add(meta_bytes)
        .ok_or(Error::InvalidTfq3Shard)?;
    let sc_bytes = h
        .scale_halfs
        .checked_mul(2)
        .ok_or(Error::InvalidTfq3Shard)?;
    let sc_end = h
        .off_scales
        .checked_add(sc_bytes)
        .ok_or(Error::InvalidTfq3Shard)?;
    let w_bytes = h
        .stream_words
        .checked_mul(4)
        .ok_or(Error::InvalidTfq3Shard)?;
    let w_end = h
        .off_weights
        .checked_add(w_bytes)
        .ok_or(Error::InvalidTfq3Shard)?;
    if h.off_meta < LAYER_HEADER_BYTES as u64
        || meta_end > h.off_scales
        || sc_end > h.off_weights
        || w_end > bytes.len() as u64
    {
        return Err(Error::InvalidTfq3Shard);
    }
    let meta_start = h.off_meta as usize;
    let raw_meta = &bytes[meta_start..meta_end as usize];
    if h.reserved0 & 0x1 != 0
        && (xxhash64::hash(0, raw_meta) != h.reserved1[0]
            || xxhash64::hash(0, &bytes[h.off_scales as usize..sc_end as usize]) != h.reserved1[1]
            || xxhash64::hash(0, &bytes[h.off_weights as usize..w_end as usize]) != h.reserved1[2])
    {
        return Err(Error::Tfq3ChecksumMismatch);
    }
    let sc_gu = tensor_scales(h.moe_inter, h.hidden_size);
    let sc_dn = tensor_scales(h.hidden_size, h.moe_inter);
    let mut has_tfq3 = false;
    let mut has_tfq4 = false;
    let mut needs_e8p1024 = false;
    let count = h.num_experts as usize;
    let mut metas = Vec::with_capacity(count);
    for i in 0..count {
        let off = meta_start + i * EXPERT_BYTES as usize;
        let m = tensorfold_core::tfq3_format::ExpertMeta::read(bytes.get(off..).unwrap_or(&[]))
            .ok_or(Error::InvalidTfq3Shard)?;
        if !is_valid_hybrid_bits(m.b_bits) {
            return Err(Error::InvalidTfq3Shard);
        }
        let b = m.b_bits; // all three alignments before any bounds
        if uint4_misaligned(b, m.gate_word_off)
            || uint4_misaligned(b, m.up_word_off)
            || uint4_misaligned(b, m.down_word_off)
        {
            return Err(Error::MisalignedTfq3Tensor);
        }
        if tensorfold_core::tfq4_format::is_tfq4_bits(m.b_bits) {
            has_tfq4 = true;
            if m.b_bits == 225 {
                needs_e8p1024 = true;
            }
        } else {
            has_tfq3 = true;
        }
        let gu_w = tensor_words(h.moe_inter, h.hidden_size, m.b_bits);
        let dn_w = tensor_words(h.hidden_size, h.moe_inter, m.b_bits);
        let in_words = |off: u64, len: u64| {
            off.checked_add(len)
                .is_some_and(|end| end <= h.stream_words)
        };
        let in_scales = |off: u32, len: u64| {
            u64::from(off)
                .checked_add(len)
                .is_some_and(|end| end <= h.scale_halfs)
        };
        if !in_words(m.gate_word_off, gu_w)
            || !in_words(m.up_word_off, gu_w)
            || !in_words(m.down_word_off, dn_w)
            || !in_scales(m.gate_sc_off, sc_gu)
            || !in_scales(m.up_sc_off, sc_gu)
            || !in_scales(m.down_sc_off, sc_dn)
        {
            return Err(Error::InvalidTfq3Shard);
        }
        metas.push(m);
    }
    let ctx = (h.hidden_size, h.moe_inter);
    let shared = first_shared(count, &ctx, |&(hidden, inter), i| {
        let m = metas[i];
        let gu = tensor_words(inter, hidden, m.b_bits);
        let dn = tensor_words(hidden, inter, m.b_bits);
        let sgu = tensor_scales(inter, hidden);
        let sdn = tensor_scales(hidden, inter);
        Some([
            Range {
                section: 0,
                off: m.gate_word_off,
                len: gu,
            },
            Range {
                section: 0,
                off: m.up_word_off,
                len: gu,
            },
            Range {
                section: 0,
                off: m.down_word_off,
                len: dn,
            },
            Range {
                section: 1,
                off: u64::from(m.gate_sc_off),
                len: sgu,
            },
            Range {
                section: 1,
                off: u64::from(m.up_sc_off),
                len: sgu,
            },
            Range {
                section: 1,
                off: u64::from(m.down_sc_off),
                len: sdn,
            },
        ])
    });
    if shared.is_some() {
        return Err(Error::Tfq3SharedRange);
    }
    Ok(TfpwShard {
        header: h,
        metas,
        has_tfq3,
        has_tfq4,
        needs_e8p1024,
    })
}

//! TFQ5 v5 wire records, the canonical PWV5 table and its validation.
//!
//! Port of `zig/src/core/tfq5_format.zig` (590 lines), the first part: the
//! constants, the header/meta records, the rate arithmetic and the PWV5
//! table. The shard validator, the mixed-rate module and the decode reference
//! follow.
//!
//! All wire reads are explicit little-endian accesses; no native-layout
//! casts.

use crate::tfq5_tables;

pub const MAGIC_PWV5: u32 = 0x3556_5750;
pub const MAGIC_TFP5: u32 = 0x3550_4654;
pub const FORMAT_VERSION: u32 = 5;
/// The section alignment (tfq5_format.zig:15 align_16k).
pub const ALIGN_16K: usize = 16_384;

pub const LUT_SIZE: u32 = 2048;
pub const LUT_SHIFT: u32 = 21;
pub const MUL_CONST: u32 = 0x61C8_8647;
pub const SEED_INIT: u32 = 0x5A5A;

pub const FLAG_HAS_SU: u32 = 1 << 0;
pub const FLAG_HAS_SV: u32 = 1 << 1;
pub const FLAG_PER_ROWBLK_RATE: u32 = 1 << 2;
pub const NO_VEC: u32 = 0xFFFF_FFFF;

pub const CANONICAL_PWV5_XXH64: u64 = 0xd94f_fc03_d8b9_c9d8;
pub const CANONICAL_PAYLOAD_XXH64: u64 = 0x199f_bd51_c959_fd69;

pub const LUT_FP16_OFFSET: usize = 64;
pub const LUT_FP16_BYTES: usize = 2048 * 2;
pub const LUT_E4M3_OFFSET: usize = LUT_FP16_OFFSET + LUT_FP16_BYTES;
pub const LUT_E4M3_BYTES: usize = 2048;
pub const PAYLOAD_BYTES: usize = LUT_FP16_BYTES + LUT_E4M3_BYTES;

fn u32_at(bytes: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(off..off + 4)?.try_into().ok()?))
}
fn u64_at(bytes: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(off..off + 8)?.try_into().ok()?))
}
fn put_u32(bytes: &mut [u8], off: usize, value: u32) {
    bytes[off..off + 4].copy_from_slice(&value.to_le_bytes());
}
fn put_u64(bytes: &mut [u8], off: usize, value: u64) {
    bytes[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

/// The 64-byte PWV5 table header (tfq5_format.zig:36 PwV5Header).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PwV5Header {
    pub magic: u32,
    pub version: u32,
    pub lut_size: u32,
    pub mul_const: u32,
    pub seed_init: u32,
    pub lut_shift: u32,
    pub table_kind: u32,
    pub flags: u32,
    pub payload_xxh64: u64,
    pub pad0: [u32; 6],
}

impl PwV5Header {
    /// The header of a table's first 64 bytes.
    pub fn read(bytes: &[u8]) -> Option<PwV5Header> {
        if bytes.len() < 64 {
            return None;
        }
        let mut pad0 = [0u32; 6];
        for (i, value) in pad0.iter_mut().enumerate() {
            *value = u32_at(bytes, 40 + i * 4)?;
        }
        Some(PwV5Header {
            magic: u32_at(bytes, 0)?,
            version: u32_at(bytes, 4)?,
            lut_size: u32_at(bytes, 8)?,
            mul_const: u32_at(bytes, 12)?,
            seed_init: u32_at(bytes, 16)?,
            lut_shift: u32_at(bytes, 20)?,
            table_kind: u32_at(bytes, 24)?,
            flags: u32_at(bytes, 28)?,
            payload_xxh64: u64_at(bytes, 32)?,
            pad0,
        })
    }
}

/// The 64-byte TFP5 shard header (tfq5_format.zig:56 Tfp5Header).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tfp5Header {
    pub magic: u32,
    pub version: u32,
    pub num_tensors: u32,
    pub flags: u32,
    pub off_meta: u64,
    pub off_scales: u64,
    pub off_su_sv: u64,
    pub off_weights: u64,
    pub total_scale_halfs: u64,
    pub total_weight_words: u64,
}

impl Tfp5Header {
    /// The header of a shard's first 64 bytes.
    pub fn read(bytes: &[u8]) -> Option<Tfp5Header> {
        if bytes.len() < 64 {
            return None;
        }
        Some(Tfp5Header {
            magic: u32_at(bytes, 0)?,
            version: u32_at(bytes, 4)?,
            num_tensors: u32_at(bytes, 8)?,
            flags: u32_at(bytes, 12)?,
            off_meta: u64_at(bytes, 16)?,
            off_scales: u64_at(bytes, 24)?,
            off_su_sv: u64_at(bytes, 32)?,
            off_weights: u64_at(bytes, 40)?,
            total_scale_halfs: u64_at(bytes, 48)?,
            total_weight_words: u64_at(bytes, 56)?,
        })
    }
}

/// One tensor's 128-byte metadata record (tfq5_format.zig:69
/// Tfp5TensorMeta).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tfp5TensorMeta {
    pub name: [u8; 56],
    pub r: u32,
    pub c: u32,
    pub orig_r: u32,
    pub orig_c: u32,
    pub rate_x2: u32,
    pub flags: u32,
    pub sc_off: u32,
    pub su_off: u32,
    pub sv_off: u32,
    pub snr_db: f32,
    pub word_off: u64,
    pub word_count: u64,
    pub weight_xxh64: u64,
    pub block_meta_off: u64,
}

impl Default for Tfp5TensorMeta {
    fn default() -> Self {
        Tfp5TensorMeta {
            name: [0; 56],
            r: 0,
            c: 0,
            orig_r: 0,
            orig_c: 0,
            rate_x2: 0,
            flags: 0,
            sc_off: 0,
            su_off: 0,
            sv_off: 0,
            snr_db: 0.0,
            word_off: 0,
            word_count: 0,
            weight_xxh64: 0,
            block_meta_off: 0,
        }
    }
}

impl Tfp5TensorMeta {
    /// The record at the start of `bytes`.
    pub fn read(bytes: &[u8]) -> Option<Tfp5TensorMeta> {
        if bytes.len() < 128 {
            return None;
        }
        let mut name = [0u8; 56];
        name.copy_from_slice(bytes.get(0..56)?);
        Some(Tfp5TensorMeta {
            name,
            r: u32_at(bytes, 56)?,
            c: u32_at(bytes, 60)?,
            orig_r: u32_at(bytes, 64)?,
            orig_c: u32_at(bytes, 68)?,
            rate_x2: u32_at(bytes, 72)?,
            flags: u32_at(bytes, 76)?,
            sc_off: u32_at(bytes, 80)?,
            su_off: u32_at(bytes, 84)?,
            sv_off: u32_at(bytes, 88)?,
            snr_db: f32::from_bits(u32_at(bytes, 92)?),
            word_off: u64_at(bytes, 96)?,
            word_count: u64_at(bytes, 104)?,
            weight_xxh64: u64_at(bytes, 112)?,
            block_meta_off: u64_at(bytes, 120)?,
        })
    }

    /// The NUL-terminated name (tfq5_format.zig:86 nameSlice).
    pub fn name_slice(&self) -> &[u8] {
        let end = self
            .name
            .iter()
            .position(|b| *b == 0)
            .unwrap_or(self.name.len());
        &self.name[..end]
    }

    pub fn orig_r(&self) -> u32 {
        if self.orig_r != 0 { self.orig_r } else { self.r }
    }

    pub fn orig_c(&self) -> u32 {
        if self.orig_c != 0 { self.orig_c } else { self.c }
    }

    pub fn has_su(&self) -> bool {
        self.flags & FLAG_HAS_SU != 0
    }

    pub fn has_sv(&self) -> bool {
        self.flags & FLAG_HAS_SV != 0
    }

    pub fn is_mixed(&self) -> bool {
        self.flags & FLAG_PER_ROWBLK_RATE != 0
    }
}

/// A validated TFP5 shard: the wire bytes and its parsed sections
/// (tfq5_format.zig:140 Tfp5Shard).
///
/// The fields are private: only [`validate_tfp5_shard`] builds one, so the
/// accessors' bounds hold.
pub struct Tfp5Shard<'a> {
    bytes: &'a [u8],
    header: Tfp5Header,
    metas: Vec<Tfp5TensorMeta>,
    scales: &'a [u8],
    su_sv: &'a [u8],
    weights: &'a [u8],
}

impl<'a> Tfp5Shard<'a> {
    pub fn header(&self) -> Tfp5Header {
        self.header
    }

    pub fn metas(&self) -> &[Tfp5TensorMeta] {
        &self.metas
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// The metadata of the tensor named `name` (tfq5_format.zig:148 find).
    pub fn find(&self, name: &[u8]) -> Option<&Tfp5TensorMeta> {
        self.metas.iter().find(|m| m.name_slice() == name)
    }

    /// The tensor's weight words as wire bytes (tfq5_format.zig:152
    /// tensorWords).
    ///
    /// # Errors
    /// [`Error::InvalidTfq5Shard`] when the record's range leaves the section.
    pub fn tensor_words(&self, m: &Tfp5TensorMeta) -> Result<&'a [u8], Error> {
        let start = usize::try_from(m.word_off.checked_mul(4).ok_or(Error::Tfq5Overflow)?)
            .map_err(|_| Error::InvalidTfq5Shard)?;
        let len = usize::try_from(m.word_count.checked_mul(4).ok_or(Error::Tfq5Overflow)?)
            .map_err(|_| Error::InvalidTfq5Shard)?;
        let end = start.checked_add(len).ok_or(Error::Tfq5Overflow)?;
        self.weights
            .get(start..end)
            .ok_or(Error::InvalidTfq5Shard)
    }

    /// The tensor's scales as wire bytes (tfq5_format.zig:155 tensorScales).
    ///
    /// # Errors
    /// [`Error::InvalidTfq5Shard`] when the range leaves the section.
    pub fn tensor_scales(&self, m: &Tfp5TensorMeta) -> Result<&'a [u8], Error> {
        let count = usize::try_from(mat_scales(m.r, m.c)).map_err(|_| Error::Tfq5Overflow)?;
        let start = usize::try_from(m.sc_off)
            .map_err(|_| Error::InvalidTfq5Shard)?
            .checked_mul(2)
            .ok_or(Error::Tfq5Overflow)?;
        let len = count.checked_mul(2).ok_or(Error::Tfq5Overflow)?;
        let end = start.checked_add(len).ok_or(Error::Tfq5Overflow)?;
        self.scales.get(start..end).ok_or(Error::InvalidTfq5Shard)
    }

    /// The tensor's input-scale vector (tfq5_format.zig:158 tensorSu).
    ///
    /// # Errors
    /// [`Error::InvalidTfq5Shard`] when the range leaves the section.
    pub fn tensor_su(&self, m: &Tfp5TensorMeta) -> Result<Option<&'a [u8]>, Error> {
        tensor_vec(self.su_sv, m.su_off, m.has_su(), m.c)
    }

    /// The tensor's output-scale vector (tfq5_format.zig:161 tensorSv).
    ///
    /// # Errors
    /// [`Error::InvalidTfq5Shard`] when the range leaves the section.
    pub fn tensor_sv(&self, m: &Tfp5TensorMeta) -> Result<Option<&'a [u8]>, Error> {
        tensor_vec(self.su_sv, m.sv_off, m.has_sv(), m.r)
    }

    /// The mixed-rate table of a mixed tensor, if it validates
    /// (tfq5_format.zig:164 rowblkMeta).
    pub fn rowblk_meta(&self, m: &Tfp5TensorMeta) -> Option<crate::tfq5_mixed::RowblkMeta> {
        if !m.is_mixed() {
            return None;
        }
        crate::tfq5_mixed::validate_rowblk_meta(
            self.bytes,
            m.block_meta_off,
            m.r,
            m.c,
            m.word_count,
        )
        .ok()
    }
}

fn tensor_vec(
    section: &[u8],
    off: u32,
    present: bool,
    count: u32,
) -> Result<Option<&[u8]>, Error> {
    if !present {
        return Ok(None);
    }
    let start = usize::try_from(off)
        .map_err(|_| Error::InvalidTfq5Shard)?
        .checked_mul(2)
        .ok_or(Error::Tfq5Overflow)?;
    let len = usize::try_from(count).map_err(|_| Error::Tfq5Overflow)? * 2;
    let end = start.checked_add(len).ok_or(Error::Tfq5Overflow)?;
    Ok(Some(
        section.get(start..end).ok_or(Error::InvalidTfq5Shard)?,
    ))
}

/// A validated PWV5 table: its header and the two LUTs
/// (tfq5_format.zig:134 PwV5TablesInfo).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PwV5TablesInfo {
    pub header: PwV5Header,
    pub lut_fp16: Vec<u16>,
    pub lut_e4m3: Vec<u8>,
}

/// One rate's packing geometry (tfq5_format.zig:127 RateParams).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RateParams {
    pub k_even: u32,
    pub k_odd: u32,
    pub tile_words: u32,
    pub block128_words: u32,
}

/// TFQ5's refusals (tfq5_format.zig:117 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidTfq5Tables,
    InvalidTfq5Shard,
    InvalidTfq5Rate,
    InvalidTfq5Geometry,
    Tfq5ChecksumMismatch,
    Tfq5Overflow,
    /// Two mixed-rate tensors' row-block tables share bytes, other than as
    /// one exact copy.
    Tfq5SharedTable,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidTfq5Tables => "InvalidTfq5Tables",
            Error::InvalidTfq5Shard => "InvalidTfq5Shard",
            Error::InvalidTfq5Rate => "InvalidTfq5Rate",
            Error::InvalidTfq5Geometry => "InvalidTfq5Geometry",
            Error::Tfq5ChecksumMismatch => "Tfq5ChecksumMismatch",
            Error::Tfq5Overflow => "Tfq5Overflow",
            Error::Tfq5SharedTable => "Tfq5SharedTable",
        })
    }
}

impl std::error::Error for Error {}

/// `x` rounded up to the 16 KiB section alignment
/// (tfq5_format.zig:170 alignUp16k).
pub fn align_up16k(x: u64) -> u64 {
    (x + ALIGN_16K as u64 - 1) & !(ALIGN_16K as u64 - 1)
}

/// Whether a rate (twice the bits per weight) is one of the eight
/// (tfq5_format.zig:174 validRateX2).
pub fn valid_rate_x2(rate_x2: u32) -> bool {
    (3..=10).contains(&rate_x2)
}

/// The packing geometry of a rate (tfq5_format.zig:178 rateParams).
///
/// # Errors
/// [`Error::InvalidTfq5Rate`] outside 3..=10.
pub fn rate_params(rate_x2: u32) -> Result<RateParams, Error> {
    if !valid_rate_x2(rate_x2) {
        return Err(Error::InvalidTfq5Rate);
    }
    let tw = 4 * rate_x2;
    Ok(RateParams {
        k_even: rate_x2 >> 1,
        k_odd: (rate_x2 + 1) >> 1,
        tile_words: tw,
        block128_words: 64 * tw,
    })
}

/// The scale halfs one `r` by `c` matrix takes
/// (tfq5_format.zig:189 matScales).
pub fn mat_scales(r: u32, c: u32) -> u64 {
    u64::from(r / 128) * u64::from(c / 128)
}

/// The weight words one `r` by `c` matrix takes at `rate_x2`
/// (tfq5_format.zig:193 tensorU32Words).
///
/// # Errors
/// Bad geometry or an overflow.
pub fn tensor_u32_words(r: u32, c: u32, rate_x2: u32) -> Result<u64, Error> {
    if r == 0 || c == 0 || r % 128 != 0 || c % 128 != 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    let rp = rate_params(rate_x2)?;
    let nblk = u64::from(r / 128)
        .checked_mul(u64::from(c / 128))
        .ok_or(Error::Tfq5Overflow)?;
    nblk.checked_mul(u64::from(rp.block128_words))
        .ok_or(Error::Tfq5Overflow)
}

/// The codebook scale a rate prefers (tfq5_format.zig:200 optimalCbScale).
pub fn optimal_cb_scale(rate_x2: u32) -> f32 {
    match rate_x2 {
        0..=6 => 1.00,
        7 => 1.02,
        8 => 1.03,
        _ => 1.05,
    }
}

/// The canonical 16 KiB PWV5 v5 table with its exact payload checksum
/// (tfq5_format.zig:208 buildCanonicalPwV5).
pub fn build_canonical_pwv5() -> Vec<u8> {
    let mut out = vec![0u8; ALIGN_16K];
    put_u32(&mut out, 0, MAGIC_PWV5);
    put_u32(&mut out, 4, FORMAT_VERSION);
    put_u32(&mut out, 8, LUT_SIZE);
    put_u32(&mut out, 12, MUL_CONST);
    put_u32(&mut out, 16, SEED_INIT);
    put_u32(&mut out, 20, LUT_SHIFT);
    for (i, v) in tfq5_tables::CANONICAL_LUT_FP16.iter().enumerate() {
        out[LUT_FP16_OFFSET + i * 2..][..2].copy_from_slice(&v.to_le_bytes());
    }
    out[LUT_E4M3_OFFSET..][..LUT_E4M3_BYTES]
        .copy_from_slice(&tfq5_tables::CANONICAL_LUT_E4M3);
    let payload = crate::xxhash64::hash(0, &out[LUT_FP16_OFFSET..][..PAYLOAD_BYTES]);
    put_u64(&mut out, 32, payload);
    out
}

fn finite_half(bits: u16) -> bool {
    bits & 0x7c00 != 0x7c00
}

fn finite_e4m3(bits: u8) -> bool {
    bits & 0x7f != 0x7f
}

/// Validate a 16 KiB PWV5 v5 table: magic, parameters, finite entries and
/// the payload checksum (tfq5_format.zig:238 validatePwV5Tables).
///
/// # Errors
/// [`Error::InvalidTfq5Tables`] for a bad header or entry,
/// [`Error::Tfq5ChecksumMismatch`] for a payload that does not hash to the
/// header's value.
pub fn validate_pwv5_tables(bytes: &[u8]) -> Result<PwV5TablesInfo, Error> {
    if bytes.len() != ALIGN_16K {
        return Err(Error::InvalidTfq5Tables);
    }
    let h = PwV5Header::read(bytes).ok_or(Error::InvalidTfq5Tables)?;
    if h.magic != MAGIC_PWV5 || h.version != FORMAT_VERSION {
        return Err(Error::InvalidTfq5Tables);
    }
    if h.lut_size != LUT_SIZE || h.mul_const != MUL_CONST {
        return Err(Error::InvalidTfq5Tables);
    }
    if h.seed_init != SEED_INIT || h.lut_shift != LUT_SHIFT {
        return Err(Error::InvalidTfq5Tables);
    }
    if h.table_kind != 0 || h.flags != 0 {
        return Err(Error::InvalidTfq5Tables);
    }
    let payload = &bytes[LUT_FP16_OFFSET..][..PAYLOAD_BYTES];
    if crate::xxhash64::hash(0, payload) != h.payload_xxh64 {
        return Err(Error::Tfq5ChecksumMismatch);
    }
    let lut_fp16: Vec<u16> = bytes[LUT_FP16_OFFSET..][..LUT_FP16_BYTES]
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect();
    let lut_e4m3 = bytes[LUT_E4M3_OFFSET..][..LUT_E4M3_BYTES].to_vec();
    if !lut_fp16.iter().all(|raw| finite_half(*raw)) {
        return Err(Error::InvalidTfq5Tables);
    }
    if !lut_e4m3.iter().all(|raw| finite_e4m3(*raw)) {
        return Err(Error::InvalidTfq5Tables);
    }
    Ok(PwV5TablesInfo {
        header: h,
        lut_fp16,
        lut_e4m3,
    })
}

/// Validate a TFP5 v5 dense shard: header, section alignments and bounds,
/// tensor metadata and per-tensor XXH64 (tfq5_format.zig:257
/// validateTfp5Shard).
///
/// # Errors
/// The named refusal: a bad header or section layout
/// ([`Error::InvalidTfq5Shard`]), geometry ([`Error::InvalidTfq5Geometry`]),
/// rate, a word-count disagreement, an overflow, or
/// [`Error::Tfq5ChecksumMismatch`] for a tensor whose words do not hash to
/// its record.
pub fn validate_tfp5_shard(bytes: &[u8]) -> Result<Tfp5Shard<'_>, Error> {
    if bytes.len() < 64 {
        return Err(Error::InvalidTfq5Shard);
    }
    let h = Tfp5Header::read(bytes).ok_or(Error::InvalidTfq5Shard)?;
    if h.magic != MAGIC_TFP5 || h.version != FORMAT_VERSION {
        return Err(Error::InvalidTfq5Shard);
    }
    let align = ALIGN_16K as u64;
    if h.off_scales % align != 0 || h.off_su_sv % align != 0 || h.off_weights % align != 0 {
        return Err(Error::InvalidTfq5Shard);
    }

    let meta_bytes = u64::from(h.num_tensors)
        .checked_mul(128)
        .ok_or(Error::Tfq5Overflow)?;
    let meta_end = h
        .off_meta
        .checked_add(meta_bytes)
        .ok_or(Error::Tfq5Overflow)?;
    let sc_bytes = h
        .total_scale_halfs
        .checked_mul(2)
        .ok_or(Error::Tfq5Overflow)?;
    let sc_end = h
        .off_scales
        .checked_add(sc_bytes)
        .ok_or(Error::Tfq5Overflow)?;
    let w_bytes = h
        .total_weight_words
        .checked_mul(4)
        .ok_or(Error::Tfq5Overflow)?;
    let w_end = h
        .off_weights
        .checked_add(w_bytes)
        .ok_or(Error::Tfq5Overflow)?;
    if h.off_meta < 64 || meta_end > h.off_scales {
        return Err(Error::InvalidTfq5Shard);
    }
    if sc_end > h.off_su_sv || h.off_su_sv > h.off_weights || w_end > bytes.len() as u64 {
        return Err(Error::InvalidTfq5Shard);
    }
    let su_sv_bytes = h.off_weights - h.off_su_sv;
    if su_sv_bytes % 2 != 0 {
        return Err(Error::InvalidTfq5Shard);
    }
    let su_sv_cap = su_sv_bytes / 2;

    let span = |start: u64, end: u64| -> Result<&[u8], Error> {
        let s = usize::try_from(start).map_err(|_| Error::InvalidTfq5Shard)?;
        let e = usize::try_from(end).map_err(|_| Error::InvalidTfq5Shard)?;
        bytes.get(s..e).ok_or(Error::InvalidTfq5Shard)
    };
    let raw_meta = span(h.off_meta, meta_end)?;
    let metas: Vec<Tfp5TensorMeta> = raw_meta
        .chunks_exact(128)
        .map(|chunk| Tfp5TensorMeta::read(chunk).ok_or(Error::InvalidTfq5Shard))
        .collect::<Result<_, _>>()?;
    let scales = span(h.off_scales, sc_end)?;
    let su_sv = span(h.off_su_sv, h.off_weights)?;
    let weights = span(h.off_weights, w_end)?;

    let susv_end = crate::tfq5_mixed::susv_used_end(h.off_su_sv, &metas)?;
    for m in &metas {
        if m.name_slice().is_empty() {
            return Err(Error::InvalidTfq5Shard);
        }
        if m.r == 0 || m.c == 0 || m.r % 128 != 0 || m.c % 128 != 0 {
            return Err(Error::InvalidTfq5Geometry);
        }
        if m.orig_r > m.r || m.orig_c > m.c {
            return Err(Error::InvalidTfq5Geometry);
        }
        if m.is_mixed() {
            if m.rate_x2 != 0 {
                return Err(Error::InvalidTfq5Rate);
            }
            crate::tfq5_mixed::check_block_meta_non_overlap(
                h, m, meta_end, sc_end, susv_end, w_end,
            )?;
            crate::tfq5_mixed::validate_rowblk_meta(
                bytes,
                m.block_meta_off,
                m.r,
                m.c,
                m.word_count,
            )?;
        } else {
            if m.block_meta_off != 0 {
                return Err(Error::InvalidTfq5Shard);
            }
            if m.word_count != tensor_u32_words(m.r, m.c, m.rate_x2)? {
                return Err(Error::InvalidTfq5Shard);
            }
        }
        let es = mat_scales(m.r, m.c);
        let w_last = m
            .word_off
            .checked_add(m.word_count)
            .ok_or(Error::Tfq5Overflow)?;
        let s_last = u64::from(m.sc_off)
            .checked_add(es)
            .ok_or(Error::Tfq5Overflow)?;
        if w_last > h.total_weight_words || s_last > h.total_scale_halfs {
            return Err(Error::InvalidTfq5Shard);
        }
        if m.has_su() {
            if m.su_off == NO_VEC {
                return Err(Error::InvalidTfq5Shard);
            }
            let end = u64::from(m.su_off)
                .checked_add(u64::from(m.c))
                .ok_or(Error::Tfq5Overflow)?;
            if end > su_sv_cap {
                return Err(Error::InvalidTfq5Shard);
            }
        } else if m.su_off != NO_VEC {
            return Err(Error::InvalidTfq5Shard);
        }
        if m.has_sv() {
            if m.sv_off == NO_VEC {
                return Err(Error::InvalidTfq5Shard);
            }
            let end = u64::from(m.sv_off)
                .checked_add(u64::from(m.r))
                .ok_or(Error::Tfq5Overflow)?;
            if end > su_sv_cap {
                return Err(Error::InvalidTfq5Shard);
            }
        } else if m.sv_off != NO_VEC {
            return Err(Error::InvalidTfq5Shard);
        }

        let wb_off = usize::try_from(m.word_off.checked_mul(4).ok_or(Error::Tfq5Overflow)?)
            .map_err(|_| Error::InvalidTfq5Shard)?;
        let wb_len = usize::try_from(m.word_count.checked_mul(4).ok_or(Error::Tfq5Overflow)?)
            .map_err(|_| Error::InvalidTfq5Shard)?;
        let wb_end = wb_off.checked_add(wb_len).ok_or(Error::Tfq5Overflow)?;
        let words = weights
            .get(wb_off..wb_end)
            .ok_or(Error::InvalidTfq5Shard)?;
        if crate::xxhash64::hash(0, words) != m.weight_xxh64 {
            return Err(Error::Tfq5ChecksumMismatch);
        }
    }
    crate::tfq5_mixed::check_block_meta_tables_disjoint(&metas)?;
    Ok(Tfp5Shard {
        bytes,
        header: h,
        metas,
        scales,
        su_sv,
        weights,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The canonical table is 16 KiB, hashes to the frozen values, validates,
    /// and its LUT is sign-symmetric (tfq5_format_test.zig:6).
    #[test]
    fn the_canonical_pwv5_table_builds_and_validates() {
        let pw = build_canonical_pwv5();
        assert_eq!(pw.len(), ALIGN_16K);
        assert_eq!(crate::xxhash64::hash(0, &pw), CANONICAL_PWV5_XXH64);
        let header = PwV5Header::read(&pw).unwrap();
        assert_eq!(header.payload_xxh64, CANONICAL_PAYLOAD_XXH64);
        assert_eq!(
            crate::xxhash64::hash(0, &pw[LUT_FP16_OFFSET..][..LUT_FP16_BYTES]),
            0xd4cd_964a_0c5f_e993
        );
        assert_eq!(
            crate::xxhash64::hash(0, &pw[LUT_E4M3_OFFSET..][..LUT_E4M3_BYTES]),
            0xf858_17b5_91d5_9aa9
        );

        let info = validate_pwv5_tables(&pw).unwrap();
        assert_eq!(info.header.lut_size, LUT_SIZE);
        assert_eq!(info.header.mul_const, MUL_CONST);
        assert_eq!(info.header.seed_init, SEED_INIT);
        assert_eq!(info.header.lut_shift, LUT_SHIFT);
        for i in 0..1024 {
            assert_eq!(info.lut_fp16[i], info.lut_fp16[2047 - i] ^ 0x8000);
        }
    }

    /// Corruption is refused by name: a short buffer, a bad magic, an edited
    /// LUT, a non-finite entry with a matching checksum (tfq5_format_test.zig
    /// :181's table half).
    #[test]
    fn the_pwv5_validator_refuses_corruption() {
        let mut pw = build_canonical_pwv5();
        assert_eq!(
            validate_pwv5_tables(&pw[..100]).err(),
            Some(Error::InvalidTfq5Tables)
        );
        let magic = u32_at(&pw, 0).unwrap();
        put_u32(&mut pw, 0, 0xDEAD_BEEF);
        assert_eq!(
            validate_pwv5_tables(&pw).err(),
            Some(Error::InvalidTfq5Tables)
        );
        put_u32(&mut pw, 0, magic);

        pw[LUT_FP16_OFFSET] ^= 1;
        assert_eq!(
            validate_pwv5_tables(&pw).err(),
            Some(Error::Tfq5ChecksumMismatch)
        );
        pw = build_canonical_pwv5();

        pw[LUT_FP16_OFFSET..][..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        let payload = crate::xxhash64::hash(0, &pw[LUT_FP16_OFFSET..][..PAYLOAD_BYTES]);
        put_u64(&mut pw, 32, payload);
        assert_eq!(
            validate_pwv5_tables(&pw).err(),
            Some(Error::InvalidTfq5Tables)
        );
    }

    /// The records keep the wire sizes and the rate arithmetic its table
    /// (tfq5_format.zig:105's assertions, the rates).
    #[test]
    fn the_records_keep_the_wire_layout_and_rate_arithmetic() {
        let h = Tfp5Header::read(&[0u8; 64]).unwrap();
        assert_eq!(h, Tfp5Header::default());
        let meta = Tfp5TensorMeta::read(&[0u8; 128]).unwrap();
        assert_eq!(meta.name_slice(), b"");
        assert_eq!((meta.orig_r(), meta.orig_c()), (0, 0));
        assert!(!meta.has_su() && !meta.has_sv() && !meta.is_mixed());

        assert_eq!(align_up16k(0), 0);
        assert_eq!(align_up16k(1), ALIGN_16K as u64);
        assert_eq!(align_up16k(ALIGN_16K as u64), ALIGN_16K as u64);
        for rate in 3..=10u32 {
            assert!(valid_rate_x2(rate));
            let rp = rate_params(rate).unwrap();
            assert_eq!(rp.k_even + rp.k_odd, rate);
            assert_eq!(rp.tile_words, 4 * rate);
            assert_eq!(rp.block128_words, 64 * rp.tile_words);
        }
        assert_eq!(rate_params(2), Err(Error::InvalidTfq5Rate));
        assert_eq!(rate_params(11), Err(Error::InvalidTfq5Rate));
        assert_eq!(mat_scales(384, 256), 6);
        assert_eq!(tensor_u32_words(128, 128, 6), Ok(1536));
        assert_eq!(tensor_u32_words(129, 128, 6), Err(Error::InvalidTfq5Geometry));
        assert_eq!(optimal_cb_scale(6), 1.00);
        assert_eq!(optimal_cb_scale(7), 1.02);
        assert_eq!(optimal_cb_scale(8), 1.03);
        assert_eq!(optimal_cb_scale(9), 1.05);
    }

    /// One metadata record onto the wire at `off`.
    fn write_meta(buf: &mut [u8], off: usize, m: &Tfp5TensorMeta) {
        buf[off..off + 56].copy_from_slice(&m.name);
        for (i, v) in [
            m.r,
            m.c,
            m.orig_r,
            m.orig_c,
            m.rate_x2,
            m.flags,
            m.sc_off,
            m.su_off,
            m.sv_off,
            m.snr_db.to_bits(),
        ]
        .into_iter()
        .enumerate()
        {
            put_u32(buf, off + 56 + 4 * i, v);
        }
        for (i, v) in [m.word_off, m.word_count, m.weight_xxh64, m.block_meta_off]
            .into_iter()
            .enumerate()
        {
            put_u64(buf, off + 96 + 8 * i, v);
        }
    }

    /// A one-tensor shard at rate 6: 128x128 words, one scale, su and sv,
    /// everything at its aligned offset (the shape of upstream's
    /// `buildSyntheticTfp5`, with a local word pattern instead of the frozen
    /// block vector).
    fn synthetic_tfp5() -> Vec<u8> {
        let word_count = tensor_u32_words(128, 128, 6).unwrap();
        let off_meta = 64u64;
        let off_scales = ALIGN_16K as u64;
        let off_su_sv = ALIGN_16K as u64 * 2;
        let off_weights = ALIGN_16K as u64 * 3;
        let total = usize::try_from(off_weights + word_count * 4).unwrap();
        let mut buf = vec![0u8; total];
        put_u32(&mut buf, 0, MAGIC_TFP5);
        put_u32(&mut buf, 4, FORMAT_VERSION);
        put_u32(&mut buf, 8, 1);
        put_u64(&mut buf, 16, off_meta);
        put_u64(&mut buf, 24, off_scales);
        put_u64(&mut buf, 32, off_su_sv);
        put_u64(&mut buf, 40, off_weights);
        put_u64(&mut buf, 48, 1);
        put_u64(&mut buf, 56, word_count);
        let weights: Vec<u8> = (0..word_count as u32)
            .flat_map(|i| i.wrapping_mul(2_654_435_761).to_le_bytes())
            .collect();
        let mut name = [0u8; 56];
        let text = b"layers.0.mlp.down_proj";
        name[..text.len()].copy_from_slice(text);
        let m = Tfp5TensorMeta {
            name,
            r: 128,
            c: 128,
            orig_r: 128,
            orig_c: 128,
            rate_x2: 6,
            flags: FLAG_HAS_SU | FLAG_HAS_SV,
            sc_off: 0,
            su_off: 0,
            sv_off: 128,
            snr_db: 21.5,
            word_off: 0,
            word_count,
            weight_xxh64: crate::xxhash64::hash(0, &weights),
            block_meta_off: 0,
        };
        write_meta(&mut buf, off_meta as usize, &m);
        buf[off_scales as usize..][..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        for i in 0..128 {
            buf[off_su_sv as usize + i * 2..][..2].copy_from_slice(&0x3C00u16.to_le_bytes());
            buf[off_su_sv as usize + 256 + i * 2..][..2]
                .copy_from_slice(&0x3C00u16.to_le_bytes());
        }
        buf[off_weights as usize..][..weights.len()].copy_from_slice(&weights);
        buf
    }

    /// The shard validator accepts a well-formed shard and refuses each
    /// corruption by name (tfq5_format_test.zig:181).
    #[test]
    fn the_tfp5_validator_refuses_corruption() {
        let base = synthetic_tfp5();
        let shard = validate_tfp5_shard(&base).unwrap();
        assert_eq!(shard.header().num_tensors, 1);
        let found = shard.find(b"layers.0.mlp.down_proj").unwrap();
        assert_eq!(found.rate_x2, 6);
        assert_eq!(found.name_slice(), b"layers.0.mlp.down_proj");
        assert!(shard.tensor_su(found).unwrap().is_some());
        assert!(shard.tensor_sv(found).unwrap().is_some());
        assert_eq!(shard.tensor_words(found).unwrap().len(), 1536 * 4);
        assert_eq!(shard.tensor_scales(found).unwrap().len(), 2);
        assert_eq!(shard.tensor_su(found).unwrap().unwrap().len(), 128 * 2);

        let mut bad = base.clone();
        bad[0] ^= 1;
        assert_eq!(
            validate_tfp5_shard(&bad).err(),
            Some(Error::InvalidTfq5Shard)
        );

        bad = base.clone();
        let meta = 64;
        put_u32(&mut bad, meta + 72, 2);
        assert_eq!(validate_tfp5_shard(&bad).err(), Some(Error::InvalidTfq5Rate));
        put_u32(&mut bad, meta + 72, 11);
        assert_eq!(validate_tfp5_shard(&bad).err(), Some(Error::InvalidTfq5Rate));
        put_u32(&mut bad, meta + 72, 6);

        put_u32(&mut bad, meta + 56, 100);
        assert_eq!(
            validate_tfp5_shard(&bad).err(),
            Some(Error::InvalidTfq5Geometry)
        );
        put_u32(&mut bad, meta + 56, 128);

        put_u32(&mut bad, meta + 84, NO_VEC);
        assert_eq!(
            validate_tfp5_shard(&bad).err(),
            Some(Error::InvalidTfq5Shard)
        );
        put_u32(&mut bad, meta + 84, 0);

        bad[3 * ALIGN_16K] ^= 0x80;
        assert_eq!(
            validate_tfp5_shard(&bad).err(),
            Some(Error::Tfq5ChecksumMismatch)
        );
    }

    /// Two mixed-rate tensors over one buffer, B's table at `b_table` with
    /// `b_rows` row blocks (tfq5_format_test.zig:366 twoMixed).
    fn two_mixed(b_rows: u32, b_table: u64) -> Vec<u8> {
        use crate::tfq5_mixed::pack_rowblk_meta;
        let rates = [3u8, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5, 6, 7, 8, 9, 10];
        let a_table = pack_rowblk_meta(&rates, 128).unwrap();
        let b_rates = &rates[..b_rows as usize / 128];
        let own_b = pack_rowblk_meta(b_rates, 128).unwrap();
        let last = |t: &[u8]| u64::from_le_bytes(t[t.len() - 8..].try_into().unwrap());
        let a_words = last(&a_table);
        let b_words = last(&own_b);
        let off_weights = 2 * ALIGN_16K as u64;
        let total = usize::try_from(align_up16k(off_weights + 2 * a_words * 4)).unwrap();
        let mut buf = vec![0u8; total];
        put_u32(&mut buf, 0, MAGIC_TFP5);
        put_u32(&mut buf, 4, FORMAT_VERSION);
        put_u32(&mut buf, 8, 2);
        put_u64(&mut buf, 16, 64);
        put_u64(&mut buf, 24, ALIGN_16K as u64);
        put_u64(&mut buf, 32, off_weights);
        put_u64(&mut buf, 40, off_weights);
        put_u64(&mut buf, 48, 32);
        put_u64(&mut buf, 56, 2 * a_words);
        let a_off = 64 + 2 * 128u64;
        buf[a_off as usize..][..a_table.len()].copy_from_slice(&a_table);
        if b_table >= a_off + a_table.len() as u64 {
            buf[b_table as usize..][..own_b.len()].copy_from_slice(&own_b);
        }
        for (i, (r, table, words)) in [(2048u32, a_off, a_words), (b_rows, b_table, b_words)]
            .into_iter()
            .enumerate()
        {
            let mut m = Tfp5TensorMeta {
                r,
                c: 128,
                flags: FLAG_PER_ROWBLK_RATE,
                su_off: NO_VEC,
                sv_off: NO_VEC,
                sc_off: 16 * i as u32,
                word_off: a_words * i as u64,
                word_count: words,
                block_meta_off: table,
                ..Tfp5TensorMeta::default()
            };
            m.name[0] = b'a' + i as u8;
            let start = (off_weights + 4 * a_words * i as u64) as usize;
            m.weight_xxh64 = crate::xxhash64::hash(0, &buf[start..][..(4 * words) as usize]);
            write_meta(&mut buf, 64 + 128 * i, &m);
        }
        buf
    }

    /// Two mixed tables may not partly share bytes, but one exact copy is a
    /// dedup (tfq5_format_test.zig:402).
    #[test]
    fn mixed_tables_may_not_partly_share_but_an_exact_copy_stays() {
        let a_off = 64 + 2 * 128u64;
        validate_tfp5_shard(&two_mixed(1024, 1024)).unwrap();
        validate_tfp5_shard(&two_mixed(2048, a_off)).unwrap();
        let inside = two_mixed(1024, a_off + 8);
        crate::tfq5_mixed::validate_rowblk_meta(&inside, a_off + 8, 1024, 128, 256 * 52).unwrap();
        assert_eq!(
            validate_tfp5_shard(&inside).err(),
            Some(Error::Tfq5SharedTable)
        );
    }
}

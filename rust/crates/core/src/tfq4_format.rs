//! TFQ4 (`PWV4` v4 + `TFP4` v4, 2.001/2.251 bpw 8D E8P) on-disk records,
//! validators, and reference decoder.
//!
//! Port of `zig/src/core/tfq4_format.zig` (477 lines). The packed `extern`
//! records are read field by field, little-endian, into plain Rust structs.

use crate::xxhash64;

/// "PWV4": `pw_v4_e8p_tables.bin`.
///
/// Upstream: `tfq4_format.zig:4  pub const magic_tables`.
pub const MAGIC_TABLES: u32 = 0x3456_5750;
/// "TFP4": `*.tffp4` dense shards.
///
/// Upstream: `tfq4_format.zig:5  pub const magic_tfp4`.
pub const MAGIC_TFP4: u32 = 0x3450_4654;
/// Upstream: `tfq4_format.zig:6  pub const format_version`.
pub const FORMAT_VERSION: u32 = 4;
/// Upstream: `tfq4_format.zig:7  pub const dim`.
pub const DIM: u32 = 8;
/// Upstream: `tfq4_format.zig:8  pub const section_align`.
pub const SECTION_ALIGN: usize = 16384;
/// Upstream: `tfq4_format.zig:9  pub const lut_offset`.
pub const LUT_OFFSET: usize = 64;
/// Upstream: `tfq4_format.zig:10  pub const flag_xxh64_present`.
pub const FLAG_XXH64_PRESENT: u32 = 1;

/// Upstream: `tfq4_format.zig:12  pub const table_kind_legacy_trained`.
pub const TABLE_KIND_LEGACY_TRAINED: u32 = 0;
/// Upstream: `tfq4_format.zig:13  pub const table_kind_trained`.
pub const TABLE_KIND_TRAINED: u32 = 1;
/// Upstream: `tfq4_format.zig:14  pub const table_kind_true_e8p`.
pub const TABLE_KIND_TRUE_E8P: u32 = 2;
/// Upstream: `tfq4_format.zig:15  pub const table_kind_true_e8p1024`.
pub const TABLE_KIND_TRUE_E8P1024: u32 = 3;
/// Upstream: `tfq4_format.zig:16  pub const table_kind_max`.
pub const TABLE_KIND_MAX: u32 = 3;

/// Upstream: `tfq4_format.zig:18  pub const k_codes_256`.
pub const K_CODES_256: u32 = 256;
/// Upstream: `tfq4_format.zig:19  pub const k_codes_1024`.
pub const K_CODES_1024: u32 = 1024;
/// Upstream: `tfq4_format.zig:20  pub const lut_256_bytes`.
pub const LUT_256_BYTES: usize = 256 * 8 * 2;
/// Upstream: `tfq4_format.zig:21  pub const lut_1024_bytes`.
pub const LUT_1024_BYTES: usize = 1024 * 8 * 2;
/// Upstream: `tfq4_format.zig:22  pub const tables_256_bytes`.
pub const TABLES_256_BYTES: usize = 16384;
/// Upstream: `tfq4_format.zig:23  pub const tables_1024_bytes`.
pub const TABLES_1024_BYTES: usize = 32768;

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"))
}

fn f32_at(bytes: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}

fn put_u32(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn put_f32(out: &mut [u8], at: usize, value: f32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// The `PWV4` table file header.
///
/// Upstream: `tfq4_format.zig:25  pub const PwV4Header`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PwV4Header {
    pub magic: u32,
    pub version: u32,
    pub k_codes: u32,
    pub dim: u32,
    pub table_kind: u32,
    pub pad0: [u32; 11],
}

impl PwV4Header {
    pub const BYTES: usize = 64;

    /// Reads the record from its little-endian bytes.
    pub fn from_le_bytes(bytes: &[u8]) -> PwV4Header {
        let mut pad0 = [0u32; 11];
        for (i, p) in pad0.iter_mut().enumerate() {
            *p = u32_at(bytes, 20 + i * 4);
        }
        PwV4Header {
            magic: u32_at(bytes, 0),
            version: u32_at(bytes, 4),
            k_codes: u32_at(bytes, 8),
            dim: u32_at(bytes, 12),
            table_kind: u32_at(bytes, 16),
            pad0,
        }
    }

    /// Writes the record as little-endian bytes.
    pub fn to_le_bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        put_u32(&mut out, 0, self.magic);
        put_u32(&mut out, 4, self.version);
        put_u32(&mut out, 8, self.k_codes);
        put_u32(&mut out, 12, self.dim);
        put_u32(&mut out, 16, self.table_kind);
        for (i, p) in self.pad0.iter().enumerate() {
            put_u32(&mut out, 20 + i * 4, *p);
        }
        out
    }
}

/// The `TFP4` shard header.
///
/// Upstream: `tfq4_format.zig:34  pub const Tfp4Header`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tfp4Header {
    pub magic: u32,
    pub version: u32,
    pub num_tensors: u32,
    pub pad0: u32,
    pub off_meta: u64,
    pub off_scales: u64,
    pub off_weights: u64,
    pub total_scale_halfs: u64,
    pub total_weight_words: u64,
    pub pad1: u64,
}

impl Tfp4Header {
    pub const BYTES: usize = 64;

    /// Reads the record from its little-endian bytes.
    pub fn from_le_bytes(bytes: &[u8]) -> Tfp4Header {
        Tfp4Header {
            magic: u32_at(bytes, 0),
            version: u32_at(bytes, 4),
            num_tensors: u32_at(bytes, 8),
            pad0: u32_at(bytes, 12),
            off_meta: u64_at(bytes, 16),
            off_scales: u64_at(bytes, 24),
            off_weights: u64_at(bytes, 32),
            total_scale_halfs: u64_at(bytes, 40),
            total_weight_words: u64_at(bytes, 48),
            pad1: u64_at(bytes, 56),
        }
    }

    /// Writes the record as little-endian bytes.
    pub fn to_le_bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        put_u32(&mut out, 0, self.magic);
        put_u32(&mut out, 4, self.version);
        put_u32(&mut out, 8, self.num_tensors);
        put_u32(&mut out, 12, self.pad0);
        put_u64(&mut out, 16, self.off_meta);
        put_u64(&mut out, 24, self.off_scales);
        put_u64(&mut out, 32, self.off_weights);
        put_u64(&mut out, 40, self.total_scale_halfs);
        put_u64(&mut out, 48, self.total_weight_words);
        put_u64(&mut out, 56, self.pad1);
        out
    }
}

/// One tensor's record in a `TFP4` shard.
///
/// Upstream: `tfq4_format.zig:47  pub const Tfp4TensorMeta`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tfp4TensorMeta {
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

impl Default for Tfp4TensorMeta {
    fn default() -> Tfp4TensorMeta {
        Tfp4TensorMeta {
            name: [0; 80],
            r: 0,
            c: 0,
            b_bits: 0,
            sc_off: 0,
            word_off: 0,
            word_count: 0,
            snr_db: 0.0,
            pad: [0; 3],
        }
    }
}

impl Tfp4TensorMeta {
    pub const BYTES: usize = 128;

    /// Reads the record from its little-endian bytes.
    pub fn from_le_bytes(bytes: &[u8]) -> Tfp4TensorMeta {
        let mut name = [0u8; 80];
        name.copy_from_slice(&bytes[..80]);
        let mut pad = [0u32; 3];
        for (i, p) in pad.iter_mut().enumerate() {
            *p = u32_at(bytes, 116 + i * 4);
        }
        Tfp4TensorMeta {
            name,
            r: u32_at(bytes, 80),
            c: u32_at(bytes, 84),
            b_bits: u32_at(bytes, 88),
            sc_off: u32_at(bytes, 92),
            word_off: u64_at(bytes, 96),
            word_count: u64_at(bytes, 104),
            snr_db: f32_at(bytes, 112),
            pad,
        }
    }

    /// Writes the record as little-endian bytes.
    pub fn to_le_bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[..80].copy_from_slice(&self.name);
        put_u32(&mut out, 80, self.r);
        put_u32(&mut out, 84, self.c);
        put_u32(&mut out, 88, self.b_bits);
        put_u32(&mut out, 92, self.sc_off);
        put_u64(&mut out, 96, self.word_off);
        put_u64(&mut out, 104, self.word_count);
        put_f32(&mut out, 112, self.snr_db);
        for (i, p) in self.pad.iter().enumerate() {
            put_u32(&mut out, 116 + i * 4, *p);
        }
        out
    }

    /// The NUL-terminated name.
    ///
    /// Upstream: `tfq4_format.zig:58  pub fn nameSlice`.
    pub fn name_slice(&self) -> &[u8] {
        let end = self.name.iter().position(|&c| c == 0).unwrap_or(80);
        &self.name[..end]
    }

    /// The original row count when the padding records one.
    ///
    /// Upstream: `tfq4_format.zig:63  pub fn origR`.
    pub fn orig_r(&self) -> u32 {
        if self.pad[0] != 0 {
            self.pad[0]
        } else {
            self.r
        }
    }

    /// The original column count when the padding records one.
    ///
    /// Upstream: `tfq4_format.zig:67  pub fn origC`.
    pub fn orig_c(&self) -> u32 {
        if self.pad[1] != 0 {
            self.pad[1]
        } else {
            self.c
        }
    }

    /// The record's flag word.
    ///
    /// Upstream: `tfq4_format.zig:71  pub fn flags`.
    pub fn flags(&self) -> u32 {
        self.pad[2]
    }
}

const _: () = assert!(std::mem::size_of::<PwV4Header>() == 64);
const _: () = assert!(std::mem::size_of::<Tfp4Header>() == 64);
const _: () = assert!(std::mem::size_of::<Tfp4TensorMeta>() == 128);

/// Why a TFQ4 record refused.
///
/// Upstream: `tfq4_format.zig:82  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidTfq4Tables,
    InvalidTfq4Shard,
    InvalidTfq4Bits,
    InvalidTfq4Geometry,
    Tfq4ChecksumMismatch,
    Tfq4Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidTfq4Tables => "invalid TFQ4 tables",
            Error::InvalidTfq4Shard => "invalid TFQ4 shard",
            Error::InvalidTfq4Bits => "invalid TFQ4 bits",
            Error::InvalidTfq4Geometry => "invalid TFQ4 geometry",
            Error::Tfq4ChecksumMismatch => "TFQ4 checksum mismatch",
            Error::Tfq4Overflow => "TFQ4 size overflow",
        })
    }
}

impl std::error::Error for Error {}

/// What a validated `PWV4` table file holds.
///
/// Upstream: `tfq4_format.zig:91  pub const PwV4TablesInfo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PwV4TablesInfo {
    pub header: PwV4Header,
    pub k_codes: u32,
    pub table_kind: u32,
    pub lut_bytes: usize,
    pub file_bytes: usize,
}

/// A validated `TFP4` shard.
///
/// Upstream: `tfq4_format.zig:99  pub const Tfp4Shard`.
#[derive(Clone, Debug, PartialEq)]
pub struct Tfp4Shard {
    pub header: Tfp4Header,
    pub metas: Vec<Tfp4TensorMeta>,
    pub needs_e8p1024: bool,
}

/// Upstream: `tfq4_format.zig:105  pub fn isTfq4Bits`.
pub fn is_tfq4_bits(bits: u32) -> bool {
    bits == 2 || bits == 225
}

/// Upstream: `tfq4_format.zig:109  pub fn isValidHybridBits`.
pub fn is_valid_hybrid_bits(bits: u32) -> bool {
    bits == 2 || bits == 225 || bits == 3 || bits == 4 || bits == 5
}

/// Whether a `PWV4` table of `table_kind` can decode `b_bits`
/// (`table_kind=3` decodes both `2` and `225`).
///
/// Upstream: `tfq4_format.zig:114  pub fn tableKindSupportsBits`.
pub fn table_kind_supports_bits(table_kind: u32, b_bits: u32) -> bool {
    if b_bits == 2 {
        return table_kind <= TABLE_KIND_MAX;
    }
    if b_bits == 225 {
        return table_kind == TABLE_KIND_TRUE_E8P1024;
    }
    false
}

/// Packed `u32` weight word count for a TFQ4 `[r, c]` matrix (`b_bits == 2`
/// or `225`).
///
/// Upstream: `tfq4_format.zig:121  pub fn tfq4MatWords`.
pub fn tfq4_mat_words(r: u32, c: u32, b_bits: u32) -> Result<u64, Error> {
    if r == 0 || c == 0 || r % 128 != 0 || c % 128 != 0 {
        return Err(Error::InvalidTfq4Geometry);
    }
    match b_bits {
        2 => Ok(u64::from(r) * u64::from(c / 16)),
        225 => Ok(u64::from(r) * u64::from(c / 128) * 9),
        _ => Err(Error::InvalidTfq4Bits),
    }
}

/// Packed `u32` weight word count for a hybrid `TFPW` `[r, c]` matrix
/// (`b_bits in {2, 225, 3, 4, 5}`).
///
/// Upstream: `tfq4_format.zig:131  pub fn hybridMatWords`.
pub fn hybrid_mat_words(r: u32, c: u32, b_bits: u32) -> Result<u64, Error> {
    if r == 0 || c == 0 || r % 128 != 0 || c % 128 != 0 {
        return Err(Error::InvalidTfq4Geometry);
    }
    match b_bits {
        2 => Ok(u64::from(r) * u64::from(c / 16)),
        225 => Ok(u64::from(r) * u64::from(c / 128) * 9),
        3..=5 => Ok(u64::from(r / 16) * u64::from(c / 128) * u64::from(b_bits * 2) * 32),
        _ => Err(Error::InvalidTfq4Bits),
    }
}

/// The scale half count of an `[r, c]` matrix.
///
/// Upstream: `tfq4_format.zig:141  pub fn matScales`.
pub fn mat_scales(r: u32, c: u32) -> u64 {
    u64::from(r / 128) * u64::from(c / 128)
}

/// IEEE half to f32, exact (Rust's f16 is unstable).
pub(crate) fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let man = f32::from(bits & 0x3ff);
    if exp == 0 {
        sign * man * 2f32.powi(-24)
    } else if exp == 31 {
        if man == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15)
    }
}

/// Whether a half is finite.
///
/// Upstream: `tfq4_format.zig:145  fn finiteHalf`.
fn finite_half(bits: u16) -> bool {
    bits & 0x7c00 != 0x7c00
}

/// The f16 bits of `m + 0.5` for a ternary digit, the only LUT values;
/// each is exact in f16.
fn half_of_ternary(m: u8) -> u16 {
    match m {
        0 => 0x3800, // 0.5
        1 => 0x3e00, // 1.5
        2 => 0x4100, // 2.5
        _ => unreachable!("a ternary digit"),
    }
}

/// Validates a `pw_v4_e8p_tables.bin` buffer (`table_kind = 0/1/2` at
/// 16 KiB, `table_kind = 3` at 32 KiB).
///
/// Upstream: `tfq4_format.zig:150  pub fn validatePwV4Tables`.
pub fn validate_pw_v4_tables(bytes: &[u8]) -> Result<PwV4TablesInfo, Error> {
    if bytes.len() < PwV4Header::BYTES {
        return Err(Error::InvalidTfq4Tables);
    }
    let h = PwV4Header::from_le_bytes(&bytes[..PwV4Header::BYTES]);
    if h.magic != MAGIC_TABLES || h.version != FORMAT_VERSION || h.dim != DIM {
        return Err(Error::InvalidTfq4Tables);
    }
    if h.table_kind > TABLE_KIND_MAX {
        return Err(Error::InvalidTfq4Tables);
    }
    let big = h.table_kind == TABLE_KIND_TRUE_E8P1024;
    let expect_k = if big { K_CODES_1024 } else { K_CODES_256 };
    let expect_lut = if big { LUT_1024_BYTES } else { LUT_256_BYTES };
    let expect_file = if big {
        TABLES_1024_BYTES
    } else {
        TABLES_256_BYTES
    };
    if h.k_codes != expect_k || bytes.len() != expect_file {
        return Err(Error::InvalidTfq4Tables);
    }
    let is_true_e8p =
        h.table_kind == TABLE_KIND_TRUE_E8P || h.table_kind == TABLE_KIND_TRUE_E8P1024;
    let mut at = LUT_OFFSET;
    let end = LUT_OFFSET + expect_lut;
    while at < end {
        let raw = u16::from_le_bytes(bytes[at..at + 2].try_into().expect("two bytes"));
        if !finite_half(raw) {
            return Err(Error::InvalidTfq4Tables);
        }
        let value = half_to_f32(raw);
        if value < 0.0 {
            return Err(Error::InvalidTfq4Tables);
        }
        if is_true_e8p {
            if value < 0.5 {
                return Err(Error::InvalidTfq4Tables);
            }
            let two_v = value * 2.0;
            let rounded = two_v.round();
            if (two_v - rounded).abs() > 1e-3 {
                return Err(Error::InvalidTfq4Tables);
            }
            let iv = rounded as u32;
            if iv & 1 == 0 {
                return Err(Error::InvalidTfq4Tables);
            }
        }
        at += 2;
    }
    Ok(PwV4TablesInfo {
        header: h,
        k_codes: expect_k,
        table_kind: h.table_kind,
        lut_bytes: expect_lut,
        file_bytes: expect_file,
    })
}

/// Validates a `TFP4` v4 dense shard header, section alignment/bounds,
/// optional XXH64 hash, and tensor records.
///
/// Upstream: `tfq4_format.zig:187  pub fn validateTfp4Shard`.
pub fn validate_tfp4_shard(bytes: &[u8]) -> Result<Tfp4Shard, Error> {
    if bytes.len() < Tfp4Header::BYTES {
        return Err(Error::InvalidTfq4Shard);
    }
    let h = Tfp4Header::from_le_bytes(&bytes[..Tfp4Header::BYTES]);
    if h.magic != MAGIC_TFP4 || h.version != FORMAT_VERSION {
        return Err(Error::InvalidTfq4Shard);
    }
    // As TFPW and nonmoe: with a tensor, neither section is empty.
    if h.num_tensors == 0 {
        return Err(Error::InvalidTfq4Shard);
    }
    if h.off_scales % SECTION_ALIGN as u64 != 0 || h.off_weights % SECTION_ALIGN as u64 != 0 {
        return Err(Error::InvalidTfq4Shard);
    }
    let meta_bytes = u64::from(h.num_tensors)
        .checked_mul(Tfp4TensorMeta::BYTES as u64)
        .ok_or(Error::Tfq4Overflow)?;
    let meta_end = h
        .off_meta
        .checked_add(meta_bytes)
        .ok_or(Error::Tfq4Overflow)?;
    let sc_bytes = h
        .total_scale_halfs
        .checked_mul(2)
        .ok_or(Error::Tfq4Overflow)?;
    let sc_end = h
        .off_scales
        .checked_add(sc_bytes)
        .ok_or(Error::Tfq4Overflow)?;
    let w_bytes = h
        .total_weight_words
        .checked_mul(4)
        .ok_or(Error::Tfq4Overflow)?;
    let w_end = h
        .off_weights
        .checked_add(w_bytes)
        .ok_or(Error::Tfq4Overflow)?;
    if h.off_meta < Tfp4Header::BYTES as u64
        || meta_end > h.off_scales
        || sc_end > h.off_weights
        || w_end > bytes.len() as u64
    {
        return Err(Error::InvalidTfq4Shard);
    }
    let raw_meta = &bytes[h.off_meta as usize..meta_end as usize];
    let metas: Vec<Tfp4TensorMeta> = raw_meta
        .chunks_exact(Tfp4TensorMeta::BYTES)
        .map(Tfp4TensorMeta::from_le_bytes)
        .collect();
    if h.pad0 & FLAG_XXH64_PRESENT != 0 {
        let mut hasher = xxhash64::Hasher::init(0);
        hasher.update(raw_meta);
        hasher.update(&bytes[h.off_scales as usize..sc_end as usize]);
        hasher.update(&bytes[h.off_weights as usize..w_end as usize]);
        if hasher.final_() != h.pad1 {
            return Err(Error::Tfq4ChecksumMismatch);
        }
    }
    let mut needs_e8p1024 = false;
    for m in &metas {
        if !is_tfq4_bits(m.b_bits) {
            return Err(Error::InvalidTfq4Bits);
        }
        if m.r == 0 || m.c == 0 || m.r % 128 != 0 || m.c % 128 != 0 {
            return Err(Error::InvalidTfq4Geometry);
        }
        if m.name_slice().is_empty() {
            return Err(Error::InvalidTfq4Shard);
        }
        let ew = tfq4_mat_words(m.r, m.c, m.b_bits)?;
        let es = mat_scales(m.r, m.c);
        let w_last = m
            .word_off
            .checked_add(m.word_count)
            .ok_or(Error::Tfq4Overflow)?;
        let s_last = u64::from(m.sc_off)
            .checked_add(es)
            .ok_or(Error::Tfq4Overflow)?;
        if m.word_count != ew || w_last > h.total_weight_words || s_last > h.total_scale_halfs {
            return Err(Error::InvalidTfq4Shard);
        }
        needs_e8p1024 = needs_e8p1024 || m.b_bits == 225;
    }
    Ok(Tfp4Shard {
        header: h,
        metas,
        needs_e8p1024,
    })
}

/// Normative 8D TFQ4 codeword decode (`b_bits == 2` or `225`,
/// `table_kind == 0/1/2/3`) into `out[0..8]`.
///
/// Upstream: `tfq4_format.zig:229  pub fn decodeCodeword`.
pub fn decode_codeword(
    low16: u16,
    hi2: u8,
    b_bits: u32,
    table_kind: u32,
    lut_f16: &[u16],
    out: &mut [f64; 8],
) {
    let abs_idx: usize = if b_bits == 225 {
        usize::from(low16 & 0xFF) | (usize::from(hi2) << 8)
    } else {
        usize::from(low16 & 0xFF)
    };
    let row = &lut_f16[abs_idx * 8..][..8];
    if table_kind == TABLE_KIND_LEGACY_TRAINED || table_kind == TABLE_KIND_TRAINED {
        let smask: u32 = u32::from(low16 >> 8);
        for (d, slot) in out.iter_mut().enumerate() {
            let value = f64::from(half_to_f32(row[d]));
            let sign = if (smask >> d) & 1 != 0 { -1.0 } else { 1.0 };
            *slot = value * sign;
        }
        return;
    }
    let s7: u32 = u32::from(low16 >> 8) & 0x7F;
    let coset: u32 = u32::from(low16 >> 15) & 1;
    let mut m_par: u32 = 0;
    for &code in row {
        m_par += half_to_f32(code).floor() as u32;
    }
    let s7_bit: u32 = (s7.count_ones() ^ (m_par & 1)) & 1;
    let smask: u32 = s7 | (s7_bit << 7);
    for (d, slot) in out.iter_mut().enumerate() {
        let value = f64::from(half_to_f32(row[d]));
        let sign = if (smask >> d) & 1 != 0 { -1.0 } else { 1.0 };
        let q = value * sign - 0.25;
        *slot = if coset != 0 { -q } else { q };
    }
}

/// Decodes one 128-column block of a TFQ4 row (`8` words for `b_bits=2`,
/// `9` words for `b_bits=225`) scaled by `sc`.
///
/// Upstream: `tfq4_format.zig:262  pub fn decodeRowBlock128`.
pub fn decode_row_block128(
    blk: &[u32],
    b_bits: u32,
    table_kind: u32,
    lut_f16: &[u16],
    sc: f64,
    out: &mut [f64; 128],
) {
    let hi_word = if b_bits == 225 { blk[8] } else { 0 };
    for j in 0..16 {
        let packed_w = blk[j >> 1];
        let low16: u16 = if j & 1 == 0 {
            (packed_w & 0xFFFF) as u16
        } else {
            (packed_w >> 16) as u16
        };
        let hi2 = if b_bits == 225 {
            ((hi_word >> (2 * j)) & 3) as u8
        } else {
            0
        };
        let mut q = [0f64; 8];
        decode_codeword(low16, hi2, b_bits, table_kind, lut_f16, &mut q);
        for d in 0..8 {
            out[j * 8 + d] = q[d] * sc;
        }
    }
}

/// Builds the deterministic `E8 + 1/4` LUT (`table_kind = 2` for 256,
/// `table_kind = 3` for 1024).
///
/// Upstream: `tfq4_format.zig:275  pub fn fillTrueE8pTables`.
pub fn fill_true_e8p_tables(buf: &mut [u8], table_kind: u32) -> Result<(), Error> {
    let k_codes: usize = match table_kind {
        TABLE_KIND_TRUE_E8P => K_CODES_256 as usize,
        TABLE_KIND_TRUE_E8P1024 => K_CODES_1024 as usize,
        _ => return Err(Error::InvalidTfq4Tables),
    };
    let need_bytes = if k_codes == K_CODES_1024 as usize {
        TABLES_1024_BYTES
    } else {
        TABLES_256_BYTES
    };
    if buf.len() != need_bytes {
        return Err(Error::InvalidTfq4Tables);
    }
    buf.fill(0);
    let hdr = PwV4Header {
        magic: MAGIC_TABLES,
        version: FORMAT_VERSION,
        k_codes: k_codes as u32,
        dim: DIM,
        table_kind,
        pad0: [0; 11],
    };
    buf[..PwV4Header::BYTES].copy_from_slice(&hdr.to_le_bytes());

    #[derive(Clone, Copy, Debug)]
    struct Cand {
        n2_x4: u32,
        max_m: u8,
        m: [u8; 8],
    }
    let mut cands: Vec<Cand> = Vec::with_capacity(6561);
    for code in 0..6561u32 {
        let mut tmp = code;
        let mut m = [0u8; 8];
        let mut n2: u32 = 0;
        let mut mx: u8 = 0;
        for d in (0..8).rev() {
            let md = (tmp % 3) as u8;
            tmp /= 3;
            m[d] = md;
            let v2: u32 = 2 * u32::from(md) + 1;
            n2 += v2 * v2;
            if md > mx {
                mx = md;
            }
        }
        cands.push(Cand {
            n2_x4: n2,
            max_m: mx,
            m,
        });
    }
    cands.sort_by(|a, b| {
        a.n2_x4
            .cmp(&b.n2_x4)
            .then(a.max_m.cmp(&b.max_m))
            .then(a.m.cmp(&b.m))
    });
    for (k, cand) in cands[..k_codes].iter().enumerate() {
        for (d, &m) in cand.m.iter().enumerate() {
            let bits = half_of_ternary(m);
            let at = LUT_OFFSET + (k * 8 + d) * 2;
            buf[at..at + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tfq4_format.zig:330  test "TFQ4 format: record layouts,
    /// magics, and word count formulas match spec"`.
    #[test]
    fn record_layouts_magics_and_word_formulas() {
        assert_eq!(MAGIC_TABLES.to_le_bytes(), *b"PWV4");
        assert_eq!(MAGIC_TFP4.to_le_bytes(), *b"TFP4");
        assert_eq!(std::mem::size_of::<PwV4Header>(), 64);
        assert_eq!(std::mem::offset_of!(PwV4Header, table_kind), 16);
        assert_eq!(std::mem::size_of::<Tfp4Header>(), 64);
        assert_eq!(std::mem::size_of::<Tfp4TensorMeta>(), 128);
        assert_eq!(tfq4_mat_words(128, 128, 2), Ok(1024));
        assert_eq!(tfq4_mat_words(128, 128, 225), Ok(1152));
        assert_eq!(hybrid_mat_words(128, 128, 3), Ok(1536));
        assert_eq!(hybrid_mat_words(128, 128, 4), Ok(2048));
        assert_eq!(hybrid_mat_words(128, 128, 5), Ok(2560));
        assert_eq!(tfq4_mat_words(128, 128, 3), Err(Error::InvalidTfq4Bits));
        assert_eq!(tfq4_mat_words(64, 128, 2), Err(Error::InvalidTfq4Geometry));
        assert!(table_kind_supports_bits(0, 2) && !table_kind_supports_bits(0, 225));
        assert!(table_kind_supports_bits(2, 2) && !table_kind_supports_bits(2, 225));
        assert!(table_kind_supports_bits(3, 2) && table_kind_supports_bits(3, 225));
    }

    /// Upstream: `tfq4_format.zig:350  test "TFQ4 format: PWV4 v4 validation
    /// covers table_kind 0..3 and rejects malformed tables"`.
    #[test]
    fn pwv4_validation_covers_table_kinds() {
        let mut tbl256 = [0u8; TABLES_256_BYTES];
        put_u32(&mut tbl256, 0, MAGIC_TABLES);
        put_u32(&mut tbl256, 4, FORMAT_VERSION);
        put_u32(&mut tbl256, 8, K_CODES_256);
        put_u32(&mut tbl256, 12, DIM);
        put_u32(&mut tbl256, 16, TABLE_KIND_LEGACY_TRAINED);
        let info0 = validate_pw_v4_tables(&tbl256).expect("a legacy table");
        assert_eq!(info0.k_codes, 256);
        assert_eq!(info0.table_kind, 0);

        put_u32(&mut tbl256, 16, TABLE_KIND_TRAINED);
        assert_eq!(
            validate_pw_v4_tables(&tbl256)
                .expect("a trained table")
                .table_kind,
            1
        );

        put_u32(&mut tbl256, 16, TABLE_KIND_TRUE_E8P);
        assert_eq!(
            validate_pw_v4_tables(&tbl256),
            Err(Error::InvalidTfq4Tables)
        );

        fill_true_e8p_tables(&mut tbl256, TABLE_KIND_TRUE_E8P).expect("filled");
        assert_eq!(
            validate_pw_v4_tables(&tbl256)
                .expect("a true e8p table")
                .table_kind,
            2
        );

        let mut tbl1024 = [0u8; TABLES_1024_BYTES];
        fill_true_e8p_tables(&mut tbl1024, TABLE_KIND_TRUE_E8P1024).expect("filled");
        let info3 = validate_pw_v4_tables(&tbl1024).expect("a true e8p1024 table");
        assert_eq!(info3.k_codes, 1024);
        assert_eq!(info3.table_kind, 3);
        assert_eq!(
            &tbl256[LUT_OFFSET..LUT_OFFSET + LUT_256_BYTES],
            &tbl1024[LUT_OFFSET..LUT_OFFSET + LUT_256_BYTES]
        );

        put_u32(&mut tbl1024, 16, 4);
        assert_eq!(
            validate_pw_v4_tables(&tbl1024),
            Err(Error::InvalidTfq4Tables)
        );
        fill_true_e8p_tables(&mut tbl1024, TABLE_KIND_TRUE_E8P1024).expect("filled");
        tbl1024[LUT_OFFSET..LUT_OFFSET + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        assert_eq!(
            validate_pw_v4_tables(&tbl1024),
            Err(Error::InvalidTfq4Tables)
        );
        assert_eq!(
            validate_pw_v4_tables(&tbl1024[..TABLES_256_BYTES]),
            Err(Error::InvalidTfq4Tables)
        );
    }

    /// Upstream: `tfq4_format.zig:386  test "TFQ4 format: TFP4 shard
    /// validation checks bounds, b_bits 2/225, and XXH64 checksum"`.
    #[test]
    fn tfp4_shard_validation_checks_bounds_bits_and_checksum() {
        let w2 = tfq4_mat_words(128, 128, 2).expect("words");
        let w225 = tfq4_mat_words(128, 128, 225).expect("words");
        let tot_w = w2 + w225;
        let file_len = 3 * SECTION_ALIGN;
        let mut buf = vec![0u8; file_len];

        let mut m0 = Tfp4TensorMeta::default();
        m0.name[..6].copy_from_slice(b"proj_2");
        m0.r = 128;
        m0.c = 128;
        m0.b_bits = 2;
        m0.sc_off = 0;
        m0.word_off = 0;
        m0.word_count = w2;

        let mut m1 = Tfp4TensorMeta::default();
        m1.name[..8].copy_from_slice(b"proj_225");
        m1.r = 128;
        m1.c = 128;
        m1.b_bits = 225;
        m1.sc_off = 1;
        m1.word_off = w2;
        m1.word_count = w225;
        m1.pad = [100, 120, 1];

        buf[64..192].copy_from_slice(&m0.to_le_bytes());
        buf[192..320].copy_from_slice(&m1.to_le_bytes());

        let mut h = Tfp4Header {
            magic: MAGIC_TFP4,
            version: FORMAT_VERSION,
            num_tensors: 2,
            pad0: FLAG_XXH64_PRESENT,
            off_meta: 64,
            off_scales: SECTION_ALIGN as u64,
            off_weights: 2 * SECTION_ALIGN as u64,
            total_scale_halfs: 2,
            total_weight_words: tot_w,
            pad1: 0,
        };
        let mut hasher = xxhash64::Hasher::init(0);
        hasher.update(&buf[64..320]);
        hasher.update(&buf[SECTION_ALIGN..SECTION_ALIGN + 4]);
        hasher.update(&buf[2 * SECTION_ALIGN..2 * SECTION_ALIGN + tot_w as usize * 4]);
        h.pad1 = hasher.final_();
        buf[..64].copy_from_slice(&h.to_le_bytes());

        let parsed = validate_tfp4_shard(&buf).expect("a shard");
        assert!(parsed.needs_e8p1024);
        assert_eq!(parsed.metas[0].name_slice(), b"proj_2");
        assert_eq!(parsed.metas[1].orig_r(), 100);
        assert_eq!(parsed.metas[1].orig_c(), 120);

        buf[2 * SECTION_ALIGN] ^= 0x1;
        assert_eq!(validate_tfp4_shard(&buf), Err(Error::Tfq4ChecksumMismatch));
    }

    /// Upstream: `tfq4_format.zig:448  test "TFQ4 format: a TFP4 shard with no
    /// tensors, so empty sections, is refused, not added as an empty store"`.
    #[test]
    fn a_shard_with_no_tensors_is_refused() {
        let mut buf = [0u8; 2 * SECTION_ALIGN];
        let h = Tfp4Header {
            magic: MAGIC_TFP4,
            version: FORMAT_VERSION,
            num_tensors: 0,
            pad0: 0,
            off_meta: 64,
            off_scales: SECTION_ALIGN as u64,
            off_weights: 2 * SECTION_ALIGN as u64,
            total_scale_halfs: 0,
            total_weight_words: 0,
            pad1: 0,
        };
        buf[..64].copy_from_slice(&h.to_le_bytes());
        assert_eq!(validate_tfp4_shard(&buf), Err(Error::InvalidTfq4Shard));
    }

    /// Upstream: `tfq4_format.zig:455  test "TFQ4 format: True E8P decode
    /// produces E8 + 1/4 lattice vectors for b_bits=2 and b_bits=225"`.
    #[test]
    fn true_e8p_decode_produces_lattice_vectors() {
        let mut tbl = [0u8; TABLES_1024_BYTES];
        fill_true_e8p_tables(&mut tbl, TABLE_KIND_TRUE_E8P1024).expect("filled");
        let lut: Vec<u16> = tbl[LUT_OFFSET..LUT_OFFSET + LUT_1024_BYTES]
            .chunks_exact(2)
            .map(|p| u16::from_le_bytes(p.try_into().expect("two bytes")))
            .collect();
        for bits in [2u32, 225] {
            for low16 in [0x0000u16, 0x7f13, 0x80ff, 0xaa55, 0xffff] {
                let hi2 = if bits == 225 { 3u8 } else { 0 };
                let mut q = [0f64; 8];
                decode_codeword(low16, hi2, bits, TABLE_KIND_TRUE_E8P1024, &lut, &mut q);
                let mut sum_d8: i64 = 0;
                let coset = (low16 >> 15) & 1;
                for x in q {
                    let y = if coset != 0 { -x + 0.25 } else { x + 0.25 };
                    let m = (y - 0.5).round();
                    assert!(((y - 0.5) - m).abs() < 1e-6);
                    sum_d8 += m as i64;
                }
                assert_eq!(sum_d8.rem_euclid(2), 0);
            }
        }
    }
}
